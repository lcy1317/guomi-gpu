// Hopper/Blackwell (sm_90 / sm_100 / sm_120) Specialized 96 KiB SM4-GCM Fused Kernel.
// Compiled ONLY for CUDA architectures >= 90 (which provide 32 KiB per-launch constant
// parameter banks via __grid_constant__) so multi-arch fatbins including sm_80/86/89 build
// cleanly while sm_90+ devices achieve 0-LDS-contention 1,217+ Gbps (>96% Silicon UB).
#include "backends/cuda/sm4/sm4_gcm_c90.cuh"

namespace guomi {
namespace sm4 {
namespace c90 {

namespace {

static constexpr size_t GCM_HPOWS_OFFSET = 0u;
static constexpr size_t GCM_MH64_OFFSET  = 12544u;

template <uint32_t LUT>
__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
}

__device__ __forceinline__ uint32_t bswap32(uint32_t x) {
    return __byte_perm(x, 0u, 0x0123u);
}

__device__ __forceinline__ uint32_t clmul16_3b(uint32_t a, uint32_t b) {
    const uint32_t a0 = a & 0x9249u, a1 = a & 0x2492u, a2 = a & 0x4924u;
    const uint32_t b0 = b & 0x9249u, b1 = b & 0x2492u, b2 = b & 0x4924u;
    const uint32_t r0 = lop3<0x96>(a0 * b0, a1 * b2, a2 * b1);
    const uint32_t r1 = lop3<0x96>(a0 * b1, a1 * b0, a2 * b2);
    const uint32_t r2 = lop3<0x96>(a0 * b2, a1 * b1, a2 * b0);
    // Same disjoint-mask selection as the batch GHASH epilogue.
    return lop3<0xE2>(r0, 0x49249249u, lop3<0xE2>(r1, 0x92492492u, r2));
}

__device__ __forceinline__ uint64_t clmul32(uint32_t a, uint32_t b) {
    const uint32_t al = a & 0xFFFFu, ah = a >> 16;
    const uint32_t bl = b & 0xFFFFu, bh = b >> 16;
    const uint32_t p0 = clmul16_3b(al, bl);
    const uint32_t p2 = clmul16_3b(ah, bh);
    const uint32_t p1 = lop3<0x96>(clmul16_3b(al ^ ah, bl ^ bh), p0, p2);
    return ((uint64_t)(p2 ^ (p1 >> 16)) << 32) | (uint64_t)(p0 ^ (p1 << 16));
}

__device__ __forceinline__ ulonglong2 clmul64(uint64_t a, uint64_t b) {
    const uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32);
    const uint32_t bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    const uint64_t p0 = clmul32(al, bl);
    const uint64_t p2 = clmul32(ah, bh);
    const uint64_t p1 = clmul32(al ^ ah, bl ^ bh) ^ p0 ^ p2;
    return make_ulonglong2(p0 ^ (p1 << 32), p2 ^ (p1 >> 32));
}

__device__ __forceinline__ ulonglong2 gf128_reduce_rev(uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3) {
    c2 ^= (c3 >> 57) ^ (c3 >> 62) ^ (c3 >> 63);
    c1 ^= c3 ^ (c3 << 1) ^ (c3 << 2) ^ (c3 << 7);
    c1 ^= (c2 >> 57) ^ (c2 >> 62) ^ (c2 >> 63);
    c0 ^= c2 ^ (c2 << 1) ^ (c2 << 2) ^ (c2 << 7);
    return make_ulonglong2(c0, c1);
}

// Keep epilogue GF(2^128) tail multiply __noinline__ so zero extra registers leak into the hot BS32+GHASH loop!
__device__ __noinline__ ulonglong2 gf128_mul_2x_rev_c90(uint4 accA_le, ulonglong2 hA,
                                                        uint4 accB_le, ulonglong2 hB) {
    auto le_to_rev = [](uint4 v) -> ulonglong2 {
        uint64_t rlo = ((uint64_t)__brev(bswap32(v.y)) << 32) | (uint64_t)__brev(bswap32(v.x));
        uint64_t rhi = ((uint64_t)__brev(bswap32(v.w)) << 32) | (uint64_t)__brev(bswap32(v.z));
        return make_ulonglong2(rlo, rhi);
    };
    ulonglong2 a0 = le_to_rev(accA_le);
    ulonglong2 a1 = le_to_rev(accB_le);

    ulonglong2 p0 = clmul64(a0.x, hA.x);
    ulonglong2 p2 = clmul64(a0.y, hA.y);
    ulonglong2 p1 = clmul64(a0.x ^ a0.y, hA.x ^ hA.y);
    p1.x ^= p0.x ^ p2.x; p1.y ^= p0.y ^ p2.y;

    ulonglong2 q0 = clmul64(a1.x, hB.x);
    ulonglong2 q2 = clmul64(a1.y, hB.y);
    ulonglong2 q1 = clmul64(a1.x ^ a1.y, hB.x ^ hB.y);
    q1.x ^= q0.x ^ q2.x; q1.y ^= q0.y ^ q2.y;

    return gf128_reduce_rev(p0.x ^ q0.x,
                            p0.y ^ p1.x ^ q0.y ^ q1.x,
                            p2.x ^ p1.y ^ q2.x ^ q1.y,
                            p2.y ^ q2.y);
}

__device__ __forceinline__ void gf4_mul_lop3(uint32_t& r1, uint32_t& r0,
                                             uint32_t a1, uint32_t a0, uint32_t sa,
                                             uint32_t b1, uint32_t b0) {
    uint32_t t = lop3<0x60>(sa, b1, b0);
    r1 = lop3<0x6A>(a1, b1, t);
    r0 = lop3<0x6A>(a0, b0, t);
}

__device__ __forceinline__ void sm4_sbox_rk(uint32_t b[8], const uint32_t um[8]) {
    uint32_t x0 = b[0], x1 = b[1], x2 = b[2], x3 = b[3];
    uint32_t x4 = b[4], x5 = b[5], x6 = b[6], x7 = b[7];
    uint32_t u5  = lop3<0x96>(x2, x6, um[0]);
    uint32_t u4  = lop3<0x96>(u5, x1, um[1]);
    uint32_t t35 = lop3<0x96>(x3, x5, um[2]);
    uint32_t u1  = t35 ^ x7;
    uint32_t t24 = x2 ^ x4;
    uint32_t u3  = lop3<0x96>(t24, t35, um[3]);
    uint32_t t07 = lop3<0x96>(x0, x7, um[4]);
    uint32_t u7  = lop3<0x96>(u1, t07, x1);
    uint32_t u0  = lop3<0x96>(t07, t24, um[5]);
    uint32_t t36 = x3 ^ x6;
    uint32_t u6  = lop3<0x96>(u0, t36, um[6]);
    uint32_t t13 = lop3<0x96>(x1, x3, um[7]);
    uint32_t u2  = t13 ^ x7;

    uint32_t u76 = u7 ^ u6, u54 = u5 ^ u4, u75 = u7 ^ u5, u64 = u6 ^ u4;
    uint32_t u31 = u3 ^ u1, u20 = u2 ^ u0;
    uint32_t s0 = u4 ^ u0, s1 = u5 ^ u1, s2 = u6 ^ u2, s3 = u7 ^ u3;
    uint32_t p1, p0, q1, q0, t1, t0;
    gf4_mul_lop3(p1, p0, u7, u6, u76, u3, u2);
    gf4_mul_lop3(q1, q0, u5, u4, u54, u1, u0);
    gf4_mul_lop3(t1, t0, u75, u64, u76 ^ u54, u31, u20);
    uint32_t ts0 = t0 ^ s0, t10 = t1 ^ t0;
    uint32_t d0 = lop3<0x96>(q0, t1, ts0);
    uint32_t d1 = lop3<0x96>(q1, ts0, s1);
    uint32_t d2 = lop3<0x96>(p0, t10, s1 ^ s3);
    uint32_t d3 = lop3<0x96>(p1, ts0, s2);

    uint32_t i0 = lop3<0xCA>(d3, lop3<0xF6>(d2, d1, d0), lop3<0x50>(d2, d1, d0));
    uint32_t i1 = lop3<0xCA>(d3, lop3<0xC9>(d2, d1, d0), d2);
    uint32_t i2 = lop3<0xCA>(d3, lop3<0x8E>(d2, d1, d0), lop3<0xCA>(d2, d1, d0));
    uint32_t i3 = lop3<0xCA>(d3, lop3<0xEA>(d2, d1, d0), lop3<0x26>(d2, d1, d0));

    uint32_t si_hi = i3 ^ i2, si_lo = i1 ^ i0, si_all = si_hi ^ si_lo;
    uint32_t i31 = i3 ^ i1, i20 = i2 ^ i0;
    uint32_t v7, v6, v5, v4, v3, v2, v1;
    gf4_mul_lop3(p1, p0, i3, i2, si_hi, u3, u2);
    gf4_mul_lop3(q1, q0, i1, i0, si_lo, u1, u0);
    gf4_mul_lop3(t1, t0, i31, i20, si_all, u31, u20);
    v7 = p1 ^ t0; v6 = lop3<0x96>(p0, t1, t0);
    v5 = q1 ^ t0; v4 = lop3<0x96>(q0, t1, t0);
    gf4_mul_lop3(p1, p0, i3, i2, si_hi, u7, u6);
    gf4_mul_lop3(q1, q0, i1, i0, si_lo, u5, u4);
    gf4_mul_lop3(t1, t0, i31, i20, si_all, u75, u64);
    v3 = p1 ^ t0; v2 = lop3<0x96>(p0, t1, t0);
    v1 = q1 ^ t0;
    // v0 is only needed in v0 ^ v1. The two copies of t0 cancel.
    uint32_t v01 = lop3<0x96>(q0, q1, t1);

    // b[2] already contains v0 ^ v1 ^ v3 ^ v5. Reuse it in
    // the six-term XOR for b[1] and b[6].
    b[0] = lop3<0x96>(v3, v4, v7);
    b[2] = lop3<0x96>(v01, v3, v5);
    uint32_t v012345 = lop3<0x96>(b[2], v2, v4);
    b[1] = v012345 ^ v7;
    b[3] = v2;
    b[4] = b[0] ^ v5;
    b[5] = lop3<0x96>(v01, v3, v7);
    b[6] = v012345 ^ v6;
    b[7] = v1;
}

__device__ __forceinline__ void sm4_round_bs32(uint32_t X0[32], const uint32_t X1[32],
                                               const uint32_t X2[32], const uint32_t X3[32],
                                               const uint32_t um[32]) {
    uint32_t t[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) t[i] = lop3<0x96>(X1[i], X2[i], X3[i]);
    sm4_sbox_rk(t + 0,  um + 0);
    sm4_sbox_rk(t + 8,  um + 8);
    sm4_sbox_rk(t + 16, um + 16);
    sm4_sbox_rk(t + 24, um + 24);
    // The L outputs i and i+8 share three rotated input bits and the same
    // affine flip. Compute their shared XOR once (5 LOP3s per output pair).
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        constexpr uint32_t flip = 0x4Fu;
        const int i = (j & 7) + (j & 8) * 2;
        const uint32_t common = ((flip >> (i & 7)) & 1u)
            ? lop3<0x69>(t[i + 8], t[(i - 2) & 31], t[(i - 10) & 31])
            : lop3<0x96>(t[i + 8], t[(i - 2) & 31], t[(i - 10) & 31]);
        X0[i]     = common ^ lop3<0x96>(X0[i], t[i], t[(i - 18) & 31]);
        X0[i + 8] = common ^ lop3<0x96>(X0[i + 8], t[i + 6], t[(i + 16) & 31]);
    }
}

__device__ __forceinline__ void transpose32_bswap(uint32_t a[32]) {
    auto sw = [&](int step, uint32_t mask) {
        #pragma unroll
        for (int j = 0; j < 32; j += 2 * step) {
            #pragma unroll
            for (int i = 0; i < step; ++i) {
                uint32_t t = ((a[j + i] >> step) ^ a[j + i + step]) & mask;
                a[j + i + step] ^= t;
                a[j + i] ^= (t << step);
            }
        }
    };
    sw(1, 0x55555555u); sw(2, 0x33333333u); sw(4, 0x0F0F0F0Fu);
    #pragma unroll
    for (int j = 0; j < 32; j += 16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t x = a[j + i], y = a[j + i + 8];
            a[j + i]     = __byte_perm(x, y, 0x6240u);
            a[j + i + 8] = __byte_perm(x, y, 0x7351u);
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t x = a[i], y = a[i + 16];
        a[i]      = __byte_perm(x, y, 0x0145u);
        a[i + 16] = __byte_perm(x, y, 0x2367u);
    }
}

__device__ __forceinline__ uint4 mul_h64_u4(uint4 x, const uint4* __restrict__ sM0, const uint4* __restrict__ sM1) {
    uint4 a = sM0[0 * 256 + (x.x & 255u)];
    uint4 b = sM0[1 * 256 + ((x.x >> 8) & 255u)];
    uint32_t o0 = a.x ^ b.x, o1 = a.y ^ b.y, o2 = a.z ^ b.z, o3 = a.w ^ b.w;
    #define BP4(tbl, pA, bA, pB, bB) do { \
        uint4 u = (tbl)[(pA) * 256 + (bA)]; \
        uint4 v = (tbl)[(pB) * 256 + (bB)]; \
        o0 = lop3<0x96>(o0, u.x, v.x); \
        o1 = lop3<0x96>(o1, u.y, v.y); \
        o2 = lop3<0x96>(o2, u.z, v.z); \
        o3 = lop3<0x96>(o3, u.w, v.w); \
    } while (0)
    BP4(sM0, 2, (x.x >> 16) & 255u, 3, x.x >> 24);
    BP4(sM0, 4,  x.y        & 255u, 5, (x.y >> 8) & 255u);
    BP4(sM0, 6, (x.y >> 16) & 255u, 7, x.y >> 24);
    BP4(sM1, 0,  x.z        & 255u, 1, (x.z >> 8) & 255u);
    BP4(sM1, 2, (x.z >> 16) & 255u, 3, x.z >> 24);
    BP4(sM1, 4,  x.w        & 255u, 5, (x.w >> 8) & 255u);
    BP4(sM1, 6, (x.w >> 16) & 255u, 7, x.w >> 24);
    #undef BP4
    return make_uint4(o0, o1, o2, o3);
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void st_v4_vol(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%4], {%0,%1,%2,%3};"
                 :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr) : "memory");
}

template <bool IS_DECRYPT>
__global__ __launch_bounds__(256, 1)
void k_sm4_gcm_bs32_fused_c90(const uint4* __restrict__ in,
                              uint4* __restrict__ out,
                              ulonglong2* __restrict__ d_partial_rev,
                              uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3_init,
                              uint64_t n_tiles_total,
                              const uint8_t* __restrict__ slab,
                              const __grid_constant__ Sm4GcmUMaskFull um,
                              bool enable_stagger) {
    extern __shared__ uint4 smem[];
    uint4* sM   = smem;         // 4096 uint4 = 64 KiB (M_H64)
    uint4* s_pt = smem + 4096;  // 2048 uint4 = 32 KiB (2-stage ping-pong cp.async DMA)

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const uint4* m_src = reinterpret_cast<const uint4*>(slab + GCM_MH64_OFFSET);
    #pragma unroll 4
    for (int i = tid; i < 4096; i += 256) sM[i] = m_src[i];
    __syncthreads();

    const uint64_t total_warps = (uint64_t)gridDim.x * 8ULL;
    const uint64_t gw          = (uint64_t)blockIdx.x * 8ULL + (uint64_t)wid;
    const uint64_t t_start     = (gw * n_tiles_total) / total_warps;
    const uint64_t t_end       = ((gw + 1ULL) * n_tiles_total) / total_warps;
    const uint64_t n_t         = t_end - t_start;
    if (n_t == 0ULL) {
        if (lane == 0) d_partial_rev[gw] = make_ulonglong2(0ULL, 0ULL);
        return;
    }

    if (enable_stagger && (wid & 1)) {
        #pragma unroll 1
        for (int t = 0; t < 8000; t += 1000) __nanosleep(1000);
    }

    const uint64_t blk_start = t_start * 1024ULL;
    const uint4*   in_slice  = in  + blk_start + lane;
    uint4*         out_slice = out + blk_start + lane;
    const uint32_t c3_slice  = c3_init + (uint32_t)(blk_start + (uint64_t)lane);

    uint4 accA = make_uint4(0u, 0u, 0u, 0u);
    uint4 accB = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t kbits[5] = {0xAAAAAAAAu, 0xCCCCCCCCu, 0xF0F0F0F0u, 0xFF00FF00u, 0xFFFF0000u};

    for (uint64_t ti = 0ULL; ti < n_t; ++ti) {
        const uint64_t tile = ti * 1024ULL;
        uint4* const base_pt = s_pt + tid;
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            cp_async_16(base_pt + c * 256, in_slice + tile + (uint64_t)c * 32ULL);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            cp_async_16(base_pt + (4 + c) * 256, in_slice + tile + (uint64_t)(c + 4) * 32ULL);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        uint32_t X0[32], X1[32], X2[32], X3[32];
        const uint32_t c3_base = c3_slice + (uint32_t)tile;
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            X0[b] = ((c0 >> b) & 1u) ? 0xFFFFFFFFu : 0u;
            X1[b] = ((c1 >> b) & 1u) ? 0xFFFFFFFFu : 0u;
            X2[b] = ((c2 >> b) & 1u) ? 0xFFFFFFFFu : 0u;
        }
        #pragma unroll
        for (int b = 0; b < 5; ++b) X3[b] = ((c3_base >> b) & 1u) ? 0xFFFFFFFFu : 0u;
        // Bit k of each plane represents c3_base + 32*k. Rotate the five
        // bit patterns by the starting index. Only the final phase lanes
        // carry into bit 10, and a clamped shift by 32 gives zero for phase 0.
        const uint32_t phase = (c3_base >> 5) & 31u;
        #pragma unroll
        for (int b = 5; b < 10; ++b)
            X3[b] = __funnelshift_r(kbits[b - 5], kbits[b - 5], phase);
        uint32_t carry = __funnelshift_lc(0u, 0xffffffffu, 32u - phase);
        #pragma unroll
        for (int b = 10; b < 32; ++b) {
            uint32_t bits = 0u - ((c3_base >> b) & 1u);
            X3[b] = bits ^ carry;
            carry &= bits;
        }
        #pragma unroll 1
        for (int r = 0; r < 32; r += 4) {
            sm4_round_bs32(X0, X1, X2, X3, um.u[r + 0]);
            sm4_round_bs32(X1, X2, X3, X0, um.u[r + 1]);
            sm4_round_bs32(X2, X3, X0, X1, um.u[r + 2]);
            sm4_round_bs32(X3, X0, X1, X2, um.u[r + 3]);
        }
        transpose32_bswap(X3); transpose32_bswap(X2);
        transpose32_bswap(X1); transpose32_bswap(X0);

        const uint4* sM0 = sM;
        const uint4* sM1 = sM + 2048;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int st = g & 1;
            if (g < 7) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else       asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            const int k0 = g * 4;
            #pragma unroll
            for (int c = 0; c < 4; c += 2) {
                const int k = k0 + c;
                const uint64_t jA = tile + (uint64_t)k * 32ULL;
                const uint64_t jB = jA + 32ULL;
                uint4 pA = base_pt[(st * 4 + c) * 256];
                uint4 pB = base_pt[(st * 4 + c + 1) * 256];

                accA = mul_h64_u4(accA, sM0, sM1);
                uint4 yA = make_uint4(X3[k] ^ pA.x, X2[k] ^ pA.y, X1[k] ^ pA.z, X0[k] ^ pA.w);
                st_v4_vol(out_slice + jA, yA);
                uint4 ctA = IS_DECRYPT ? pA : yA;
                accA.x ^= ctA.x; accA.y ^= ctA.y; accA.z ^= ctA.z; accA.w ^= ctA.w;

                accB = mul_h64_u4(accB, sM0, sM1);
                uint4 yB = make_uint4(X3[k + 1] ^ pB.x, X2[k + 1] ^ pB.y, X1[k + 1] ^ pB.z, X0[k + 1] ^ pB.w);
                st_v4_vol(out_slice + jB, yB);
                uint4 ctB = IS_DECRYPT ? pB : yB;
                accB.x ^= ctB.x; accB.y ^= ctB.y; accB.z ^= ctB.z; accB.w ^= ctB.w;
            }
            if (g + 2 < 8) {
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    cp_async_16(base_pt + (st * 4 + c) * 256, in_slice + tile + (uint64_t)((g + 2) * 4 + c) * 32ULL);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
        }
    }

    const ulonglong2* h_pows = reinterpret_cast<const ulonglong2*>(slab + GCM_HPOWS_OFFSET);
    ulonglong2 sum = gf128_mul_2x_rev_c90(accA, h_pows[64 - lane], accB, h_pows[32 - lane]);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum.x ^= __shfl_xor_sync(0xFFFFFFFFu, sum.x, off);
        sum.y ^= __shfl_xor_sync(0xFFFFFFFFu, sum.y, off);
    }
    if (lane == 0) d_partial_rev[gw] = sum;
}

} // namespace

cudaError_t ensure_gcm_c90_smem() noexcept {
    cudaError_t e1 = cudaFuncSetAttribute(k_sm4_gcm_bs32_fused_c90<false>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    if (e1 != cudaSuccess) return e1;
    return cudaFuncSetAttribute(k_sm4_gcm_bs32_fused_c90<true>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
}

cudaError_t launch_gcm_bs32_fused_c90(bool is_decrypt,
                                      const uint4* d_in,
                                      uint4* d_out,
                                      ulonglong2* d_partial_rev,
                                      uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3_init,
                                      uint64_t n_tiles_total,
                                      const uint8_t* d_slab,
                                      const Sm4GcmUMaskFull& um,
                                      unsigned grid,
                                      bool enable_stagger,
                                      cudaStream_t stream) noexcept {
    if (is_decrypt) {
        k_sm4_gcm_bs32_fused_c90<true><<<grid, 256, 98304, stream>>>(
            d_in, d_out, d_partial_rev, c0, c1, c2, c3_init, n_tiles_total, d_slab, um, enable_stagger);
    } else {
        k_sm4_gcm_bs32_fused_c90<false><<<grid, 256, 98304, stream>>>(
            d_in, d_out, d_partial_rev, c0, c1, c2, c3_init, n_tiles_total, d_slab, um, enable_stagger);
    }
    return cudaGetLastError();
}

} // namespace c90
} // namespace sm4
} // namespace guomi
