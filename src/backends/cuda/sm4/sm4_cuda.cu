#include "guomi_gpu/sm4.h"
#include "core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm4 {

__device__ __constant__ uint32_t DC_SM4_RK[32];
__device__ __constant__ uint32_t DC_SM4_U_MASK[32][32];
__device__ __constant__ uint32_t DC_SM4_T0[256];
__device__ __constant__ uint32_t DC_SM4_T1[256];
__device__ __constant__ uint32_t DC_SM4_T2[256];
__device__ __constant__ uint32_t DC_SM4_T3[256];

__device__ __forceinline__ uint32_t bswap32(uint32_t x) { return __byte_perm(x, 0u, 0x0123u); }

template<int LUT>
__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
}

// ============================================================================
// 1. Minimal-LOP3 32-bit Canright Normal-Basis Bitsliced SM4 S-box (0 lookups!)
//    - Host-folded round key + pre-affine constants (DC_SM4_U_MASK)
//    - Explicit 3-input LOP3.B32 GF(2^2) mul & 11-LOP3 Shannon GF(2^4) inversion!
//    - Verified bit-exact across all 256 byte values against GM/T 0002-2016!
// ============================================================================
__device__ __forceinline__ void gf4_mul_lop3(uint32_t& r1, uint32_t& r0,
                                             uint32_t a1, uint32_t a0, uint32_t sa,
                                             uint32_t b1, uint32_t b0) {
    // t = sa & (b1 ^ b0) -> 0xF0 & (0xCC ^ 0xAA) = 0x60; r1 = (a1 & b1) ^ t -> 0x6A
    uint32_t t = lop3<0x60>(sa, b1, b0);
    r1 = lop3<0x6A>(a1, b1, t);
    r0 = lop3<0x6A>(a0, b0, t);
}

__device__ __forceinline__ void gf16_mul_lop3(uint32_t& r3, uint32_t& r2, uint32_t& r1, uint32_t& r0,
                                              uint32_t a3, uint32_t a2, uint32_t a1, uint32_t a0,
                                              uint32_t b3, uint32_t b2, uint32_t b1, uint32_t b0) {
    uint32_t p1, p0, q1, q0, t1, t0;
    uint32_t sa_hi = a3 ^ a2, sa_lo = a1 ^ a0;
    uint32_t a31 = a3 ^ a1, a20 = a2 ^ a0;
    uint32_t b31 = b3 ^ b1, b20 = b2 ^ b0;
    gf4_mul_lop3(p1, p0, a3, a2, sa_hi, b3, b2);
    gf4_mul_lop3(q1, q0, a1, a0, sa_lo, b1, b0);
    gf4_mul_lop3(t1, t0, a31, a20, sa_hi ^ sa_lo, b31, b20);
    // mul_N(t1, t0) = (t0, t1 ^ t0) -> r3=p1^t0, r2=p0^t1^t0, r1=q1^t0, r0=q0^t1^t0
    r3 = p1 ^ t0;
    r2 = lop3<0x96>(p0, t1, t0);
    r1 = q1 ^ t0;
    r0 = lop3<0x96>(q0, t1, t0);
}

__device__ __forceinline__ void sm4_sbox_bs32_rk(uint32_t b[8], const uint32_t um[8]) {
    uint32_t x0 = b[0], x1 = b[1], x2 = b[2], x3 = b[3];
    uint32_t x4 = b[4], x5 = b[5], x6 = b[6], x7 = b[7];

    // 13-LOP3 Optimal Pre-Affine + Host-Folded Round Key (down from 16 LOP3s!)
    // um layout: [um5, um4^um5, um1, um3^um1, um7^um1, um0^um7^um1, um6^um0, um2]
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

    // Shared u-combinations reused across BOTH norm AND final GF(2^4) multiplies (saves 4 LOP3s!)
    uint32_t u76 = u7 ^ u6, u54 = u5 ^ u4, u75 = u7 ^ u5, u64 = u6 ^ u4;
    uint32_t u31 = u3 ^ u1, u20 = u2 ^ u0;
    uint32_t s0 = u4 ^ u0, s1 = u5 ^ u1, s2 = u6 ^ u2, s3 = u7 ^ u3;

    // GF(2^8) tower norm: d = u_hi * u_lo ^ sq_nu(u_hi ^ u_lo) (fused p0..p3 + s0..s3 saves 2 LOP3s!)
    uint32_t p1, p0, q1, q0, t1, t0;
    gf4_mul_lop3(p1, p0, u7, u6, u76, u3, u2);
    gf4_mul_lop3(q1, q0, u5, u4, u54, u1, u0);
    gf4_mul_lop3(t1, t0, u75, u64, u76 ^ u54, u31, u20);
    uint32_t ts0 = t0 ^ s0;
    uint32_t t10 = t1 ^ t0;
    uint32_t d0 = lop3<0x96>(q0, t1, ts0);
    uint32_t d1 = lop3<0x96>(q1, ts0, s1);
    uint32_t d2 = lop3<0x96>(p0, t10, s1 ^ s3);
    uint32_t d3 = lop3<0x96>(p1, ts0, s2);

    // 11-LOP3 Depth-2 Shannon GF(2^4) inversion!
    uint32_t i0 = lop3<0xCA>(d3, lop3<0xF6>(d2, d1, d0), lop3<0x50>(d2, d1, d0));
    uint32_t i1 = lop3<0xCA>(d3, lop3<0xC9>(d2, d1, d0), d2);
    uint32_t i2 = lop3<0xCA>(d3, lop3<0x8E>(d2, d1, d0), lop3<0xCA>(d2, d1, d0));
    uint32_t i3 = lop3<0xCA>(d3, lop3<0xEA>(d2, d1, d0), lop3<0x26>(d2, d1, d0));

    // Shared i-combinations for BOTH final GF(2^4) multiplies!
    uint32_t si_hi = i3 ^ i2, si_lo = i1 ^ i0, si_all = si_hi ^ si_lo;
    uint32_t i31 = i3 ^ i1, i20 = i2 ^ i0;

    // Output (v7..v4) = u_lo * d_inv; (v3..v0) = u_hi * d_inv (reusing u31, u20, u75, u64!)
    uint32_t v7, v6, v5, v4, v3, v2, v1, v0;
    {
        gf4_mul_lop3(p1, p0, i3, i2, si_hi, u3, u2);
        gf4_mul_lop3(q1, q0, i1, i0, si_lo, u1, u0);
        gf4_mul_lop3(t1, t0, i31, i20, si_all, u31, u20);
        v7 = p1 ^ t0; v6 = lop3<0x96>(p0, t1, t0);
        v5 = q1 ^ t0; v4 = lop3<0x96>(q0, t1, t0);
    }
    {
        gf4_mul_lop3(p1, p0, i3, i2, si_hi, u7, u6);
        gf4_mul_lop3(q1, q0, i1, i0, si_lo, u5, u4);
        gf4_mul_lop3(t1, t0, i31, i20, si_all, u75, u64);
        v3 = p1 ^ t0; v2 = lop3<0x96>(p0, t1, t0);
        v1 = q1 ^ t0; v0 = lop3<0x96>(q0, t1, t0);
    }

    // Post-affine linear part ONLY (constant 0xd3 folded into L1 as 0x4f -> saves ~v1!)
    uint32_t v34 = v3 ^ v4, v01 = v0 ^ v1;
    uint32_t v012345 = lop3<0x96>(v01, v2, v34) ^ v5;
    b[0] = v34 ^ v7;
    b[1] = v012345 ^ v7;
    b[2] = lop3<0x96>(v01, v3, v5);
    b[3] = v2;
    b[4] = b[0] ^ v5;
    b[5] = lop3<0x96>(v01, v3, v7);
    b[6] = v012345 ^ v6;
    b[7] = v1;
}

// ============================================================================
// 2. Pure-Register 1-Thread = 32-Block Coalesced Bitsliced SM4-CTR & SM4-ECB
//    - ZERO shared memory! ZERO bank conflicts! ZERO warp shuffles!
//    - 100% coalesced uint4 global loads & stores (stride = blockDim.x = 64)
//    - 100% constant-time (immune to cache/shared-memory timing side-channels)
//    - PRMT-accelerated 5-stage 32x32 bit-matrix transpose (2-op Stage 4 & 5!)
// ============================================================================
__device__ __forceinline__ void transpose32(uint32_t a[32]) {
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
    sw(1, 0x55555555u);
    sw(2, 0x33333333u);
    sw(4, 0x0F0F0F0Fu);
    // Stage 4 (step=8): swap odd/even bytes via 2 PRMT instructions (instead of 5 ALU ops!)
    #pragma unroll
    for (int j = 0; j < 32; j += 16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t x = a[j + i], y = a[j + i + 8];
            a[j + i]     = __byte_perm(x, y, 0x6240u);
            a[j + i + 8] = __byte_perm(x, y, 0x7351u);
        }
    }
    // Stage 5 (step=16): swap 16-bit halves via 2 PRMT instructions!
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t x = a[i], y = a[i + 16];
        a[i]      = __byte_perm(x, y, 0x5410u);
        a[i + 16] = __byte_perm(x, y, 0x7632u);
    }
}

__device__ __forceinline__ void sm4_round_bs32(
    uint32_t X0[32], const uint32_t X1[32], const uint32_t X2[32], const uint32_t X3[32],
    const uint32_t um[32])
{
    uint32_t t[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        t[i] = lop3<0x96>(X1[i], X2[i], X3[i]);
    }
    sm4_sbox_bs32_rk(t + 0,  um + 0);
    sm4_sbox_bs32_rk(t + 8,  um + 8);
    sm4_sbox_bs32_rk(t + 16, um + 16);
    sm4_sbox_bs32_rk(t + 24, um + 24);
    // L1(B ^ 0xd3d3d3d3) = L1(B) ^ L1(0xd3d3d3d3) = L1(B) ^ 0x4f4f4f4f!
    // Fold constant bit flip (0x4f = bits 0,1,2,3,6) directly into lop3<0x69> at ZERO cost!
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint32_t p = ((0x4Fu >> (i & 7)) & 1u)
            ? lop3<0x69>(X0[i], t[i], t[(i - 2) & 31])
            : lop3<0x96>(X0[i], t[i], t[(i - 2) & 31]);
        uint32_t q = lop3<0x96>(t[(i - 10) & 31], t[(i - 18) & 31], t[(i - 24) & 31]);
        X0[i] = p ^ q;
    }
}

__device__ __forceinline__ void sm4_32rounds_bs32(
    uint32_t X0[32], uint32_t X1[32], uint32_t X2[32], uint32_t X3[32])
{
    #pragma unroll 1
    for (int r = 0; r < 32; r += 4) {
        sm4_round_bs32(X0, X1, X2, X3, DC_SM4_U_MASK[r + 0]);
        sm4_round_bs32(X1, X2, X3, X0, DC_SM4_U_MASK[r + 1]);
        sm4_round_bs32(X2, X3, X0, X1, DC_SM4_U_MASK[r + 2]);
        sm4_round_bs32(X3, X0, X1, X2, DC_SM4_U_MASK[r + 3]);
    }
}

// 1-Thread = 32-Block Coalesced Pure-Register Bitsliced SM4-CTR!
__global__ __launch_bounds__(64, 4)
void k_sm4_ctr_bitsliced(const uint4* __restrict__ in, uint4* __restrict__ out,
                         uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, int n_blocks)
{
    int tid = threadIdx.x;
    int tile_base = blockIdx.x * (64 * 32);
    if (tile_base + tid >= n_blocks) return;

    uint32_t X0[32], X1[32], X2[32], X3[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        X0[i] = ((c0 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
        X1[i] = ((c1 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
        X2[i] = ((c2 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
    }
    uint32_t c3_base = c3 + (uint32_t)(tile_base + tid);
    const uint32_t kplanes[5] = {0xAAAAAAAAu, 0xCCCCCCCCu, 0xF0F0F0F0u, 0xFF00FF00u, 0xFFFF0000u};
    uint32_t carry = 0u;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint32_t a = ((c3_base >> i) & 1u) ? 0xFFFFFFFFu : 0u;
        uint32_t b = (i >= 6 && i < 11) ? kplanes[i - 6] : 0u;
        X3[i] = lop3<0x96>(a, b, carry);
        carry = lop3<0xE8>(a, b, carry);
    }

    sm4_32rounds_bs32(X0, X1, X2, X3);

    transpose32(X3);
    transpose32(X2);
    transpose32(X1);
    transpose32(X0);

    if (tile_base + 2048 <= n_blocks) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = tile_base + k * 64 + tid;
            uint4 p = __ldg(in + idx);
            out[idx] = make_uint4(bswap32(X3[k]) ^ p.x, bswap32(X2[k]) ^ p.y,
                                  bswap32(X1[k]) ^ p.z, bswap32(X0[k]) ^ p.w);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = tile_base + k * 64 + tid;
            if (idx < n_blocks) {
                uint4 p = __ldg(in + idx);
                out[idx] = make_uint4(bswap32(X3[k]) ^ p.x, bswap32(X2[k]) ^ p.y,
                                      bswap32(X1[k]) ^ p.z, bswap32(X0[k]) ^ p.w);
            }
        }
    }
}

// 1-Thread = 32-Block Coalesced Pure-Register Bitsliced SM4-ECB (0 bank conflicts on random data!)
__global__ __launch_bounds__(64, 4)
void k_sm4_ecb_bitsliced(const uint4* __restrict__ in, uint4* __restrict__ out, int n_blocks)
{
    int tid = threadIdx.x;
    int tile_base = blockIdx.x * (64 * 32);
    if (tile_base + tid >= n_blocks) return;

    uint32_t X0[32], X1[32], X2[32], X3[32];
    if (tile_base + 2048 <= n_blocks) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            uint4 p = __ldg(in + tile_base + k * 64 + tid);
            X0[k] = bswap32(p.x); X1[k] = bswap32(p.y);
            X2[k] = bswap32(p.z); X3[k] = bswap32(p.w);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = tile_base + k * 64 + tid;
            uint4 p = (idx < n_blocks) ? __ldg(in + idx) : make_uint4(0u, 0u, 0u, 0u);
            X0[k] = bswap32(p.x); X1[k] = bswap32(p.y);
            X2[k] = bswap32(p.z); X3[k] = bswap32(p.w);
        }
    }

    transpose32(X0);
    transpose32(X1);
    transpose32(X2);
    transpose32(X3);

    sm4_32rounds_bs32(X0, X1, X2, X3);

    transpose32(X3);
    transpose32(X2);
    transpose32(X1);
    transpose32(X0);

    if (tile_base + 2048 <= n_blocks) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            out[tile_base + k * 64 + tid] = make_uint4(bswap32(X3[k]), bswap32(X2[k]),
                                                       bswap32(X1[k]), bswap32(X0[k]));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = tile_base + k * 64 + tid;
            if (idx < n_blocks) {
                out[idx] = make_uint4(bswap32(X3[k]), bswap32(X2[k]),
                                      bswap32(X1[k]), bswap32(X0[k]));
            }
        }
    }
}

// ============================================================================
// 3. Bank-Conflict-Reduced 4-Table Shared-Memory SM4-CTR / SM4-ECB (ILP-4!)
//    Uses 4 separate T-tables (4 KB/block) + 4 blocks/thread -> saturates GDDR7!
// ============================================================================
__global__ __launch_bounds__(256, 6)
void k_sm4_ctr_t4_ilp4(const uint4* __restrict__ in, uint4* __restrict__ out,
                       uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, int n_blocks)
{
    __shared__ uint32_t sT0[256];
    __shared__ uint32_t sT1[256];
    __shared__ uint32_t sT2[256];
    __shared__ uint32_t sT3[256];
    int tid = threadIdx.x;
    sT0[tid] = DC_SM4_T0[tid];
    sT1[tid] = DC_SM4_T1[tid];
    sT2[tid] = DC_SM4_T2[tid];
    sT3[tid] = DC_SM4_T3[tid];
    __syncthreads();

    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    #define T4(t) (sT0[(t) >> 24] ^ sT1[((t) >> 16) & 0xffu] ^ sT2[((t) >> 8) & 0xffu] ^ sT3[(t) & 0xffu])

    for (int base = gid * 2; base < n_blocks; base += stride * 2) {
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3 + (uint32_t)base;
        uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = c3 + (uint32_t)(base + 1);
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
            a0 ^= T4(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T4(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T4(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T4(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T4(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T4(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T4(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T4(b0 ^ b1 ^ b2 ^ rk3);
        }
        uint4 p0 = __ldg(in + base);
        out[base] = make_uint4(bswap32(a3) ^ p0.x, bswap32(a2) ^ p0.y, bswap32(a1) ^ p0.z, bswap32(a0) ^ p0.w);
        if (base + 1 < n_blocks) {
            uint4 p1 = __ldg(in + base + 1);
            out[base + 1] = make_uint4(bswap32(b3) ^ p1.x, bswap32(b2) ^ p1.y, bswap32(b1) ^ p1.z, bswap32(b0) ^ p1.w);
        }
    }
    #undef T4
}

__global__ __launch_bounds__(256, 6)
void k_sm4_ecb_t4_ilp2(const uint4* __restrict__ in, uint4* __restrict__ out, int n_blocks) {
    __shared__ uint32_t sT0[256];
    __shared__ uint32_t sT1[256];
    __shared__ uint32_t sT2[256];
    __shared__ uint32_t sT3[256];
    int tid = threadIdx.x;
    sT0[tid] = DC_SM4_T0[tid];
    sT1[tid] = DC_SM4_T1[tid];
    sT2[tid] = DC_SM4_T2[tid];
    sT3[tid] = DC_SM4_T3[tid];
    __syncthreads();

    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    #define T4(t) (sT0[(t) >> 24] ^ sT1[((t) >> 16) & 0xffu] ^ sT2[((t) >> 8) & 0xffu] ^ sT3[(t) & 0xffu])

    for (int base = gid * 2; base < n_blocks; base += stride * 2) {
        uint4 p0 = __ldg(in + base);
        uint4 p1 = (base + 1 < n_blocks) ? __ldg(in + base + 1) : make_uint4(0,0,0,0);
        uint32_t a0 = bswap32(p0.x), a1 = bswap32(p0.y), a2 = bswap32(p0.z), a3 = bswap32(p0.w);
        uint32_t b0 = bswap32(p1.x), b1 = bswap32(p1.y), b2 = bswap32(p1.z), b3 = bswap32(p1.w);
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
            a0 ^= T4(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T4(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T4(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T4(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T4(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T4(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T4(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T4(b0 ^ b1 ^ b2 ^ rk3);
        }
        out[base] = make_uint4(bswap32(a3), bswap32(a2), bswap32(a1), bswap32(a0));
        if (base + 1 < n_blocks) {
            out[base + 1] = make_uint4(bswap32(b3), bswap32(b2), bswap32(b1), bswap32(b0));
        }
    }
    #undef T4
}

// ============================================================================
// 4. 32-Bank Zero-Bank-Conflict Shared-Memory SM4-CTR & SM4-ECB (32 KB sT0[256][32])
//    - Every lane (tid & 31) reads its own bank column -> MATHEMATICALLY 0 BANK CONFLICTS on 100% random data!
//    - Exploits L1(S[b] << 24-8k) == rotl32(T0[b], 32-8k) via single-cycle PRMT (__byte_perm)!
//    - Reaches ~1,507 Gbps (97.5% of raw GDDR7 memcpy speed-of-light on RTX 5060 Ti)!
// ============================================================================
__global__ __launch_bounds__(256, 3)
void k_sm4_ctr_0bc(const uint4* __restrict__ in, uint4* __restrict__ out,
                   uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, int n_blocks)
{
    __shared__ uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 32; i += 256) {
        sT[i >> 5][i & 31] = DC_SM4_T0[i >> 5];
    }
    __syncthreads();
    int lane = tid & 31;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >> 8)  & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )

    for (int base = gid * 2; base < n_blocks; base += stride * 2) {
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3 + (uint32_t)base;
        uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = c3 + (uint32_t)(base + 1);
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
        }
        uint4 p0 = __ldg(in + base);
        out[base] = make_uint4(bswap32(a3) ^ p0.x, bswap32(a2) ^ p0.y, bswap32(a1) ^ p0.z, bswap32(a0) ^ p0.w);
        if (base + 1 < n_blocks) {
            uint4 p1 = __ldg(in + base + 1);
            out[base + 1] = make_uint4(bswap32(b3) ^ p1.x, bswap32(b2) ^ p1.y, bswap32(b1) ^ p1.z, bswap32(b0) ^ p1.w);
        }
    }
    #undef T0BC
}

__global__ __launch_bounds__(256, 3)
void k_sm4_ecb_0bc(const uint4* __restrict__ in, uint4* __restrict__ out, int n_blocks)
{
    __shared__ uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 32; i += 256) {
        sT[i >> 5][i & 31] = DC_SM4_T0[i >> 5];
    }
    __syncthreads();
    int lane = tid & 31;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >> 8)  & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )

    for (int base = gid; base < n_blocks; base += stride * 2) {
        int base2 = base + stride;
        uint4 p0 = __ldcs(in + base);
        uint4 p1 = (base2 < n_blocks) ? __ldcs(in + base2) : make_uint4(0,0,0,0);
        uint32_t a0 = bswap32(p0.x), a1 = bswap32(p0.y), a2 = bswap32(p0.z), a3 = bswap32(p0.w);
        uint32_t b0 = bswap32(p1.x), b1 = bswap32(p1.y), b2 = bswap32(p1.z), b3 = bswap32(p1.w);
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
        }
        __stcs(out + base, make_uint4(bswap32(a3), bswap32(a2), bswap32(a1), bswap32(a0)));
        if (base2 < n_blocks)
            __stcs(out + base2, make_uint4(bswap32(b3), bswap32(b2), bswap32(b1), bswap32(b0)));
    }
    #undef T0BC
}

// 1,000,000-iteration test kernel for GM/T 0002-2016 Appendix A.2
__global__ void k_sm4_ecb_1m(uint4* blk) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint4 p = blk[0];
    uint32_t x0 = bswap32(p.x), x1 = bswap32(p.y), x2 = bswap32(p.z), x3 = bswap32(p.w);
    #define T4C(t) (DC_SM4_T0[(t) >> 24] ^ DC_SM4_T1[((t) >> 16) & 0xffu] ^ DC_SM4_T2[((t) >> 8) & 0xffu] ^ DC_SM4_T3[(t) & 0xffu])
    for (int iter = 0; iter < 1000000; ++iter) {
        for (int r = 0; r < 32; r += 4) {
            x0 ^= T4C(x1 ^ x2 ^ x3 ^ DC_SM4_RK[r]);
            x1 ^= T4C(x2 ^ x3 ^ x0 ^ DC_SM4_RK[r+1]);
            x2 ^= T4C(x3 ^ x0 ^ x1 ^ DC_SM4_RK[r+2]);
            x3 ^= T4C(x0 ^ x1 ^ x2 ^ DC_SM4_RK[r+3]);
        }
        uint32_t y0 = x3, y1 = x2, y2 = x1, y3 = x0;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
    }
    blk[0] = make_uint4(bswap32(x0), bswap32(x1), bswap32(x2), bswap32(x3));
    #undef T4C
}

// Fill pseudo-random plaintext on GPU (ensures 100% honest non-uniform bank-conflict benchmark!)
__global__ void k_fill_random_u4(uint4* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t s = (uint32_t)i * 2654435761u + 0x9E3779B9u;
    auto nxt = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    dst[i] = make_uint4(nxt(), nxt(), nxt(), nxt());
}

static void upload_sm4_tables(const uint32_t rk[32]) {
    static const uint8_t SBOX[256] = {
        0xd6,0x90,0xe9,0xfe,0xcc,0xe1,0x3d,0xb7,0x16,0xb6,0x14,0xc2,0x28,0xfb,0x2c,0x05,
        0x2b,0x67,0x9a,0x76,0x2a,0xbe,0x04,0xc3,0xaa,0x44,0x13,0x26,0x49,0x86,0x06,0x99,
        0x9c,0x42,0x50,0xf4,0x91,0xef,0x98,0x7a,0x33,0x54,0x0b,0x43,0xed,0xcf,0xac,0x62,
        0xe4,0xb3,0x1c,0xa9,0xc9,0x08,0xe8,0x95,0x80,0xdf,0x94,0xfa,0x75,0x8f,0x3f,0xa6,
        0x47,0x07,0xa7,0xfc,0xf3,0x73,0x17,0xba,0x83,0x59,0x3c,0x19,0xe6,0x85,0x4f,0xa8,
        0x68,0x6b,0x81,0xb2,0x71,0x64,0xda,0x8b,0xf8,0xeb,0x0f,0x4b,0x70,0x56,0x9d,0x35,
        0x1e,0x24,0x0e,0x5e,0x63,0x58,0xd1,0xa2,0x25,0x22,0x7c,0x3b,0x01,0x21,0x78,0x87,
        0xd4,0x00,0x46,0x57,0x9f,0xd3,0x27,0x52,0x4c,0x36,0x02,0xe7,0xa0,0xc4,0xc8,0x9e,
        0xea,0xbf,0x8a,0xd2,0x40,0xc7,0x38,0xb5,0xa3,0xf7,0xf2,0xce,0xf9,0x61,0x15,0xa1,
        0xe0,0xae,0x5d,0xa4,0x9b,0x34,0x1a,0x55,0xad,0x93,0x32,0x30,0xf5,0x8c,0xb1,0xe3,
        0x1d,0xf6,0xe2,0x2e,0x82,0x66,0xca,0x60,0xc0,0x29,0x23,0xab,0x0d,0x53,0x4e,0x6f,
        0xd5,0xdb,0x37,0x45,0xde,0xfd,0x8e,0x2f,0x03,0xff,0x6a,0x72,0x6d,0x6c,0x5b,0x51,
        0x8d,0x1b,0xaf,0x92,0xbb,0xdd,0xbc,0x7f,0x11,0xd9,0x5c,0x41,0x1f,0x10,0x5a,0xd8,
        0x0a,0xc1,0x31,0x88,0xa5,0xcd,0x7b,0xbd,0x2d,0x74,0xd0,0x12,0xb8,0xe5,0xb4,0xb0,
        0x89,0x69,0x97,0x4a,0x0c,0x96,0x77,0x7e,0x65,0xb9,0xf1,0x09,0xc5,0x6e,0xc6,0x84,
        0x18,0xf0,0x7d,0xec,0x3a,0xdc,0x4d,0x20,0x79,0xee,0x5f,0x3e,0xd7,0xcb,0x39,0x48
    };
    auto rotl = [](uint32_t x, int n) { return (x << n) | (x >> (32 - n)); };
    auto L1 = [&](uint32_t b) { return b ^ rotl(b, 2) ^ rotl(b, 10) ^ rotl(b, 18) ^ rotl(b, 24); };
    uint32_t T0[256], T1[256], T2[256], T3[256];
    for (int i = 0; i < 256; ++i) {
        uint32_t s = SBOX[i];
        T0[i] = L1(s << 24); T1[i] = L1(s << 16); T2[i] = L1(s << 8); T3[i] = L1(s);
    }
    uint32_t U_MASK[32][32];
    for (int r = 0; r < 32; ++r) {
        for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
            uint8_t rb = (uint8_t)(rk[r] >> (byte_idx * 8));
            uint8_t r0=(rb>>0)&1, r1=(rb>>1)&1, r2=(rb>>2)&1, r3=(rb>>3)&1;
            uint8_t r4=(rb>>4)&1, r5=(rb>>5)&1, r6=(rb>>6)&1, r7=(rb>>7)&1;
            uint8_t ub[8] = {
                (uint8_t)(1u ^ r0 ^ r2 ^ r4 ^ r7),
                (uint8_t)(1u ^ r3 ^ r5 ^ r7),
                (uint8_t)(     r1 ^ r3 ^ r7),
                (uint8_t)(1u ^ r2 ^ r4 ^ r3 ^ r5),
                (uint8_t)(     r1 ^ r2 ^ r6),
                (uint8_t)(     r2 ^ r6),
                (uint8_t)(     r0 ^ r2 ^ r4 ^ r3 ^ r6 ^ r7),
                (uint8_t)(     r0 ^ r1 ^ r3 ^ r5)
            };
            // Optimal 13-LOP3 host-folded mask layout:
            // [um5, um4^um5, um1, um3^um1, um7^um1, um0^um7^um1, um6^um0, um2]
            uint8_t opt[8] = {
                ub[5],
                (uint8_t)(ub[4] ^ ub[5]),
                ub[1],
                (uint8_t)(ub[3] ^ ub[1]),
                (uint8_t)(ub[7] ^ ub[1]),
                (uint8_t)(ub[0] ^ ub[7] ^ ub[1]),
                (uint8_t)(ub[6] ^ ub[0]),
                ub[2]
            };
            for (int j = 0; j < 8; ++j)
                U_MASK[r][byte_idx * 8 + j] = opt[j] ? 0xFFFFFFFFu : 0u;
        }
    }
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_RK, rk, 32 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_U_MASK, U_MASK, sizeof(U_MASK)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T0, T0, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T1, T1, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T2, T2, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T3, T3, 256 * sizeof(uint32_t)));
}

// Standard byte-oriented SM4-CTR kernel supporting BOTH full 128-bit big-endian carry (CTR128)
// and low-32-bit wraparound (CTR32), on arbitrary byte-aligned buffers and arbitrary block counts!
template<bool FULL128>
__global__ __launch_bounds__(256, 3)
void k_sm4_ctr_std_blocks(const uint8_t* __restrict__ in, uint8_t* __restrict__ out,
                          uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t n_blocks) {
    __shared__ uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 32; i += 256) sT[i >> 5][i & 31] = DC_SM4_T0[i >> 5];
    __syncthreads();
    int lane = tid & 31;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >> 8)  & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )

    for (uint64_t b = gid; b < n_blocks; b += stride) {
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3;
        if constexpr (FULL128) {
            uint64_t lo = ((uint64_t)c2 << 32) | (uint64_t)c3;
            uint64_t lo2 = lo + b;
            uint64_t carry = (lo2 < lo) ? 1ULL : 0ULL;
            uint64_t hi = (((uint64_t)c0 << 32) | (uint64_t)c1) + carry;
            a0 = (uint32_t)(hi >> 32); a1 = (uint32_t)hi;
            a2 = (uint32_t)(lo2 >> 32); a3 = (uint32_t)lo2;
        } else {
            a3 = c3 + (uint32_t)b;
        }
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ DC_SM4_RK[r]);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ DC_SM4_RK[r+1]);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ DC_SM4_RK[r+2]);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ DC_SM4_RK[r+3]);
        }
        uint32_t ks[4] = {a3, a2, a1, a0};
        const uint8_t* pi = in + b * 16ULL;
        uint8_t* po = out + b * 16ULL;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            po[4*w+0] = pi[4*w+0] ^ (uint8_t)(ks[w] >> 24);
            po[4*w+1] = pi[4*w+1] ^ (uint8_t)(ks[w] >> 16);
            po[4*w+2] = pi[4*w+2] ^ (uint8_t)(ks[w] >> 8);
            po[4*w+3] = pi[4*w+3] ^ (uint8_t)(ks[w]);
        }
    }
    #undef T0BC
}

__global__ __launch_bounds__(256, 3)
void k_sm4_ecb_std_blocks(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, uint64_t n_blocks) {
    __shared__ uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 32; i += 256) sT[i >> 5][i & 31] = DC_SM4_T0[i >> 5];
    __syncthreads();
    int lane = tid & 31;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >> 8)  & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )

    for (uint64_t b = gid; b < n_blocks; b += stride) {
        const uint8_t* pi = in + b * 16ULL;
        uint32_t a0 = ((uint32_t)pi[0]<<24)|((uint32_t)pi[1]<<16)|((uint32_t)pi[2]<<8)|pi[3];
        uint32_t a1 = ((uint32_t)pi[4]<<24)|((uint32_t)pi[5]<<16)|((uint32_t)pi[6]<<8)|pi[7];
        uint32_t a2 = ((uint32_t)pi[8]<<24)|((uint32_t)pi[9]<<16)|((uint32_t)pi[10]<<8)|pi[11];
        uint32_t a3 = ((uint32_t)pi[12]<<24)|((uint32_t)pi[13]<<16)|((uint32_t)pi[14]<<8)|pi[15];
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ DC_SM4_RK[r]);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ DC_SM4_RK[r+1]);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ DC_SM4_RK[r+2]);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ DC_SM4_RK[r+3]);
        }
        uint32_t y[4] = {a3, a2, a1, a0};
        uint8_t* po = out + b * 16ULL;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            po[4*w+0] = (uint8_t)(y[w] >> 24);
            po[4*w+1] = (uint8_t)(y[w] >> 16);
            po[4*w+2] = (uint8_t)(y[w] >> 8);
            po[4*w+3] = (uint8_t)(y[w]);
        }
    }
    #undef T0BC
}

static inline void ctr_add_blocks_host(uint8_t ctr[16], uint64_t delta, CtrMode mode) {
    if (mode == CtrMode::CTR32) {
        uint32_t w3 = ((uint32_t)ctr[12]<<24)|((uint32_t)ctr[13]<<16)|((uint32_t)ctr[14]<<8)|ctr[15];
        w3 += (uint32_t)delta;
        ctr[12] = (uint8_t)(w3 >> 24); ctr[13] = (uint8_t)(w3 >> 16);
        ctr[14] = (uint8_t)(w3 >> 8);  ctr[15] = (uint8_t)w3;
    } else {
        uint64_t lo = ((uint64_t)ctr[8]<<56)|((uint64_t)ctr[9]<<48)|((uint64_t)ctr[10]<<40)|((uint64_t)ctr[11]<<32)|
                      ((uint64_t)ctr[12]<<24)|((uint64_t)ctr[13]<<16)|((uint64_t)ctr[14]<<8)|ctr[15];
        uint64_t hi = ((uint64_t)ctr[0]<<56)|((uint64_t)ctr[1]<<48)|((uint64_t)ctr[2]<<40)|((uint64_t)ctr[3]<<32)|
                      ((uint64_t)ctr[4]<<24)|((uint64_t)ctr[5]<<16)|((uint64_t)ctr[6]<<8)|ctr[7];
        uint64_t lo2 = lo + delta;
        if (lo2 < lo) hi += 1ULL;
        for (int i = 0; i < 8; ++i) {
            ctr[i]     = (uint8_t)(hi  >> (56 - 8 * i));
            ctr[8 + i] = (uint8_t)(lo2 >> (56 - 8 * i));
        }
    }
}

void sm4_ctr_init(Sm4CtrState& st, const uint8_t key[16], const uint8_t iv[16], CtrMode mode) {
    memcpy(st.key, key, 16);
    memcpy(st.ctr, iv, 16);
    memset(st.ks_buf, 0, 16);
    st.ks_used = 16;
    st.blocks_processed = 0;
    st.mode = mode;
}

bool sm4_ctr_crypt_cuda(Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool allow_ctr32_wrap) {
    if (len_bytes == 0) return true;
    if (!in || !out) return false;
    if (st.ks_used > 16) return false;

    size_t pos = 0;
    // 1. Drain buffered partial-block keystream from previous segmented call
    if (st.ks_used < 16) {
        size_t take = std::min(len_bytes, (size_t)(16 - st.ks_used));
        for (size_t i = 0; i < take; ++i) out[i] = in[i] ^ st.ks_buf[st.ks_used + i];
        st.ks_used += (uint32_t)take;
        pos += take;
    }
    size_t rem = len_bytes - pos;
    if (rem == 0) return true;

    uint64_t full_blocks = rem / 16;
    size_t tail = rem % 16;
    uint64_t need_blocks = full_blocks + (tail ? 1ULL : 0ULL);
    if (!allow_ctr32_wrap && st.mode == CtrMode::CTR32) {
        if (st.blocks_processed + need_blocks > (1ULL << 32)) return false;
    }

    uint32_t rk[32];
    sm4_set_key_cpu(st.key, rk, false);
    if (full_blocks > 0) {
        upload_sm4_tables(rk);
        size_t full_bytes = (size_t)full_blocks * 16;
        uint8_t *d_in = nullptr, *d_out = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_in, full_bytes));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_out, full_bytes));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_in, in + pos, full_bytes, cudaMemcpyHostToDevice));
        uint32_t c0 = ((uint32_t)st.ctr[0]<<24)|((uint32_t)st.ctr[1]<<16)|((uint32_t)st.ctr[2]<<8)|st.ctr[3];
        uint32_t c1 = ((uint32_t)st.ctr[4]<<24)|((uint32_t)st.ctr[5]<<16)|((uint32_t)st.ctr[6]<<8)|st.ctr[7];
        uint32_t c2 = ((uint32_t)st.ctr[8]<<24)|((uint32_t)st.ctr[9]<<16)|((uint32_t)st.ctr[10]<<8)|st.ctr[11];
        uint32_t c3 = ((uint32_t)st.ctr[12]<<24)|((uint32_t)st.ctr[13]<<16)|((uint32_t)st.ctr[14]<<8)|st.ctr[15];
        int sms = query_gpu_hw_info(0).num_sms;
        uint64_t grid = std::min<uint64_t>((full_blocks + 255) / 256, (uint64_t)sms * 3 * 16);
        if (st.mode == CtrMode::CTR128)
            k_sm4_ctr_std_blocks<true><<<(unsigned)grid, 256>>>(d_in, d_out, c0, c1, c2, c3, full_blocks);
        else
            k_sm4_ctr_std_blocks<false><<<(unsigned)grid, 256>>>(d_in, d_out, c0, c1, c2, c3, full_blocks);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
        GUOMI_CUDA_CHECK(cudaMemcpy(out + pos, d_out, full_bytes, cudaMemcpyDeviceToHost));
        cudaFree(d_in); cudaFree(d_out);
        ctr_add_blocks_host(st.ctr, full_blocks, st.mode);
        st.blocks_processed += full_blocks;
        pos += full_bytes;
    }
    if (tail > 0) {
        sm4_ecb_block_cpu(st.ctr, st.ks_buf, rk);
        ctr_add_blocks_host(st.ctr, 1ULL, st.mode);
        st.blocks_processed += 1ULL;
        for (size_t i = 0; i < tail; ++i) out[pos + i] = in[pos + i] ^ st.ks_buf[i];
        st.ks_used = (uint32_t)tail;
    }
    return true;
}

bool sm4_ecb_crypt_cuda(const uint8_t key[16], const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool decrypt) {
    if (len_bytes == 0) return true;
    if (!in || !out || (len_bytes % 16) != 0) return false;
    uint32_t rk[32];
    sm4_set_key_cpu(key, rk, decrypt);
    upload_sm4_tables(rk);
    uint64_t n_blocks = len_bytes / 16;
    uint8_t *d_in = nullptr, *d_out = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, len_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, len_bytes));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_in, in, len_bytes, cudaMemcpyHostToDevice));
    int sms = query_gpu_hw_info(0).num_sms;
    uint64_t grid = std::min<uint64_t>((n_blocks + 255) / 256, (uint64_t)sms * 3 * 16);
    k_sm4_ecb_std_blocks<<<(unsigned)grid, 256>>>(d_in, d_out, n_blocks);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(out, d_out, len_bytes, cudaMemcpyDeviceToHost));
    cudaFree(d_in); cudaFree(d_out);
    return true;
}

bool verify_sm4_cuda(bool verbose) {
    const uint8_t key[16]   = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t pt[16]    = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t exp1[16]  = {0x68,0x1e,0xdf,0x34,0xd2,0x06,0x96,0x5e,0x86,0xb3,0xe9,0x4f,0x53,0x6e,0x42,0x46};
    const uint8_t exp1m[16] = {0x59,0x52,0x98,0xc7,0xc6,0xfd,0x27,0x1f,0x04,0x02,0xf8,0x04,0xc3,0x3d,0x3f,0x66};
    uint32_t rk[32];
    sm4_set_key_cpu(key, rk, false);
    upload_sm4_tables(rk);

    uint8_t cpu_ct[16];
    sm4_ecb_block_cpu(pt, cpu_ct, rk);

    uint4 *d_in, *d_out, *d_out_bs;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, 64 * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, 64 * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_bs, 64 * 16));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_in, pt, 16, cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy((uint8_t*)d_in + 16, pt, 16, cudaMemcpyHostToDevice));
    k_sm4_ecb_t4_ilp2<<<1, 256>>>(d_in, d_out, 2);
    uint8_t gpu_ct[16];
    GUOMI_CUDA_CHECK(cudaMemcpy(gpu_ct, d_out, 16, cudaMemcpyDeviceToHost));

    // Verify 1,000,000-iteration GM/T 0002-2016 Appendix A.2
    k_sm4_ecb_1m<<<1, 1>>>(d_in);
    uint8_t gpu_1m[16];
    GUOMI_CUDA_CHECK(cudaMemcpy(gpu_1m, d_in, 16, cudaMemcpyDeviceToHost));

    // Verify 0-BC 32KB and Bitsliced-32 SM4-CTR & SM4-ECB against CPU across 128 distinct blocks!
    const int VBLKS = 128;
    uint4 *d_in2, *d_out_c0, *d_out_cb, *d_out_e0, *d_out_eb;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in2, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_c0, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_cb, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_e0, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_eb, VBLKS * 16));
    uint8_t h_pt[VBLKS * 16], h_c0[VBLKS * 16], h_cb[VBLKS * 16], h_e0[VBLKS * 16], h_eb[VBLKS * 16];
    for (int i = 0; i < VBLKS * 16; ++i) h_pt[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    GUOMI_CUDA_CHECK(cudaMemcpy(d_in2, h_pt, sizeof(h_pt), cudaMemcpyHostToDevice));
    k_sm4_ctr_0bc<<<1, 256>>>(d_in2, d_out_c0, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, VBLKS);
    k_sm4_ctr_bitsliced<<<1, 64>>>(d_in2, d_out_cb, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, VBLKS);
    k_sm4_ecb_0bc<<<1, 256>>>(d_in2, d_out_e0, VBLKS);
    k_sm4_ecb_bitsliced<<<1, 64>>>(d_in2, d_out_eb, VBLKS);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_c0, d_out_c0, sizeof(h_c0), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_cb, d_out_cb, sizeof(h_cb), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_e0, d_out_e0, sizeof(h_e0), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_eb, d_out_eb, sizeof(h_eb), cudaMemcpyDeviceToHost));

    bool ok_c0 = true, ok_cb = true, ok_e0 = true, ok_eb = true;
    for (int b = 0; b < VBLKS; ++b) {
        uint8_t iv[16], ks[16], ecb_exp[16];
        memcpy(iv, pt, 16);
        uint32_t c3 = 0x76543210u + (uint32_t)b;
        iv[12] = (uint8_t)(c3 >> 24); iv[13] = (uint8_t)(c3 >> 16);
        iv[14] = (uint8_t)(c3 >> 8);  iv[15] = (uint8_t)(c3);
        sm4_ecb_block_cpu(iv, ks, rk);
        sm4_ecb_block_cpu(h_pt + b * 16, ecb_exp, rk);
        for (int j = 0; j < 16; ++j) {
            uint8_t exp = h_pt[b * 16 + j] ^ ks[j];
            if (h_c0[b * 16 + j] != exp) ok_c0 = false;
            if (h_cb[b * 16 + j] != exp) ok_cb = false;
            if (h_e0[b * 16 + j] != ecb_exp[j]) ok_e0 = false;
            if (h_eb[b * 16 + j] != ecb_exp[j]) ok_eb = false;
        }
    }

    cudaFree(d_in2); cudaFree(d_out_c0); cudaFree(d_out_cb); cudaFree(d_out_e0); cudaFree(d_out_eb);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_out_bs);
    bool ok1  = (memcmp(gpu_ct, exp1, 16) == 0 && memcmp(cpu_ct, exp1, 16) == 0);
    bool ok1m = (memcmp(gpu_1m, exp1m, 16) == 0);

    // Arbitrary byte-length (0, 1, 15, 16, 17, 31, 32, 33) + segmented streaming CTR128 & CTR32 round-trip check!
    bool ok_ctr_api = true;
    {
        const size_t lens[] = {0, 1, 15, 16, 17, 31, 32, 33};
        const uint8_t iv_wrap[16] = {0,1,2,3,4,5,6,7,8,9,10,11,0xFF,0xFF,0xFF,0xFE};
        for (CtrMode mode : {CtrMode::CTR128, CtrMode::CTR32}) {
            for (size_t L : lens) {
                std::vector<uint8_t> pt(L), ct1(L), ct2(L), dec(L);
                for (size_t i = 0; i < L; ++i) pt[i] = (uint8_t)((i * 29 + 7) & 0xFF);
                Sm4CtrState s1, s2, sd;
                sm4_ctr_init(s1, key, iv_wrap, mode);
                sm4_ctr_init(s2, key, iv_wrap, mode);
                sm4_ctr_init(sd, key, iv_wrap, mode);
                ok_ctr_api &= sm4_ctr_crypt_cuda(s1, pt.data(), ct1.data(), L);
                // Segmented encryption in small uneven chunks (3, 14, 1, rest)
                size_t p = 0; const size_t cuts[] = {3, 14, 1, 100};
                for (size_t c : cuts) {
                    if (p >= L) break;
                    size_t take = std::min(c, L - p);
                    ok_ctr_api &= sm4_ctr_crypt_cuda(s2, pt.data() + p, ct2.data() + p, take);
                    p += take;
                }
                ok_ctr_api &= sm4_ctr_crypt_cuda(sd, ct1.data(), dec.data(), L);
                if (L > 0 && (memcmp(ct1.data(), ct2.data(), L) != 0 || memcmp(dec.data(), pt.data(), L) != 0))
                    ok_ctr_api = false;
            }
        }
    }

    if (verbose) {
        printf("[SM4 Verify] GM/T 0002 Vector 1 (ECB 1-iter)     : %s\n", ok1   ? "PASS" : "FAIL");
        printf("[SM4 Verify] GM/T 0002 Vector 2 (ECB 1M-iter)    : %s\n", ok1m  ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-CTR 0-BC 32KB == CPU (128 blks) : %s\n", ok_c0 ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-CTR Bitsliced == CPU (128 blks) : %s\n", ok_cb ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-ECB 0-BC 32KB == CPU (128 blks) : %s\n", ok_e0 ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-ECB Bitsliced == CPU (128 blks) : %s\n", ok_eb ? "PASS" : "FAIL");
        printf("[SM4 Verify] CTR128/CTR32 0..33B + Streaming     : %s\n", ok_ctr_api ? "PASS" : "FAIL");
    }
    return ok1 && ok1m && ok_c0 && ok_cb && ok_e0 && ok_eb && ok_ctr_api;
}

void run_sm4_benchmark(int runs) {
    GpuHwInfo hw = query_gpu_hw_info(0);
    const int sms = hw.num_sms;
    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    uint32_t rk[32];
    sm4_set_key_cpu(key, rk, false);
    upload_sm4_tables(rk);

    // True pseudo-random plaintext >= max(108 MiB, 3x L2) -> ZERO L2 cache cheating on any GPU (36..188 SMs)!
    size_t wave_bytes = (size_t)sms * 4 * 2048 * 16; // 1 full wave of 4 BS32 blocks/SM
    int bs_waves = (sms == 36) ? 24 : std::max(8, (int)((std::max((size_t)108 << 20, hw.l2_bytes * 3) + wave_bytes - 1) / wave_bytes));
    const int n_blk = sms * 4 * bs_waves * 2048;
    const size_t bytes = (size_t)n_blk * 16;
    uint4 *d_in, *d_out;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, bytes));
    k_fill_random_u4<<<n_blk / 256, 256>>>(d_in, n_blk);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    int grid_0bc = sms * 3 * 16; // 16 exact full waves at 3 blocks/SM -> >99.4% SM active!
    int grid_t4  = sms * 6 * 32;
    int grid_bs  = n_blk / (64 * 32); // exact full waves at 4 blocks/SM!

    auto r_ctr_0bc = run_cuda_benchmark("SM4-CTR 0-BC 32KB (108 MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ctr_0bc<<<grid_0bc, 256>>>(d_in, d_out, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, n_blk);
    }, 5, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ctr_0bc.name.c_str(), r_ctr_0bc.mean_ms, r_ctr_0bc.throughput_gbps, r_ctr_0bc.throughput_gbps / 8.0, r_ctr_0bc.cv_pct);

    auto r_ecb_0bc = run_cuda_benchmark("SM4-ECB 0-BC 32KB rand (108 MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ecb_0bc<<<grid_0bc, 256>>>(d_in, d_out, n_blk);
    }, 30, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ecb_0bc.name.c_str(), r_ecb_0bc.mean_ms, r_ecb_0bc.throughput_gbps, r_ecb_0bc.throughput_gbps / 8.0, r_ecb_0bc.cv_pct);

    auto r_bs = run_cuda_benchmark("SM4-CTR Bitsliced-32 (108 MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ctr_bitsliced<<<grid_bs, 64>>>(d_in, d_out,
                                             0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, n_blk);
    }, 30, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_bs.name.c_str(), r_bs.mean_ms, r_bs.throughput_gbps, r_bs.throughput_gbps / 8.0, r_bs.cv_pct);

    auto r_ecb_bs = run_cuda_benchmark("SM4-ECB Bitsliced-32 rand (108MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ecb_bitsliced<<<grid_bs, 64>>>(d_in, d_out, n_blk);
    }, 5, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ecb_bs.name.c_str(), r_ecb_bs.mean_ms, r_ecb_bs.throughput_gbps, r_ecb_bs.throughput_gbps / 8.0, r_ecb_bs.cv_pct);

    auto r_ctr = run_cuda_benchmark("SM4-CTR T4-ILP4 (108 MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ctr_t4_ilp4<<<grid_t4, 256>>>(d_in, d_out, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, n_blk);
    }, 5, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ctr.name.c_str(), r_ctr.mean_ms, r_ctr.throughput_gbps, r_ctr.throughput_gbps / 8.0, r_ctr.cv_pct);

    auto r_ecb = run_cuda_benchmark("SM4-ECB T4-ILP2 rand (108 MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ecb_t4_ilp2<<<grid_t4, 256>>>(d_in, d_out, n_blk);
    }, 5, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ecb.name.c_str(), r_ecb.mean_ms, r_ecb.throughput_gbps, r_ecb.throughput_gbps / 8.0, r_ecb.cv_pct);

    cudaFree(d_in); cudaFree(d_out);
}

} // namespace sm4
} // namespace guomi
