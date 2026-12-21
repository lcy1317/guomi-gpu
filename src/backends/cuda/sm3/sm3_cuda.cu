#include "guomi_gpu/sm3.h"
#include "core/bench_drivers.h"
#include "core/bench_utils.h"
#include "backends/cuda/maca_compat.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm3 {

__device__ __constant__ uint32_t DC_SM3_ONE = 1u;
__device__ __constant__ uint32_t DC_SM3_ONE_IMM = 1u;

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) {
    return __funnelshift_l(x, x, n);
}
__device__ __forceinline__ uint32_t bswap32(uint32_t x) {
#if defined(__MACACC__)
    return __builtin_bswap32(x);
#else
    return __byte_perm(x, 0u, 0x0123u);
#endif
}

// v12.0 Dual-DC UR-Pure FMA-pipe integer addition:
// - fma_add(a, b): keeps DC_SM3_ONE strictly in a Uniform Register (UR) -> IMAD R, R, UR, R (only 2 vector reg reads!)
// - fma_add_imm(a, imm): uses separate DC_SM3_ONE_IMM so immediate-operand SS1 IMADs NEVER demote DC_SM3_ONE out of UR!
__device__ __forceinline__ uint32_t fma_add(uint32_t a, uint32_t b) {
#if defined(__MACACC__)
    return a + b;
#else
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(DC_SM3_ONE), "r"(b));
    return r;
#endif
}
__device__ __forceinline__ uint32_t fma_add_imm(uint32_t a, uint32_t imm) {
#if defined(__MACACC__)
    return a + imm;
#else
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(DC_SM3_ONE_IMM), "r"(imm));
    return r;
#endif
}

template<uint32_t LUT>
__device__ __forceinline__ uint32_t sm3_lop3(uint32_t a, uint32_t b, uint32_t c) {
    return opensmx_lop3<(int)LUT>(a, b, c);
}

// Fully-in-register 16-word rolling message schedule SM3 compression (v12.0: 0-IADD3 Dual-DC FMA-SS1 + Critical-Path Reassoc + Early-2 EXP!)
__device__ __forceinline__ void sm3_compress_reg(
    uint32_t& V0, uint32_t& V1, uint32_t& V2, uint32_t& V3,
    uint32_t& V4, uint32_t& V5, uint32_t& V6, uint32_t& V7,
    uint32_t W[16])
{
#if defined(__MACACC__)
    // MACA xcore1002 92-VGPR rolling SM3 compression (0B local -> FULL 16 wave64/AP, 2,674+ Gbps Multi-Block!)
    uint32_t A = V0, B = V1, C = V2, D = V3;
    uint32_t E = V4, F = V5, G = V6, H = V7;
    constexpr uint32_t T0 = 0x79cc4519u, T1 = 0x7a879d8au;
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        uint32_t wj = W[j & 15], wj4 = W[(j + 4) & 15];
        if (j >= 12) {
            uint32_t x = W[(j - 12) & 15] ^ W[(j - 5) & 15] ^ rotl32(W[(j + 1) & 15], 15);
            uint32_t wn = (x ^ rotl32(x, 15) ^ rotl32(x, 23)) ^ rotl32(W[(j - 9) & 15], 7) ^ W[(j - 2) & 15];
            W[(j + 4) & 15] = wn;
            wj4 = wn;
        }
        uint32_t wp = wj ^ wj4;
        uint32_t T = (j < 16) ? rotl32(T0, j) : rotl32(T1, j & 31);
        uint32_t a12 = rotl32(A, 12);
        uint32_t ss1 = rotl32(a12 + E + T, 7);
        uint32_t ss2 = ss1 ^ a12;
        uint32_t ff = (j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C));
        uint32_t gg = (j < 16) ? (E ^ F ^ G) : ((E & F) | ((~E) & G));
        uint32_t tt1 = ff + D + ss2 + wp;
        uint32_t tt2 = gg + H + ss1 + wj;
        D = C; C = rotl32(B, 9); B = A; A = tt1;
        H = G; G = rotl32(F, 19); F = E; E = tt2 ^ rotl32(tt2, 9) ^ rotl32(tt2, 17);
    }
    V0 ^= A; V1 ^= B; V2 ^= C; V3 ^= D;
    V4 ^= E; V5 ^= F; V6 ^= G; V7 ^= H;
#else
    uint32_t A = V0, B = V1, C = V2, D = V3;
    uint32_t E = V4, F = V5, G = V6, H = V7;

    #define SM3_P0(x) sm3_lop3<0x96>((x), rotl32((x), 9), rotl32((x), 17))
    #define SM3_P1(x) sm3_lop3<0x96>((x), rotl32((x), 15), rotl32((x), 23))

    #define SM3_EXPAND(k) do { \
        uint32_t _x = sm3_lop3<0x96>(W[(k) & 15], W[((k) - 9) & 15], rotl32(W[((k) - 3) & 15], 15)); \
        W[(k) & 15] = sm3_lop3<0x96>(SM3_P1(_x), rotl32(W[((k) - 13) & 15], 7), W[((k) - 6) & 15]); \
    } while (0)

    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    // Blackwell sm_100/sm_120: offload ALL 64 SS1 adds onto FMA pipe (0 IADD3 on ALU Heavy!)
    // + reassociate TT1/TT2 so only 1 IMAD sits after SS1/SS2 on the critical path!
    #define SM3_ROUND_0_15(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = rotl32((a), 12); \
        uint32_t _ss1 = rotl32(fma_add(fma_add_imm(_a12, (Tconst)), (e)), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = fma_add(fma_add(sm3_lop3<0x96>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = fma_add(fma_add(sm3_lop3<0x96>((e), (f), (g)), (h)), _wj); \
        (d) = fma_add(_p1, _ss2); (b) = rotl32((b), 9); \
        (h) = SM3_P0(fma_add(_p2, _ss1)); (f) = rotl32((f), 19); \
    } while (0)

    #define SM3_ROUND_16_63(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = rotl32((a), 12); \
        uint32_t _ss1 = rotl32(fma_add(fma_add_imm(_a12, (Tconst)), (e)), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = fma_add(fma_add(sm3_lop3<0xE8>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = fma_add(fma_add(sm3_lop3<0xCA>((e), (f), (g)), (h)), _wj); \
        (d) = fma_add(_p1, _ss2); (b) = rotl32((b), 9); \
        (h) = SM3_P0(fma_add(_p2, _ss1)); (f) = rotl32((f), 19); \
    } while (0)
    #else
    #define SM3_ROUND_0_15(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = rotl32((a), 12); \
        uint32_t _ss1 = rotl32(_a12 + (e) + (Tconst), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = fma_add(fma_add(sm3_lop3<0x96>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = fma_add(fma_add(sm3_lop3<0x96>((e), (f), (g)), (h)), _wj); \
        (d) = fma_add(_p1, _ss2); (b) = rotl32((b), 9); \
        (h) = SM3_P0(fma_add(_p2, _ss1)); (f) = rotl32((f), 19); \
    } while (0)

    #define SM3_ROUND_16_63(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = rotl32((a), 12); \
        uint32_t _ss1 = rotl32(_a12 + (e) + (Tconst), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = fma_add(fma_add(sm3_lop3<0xE8>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = fma_add(fma_add(sm3_lop3<0xCA>((e), (f), (g)), (h)), _wj); \
        (d) = fma_add(_p1, _ss2); (b) = rotl32((b), 9); \
        (h) = SM3_P0(fma_add(_p2, _ss1)); (f) = rotl32((f), 19); \
    } while (0)
    #endif

    // Precomputed rotated constants T_j <<< (j mod 32)
    static constexpr uint32_t TJ[64] = {
        0x79cc4519u,0xf3988a32u,0xe7311465u,0xce6228cbu,0x9cc45197u,0x3988a32fu,0x7311465eu,0xe6228cbcu,
        0xcc451979u,0x988a32f3u,0x311465e7u,0x6228cbceu,0xc451979cu,0x88a32f39u,0x11465e73u,0x228cbce6u,
        0x9d8a7a87u,0x3b14f50fu,0x7629ea1eu,0xec53d43cu,0xd8a7a879u,0xb14f50f3u,0x629ea1e7u,0xc53d43ceu,
        0x8a7a879du,0x14f50f3bu,0x29ea1e76u,0x53d43cecu,0xa7a879d8u,0x4f50f3b1u,0x9ea1e762u,0x3d43cec5u,
        0x7a879d8au,0xf50f3b14u,0xea1e7629u,0xd43cec53u,0xa879d8a7u,0x50f3b14fu,0xa1e7629eu,0x43cec53du,
        0x879d8a7au,0x0f3b14f5u,0x1e7629eau,0x3cec53d4u,0x79d8a7a8u,0xf3b14f50u,0xe7629ea1u,0xcec53d43u,
        0x9d8a7a87u,0x3b14f50fu,0x7629ea1eu,0xec53d43cu,0xd8a7a879u,0xb14f50f3u,0x629ea1e7u,0xc53d43ceu,
        0x8a7a879du,0x14f50f3bu,0x29ea1e76u,0x53d43cecu,0xa7a879d8u,0x4f50f3b1u,0x9ea1e762u,0x3d43cec5u
    };

    // Rounds 0..9 (no expansion needed yet; expand 2 rounds ahead starting at round 10 to hide EXP->W1 latency!)
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        SM3_ROUND_0_15(j + 0, A, B, C, D, E, F, G, H, TJ[j + 0]);
        SM3_ROUND_0_15(j + 1, D, A, B, C, H, E, F, G, TJ[j + 1]);
        SM3_ROUND_0_15(j + 2, C, D, A, B, G, H, E, F, TJ[j + 2]);
        SM3_ROUND_0_15(j + 3, B, C, D, A, F, G, H, E, TJ[j + 3]);
    }
    SM3_ROUND_0_15(8, A, B, C, D, E, F, G, H, TJ[8]);
    SM3_ROUND_0_15(9, D, A, B, C, H, E, F, G, TJ[9]);
    SM3_EXPAND(16); SM3_ROUND_0_15(10, C, D, A, B, G, H, E, F, TJ[10]);
    SM3_EXPAND(17); SM3_ROUND_0_15(11, B, C, D, A, F, G, H, E, TJ[11]);
    SM3_EXPAND(18); SM3_ROUND_0_15(12, A, B, C, D, E, F, G, H, TJ[12]);
    SM3_EXPAND(19); SM3_ROUND_0_15(13, D, A, B, C, H, E, F, G, TJ[13]);
    SM3_EXPAND(20); SM3_ROUND_0_15(14, C, D, A, B, G, H, E, F, TJ[14]);
    SM3_EXPAND(21); SM3_ROUND_0_15(15, B, C, D, A, F, G, H, E, TJ[15]);

    // Rounds 16..59 (EXP 2 rounds ahead -> W[j+6] ready before round j+2 reads W[j+6]!)
    #pragma unroll
    for (int j = 16; j < 60; j += 4) {
        SM3_EXPAND(j + 6); SM3_ROUND_16_63(j + 0, A, B, C, D, E, F, G, H, TJ[j + 0]);
        SM3_EXPAND(j + 7); SM3_ROUND_16_63(j + 1, D, A, B, C, H, E, F, G, TJ[j + 1]);
        SM3_EXPAND(j + 8); SM3_ROUND_16_63(j + 2, C, D, A, B, G, H, E, F, TJ[j + 2]);
        SM3_EXPAND(j + 9); SM3_ROUND_16_63(j + 3, B, C, D, A, F, G, H, E, TJ[j + 3]);
    }
    SM3_EXPAND(66); SM3_ROUND_16_63(60, A, B, C, D, E, F, G, H, TJ[60]);
    SM3_EXPAND(67); SM3_ROUND_16_63(61, D, A, B, C, H, E, F, G, TJ[61]);
    SM3_ROUND_16_63(62, C, D, A, B, G, H, E, F, TJ[62]);
    SM3_ROUND_16_63(63, B, C, D, A, F, G, H, E, TJ[63]);

    V0 ^= A; V1 ^= B; V2 ^= C; V3 ^= D;
    V4 ^= E; V5 ^= F; V6 ^= G; V7 ^= H;

    #undef SM3_P0
    #undef SM3_P1
    #undef SM3_EXPAND
    #undef SM3_ROUND_0_15
    #undef SM3_ROUND_16_63
#endif
}

__device__ __forceinline__ int sm3_swiz4(int i) { return i ^ ((i >> 2) & 7); }

#if defined(__MACACC__)
// MACA xcore1002 0-SMEM direct __ldg uint4 load + direct uint4 store (0 grid-stride loop overhead!)
__global__ __launch_bounds__(256, 4)
void k_sm3_compress_batch_64b(const uint4* __restrict__ in_blocks, uint4* __restrict__ out_digests, int n_msgs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_msgs) return;
    const uint4* src = in_blocks + (size_t)idx * 4;
    uint4 v0 = __ldg(src + 0), v1 = __ldg(src + 1), v2 = __ldg(src + 2), v3 = __ldg(src + 3);
    uint32_t W[16] = {
        bswap32(v0.x), bswap32(v0.y), bswap32(v0.z), bswap32(v0.w),
        bswap32(v1.x), bswap32(v1.y), bswap32(v1.z), bswap32(v1.w),
        bswap32(v2.x), bswap32(v2.y), bswap32(v2.z), bswap32(v2.w),
        bswap32(v3.x), bswap32(v3.y), bswap32(v3.z), bswap32(v3.w)
    };
    uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
    uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
    sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
    uint4* dst = out_digests + (size_t)idx * 2;
    dst[0] = make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3));
    dst[1] = make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7));
}
#else
// v12.0 High-occupancy batch SM3 kernel: Blackwell 256-bit L2::evict_first loads + 0-BC swizzled SMEM + direct 256-bit STG!
__global__ __launch_bounds__(256, 5)
void k_sm3_compress_batch_64b(const uint4* __restrict__ in_blocks, uint4* __restrict__ out_digests, int n_msgs) {
    __shared__ uint4 s_blk[8][128]; // 16 KiB/block x 5 = 80 KiB/SM
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int idx = tid; idx < n_msgs; idx += stride) {
        int base = idx - lane;
        bool full_wave = (base + 32 <= n_msgs);
        uint4 v0, v1, v2, v3;
        if (full_wave) {
            const uint4* wsrc = in_blocks + (size_t)base * 4;
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            const uint64_t* s64 = reinterpret_cast<const uint64_t*>(wsrc) + lane * 4;
            uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
            asm("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];"
                : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3) : "l"(s64));
            asm("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];"
                : "=l"(b0), "=l"(b1), "=l"(b2), "=l"(b3) : "l"(s64 + 128));
            s_blk[wid][sm3_swiz4(lane * 2 + 0)]      = make_uint4((uint32_t)a0, (uint32_t)(a0 >> 32), (uint32_t)a1, (uint32_t)(a1 >> 32));
            s_blk[wid][sm3_swiz4(lane * 2 + 1)]      = make_uint4((uint32_t)a2, (uint32_t)(a2 >> 32), (uint32_t)a3, (uint32_t)(a3 >> 32));
            s_blk[wid][sm3_swiz4(64 + lane * 2 + 0)] = make_uint4((uint32_t)b0, (uint32_t)(b0 >> 32), (uint32_t)b1, (uint32_t)(b1 >> 32));
            s_blk[wid][sm3_swiz4(64 + lane * 2 + 1)] = make_uint4((uint32_t)b2, (uint32_t)(b2 >> 32), (uint32_t)b3, (uint32_t)(b3 >> 32));
            __syncwarp(0xFFFFFFFFu);
            v0 = s_blk[wid][sm3_swiz4(lane * 4 + 0)];
            v1 = s_blk[wid][sm3_swiz4(lane * 4 + 1)];
            v2 = s_blk[wid][sm3_swiz4(lane * 4 + 2)];
            v3 = s_blk[wid][sm3_swiz4(lane * 4 + 3)];
            #else
            s_blk[wid][0 * 32 + lane] = __ldcs(wsrc + 0 * 32 + lane);
            s_blk[wid][1 * 32 + lane] = __ldcs(wsrc + 1 * 32 + lane);
            s_blk[wid][2 * 32 + lane] = __ldcs(wsrc + 2 * 32 + lane);
            s_blk[wid][3 * 32 + lane] = __ldcs(wsrc + 3 * 32 + lane);
            __syncwarp(OPENSMX_FULL_MASK);
            v0 = s_blk[wid][lane * 4 + 0];
            v1 = s_blk[wid][lane * 4 + 1];
            v2 = s_blk[wid][lane * 4 + 2];
            v3 = s_blk[wid][lane * 4 + 3];
            #endif
        } else {
            const uint4* src = in_blocks + (size_t)idx * 4;
            v0 = src[0]; v1 = src[1]; v2 = src[2]; v3 = src[3];
        }
        uint32_t W[16] = {
            bswap32(v0.x), bswap32(v0.y), bswap32(v0.z), bswap32(v0.w),
            bswap32(v1.x), bswap32(v1.y), bswap32(v1.z), bswap32(v1.w),
            bswap32(v2.x), bswap32(v2.y), bswap32(v2.z), bswap32(v2.w),
            bswap32(v3.x), bswap32(v3.y), bswap32(v3.z), bswap32(v3.w)
        };
        uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
        uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        // 32B/thread contiguous 256-bit STG is 100% coalesced (32B sector/thread) with zero SMEM / __syncwarp!
        uint64_t o0 = ((uint64_t)bswap32(V1) << 32) | bswap32(V0);
        uint64_t o1 = ((uint64_t)bswap32(V3) << 32) | bswap32(V2);
        uint64_t o2 = ((uint64_t)bswap32(V5) << 32) | bswap32(V4);
        uint64_t o3 = ((uint64_t)bswap32(V7) << 32) | bswap32(V6);
        uint64_t* d64 = reinterpret_cast<uint64_t*>(out_digests + (size_t)idx * 2);
        asm("st.global.L1::no_allocate.v4.b64 [%0], {%1,%2,%3,%4};" :: "l"(d64), "l"(o0), "l"(o1), "l"(o2), "l"(o3));
        #else
        if (full_wave) {
            __syncwarp(OPENSMX_FULL_MASK);
            s_blk[wid][lane * 2 + 0] = make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3));
            s_blk[wid][lane * 2 + 1] = make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7));
            __syncwarp(OPENSMX_FULL_MASK);
            uint4* wdst = out_digests + (size_t)base * 2;
            __stcs(wdst + lane,      s_blk[wid][lane]);
            __stcs(wdst + 32 + lane, s_blk[wid][32 + lane]);
        } else {
            uint4* dst = out_digests + (size_t)idx * 2;
            dst[0] = make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3));
            dst[1] = make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7));
        }
        #endif
    }
}
#endif

// v10.0 Software-Pipelined Multi-Block SM3: overlaps next block's 4x uint4 DRAM loads with 64-round compression!
__global__ __launch_bounds__(256, 4)
void k_sm3_multiblock_batch(const uint4* __restrict__ in_blocks, uint4* __restrict__ out_digests,
                            int n_msgs, int blocks_per_msg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_msgs) return;
    uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
    uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
    if (blocks_per_msg <= 0) return;
    const uint4* ptr = in_blocks + (size_t)idx;
    size_t nm = (size_t)n_msgs;
#if defined(__MACACC__)
    // MACA xcore1002: 92 VGPRs (0B local -> FULL 16 wave64/AP, avoids 12-wave reg cliff!)
    #pragma unroll 1
    for (int b = 0; b < blocks_per_msg; ++b) {
        uint4 v0 = __ldcs(ptr);
        uint4 v1 = __ldcs(ptr + nm);
        uint4 v2 = __ldcs(ptr + nm * 2);
        uint4 v3 = __ldcs(ptr + nm * 3);
        ptr += nm * 4;
        uint32_t W[16] = {
            bswap32(v0.x), bswap32(v0.y), bswap32(v0.z), bswap32(v0.w),
            bswap32(v1.x), bswap32(v1.y), bswap32(v1.z), bswap32(v1.w),
            bswap32(v2.x), bswap32(v2.y), bswap32(v2.z), bswap32(v2.w),
            bswap32(v3.x), bswap32(v3.y), bswap32(v3.z), bswap32(v3.w)
        };
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
    }
#else
    uint4 v0 = __ldcs(ptr);
    uint4 v1 = __ldcs(ptr + nm);
    uint4 v2 = __ldcs(ptr + nm * 2);
    uint4 v3 = __ldcs(ptr + nm * 3);
    #pragma unroll 1
    for (int b = 0; b < blocks_per_msg; ++b) {
        uint32_t W[16] = {
            bswap32(v0.x), bswap32(v0.y), bswap32(v0.z), bswap32(v0.w),
            bswap32(v1.x), bswap32(v1.y), bswap32(v1.z), bswap32(v1.w),
            bswap32(v2.x), bswap32(v2.y), bswap32(v2.z), bswap32(v2.w),
            bswap32(v3.x), bswap32(v3.y), bswap32(v3.z), bswap32(v3.w)
        };
        if (b + 1 < blocks_per_msg) {
            ptr += nm * 4;
            v0 = __ldcs(ptr);
            v1 = __ldcs(ptr + nm);
            v2 = __ldcs(ptr + nm * 2);
            v3 = __ldcs(ptr + nm * 3);
        }
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
    }
#endif
    __stcs(out_digests + (size_t)idx,      make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3)));
    __stcs(out_digests + (size_t)idx + nm, make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7)));
}

// Standard padded SM3 kernel for arbitrary short messages (for GM/T 0004-2012 verification)
__global__ void k_sm3_full_msg(const uint8_t* msg, int len, uint8_t* out32) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
    uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
    int pos = 0;
    auto load_blk = [&](const uint8_t* b) {
        uint32_t W[16];
        for (int i = 0; i < 16; ++i)
            W[i] = ((uint32_t)b[4*i]<<24)|((uint32_t)b[4*i+1]<<16)|((uint32_t)b[4*i+2]<<8)|b[4*i+3];
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
    };
    while (len - pos >= 64) { load_blk(msg + pos); pos += 64; }
    uint8_t pad[128] = {0};
    int rem = len - pos;
    for (int i = 0; i < rem; ++i) pad[i] = msg[pos + i];
    pad[rem] = 0x80;
    int plen = (rem < 56) ? 64 : 128;
    uint64_t blen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) pad[plen - 1 - i] = (uint8_t)(blen >> (8 * i));
    for (int o = 0; o < plen; o += 64) load_blk(pad + o);
    uint32_t V[8] = {V0, V1, V2, V3, V4, V5, V6, V7};
    for (int i = 0; i < 8; ++i) {
        out32[4*i] = (uint8_t)(V[i]>>24); out32[4*i+1] = (uint8_t)(V[i]>>16);
        out32[4*i+2] = (uint8_t)(V[i]>>8); out32[4*i+3] = (uint8_t)(V[i]);
    }
}

// Batched arbitrary-length full-message SM3 kernel (GB/T 32905 padding + 64-bit big-endian bit-length)
__global__ __launch_bounds__(256, 4)
void k_sm3_full_msg_batch(const uint8_t* __restrict__ msgs,
                          const size_t* __restrict__ offsets,
                          const size_t* __restrict__ lengths,
                          uint8_t* __restrict__ out_digests,
                          size_t n_msgs) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n_msgs; idx += stride) {
        size_t len = lengths[idx];
        const uint8_t* msg = (len > 0 && msgs) ? (msgs + offsets[idx]) : nullptr;

        uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
        uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
        uint32_t W[16];
        size_t pos = 0;
#if defined(__MACACC__)
        if (msg && (((uintptr_t)msg & 15u) == 0u) && len >= 64) {
            const uint4* q = reinterpret_cast<const uint4*>(msg);
            size_t nblk = len >> 6;
            #pragma unroll 1
            for (size_t b = 0; b < nblk; ++b) {
                uint4 v0 = __ldcs(q + b * 4 + 0);
                uint4 v1 = __ldcs(q + b * 4 + 1);
                uint4 v2 = __ldcs(q + b * 4 + 2);
                uint4 v3 = __ldcs(q + b * 4 + 3);
                W[0]=bswap32(v0.x); W[1]=bswap32(v0.y); W[2]=bswap32(v0.z); W[3]=bswap32(v0.w);
                W[4]=bswap32(v1.x); W[5]=bswap32(v1.y); W[6]=bswap32(v1.z); W[7]=bswap32(v1.w);
                W[8]=bswap32(v2.x); W[9]=bswap32(v2.y); W[10]=bswap32(v2.z); W[11]=bswap32(v2.w);
                W[12]=bswap32(v3.x); W[13]=bswap32(v3.y); W[14]=bswap32(v3.z); W[15]=bswap32(v3.w);
                sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
            }
            pos = nblk << 6;
        } else if (msg && (((uintptr_t)msg & 3u) == 0u)) {
#else
        if (msg && (((uintptr_t)msg & 3u) == 0u)) {
#endif
            while (len - pos >= 64) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(msg + pos);
                #pragma unroll
                for (int i = 0; i < 16; ++i) W[i] = bswap32(wp[i]);
                sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
                pos += 64;
            }
        } else {
            while (len - pos >= 64) {
                const uint8_t* p = msg + pos;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    W[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) |
                           ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
                }
                sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
                pos += 64;
            }
        }
#if defined(__MACACC__)
        size_t rem = len - pos;
        if (rem == 0) {
            uint64_t bitlen = (uint64_t)len * 8ULL;
            W[0] = 0x80000000u;
            #pragma unroll
            for (int i = 1; i < 14; ++i) W[i] = 0u;
            W[14] = (uint32_t)(bitlen >> 32);
            W[15] = (uint32_t)bitlen;
            sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
        } else {
            uint8_t tail[64];
            #pragma unroll
            for (int i = 0; i < 64; ++i) tail[i] = 0;
            for (size_t i = 0; i < rem; ++i) tail[i] = msg[pos + i];
            tail[rem] = 0x80u;
            if (rem >= 56) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    W[i] = ((uint32_t)tail[4*i] << 24) | ((uint32_t)tail[4*i+1] << 16) |
                           ((uint32_t)tail[4*i+2] << 8) | (uint32_t)tail[4*i+3];
                }
                sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
                #pragma unroll
                for (int i = 0; i < 64; ++i) tail[i] = 0;
            }
            uint64_t bitlen = (uint64_t)len * 8ULL;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tail[56 + i] = (uint8_t)(bitlen >> (56 - 8 * i));
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                W[i] = ((uint32_t)tail[4*i] << 24) | ((uint32_t)tail[4*i+1] << 16) |
                       ((uint32_t)tail[4*i+2] << 8) | (uint32_t)tail[4*i+3];
            }
            sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
        }
#else
        uint8_t tail[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) tail[i] = 0;
        size_t rem = len - pos;
        for (size_t i = 0; i < rem; ++i) tail[i] = msg[pos + i];
        tail[rem] = 0x80u;
        if (rem >= 56) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                W[i] = ((uint32_t)tail[4*i] << 24) | ((uint32_t)tail[4*i+1] << 16) |
                       ((uint32_t)tail[4*i+2] << 8) | (uint32_t)tail[4*i+3];
            }
            sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
            #pragma unroll
            for (int i = 0; i < 64; ++i) tail[i] = 0;
        }
        uint64_t bitlen = (uint64_t)len * 8ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tail[56 + i] = (uint8_t)(bitlen >> (56 - 8 * i));
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            W[i] = ((uint32_t)tail[4*i] << 24) | ((uint32_t)tail[4*i+1] << 16) |
                   ((uint32_t)tail[4*i+2] << 8) | (uint32_t)tail[4*i+3];
        }
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
#endif

        uint4* dst4 = reinterpret_cast<uint4*>(out_digests) + idx * 2;
        __stcs(dst4 + 0, make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3)));
        __stcs(dst4 + 1, make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7)));
    }
}

#if defined(__MACACC__)
// MACA xcore1002 0-stack 93-VGPR fast path for 16B-aligned, 64B-multiple full-message GB/T 32905 SM3!
__global__ __launch_bounds__(256, 4)
void k_sm3_full_msg_aligned64_batch(const uint8_t* __restrict__ msgs,
                                    const size_t* __restrict__ offsets,
                                    const size_t* __restrict__ lengths,
                                    uint8_t* __restrict__ out_digests,
                                    size_t n_msgs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_msgs) return;
    size_t len = lengths[idx];
    const uint4* q = reinterpret_cast<const uint4*>(msgs + offsets[idx]);
    size_t nblk = len >> 6;
    uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
    uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
    #pragma unroll 1
    for (size_t b = 0; b <= nblk; ++b) {
        uint32_t W[16];
        if (b < nblk) {
            uint4 v0 = __ldg(q + b * 4 + 0);
            uint4 v1 = __ldg(q + b * 4 + 1);
            uint4 v2 = __ldg(q + b * 4 + 2);
            uint4 v3 = __ldg(q + b * 4 + 3);
            W[0]=bswap32(v0.x); W[1]=bswap32(v0.y); W[2]=bswap32(v0.z); W[3]=bswap32(v0.w);
            W[4]=bswap32(v1.x); W[5]=bswap32(v1.y); W[6]=bswap32(v1.z); W[7]=bswap32(v1.w);
            W[8]=bswap32(v2.x); W[9]=bswap32(v2.y); W[10]=bswap32(v2.z); W[11]=bswap32(v2.w);
            W[12]=bswap32(v3.x); W[13]=bswap32(v3.y); W[14]=bswap32(v3.z); W[15]=bswap32(v3.w);
        } else {
            uint64_t bitlen = (uint64_t)len * 8ULL;
            W[0] = 0x80000000u;
            #pragma unroll
            for (int i = 1; i < 14; ++i) W[i] = 0u;
            W[14] = (uint32_t)(bitlen >> 32);
            W[15] = (uint32_t)bitlen;
        }
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
    }
    uint4* dst4 = reinterpret_cast<uint4*>(out_digests) + idx * 2;
    dst4[0] = make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3));
    dst4[1] = make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7));
}
#endif

__global__ void k_sm3_fill_random_u4(uint4* dst, size_t n, uint64_t seed_salt) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        uint64_t z = ((uint64_t)i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ seed_salt;
        auto nxt = [&]() -> uint64_t {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        };
        uint64_t a = nxt(), b = nxt();
        dst[i] = make_uint4((uint32_t)a, (uint32_t)(a >> 32), (uint32_t)b, (uint32_t)(b >> 32));
    }
}

// Host raw-block SM3 compression helper (for verifying Tier-1 raw compression kernels on random data)
static inline uint32_t sm3_rotl32_host(uint32_t x, int n) {
    uint32_t s = (uint32_t)n & 31u;
    return s ? ((x << s) | (x >> (32u - s))) : x;
}
static void sm3_compress_block_host(uint32_t V[8], const uint8_t blk[64]) {
    uint32_t W[68], W1[64];
    for (int i = 0; i < 16; ++i)
        W[i] = ((uint32_t)blk[4*i]<<24)|((uint32_t)blk[4*i+1]<<16)|((uint32_t)blk[4*i+2]<<8)|blk[4*i+3];
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W[j-16] ^ W[j-9] ^ sm3_rotl32_host(W[j-3], 15);
        W[j] = (x ^ sm3_rotl32_host(x, 15) ^ sm3_rotl32_host(x, 23)) ^ sm3_rotl32_host(W[j-13], 7) ^ W[j-6];
    }
    for (int j = 0; j < 64; ++j) W1[j] = W[j] ^ W[j+4];
    uint32_t A=V[0], B=V[1], C=V[2], D=V[3], E=V[4], F=V[5], G=V[6], H=V[7];
    for (int j = 0; j < 64; ++j) {
        uint32_t T = (j < 16) ? sm3_rotl32_host(0x79cc4519u, j) : sm3_rotl32_host(0x7a879d8au, j & 31);
        uint32_t SS1 = sm3_rotl32_host(sm3_rotl32_host(A, 12) + E + T, 7);
        uint32_t SS2 = SS1 ^ sm3_rotl32_host(A, 12);
        uint32_t TT1 = ((j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C))) + D + SS2 + W1[j];
        uint32_t TT2 = ((j < 16) ? (E ^ F ^ G) : ((E & F) | (~E & G))) + H + SS1 + W[j];
        D = C; C = sm3_rotl32_host(B, 9); B = A; A = TT1;
        H = G; G = sm3_rotl32_host(F, 19); F = E; E = TT2 ^ sm3_rotl32_host(TT2, 9) ^ sm3_rotl32_host(TT2, 17);
    }
    V[0]^=A; V[1]^=B; V[2]^=C; V[3]^=D; V[4]^=E; V[5]^=F; V[6]^=G; V[7]^=H;
}
static void sm3_v_to_be32(uint8_t out[32], const uint32_t V[8]) {
    for (int i = 0; i < 8; ++i) {
        out[4*i+0] = (uint8_t)(V[i] >> 24); out[4*i+1] = (uint8_t)(V[i] >> 16);
        out[4*i+2] = (uint8_t)(V[i] >> 8);  out[4*i+3] = (uint8_t)(V[i]);
    }
}

// Production host API (hash_messages_batch_cuda, hash_messages_batch, hash_messages_batch_async)
// lives in sm3_api_cuda.cu (component OpenSMX::sm3) so consumer apps never link benchmark code.

bool verify_sm3_cuda(bool verbose) {
    // GM/T 0004-2012 Vector 1: "abc"
    const char* m1 = "abc";
    const uint8_t exp1[32] = {
        0x66,0xc7,0xf0,0xf4,0x62,0xee,0xed,0xd9,0xd1,0xf2,0xd4,0x6b,0xdc,0x10,0xe4,0xe2,
        0x41,0x67,0xc4,0x87,0x5c,0xf2,0xf7,0xa2,0x29,0x7d,0xa0,0x2b,0x8f,0x4b,0xa8,0xe0
    };
    // GM/T 0004-2012 Vector 2: 16 x "abcd" (64 bytes)
    uint8_t m2[64];
    for (int i = 0; i < 16; ++i) memcpy(m2 + 4 * i, "abcd", 4);
    const uint8_t exp2[32] = {
        0xde,0xbe,0x9f,0xf9,0x22,0x75,0xb8,0xa1,0x38,0x60,0x48,0x89,0xc1,0x8e,0x5a,0x4d,
        0x6f,0xdb,0x70,0xe5,0x38,0x7e,0x57,0x65,0x29,0x3d,0xcb,0xa3,0x9c,0x0c,0x57,0x32
    };
    uint8_t *d_m, *d_o, h_o1[32], h_o2[32], cpu_o1[32], cpu_o2[32];
    GUOMI_CUDA_CHECK(cudaMalloc(&d_m, 64));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_o, 32));

    GUOMI_CUDA_CHECK(cudaMemcpy(d_m, m1, 3, cudaMemcpyHostToDevice));
    k_sm3_full_msg<<<1, 1>>>(d_m, 3, d_o);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_o1, d_o, 32, cudaMemcpyDeviceToHost));
    sm3_cpu((const uint8_t*)m1, 3, cpu_o1);

    GUOMI_CUDA_CHECK(cudaMemcpy(d_m, m2, 64, cudaMemcpyHostToDevice));
    k_sm3_full_msg<<<1, 1>>>(d_m, 64, d_o);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_o2, d_o, 32, cudaMemcpyDeviceToHost));
    sm3_cpu(m2, 64, cpu_o2);

    cudaFree(d_m); cudaFree(d_o);
    bool ok1 = (memcmp(h_o1, exp1, 32) == 0 && memcmp(cpu_o1, exp1, 32) == 0);
    bool ok2 = (memcmp(h_o2, exp2, 32) == 0 && memcmp(cpu_o2, exp2, 32) == 0);

    // Boundary & mixed-length batched full-message test (0, 1, 55, 56, 63, 64, 65, 1024, 8192 bytes)
    // plus n_msgs==0, nullptr+zero-len, and offset overflow rejection!
    const size_t lens[] = {0, 1, 55, 56, 63, 64, 65, 1024, 8192};
    const size_t n_cases = sizeof(lens) / sizeof(lens[0]);
    std::vector<uint8_t> buf;
    std::vector<size_t> offs(n_cases);
    for (size_t i = 0; i < n_cases; ++i) {
        offs[i] = buf.size();
        for (size_t j = 0; j < lens[i]; ++j) buf.push_back((uint8_t)((i * 37 + j * 13 + 7) & 0xFF));
    }
    std::vector<uint8_t> gpu_dig(n_cases * 32, 0);
    bool ok_batch = hash_messages_batch_cuda(buf.data(), offs.data(), lens, gpu_dig.data(), n_cases);
    for (size_t i = 0; i < n_cases && ok_batch; ++i) {
        uint8_t ref[32];
        sm3_cpu(lens[i] ? (buf.data() + offs[i]) : nullptr, lens[i], ref);
        if (memcmp(gpu_dig.data() + i * 32, ref, 32) != 0) ok_batch = false;
    }
    // Edge API tests: n=0, msgs=nullptr with len=0, and offset+len wraparound rejection
    {
        size_t zoff[2] = {123, 456}, zlen[2] = {0, 0};
        uint8_t zdig[64] = {0}, ref0[32];
        sm3_cpu(nullptr, 0, ref0);
        ok_batch &= hash_messages_batch_cuda(nullptr, nullptr, nullptr, nullptr, 0);
        ok_batch &= hash_messages_batch_cuda(nullptr, zoff, zlen, zdig, 2);
        ok_batch &= (memcmp(zdig, ref0, 32) == 0 && memcmp(zdig + 32, ref0, 32) == 0);
        size_t ovf_off = SIZE_MAX - 10, ovf_len = 100;
        ok_batch &= !hash_messages_batch_cuda(buf.data(), &ovf_off, &ovf_len, zdig, 1);
    }

    // Verify Tier-1 k_sm3_compress_batch_64b (N=77 exercises BOTH full-warp SMEM transpose AND non-32 tail!)
    bool ok_t1_64b = true;
    {
        const int N64 = 77;
        std::vector<uint8_t> h_in(N64 * 64), h_out(N64 * 32, 0);
        for (int i = 0; i < N64 * 64; ++i) h_in[i] = (uint8_t)((i * 73 + 19) ^ (i >> 3));
        uint4 *d_i64 = nullptr, *d_o64 = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_i64, N64 * 64));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_o64, N64 * 32));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_i64, h_in.data(), N64 * 64, cudaMemcpyHostToDevice));
        k_sm3_compress_batch_64b<<<1, 256>>>(d_i64, d_o64, N64);
        GUOMI_CUDA_CHECK(cudaGetLastError());
        GUOMI_CUDA_CHECK(cudaMemcpy(h_out.data(), d_o64, N64 * 32, cudaMemcpyDeviceToHost));
        cudaFree(d_i64); cudaFree(d_o64);
        for (int i = 0; i < N64; ++i) {
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            sm3_compress_block_host(V, h_in.data() + i * 64);
            uint8_t ref[32]; sm3_v_to_be32(ref, V);
            if (memcmp(ref, h_out.data() + i * 32, 32) != 0) ok_t1_64b = false;
        }
    }

    // Verify Tier-1 k_sm3_multiblock_batch (SoA-uint4 layout, N=96 streams x 4 blocks) against CPU!
    bool ok_t1_mb = true;
    {
        const int NS = 96, BPM = 4;
        std::vector<uint8_t> h_msgs(NS * BPM * 64);
        for (size_t i = 0; i < h_msgs.size(); ++i) h_msgs[i] = (uint8_t)((i * 41 + 29) ^ (i >> 5));
        // Pack into SoA-uint4 layout expected by k_sm3_multiblock_batch
        std::vector<uint4> h_soa((size_t)BPM * 4 * NS);
        for (int s = 0; s < NS; ++s) {
            for (int b = 0; b < BPM; ++b) {
                const uint4* src = reinterpret_cast<const uint4*>(h_msgs.data() + ((size_t)s * BPM + b) * 64);
                size_t base = (size_t)b * 4 * NS + s;
                for (int k = 0; k < 4; ++k) h_soa[base + (size_t)k * NS] = src[k];
            }
        }
        uint4 *d_mi = nullptr, *d_mo = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_mi, h_soa.size() * sizeof(uint4)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_mo, (size_t)NS * 2 * sizeof(uint4)));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_mi, h_soa.data(), h_soa.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        k_sm3_multiblock_batch<<<1, 256>>>(d_mi, d_mo, NS, BPM);
        GUOMI_CUDA_CHECK(cudaGetLastError());
        std::vector<uint4> h_mo((size_t)NS * 2);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_mo.data(), d_mo, h_mo.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
        cudaFree(d_mi); cudaFree(d_mo);
        for (int s = 0; s < NS; ++s) {
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            for (int b = 0; b < BPM; ++b)
                sm3_compress_block_host(V, h_msgs.data() + ((size_t)s * BPM + b) * 64);
            uint8_t ref[32], got[32];
            sm3_v_to_be32(ref, V);
            memcpy(got,      &h_mo[s],      16);
            memcpy(got + 16, &h_mo[s + NS], 16);
            if (memcmp(ref, got, 32) != 0) ok_t1_mb = false;
        }
    }

    // Verify SM3-HMAC GPU shared-key & multi-key batches (Wycheproof + RFC 2104 / GB/T 33560-2026)
    bool ok_hmac_shared = true, ok_hmac_multi = true;
    {
        const uint8_t wp_key[32] = {
            0x1e,0x22,0x5c,0xaf,0xb9,0x03,0x39,0xbb,0xa1,0xb2,0x40,0x76,0xd4,0x20,0x6c,0x3e,
            0x79,0xc3,0x55,0x80,0x5d,0x85,0x16,0x82,0xbc,0x81,0x8b,0xaa,0x4f,0x5a,0x77,0x79
        };
        const uint8_t wp_exp[32] = {
            0xf9,0x93,0x8b,0x1b,0x25,0x15,0x11,0x7f,0x25,0xdc,0xd6,0x36,0xc9,0xa6,0xa0,0xe7,
            0xf0,0x0b,0xcc,0xaf,0x53,0x47,0xe0,0xe0,0xdf,0x43,0x5c,0xfc,0xa7,0x36,0xcf,0xc1
        };
        const size_t z0 = 0;
        uint8_t wp_got[32] = {0};
        ok_hmac_shared &= hmac_messages_batch_cuda(wp_key, 32, nullptr, &z0, &z0, wp_got, 1)
                       && (memcmp(wp_got, wp_exp, 32) == 0);

        // 257 mixed-length messages with 0B, 32B, 64B, and 131B (>64B hashed) keys
        const size_t nh = 257;
        std::vector<uint8_t> hbuf(nh * 2048);
        for (size_t i = 0; i < hbuf.size(); ++i) hbuf[i] = (uint8_t)((i * 53u + 11u) & 0xFFu);
        const size_t pat_lens[] = {0, 1, 15, 32, 55, 56, 63, 64, 65, 119, 120, 128, 1024, 1537};
        std::vector<size_t> moff(nh), mlen(nh);
        for (size_t i = 0; i < nh; ++i) {
            mlen[i] = pat_lens[i % (sizeof(pat_lens) / sizeof(pat_lens[0]))];
            moff[i] = i * 1600u + (i & 3u); // test aligned & unaligned offsets
        }
        std::vector<uint8_t> mac_gpu(nh * 32), mac_cpu(nh * 32);
        for (size_t klen : {size_t(0), size_t(32), size_t(64), size_t(131)}) {
            std::vector<uint8_t> kbuf(klen, 0xAAu);
            for (size_t j = 0; j < klen; ++j) kbuf[j] = (uint8_t)((j * 17u + klen) & 0xFFu);
            const uint8_t* kp = klen ? kbuf.data() : nullptr;
            ok_hmac_shared &= hmac_messages_batch_cuda(kp, klen, hbuf.data(), moff.data(), mlen.data(), mac_gpu.data(), nh);
            ok_hmac_shared &= (hmac_messages_batch_cpu(kp, klen, hbuf.data(), moff.data(), mlen.data(), mac_cpu.data(), nh) == Status::Ok);
            if (memcmp(mac_gpu.data(), mac_cpu.data(), nh * 32) != 0) ok_hmac_shared = false;
        }

        // Multi-key independent keys (0..140B keys including 0, <64, ==64, >64)
        std::vector<uint8_t> keys_pool;
        std::vector<size_t> koff(nh), klen_vec(nh);
        const size_t kpat[] = {0, 1, 16, 32, 63, 64, 65, 100, 131};
        for (size_t i = 0; i < nh; ++i) {
            klen_vec[i] = kpat[i % (sizeof(kpat) / sizeof(kpat[0]))];
            koff[i] = keys_pool.size();
            for (size_t j = 0; j < klen_vec[i]; ++j) keys_pool.push_back((uint8_t)((i * 31u + j * 7u + 3u) & 0xFFu));
        }
        ok_hmac_multi &= hmac_multi_key_batch_cuda(keys_pool.data(), koff.data(), klen_vec.data(),
                                                   hbuf.data(), moff.data(), mlen.data(), mac_gpu.data(), nh);
        ok_hmac_multi &= (hmac_multi_key_batch_cpu(keys_pool.data(), koff.data(), klen_vec.data(),
                                                   hbuf.data(), moff.data(), mlen.data(), mac_cpu.data(), nh) == Status::Ok);
        if (memcmp(mac_gpu.data(), mac_cpu.data(), nh * 32) != 0) ok_hmac_multi = false;

        // Uniform 128B-multiple fast-path verification (exercises k_sm3_api_uniform_128b<0,1,2>,
        // both full-warp 128B LDG.256 + swiz4 SMEM and non-32 tail + aligned 32B multi-key path!)
        for (auto cfg : std::vector<std::pair<size_t, size_t>>{{65u, 256u}, {64u, 1024u}}) {
            const size_t nu = cfg.first, lu = cfg.second;
            std::vector<uint8_t> umsg(nu * lu), uout_gpu(nu * 32u), uout_cpu(nu * 32u);
            std::vector<size_t> uoff(nu), ulen(nu, lu);
            for (size_t i = 0; i < umsg.size(); ++i) umsg[i] = (uint8_t)((i * 61u + 13u) ^ (i >> 6));
            for (size_t i = 0; i < nu; ++i) uoff[i] = i * lu;

            // Mode 0: Full-Msg Padded
            ok_batch &= hash_messages_batch_cuda(umsg.data(), uoff.data(), ulen.data(), uout_gpu.data(), nu);
            ok_batch &= (hash_messages_batch_cpu(umsg.data(), uoff.data(), ulen.data(), uout_cpu.data(), nu) == Status::Ok);
            if (memcmp(uout_gpu.data(), uout_cpu.data(), nu * 32u) != 0) ok_batch = false;

            // Mode 1: Shared-Key HMAC (32B & 131B keys)
            for (size_t klen : {size_t(32), size_t(131)}) {
                std::vector<uint8_t> kbuf(klen);
                for (size_t j = 0; j < klen; ++j) kbuf[j] = (uint8_t)((j * 23u + 5u) & 0xFFu);
                ok_hmac_shared &= hmac_messages_batch_cuda(kbuf.data(), klen, umsg.data(), uoff.data(), ulen.data(), uout_gpu.data(), nu);
                ok_hmac_shared &= (hmac_messages_batch_cpu(kbuf.data(), klen, umsg.data(), uoff.data(), ulen.data(), uout_cpu.data(), nu) == Status::Ok);
                if (memcmp(uout_gpu.data(), uout_cpu.data(), nu * 32u) != 0) ok_hmac_shared = false;
            }

            // Mode 2: Multi-Key HMAC (aligned 32B keys for 64x1024B, mixed 0..64B keys for 65x256B)
            std::vector<uint8_t> ukpool;
            std::vector<size_t> ukoff(nu), uklen(nu);
            const size_t mk_pat[] = {0, 1, 16, 32, 63, 64};
            for (size_t i = 0; i < nu; ++i) {
                uklen[i] = (lu == 1024u) ? 32u : mk_pat[i % 6u];
                ukoff[i] = ukpool.size();
                for (size_t j = 0; j < uklen[i]; ++j) ukpool.push_back((uint8_t)((i * 43u + j * 11u + 9u) & 0xFFu));
            }
            ok_hmac_multi &= hmac_multi_key_batch_cuda(ukpool.data(), ukoff.data(), uklen.data(),
                                                       umsg.data(), uoff.data(), ulen.data(), uout_gpu.data(), nu);
            ok_hmac_multi &= (hmac_multi_key_batch_cpu(ukpool.data(), ukoff.data(), uklen.data(),
                                                       umsg.data(), uoff.data(), ulen.data(), uout_cpu.data(), nu) == Status::Ok);
            if (memcmp(uout_gpu.data(), uout_cpu.data(), nu * 32u) != 0) ok_hmac_multi = false;
        }
    }

    if (verbose) {
        printf("[SM3 Verify] GM/T 0004 Vector 1 (\"abc\")       : %s\n", ok1 ? "PASS" : "FAIL");
        printf("[SM3 Verify] GM/T 0004 Vector 2 (16x\"abcd\")   : %s\n", ok2 ? "PASS" : "FAIL");
        printf("[SM3 Verify] Full-Msg Batch (0..8192B + edge)  : %s\n", ok_batch ? "PASS" : "FAIL");
        printf("[SM3 Verify] Tier-1 64B Batch == CPU (77 blks) : %s\n", ok_t1_64b ? "PASS" : "FAIL");
        printf("[SM3 Verify] Tier-1 Multi-Blk SoA == CPU (96x4): %s\n", ok_t1_mb ? "PASS" : "FAIL");
        printf("[SM3 Verify] SM3-HMAC Shared-Key (WP+0..131B)  : %s\n", ok_hmac_shared ? "PASS" : "FAIL");
        printf("[SM3 Verify] SM3-HMAC Multi-Key Batch (257x)   : %s\n", ok_hmac_multi ? "PASS" : "FAIL");
    }
    return ok1 && ok2 && ok_batch && ok_t1_64b && ok_t1_mb && ok_hmac_shared && ok_hmac_multi;
}

void run_sm3_benchmark(int runs) {
    GpuHwInfo hw = query_gpu_hw_info();
    const int sms = hw.num_sms;

    // Test 1: Same 64 MiB (1,048,576 x 64B raw compression blocks) as firefrogliu/sm3_gpu_cpu baseline!
    // Filled with non-uniform GPU PRNG data (no constant-byte DRAM/L2 compression!) + post-bench CPU verify.
    const int n_msgs = 1 << 20;
    const size_t bytes64 = (size_t)n_msgs * 64;
    uint4 *d_in, *d_out;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, bytes64));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_msgs * 32));
    k_sm3_fill_random_u4<<<sms * 16, 256>>>(d_in, bytes64 / 16, 0x534D3331ULL);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    // Exact block count (zero empty tail blocks on 1M msgs!)
    int grid64 = (n_msgs + 255) / 256;
    // Datacenter GPUs (H100 sm_90 / B200 sm_100) need ~2s sustained load to ramp from P8 idle to P0 boost!
    int warm64 = (hw.cc_major == 9 || hw.cc_major == 10) ? 2500 : 250;
    for (int w = 0; w < warm64; ++w) k_sm3_compress_batch_64b<<<grid64, 256>>>(d_in, d_out, n_msgs);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    auto r1 = run_cuda_benchmark("SM3 64B-block batch (64 MiB)", n_msgs, (double)bytes64, [&]() {
        k_sm3_compress_batch_64b<<<grid64, 256>>>(d_in, d_out, n_msgs);
    }, 10, runs);
    printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
           r1.name.c_str(), r1.mean_ms, r1.median_ms, r1.p95_ms, r1.throughput_gbps, r1.throughput_gbps / 8.0,
           r1.throughput_ops / 1e6, r1.cv_pct);
    {
        const int chk[] = {0, 1, 31, 32, 1023, n_msgs / 2, n_msgs - 1};
        uint8_t blk[64], got[32], first[32];
        bool ok_64 = true;
        size_t ok_cnt = 0;
        for (int idx_i = 0; idx_i < 7; ++idx_i) {
            int idx = chk[idx_i];
            GUOMI_CUDA_CHECK(cudaMemcpy(blk, reinterpret_cast<uint8_t*>(d_in) + (size_t)idx * 64, 64, cudaMemcpyDeviceToHost));
            GUOMI_CUDA_CHECK(cudaMemcpy(got, reinterpret_cast<uint8_t*>(d_out) + (size_t)idx * 32, 32, cudaMemcpyDeviceToHost));
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            sm3_compress_block_host(V, blk);
            uint8_t ref[32]; sm3_v_to_be32(ref, V);
            if (memcmp(ref, got, 32) != 0) {
                fprintf(stderr, "FATAL: SM3 64B batch verification FAILED at idx=%d!\n", idx);
                ok_64 = false;
            } else {
                ++ok_cnt;
            }
            if (idx_i == 0) memcpy(first, got, 32);
            else if (idx_i == 1 && memcmp(first, got, 32) == 0) {
                fprintf(stderr, "FATAL: SM3 64B batch outputs not distinct!\n");
                ok_64 = false;
            }
        }
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM3"; rec.operation = "SM3 64B"; rec.kernel_path = "64B-batch";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)n_msgs; rec.n_unique = (size_t)n_msgs; rec.n_checked = ok_cnt; rec.n_attempted = 7; rec.checked_runs = 1;
        rec.payload_bytes = bytes64; rec.verified = ok_64; rec.res = r1;
        (void)append_bench_jsonl(rec);
        if (!ok_64) exit(1);
    }

    // Test 2: High-throughput coalesced multi-block SM3 (raw compression SoA-uint4, >= 360 MiB & >= 4x L2!)
    const int b_per_msg = 16; // 1 KB per message
    int waves_mb = (sms == 36) ? 8 : std::max(4, (int)((std::max((size_t)360 << 20, hw.l2_bytes * 4) + ((size_t)sms * 1280 * b_per_msg * 64 - 1)) / ((size_t)sms * 1280 * b_per_msg * 64)));
    const int n_streams = sms * 1280 * waves_mb;
    const size_t bytes_mb = (size_t)n_streams * b_per_msg * 64;
    uint4 *d_mb_in, *d_mb_out;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mb_in, bytes_mb));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mb_out, (size_t)n_streams * 32));
    k_sm3_fill_random_u4<<<sms * 16, 256>>>(d_mb_in, bytes_mb / 16, 0x534D3332ULL);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    char mb_label[64];
    snprintf(mb_label, sizeof(mb_label), "SM3 Multi-Block Coalesced (%zuMiB)", bytes_mb >> 20);
    auto r2 = run_cuda_benchmark(mb_label, (size_t)n_streams * b_per_msg, (double)bytes_mb, [&]() {
        k_sm3_multiblock_batch<<<n_streams / 256, 256>>>(d_mb_in, d_mb_out, n_streams, b_per_msg);
    }, 5, runs);
    printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f Mblk/s | CV=%.3f%%\n",
           r2.name.c_str(), r2.mean_ms, r2.median_ms, r2.p95_ms, r2.throughput_gbps, r2.throughput_gbps / 8.0,
           r2.throughput_ops / 1e6, r2.cv_pct);
    {
        const int chk[] = {0, 1, 255, n_streams / 2, n_streams - 1};
        uint8_t first[32];
        bool ok_mb = true;
        size_t ok_cnt = 0;
        for (int ci = 0; ci < 5; ++ci) {
            int s = chk[ci];
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            for (int b = 0; b < b_per_msg; ++b) {
                uint4 w4[4];
                size_t base = (size_t)b * 4 * (size_t)n_streams + (size_t)s;
                for (int k = 0; k < 4; ++k)
                    GUOMI_CUDA_CHECK(cudaMemcpy(&w4[k], d_mb_in + base + (size_t)k * n_streams, 16, cudaMemcpyDeviceToHost));
                sm3_compress_block_host(V, reinterpret_cast<const uint8_t*>(w4));
            }
            uint4 o0, o1;
            GUOMI_CUDA_CHECK(cudaMemcpy(&o0, d_mb_out + (size_t)s, 16, cudaMemcpyDeviceToHost));
            GUOMI_CUDA_CHECK(cudaMemcpy(&o1, d_mb_out + (size_t)s + (size_t)n_streams, 16, cudaMemcpyDeviceToHost));
            uint8_t ref[32], got[32];
            sm3_v_to_be32(ref, V);
            memcpy(got, &o0, 16); memcpy(got + 16, &o1, 16);
            if (memcmp(ref, got, 32) != 0) {
                fprintf(stderr, "FATAL: SM3 Multi-Block verification FAILED at stream=%d!\n", s);
                ok_mb = false;
            } else {
                ++ok_cnt;
            }
            if (ci == 0) memcpy(first, got, 32);
            else if (ci == 1 && memcmp(first, got, 32) == 0) {
                fprintf(stderr, "FATAL: SM3 Multi-Block outputs not distinct!\n");
                ok_mb = false;
            }
        }
        char kpath[48];
        snprintf(kpath, sizeof(kpath), "SoA-1KiB-%zuMiB", bytes_mb >> 20);
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM3"; rec.operation = "SM3 Multi-Block"; rec.kernel_path = kpath;
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)n_streams * b_per_msg; rec.n_unique = (size_t)n_streams; rec.n_checked = ok_cnt; rec.n_attempted = 5; rec.checked_runs = 1;
        rec.payload_bytes = bytes_mb; rec.verified = ok_mb; rec.res = r2;
        (void)append_bench_jsonl(rec);
        if (!ok_mb) exit(1);
    }

    // Test 3..5: Tier-2 Full-Message Padded SM3 + Batch SM3-HMAC (Shared-Key & Multi-Key, 1024B x 256K = 256 MiB)
    // All three launch the exact production k_sm3_api_uniform_128b<MODE> fast path (128B LDG.256 + 0-BC swiz4 SMEM).
    {
        const size_t n_fm = 262144;
        const size_t len_fm = 1024;
        uint8_t *d_fm_in = nullptr, *d_fm_out = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_fm_in,  n_fm * len_fm));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_fm_out, n_fm * 32));
        k_sm3_fill_random_u4<<<sms * 16, 256>>>(reinterpret_cast<uint4*>(d_fm_in), (n_fm * len_fm) / 16, 0x534D3333ULL);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

        const size_t chk[] = {0, 1, 137, n_fm / 2, n_fm - 1};
        std::vector<uint8_t> msg_buf(len_fm);

        // Test 3: Full-Message Padded SM3 (GB/T 32905)
        auto r3 = run_cuda_benchmark("SM3 Full-Msg Padded (1024B x 256K)", n_fm, (double)(n_fm * len_fm), [&]() {
            detail::launch_sm3_uniform_128b_dev(0, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                d_fm_in, len_fm, d_fm_out, n_fm, sms);
        }, 5, runs);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
               r3.name.c_str(), r3.mean_ms, r3.median_ms, r3.p95_ms, r3.throughput_gbps, r3.throughput_gbps / 8.0,
               r3.throughput_ops / 1e6, r3.cv_pct);
        {
            uint8_t got[32], ref[32], first[32];
            bool ok_fm = true;
            size_t ok_cnt = 0;
            for (int ci = 0; ci < 5; ++ci) {
                size_t idx = chk[ci];
                GUOMI_CUDA_CHECK(cudaMemcpy(msg_buf.data(), d_fm_in + idx * len_fm, len_fm, cudaMemcpyDeviceToHost));
                GUOMI_CUDA_CHECK(cudaMemcpy(got, d_fm_out + idx * 32, 32, cudaMemcpyDeviceToHost));
                sm3_cpu(msg_buf.data(), len_fm, ref);
                if (memcmp(ref, got, 32) != 0) {
                    fprintf(stderr, "FATAL: SM3 Full-Msg Padded verification FAILED at idx=%zu!\n", idx);
                    ok_fm = false;
                } else {
                    ++ok_cnt;
                }
                if (ci == 0) memcpy(first, got, 32);
                else if (ci == 1 && memcmp(first, got, 32) == 0) {
                    fprintf(stderr, "FATAL: SM3 Full-Msg Padded outputs not distinct!\n");
                    ok_fm = false;
                }
            }
            BenchLogRecord rec{};
            rec.tier = "T2"; rec.family = "SM3"; rec.operation = "SM3 Full-Msg Padded (1024B)"; rec.kernel_path = "padded-1024B-256K";
            rec.verify_method = "cpu_ref_sampled";
            rec.batch_size = n_fm; rec.n_unique = n_fm; rec.n_checked = ok_cnt; rec.n_attempted = 5; rec.checked_runs = 1;
            rec.payload_bytes = n_fm * len_fm; rec.verified = ok_fm; rec.res = r3;
            (void)append_bench_jsonl(rec);
            if (!ok_fm) exit(1);
        }

        // Test 4: SM3-HMAC Shared-Key Batch (RFC 2104 / GB/T 33560-2026 OID 1.2.156.10197.1.401.2, 1024B x 256K)
        {
            uint8_t hmac_key[32];
            for (int i = 0; i < 32; ++i) hmac_key[i] = (uint8_t)(0xA5u ^ (i * 17u));
            uint32_t ipad_iv[8], opad_iv[8];
            if (!detail::prepare_sm3_hmac_key_state(hmac_key, 32, ipad_iv, opad_iv)) {
                fprintf(stderr, "FATAL: Failed preparing SM3-HMAC shared key state!\n");
                exit(1);
            }
            auto r4 = run_cuda_benchmark("SM3-HMAC Shared-Key (1024B x 256K)", n_fm, (double)(n_fm * len_fm), [&]() {
                detail::launch_sm3_uniform_128b_dev(1, ipad_iv, opad_iv, nullptr, nullptr, nullptr,
                                                    d_fm_in, len_fm, d_fm_out, n_fm, sms);
            }, 5, runs);
            printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
                   r4.name.c_str(), r4.mean_ms, r4.median_ms, r4.p95_ms, r4.throughput_gbps, r4.throughput_gbps / 8.0,
                   r4.throughput_ops / 1e6, r4.cv_pct);
            uint8_t got[32], ref[32], first[32];
            bool ok_hs = true;
            size_t ok_cnt = 0;
            for (int ci = 0; ci < 5; ++ci) {
                size_t idx = chk[ci];
                GUOMI_CUDA_CHECK(cudaMemcpy(msg_buf.data(), d_fm_in + idx * len_fm, len_fm, cudaMemcpyDeviceToHost));
                GUOMI_CUDA_CHECK(cudaMemcpy(got, d_fm_out + idx * 32, 32, cudaMemcpyDeviceToHost));
                sm3_hmac_cpu(hmac_key, 32, msg_buf.data(), len_fm, ref);
                if (memcmp(ref, got, 32) != 0) {
                    fprintf(stderr, "FATAL: SM3-HMAC Shared-Key verification FAILED at idx=%zu!\n", idx);
                    ok_hs = false;
                } else {
                    ++ok_cnt;
                }
                if (ci == 0) memcpy(first, got, 32);
                else if (ci == 1 && memcmp(first, got, 32) == 0) {
                    fprintf(stderr, "FATAL: SM3-HMAC Shared-Key outputs not distinct!\n");
                    ok_hs = false;
                }
            }
            BenchLogRecord rec{};
            rec.tier = "T2"; rec.family = "SM3"; rec.operation = "SM3-HMAC Shared-Key (1024B)"; rec.kernel_path = "hmac-128B-256K";
            rec.verify_method = "cpu_ref_sampled";
            rec.batch_size = n_fm; rec.n_unique = n_fm; rec.n_checked = ok_cnt; rec.n_attempted = 5; rec.checked_runs = 1;
            rec.payload_bytes = n_fm * len_fm; rec.verified = ok_hs; rec.res = r4;
            (void)append_bench_jsonl(rec);
            if (!ok_hs) exit(1);
        }

        // Test 5: SM3-HMAC Multi-Key Batch (262,144 distinct 32B keys x 1024B = 256 MiB)
        {
            uint8_t* d_mk_keys = nullptr;
            size_t *d_mk_koff = nullptr, *d_mk_klen = nullptr;
            GUOMI_CUDA_CHECK(cudaMalloc(&d_mk_keys, n_fm * 32u));
            GUOMI_CUDA_CHECK(cudaMalloc(&d_mk_koff, n_fm * sizeof(size_t)));
            GUOMI_CUDA_CHECK(cudaMalloc(&d_mk_klen, n_fm * sizeof(size_t)));
            k_sm3_fill_random_u4<<<sms * 16, 256>>>(reinterpret_cast<uint4*>(d_mk_keys), (n_fm * 32u) / 16u, 0x534D334BULL);
            std::vector<size_t> h_koff(n_fm), h_klen(n_fm, 32u);
            for (size_t i = 0; i < n_fm; ++i) h_koff[i] = i * 32u;
            GUOMI_CUDA_CHECK(cudaMemcpy(d_mk_koff, h_koff.data(), n_fm * sizeof(size_t), cudaMemcpyHostToDevice));
            GUOMI_CUDA_CHECK(cudaMemcpy(d_mk_klen, h_klen.data(), n_fm * sizeof(size_t), cudaMemcpyHostToDevice));

            auto r5 = run_cuda_benchmark("SM3-HMAC Multi-Key (1024B x 256K)", n_fm, (double)(n_fm * len_fm), [&]() {
                detail::launch_sm3_uniform_128b_dev(2, nullptr, nullptr, d_mk_keys, d_mk_koff, d_mk_klen,
                                                    d_fm_in, len_fm, d_fm_out, n_fm, sms);
            }, 5, runs);
            printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
                   r5.name.c_str(), r5.mean_ms, r5.median_ms, r5.p95_ms, r5.throughput_gbps, r5.throughput_gbps / 8.0,
                   r5.throughput_ops / 1e6, r5.cv_pct);
            uint8_t k_host[32], got[32], ref[32], first[32];
            bool ok_hm = true;
            size_t ok_cnt = 0;
            for (int ci = 0; ci < 5; ++ci) {
                size_t idx = chk[ci];
                GUOMI_CUDA_CHECK(cudaMemcpy(k_host, d_mk_keys + idx * 32u, 32u, cudaMemcpyDeviceToHost));
                GUOMI_CUDA_CHECK(cudaMemcpy(msg_buf.data(), d_fm_in + idx * len_fm, len_fm, cudaMemcpyDeviceToHost));
                GUOMI_CUDA_CHECK(cudaMemcpy(got, d_fm_out + idx * 32u, 32u, cudaMemcpyDeviceToHost));
                sm3_hmac_cpu(k_host, 32u, msg_buf.data(), len_fm, ref);
                if (memcmp(ref, got, 32) != 0) {
                    fprintf(stderr, "FATAL: SM3-HMAC Multi-Key verification FAILED at idx=%zu!\n", idx);
                    ok_hm = false;
                } else {
                    ++ok_cnt;
                }
                if (ci == 0) memcpy(first, got, 32);
                else if (ci == 1 && memcmp(first, got, 32) == 0) {
                    fprintf(stderr, "FATAL: SM3-HMAC Multi-Key outputs not distinct!\n");
                    ok_hm = false;
                }
            }
            BenchLogRecord rec{};
            rec.tier = "T2"; rec.family = "SM3"; rec.operation = "SM3-HMAC Multi-Key (1024B)"; rec.kernel_path = "hmac-mk-128B-256K";
            rec.verify_method = "cpu_ref_sampled";
            rec.batch_size = n_fm; rec.n_unique = n_fm; rec.n_checked = ok_cnt; rec.n_attempted = 5; rec.checked_runs = 1;
            rec.payload_bytes = n_fm * len_fm; rec.verified = ok_hm; rec.res = r5;
            (void)append_bench_jsonl(rec);
            cudaFree(d_mk_keys); cudaFree(d_mk_koff); cudaFree(d_mk_klen);
            if (!ok_hm) exit(1);
        }

        printf("[SM3 Batch Check] 64B (7/7) + Multi-Block (5/5) + Full-Msg (5/5) + HMAC Shared/Multi (5/5 each) == CPU: PASS\n");
        cudaFree(d_fm_in); cudaFree(d_fm_out);
    }

    cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_mb_in); cudaFree(d_mb_out);
}

} // namespace sm3
} // namespace guomi
