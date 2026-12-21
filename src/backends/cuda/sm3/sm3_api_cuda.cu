#include "guomi_gpu/sm3.h"
#include "core/bench_drivers.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include "backends/cuda/maca_compat.cuh"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace guomi {
namespace sm3 {

namespace {

__device__ __constant__ uint32_t DC_SM3_API_ONE = 1u;
__device__ __constant__ uint32_t DC_SM3_API_ONE_IMM = 1u;

__device__ __forceinline__ uint32_t api_rotl32(uint32_t x, int n) {
    return __funnelshift_l(x, x, n);
}
__device__ __forceinline__ uint32_t api_bswap32(uint32_t x) {
#if defined(__MACACC__)
    return __builtin_bswap32(x);
#else
    return __byte_perm(x, 0u, 0x0123u);
#endif
}
__device__ __forceinline__ uint32_t api_fma_add(uint32_t a, uint32_t b) {
#if defined(__MACACC__)
    return a + b;
#else
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(DC_SM3_API_ONE), "r"(b));
    return r;
#endif
}
__device__ __forceinline__ uint32_t api_fma_add_imm(uint32_t a, uint32_t imm) {
#if defined(__MACACC__)
    return a + imm;
#else
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(DC_SM3_API_ONE_IMM), "r"(imm));
    return r;
#endif
}
template<uint32_t LUT>
__device__ __forceinline__ uint32_t api_sm3_lop3(uint32_t a, uint32_t b, uint32_t c) {
    return opensmx_lop3<(int)LUT>(a, b, c);
}

__device__ __forceinline__ void api_sm3_compress_reg(
    uint32_t& V0, uint32_t& V1, uint32_t& V2, uint32_t& V3,
    uint32_t& V4, uint32_t& V5, uint32_t& V6, uint32_t& V7,
    uint32_t W[16])
{
#if defined(__MACACC__)
    uint32_t A = V0, B = V1, C = V2, D = V3;
    uint32_t E = V4, F = V5, G = V6, H = V7;
    constexpr uint32_t T0 = 0x79cc4519u, T1 = 0x7a879d8au;
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        uint32_t wj = W[j & 15], wj4 = W[(j + 4) & 15];
        if (j >= 12) {
            uint32_t x = W[(j - 12) & 15] ^ W[(j - 5) & 15] ^ api_rotl32(W[(j + 1) & 15], 15);
            uint32_t wn = (x ^ api_rotl32(x, 15) ^ api_rotl32(x, 23)) ^ api_rotl32(W[(j - 9) & 15], 7) ^ W[(j - 2) & 15];
            W[(j + 4) & 15] = wn;
            wj4 = wn;
        }
        uint32_t wp = wj ^ wj4;
        uint32_t T = (j < 16) ? api_rotl32(T0, j) : api_rotl32(T1, j & 31);
        uint32_t a12 = api_rotl32(A, 12);
        uint32_t ss1 = api_rotl32(a12 + E + T, 7);
        uint32_t ss2 = ss1 ^ a12;
        uint32_t ff = (j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C));
        uint32_t gg = (j < 16) ? (E ^ F ^ G) : ((E & F) | ((~E) & G));
        uint32_t tt1 = ff + D + ss2 + wp;
        uint32_t tt2 = gg + H + ss1 + wj;
        D = C; C = api_rotl32(B, 9); B = A; A = tt1;
        H = G; G = api_rotl32(F, 19); F = E; E = tt2 ^ api_rotl32(tt2, 9) ^ api_rotl32(tt2, 17);
    }
    V0 ^= A; V1 ^= B; V2 ^= C; V3 ^= D;
    V4 ^= E; V5 ^= F; V6 ^= G; V7 ^= H;
#else
    uint32_t A = V0, B = V1, C = V2, D = V3;
    uint32_t E = V4, F = V5, G = V6, H = V7;

    #define SM3_P0(x) api_sm3_lop3<0x96>((x), api_rotl32((x), 9), api_rotl32((x), 17))
    #define SM3_P1(x) api_sm3_lop3<0x96>((x), api_rotl32((x), 15), api_rotl32((x), 23))
    #define SM3_EXPAND(k) do { \
        uint32_t _x = api_sm3_lop3<0x96>(W[(k) & 15], W[((k) - 9) & 15], api_rotl32(W[((k) - 3) & 15], 15)); \
        W[(k) & 15] = api_sm3_lop3<0x96>(SM3_P1(_x), api_rotl32(W[((k) - 13) & 15], 7), W[((k) - 6) & 15]); \
    } while (0)

    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    #define SM3_ROUND_0_15(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = api_rotl32((a), 12); \
        uint32_t _ss1 = api_rotl32(api_fma_add(api_fma_add_imm(_a12, (Tconst)), (e)), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = api_fma_add(api_fma_add(api_sm3_lop3<0x96>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = api_fma_add(api_fma_add(api_sm3_lop3<0x96>((e), (f), (g)), (h)), _wj); \
        (d) = api_fma_add(_p1, _ss2); (b) = api_rotl32((b), 9); \
        (h) = SM3_P0(api_fma_add(_p2, _ss1)); (f) = api_rotl32((f), 19); \
    } while (0)
    #define SM3_ROUND_16_63(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = api_rotl32((a), 12); \
        uint32_t _ss1 = api_rotl32(api_fma_add(api_fma_add_imm(_a12, (Tconst)), (e)), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = api_fma_add(api_fma_add(api_sm3_lop3<0xE8>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = api_fma_add(api_fma_add(api_sm3_lop3<0xCA>((e), (f), (g)), (h)), _wj); \
        (d) = api_fma_add(_p1, _ss2); (b) = api_rotl32((b), 9); \
        (h) = SM3_P0(api_fma_add(_p2, _ss1)); (f) = api_rotl32((f), 19); \
    } while (0)
    #else
    #define SM3_ROUND_0_15(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = api_rotl32((a), 12); \
        uint32_t _ss1 = api_rotl32(_a12 + (e) + (Tconst), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = api_fma_add(api_fma_add(api_sm3_lop3<0x96>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = api_fma_add(api_fma_add(api_sm3_lop3<0x96>((e), (f), (g)), (h)), _wj); \
        (d) = api_fma_add(_p1, _ss2); (b) = api_rotl32((b), 9); \
        (h) = SM3_P0(api_fma_add(_p2, _ss1)); (f) = api_rotl32((f), 19); \
    } while (0)
    #define SM3_ROUND_16_63(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = api_rotl32((a), 12); \
        uint32_t _ss1 = api_rotl32(_a12 + (e) + (Tconst), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = api_fma_add(api_fma_add(api_sm3_lop3<0xE8>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = api_fma_add(api_fma_add(api_sm3_lop3<0xCA>((e), (f), (g)), (h)), _wj); \
        (d) = api_fma_add(_p1, _ss2); (b) = api_rotl32((b), 9); \
        (h) = SM3_P0(api_fma_add(_p2, _ss1)); (f) = api_rotl32((f), 19); \
    } while (0)
    #endif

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

__device__ __forceinline__ void api_sm3_load_aligned32_block(const uint8_t* __restrict__ p, uint32_t W[16]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint64_t* s64 = reinterpret_cast<const uint64_t*>(p);
    uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
    asm("ld.global.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];"
        : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3) : "l"(s64));
    asm("ld.global.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];"
        : "=l"(b0), "=l"(b1), "=l"(b2), "=l"(b3) : "l"(s64 + 4));
    W[0]  = api_bswap32((uint32_t)a0);         W[1]  = api_bswap32((uint32_t)(a0 >> 32));
    W[2]  = api_bswap32((uint32_t)a1);         W[3]  = api_bswap32((uint32_t)(a1 >> 32));
    W[4]  = api_bswap32((uint32_t)a2);         W[5]  = api_bswap32((uint32_t)(a2 >> 32));
    W[6]  = api_bswap32((uint32_t)a3);         W[7]  = api_bswap32((uint32_t)(a3 >> 32));
    W[8]  = api_bswap32((uint32_t)b0);         W[9]  = api_bswap32((uint32_t)(b0 >> 32));
    W[10] = api_bswap32((uint32_t)b1);         W[11] = api_bswap32((uint32_t)(b1 >> 32));
    W[12] = api_bswap32((uint32_t)b2);         W[13] = api_bswap32((uint32_t)(b2 >> 32));
    W[14] = api_bswap32((uint32_t)b3);         W[15] = api_bswap32((uint32_t)(b3 >> 32));
#else
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4 v0 = __ldcg(q + 0);
    uint4 v1 = __ldcg(q + 1);
    uint4 v2 = __ldcg(q + 2);
    uint4 v3 = __ldcg(q + 3);
    W[0]  = api_bswap32(v0.x); W[1]  = api_bswap32(v0.y); W[2]  = api_bswap32(v0.z); W[3]  = api_bswap32(v0.w);
    W[4]  = api_bswap32(v1.x); W[5]  = api_bswap32(v1.y); W[6]  = api_bswap32(v1.z); W[7]  = api_bswap32(v1.w);
    W[8]  = api_bswap32(v2.x); W[9]  = api_bswap32(v2.y); W[10] = api_bswap32(v2.z); W[11] = api_bswap32(v2.w);
    W[12] = api_bswap32(v3.x); W[13] = api_bswap32(v3.y); W[14] = api_bswap32(v3.z); W[15] = api_bswap32(v3.w);
#endif
}

__device__ __forceinline__ void api_sm3_load_aligned16_block(const uint8_t* __restrict__ p, uint32_t W[16]) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4 v0 = __ldcg(q + 0);
    uint4 v1 = __ldcg(q + 1);
    uint4 v2 = __ldcg(q + 2);
    uint4 v3 = __ldcg(q + 3);
    W[0]  = api_bswap32(v0.x); W[1]  = api_bswap32(v0.y); W[2]  = api_bswap32(v0.z); W[3]  = api_bswap32(v0.w);
    W[4]  = api_bswap32(v1.x); W[5]  = api_bswap32(v1.y); W[6]  = api_bswap32(v1.z); W[7]  = api_bswap32(v1.w);
    W[8]  = api_bswap32(v2.x); W[9]  = api_bswap32(v2.y); W[10] = api_bswap32(v2.z); W[11] = api_bswap32(v2.w);
    W[12] = api_bswap32(v3.x); W[13] = api_bswap32(v3.y); W[14] = api_bswap32(v3.z); W[15] = api_bswap32(v3.w);
}

__device__ __forceinline__ void api_sm3_store_digest32(uint8_t* __restrict__ out32,
                                                       uint32_t V0, uint32_t V1, uint32_t V2, uint32_t V3,
                                                       uint32_t V4, uint32_t V5, uint32_t V6, uint32_t V7) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t o0 = ((uint64_t)api_bswap32(V1) << 32) | api_bswap32(V0);
    uint64_t o1 = ((uint64_t)api_bswap32(V3) << 32) | api_bswap32(V2);
    uint64_t o2 = ((uint64_t)api_bswap32(V5) << 32) | api_bswap32(V4);
    uint64_t o3 = ((uint64_t)api_bswap32(V7) << 32) | api_bswap32(V6);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(out32);
    asm("st.global.L1::no_allocate.v4.b64 [%0], {%1,%2,%3,%4};" :: "l"(d64), "l"(o0), "l"(o1), "l"(o2), "l"(o3));
#else
    uint4* dst4 = reinterpret_cast<uint4*>(out32);
    __stcs(dst4 + 0, make_uint4(api_bswap32(V0), api_bswap32(V1), api_bswap32(V2), api_bswap32(V3)));
    __stcs(dst4 + 1, make_uint4(api_bswap32(V4), api_bswap32(V5), api_bswap32(V6), api_bswap32(V7)));
#endif
}

// Stack-free helper hashing arbitrary byte slice from an arbitrary initial IV and prefix byte length.
__device__ __forceinline__ void api_sm3_hash_stream(
    uint32_t& V0, uint32_t& V1, uint32_t& V2, uint32_t& V3,
    uint32_t& V4, uint32_t& V5, uint32_t& V6, uint32_t& V7,
    const uint8_t* __restrict__ msg, size_t len, uint64_t prefix_bytes)
{
    uint32_t W[16];
    size_t pos = 0;
    if (msg && len >= 64u && (((uintptr_t)msg & 31u) == 0u)) {
        // 32-byte aligned fast path: 256-bit ld.global.v4.b64 on sm_100+ (100% sector efficiency)
        while (len - pos >= 64u) {
            api_sm3_load_aligned32_block(msg + pos, W);
            api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
            pos += 64u;
        }
    } else if (msg && len >= 64u && (((uintptr_t)msg & 15u) == 0u)) {
        while (len - pos >= 64u) {
            api_sm3_load_aligned16_block(msg + pos, W);
            api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
            pos += 64u;
        }
    } else if (msg && len >= 64u && (((uintptr_t)msg & 3u) == 0u)) {
        while (len - pos >= 64u) {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(msg + pos);
            #pragma unroll
            for (int i = 0; i < 16; ++i) W[i] = api_bswap32(wp[i]);
            api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
            pos += 64u;
        }
    } else {
        while (len - pos >= 64u) {
            const uint8_t* p = msg + pos;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                W[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) |
                       ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
            }
            api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
            pos += 64u;
        }
    }

    const size_t rem = len - pos;
    const uint64_t bitlen = (prefix_bytes + (uint64_t)len) * 8ULL;
    if (rem == 0u) {
        // Common 64B-aligned fast path (0 local-memory bytes!)
        W[0] = 0x80000000u;
        #pragma unroll
        for (int i = 1; i < 14; ++i) W[i] = 0u;
        W[14] = (uint32_t)(bitlen >> 32);
        W[15] = (uint32_t)bitlen;
        api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
        return;
    }

    // Pack 1..63 remaining bytes + 0x80 directly into register W[0..15] without a local byte array!
    const uint8_t* tp = msg + pos;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        size_t b = (size_t)i * 4u;
        uint32_t w = 0u;
        if (b + 0u < rem) w |= (uint32_t)tp[b + 0u] << 24; else if (b + 0u == rem) w |= 0x80000000u;
        if (b + 1u < rem) w |= (uint32_t)tp[b + 1u] << 16; else if (b + 1u == rem) w |= 0x00800000u;
        if (b + 2u < rem) w |= (uint32_t)tp[b + 2u] << 8;  else if (b + 2u == rem) w |= 0x00008000u;
        if (b + 3u < rem) w |= (uint32_t)tp[b + 3u];       else if (b + 3u == rem) w |= 0x00000080u;
        W[i] = w;
    }
    if (rem >= 56u) {
        api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
        #pragma unroll
        for (int i = 0; i < 14; ++i) W[i] = 0u;
    }
    W[14] = (uint32_t)(bitlen >> 32);
    W[15] = (uint32_t)bitlen;
    api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
}

__global__ __launch_bounds__(256, 4)
void k_sm3_api_full_msg_batch(const uint8_t* __restrict__ msgs,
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
        api_sm3_hash_stream(V0, V1, V2, V3, V4, V5, V6, V7, msg, len, 0ULL);
        api_sm3_store_digest32(out_digests + idx * 32u, V0, V1, V2, V3, V4, V5, V6, V7);
    }
}

__global__ __launch_bounds__(256, 4)
void k_sm3_api_hmac_batch(Sm3HmacKeyState key_st,
                          const uint8_t* __restrict__ msgs,
                          const size_t* __restrict__ offsets,
                          const size_t* __restrict__ lengths,
                          uint8_t* __restrict__ out_macs,
                          size_t n_msgs) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n_msgs; idx += stride) {
        size_t len = lengths[idx];
        const uint8_t* msg = (len > 0 && msgs) ? (msgs + offsets[idx]) : nullptr;

        // Inner hash: start from precomputed ipad_iv (64-byte prefix already compressed)
        uint32_t V0 = key_st.ipad_iv[0], V1 = key_st.ipad_iv[1], V2 = key_st.ipad_iv[2], V3 = key_st.ipad_iv[3];
        uint32_t V4 = key_st.ipad_iv[4], V5 = key_st.ipad_iv[5], V6 = key_st.ipad_iv[6], V7 = key_st.ipad_iv[7];
        api_sm3_hash_stream(V0, V1, V2, V3, V4, V5, V6, V7, msg, len, 64ULL);

        // Outer hash: single register-resident block [inner_hash(32B) || 0x80 || 0..0 || 768_be64]
        uint32_t W[16] = {
            V0, V1, V2, V3, V4, V5, V6, V7,
            0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u, 768u
        };
        uint32_t O0 = key_st.opad_iv[0], O1 = key_st.opad_iv[1], O2 = key_st.opad_iv[2], O3 = key_st.opad_iv[3];
        uint32_t O4 = key_st.opad_iv[4], O5 = key_st.opad_iv[5], O6 = key_st.opad_iv[6], O7 = key_st.opad_iv[7];
        api_sm3_compress_reg(O0, O1, O2, O3, O4, O5, O6, O7, W);

        api_sm3_store_digest32(out_macs + idx * 32u, O0, O1, O2, O3, O4, O5, O6, O7);
    }
}

__global__ __launch_bounds__(256, 4)
void k_sm3_api_hmac_multi_key_batch(const uint8_t* __restrict__ keys,
                                    const size_t* __restrict__ key_offsets,
                                    const size_t* __restrict__ key_lengths,
                                    const uint8_t* __restrict__ msgs,
                                    const size_t* __restrict__ msg_offsets,
                                    const size_t* __restrict__ msg_lengths,
                                    uint8_t* __restrict__ out_macs,
                                    size_t n_msgs) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n_msgs; idx += stride) {
        size_t klen = key_lengths[idx];
        const uint8_t* key = (klen > 0 && keys) ? (keys + key_offsets[idx]) : nullptr;

        uint32_t K0[16];
        if (klen > 64u) {
            uint32_t KV0 = 0x7380166fu, KV1 = 0x4914b2b9u, KV2 = 0x172442d7u, KV3 = 0xda8a0600u;
            uint32_t KV4 = 0xa96f30bcu, KV5 = 0x163138aau, KV6 = 0xe38dee4du, KV7 = 0xb0fb0e4eu;
            api_sm3_hash_stream(KV0, KV1, KV2, KV3, KV4, KV5, KV6, KV7, key, klen, 0ULL);
            K0[0] = KV0; K0[1] = KV1; K0[2] = KV2; K0[3] = KV3;
            K0[4] = KV4; K0[5] = KV5; K0[6] = KV6; K0[7] = KV7;
            #pragma unroll
            for (int i = 8; i < 16; ++i) K0[i] = 0u;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                size_t b = (size_t)i * 4u;
                uint32_t w = 0u;
                if (b + 0u < klen) w |= (uint32_t)key[b + 0u] << 24;
                if (b + 1u < klen) w |= (uint32_t)key[b + 1u] << 16;
                if (b + 2u < klen) w |= (uint32_t)key[b + 2u] << 8;
                if (b + 3u < klen) w |= (uint32_t)key[b + 3u];
                K0[i] = w;
            }
        }

        // Derive both ipad_iv (V0..V7) and opad_iv (O0..O7) now so K0[16] dies before message hashing!
        uint32_t W[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) W[i] = K0[i] ^ 0x36363636u;
        uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
        uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
        api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);

        #pragma unroll
        for (int i = 0; i < 16; ++i) W[i] = K0[i] ^ 0x5c5c5c5cu;
        uint32_t O0 = 0x7380166fu, O1 = 0x4914b2b9u, O2 = 0x172442d7u, O3 = 0xda8a0600u;
        uint32_t O4 = 0xa96f30bcu, O5 = 0x163138aau, O6 = 0xe38dee4du, O7 = 0xb0fb0e4eu;
        api_sm3_compress_reg(O0, O1, O2, O3, O4, O5, O6, O7, W);

        size_t len = msg_lengths[idx];
        const uint8_t* msg = (len > 0 && msgs) ? (msgs + msg_offsets[idx]) : nullptr;
        api_sm3_hash_stream(V0, V1, V2, V3, V4, V5, V6, V7, msg, len, 64ULL);

        W[0] = V0; W[1] = V1; W[2] = V2; W[3] = V3;
        W[4] = V4; W[5] = V5; W[6] = V6; W[7] = V7;
        W[8] = 0x80000000u;
        W[9] = 0u; W[10] = 0u; W[11] = 0u; W[12] = 0u; W[13] = 0u; W[14] = 0u; W[15] = 768u;
        api_sm3_compress_reg(O0, O1, O2, O3, O4, O5, O6, O7, W);

        api_sm3_store_digest32(out_macs + idx * 32u, O0, O1, O2, O3, O4, O5, O6, O7);
    }
}

__device__ __forceinline__ int api_sm3_swiz4(int i) {
    return i ^ ((i >> 2) & 7);
}

// High-throughput 128B full-cacheline warp-cooperative SM3 / SM3-HMAC kernel for uniform contiguous batches
// where len >= 128, (len % 128) == 0, offsets[i] == i * len, and d_msgs is 32B-aligned (cudaMalloc/align256).
// MODE: 0 = Full-Msg SM3, 1 = Shared-Key SM3-HMAC, 2 = Multi-Key SM3-HMAC (all key_lengths <= 64).
// Single call site to api_sm3_compress_reg -> 0 bytes stack, 0 spills, 16 KiB SMEM (6 blocks/SM on sm_120)!
template <int MODE>
#if defined(__MACACC__)
__global__ __launch_bounds__(128, 4)
#else
__global__ __launch_bounds__(128, 6)
#endif
void k_sm3_api_uniform_128b(Sm3HmacKeyState key_st,
                            const uint8_t* __restrict__ keys,
                            const size_t* __restrict__ key_offsets,
                            const size_t* __restrict__ key_lengths,
                            const uint8_t* __restrict__ msgs,
                            size_t msg_len,
                            uint8_t* __restrict__ out32,
                            size_t n_msgs) {
#if defined(__MACACC__)
    // MetaX xcore1002 wave64 (2 waves x 64 lanes = 128 threads/block), 16-bank LDS:
    // 16 KiB exact double-block swizzled uint4 buffer (4 blocks/AP = 8 waves/AP) loads
    // 128B full L2 cachelines per message (8 lanes x 16B) with 4x fewer LDS ops & 0 bank conflicts!
    __shared__ uint4 s_blk[2][2][256]; // 2 waves x 2 halves x (64 msgs x 4 uint4) = 16 KiB
    const int wid      = threadIdx.x >> 6;
    const int lane     = threadIdx.x & 63;
    const int sub_m    = lane >> 3;        // 0..7 (8 msgs per 128B coalesced wave-load)
    const int sub_q    = lane & 7;         // 0..7 (8 x 16B = 128B full L2 cacheline per msg!)
    const int blk_half = sub_q >> 2;       // 0 or 1
    const int q_in_blk = sub_q & 3;        // 0..3

    const size_t warp_base0 = ((size_t)blockIdx.x * 2u + (size_t)wid) * 64u;
    const size_t warp_step  = (size_t)gridDim.x * 128u;
    const int n_blks = (int)(msg_len >> 6); // guaranteed even & >= 2
    const uint64_t bitlen = ((MODE == 0 ? 0ULL : 64ULL) + (uint64_t)msg_len) * 8ULL;
    const uint32_t bl_hi = (uint32_t)(bitlen >> 32);
    const uint32_t bl_lo = (uint32_t)bitlen;

    const int b_start = (MODE == 2) ? -2 : 0;
    const int b_end   = (MODE == 0) ? (n_blks + 1) : (n_blks + 2);

    for (size_t base = warp_base0; base < n_msgs; base += warp_step) {
        const size_t idx = base + (size_t)lane;
        const bool active = (idx < n_msgs);
        const bool full_wave = (base + 64u <= n_msgs);

        uint32_t V0, V1, V2, V3, V4, V5, V6, V7;
        uint32_t O0 = 0u, O1 = 0u, O2 = 0u, O3 = 0u, O4 = 0u, O5 = 0u, O6 = 0u, O7 = 0u;
        if (MODE == 1) {
            V0 = key_st.ipad_iv[0]; V1 = key_st.ipad_iv[1]; V2 = key_st.ipad_iv[2]; V3 = key_st.ipad_iv[3];
            V4 = key_st.ipad_iv[4]; V5 = key_st.ipad_iv[5]; V6 = key_st.ipad_iv[6]; V7 = key_st.ipad_iv[7];
        } else {
            V0 = 0x7380166fu; V1 = 0x4914b2b9u; V2 = 0x172442d7u; V3 = 0xda8a0600u;
            V4 = 0xa96f30bcu; V5 = 0x163138aau; V6 = 0xe38dee4du; V7 = 0xb0fb0e4eu;
        }

        const uint8_t* kptr = nullptr;
        size_t klen = 0u;
        if (MODE == 2 && active) {
            klen = key_lengths[idx];
            kptr = (klen > 0u && keys) ? (keys + key_offsets[idx]) : nullptr;
        }

        uint32_t W[16];
        #pragma unroll 1
        for (int b = b_start; b < b_end; ++b) {
            if (MODE == 2 && b < 0) {
                const uint32_t pad = (b == -2) ? 0x5c5c5c5cu : 0x36363636u;
                if (active) {
                    if (klen == 32u && (((uintptr_t)kptr & 15u) == 0u)) {
                        const uint4* kq = reinterpret_cast<const uint4*>(kptr);
                        uint4 k0 = __ldg(kq + 0), k1 = __ldg(kq + 1);
                        W[0] = api_bswap32(k0.x) ^ pad; W[1] = api_bswap32(k0.y) ^ pad;
                        W[2] = api_bswap32(k0.z) ^ pad; W[3] = api_bswap32(k0.w) ^ pad;
                        W[4] = api_bswap32(k1.x) ^ pad; W[5] = api_bswap32(k1.y) ^ pad;
                        W[6] = api_bswap32(k1.z) ^ pad; W[7] = api_bswap32(k1.w) ^ pad;
                        #pragma unroll
                        for (int i = 8; i < 16; ++i) W[i] = pad;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            size_t bi = (size_t)i * 4u;
                            uint32_t w = 0u;
                            if (bi + 0u < klen) w |= (uint32_t)kptr[bi + 0u] << 24;
                            if (bi + 1u < klen) w |= (uint32_t)kptr[bi + 1u] << 16;
                            if (bi + 2u < klen) w |= (uint32_t)kptr[bi + 2u] << 8;
                            if (bi + 3u < klen) w |= (uint32_t)kptr[bi + 3u];
                            W[i] = w ^ pad;
                        }
                    }
                    V0 = 0x7380166fu; V1 = 0x4914b2b9u; V2 = 0x172442d7u; V3 = 0xda8a0600u;
                    V4 = 0xa96f30bcu; V5 = 0x163138aau; V6 = 0xe38dee4du; V7 = 0xb0fb0e4eu;
                }
            } else if (b < n_blks) {
                if (full_wave) {
                    const int half_idx = b & 1;
                    if (half_idx == 0) {
                        #pragma unroll
                        for (int g = 0; g < 64; g += 8) {
                            const int m = g + sub_m;
                            const uint4* qptr = reinterpret_cast<const uint4*>(
                                msgs + (base + (size_t)m) * msg_len + (size_t)b * 64u + (size_t)sub_q * 16u);
                            s_blk[wid][blk_half][m * 4 + (q_in_blk ^ (m & 3))] = __ldcs(qptr);
                        }
                        __syncwarp(OPENSMX_FULL_MASK);
                    }
                    const uint4* ptr = s_blk[wid][half_idx];
                    const int sw = lane & 3;
                    uint4 v0 = ptr[lane * 4 + (0 ^ sw)];
                    uint4 v1 = ptr[lane * 4 + (1 ^ sw)];
                    uint4 v2 = ptr[lane * 4 + (2 ^ sw)];
                    uint4 v3 = ptr[lane * 4 + (3 ^ sw)];
                    W[0]  = api_bswap32(v0.x); W[1]  = api_bswap32(v0.y); W[2]  = api_bswap32(v0.z); W[3]  = api_bswap32(v0.w);
                    W[4]  = api_bswap32(v1.x); W[5]  = api_bswap32(v1.y); W[6]  = api_bswap32(v1.z); W[7]  = api_bswap32(v1.w);
                    W[8]  = api_bswap32(v2.x); W[9]  = api_bswap32(v2.y); W[10] = api_bswap32(v2.z); W[11] = api_bswap32(v2.w);
                    W[12] = api_bswap32(v3.x); W[13] = api_bswap32(v3.y); W[14] = api_bswap32(v3.z); W[15] = api_bswap32(v3.w);
                    if (half_idx == 1) __syncwarp(OPENSMX_FULL_MASK);
                } else if (active) {
                    api_sm3_load_aligned32_block(msgs + idx * msg_len + (size_t)b * 64u, W);
                }
            } else if (b == n_blks) {
                W[0] = 0x80000000u;
                #pragma unroll
                for (int i = 1; i < 14; ++i) W[i] = 0u;
                W[14] = bl_hi;
                W[15] = bl_lo;
            } else {
                W[0] = V0; W[1] = V1; W[2] = V2; W[3] = V3;
                W[4] = V4; W[5] = V5; W[6] = V6; W[7] = V7;
                W[8] = 0x80000000u;
                #pragma unroll
                for (int i = 9; i < 15; ++i) W[i] = 0u;
                W[15] = 768u;
                if (MODE == 1) {
                    V0 = key_st.opad_iv[0]; V1 = key_st.opad_iv[1]; V2 = key_st.opad_iv[2]; V3 = key_st.opad_iv[3];
                    V4 = key_st.opad_iv[4]; V5 = key_st.opad_iv[5]; V6 = key_st.opad_iv[6]; V7 = key_st.opad_iv[7];
                } else {
                    V0 = O0; V1 = O1; V2 = O2; V3 = O3; V4 = O4; V5 = O5; V6 = O6; V7 = O7;
                }
            }
            if (active) {
                api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
                if (MODE == 2 && b == -2) {
                    O0 = V0; O1 = V1; O2 = V2; O3 = V3; O4 = V4; O5 = V5; O6 = V6; O7 = V7;
                }
            }
        }
        if (active) {
            api_sm3_store_digest32(out32 + idx * 32u, V0, V1, V2, V3, V4, V5, V6, V7);
        }
    }
#else
    __shared__ uint4 s_blk[4][256]; // 16 KiB/block: 4 warps x 2 blocks x 32 msgs x 64B (0-BC swiz4!)
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_m = lane >> 2; // 0..7 (8 messages per 256-bit load wave)
    const int sub_q = lane & 3;  // 0..3 (4 x 32B = 128B full L2 cacheline per message!)
    const int blk_half = sub_q >> 1;
    const int w_pair   = (sub_q & 1) * 2;

    const size_t warp_base0 = ((size_t)blockIdx.x * 4u + (size_t)wid) * 32u;
    const size_t warp_step  = (size_t)gridDim.x * 128u;
    const int n_blks = (int)(msg_len >> 6); // guaranteed even & >= 2
    const uint64_t bitlen = ((MODE == 0 ? 0ULL : 64ULL) + (uint64_t)msg_len) * 8ULL;
    const uint32_t bl_hi = (uint32_t)(bitlen >> 32);
    const uint32_t bl_lo = (uint32_t)bitlen;

    const int b_start = (MODE == 2) ? -2 : 0;
    const int b_end   = (MODE == 0) ? (n_blks + 1) : (n_blks + 2);

    for (size_t base = warp_base0; base < n_msgs; base += warp_step) {
        const size_t idx = base + (size_t)lane;
        const bool active = (idx < n_msgs);
        const bool full_warp = (base + 32u <= n_msgs);

        uint32_t V0, V1, V2, V3, V4, V5, V6, V7;
        uint32_t O0 = 0u, O1 = 0u, O2 = 0u, O3 = 0u, O4 = 0u, O5 = 0u, O6 = 0u, O7 = 0u;
        if (MODE == 1) {
            V0 = key_st.ipad_iv[0]; V1 = key_st.ipad_iv[1]; V2 = key_st.ipad_iv[2]; V3 = key_st.ipad_iv[3];
            V4 = key_st.ipad_iv[4]; V5 = key_st.ipad_iv[5]; V6 = key_st.ipad_iv[6]; V7 = key_st.ipad_iv[7];
        } else {
            V0 = 0x7380166fu; V1 = 0x4914b2b9u; V2 = 0x172442d7u; V3 = 0xda8a0600u;
            V4 = 0xa96f30bcu; V5 = 0x163138aau; V6 = 0xe38dee4du; V7 = 0xb0fb0e4eu;
        }

        const uint8_t* kptr = nullptr;
        size_t klen = 0u;
        if (MODE == 2 && active) {
            klen = key_lengths[idx];
            kptr = (klen > 0u && keys) ? (keys + key_offsets[idx]) : nullptr;
        }

        uint32_t W[16];
        #pragma unroll 1
        for (int b = b_start; b < b_end; ++b) {
            if (MODE == 2 && b < 0) {
                const uint32_t pad = (b == -2) ? 0x5c5c5c5cu : 0x36363636u;
                if (active) {
                    if (klen == 32u && (((uintptr_t)kptr & 15u) == 0u)) {
                        const uint4* kq = reinterpret_cast<const uint4*>(kptr);
                        uint4 k0 = __ldcg(kq + 0), k1 = __ldcg(kq + 1);
                        W[0] = api_bswap32(k0.x) ^ pad; W[1] = api_bswap32(k0.y) ^ pad;
                        W[2] = api_bswap32(k0.z) ^ pad; W[3] = api_bswap32(k0.w) ^ pad;
                        W[4] = api_bswap32(k1.x) ^ pad; W[5] = api_bswap32(k1.y) ^ pad;
                        W[6] = api_bswap32(k1.z) ^ pad; W[7] = api_bswap32(k1.w) ^ pad;
                        #pragma unroll
                        for (int i = 8; i < 16; ++i) W[i] = pad;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            size_t bi = (size_t)i * 4u;
                            uint32_t w = 0u;
                            if (bi + 0u < klen) w |= (uint32_t)kptr[bi + 0u] << 24;
                            if (bi + 1u < klen) w |= (uint32_t)kptr[bi + 1u] << 16;
                            if (bi + 2u < klen) w |= (uint32_t)kptr[bi + 2u] << 8;
                            if (bi + 3u < klen) w |= (uint32_t)kptr[bi + 3u];
                            W[i] = w ^ pad;
                        }
                    }
                    V0 = 0x7380166fu; V1 = 0x4914b2b9u; V2 = 0x172442d7u; V3 = 0xda8a0600u;
                    V4 = 0xa96f30bcu; V5 = 0x163138aau; V6 = 0xe38dee4du; V7 = 0xb0fb0e4eu;
                }
            } else if (b < n_blks) {
                if (full_warp) {
                    const int half_idx = b & 1;
                    if (half_idx == 0) {
                        #pragma unroll
                        for (int g = 0; g < 32; g += 8) {
                            const int m = g + sub_m;
                            const uint8_t* mptr = msgs + (base + (size_t)m) * msg_len + (size_t)b * 64u + (size_t)sub_q * 32u;
                            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                            uint64_t a0, a1, a2, a3;
                            asm("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];"
                                : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3) : "l"(reinterpret_cast<const uint64_t*>(mptr)));
                            s_blk[wid][blk_half * 128 + api_sm3_swiz4(m * 4 + w_pair + 0)] =
                                make_uint4((uint32_t)a0, (uint32_t)(a0 >> 32), (uint32_t)a1, (uint32_t)(a1 >> 32));
                            s_blk[wid][blk_half * 128 + api_sm3_swiz4(m * 4 + w_pair + 1)] =
                                make_uint4((uint32_t)a2, (uint32_t)(a2 >> 32), (uint32_t)a3, (uint32_t)(a3 >> 32));
                            #else
                            const uint4* qptr = reinterpret_cast<const uint4*>(mptr);
                            s_blk[wid][blk_half * 128 + api_sm3_swiz4(m * 4 + w_pair + 0)] = __ldcs(qptr + 0);
                            s_blk[wid][blk_half * 128 + api_sm3_swiz4(m * 4 + w_pair + 1)] = __ldcs(qptr + 1);
                            #endif
                        }
                        __syncwarp(0xFFFFFFFFu);
                    }
                    const uint4* ptr = &s_blk[wid][half_idx * 128];
                    uint4 v0 = ptr[api_sm3_swiz4(lane * 4 + 0)];
                    uint4 v1 = ptr[api_sm3_swiz4(lane * 4 + 1)];
                    uint4 v2 = ptr[api_sm3_swiz4(lane * 4 + 2)];
                    uint4 v3 = ptr[api_sm3_swiz4(lane * 4 + 3)];
                    W[0]  = api_bswap32(v0.x); W[1]  = api_bswap32(v0.y); W[2]  = api_bswap32(v0.z); W[3]  = api_bswap32(v0.w);
                    W[4]  = api_bswap32(v1.x); W[5]  = api_bswap32(v1.y); W[6]  = api_bswap32(v1.z); W[7]  = api_bswap32(v1.w);
                    W[8]  = api_bswap32(v2.x); W[9]  = api_bswap32(v2.y); W[10] = api_bswap32(v2.z); W[11] = api_bswap32(v2.w);
                    W[12] = api_bswap32(v3.x); W[13] = api_bswap32(v3.y); W[14] = api_bswap32(v3.z); W[15] = api_bswap32(v3.w);
                    if (half_idx == 1) __syncwarp(0xFFFFFFFFu);
                } else if (active) {
                    api_sm3_load_aligned32_block(msgs + idx * msg_len + (size_t)b * 64u, W);
                }
            } else if (b == n_blks) {
                W[0] = 0x80000000u;
                #pragma unroll
                for (int i = 1; i < 14; ++i) W[i] = 0u;
                W[14] = bl_hi;
                W[15] = bl_lo;
            } else {
                // Outer HMAC block (MODE == 1 or 2)
                W[0] = V0; W[1] = V1; W[2] = V2; W[3] = V3;
                W[4] = V4; W[5] = V5; W[6] = V6; W[7] = V7;
                W[8] = 0x80000000u;
                #pragma unroll
                for (int i = 9; i < 15; ++i) W[i] = 0u;
                W[15] = 768u;
                if (MODE == 1) {
                    V0 = key_st.opad_iv[0]; V1 = key_st.opad_iv[1]; V2 = key_st.opad_iv[2]; V3 = key_st.opad_iv[3];
                    V4 = key_st.opad_iv[4]; V5 = key_st.opad_iv[5]; V6 = key_st.opad_iv[6]; V7 = key_st.opad_iv[7];
                } else {
                    V0 = O0; V1 = O1; V2 = O2; V3 = O3; V4 = O4; V5 = O5; V6 = O6; V7 = O7;
                }
            }
            if (active) {
                api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
                if (MODE == 2 && b == -2) {
                    O0 = V0; O1 = V1; O2 = V2; O3 = V3; O4 = V4; O5 = V5; O6 = V6; O7 = V7;
                }
            }
        }
        if (active) {
            api_sm3_store_digest32(out32 + idx * 32u, V0, V1, V2, V3, V4, V5, V6, V7);
        }
    }
#endif
}

Status validate_sm3_spans(const uint8_t* msgs, const size_t* offsets,
                          const size_t* lengths, uint8_t* digests32_out,
                          size_t n_msgs, size_t& max_end_out,
                          bool* uniform_128b_out = nullptr, size_t* uniform_len_out = nullptr,
                          uint64_t max_msg_len = (1ULL << 61)) {
    max_end_out = 0;
    if (uniform_128b_out) *uniform_128b_out = false;
    if (uniform_len_out)  *uniform_len_out  = 0;
    if (!offsets || !lengths || !digests32_out) return Status::InvalidArg;
    if (n_msgs > SIZE_MAX / 32u || n_msgs > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    const size_t len0 = (n_msgs > 0) ? lengths[0] : 0u;
    bool u128 = (n_msgs >= 32u) && (len0 >= 128u) && ((len0 & 127u) == 0u);
    for (size_t i = 0; i < n_msgs; ++i) {
        if (lengths[i] >= max_msg_len) return Status::Overflow;
        if (lengths[i] > 0) {
            if (!msgs) return Status::InvalidArg;
            if (offsets[i] > SIZE_MAX - lengths[i]) return Status::Overflow;
            size_t end = offsets[i] + lengths[i];
            if (end > max_end_out) max_end_out = end;
        }
        if (u128 && (lengths[i] != len0 || offsets[i] != i * len0)) u128 = false;
    }
    if (uniform_128b_out) *uniform_128b_out = u128;
    if (uniform_len_out)  *uniform_len_out  = u128 ? len0 : 0u;
    return Status::Ok;
}

Status validate_sm3_key_spans(const uint8_t* keys, const size_t* key_offsets,
                              const size_t* key_lengths, size_t n_msgs, size_t& max_end_out,
                              bool* all_le64_out = nullptr) {
    max_end_out = 0;
    if (all_le64_out) *all_le64_out = true;
    if (!key_offsets || !key_lengths) return Status::InvalidArg;
    if (n_msgs > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (key_lengths[i] >= (1ULL << 61)) return Status::Overflow;
        if (key_lengths[i] > 64u && all_le64_out) *all_le64_out = false;
        if (key_lengths[i] > 0) {
            if (!keys) return Status::InvalidArg;
            if (key_offsets[i] > SIZE_MAX - key_lengths[i]) return Status::Overflow;
            size_t end = key_offsets[i] + key_lengths[i];
            if (end > max_end_out) max_end_out = end;
        }
    }
    return Status::Ok;
}

} // namespace

Status hash_messages_batch_async(GpuWorkspace& ws, const uint8_t* msgs, const size_t* offsets,
                                 const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    if (n_msgs == 0) return Status::Ok;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t max_end = 0, u_len = 0;
    bool u128 = false;
    Status vst = validate_sm3_spans(msgs, offsets, lengths, digests32_out, n_msgs, max_end, &u128, &u_len);
    if (vst != Status::Ok) return vst;

    auto* impl = ws.impl();
    const size_t off_bytes = u128 ? 0u : (n_msgs * sizeof(size_t));
    const size_t out_bytes = n_msgs * 32u;
    const size_t need = GpuWorkspace::Impl::align256(max_end)
                      + GpuWorkspace::Impl::align256(off_bytes) * 2u
                      + GpuWorkspace::Impl::align256(out_bytes);
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_msgs = (max_end > 0) ? impl->bump_dev<uint8_t>(max_end) : nullptr;
    size_t*  d_off  = u128 ? nullptr : impl->bump_dev<size_t>(n_msgs);
    size_t*  d_len  = u128 ? nullptr : impl->bump_dev<size_t>(n_msgs);
    uint8_t* d_out  = impl->bump_dev<uint8_t>(out_bytes);
    cudaStream_t st = impl->stream;

    cudaError_t err = cudaSuccess;
    if (max_end > 0) {
        err = cudaMemcpyAsync(d_msgs, msgs, max_end, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    int sms = query_gpu_hw_info().num_sms;
    if (u128) {
        size_t grid = std::min<size_t>((n_msgs + 127u) / 128u, (size_t)sms * 64u);
        if (grid == 0) grid = 1;
        Sm3HmacKeyState dummy_k{};
        k_sm3_api_uniform_128b<0><<<(unsigned)grid, 128, 0, st>>>(
            dummy_k, nullptr, nullptr, nullptr, d_msgs, u_len, d_out, n_msgs);
    } else {
        err = cudaMemcpyAsync(d_off, offsets, off_bytes, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
        err = cudaMemcpyAsync(d_len, lengths, off_bytes, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
        size_t grid = std::min<size_t>((n_msgs + 255u) / 256u, (size_t)sms * 32u);
        if (grid == 0) grid = 1;
        k_sm3_api_full_msg_batch<<<(unsigned)grid, 256, 0, st>>>(d_msgs, d_off, d_len, d_out, n_msgs);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    err = cudaMemcpyAsync(digests32_out, d_out, out_bytes, cudaMemcpyDeviceToHost, st);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status hash_messages_batch(GpuWorkspace& ws, const uint8_t* msgs, const size_t* offsets,
                           const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    Status st = hash_messages_batch_async(ws, msgs, offsets, lengths, digests32_out, n_msgs);
    if (st != Status::Ok || n_msgs == 0) return st;
    return ws.synchronize();
}

bool hash_messages_batch_cuda(const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    if (n_msgs == 0) return true;
    size_t max_end = 0, u_len = 0;
    bool u128 = false;
    if (validate_sm3_spans(msgs, offsets, lengths, digests32_out, n_msgs, max_end, &u128, &u_len) != Status::Ok) return false;
    CudaBuffer<uint8_t> d_msgs, d_out;
    CudaBuffer<size_t> d_off, d_len;
    if (max_end > 0) {
        GUOMI_CUDA_TRY(d_msgs.alloc(max_end));
        GUOMI_CUDA_TRY(cudaMemcpy(d_msgs.get(), msgs, max_end, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(d_out.alloc(n_msgs * 32u));
    int sms = query_gpu_hw_info().num_sms;
    if (u128) {
        size_t grid = std::min<size_t>((n_msgs + 127u) / 128u, (size_t)sms * 64u);
        if (grid == 0) grid = 1;
        Sm3HmacKeyState dummy_k{};
        k_sm3_api_uniform_128b<0><<<(unsigned)grid, 128>>>(
            dummy_k, nullptr, nullptr, nullptr, d_msgs.get(), u_len, d_out.get(), n_msgs);
    } else {
        GUOMI_CUDA_TRY(d_off.alloc(n_msgs));
        GUOMI_CUDA_TRY(d_len.alloc(n_msgs));
        GUOMI_CUDA_TRY(cudaMemcpy(d_off.get(), offsets, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
        GUOMI_CUDA_TRY(cudaMemcpy(d_len.get(), lengths, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
        size_t grid = std::min<size_t>((n_msgs + 255u) / 256u, (size_t)sms * 32u);
        if (grid == 0) grid = 1;
        k_sm3_api_full_msg_batch<<<(unsigned)grid, 256>>>(d_msgs.get(), d_off.get(), d_len.get(), d_out.get(), n_msgs);
    }
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(digests32_out, d_out.get(), n_msgs * 32u, cudaMemcpyDeviceToHost));
    return true;
}

Status hmac_messages_batch_async(GpuWorkspace& ws, const uint8_t* key, size_t key_len,
                                 const uint8_t* msgs, const size_t* offsets,
                                 const size_t* lengths, uint8_t* macs32_out, size_t n_msgs) {
    if (key_len > 0 && !key) return Status::InvalidArg;
    if (key_len >= (1ULL << 61)) return Status::Overflow;
    if (n_msgs == 0) return Status::Ok;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t max_end = 0, u_len = 0;
    bool u128 = false;
    Status vst = validate_sm3_spans(msgs, offsets, lengths, macs32_out, n_msgs, max_end, &u128, &u_len, (1ULL << 61) - 64ULL);
    if (vst != Status::Ok) return vst;

    Sm3HmacKeyState key_st{};
    SecureZeroGuard key_guard(&key_st, sizeof(key_st));
    Status kst = sm3_hmac_init_key(key_st, key, key_len);
    if (kst != Status::Ok) return kst;

    auto* impl = ws.impl();
    const size_t off_bytes = u128 ? 0u : (n_msgs * sizeof(size_t));
    const size_t out_bytes = n_msgs * 32u;
    const size_t need = GpuWorkspace::Impl::align256(max_end)
                      + GpuWorkspace::Impl::align256(off_bytes) * 2u
                      + GpuWorkspace::Impl::align256(out_bytes);
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_msgs = (max_end > 0) ? impl->bump_dev<uint8_t>(max_end) : nullptr;
    size_t*  d_off  = u128 ? nullptr : impl->bump_dev<size_t>(n_msgs);
    size_t*  d_len  = u128 ? nullptr : impl->bump_dev<size_t>(n_msgs);
    uint8_t* d_out  = impl->bump_dev<uint8_t>(out_bytes);
    cudaStream_t st = impl->stream;

    cudaError_t err = cudaSuccess;
    if (max_end > 0) {
        err = cudaMemcpyAsync(d_msgs, msgs, max_end, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    int sms = query_gpu_hw_info().num_sms;
    if (u128) {
        size_t grid = std::min<size_t>((n_msgs + 127u) / 128u, (size_t)sms * 64u);
        if (grid == 0) grid = 1;
        k_sm3_api_uniform_128b<1><<<(unsigned)grid, 128, 0, st>>>(
            key_st, nullptr, nullptr, nullptr, d_msgs, u_len, d_out, n_msgs);
    } else {
        err = cudaMemcpyAsync(d_off, offsets, off_bytes, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
        err = cudaMemcpyAsync(d_len, lengths, off_bytes, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
        size_t grid = std::min<size_t>((n_msgs + 255u) / 256u, (size_t)sms * 32u);
        if (grid == 0) grid = 1;
        k_sm3_api_hmac_batch<<<(unsigned)grid, 256, 0, st>>>(key_st, d_msgs, d_off, d_len, d_out, n_msgs);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    err = cudaMemcpyAsync(macs32_out, d_out, out_bytes, cudaMemcpyDeviceToHost, st);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status hmac_messages_batch(GpuWorkspace& ws, const uint8_t* key, size_t key_len,
                           const uint8_t* msgs, const size_t* offsets,
                           const size_t* lengths, uint8_t* macs32_out, size_t n_msgs) {
    Status st = hmac_messages_batch_async(ws, key, key_len, msgs, offsets, lengths, macs32_out, n_msgs);
    if (st != Status::Ok || n_msgs == 0) return st;
    return ws.synchronize();
}

bool hmac_messages_batch_cuda(const uint8_t* key, size_t key_len,
                              const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* macs32_out, size_t n_msgs) {
    if (key_len > 0 && !key) return false;
    if (key_len >= (1ULL << 61)) return false;
    if (n_msgs == 0) return true;
    size_t max_end = 0, u_len = 0;
    bool u128 = false;
    if (validate_sm3_spans(msgs, offsets, lengths, macs32_out, n_msgs, max_end, &u128, &u_len, (1ULL << 61) - 64ULL) != Status::Ok)
        return false;

    Sm3HmacKeyState key_st{};
    SecureZeroGuard key_guard(&key_st, sizeof(key_st));
    if (sm3_hmac_init_key(key_st, key, key_len) != Status::Ok) return false;

    CudaBuffer<uint8_t> d_msgs, d_out;
    CudaBuffer<size_t> d_off, d_len;
    if (max_end > 0) {
        GUOMI_CUDA_TRY(d_msgs.alloc(max_end));
        GUOMI_CUDA_TRY(cudaMemcpy(d_msgs.get(), msgs, max_end, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(d_out.alloc(n_msgs * 32u));
    int sms = query_gpu_hw_info().num_sms;
    if (u128) {
        size_t grid = std::min<size_t>((n_msgs + 127u) / 128u, (size_t)sms * 64u);
        if (grid == 0) grid = 1;
        k_sm3_api_uniform_128b<1><<<(unsigned)grid, 128>>>(
            key_st, nullptr, nullptr, nullptr, d_msgs.get(), u_len, d_out.get(), n_msgs);
    } else {
        GUOMI_CUDA_TRY(d_off.alloc(n_msgs));
        GUOMI_CUDA_TRY(d_len.alloc(n_msgs));
        GUOMI_CUDA_TRY(cudaMemcpy(d_off.get(), offsets, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
        GUOMI_CUDA_TRY(cudaMemcpy(d_len.get(), lengths, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
        size_t grid = std::min<size_t>((n_msgs + 255u) / 256u, (size_t)sms * 32u);
        if (grid == 0) grid = 1;
        k_sm3_api_hmac_batch<<<(unsigned)grid, 256>>>(key_st, d_msgs.get(), d_off.get(), d_len.get(), d_out.get(), n_msgs);
    }
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(macs32_out, d_out.get(), n_msgs * 32u, cudaMemcpyDeviceToHost));
    return true;
}

Status hmac_multi_key_batch_async(GpuWorkspace& ws,
                                  const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                                  const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                  uint8_t* macs32_out, size_t n_msgs) {
    if (n_msgs == 0) return Status::Ok;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t max_key_end = 0, max_msg_end = 0, u_len = 0;
    bool all_k_le64 = true, u128 = false;
    Status kst = validate_sm3_key_spans(keys, key_offsets, key_lengths, n_msgs, max_key_end, &all_k_le64);
    if (kst != Status::Ok) return kst;
    Status mst = validate_sm3_spans(msgs, msg_offsets, msg_lengths, macs32_out, n_msgs, max_msg_end, &u128, &u_len, (1ULL << 61) - 64ULL);
    if (mst != Status::Ok) return mst;
    const bool fast_mk = u128 && all_k_le64;

    auto* impl = ws.impl();
    const size_t off_bytes = n_msgs * sizeof(size_t);
    const size_t out_bytes = n_msgs * 32u;
    const size_t need_dev = GpuWorkspace::Impl::align256(max_msg_end)
                          + GpuWorkspace::Impl::align256(off_bytes) * (fast_mk ? 2u : 4u)
                          + GpuWorkspace::Impl::align256(out_bytes);
    Status ast = impl->ensure_dev_arena(need_dev);
    if (ast != Status::Ok) return ast;
    if (max_key_end > 0) {
        Status sst = impl->ensure_secret_arena(GpuWorkspace::Impl::align256(max_key_end));
        if (sst != Status::Ok) return sst;
    }

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_keys = (max_key_end > 0) ? impl->bump_secret<uint8_t>(max_key_end) : nullptr;
    uint8_t* d_msgs = (max_msg_end > 0) ? impl->bump_dev<uint8_t>(max_msg_end) : nullptr;
    size_t*  d_koff = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_klen = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_moff = fast_mk ? nullptr : impl->bump_dev<size_t>(n_msgs);
    size_t*  d_mlen = fast_mk ? nullptr : impl->bump_dev<size_t>(n_msgs);
    uint8_t* d_out  = impl->bump_dev<uint8_t>(out_bytes);
    cudaStream_t st = impl->stream;

    cudaError_t err = cudaSuccess;
    if (max_key_end > 0) {
        err = cudaMemcpyAsync(d_keys, keys, max_key_end, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    if (max_msg_end > 0) {
        err = cudaMemcpyAsync(d_msgs, msgs, max_msg_end, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->scrub_secret_async(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    err = cudaMemcpyAsync(d_koff, key_offsets, off_bytes, cudaMemcpyHostToDevice, st);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_klen, key_lengths, off_bytes, cudaMemcpyHostToDevice, st);
    if (!fast_mk) {
        if (err == cudaSuccess) err = cudaMemcpyAsync(d_moff, msg_offsets, off_bytes, cudaMemcpyHostToDevice, st);
        if (err == cudaSuccess) err = cudaMemcpyAsync(d_mlen, msg_lengths, off_bytes, cudaMemcpyHostToDevice, st);
    }
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->scrub_secret_async(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    int sms = query_gpu_hw_info().num_sms;
    if (fast_mk) {
        size_t grid = std::min<size_t>((n_msgs + 127u) / 128u, (size_t)sms * 64u);
        if (grid == 0) grid = 1;
        Sm3HmacKeyState dummy_k{};
        k_sm3_api_uniform_128b<2><<<(unsigned)grid, 128, 0, st>>>(
            dummy_k, d_keys, d_koff, d_klen, d_msgs, u_len, d_out, n_msgs);
    } else {
        size_t grid = std::min<size_t>((n_msgs + 255u) / 256u, (size_t)sms * 32u);
        if (grid == 0) grid = 1;
        k_sm3_api_hmac_multi_key_batch<<<(unsigned)grid, 256, 0, st>>>(
            d_keys, d_koff, d_klen, d_msgs, d_moff, d_mlen, d_out, n_msgs);
    }
    err = cudaGetLastError();
    impl->scrub_secret_async();
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    err = cudaMemcpyAsync(macs32_out, d_out, out_bytes, cudaMemcpyDeviceToHost, st);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status hmac_multi_key_batch(GpuWorkspace& ws,
                            const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                            const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                            uint8_t* macs32_out, size_t n_msgs) {
    Status st = hmac_multi_key_batch_async(ws, keys, key_offsets, key_lengths,
                                           msgs, msg_offsets, msg_lengths, macs32_out, n_msgs);
    if (st != Status::Ok || n_msgs == 0) return st;
    return ws.synchronize();
}

bool hmac_multi_key_batch_cuda(const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                               const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                               uint8_t* macs32_out, size_t n_msgs) {
    if (n_msgs == 0) return true;
    size_t max_key_end = 0, max_msg_end = 0, u_len = 0;
    bool all_k_le64 = true, u128 = false;
    if (validate_sm3_key_spans(keys, key_offsets, key_lengths, n_msgs, max_key_end, &all_k_le64) != Status::Ok) return false;
    if (validate_sm3_spans(msgs, msg_offsets, msg_lengths, macs32_out, n_msgs, max_msg_end, &u128, &u_len, (1ULL << 61) - 64ULL) != Status::Ok)
        return false;
    const bool fast_mk = u128 && all_k_le64;

    CudaBuffer<uint8_t> d_keys(true); // secret: zeroed on destruction
    CudaBuffer<uint8_t> d_msgs, d_out;
    CudaBuffer<size_t> d_koff, d_klen, d_moff, d_mlen;
    if (max_key_end > 0) {
        GUOMI_CUDA_TRY(d_keys.alloc(max_key_end));
        GUOMI_CUDA_TRY(cudaMemcpy(d_keys.get(), keys, max_key_end, cudaMemcpyHostToDevice));
    }
    if (max_msg_end > 0) {
        GUOMI_CUDA_TRY(d_msgs.alloc(max_msg_end));
        GUOMI_CUDA_TRY(cudaMemcpy(d_msgs.get(), msgs, max_msg_end, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(d_koff.alloc(n_msgs));
    GUOMI_CUDA_TRY(d_klen.alloc(n_msgs));
    GUOMI_CUDA_TRY(d_out.alloc(n_msgs * 32u));
    GUOMI_CUDA_TRY(cudaMemcpy(d_koff.get(), key_offsets, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_klen.get(), key_lengths, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
    int sms = query_gpu_hw_info().num_sms;
    if (fast_mk) {
        size_t grid = std::min<size_t>((n_msgs + 127u) / 128u, (size_t)sms * 64u);
        if (grid == 0) grid = 1;
        Sm3HmacKeyState dummy_k{};
        k_sm3_api_uniform_128b<2><<<(unsigned)grid, 128>>>(
            dummy_k, d_keys.get(), d_koff.get(), d_klen.get(), d_msgs.get(), u_len, d_out.get(), n_msgs);
    } else {
        GUOMI_CUDA_TRY(d_moff.alloc(n_msgs));
        GUOMI_CUDA_TRY(d_mlen.alloc(n_msgs));
        GUOMI_CUDA_TRY(cudaMemcpy(d_moff.get(), msg_offsets, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
        GUOMI_CUDA_TRY(cudaMemcpy(d_mlen.get(), msg_lengths, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
        size_t grid = std::min<size_t>((n_msgs + 255u) / 256u, (size_t)sms * 32u);
        if (grid == 0) grid = 1;
        k_sm3_api_hmac_multi_key_batch<<<(unsigned)grid, 256>>>(
            d_keys.get(), d_koff.get(), d_klen.get(),
            d_msgs.get(), d_moff.get(), d_mlen.get(), d_out.get(), n_msgs);
    }
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(macs32_out, d_out.get(), n_msgs * 32u, cudaMemcpyDeviceToHost));
    return true;
}

namespace detail {

bool prepare_sm3_hmac_key_state(const uint8_t* key, size_t key_len,
                                uint32_t ipad_iv_out[8], uint32_t opad_iv_out[8]) {
    if (!ipad_iv_out || !opad_iv_out) return false;
    Sm3HmacKeyState ks{};
    SecureZeroGuard g(&ks, sizeof(ks));
    if (sm3_hmac_init_key(ks, key, key_len) != Status::Ok) return false;
    std::memcpy(ipad_iv_out, ks.ipad_iv, 8u * sizeof(uint32_t));
    std::memcpy(opad_iv_out, ks.opad_iv, 8u * sizeof(uint32_t));
    return true;
}

void launch_sm3_uniform_128b_dev(int mode,
                                 const uint32_t ipad_iv[8], const uint32_t opad_iv[8],
                                 const uint8_t* d_keys, const size_t* d_koff, const size_t* d_klen,
                                 const uint8_t* d_msgs, size_t msg_len,
                                 uint8_t* d_out32, size_t n_msgs, int sms) {
    if (n_msgs == 0u) return;
    size_t grid = std::min<size_t>((n_msgs + 127u) / 128u, (size_t)std::max(1, sms) * 64u);
    if (grid == 0u) grid = 1u;
    Sm3HmacKeyState ks{};
    if (ipad_iv && opad_iv) {
        std::memcpy(ks.ipad_iv, ipad_iv, 8u * sizeof(uint32_t));
        std::memcpy(ks.opad_iv, opad_iv, 8u * sizeof(uint32_t));
    }
    if (mode == 0) {
        k_sm3_api_uniform_128b<0><<<(unsigned)grid, 128>>>(
            ks, nullptr, nullptr, nullptr, d_msgs, msg_len, d_out32, n_msgs);
    } else if (mode == 1) {
        k_sm3_api_uniform_128b<1><<<(unsigned)grid, 128>>>(
            ks, nullptr, nullptr, nullptr, d_msgs, msg_len, d_out32, n_msgs);
    } else {
        k_sm3_api_uniform_128b<2><<<(unsigned)grid, 128>>>(
            ks, d_keys, d_koff, d_klen, d_msgs, msg_len, d_out32, n_msgs);
    }
}

} // namespace detail

} // namespace sm3
} // namespace guomi
