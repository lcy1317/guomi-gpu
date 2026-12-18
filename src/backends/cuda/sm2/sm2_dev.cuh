#pragma once
#include <cstdint>
#include <cstddef>
#include "sm2_g_comb.cuh"
#include "backends/cuda/maca_compat.cuh"

namespace guomi {
namespace sm2 {

struct alignas(32) U256 { uint32_t v[8]; };
struct U512 { uint32_t v[16]; };
struct alignas(32) Affine { U256 x, y; };
struct Jac { U256 X, Y, Z; bool inf; };
struct XYZZ { U256 X, Y, ZZ, ZZZ; bool inf; };

// ============================================================================
// GM/T 0003-2012 SM2 Curve Constants (R = 2^256 Montgomery Form)
// p = 2^256 - 2^224 - 2^96 + 2^64 - 1  (-p^-1 mod 2^64 == +1!)
// ============================================================================
static __device__ __constant__ uint32_t DC_SM2_P[8] = {
    0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
static __device__ __constant__ uint32_t DC_SM2_P_R1[8] = {
    0x00000001u, 0x00000000u, 0xFFFFFFFFu, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u
};
static __device__ __constant__ uint32_t DC_SM2_P_R2[8] = {
    0x00000003u, 0x00000002u, 0xFFFFFFFFu, 0x00000002u,
    0x00000001u, 0x00000001u, 0x00000002u, 0x00000004u
};

static __device__ __constant__ uint32_t DC_SM2_N[8] = {
    0x39D54123u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
// n - 1 (for strict private key validation: 1 <= d <= n - 2)
static __device__ __constant__ uint32_t DC_SM2_NM1[8] = {
    0x39D54122u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
// p - n (for exact guarded zero-inversion SM2 verify: x_exp + n < p iff x_exp < p - n)
static __device__ __constant__ uint32_t DC_SM2_P_MINUS_N[8] = {
    0xC62ABEDCu, 0xAC440BF6u, 0xDE39FAD5u, 0x8DFC2093u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
};
// n * 2^256 mod p (precomputed Montgomery form of n mod p for zero-cost Verify x_exp+n check!)
static __device__ __constant__ uint32_t DC_SM2_N_MONT_P[8] = {
    0x215B19C3u, 0xE785D89Fu, 0x726ECAD2u, 0xABD9208Fu,
    0x53BBF408u, 0x21C6052Au, 0x7203DF6Cu, 0x215B19C2u
};
static constexpr uint32_t SM2_N_INV32 = 0x72350975u;

static __device__ __constant__ uint32_t DC_SM2_GX[8] = {
    0x334C74C7u, 0x715A4589u, 0xF2660BE1u, 0x8FE30BBFu,
    0x6A39C994u, 0x5F990446u, 0x1F198119u, 0x32C4AE2Cu
};
static __device__ __constant__ uint32_t DC_SM2_GY[8] = {
    0x2139F0A0u, 0x02DF32E5u, 0xC62A4740u, 0xD0A9877Cu,
    0x6B692153u, 0x59BDCEE3u, 0xF4F6779Cu, 0xBC3736A2u
};

static __device__ __forceinline__ void u256_zero(U256& a) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) a.v[i] = 0u;
}
static __device__ __forceinline__ void u256_copy(U256& d, const U256& s) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) d.v[i] = s.v[i];
}
static __device__ __forceinline__ void u256_load(U256& d, const uint32_t s[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) d.v[i] = s[i];
}
static __device__ __forceinline__ bool u256_is_zero(const U256& a) {
    return (a.v[0]|a.v[1]|a.v[2]|a.v[3]|a.v[4]|a.v[5]|a.v[6]|a.v[7]) == 0u;
}
static __device__ __forceinline__ bool u256_lt_const(const U256& a, const uint32_t c[8]) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] != c[i]) return a.v[i] < c[i];
    }
    return false;
}
static __device__ __forceinline__ void fp_set_one(U256& r) { u256_load(r, DC_SM2_P_R1); }

// ============================================================================
// Field Arithmetic Engine:
//   - CUDA: Pure-PTX 8x32 Comba MAD96 + Radix-2^64 Zero-Mul Solinas-Montgomery
//   - MACA (xcore1002): Native 9x29 Comba mad_u32 Engine (32.2 Gmul/s, 36.6 Gsqr/s)
// ============================================================================
#if defined(__MACACC__)

static __device__ __forceinline__ void sm2_csub_p(U256& r, const uint32_t t[8], uint32_t c) {
    uint32_t s[8], bw = 0, dummy = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = __builtin_subc(t[i], DC_SM2_P[i], bw, &bw);
    uint32_t hi = __builtin_subc(c, 0u, bw, &dummy);
    asm("" : "+r"(hi));
    bool use_t = ((int32_t)hi < 0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = use_t ? t[i] : s[i];
}

static __device__ __forceinline__ void fp_add(U256& r, const U256& a, const U256& b) {
    uint32_t t[8], c = 0, dummy = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = __builtin_addc(a.v[i], b.v[i], c, &c);
    uint32_t carry = __builtin_addc(0u, 0u, c, &dummy);
    sm2_csub_p(r, t, carry);
}

static __device__ __forceinline__ void fp_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t[8], bw = 0, c = 0, dummy = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = __builtin_subc(a.v[i], b.v[i], bw, &bw);
    uint32_t mask = __builtin_subc(0u, 0u, bw, &dummy);
    asm("" : "+r"(mask));
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = __builtin_addc(t[i], DC_SM2_P[i] & mask, c, &c);
}

static __device__ __forceinline__ void fp_neg(U256& r, const U256& a) {
    uint32_t nz = a.v[0]|a.v[1]|a.v[2]|a.v[3]|a.v[4]|a.v[5]|a.v[6]|a.v[7];
    uint32_t mask = (nz != 0u) ? 0xFFFFFFFFu : 0u;
    uint32_t bw = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = __builtin_subc(DC_SM2_P[i], a.v[i], bw, &bw) & mask;
}

static __device__ __forceinline__ void fp_dbl(U256& r, const U256& a) {
    uint32_t c = a.v[7] >> 31;
    uint32_t t[8];
    t[7] = __funnelshift_l(a.v[6], a.v[7], 1);
    t[6] = __funnelshift_l(a.v[5], a.v[6], 1);
    t[5] = __funnelshift_l(a.v[4], a.v[5], 1);
    t[4] = __funnelshift_l(a.v[3], a.v[4], 1);
    t[3] = __funnelshift_l(a.v[2], a.v[3], 1);
    t[2] = __funnelshift_l(a.v[1], a.v[2], 1);
    t[1] = __funnelshift_l(a.v[0], a.v[1], 1);
    t[0] = a.v[0] << 1;
    sm2_csub_p(r, t, c);
}

static __device__ __forceinline__ void fp_tpl(U256& r, const U256& a) { U256 t; fp_dbl(t, a); fp_add(r, t, a); }

static __device__ __forceinline__ void fp_fold_small(U256& r, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                              uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7, uint32_t k) {
    uint32_t t[8] = {t0, t1, t2, t3, t4, t5, t6, t7};
    uint32_t c = 0, bw = 0, dummy = 0;
    t[0] = __builtin_addc(t[0], k,  c, &c);
    t[1] = __builtin_addc(t[1], 0u, c, &c);
    t[2] = __builtin_addc(t[2], 0u, c, &c);
    t[3] = __builtin_addc(t[3], k,  c, &c);
    t[4] = __builtin_addc(t[4], 0u, c, &c);
    t[5] = __builtin_addc(t[5], 0u, c, &c);
    t[6] = __builtin_addc(t[6], 0u, c, &c);
    t[7] = __builtin_addc(t[7], k,  c, &c);
    uint32_t c_hi = __builtin_addc(0u, 0u, c, &dummy);
    t[2] = __builtin_subc(t[2], k,  bw, &bw);
    t[3] = __builtin_subc(t[3], 0u, bw, &bw);
    t[4] = __builtin_subc(t[4], 0u, bw, &bw);
    t[5] = __builtin_subc(t[5], 0u, bw, &bw);
    t[6] = __builtin_subc(t[6], 0u, bw, &bw);
    t[7] = __builtin_subc(t[7], 0u, bw, &bw);
    uint32_t net_c = __builtin_subc(c_hi, 0u, bw, &dummy);
    sm2_csub_p(r, t, net_c);
}

static __device__ __forceinline__ void fp_mul4(U256& r, const U256& a) {
    uint32_t k  = a.v[7] >> 30;
    uint32_t t7 = __funnelshift_l(a.v[6], a.v[7], 2);
    uint32_t t6 = __funnelshift_l(a.v[5], a.v[6], 2);
    uint32_t t5 = __funnelshift_l(a.v[4], a.v[5], 2);
    uint32_t t4 = __funnelshift_l(a.v[3], a.v[4], 2);
    uint32_t t3 = __funnelshift_l(a.v[2], a.v[3], 2);
    uint32_t t2 = __funnelshift_l(a.v[1], a.v[2], 2);
    uint32_t t1 = __funnelshift_l(a.v[0], a.v[1], 2);
    uint32_t t0 = a.v[0] << 2;
    fp_fold_small(r, t0, t1, t2, t3, t4, t5, t6, t7, k);
}

static __device__ __forceinline__ void fp_mul8(U256& r, const U256& a) {
    uint32_t k  = a.v[7] >> 29;
    uint32_t t7 = __funnelshift_l(a.v[6], a.v[7], 3);
    uint32_t t6 = __funnelshift_l(a.v[5], a.v[6], 3);
    uint32_t t5 = __funnelshift_l(a.v[4], a.v[5], 3);
    uint32_t t4 = __funnelshift_l(a.v[3], a.v[4], 3);
    uint32_t t3 = __funnelshift_l(a.v[2], a.v[3], 3);
    uint32_t t2 = __funnelshift_l(a.v[1], a.v[2], 3);
    uint32_t t1 = __funnelshift_l(a.v[0], a.v[1], 3);
    uint32_t t0 = a.v[0] << 3;
    fp_fold_small(r, t0, t1, t2, t3, t4, t5, t6, t7, k);
}

static __device__ __forceinline__ void u512_mul_comba(U512& s, const U256& a, const U256& b) {
    uint32_t w[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t ai = a.v[i];
        uint64_t c = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint64_t sc = (uint64_t)w[i + j] + c;
            uint64_t t = sc + (uint64_t)ai * (uint64_t)b.v[j];
            w[i + j] = (uint32_t)t;
            c = t >> 32;
        }
        w[i + 8] = (uint32_t)c;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) s.v[i] = w[i];
}

static __device__ __forceinline__ void u512_sqr_comba(U512& s, const U256& a) {
    u512_mul_comba(s, a, a);
}

static __device__ __forceinline__ void fp_mont_red_r64(U256& r, const U512& c) {
    uint64_t w[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = (uint64_t)c.v[2 * i] | ((uint64_t)c.v[2 * i + 1] << 32);
    }
    uint64_t carry_hi = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        // One 64-bit Solinas-Montgomery step: add u * P_SM2 where u = w[k] (-P^-1 mod 2^64 == +1)
        // P_SM2 = 2^256 - 2^224 - 2^96 + 2^64 - 1
        // u * (2^256 - 2^224 - 2^96 + 2^64 - 1) cancels w[k] and adds u at +64, -u at +96, -u at +224, +u at +256!
        uint64_t u = w[k];
        uint32_t u0 = (uint32_t)u, u1 = (uint32_t)(u >> 32);
        // Represent w[k+1..k+4] as 8 uint32_t + top carry
        uint32_t x[8];
        x[0] = (uint32_t)w[k+1]; x[1] = (uint32_t)(w[k+1] >> 32);
        x[2] = (uint32_t)w[k+2]; x[3] = (uint32_t)(w[k+2] >> 32);
        x[4] = (uint32_t)w[k+3]; x[5] = (uint32_t)(w[k+3] >> 32);
        x[6] = (uint32_t)w[k+4]; x[7] = (uint32_t)(w[k+4] >> 32);
        uint64_t ac = (uint64_t)x[0] + u0; x[0] = (uint32_t)ac; ac >>= 32;
        ac += (uint64_t)x[1] + u1; x[1] = (uint32_t)ac; ac >>= 32;
        ac += x[2]; x[2] = (uint32_t)ac; ac >>= 32;
        ac += x[3]; x[3] = (uint32_t)ac; ac >>= 32;
        ac += x[4]; x[4] = (uint32_t)ac; ac >>= 32;
        ac += x[5]; x[5] = (uint32_t)ac; ac >>= 32;
        ac += (uint64_t)x[6] + u0; x[6] = (uint32_t)ac; ac >>= 32;
        ac += (uint64_t)x[7] + u1; x[7] = (uint32_t)ac; ac >>= 32;
        uint64_t bw = 0;
        auto subw = [&](int idx, uint32_t v) {
            uint64_t sub = (uint64_t)v + bw;
            uint64_t xi = (uint64_t)x[idx];
            x[idx] = (uint32_t)(xi - sub);
            bw = (xi < sub) ? 1ULL : 0ULL;
        };
        subw(1, u0); subw(2, u1); subw(3, 0); subw(4, 0);
        subw(5, u0); subw(6, u1); subw(7, 0);
        uint64_t step_c = ac - bw;
        w[k+1] = (uint64_t)x[0] | ((uint64_t)x[1] << 32);
        w[k+2] = (uint64_t)x[2] | ((uint64_t)x[3] << 32);
        w[k+3] = (uint64_t)x[4] | ((uint64_t)x[5] << 32);
        w[k+4] = (uint64_t)x[6] | ((uint64_t)x[7] << 32);
        if (k < 3) {
            uint64_t sc = step_c;
            for (int j = k + 5; j < 8 && sc; ++j) {
                uint64_t nw = w[j] + sc;
                sc = (nw < w[j]) ? 1ULL : 0ULL;
                w[j] = nw;
            }
            carry_hi += sc;
        } else {
            carry_hi += step_c;
        }
    }
    uint32_t t[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        t[2 * i]     = (uint32_t)w[4 + i];
        t[2 * i + 1] = (uint32_t)(w[4 + i] >> 32);
    }
    sm2_csub_p(r, t, (uint32_t)carry_hi);
}

// Verified 9x29 Comba mad_u32 Drop-in U256 Montgomery Mul & Sqr mod SM2_P
// -p_SM2^{-1} mod 2^29 == +1 (0 p_inv muls!), 32.22 Gmul/s & 36.63 Gsqr/s on C550!
#define SM2_R29_MAD(acc, x, y) do { (acc) += (uint64_t)(x) * (uint64_t)(y); } while (0)

static __device__ __forceinline__ void fp_mul(U256& r, const U256& a, const U256& b) {
    constexpr uint32_t P0 = 0x1FFFFFFFu, P1 = 0x1FFFFFFFu, P2 = 0x0000003Fu, P3 = 0x1FFFFE00u;
    constexpr uint32_t P4 = 0x1FFFFFFFu, P5 = 0x1FFFFFFFu, P6 = 0x1FFFFFFFu, P7 = 0x1FDFFFFFu, P8 = 0x00FFFFFFu;
    uint32_t a0 = (a.v[0] << 5) & 0x1FFFFFFFu;
    uint32_t a1 = ((a.v[0] >> 24) | (a.v[1] << 8)) & 0x1FFFFFFFu;
    uint32_t a2 = ((a.v[1] >> 21) | (a.v[2] << 11)) & 0x1FFFFFFFu;
    uint32_t a3 = ((a.v[2] >> 18) | (a.v[3] << 14)) & 0x1FFFFFFFu;
    uint32_t a4 = ((a.v[3] >> 15) | (a.v[4] << 17)) & 0x1FFFFFFFu;
    uint32_t a5 = ((a.v[4] >> 12) | (a.v[5] << 20)) & 0x1FFFFFFFu;
    uint32_t a6 = ((a.v[5] >> 9)  | (a.v[6] << 23)) & 0x1FFFFFFFu;
    uint32_t a7 = ((a.v[6] >> 6)  | (a.v[7] << 26)) & 0x1FFFFFFFu;
    uint32_t a8 =  (a.v[7] >> 3);

    uint32_t b0 = b.v[0] & 0x1FFFFFFFu;
    uint32_t b1 = ((b.v[0] >> 29) | (b.v[1] << 3)) & 0x1FFFFFFFu;
    uint32_t b2 = ((b.v[1] >> 26) | (b.v[2] << 6)) & 0x1FFFFFFFu;
    uint32_t b3 = ((b.v[2] >> 23) | (b.v[3] << 9)) & 0x1FFFFFFFu;
    uint32_t b4 = ((b.v[3] >> 20) | (b.v[4] << 12)) & 0x1FFFFFFFu;
    uint32_t b5 = ((b.v[4] >> 17) | (b.v[5] << 15)) & 0x1FFFFFFFu;
    uint32_t b6 = ((b.v[5] >> 14) | (b.v[6] << 18)) & 0x1FFFFFFFu;
    uint32_t b7 = ((b.v[6] >> 11) | (b.v[7] << 21)) & 0x1FFFFFFFu;
    uint32_t b8 =  (b.v[7] >> 8);

    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8;
    uint64_t acc = 0;

    SM2_R29_MAD(acc,a0,b0);
    u0 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u0,P0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b1); SM2_R29_MAD(acc,a1,b0); SM2_R29_MAD(acc,u0,P1);
    u1 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u1,P0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b2); SM2_R29_MAD(acc,a1,b1); SM2_R29_MAD(acc,a2,b0); SM2_R29_MAD(acc,u0,P2); SM2_R29_MAD(acc,u1,P1);
    u2 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u2,P0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b3); SM2_R29_MAD(acc,a1,b2); SM2_R29_MAD(acc,a2,b1); SM2_R29_MAD(acc,a3,b0); SM2_R29_MAD(acc,u0,P3); SM2_R29_MAD(acc,u1,P2); SM2_R29_MAD(acc,u2,P1);
    u3 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u3,P0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b4); SM2_R29_MAD(acc,a1,b3); SM2_R29_MAD(acc,a2,b2); SM2_R29_MAD(acc,a3,b1); SM2_R29_MAD(acc,a4,b0); SM2_R29_MAD(acc,u0,P4); SM2_R29_MAD(acc,u1,P3); SM2_R29_MAD(acc,u2,P2); SM2_R29_MAD(acc,u3,P1);
    u4 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u4,P0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b5); SM2_R29_MAD(acc,a1,b4); SM2_R29_MAD(acc,a2,b3); SM2_R29_MAD(acc,a3,b2); SM2_R29_MAD(acc,a4,b1); SM2_R29_MAD(acc,a5,b0); SM2_R29_MAD(acc,u0,P5); SM2_R29_MAD(acc,u1,P4); SM2_R29_MAD(acc,u2,P3); SM2_R29_MAD(acc,u3,P2); SM2_R29_MAD(acc,u4,P1);
    u5 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u5,P0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b6); SM2_R29_MAD(acc,a1,b5); SM2_R29_MAD(acc,a2,b4); SM2_R29_MAD(acc,a3,b3); SM2_R29_MAD(acc,a4,b2); SM2_R29_MAD(acc,a5,b1); SM2_R29_MAD(acc,a6,b0); SM2_R29_MAD(acc,u0,P6); SM2_R29_MAD(acc,u1,P5); SM2_R29_MAD(acc,u2,P4); SM2_R29_MAD(acc,u3,P3); SM2_R29_MAD(acc,u4,P2); SM2_R29_MAD(acc,u5,P1);
    u6 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u6,P0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b7); SM2_R29_MAD(acc,a1,b6); SM2_R29_MAD(acc,a2,b5); SM2_R29_MAD(acc,a3,b4); SM2_R29_MAD(acc,a4,b3); SM2_R29_MAD(acc,a5,b2); SM2_R29_MAD(acc,a6,b1); SM2_R29_MAD(acc,a7,b0); SM2_R29_MAD(acc,u0,P7); SM2_R29_MAD(acc,u1,P6); SM2_R29_MAD(acc,u2,P5); SM2_R29_MAD(acc,u3,P4); SM2_R29_MAD(acc,u4,P3); SM2_R29_MAD(acc,u5,P2); SM2_R29_MAD(acc,u6,P1);
    u7 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u7,P0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b8); SM2_R29_MAD(acc,a1,b7); SM2_R29_MAD(acc,a2,b6); SM2_R29_MAD(acc,a3,b5); SM2_R29_MAD(acc,a4,b4); SM2_R29_MAD(acc,a5,b3); SM2_R29_MAD(acc,a6,b2); SM2_R29_MAD(acc,a7,b1); SM2_R29_MAD(acc,a8,b0); SM2_R29_MAD(acc,u0,P8); SM2_R29_MAD(acc,u1,P7); SM2_R29_MAD(acc,u2,P6); SM2_R29_MAD(acc,u3,P5); SM2_R29_MAD(acc,u4,P4); SM2_R29_MAD(acc,u5,P3); SM2_R29_MAD(acc,u6,P2); SM2_R29_MAD(acc,u7,P1);
    u8 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc,u8,P0); acc >>= 29;

    SM2_R29_MAD(acc,a1,b8); SM2_R29_MAD(acc,a2,b7); SM2_R29_MAD(acc,a3,b6); SM2_R29_MAD(acc,a4,b5); SM2_R29_MAD(acc,a5,b4); SM2_R29_MAD(acc,a6,b3); SM2_R29_MAD(acc,a7,b2); SM2_R29_MAD(acc,a8,b1); SM2_R29_MAD(acc,u1,P8); SM2_R29_MAD(acc,u2,P7); SM2_R29_MAD(acc,u3,P6); SM2_R29_MAD(acc,u4,P5); SM2_R29_MAD(acc,u5,P4); SM2_R29_MAD(acc,u6,P3); SM2_R29_MAD(acc,u7,P2); SM2_R29_MAD(acc,u8,P1);
    uint32_t r0 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a2,b8); SM2_R29_MAD(acc,a3,b7); SM2_R29_MAD(acc,a4,b6); SM2_R29_MAD(acc,a5,b5); SM2_R29_MAD(acc,a6,b4); SM2_R29_MAD(acc,a7,b3); SM2_R29_MAD(acc,a8,b2); SM2_R29_MAD(acc,u2,P8); SM2_R29_MAD(acc,u3,P7); SM2_R29_MAD(acc,u4,P6); SM2_R29_MAD(acc,u5,P5); SM2_R29_MAD(acc,u6,P4); SM2_R29_MAD(acc,u7,P3); SM2_R29_MAD(acc,u8,P2);
    uint32_t r1 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a3,b8); SM2_R29_MAD(acc,a4,b7); SM2_R29_MAD(acc,a5,b6); SM2_R29_MAD(acc,a6,b5); SM2_R29_MAD(acc,a7,b4); SM2_R29_MAD(acc,a8,b3); SM2_R29_MAD(acc,u3,P8); SM2_R29_MAD(acc,u4,P7); SM2_R29_MAD(acc,u5,P6); SM2_R29_MAD(acc,u6,P5); SM2_R29_MAD(acc,u7,P4); SM2_R29_MAD(acc,u8,P3);
    uint32_t r2 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a4,b8); SM2_R29_MAD(acc,a5,b7); SM2_R29_MAD(acc,a6,b6); SM2_R29_MAD(acc,a7,b5); SM2_R29_MAD(acc,a8,b4); SM2_R29_MAD(acc,u4,P8); SM2_R29_MAD(acc,u5,P7); SM2_R29_MAD(acc,u6,P6); SM2_R29_MAD(acc,u7,P5); SM2_R29_MAD(acc,u8,P4);
    uint32_t r3 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a5,b8); SM2_R29_MAD(acc,a6,b7); SM2_R29_MAD(acc,a7,b6); SM2_R29_MAD(acc,a8,b5); SM2_R29_MAD(acc,u5,P8); SM2_R29_MAD(acc,u6,P7); SM2_R29_MAD(acc,u7,P6); SM2_R29_MAD(acc,u8,P5);
    uint32_t r4 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a6,b8); SM2_R29_MAD(acc,a7,b7); SM2_R29_MAD(acc,a8,b6); SM2_R29_MAD(acc,u6,P8); SM2_R29_MAD(acc,u7,P7); SM2_R29_MAD(acc,u8,P6);
    uint32_t r5 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a7,b8); SM2_R29_MAD(acc,a8,b7); SM2_R29_MAD(acc,u7,P8); SM2_R29_MAD(acc,u8,P7);
    uint32_t r6 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a8,b8); SM2_R29_MAD(acc,u8,P8);
    uint32_t r7 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    uint32_t r8 = (uint32_t)acc;

    uint32_t t[8] = {
        r0 | (r1 << 29),
        (r1 >> 3)  | (r2 << 26),
        (r2 >> 6)  | (r3 << 23),
        (r3 >> 9)  | (r4 << 20),
        (r4 >> 12) | (r5 << 17),
        (r5 >> 15) | (r6 << 14),
        (r6 >> 18) | (r7 << 11),
        (r7 >> 21) | (r8 << 8)
    };
    sm2_csub_p(r, t, r8 >> 24);
}

static __device__ __forceinline__ void fp_sqr(U256& r, const U256& a) {
    constexpr uint32_t P0 = 0x1FFFFFFFu, P1 = 0x1FFFFFFFu, P2 = 0x0000003Fu, P3 = 0x1FFFFE00u;
    constexpr uint32_t P4 = 0x1FFFFFFFu, P5 = 0x1FFFFFFFu, P6 = 0x1FFFFFFFu, P7 = 0x1FDFFFFFu, P8 = 0x00FFFFFFu;
    uint32_t a0 = (a.v[0] << 2) & 0x1FFFFFFFu;
    uint32_t a1 = ((a.v[0] >> 27) | (a.v[1] << 5)) & 0x1FFFFFFFu;
    uint32_t a2 = ((a.v[1] >> 24) | (a.v[2] << 8)) & 0x1FFFFFFFu;
    uint32_t a3 = ((a.v[2] >> 21) | (a.v[3] << 11)) & 0x1FFFFFFFu;
    uint32_t a4 = ((a.v[3] >> 18) | (a.v[4] << 14)) & 0x1FFFFFFFu;
    uint32_t a5 = ((a.v[4] >> 15) | (a.v[5] << 17)) & 0x1FFFFFFFu;
    uint32_t a6 = ((a.v[5] >> 12) | (a.v[6] << 20)) & 0x1FFFFFFFu;
    uint32_t a7 = ((a.v[6] >> 9)  | (a.v[7] << 23)) & 0x1FFFFFFFu;
    uint32_t a8 =  (a.v[7] >> 6);

    uint32_t f0 = a0 << 2, f1 = a1 << 2, f2 = a2 << 2, f3 = a3 << 2, f4 = a4 << 2, f5 = a5 << 2, f6 = a6 << 2, f7 = a7 << 2;
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8;
    uint64_t acc = 0;

    SM2_R29_MAD(acc, a0 << 1, a0);
    u0 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u0, P0); acc >>= 29;
    SM2_R29_MAD(acc, f0, a1); SM2_R29_MAD(acc, u0, P1);
    u1 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u1, P0); acc >>= 29;
    SM2_R29_MAD(acc, f0, a2); SM2_R29_MAD(acc, a1 << 1, a1); SM2_R29_MAD(acc, u0, P2); SM2_R29_MAD(acc, u1, P1);
    u2 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u2, P0); acc >>= 29;
    SM2_R29_MAD(acc, f0, a3); SM2_R29_MAD(acc, f1, a2); SM2_R29_MAD(acc, u0, P3); SM2_R29_MAD(acc, u1, P2); SM2_R29_MAD(acc, u2, P1);
    u3 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u3, P0); acc >>= 29;
    SM2_R29_MAD(acc, f0, a4); SM2_R29_MAD(acc, f1, a3); SM2_R29_MAD(acc, a2 << 1, a2); SM2_R29_MAD(acc, u0, P4); SM2_R29_MAD(acc, u1, P3); SM2_R29_MAD(acc, u2, P2); SM2_R29_MAD(acc, u3, P1);
    u4 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u4, P0); acc >>= 29;
    SM2_R29_MAD(acc, f0, a5); SM2_R29_MAD(acc, f1, a4); SM2_R29_MAD(acc, f2, a3); SM2_R29_MAD(acc, u0, P5); SM2_R29_MAD(acc, u1, P4); SM2_R29_MAD(acc, u2, P3); SM2_R29_MAD(acc, u3, P2); SM2_R29_MAD(acc, u4, P1);
    u5 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u5, P0); acc >>= 29;
    SM2_R29_MAD(acc, f0, a6); SM2_R29_MAD(acc, f1, a5); SM2_R29_MAD(acc, f2, a4); SM2_R29_MAD(acc, a3 << 1, a3); SM2_R29_MAD(acc, u0, P6); SM2_R29_MAD(acc, u1, P5); SM2_R29_MAD(acc, u2, P4); SM2_R29_MAD(acc, u3, P3); SM2_R29_MAD(acc, u4, P2); SM2_R29_MAD(acc, u5, P1);
    u6 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u6, P0); acc >>= 29;
    SM2_R29_MAD(acc, f0, a7); SM2_R29_MAD(acc, f1, a6); SM2_R29_MAD(acc, f2, a5); SM2_R29_MAD(acc, f3, a4); SM2_R29_MAD(acc, u0, P7); SM2_R29_MAD(acc, u1, P6); SM2_R29_MAD(acc, u2, P5); SM2_R29_MAD(acc, u3, P4); SM2_R29_MAD(acc, u4, P3); SM2_R29_MAD(acc, u5, P2); SM2_R29_MAD(acc, u6, P1);
    u7 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u7, P0); acc >>= 29;
    SM2_R29_MAD(acc, f0, a8); SM2_R29_MAD(acc, f1, a7); SM2_R29_MAD(acc, f2, a6); SM2_R29_MAD(acc, f3, a5); SM2_R29_MAD(acc, a4 << 1, a4); SM2_R29_MAD(acc, u0, P8); SM2_R29_MAD(acc, u1, P7); SM2_R29_MAD(acc, u2, P6); SM2_R29_MAD(acc, u3, P5); SM2_R29_MAD(acc, u4, P4); SM2_R29_MAD(acc, u5, P3); SM2_R29_MAD(acc, u6, P2); SM2_R29_MAD(acc, u7, P1);
    u8 = (uint32_t)acc & 0x1FFFFFFFu; SM2_R29_MAD(acc, u8, P0); acc >>= 29;

    SM2_R29_MAD(acc, f1, a8); SM2_R29_MAD(acc, f2, a7); SM2_R29_MAD(acc, f3, a6); SM2_R29_MAD(acc, f4, a5); SM2_R29_MAD(acc, u1, P8); SM2_R29_MAD(acc, u2, P7); SM2_R29_MAD(acc, u3, P6); SM2_R29_MAD(acc, u4, P5); SM2_R29_MAD(acc, u5, P4); SM2_R29_MAD(acc, u6, P3); SM2_R29_MAD(acc, u7, P2); SM2_R29_MAD(acc, u8, P1);
    uint32_t r0 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc, f2, a8); SM2_R29_MAD(acc, f3, a7); SM2_R29_MAD(acc, f4, a6); SM2_R29_MAD(acc, a5 << 1, a5); SM2_R29_MAD(acc, u2, P8); SM2_R29_MAD(acc, u3, P7); SM2_R29_MAD(acc, u4, P6); SM2_R29_MAD(acc, u5, P5); SM2_R29_MAD(acc, u6, P4); SM2_R29_MAD(acc, u7, P3); SM2_R29_MAD(acc, u8, P2);
    uint32_t r1 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc, f3, a8); SM2_R29_MAD(acc, f4, a7); SM2_R29_MAD(acc, f5, a6); SM2_R29_MAD(acc, u3, P8); SM2_R29_MAD(acc, u4, P7); SM2_R29_MAD(acc, u5, P6); SM2_R29_MAD(acc, u6, P5); SM2_R29_MAD(acc, u7, P4); SM2_R29_MAD(acc, u8, P3);
    uint32_t r2 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc, f4, a8); SM2_R29_MAD(acc, f5, a7); SM2_R29_MAD(acc, a6 << 1, a6); SM2_R29_MAD(acc, u4, P8); SM2_R29_MAD(acc, u5, P7); SM2_R29_MAD(acc, u6, P6); SM2_R29_MAD(acc, u7, P5); SM2_R29_MAD(acc, u8, P4);
    uint32_t r3 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc, f5, a8); SM2_R29_MAD(acc, f6, a7); SM2_R29_MAD(acc, u5, P8); SM2_R29_MAD(acc, u6, P7); SM2_R29_MAD(acc, u7, P6); SM2_R29_MAD(acc, u8, P5);
    uint32_t r4 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc, f6, a8); SM2_R29_MAD(acc, a7 << 1, a7); SM2_R29_MAD(acc, u6, P8); SM2_R29_MAD(acc, u7, P7); SM2_R29_MAD(acc, u8, P6);
    uint32_t r5 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc, f7, a8); SM2_R29_MAD(acc, u7, P8); SM2_R29_MAD(acc, u8, P7);
    uint32_t r6 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc, a8 << 1, a8); SM2_R29_MAD(acc, u8, P8);
    uint32_t r7 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    uint32_t r8 = (uint32_t)acc;

    uint32_t t[8] = {
        r0 | (r1 << 29),
        (r1 >> 3)  | (r2 << 26),
        (r2 >> 6)  | (r3 << 23),
        (r3 >> 9)  | (r4 << 20),
        (r4 >> 12) | (r5 << 17),
        (r5 >> 15) | (r6 << 14),
        (r6 >> 18) | (r7 << 11),
        (r7 >> 21) | (r8 << 8)
    };
    sm2_csub_p(r, t, r8 >> 24);
}

static __device__ __forceinline__ void u512_sub_red_r64(U256& r, const U512& p1, const U512& p2) {
    U512 s;
    uint64_t bw = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint64_t sub = (uint64_t)p2.v[i] + bw;
        uint64_t a = (uint64_t)p1.v[i];
        s.v[i] = (uint32_t)(a - sub);
        bw = (a < sub) ? 1ULL : 0ULL;
    }
    uint32_t mask = 0u - (uint32_t)bw;
    uint64_t c = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        c += (uint64_t)s.v[8 + i] + (uint64_t)(DC_SM2_P[i] & mask);
        s.v[8 + i] = (uint32_t)c;
        c >>= 32;
    }
    fp_mont_red_r64(r, s);
}

static __device__ __forceinline__ void u512_mul_comba_x2(
    U512& r1, const U256& a1, const U256& b1,
    U512& r2, const U256& a2, const U256& b2)
{
    u512_mul_comba(r1, a1, b1);
    u512_mul_comba(r2, a2, b2);
}

static __device__ __forceinline__ void u512_mul_sqr_comba_x2(
    U512& r1, const U256& a1, const U256& b1,
    U512& r2, const U256& g)
{
    u512_mul_comba(r1, a1, b1);
    u512_sqr_comba(r2, g);
}

static __device__ __forceinline__ void fp_mul_x2(U256& r1, const U256& a1, const U256& b1,
                                          U256& r2, const U256& a2, const U256& b2) {
    fp_mul(r1, a1, b1);
    fp_mul(r2, a2, b2);
}

static __device__ __forceinline__ void fp_mul_sub_r64_lazy_x2(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U256 t1, t2; fp_mul(t1, a, b); fp_mul(t2, c, d); fp_sub(r, t1, t2);
}

static __device__ __forceinline__ void fp_mul_sub_r64_lazy(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U256 t1, t2; fp_mul(t1, a, b); fp_mul(t2, c, d); fp_sub(r, t1, t2);
}

static __device__ __forceinline__ void fp_mul_sub_sqr_r64_lazy(U256& r, const U256& a, const U256& b, const U256& g) {
    U256 t1, t2; fp_mul(t1, a, b); fp_sqr(t2, g); fp_sub(r, t1, t2);
}

static __device__ __forceinline__ void fp_half(U256& r, const U256& a) {
    uint32_t odd = -(a.v[0] & 1u);
    uint32_t t[8], c = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = __builtin_addc(a.v[i], DC_SM2_P[i] & odd, c, &c);
    r.v[0] = __funnelshift_r(t[0], t[1], 1); r.v[1] = __funnelshift_r(t[1], t[2], 1);
    r.v[2] = __funnelshift_r(t[2], t[3], 1); r.v[3] = __funnelshift_r(t[3], t[4], 1);
    r.v[4] = __funnelshift_r(t[4], t[5], 1); r.v[5] = __funnelshift_r(t[5], t[6], 1);
    r.v[6] = __funnelshift_r(t[6], t[7], 1); r.v[7] = __funnelshift_r(t[7], c, 1);
}

#else
// ============================================================================
// Pure-PTX 8x32 Comba MAD96 + Radix-2^64 Zero-Mul Solinas-Montgomery Engine
// RTX 5060 Ti (sm_120): 32.50 Gmul/s & 43.95 Gsqr/s (ZERO pack/unpack!)
// ============================================================================
#define SM2_MAD96(lo, mid, hi, x, y) asm( \
    "mad.lo.cc.u32  %0, %3, %4, %0;\n\t" \
    "madc.hi.cc.u32 %1, %3, %4, %1;\n\t" \
    "addc.u32       %2, %2, 0;\n\t" \
    : "+r"(lo), "+r"(mid), "+r"(hi) : "r"(x), "r"(y))

#define SM2_ADD96(lo, mid, hi, x) asm( \
    "add.cc.u32  %0, %0, %3;\n\t" \
    "addc.cc.u32 %1, %1, 0;\n\t" \
    "addc.u32    %2, %2, 0;\n\t" \
    : "+r"(lo), "+r"(mid), "+r"(hi) : "r"(x))

static __device__ __forceinline__ void fp_add(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,c;
    asm(
        "add.cc.u32  %0, %9,  %17;\n\t" "addc.cc.u32 %1, %10, %18;\n\t"
        "addc.cc.u32 %2, %11, %19;\n\t" "addc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\t" "addc.cc.u32 %5, %14, %22;\n\t"
        "addc.cc.u32 %6, %15, %23;\n\t" "addc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0,   0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(c)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm(
        "sub.cc.u32  %0, %9,  0xFFFFFFFF;\n\t" "subc.cc.u32 %1, %10, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %2, %11, 0;\n\t"          "subc.cc.u32 %3, %12, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %4, %13, 0xFFFFFFFF;\n\t" "subc.cc.u32 %5, %14, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %6, %15, 0xFFFFFFFF;\n\t" "subc.cc.u32 %7, %16, 0xFFFFFFFE;\n\t"
        "subc.u32    %8, %17, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(c)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}

static __device__ __forceinline__ void fp_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,bw;
    asm(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, 0,   0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(bw)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t bw7 = bw & 0xFFFFFFFEu;
    asm(
        "add.cc.u32  %0, %8,  %16;\n\t" "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, 0;\n\t"   "addc.cc.u32 %3, %11, %16;\n\t"
        "addc.cc.u32 %4, %12, %16;\n\t" "addc.cc.u32 %5, %13, %16;\n\t"
        "addc.cc.u32 %6, %14, %16;\n\t" "addc.u32    %7, %15, %17;\n\t"
        : "=r"(r.v[0]),"=r"(r.v[1]),"=r"(r.v[2]),"=r"(r.v[3]),"=r"(r.v[4]),"=r"(r.v[5]),"=r"(r.v[6]),"=r"(r.v[7])
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(bw),"r"(bw7)
    );
}

static __device__ __forceinline__ void fp_neg(U256& r, const U256& a) {
    uint32_t nz = a.v[0]|a.v[1]|a.v[2]|a.v[3]|a.v[4]|a.v[5]|a.v[6]|a.v[7];
    uint32_t mask = (nz != 0u) ? 0xFFFFFFFFu : 0u;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    asm(
        "sub.cc.u32  %0, 0xFFFFFFFF, %8;\n\t"  "subc.cc.u32 %1, 0xFFFFFFFF, %9;\n\t"
        "subc.cc.u32 %2, 0,          %10;\n\t" "subc.cc.u32 %3, 0xFFFFFFFF, %11;\n\t"
        "subc.cc.u32 %4, 0xFFFFFFFF, %12;\n\t" "subc.cc.u32 %5, 0xFFFFFFFF, %13;\n\t"
        "subc.cc.u32 %6, 0xFFFFFFFF, %14;\n\t" "subc.u32    %7, 0xFFFFFFFE, %15;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7])
    );
    r.v[0]=t0&mask; r.v[1]=t1&mask; r.v[2]=t2&mask; r.v[3]=t3&mask;
    r.v[4]=t4&mask; r.v[5]=t5&mask; r.v[6]=t6&mask; r.v[7]=t7&mask;
}

static __device__ __forceinline__ void fp_dbl(U256& r, const U256& a) {
    uint32_t c = a.v[7] >> 31;
    uint32_t t7 = __funnelshift_l(a.v[6], a.v[7], 1);
    uint32_t t6 = __funnelshift_l(a.v[5], a.v[6], 1);
    uint32_t t5 = __funnelshift_l(a.v[4], a.v[5], 1);
    uint32_t t4 = __funnelshift_l(a.v[3], a.v[4], 1);
    uint32_t t3 = __funnelshift_l(a.v[2], a.v[3], 1);
    uint32_t t2 = __funnelshift_l(a.v[1], a.v[2], 1);
    uint32_t t1 = __funnelshift_l(a.v[0], a.v[1], 1);
    uint32_t t0 = a.v[0] << 1;
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm(
        "sub.cc.u32  %0, %9,  0xFFFFFFFF;\n\t" "subc.cc.u32 %1, %10, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %2, %11, 0;\n\t"          "subc.cc.u32 %3, %12, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %4, %13, 0xFFFFFFFF;\n\t" "subc.cc.u32 %5, %14, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %6, %15, 0xFFFFFFFF;\n\t" "subc.cc.u32 %7, %16, 0xFFFFFFFE;\n\t"
        "subc.u32    %8, %17, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(c)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}
static __device__ __forceinline__ void fp_tpl(U256& r, const U256& a) { U256 t; fp_dbl(t, a); fp_add(r, t, a); }
// Fast 1-step Solinas fold for (k << 256) + t[0..7] where k in [0, 7] (used by fp_mul4 / fp_mul8!)
static __device__ __forceinline__ void fp_fold_small(U256& r, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                              uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7, uint32_t k) {
    // k * 2^256 == k * (2^224 + 2^96 - 2^64 + 1) mod SM2_P!
    uint32_t c;
    asm(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %9;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"   "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"   "addc.cc.u32 %7, %7, %9;\n\t"
        "addc.u32    %8, 0,  0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"=r"(c) : "r"(k)
    );
    // Subtract k at word 2 (can borrow from c -> since k*2^224 > k*2^64, (c, t7..t2) >= k always!)
    asm(
        "sub.cc.u32  %0, %0, %7;\n\t"  "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"   "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"   "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, %6, 0;\n\t"
        : "+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c) : "r"(k)
    );
    // If c != 0 (can be 0 or 1), or t >= P, subtract P (at most 1 sub since k<=7 -> result < 2*P!)
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm(
        "sub.cc.u32  %0, %9,  0xFFFFFFFF;\n\t" "subc.cc.u32 %1, %10, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %2, %11, 0;\n\t"          "subc.cc.u32 %3, %12, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %4, %13, 0xFFFFFFFF;\n\t" "subc.cc.u32 %5, %14, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %6, %15, 0xFFFFFFFF;\n\t" "subc.cc.u32 %7, %16, 0xFFFFFFFE;\n\t"
        "subc.u32    %8, %17, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(c)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}
static __device__ __forceinline__ void fp_mul4(U256& r, const U256& a) {
    uint32_t k  = a.v[7] >> 30;
    uint32_t t7 = __funnelshift_l(a.v[6], a.v[7], 2);
    uint32_t t6 = __funnelshift_l(a.v[5], a.v[6], 2);
    uint32_t t5 = __funnelshift_l(a.v[4], a.v[5], 2);
    uint32_t t4 = __funnelshift_l(a.v[3], a.v[4], 2);
    uint32_t t3 = __funnelshift_l(a.v[2], a.v[3], 2);
    uint32_t t2 = __funnelshift_l(a.v[1], a.v[2], 2);
    uint32_t t1 = __funnelshift_l(a.v[0], a.v[1], 2);
    uint32_t t0 = a.v[0] << 2;
    fp_fold_small(r, t0, t1, t2, t3, t4, t5, t6, t7, k);
}
static __device__ __forceinline__ void fp_mul8(U256& r, const U256& a) {
    uint32_t k  = a.v[7] >> 29;
    uint32_t t7 = __funnelshift_l(a.v[6], a.v[7], 3);
    uint32_t t6 = __funnelshift_l(a.v[5], a.v[6], 3);
    uint32_t t5 = __funnelshift_l(a.v[4], a.v[5], 3);
    uint32_t t4 = __funnelshift_l(a.v[3], a.v[4], 3);
    uint32_t t3 = __funnelshift_l(a.v[2], a.v[3], 3);
    uint32_t t2 = __funnelshift_l(a.v[1], a.v[2], 3);
    uint32_t t1 = __funnelshift_l(a.v[0], a.v[1], 3);
    uint32_t t0 = a.v[0] << 3;
    fp_fold_small(r, t0, t1, t2, t3, t4, t5, t6, t7, k);
}

// v12.0 Even/Odd Parity-Split 256x256->512 Multiply:
//   Group E (i+j even -> 32 products) -> aligned pairs e[0..15]
//   Group O (i+j odd  -> 32 products) -> aligned pairs o[0..13] + oc
//   ZERO register-pair misalignment MOVs, ZERO per-product IADD3.X, 33.39 Gmul/s on sm_120!
static __device__ __forceinline__ void u512_mul_comba(U512& s, const U256& a, const U256& b) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7];
    uint32_t b0=b.v[0],b1=b.v[1],b2=b.v[2],b3=b.v[3],b4=b.v[4],b5=b.v[5],b6=b.v[6],b7=b.v[7];
    uint32_t e0,e1,e2,e3,e4,e5,e6,e7,e8,e9,e10,e11,e12,e13,e14,e15;
    uint32_t o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11,o12,o13,oc;
    asm(
        "mul.lo.u32 %0,  %16, %17;\n\t" "mul.hi.u32 %1,  %16, %17;\n\t"
        "mul.lo.u32 %8,  %16, %18;\n\t" "mul.hi.u32 %9,  %16, %18;\n\t"
        "mul.lo.u32 %2,  %16, %19;\n\t" "mul.hi.u32 %3,  %16, %19;\n\t"
        "mul.lo.u32 %10, %16, %20;\n\t" "mul.hi.u32 %11, %16, %20;\n\t"
        "mul.lo.u32 %4,  %16, %21;\n\t" "mul.hi.u32 %5,  %16, %21;\n\t"
        "mul.lo.u32 %12, %16, %22;\n\t" "mul.hi.u32 %13, %16, %22;\n\t"
        "mul.lo.u32 %6,  %16, %23;\n\t" "mul.hi.u32 %7,  %16, %23;\n\t"
        "mul.lo.u32 %14, %16, %24;\n\t" "mul.hi.u32 %15, %16, %24;\n\t"
        : "=r"(e0),"=r"(e1),"=r"(e2),"=r"(e3),"=r"(e4),"=r"(e5),"=r"(e6),"=r"(e7),
          "=r"(o0),"=r"(o1),"=r"(o2),"=r"(o3),"=r"(o4),"=r"(o5),"=r"(o6),"=r"(o7)
        : "r"(a0), "r"(b0),"r"(b1),"r"(b2),"r"(b3),"r"(b4),"r"(b5),"r"(b6),"r"(b7)
    );
    asm(
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %11, %2;\n\t" "madc.hi.cc.u32 %3, %9, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %12, %4;\n\t" "madc.hi.cc.u32 %5, %9, %12, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %13, %6;\n\t" "madc.hi.cc.u32 %7, %9, %13, %7;\n\t"
        "addc.u32       %8, 0,  0;\n\t"
        : "+r"(o0),"+r"(o1),"+r"(o2),"+r"(o3),"+r"(o4),"+r"(o5),"+r"(o6),"+r"(o7),"=r"(o8)
        : "r"(a1), "r"(b0),"r"(b2),"r"(b4),"r"(b6)
    );
    asm(
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t" "madc.hi.cc.u32 %1, %8, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %10, %2;\n\t" "madc.hi.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %11, %4;\n\t" "madc.hi.cc.u32 %5, %8, %11, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %12, 0;\n\t"  "madc.hi.u32    %7, %8, %12, 0;\n\t"
        : "+r"(e2),"+r"(e3),"+r"(e4),"+r"(e5),"+r"(e6),"+r"(e7),"=r"(e8),"=r"(e9)
        : "r"(a1), "r"(b1),"r"(b3),"r"(b5),"r"(b7)
    );
    asm(
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %11, %2;\n\t" "madc.hi.cc.u32 %3, %9, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %12, %4;\n\t" "madc.hi.cc.u32 %5, %9, %12, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %13, %6;\n\t" "madc.hi.cc.u32 %7, %9, %13, %7;\n\t"
        "addc.u32       %8, 0,  0;\n\t"
        : "+r"(e2),"+r"(e3),"+r"(e4),"+r"(e5),"+r"(e6),"+r"(e7),"+r"(e8),"+r"(e9),"=r"(e10)
        : "r"(a2), "r"(b0),"r"(b2),"r"(b4),"r"(b6)
    );
    asm(
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t" "madc.hi.cc.u32 %1, %8, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %10, %2;\n\t" "madc.hi.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %11, %4;\n\t" "madc.hi.cc.u32 %5, %8, %11, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %12, %6;\n\t" "madc.hi.u32    %7, %8, %12, 0;\n\t"
        : "+r"(o2),"+r"(o3),"+r"(o4),"+r"(o5),"+r"(o6),"+r"(o7),"+r"(o8),"=r"(o9)
        : "r"(a2), "r"(b1),"r"(b3),"r"(b5),"r"(b7)
    );
    asm(
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %11, %2;\n\t" "madc.hi.cc.u32 %3, %9, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %12, %4;\n\t" "madc.hi.cc.u32 %5, %9, %12, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %13, %6;\n\t" "madc.hi.cc.u32 %7, %9, %13, %7;\n\t"
        "addc.u32       %8, 0,  0;\n\t"
        : "+r"(o2),"+r"(o3),"+r"(o4),"+r"(o5),"+r"(o6),"+r"(o7),"+r"(o8),"+r"(o9),"=r"(o10)
        : "r"(a3), "r"(b0),"r"(b2),"r"(b4),"r"(b6)
    );
    asm(
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t" "madc.hi.cc.u32 %1, %8, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %10, %2;\n\t" "madc.hi.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %11, %4;\n\t" "madc.hi.cc.u32 %5, %8, %11, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %12, %6;\n\t" "madc.hi.u32    %7, %8, %12, 0;\n\t"
        : "+r"(e4),"+r"(e5),"+r"(e6),"+r"(e7),"+r"(e8),"+r"(e9),"+r"(e10),"=r"(e11)
        : "r"(a3), "r"(b1),"r"(b3),"r"(b5),"r"(b7)
    );
    asm(
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %11, %2;\n\t" "madc.hi.cc.u32 %3, %9, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %12, %4;\n\t" "madc.hi.cc.u32 %5, %9, %12, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %13, %6;\n\t" "madc.hi.cc.u32 %7, %9, %13, %7;\n\t"
        "addc.u32       %8, 0,  0;\n\t"
        : "+r"(e4),"+r"(e5),"+r"(e6),"+r"(e7),"+r"(e8),"+r"(e9),"+r"(e10),"+r"(e11),"=r"(e12)
        : "r"(a4), "r"(b0),"r"(b2),"r"(b4),"r"(b6)
    );
    asm(
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t" "madc.hi.cc.u32 %1, %8, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %10, %2;\n\t" "madc.hi.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %11, %4;\n\t" "madc.hi.cc.u32 %5, %8, %11, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %12, %6;\n\t" "madc.hi.u32    %7, %8, %12, 0;\n\t"
        : "+r"(o4),"+r"(o5),"+r"(o6),"+r"(o7),"+r"(o8),"+r"(o9),"+r"(o10),"=r"(o11)
        : "r"(a4), "r"(b1),"r"(b3),"r"(b5),"r"(b7)
    );
    asm(
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %11, %2;\n\t" "madc.hi.cc.u32 %3, %9, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %12, %4;\n\t" "madc.hi.cc.u32 %5, %9, %12, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %13, %6;\n\t" "madc.hi.cc.u32 %7, %9, %13, %7;\n\t"
        "addc.u32       %8, 0,  0;\n\t"
        : "+r"(o4),"+r"(o5),"+r"(o6),"+r"(o7),"+r"(o8),"+r"(o9),"+r"(o10),"+r"(o11),"=r"(o12)
        : "r"(a5), "r"(b0),"r"(b2),"r"(b4),"r"(b6)
    );
    asm(
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t" "madc.hi.cc.u32 %1, %8, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %10, %2;\n\t" "madc.hi.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %11, %4;\n\t" "madc.hi.cc.u32 %5, %8, %11, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %12, %6;\n\t" "madc.hi.u32    %7, %8, %12, 0;\n\t"
        : "+r"(e6),"+r"(e7),"+r"(e8),"+r"(e9),"+r"(e10),"+r"(e11),"+r"(e12),"=r"(e13)
        : "r"(a5), "r"(b1),"r"(b3),"r"(b5),"r"(b7)
    );
    asm(
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %11, %2;\n\t" "madc.hi.cc.u32 %3, %9, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %12, %4;\n\t" "madc.hi.cc.u32 %5, %9, %12, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %13, %6;\n\t" "madc.hi.cc.u32 %7, %9, %13, %7;\n\t"
        "addc.u32       %8, 0,  0;\n\t"
        : "+r"(e6),"+r"(e7),"+r"(e8),"+r"(e9),"+r"(e10),"+r"(e11),"+r"(e12),"+r"(e13),"=r"(e14)
        : "r"(a6), "r"(b0),"r"(b2),"r"(b4),"r"(b6)
    );
    asm(
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t" "madc.hi.cc.u32 %1, %8, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %10, %2;\n\t" "madc.hi.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %11, %4;\n\t" "madc.hi.cc.u32 %5, %8, %11, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %12, %6;\n\t" "madc.hi.u32    %7, %8, %12, 0;\n\t"
        : "+r"(o6),"+r"(o7),"+r"(o8),"+r"(o9),"+r"(o10),"+r"(o11),"+r"(o12),"=r"(o13)
        : "r"(a6), "r"(b1),"r"(b3),"r"(b5),"r"(b7)
    );
    asm(
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %11, %2;\n\t" "madc.hi.cc.u32 %3, %9, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %12, %4;\n\t" "madc.hi.cc.u32 %5, %9, %12, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %13, %6;\n\t" "madc.hi.cc.u32 %7, %9, %13, %7;\n\t"
        "addc.u32       %8, 0,  0;\n\t"
        : "+r"(o6),"+r"(o7),"+r"(o8),"+r"(o9),"+r"(o10),"+r"(o11),"+r"(o12),"+r"(o13),"=r"(oc)
        : "r"(a7), "r"(b0),"r"(b2),"r"(b4),"r"(b6)
    );
    asm(
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t" "madc.hi.cc.u32 %1, %8, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %10, %2;\n\t" "madc.hi.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %11, %4;\n\t" "madc.hi.cc.u32 %5, %8, %11, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %12, %6;\n\t" "madc.hi.u32    %7, %8, %12, 0;\n\t"
        : "+r"(e8),"+r"(e9),"+r"(e10),"+r"(e11),"+r"(e12),"+r"(e13),"+r"(e14),"=r"(e15)
        : "r"(a7), "r"(b1),"r"(b3),"r"(b5),"r"(b7)
    );
    asm(
        "add.cc.u32  %0,  %0,  %15;\n\t" "addc.cc.u32 %1,  %1,  %16;\n\t"
        "addc.cc.u32 %2,  %2,  %17;\n\t" "addc.cc.u32 %3,  %3,  %18;\n\t"
        "addc.cc.u32 %4,  %4,  %19;\n\t" "addc.cc.u32 %5,  %5,  %20;\n\t"
        "addc.cc.u32 %6,  %6,  %21;\n\t" "addc.cc.u32 %7,  %7,  %22;\n\t"
        "addc.cc.u32 %8,  %8,  %23;\n\t" "addc.cc.u32 %9,  %9,  %24;\n\t"
        "addc.cc.u32 %10, %10, %25;\n\t" "addc.cc.u32 %11, %11, %26;\n\t"
        "addc.cc.u32 %12, %12, %27;\n\t" "addc.cc.u32 %13, %13, %28;\n\t"
        "addc.u32    %14, %14, %29;\n\t"
        : "+r"(e1),"+r"(e2),"+r"(e3),"+r"(e4),"+r"(e5),"+r"(e6),"+r"(e7),"+r"(e8),
          "+r"(e9),"+r"(e10),"+r"(e11),"+r"(e12),"+r"(e13),"+r"(e14),"+r"(e15)
        : "r"(o0),"r"(o1),"r"(o2),"r"(o3),"r"(o4),"r"(o5),"r"(o6),"r"(o7),
          "r"(o8),"r"(o9),"r"(o10),"r"(o11),"r"(o12),"r"(o13),"r"(oc)
    );
    s.v[0]=e0; s.v[1]=e1; s.v[2]=e2; s.v[3]=e3; s.v[4]=e4; s.v[5]=e5; s.v[6]=e6; s.v[7]=e7;
    s.v[8]=e8; s.v[9]=e9; s.v[10]=e10; s.v[11]=e11; s.v[12]=e12; s.v[13]=e13; s.v[14]=e14; s.v[15]=e15;
}

// v12.0 Even/Odd Parity-Split 256-bit Squaring (0 MOV, 0 per-product IADD3.X, 46.78 Gsqr/s on sm_120!)
static __device__ __forceinline__ void u512_sqr_comba(U512& s, const U256& a) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7];
    uint32_t o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11,o12,o13;
    uint32_t e2,e3,e4,e5,e6,e7,e8,e9,e10,e11,e12,e13;
    asm(
        "mul.lo.u32 %0,  %14, %15;\n\t" "mul.hi.u32 %1,  %14, %15;\n\t"
        "mul.lo.u32 %8,  %14, %16;\n\t" "mul.hi.u32 %9,  %14, %16;\n\t"
        "mul.lo.u32 %2,  %14, %17;\n\t" "mul.hi.u32 %3,  %14, %17;\n\t"
        "mul.lo.u32 %10, %14, %18;\n\t" "mul.hi.u32 %11, %14, %18;\n\t"
        "mul.lo.u32 %4,  %14, %19;\n\t" "mul.hi.u32 %5,  %14, %19;\n\t"
        "mul.lo.u32 %12, %14, %20;\n\t" "mul.hi.u32 %13, %14, %20;\n\t"
        "mul.lo.u32 %6,  %14, %21;\n\t" "mul.hi.u32 %7,  %14, %21;\n\t"
        : "=r"(o0),"=r"(o1),"=r"(o2),"=r"(o3),"=r"(o4),"=r"(o5),"=r"(o6),"=r"(o7),
          "=r"(e2),"=r"(e3),"=r"(e4),"=r"(e5),"=r"(e6),"=r"(e7)
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)
    );
    asm(
        "mad.lo.cc.u32  %0, %7, %8,  %0;\n\t" "madc.hi.cc.u32 %1, %7, %8,  %1;\n\t"
        "madc.lo.cc.u32 %2, %7, %9,  %2;\n\t" "madc.hi.cc.u32 %3, %7, %9,  %3;\n\t"
        "madc.lo.cc.u32 %4, %7, %10, %4;\n\t" "madc.hi.cc.u32 %5, %7, %10, %5;\n\t"
        "addc.u32       %6, 0,  0;\n\t"
        : "+r"(o2),"+r"(o3),"+r"(o4),"+r"(o5),"+r"(o6),"+r"(o7),"=r"(o8)
        : "r"(a1),"r"(a2),"r"(a4),"r"(a6)
    );
    asm(
        "mad.lo.cc.u32  %0, %6, %7, %0;\n\t" "madc.hi.cc.u32 %1, %6, %7, %1;\n\t"
        "madc.lo.cc.u32 %2, %6, %8, %2;\n\t" "madc.hi.cc.u32 %3, %6, %8, %3;\n\t"
        "madc.lo.cc.u32 %4, %6, %9, 0;\n\t"  "madc.hi.u32    %5, %6, %9, 0;\n\t"
        : "+r"(e4),"+r"(e5),"+r"(e6),"+r"(e7),"=r"(e8),"=r"(e9)
        : "r"(a1),"r"(a3),"r"(a5),"r"(a7)
    );
    asm(
        "mad.lo.cc.u32  %0, %6, %7, %0;\n\t" "madc.hi.cc.u32 %1, %6, %7, %1;\n\t"
        "madc.lo.cc.u32 %2, %6, %8, %2;\n\t" "madc.hi.cc.u32 %3, %6, %8, %3;\n\t"
        "madc.lo.cc.u32 %4, %6, %9, %4;\n\t" "madc.hi.u32    %5, %6, %9, 0;\n\t"
        : "+r"(o4),"+r"(o5),"+r"(o6),"+r"(o7),"+r"(o8),"=r"(o9)
        : "r"(a2),"r"(a3),"r"(a5),"r"(a7)
    );
    asm(
        "mad.lo.cc.u32  %0, %5, %6, %0;\n\t" "madc.hi.cc.u32 %1, %5, %6, %1;\n\t"
        "madc.lo.cc.u32 %2, %5, %7, %2;\n\t" "madc.hi.cc.u32 %3, %5, %7, %3;\n\t"
        "addc.u32       %4, 0,  0;\n\t"
        : "+r"(e6),"+r"(e7),"+r"(e8),"+r"(e9),"=r"(e10)
        : "r"(a2),"r"(a4),"r"(a6)
    );
    asm(
        "mad.lo.cc.u32  %0, %5, %6, %0;\n\t" "madc.hi.cc.u32 %1, %5, %6, %1;\n\t"
        "madc.lo.cc.u32 %2, %5, %7, %2;\n\t" "madc.hi.cc.u32 %3, %5, %7, %3;\n\t"
        "addc.u32       %4, 0,  0;\n\t"
        : "+r"(o6),"+r"(o7),"+r"(o8),"+r"(o9),"=r"(o10)
        : "r"(a3),"r"(a4),"r"(a6)
    );
    asm(
        "mad.lo.cc.u32  %0, %4, %5, %0;\n\t" "madc.hi.cc.u32 %1, %4, %5, %1;\n\t"
        "madc.lo.cc.u32 %2, %4, %6, %2;\n\t" "madc.hi.u32    %3, %4, %6, 0;\n\t"
        : "+r"(e8),"+r"(e9),"+r"(e10),"=r"(e11)
        : "r"(a3),"r"(a5),"r"(a7)
    );
    asm(
        "mad.lo.cc.u32  %0, %4, %5, %0;\n\t" "madc.hi.cc.u32 %1, %4, %5, %1;\n\t"
        "madc.lo.cc.u32 %2, %4, %6, %2;\n\t" "madc.hi.u32    %3, %4, %6, 0;\n\t"
        : "+r"(o8),"+r"(o9),"+r"(o10),"=r"(o11)
        : "r"(a4),"r"(a5),"r"(a7)
    );
    asm(
        "mad.lo.cc.u32  %0, %3, %4, %0;\n\t" "madc.hi.cc.u32 %1, %3, %4, %1;\n\t"
        "addc.u32       %2, 0,  0;\n\t"
        : "+r"(e10),"+r"(e11),"=r"(e12)
        : "r"(a4),"r"(a6)
    );
    asm(
        "mad.lo.cc.u32  %0, %3, %4, %0;\n\t" "madc.hi.cc.u32 %1, %3, %4, %1;\n\t"
        "addc.u32       %2, 0,  0;\n\t"
        : "+r"(o10),"+r"(o11),"=r"(o12)
        : "r"(a5),"r"(a6)
    );
    asm(
        "mad.lo.cc.u32  %0, %2, %3, %0;\n\t" "madc.hi.u32    %1, %2, %3, 0;\n\t"
        : "+r"(e12),"=r"(e13)
        : "r"(a5),"r"(a7)
    );
    asm(
        "mad.lo.cc.u32  %0, %2, %3, %0;\n\t" "madc.hi.u32    %1, %2, %3, 0;\n\t"
        : "+r"(o12),"=r"(o13)
        : "r"(a6),"r"(a7)
    );
    asm(
        "add.cc.u32  %0,  %0,  %13;\n\t" "addc.cc.u32 %1,  %1,  %14;\n\t"
        "addc.cc.u32 %2,  %2,  %15;\n\t" "addc.cc.u32 %3,  %3,  %16;\n\t"
        "addc.cc.u32 %4,  %4,  %17;\n\t" "addc.cc.u32 %5,  %5,  %18;\n\t"
        "addc.cc.u32 %6,  %6,  %19;\n\t" "addc.cc.u32 %7,  %7,  %20;\n\t"
        "addc.cc.u32 %8,  %8,  %21;\n\t" "addc.cc.u32 %9,  %9,  %22;\n\t"
        "addc.cc.u32 %10, %10, %23;\n\t" "addc.cc.u32 %11, %11, %24;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        : "+r"(o1),"+r"(o2),"+r"(o3),"+r"(o4),"+r"(o5),"+r"(o6),"+r"(o7),
          "+r"(o8),"+r"(o9),"+r"(o10),"+r"(o11),"+r"(o12),"+r"(o13)
        : "r"(e2),"r"(e3),"r"(e4),"r"(e5),"r"(e6),"r"(e7),
          "r"(e8),"r"(e9),"r"(e10),"r"(e11),"r"(e12),"r"(e13)
    );
    s.v[15] = o13 >> 31;
    s.v[14] = __funnelshift_l(o12, o13, 1); s.v[13] = __funnelshift_l(o11, o12, 1);
    s.v[12] = __funnelshift_l(o10, o11, 1); s.v[11] = __funnelshift_l(o9,  o10, 1);
    s.v[10] = __funnelshift_l(o8,  o9,  1); s.v[9]  = __funnelshift_l(o7,  o8,  1);
    s.v[8]  = __funnelshift_l(o6,  o7,  1); s.v[7]  = __funnelshift_l(o5,  o6,  1);
    s.v[6]  = __funnelshift_l(o4,  o5,  1); s.v[5]  = __funnelshift_l(o3,  o4,  1);
    s.v[4]  = __funnelshift_l(o2,  o3,  1); s.v[3]  = __funnelshift_l(o1,  o2,  1);
    s.v[2]  = __funnelshift_l(o0,  o1,  1); s.v[1]  = o0 << 1;
    asm(
        "mul.lo.u32     %0,  %16, %16;\n\t"     "mad.hi.cc.u32  %1,  %16, %16, %1;\n\t"
        "madc.lo.cc.u32 %2,  %17, %17, %2;\n\t" "madc.hi.cc.u32 %3,  %17, %17, %3;\n\t"
        "madc.lo.cc.u32 %4,  %18, %18, %4;\n\t" "madc.hi.cc.u32 %5,  %18, %18, %5;\n\t"
        "madc.lo.cc.u32 %6,  %19, %19, %6;\n\t" "madc.hi.cc.u32 %7,  %19, %19, %7;\n\t"
        "madc.lo.cc.u32 %8,  %20, %20, %8;\n\t" "madc.hi.cc.u32 %9,  %20, %20, %9;\n\t"
        "madc.lo.cc.u32 %10, %21, %21, %10;\n\t" "madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
        "madc.lo.cc.u32 %12, %22, %22, %12;\n\t" "madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
        "madc.lo.cc.u32 %14, %23, %23, %14;\n\t" "madc.hi.u32    %15, %23, %23, %15;\n\t"
        : "=r"(s.v[0]),"+r"(s.v[1]),"+r"(s.v[2]),"+r"(s.v[3]),"+r"(s.v[4]),"+r"(s.v[5]),"+r"(s.v[6]),"+r"(s.v[7]),
          "+r"(s.v[8]),"+r"(s.v[9]),"+r"(s.v[10]),"+r"(s.v[11]),"+r"(s.v[12]),"+r"(s.v[13]),"+r"(s.v[14]),"+r"(s.v[15])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)
    );
}

// v12.0 Deferred-Carry Radix-2^64 Zero-Multiply Montgomery Reduction mod SM2_P (-8 IADD.X + 0 LDC!)
static __device__ __forceinline__ void fp_mont_red_r64(U256& r, const U512& c) {
    uint32_t t0=c.v[0],t1=c.v[1],t2=c.v[2],t3=c.v[3],t4=c.v[4],t5=c.v[5],t6=c.v[6],t7=c.v[7];
    uint32_t t8=c.v[8],t9=c.v[9],t10=c.v[10],t11=c.v[11],t12=c.v[12],t13=c.v[13],t14=c.v[14],t15=c.v[15];
    uint32_t ca0, ca1, ca2, ca3;

    #define MSTEP64(u0, u1, w0, w1, w2, w3, w4, w5, w6, w7, top_c) do { \
        uint32_t add_c; \
        asm( \
            "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t" \
            "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, 0;\n\t" \
            "addc.cc.u32 %4, %4, 0;\n\t"   "addc.cc.u32 %5, %5, 0;\n\t" \
            "addc.cc.u32 %6, %6, %9;\n\t"  "addc.cc.u32 %7, %7, %10;\n\t" \
            "addc.u32    %8, 0,  0;\n\t" \
            : "+r"(w0),"+r"(w1),"+r"(w2),"+r"(w3),"+r"(w4),"+r"(w5),"+r"(w6),"+r"(w7),"=r"(add_c) \
            : "r"(u0),"r"(u1) \
        ); \
        asm( \
            "sub.cc.u32  %0, %0, %8;\n\t"  "subc.cc.u32 %1, %1, %9;\n\t" \
            "subc.cc.u32 %2, %2, 0;\n\t"   "subc.cc.u32 %3, %3, 0;\n\t" \
            "subc.cc.u32 %4, %4, %8;\n\t"  "subc.cc.u32 %5, %5, %9;\n\t" \
            "subc.cc.u32 %6, %6, 0;\n\t"   "subc.u32    %7, %7, 0;\n\t" \
            : "+r"(w1),"+r"(w2),"+r"(w3),"+r"(w4),"+r"(w5),"+r"(w6),"+r"(w7),"+r"(add_c) \
            : "r"(u0),"r"(u1) \
        ); \
        top_c = add_c; \
    } while(0)

    MSTEP64(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, ca0);
    MSTEP64(t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, ca1);
    MSTEP64(t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, ca2);
    MSTEP64(t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, ca3);
    #undef MSTEP64
    asm(
        "add.cc.u32  %0, %0, %7;\n\t" "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, %8;\n\t" "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, %9;\n\t" "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.u32    %6, %6, 0;\n\t"
        : "+r"(t10),"+r"(t11),"+r"(t12),"+r"(t13),"+r"(t14),"+r"(t15),"+r"(ca3)
        : "r"(ca0),"r"(ca1),"r"(ca2)
    );

    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm(
        "sub.cc.u32  %0, %9,  0xFFFFFFFF;\n\t" "subc.cc.u32 %1, %10, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %2, %11, 0;\n\t"          "subc.cc.u32 %3, %12, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %4, %13, 0xFFFFFFFF;\n\t" "subc.cc.u32 %5, %14, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %6, %15, 0xFFFFFFFF;\n\t" "subc.cc.u32 %7, %16, 0xFFFFFFFE;\n\t"
        "subc.u32    %8, %17, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t8),"r"(t9),"r"(t10),"r"(t11),"r"(t12),"r"(t13),"r"(t14),"r"(t15),"r"(ca3)
    );
    r.v[0]=(t8&bw)|(s0&~bw);  r.v[1]=(t9&bw)|(s1&~bw);  r.v[2]=(t10&bw)|(s2&~bw); r.v[3]=(t11&bw)|(s3&~bw);
    r.v[4]=(t12&bw)|(s4&~bw); r.v[5]=(t13&bw)|(s5&~bw); r.v[6]=(t14&bw)|(s6&~bw); r.v[7]=(t15&bw)|(s7&~bw);
}

static __device__ __forceinline__ void fp_mul(U256& r, const U256& a, const U256& b) {
    U512 s; u512_mul_comba(s, a, b); fp_mont_red_r64(r, s);
}
static __device__ __forceinline__ void fp_sqr(U256& r, const U256& a) {
    U512 s; u512_sqr_comba(s, a); fp_mont_red_r64(r, s);
}
// v8.0 Lazy U512 Solinas subtract-and-reduce: r = (p1 - p2)*R^{-1} mod SM2_P in ONE R64 reduction!
static __device__ __forceinline__ void u512_sub_red_r64(U256& r, const U512& p1, const U512& p2) {
    U512 s; uint32_t bw;
    asm(
        "sub.cc.u32  %0,  %17, %33;\n\t" "subc.cc.u32 %1,  %18, %34;\n\t"
        "subc.cc.u32 %2,  %19, %35;\n\t" "subc.cc.u32 %3,  %20, %36;\n\t"
        "subc.cc.u32 %4,  %21, %37;\n\t" "subc.cc.u32 %5,  %22, %38;\n\t"
        "subc.cc.u32 %6,  %23, %39;\n\t" "subc.cc.u32 %7,  %24, %40;\n\t"
        "subc.cc.u32 %8,  %25, %41;\n\t" "subc.cc.u32 %9,  %26, %42;\n\t"
        "subc.cc.u32 %10, %27, %43;\n\t" "subc.cc.u32 %11, %28, %44;\n\t"
        "subc.cc.u32 %12, %29, %45;\n\t" "subc.cc.u32 %13, %30, %46;\n\t"
        "subc.cc.u32 %14, %31, %47;\n\t" "subc.cc.u32 %15, %32, %48;\n\t"
        "subc.u32    %16, 0,   0;\n\t"
        : "=r"(s.v[0]),"=r"(s.v[1]),"=r"(s.v[2]),"=r"(s.v[3]),"=r"(s.v[4]),"=r"(s.v[5]),"=r"(s.v[6]),"=r"(s.v[7]),
          "=r"(s.v[8]),"=r"(s.v[9]),"=r"(s.v[10]),"=r"(s.v[11]),"=r"(s.v[12]),"=r"(s.v[13]),"=r"(s.v[14]),"=r"(s.v[15]),"=r"(bw)
        : "r"(p1.v[0]),"r"(p1.v[1]),"r"(p1.v[2]),"r"(p1.v[3]),"r"(p1.v[4]),"r"(p1.v[5]),"r"(p1.v[6]),"r"(p1.v[7]),
          "r"(p1.v[8]),"r"(p1.v[9]),"r"(p1.v[10]),"r"(p1.v[11]),"r"(p1.v[12]),"r"(p1.v[13]),"r"(p1.v[14]),"r"(p1.v[15]),
          "r"(p2.v[0]),"r"(p2.v[1]),"r"(p2.v[2]),"r"(p2.v[3]),"r"(p2.v[4]),"r"(p2.v[5]),"r"(p2.v[6]),"r"(p2.v[7]),
          "r"(p2.v[8]),"r"(p2.v[9]),"r"(p2.v[10]),"r"(p2.v[11]),"r"(p2.v[12]),"r"(p2.v[13]),"r"(p2.v[14]),"r"(p2.v[15])
    );
    uint32_t bw7 = bw & 0xFFFFFFFEu;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"  "addc.cc.u32 %1, %1, %8;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %8;\n\t"
        "addc.cc.u32 %4, %4, %8;\n\t"  "addc.cc.u32 %5, %5, %8;\n\t"
        "addc.cc.u32 %6, %6, %8;\n\t"  "addc.u32    %7, %7, %9;\n\t"
        : "+r"(s.v[8]),"+r"(s.v[9]),"+r"(s.v[10]),"+r"(s.v[11]),"+r"(s.v[12]),"+r"(s.v[13]),"+r"(s.v[14]),"+r"(s.v[15])
        : "r"(bw),"r"(bw7)
    );
    fp_mont_red_r64(r, s);
}
static __device__ __forceinline__ void u512_mul_comba_x2(
    U512& r1, const U256& a1, const U256& b1,
    U512& r2, const U256& a2, const U256& b2)
{
    u512_mul_comba(r1, a1, b1);
    u512_mul_comba(r2, a2, b2);
}

static __device__ __forceinline__ void u512_mul_sqr_comba_x2(
    U512& r1, const U256& a1, const U256& b1,
    U512& r2, const U256& g)
{
    u512_mul_comba(r1, a1, b1);
    u512_sqr_comba(r2, g);
}

static __device__ __forceinline__ void fp_mul_x2(U256& r1, const U256& a1, const U256& b1,
                                          U256& r2, const U256& a2, const U256& b2) {
    U512 s1, s2;
    u512_mul_comba_x2(s1, a1, b1, s2, a2, b2);
    fp_mont_red_r64(r1, s1);
    fp_mont_red_r64(r2, s2);
}

static __device__ __forceinline__ void fp_mul_sub_r64_lazy_x2(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U512 p1, p2; u512_mul_comba_x2(p1, a, b, p2, c, d);
    u512_sub_red_r64(r, p1, p2);
}

static __device__ __forceinline__ void fp_mul_sub_r64_lazy(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U512 p1, p2; u512_mul_comba(p1, a, b); u512_mul_comba(p2, c, d);
    u512_sub_red_r64(r, p1, p2);
}
static __device__ __forceinline__ void fp_mul_sub_sqr_r64_lazy(U256& r, const U256& a, const U256& b, const U256& g) {
    U512 p1, p2; u512_mul_sqr_comba_x2(p1, a, b, p2, g);
    u512_sub_red_r64(r, p1, p2);
}
static __device__ __forceinline__ void fp_half(U256& r, const U256& a) {
    uint32_t odd = -(a.v[0] & 1u);
    uint32_t odd7 = odd & 0xFFFFFFFEu;
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, carry;
    asm(
        "add.cc.u32  %0, %9,  %17;\n\t" "addc.cc.u32 %1, %10, %17;\n\t"
        "addc.cc.u32 %2, %11, 0;\n\t"   "addc.cc.u32 %3, %12, %17;\n\t"
        "addc.cc.u32 %4, %13, %17;\n\t" "addc.cc.u32 %5, %14, %17;\n\t"
        "addc.cc.u32 %6, %15, %17;\n\t" "addc.cc.u32 %7, %16, %18;\n\t"
        "addc.u32    %8, 0,   0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(carry)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(odd),"r"(odd7)
    );
    r.v[0] = __funnelshift_r(t0, t1, 1); r.v[1] = __funnelshift_r(t1, t2, 1);
    r.v[2] = __funnelshift_r(t2, t3, 1); r.v[3] = __funnelshift_r(t3, t4, 1);
    r.v[4] = __funnelshift_r(t4, t5, 1); r.v[5] = __funnelshift_r(t5, t6, 1);
    r.v[6] = __funnelshift_r(t6, t7, 1); r.v[7] = __funnelshift_r(t7, carry, 1);
}
#endif // !__MACACC__
static __device__ __forceinline__ void fp_to_mont(U256& r, const U256& a) {
    U256 r2; u256_load(r2, DC_SM2_P_R2);
    fp_mul(r, a, r2);
}
static __device__ __forceinline__ void fp_from_mont(U256& r, const U256& a) {
#if defined(__MACACC__)
    U256 one = {{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    fp_mul(r, a, one);
#else
    U512 s;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { s.v[i] = a.v[i]; s.v[i + 8] = 0u; }
    fp_mont_red_r64(r, s);
#endif
}

// ============================================================================
// v5.0 Zero-Mul Solinas Bernstein-Yang divsteps-30 Modular Inversion mod SM2_P!
//   SM2_P = 2^256 - 2^224 - 2^96 + 2^64 - 1 => -P^{-1} mod 2^32 == +1!
//   md = t0d & 0x3FFFFFFFu (0 muls), md*P = (-1 + 2^64 - 2^96 - 2^224 + 2^256)*md (0 muls!)
//   586M+ inv/s on RTX 5060 Ti, 0 B stack/spill, exact 20 rounds (600 > 590 bound)!
// ============================================================================
struct S288 { uint32_t v[9]; };

static __device__ __forceinline__ void sm2_update_fg_30(
    S288& f, S288& g, int32_t u, int32_t v, int32_t q, int32_t r)
{
    int64_t cf = 0, cg = 0; uint32_t nf[9], ng[9];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int64_t fi = (int64_t)(uint64_t)f.v[i], gi = (int64_t)(uint64_t)g.v[i];
        cf += (int64_t)u * fi + (int64_t)v * gi; cg += (int64_t)q * fi + (int64_t)r * gi;
        nf[i] = (uint32_t)cf; cf >>= 32; ng[i] = (uint32_t)cg; cg >>= 32;
    }
    {
        int64_t f8 = (int64_t)(int32_t)f.v[8], g8 = (int64_t)(int32_t)g.v[8];
        cf += (int64_t)u * f8 + (int64_t)v * g8; cg += (int64_t)q * f8 + (int64_t)r * g8;
        nf[8] = (uint32_t)cf; cf >>= 32; ng[8] = (uint32_t)cg; cg >>= 32;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        f.v[i] = __funnelshift_r(nf[i], nf[i + 1], 30);
        g.v[i] = __funnelshift_r(ng[i], ng[i + 1], 30);
    }
    f.v[8] = __funnelshift_r(nf[8], (uint32_t)cf, 30);
    g.v[8] = __funnelshift_r(ng[8], (uint32_t)cg, 30);
}

static __device__ __forceinline__ void sm2_update_de_30_solinas(
    S288& d, S288& e, int32_t u, int32_t v, int32_t q, int32_t r)
{
    uint32_t t0d = (uint32_t)((int64_t)u * (uint64_t)d.v[0] + (int64_t)v * (uint64_t)e.v[0]);
    uint32_t t0e = (uint32_t)((int64_t)q * (uint64_t)d.v[0] + (int64_t)r * (uint64_t)e.v[0]);
    int64_t md = (int64_t)(t0d & 0x3FFFFFFFu);
    int64_t me = (int64_t)(t0e & 0x3FFFFFFFu);
    int64_t cd = -md, ce = -me;
    uint32_t nd[9], ne[9];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int64_t di = (int64_t)(uint64_t)d.v[i], ei = (int64_t)(uint64_t)e.v[i];
        cd += (int64_t)u * di + (int64_t)v * ei;
        ce += (int64_t)q * di + (int64_t)r * ei;
        if (i == 2) { cd += md; ce += me; }
        if (i == 3) { cd -= md; ce -= me; }
        if (i == 7) { cd -= md; ce -= me; }
        nd[i] = (uint32_t)cd; cd >>= 32;
        ne[i] = (uint32_t)ce; ce >>= 32;
    }
    {
        int64_t d8 = (int64_t)(int32_t)d.v[8], e8 = (int64_t)(int32_t)e.v[8];
        cd += (int64_t)u * d8 + (int64_t)v * e8 + md;
        ce += (int64_t)q * d8 + (int64_t)r * e8 + me;
        nd[8] = (uint32_t)cd; cd >>= 32;
        ne[8] = (uint32_t)ce; ce >>= 32;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d.v[i] = __funnelshift_r(nd[i], nd[i + 1], 30);
        e.v[i] = __funnelshift_r(ne[i], ne[i + 1], 30);
    }
    d.v[8] = __funnelshift_r(nd[8], (uint32_t)cd, 30);
    e.v[8] = __funnelshift_r(ne[8], (uint32_t)ce, 30);
    auto clamp = [](S288& x) {
        uint32_t nonneg = ~((uint32_t)((int32_t)x.v[8] >> 31));
#if defined(__MACACC__)
        uint64_t bw = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint64_t sub = (uint64_t)(DC_SM2_P[i] & nonneg) + bw;
            uint64_t xi = (uint64_t)x.v[i];
            x.v[i] = (uint32_t)(xi - sub);
            bw = (xi < sub) ? 1ULL : 0ULL;
        }
        x.v[8] -= (uint32_t)bw;
#else
        asm volatile(
            "sub.cc.u32  %0, %0, %9;\n\t"  "subc.cc.u32 %1, %1, %10;\n\t"
            "subc.cc.u32 %2, %2, %11;\n\t" "subc.cc.u32 %3, %3, %12;\n\t"
            "subc.cc.u32 %4, %4, %13;\n\t" "subc.cc.u32 %5, %5, %14;\n\t"
            "subc.cc.u32 %6, %6, %15;\n\t" "subc.cc.u32 %7, %7, %16;\n\t"
            "subc.u32    %8, %8, 0;\n\t"
            : "+r"(x.v[0]),"+r"(x.v[1]),"+r"(x.v[2]),"+r"(x.v[3]),
              "+r"(x.v[4]),"+r"(x.v[5]),"+r"(x.v[6]),"+r"(x.v[7]),"+r"(x.v[8])
            : "r"(DC_SM2_P[0]&nonneg),"r"(DC_SM2_P[1]&nonneg),"r"(DC_SM2_P[2]&nonneg),"r"(DC_SM2_P[3]&nonneg),
              "r"(DC_SM2_P[4]&nonneg),"r"(DC_SM2_P[5]&nonneg),"r"(DC_SM2_P[6]&nonneg),"r"(DC_SM2_P[7]&nonneg)
        );
#endif
    };
    clamp(d); clamp(e);
}

// Wuille-Maxwell divsteps2 (zeta = -1, swap = (zeta >> 31) & -(g0 & 1), zeta = (zeta ^ swap) - 1):
// Proven worst-case <= 590 steps (< 600 = 20*30) for ALL 256-bit inputs!
template<bool EARLY_EXIT>
static __device__ __noinline__ void fp_inv_impl(U256& out, const U256& a) {
    S288 f, g, d, e;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { f.v[i]=DC_SM2_P[i]; g.v[i]=a.v[i]; d.v[i]=0u; e.v[i]=DC_SM2_P_R2[i]; }
    f.v[8]=0u; g.v[8]=0u; d.v[8]=0u; e.v[8]=0u;
    int32_t zeta = -1;
    opensmx_mask_t mask = EARLY_EXIT ? opensmx_activemask() : 0;
    #pragma unroll 1
    for (int round = 0; round < 20; ++round) {
        if constexpr (EARLY_EXIT) {
            if (round >= 11) {
                uint32_t gnz = g.v[0]|g.v[1]|g.v[2]|g.v[3]|g.v[4]|g.v[5]|g.v[6]|g.v[7]|g.v[8];
                if (__all_sync(mask, gnz == 0u)) break;
            }
        }
        uint32_t f0 = f.v[0], g0 = g.v[0];
        int32_t u = 1, v = 0, q = 0, r = 1;
        #pragma unroll
        for (int step = 0; step < 30; ++step) {
            int32_t swap = (zeta >> 31) & (-(int32_t)(g0 & 1u));
            int32_t nf0 = (int32_t)((f0 & ~(uint32_t)swap) | (g0 & (uint32_t)swap));
            int32_t ng0 = (int32_t)((g0 & ~(uint32_t)swap) | ((0u - f0) & (uint32_t)swap));
            int32_t nu  = (u  & ~swap) | (q  & swap);
            int32_t nv  = (v  & ~swap) | (r  & swap);
            int32_t nq  = (q  & ~swap) | ((int32_t)(0u - (uint32_t)u) & swap);
            int32_t nr  = (r  & ~swap) | ((int32_t)(0u - (uint32_t)v) & swap);
            zeta = (zeta ^ swap) - 1;
            int32_t addm = -(int32_t)(ng0 & 1);
            g0 = (uint32_t)(((uint32_t)ng0 + ((uint32_t)nf0 & (uint32_t)addm)) >> 1);
            f0 = (uint32_t)nf0;
            u = (int32_t)((uint32_t)nu << 1);
            v = (int32_t)((uint32_t)nv << 1);
            q = (int32_t)((uint32_t)nq + ((uint32_t)nu & (uint32_t)addm));
            r = (int32_t)((uint32_t)nr + ((uint32_t)nv & (uint32_t)addm));
        }
        sm2_update_fg_30(f, g, u, v, q, r);
        sm2_update_de_30_solinas(d, e, u, v, q, r);
    }
    uint32_t dneg = (uint32_t)((int32_t)d.v[8] >> 31);
    U256 res;
#if defined(__MACACC__)
    {
        uint64_t c = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c += (uint64_t)d.v[i] + (uint64_t)(DC_SM2_P[i] & dneg);
            res.v[i] = (uint32_t)c;
            c >>= 32;
        }
    }
#else
    asm volatile(
        "add.cc.u32  %0, %8,  %16;\n\t" "addc.cc.u32 %1, %9,  %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t" "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t" "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t" "addc.u32    %7, %15, %23;\n\t"
        : "=r"(res.v[0]),"=r"(res.v[1]),"=r"(res.v[2]),"=r"(res.v[3]),
          "=r"(res.v[4]),"=r"(res.v[5]),"=r"(res.v[6]),"=r"(res.v[7])
        : "r"(d.v[0]),"r"(d.v[1]),"r"(d.v[2]),"r"(d.v[3]),
          "r"(d.v[4]),"r"(d.v[5]),"r"(d.v[6]),"r"(d.v[7]),
          "r"(DC_SM2_P[0]&dneg),"r"(DC_SM2_P[1]&dneg),"r"(DC_SM2_P[2]&dneg),"r"(DC_SM2_P[3]&dneg),
          "r"(DC_SM2_P[4]&dneg),"r"(DC_SM2_P[5]&dneg),"r"(DC_SM2_P[6]&dneg),"r"(DC_SM2_P[7]&dneg)
    );
#endif
    if ((int32_t)f.v[8] < 0) fp_neg(res, res);
    out = res;
}

static __device__ __forceinline__ void fp_inv(U256& out, const U256& a) { fp_inv_impl<true>(out, a); }
static __device__ __forceinline__ void fp_inv_ct(U256& out, const U256& a) { fp_inv_impl<false>(out, a); }

// Reference Optimal Addition Chain for SM2 p - 2 (retained for verification cross-checks)
static __device__ __noinline__ void fp_inv_fermat(U256& r, const U256& a) {
    U256 x2, x3, x6, x12, x24, x30, x31, x32, x64, x128, t;
    auto sqrn = [](U256& y, const U256& x, int n) {
        u256_copy(y, x);
        #pragma unroll 1
        for (int i = 0; i < n; ++i) fp_sqr(y, y);
    };
    fp_sqr(t, a);          fp_mul(x2, t, a);      // 2^2 - 1
    fp_sqr(t, x2);         fp_mul(x3, t, a);      // 2^3 - 1
    sqrn(t, x3, 3);        fp_mul(x6, t, x3);     // 2^6 - 1
    sqrn(t, x6, 6);        fp_mul(x12, t, x6);    // 2^12 - 1
    sqrn(t, x12, 12);      fp_mul(x24, t, x12);   // 2^24 - 1
    sqrn(t, x24, 6);       fp_mul(x30, t, x6);    // 2^30 - 1
    fp_sqr(t, x30);        fp_mul(x31, t, a);     // 2^31 - 1
    fp_sqr(t, x31);        fp_mul(x32, t, a);     // 2^32 - 1
    sqrn(t, x32, 32);      fp_mul(x64, t, x32);   // 2^64 - 1
    sqrn(t, x64, 64);      fp_mul(x128, t, x64);  // 2^128 - 1

    // p - 2 = 31 ones, 0, 128 ones, 32 zeros, 62 ones, 0, 1
    sqrn(t, x31, 1);                              // 31 ones, 0
    sqrn(t, t, 128);       fp_mul(t, t, x128);    // + 128 ones
    sqrn(t, t, 32);                               // + 32 zeros
    sqrn(t, t, 31);        fp_mul(t, t, x31);     // + 31 ones
    sqrn(t, t, 31);        fp_mul(t, t, x31);     // + 31 ones (= 62 ones)
    sqrn(t, t, 2);         fp_mul(r, t, a);       // + 0, 1
}

// ============================================================================
// Scalar Field F_N Arithmetic (8x32 Comba MAD96 Montgomery mod SM2_N)
// ============================================================================
#if defined(__MACACC__)
static __device__ __forceinline__ void sm2_csub_n(U256& r, const uint32_t t[8], uint32_t c) {
    uint32_t s[8], bw = 0, dummy = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = __builtin_subc(t[i], DC_SM2_N[i], bw, &bw);
    uint32_t hi = __builtin_subc(c, 0u, bw, &dummy);
    asm("" : "+r"(hi));
    bool use_t = ((int32_t)hi < 0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = use_t ? t[i] : s[i];
}

static __device__ __forceinline__ void fn_add(U256& r, const U256& a, const U256& b) {
    uint32_t t[8], c = 0, dummy = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = __builtin_addc(a.v[i], b.v[i], c, &c);
    uint32_t carry = __builtin_addc(0u, 0u, c, &dummy);
    sm2_csub_n(r, t, carry);
}

static __device__ __forceinline__ void fn_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t[8], bw = 0, c = 0, dummy = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = __builtin_subc(a.v[i], b.v[i], bw, &bw);
    uint32_t mask = __builtin_subc(0u, 0u, bw, &dummy);
    asm("" : "+r"(mask));
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = __builtin_addc(t[i], DC_SM2_N[i] & mask, c, &c);
}

static __device__ __forceinline__ void fn_mont_red_u512(U256& r, const U512& T) {
    uint32_t w[17];
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = T.v[i];
    w[16] = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t u = w[i] * SM2_N_INV32;
        uint64_t c = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint64_t sc = (uint64_t)w[i + j] + c;
            uint64_t t = sc + (uint64_t)u * (uint64_t)DC_SM2_N[j];
            w[i + j] = (uint32_t)t;
            c = t >> 32;
        }
        int k = i + 8;
        while (c && k < 17) {
            c += w[k];
            w[k] = (uint32_t)c;
            c >>= 32;
            ++k;
        }
    }
    sm2_csub_n(r, &w[8], w[16]);
}

static __device__ __forceinline__ void fn_mul(U256& r, const U256& a, const U256& b) {
    // Verified 9x29 Comba Montgomery mul mod SM2_N: r = a * b * 2^(-256) mod SM2_N
    constexpr uint32_t N0 = 0x19D54123u, N1 = 0x1DDFA049u, N2 = 0x11814AD4u, N3 = 0x07BED643u;
    constexpr uint32_t N4 = 0x1FFFF720u, N5 = 0x1FFFFFFFu, N6 = 0x1FFFFFFFu, N7 = 0x1FDFFFFFu, N8 = 0x00FFFFFFu;
    constexpr uint32_t NI = 0x12350975u;
    uint32_t a0 = (a.v[0] << 5) & 0x1FFFFFFFu;
    uint32_t a1 = ((a.v[0] >> 24) | (a.v[1] << 8)) & 0x1FFFFFFFu;
    uint32_t a2 = ((a.v[1] >> 21) | (a.v[2] << 11)) & 0x1FFFFFFFu;
    uint32_t a3 = ((a.v[2] >> 18) | (a.v[3] << 14)) & 0x1FFFFFFFu;
    uint32_t a4 = ((a.v[3] >> 15) | (a.v[4] << 17)) & 0x1FFFFFFFu;
    uint32_t a5 = ((a.v[4] >> 12) | (a.v[5] << 20)) & 0x1FFFFFFFu;
    uint32_t a6 = ((a.v[5] >> 9)  | (a.v[6] << 23)) & 0x1FFFFFFFu;
    uint32_t a7 = ((a.v[6] >> 6)  | (a.v[7] << 26)) & 0x1FFFFFFFu;
    uint32_t a8 =  (a.v[7] >> 3);

    uint32_t b0 = b.v[0] & 0x1FFFFFFFu;
    uint32_t b1 = ((b.v[0] >> 29) | (b.v[1] << 3)) & 0x1FFFFFFFu;
    uint32_t b2 = ((b.v[1] >> 26) | (b.v[2] << 6)) & 0x1FFFFFFFu;
    uint32_t b3 = ((b.v[2] >> 23) | (b.v[3] << 9)) & 0x1FFFFFFFu;
    uint32_t b4 = ((b.v[3] >> 20) | (b.v[4] << 12)) & 0x1FFFFFFFu;
    uint32_t b5 = ((b.v[4] >> 17) | (b.v[5] << 15)) & 0x1FFFFFFFu;
    uint32_t b6 = ((b.v[5] >> 14) | (b.v[6] << 18)) & 0x1FFFFFFFu;
    uint32_t b7 = ((b.v[6] >> 11) | (b.v[7] << 21)) & 0x1FFFFFFFu;
    uint32_t b8 =  (b.v[7] >> 8);

    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8;
    uint64_t acc = 0;

    SM2_R29_MAD(acc,a0,b0);
    u0 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u0,N0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b1); SM2_R29_MAD(acc,a1,b0); SM2_R29_MAD(acc,u0,N1);
    u1 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u1,N0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b2); SM2_R29_MAD(acc,a1,b1); SM2_R29_MAD(acc,a2,b0); SM2_R29_MAD(acc,u0,N2); SM2_R29_MAD(acc,u1,N1);
    u2 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u2,N0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b3); SM2_R29_MAD(acc,a1,b2); SM2_R29_MAD(acc,a2,b1); SM2_R29_MAD(acc,a3,b0); SM2_R29_MAD(acc,u0,N3); SM2_R29_MAD(acc,u1,N2); SM2_R29_MAD(acc,u2,N1);
    u3 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u3,N0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b4); SM2_R29_MAD(acc,a1,b3); SM2_R29_MAD(acc,a2,b2); SM2_R29_MAD(acc,a3,b1); SM2_R29_MAD(acc,a4,b0); SM2_R29_MAD(acc,u0,N4); SM2_R29_MAD(acc,u1,N3); SM2_R29_MAD(acc,u2,N2); SM2_R29_MAD(acc,u3,N1);
    u4 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u4,N0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b5); SM2_R29_MAD(acc,a1,b4); SM2_R29_MAD(acc,a2,b3); SM2_R29_MAD(acc,a3,b2); SM2_R29_MAD(acc,a4,b1); SM2_R29_MAD(acc,a5,b0); SM2_R29_MAD(acc,u0,N5); SM2_R29_MAD(acc,u1,N4); SM2_R29_MAD(acc,u2,N3); SM2_R29_MAD(acc,u3,N2); SM2_R29_MAD(acc,u4,N1);
    u5 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u5,N0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b6); SM2_R29_MAD(acc,a1,b5); SM2_R29_MAD(acc,a2,b4); SM2_R29_MAD(acc,a3,b3); SM2_R29_MAD(acc,a4,b2); SM2_R29_MAD(acc,a5,b1); SM2_R29_MAD(acc,a6,b0); SM2_R29_MAD(acc,u0,N6); SM2_R29_MAD(acc,u1,N5); SM2_R29_MAD(acc,u2,N4); SM2_R29_MAD(acc,u3,N3); SM2_R29_MAD(acc,u4,N2); SM2_R29_MAD(acc,u5,N1);
    u6 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u6,N0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b7); SM2_R29_MAD(acc,a1,b6); SM2_R29_MAD(acc,a2,b5); SM2_R29_MAD(acc,a3,b4); SM2_R29_MAD(acc,a4,b3); SM2_R29_MAD(acc,a5,b2); SM2_R29_MAD(acc,a6,b1); SM2_R29_MAD(acc,a7,b0); SM2_R29_MAD(acc,u0,N7); SM2_R29_MAD(acc,u1,N6); SM2_R29_MAD(acc,u2,N5); SM2_R29_MAD(acc,u3,N4); SM2_R29_MAD(acc,u4,N3); SM2_R29_MAD(acc,u5,N2); SM2_R29_MAD(acc,u6,N1);
    u7 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u7,N0); acc >>= 29;
    SM2_R29_MAD(acc,a0,b8); SM2_R29_MAD(acc,a1,b7); SM2_R29_MAD(acc,a2,b6); SM2_R29_MAD(acc,a3,b5); SM2_R29_MAD(acc,a4,b4); SM2_R29_MAD(acc,a5,b3); SM2_R29_MAD(acc,a6,b2); SM2_R29_MAD(acc,a7,b1); SM2_R29_MAD(acc,a8,b0); SM2_R29_MAD(acc,u0,N8); SM2_R29_MAD(acc,u1,N7); SM2_R29_MAD(acc,u2,N6); SM2_R29_MAD(acc,u3,N5); SM2_R29_MAD(acc,u4,N4); SM2_R29_MAD(acc,u5,N3); SM2_R29_MAD(acc,u6,N2); SM2_R29_MAD(acc,u7,N1);
    u8 = ((uint32_t)acc * NI) & 0x1FFFFFFFu; SM2_R29_MAD(acc,u8,N0); acc >>= 29;

    SM2_R29_MAD(acc,a1,b8); SM2_R29_MAD(acc,a2,b7); SM2_R29_MAD(acc,a3,b6); SM2_R29_MAD(acc,a4,b5); SM2_R29_MAD(acc,a5,b4); SM2_R29_MAD(acc,a6,b3); SM2_R29_MAD(acc,a7,b2); SM2_R29_MAD(acc,a8,b1); SM2_R29_MAD(acc,u1,N8); SM2_R29_MAD(acc,u2,N7); SM2_R29_MAD(acc,u3,N6); SM2_R29_MAD(acc,u4,N5); SM2_R29_MAD(acc,u5,N4); SM2_R29_MAD(acc,u6,N3); SM2_R29_MAD(acc,u7,N2); SM2_R29_MAD(acc,u8,N1);
    uint32_t r0 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a2,b8); SM2_R29_MAD(acc,a3,b7); SM2_R29_MAD(acc,a4,b6); SM2_R29_MAD(acc,a5,b5); SM2_R29_MAD(acc,a6,b4); SM2_R29_MAD(acc,a7,b3); SM2_R29_MAD(acc,a8,b2); SM2_R29_MAD(acc,u2,N8); SM2_R29_MAD(acc,u3,N7); SM2_R29_MAD(acc,u4,N6); SM2_R29_MAD(acc,u5,N5); SM2_R29_MAD(acc,u6,N4); SM2_R29_MAD(acc,u7,N3); SM2_R29_MAD(acc,u8,N2);
    uint32_t r1 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a3,b8); SM2_R29_MAD(acc,a4,b7); SM2_R29_MAD(acc,a5,b6); SM2_R29_MAD(acc,a6,b5); SM2_R29_MAD(acc,a7,b4); SM2_R29_MAD(acc,a8,b3); SM2_R29_MAD(acc,u3,N8); SM2_R29_MAD(acc,u4,N7); SM2_R29_MAD(acc,u5,N6); SM2_R29_MAD(acc,u6,N5); SM2_R29_MAD(acc,u7,N4); SM2_R29_MAD(acc,u8,N3);
    uint32_t r2 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a4,b8); SM2_R29_MAD(acc,a5,b7); SM2_R29_MAD(acc,a6,b6); SM2_R29_MAD(acc,a7,b5); SM2_R29_MAD(acc,a8,b4); SM2_R29_MAD(acc,u4,N8); SM2_R29_MAD(acc,u5,N7); SM2_R29_MAD(acc,u6,N6); SM2_R29_MAD(acc,u7,N5); SM2_R29_MAD(acc,u8,N4);
    uint32_t r3 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a5,b8); SM2_R29_MAD(acc,a6,b7); SM2_R29_MAD(acc,a7,b6); SM2_R29_MAD(acc,a8,b5); SM2_R29_MAD(acc,u5,N8); SM2_R29_MAD(acc,u6,N7); SM2_R29_MAD(acc,u7,N6); SM2_R29_MAD(acc,u8,N5);
    uint32_t r4 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a6,b8); SM2_R29_MAD(acc,a7,b7); SM2_R29_MAD(acc,a8,b6); SM2_R29_MAD(acc,u6,N8); SM2_R29_MAD(acc,u7,N7); SM2_R29_MAD(acc,u8,N6);
    uint32_t r5 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a7,b8); SM2_R29_MAD(acc,a8,b7); SM2_R29_MAD(acc,u7,N8); SM2_R29_MAD(acc,u8,N7);
    uint32_t r6 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_R29_MAD(acc,a8,b8); SM2_R29_MAD(acc,u8,N8);
    uint32_t r7 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    uint32_t r8 = (uint32_t)acc;

    uint32_t t[8] = {
        r0 | (r1 << 29),
        (r1 >> 3)  | (r2 << 26),
        (r2 >> 6)  | (r3 << 23),
        (r3 >> 9)  | (r4 << 20),
        (r4 >> 12) | (r5 << 17),
        (r5 >> 15) | (r6 << 14),
        (r6 >> 18) | (r7 << 11),
        (r7 >> 21) | (r8 << 8)
    };
    sm2_csub_n(r, t, r8 >> 24);
}

static __device__ __forceinline__ void fn_mul_sub_lazy(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U256 t1, t2; fn_mul(t1, a, b); fn_mul(t2, c, d); fn_sub(r, t1, t2);
}
#else
static __device__ __forceinline__ void fn_add(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,c;
    asm volatile(
        "add.cc.u32 %0,%9,%17;\n\taddc.cc.u32 %1,%10,%18;\n\taddc.cc.u32 %2,%11,%19;\n\taddc.cc.u32 %3,%12,%20;\n\t"
        "addc.cc.u32 %4,%13,%21;\n\taddc.cc.u32 %5,%14,%22;\n\taddc.cc.u32 %6,%15,%23;\n\taddc.cc.u32 %7,%16,%24;\n\taddc.u32 %8,0,0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(c)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32 %0,%9,%17;\n\tsubc.cc.u32 %1,%10,%18;\n\tsubc.cc.u32 %2,%11,%19;\n\tsubc.cc.u32 %3,%12,%20;\n\t"
        "subc.cc.u32 %4,%13,%21;\n\tsubc.cc.u32 %5,%14,%22;\n\tsubc.cc.u32 %6,%15,%23;\n\tsubc.cc.u32 %7,%16,%24;\n\tsubc.u32 %8,%25,0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_N[0]),"r"(DC_SM2_N[1]),"r"(DC_SM2_N[2]),"r"(DC_SM2_N[3]),
          "r"(DC_SM2_N[4]),"r"(DC_SM2_N[5]),"r"(DC_SM2_N[6]),"r"(DC_SM2_N[7]),"r"(c)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}

static __device__ __forceinline__ void fn_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,bw;
    asm volatile(
        "sub.cc.u32 %0,%9,%17;\n\tsubc.cc.u32 %1,%10,%18;\n\tsubc.cc.u32 %2,%11,%19;\n\tsubc.cc.u32 %3,%12,%20;\n\t"
        "subc.cc.u32 %4,%13,%21;\n\tsubc.cc.u32 %5,%14,%22;\n\tsubc.cc.u32 %6,%15,%23;\n\tsubc.cc.u32 %7,%16,%24;\n\tsubc.u32 %8,0,0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(bw)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    asm volatile(
        "add.cc.u32 %0,%8,%16;\n\taddc.cc.u32 %1,%9,%17;\n\taddc.cc.u32 %2,%10,%18;\n\taddc.cc.u32 %3,%11,%19;\n\t"
        "addc.cc.u32 %4,%12,%20;\n\taddc.cc.u32 %5,%13,%21;\n\taddc.cc.u32 %6,%14,%22;\n\taddc.u32 %7,%15,%23;\n\t"
        : "=r"(r.v[0]),"=r"(r.v[1]),"=r"(r.v[2]),"=r"(r.v[3]),"=r"(r.v[4]),"=r"(r.v[5]),"=r"(r.v[6]),"=r"(r.v[7])
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_N[0]&bw),"r"(DC_SM2_N[1]&bw),"r"(DC_SM2_N[2]&bw),"r"(DC_SM2_N[3]&bw),
          "r"(DC_SM2_N[4]&bw),"r"(DC_SM2_N[5]&bw),"r"(DC_SM2_N[6]&bw),"r"(DC_SM2_N[7]&bw)
    );
}

static __device__ __forceinline__ void fn_mont_red_u512(U256& r, const U512& T) {
    uint32_t m0=DC_SM2_N[0], m1=DC_SM2_N[1], m2=DC_SM2_N[2], m3=DC_SM2_N[3];
    uint32_t m4=DC_SM2_N[4], m5=DC_SM2_N[5], m6=DC_SM2_N[6], m7=DC_SM2_N[7];
    uint32_t lo=T.v[0], mid=0, hi=0;
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    #define SHIFT() lo = mid; mid = hi; hi = 0;
    u0 = lo * SM2_N_INV32; SM2_MAD96(lo,mid,hi,u0,m0); SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[1]); SM2_MAD96(lo,mid,hi,u0,m1);
    u1 = lo * SM2_N_INV32; SM2_MAD96(lo,mid,hi,u1,m0); SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[2]); SM2_MAD96(lo,mid,hi,u0,m2); SM2_MAD96(lo,mid,hi,u1,m1);
    u2 = lo * SM2_N_INV32; SM2_MAD96(lo,mid,hi,u2,m0); SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[3]); SM2_MAD96(lo,mid,hi,u0,m3); SM2_MAD96(lo,mid,hi,u1,m2); SM2_MAD96(lo,mid,hi,u2,m1);
    u3 = lo * SM2_N_INV32; SM2_MAD96(lo,mid,hi,u3,m0); SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[4]); SM2_MAD96(lo,mid,hi,u0,m4); SM2_MAD96(lo,mid,hi,u1,m3); SM2_MAD96(lo,mid,hi,u2,m2); SM2_MAD96(lo,mid,hi,u3,m1);
    u4 = lo * SM2_N_INV32; SM2_MAD96(lo,mid,hi,u4,m0); SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[5]); SM2_MAD96(lo,mid,hi,u0,m5); SM2_MAD96(lo,mid,hi,u1,m4); SM2_MAD96(lo,mid,hi,u2,m3); SM2_MAD96(lo,mid,hi,u3,m2); SM2_MAD96(lo,mid,hi,u4,m1);
    u5 = lo * SM2_N_INV32; SM2_MAD96(lo,mid,hi,u5,m0); SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[6]); SM2_MAD96(lo,mid,hi,u0,m6); SM2_MAD96(lo,mid,hi,u1,m5); SM2_MAD96(lo,mid,hi,u2,m4); SM2_MAD96(lo,mid,hi,u3,m3); SM2_MAD96(lo,mid,hi,u4,m2); SM2_MAD96(lo,mid,hi,u5,m1);
    u6 = lo * SM2_N_INV32; SM2_MAD96(lo,mid,hi,u6,m0); SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[7]); SM2_MAD96(lo,mid,hi,u0,m7); SM2_MAD96(lo,mid,hi,u1,m6); SM2_MAD96(lo,mid,hi,u2,m5); SM2_MAD96(lo,mid,hi,u3,m4); SM2_MAD96(lo,mid,hi,u4,m3); SM2_MAD96(lo,mid,hi,u5,m2); SM2_MAD96(lo,mid,hi,u6,m1);
    u7 = lo * SM2_N_INV32; SM2_MAD96(lo,mid,hi,u7,m0); SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[8]);  SM2_MAD96(lo,mid,hi,u1,m7); SM2_MAD96(lo,mid,hi,u2,m6); SM2_MAD96(lo,mid,hi,u3,m5); SM2_MAD96(lo,mid,hi,u4,m4); SM2_MAD96(lo,mid,hi,u5,m3); SM2_MAD96(lo,mid,hi,u6,m2); SM2_MAD96(lo,mid,hi,u7,m1); t0 = lo; SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[9]);  SM2_MAD96(lo,mid,hi,u2,m7); SM2_MAD96(lo,mid,hi,u3,m6); SM2_MAD96(lo,mid,hi,u4,m5); SM2_MAD96(lo,mid,hi,u5,m4); SM2_MAD96(lo,mid,hi,u6,m3); SM2_MAD96(lo,mid,hi,u7,m2); t1 = lo; SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[10]); SM2_MAD96(lo,mid,hi,u3,m7); SM2_MAD96(lo,mid,hi,u4,m6); SM2_MAD96(lo,mid,hi,u5,m5); SM2_MAD96(lo,mid,hi,u6,m4); SM2_MAD96(lo,mid,hi,u7,m3); t2 = lo; SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[11]); SM2_MAD96(lo,mid,hi,u4,m7); SM2_MAD96(lo,mid,hi,u5,m6); SM2_MAD96(lo,mid,hi,u6,m5); SM2_MAD96(lo,mid,hi,u7,m4); t3 = lo; SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[12]); SM2_MAD96(lo,mid,hi,u5,m7); SM2_MAD96(lo,mid,hi,u6,m6); SM2_MAD96(lo,mid,hi,u7,m5); t4 = lo; SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[13]); SM2_MAD96(lo,mid,hi,u6,m7); SM2_MAD96(lo,mid,hi,u7,m6); t5 = lo; SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[14]); SM2_MAD96(lo,mid,hi,u7,m7); t6 = lo; SHIFT();
    SM2_ADD96(lo,mid,hi,T.v[15]); t7 = lo; SHIFT();
    #undef SHIFT
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32 %0,%9,%17;\n\tsubc.cc.u32 %1,%10,%18;\n\tsubc.cc.u32 %2,%11,%19;\n\tsubc.cc.u32 %3,%12,%20;\n\t"
        "subc.cc.u32 %4,%13,%21;\n\tsubc.cc.u32 %5,%14,%22;\n\tsubc.cc.u32 %6,%15,%23;\n\tsubc.cc.u32 %7,%16,%24;\n\tsubc.u32 %8,%25,0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(lo)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}
static __device__ __forceinline__ void fn_mul(U256& r, const U256& a, const U256& b) {
    U512 T; u512_mul_comba(T, a, b); fn_mont_red_u512(r, T);
}
// v8.0 Lazy F_N mul-sub: r = (a*b - c*d)*R^{-1} mod SM2_N in ONE MontRed!
static __device__ __forceinline__ void fn_mul_sub_lazy(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U512 p1, p2, s; uint32_t bw;
    u512_mul_comba_x2(p1, a, b, p2, c, d);
    asm volatile(
        "sub.cc.u32  %0,  %17, %33;\n\t" "subc.cc.u32 %1,  %18, %34;\n\t"
        "subc.cc.u32 %2,  %19, %35;\n\t" "subc.cc.u32 %3,  %20, %36;\n\t"
        "subc.cc.u32 %4,  %21, %37;\n\t" "subc.cc.u32 %5,  %22, %38;\n\t"
        "subc.cc.u32 %6,  %23, %39;\n\t" "subc.cc.u32 %7,  %24, %40;\n\t"
        "subc.cc.u32 %8,  %25, %41;\n\t" "subc.cc.u32 %9,  %26, %42;\n\t"
        "subc.cc.u32 %10, %27, %43;\n\t" "subc.cc.u32 %11, %28, %44;\n\t"
        "subc.cc.u32 %12, %29, %45;\n\t" "subc.cc.u32 %13, %30, %46;\n\t"
        "subc.cc.u32 %14, %31, %47;\n\t" "subc.cc.u32 %15, %32, %48;\n\t"
        "subc.u32    %16, 0,   0;\n\t"
        : "=r"(s.v[0]),"=r"(s.v[1]),"=r"(s.v[2]),"=r"(s.v[3]),"=r"(s.v[4]),"=r"(s.v[5]),"=r"(s.v[6]),"=r"(s.v[7]),
          "=r"(s.v[8]),"=r"(s.v[9]),"=r"(s.v[10]),"=r"(s.v[11]),"=r"(s.v[12]),"=r"(s.v[13]),"=r"(s.v[14]),"=r"(s.v[15]),"=r"(bw)
        : "r"(p1.v[0]),"r"(p1.v[1]),"r"(p1.v[2]),"r"(p1.v[3]),"r"(p1.v[4]),"r"(p1.v[5]),"r"(p1.v[6]),"r"(p1.v[7]),
          "r"(p1.v[8]),"r"(p1.v[9]),"r"(p1.v[10]),"r"(p1.v[11]),"r"(p1.v[12]),"r"(p1.v[13]),"r"(p1.v[14]),"r"(p1.v[15]),
          "r"(p2.v[0]),"r"(p2.v[1]),"r"(p2.v[2]),"r"(p2.v[3]),"r"(p2.v[4]),"r"(p2.v[5]),"r"(p2.v[6]),"r"(p2.v[7]),
          "r"(p2.v[8]),"r"(p2.v[9]),"r"(p2.v[10]),"r"(p2.v[11]),"r"(p2.v[12]),"r"(p2.v[13]),"r"(p2.v[14]),"r"(p2.v[15])
    );
    asm volatile(
        "add.cc.u32  %0, %0, %8;\n\t"  "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t" "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t" "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t" "addc.u32    %7, %7, %15;\n\t"
        : "+r"(s.v[8]),"+r"(s.v[9]),"+r"(s.v[10]),"+r"(s.v[11]),"+r"(s.v[12]),"+r"(s.v[13]),"+r"(s.v[14]),"+r"(s.v[15])
        : "r"(DC_SM2_N[0]&bw),"r"(DC_SM2_N[1]&bw),"r"(DC_SM2_N[2]&bw),"r"(DC_SM2_N[3]&bw),
          "r"(DC_SM2_N[4]&bw),"r"(DC_SM2_N[5]&bw),"r"(DC_SM2_N[6]&bw),"r"(DC_SM2_N[7]&bw)
    );
    fn_mont_red_u512(r, s);
}
#endif // !__MACACC__

// ============================================================================
// Curve Point Operations:
// 1. XYZZ (8M + 2S mixed add; 5M + 2S x-only final add for SM2 Sign!)
// 2. Jacobian (3M + 5S doubling for a=-3; 7M + 4S mixed add for Unknown PMul/Verify!)
// ============================================================================
static __device__ __forceinline__ void jac_set_inf(Jac& R) { u256_zero(R.X); fp_set_one(R.Y); u256_zero(R.Z); R.inf = true; }
static __device__ __forceinline__ void jac_from_aff(Jac& R, const Affine& P) { R.X = P.x; R.Y = P.y; fp_set_one(R.Z); R.inf = false; }

static __device__ __forceinline__ void xyzz_set_inf(XYZZ& R) { u256_zero(R.X); fp_set_one(R.Y); u256_zero(R.ZZ); u256_zero(R.ZZZ); R.inf = true; }
static __device__ __forceinline__ void xyzz_from_aff(XYZZ& R, const Affine& P) {
    R.X = P.x; R.Y = P.y; fp_set_one(R.ZZ); fp_set_one(R.ZZZ); R.inf = false;
}

// Jacobian doubling for a = -3 (3M + 5S!)
static __device__ __forceinline__ void sm2_dbl(Jac& R, const Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { jac_set_inf(R); return; }
    U256 delta, gamma, beta, alpha, t1, t2, X3, Y3, Z3;
    fp_sqr(delta, P.Z);                     // 1S: Z^2
    fp_sqr(gamma, P.Y);                     // 2S: Y^2
    fp_mul(beta, P.X, gamma);               // 1M: X*Y^2
    fp_sub(t1, P.X, delta);
    fp_add(t2, P.X, delta);
    fp_mul(alpha, t1, t2);                  // 2M: (X - Z^2)*(X + Z^2)
    fp_tpl(alpha, alpha);                   // 3*(X^2 - Z^4)
    fp_sqr(X3, alpha);                      // 3S: alpha^2
    fp_mul4(t1, beta);                      // 4*beta (1-step Solinas!)
    fp_dbl(t2, t1);                         // 8*beta
    fp_sub(X3, X3, t2);                     // X3 = alpha^2 - 8*beta
    fp_add(t2, P.Y, P.Z);
    fp_sqr(Z3, t2);                         // 4S: (Y + Z)^2
    fp_sub(Z3, Z3, gamma);
    fp_sub(Z3, Z3, delta);                  // Z3 = 2*Y*Z
    fp_sub(t1, t1, X3);
    fp_mul(Y3, alpha, t1);                  // 3M: alpha*(4*beta - X3)
    fp_sqr(t2, gamma);                      // 5S: Y^4
    fp_mul8(t2, t2);                        // 8*Y^4 (1-step Solinas!)
    fp_sub(Y3, Y3, t2);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}

static __device__ __forceinline__ void sm2_dbl_5x(Jac& P) {
    if (P.inf) return;
    #pragma unroll 1
    for (int d = 0; d < 5; ++d) sm2_dbl(P, P);
}

// v8.0 Scaled-Y Jacobian (W = 2*Y) for SM2 a = -3: saves fp_mul4, fp_mul8, 2 fp_dbl, 1 R64/dbl, AND replaces Z3 fp_mul with fp_sqr+fp_half!
static __device__ __forceinline__ void sm2_dbl_w_nz(Jac& R, const Jac& P) {
    U256 delta, gamma, beta, alpha, alpha2, t1, t2, X3, W3, Z3;
    fp_sqr(delta, P.Z);                     // Z^2
    fp_sqr(gamma, P.Y);                     // W^2 = 4*Y^2
    fp_mul(beta, P.X, gamma);               // 4*X*Y^2 (0 mul4!)
    fp_sub(t1, P.X, delta);
    fp_add(t2, P.X, delta);
    fp_mul(alpha, t1, t2);
    fp_tpl(alpha, alpha);                   // 3*(X^2 - Z^4)
    fp_sqr(X3, alpha);
    fp_dbl(t2, beta);
    fp_sub(X3, X3, t2);                     // alpha^2 - 8*X*Y^2
    fp_add(t1, P.Y, P.Z);
    fp_sqr(Z3, t1);                         // (W+Z)^2 = 4*Y^2 + 4*Y*Z + Z^2 (36 IMAD vs 64!)
    fp_sub(Z3, Z3, gamma);
    fp_sub(Z3, Z3, delta);
    fp_half(Z3, Z3);                        // Z3 = 2*Y*Z!
    fp_sub(t1, beta, X3);
    fp_dbl(alpha2, alpha);
    fp_mul_sub_sqr_r64_lazy(W3, alpha2, t1, gamma); // W3 = 2*alpha*(beta-X3) - gamma^2 in ONE R64!
    R.X = X3; R.Y = W3; R.Z = Z3; R.inf = false;
}
static __device__ __forceinline__ void sm2_dbl_w(Jac& R, const Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { jac_set_inf(R); return; }
    sm2_dbl_w_nz(R, P);
}
static __device__ __forceinline__ void sm2_dbl_w_5x(Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { jac_set_inf(P); return; }
    #pragma unroll 1
    for (int d = 0; d < 5; ++d) sm2_dbl_w_nz(P, P);
}
static __device__ __forceinline__ void sm2_add_mixed_w(Jac& R, const Jac& P, const Affine& Qw) {
    if (P.inf) { jac_from_aff(R, Qw); return; }
    U256 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, W3, Z3, t;
    fp_sqr(Z1Z1, P.Z);
    fp_mul(U2, Qw.x, Z1Z1);
    fp_mul(t, P.Z, Z1Z1);
    fp_mul(S2, Qw.y, t);                    // 2*y2*Z1^3
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.Y);                     // 2*(y2*Z1^3 - Y1) (0 dbl!)
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { sm2_dbl_w(R, P); return; }
        jac_set_inf(R); return;
    }
    fp_sqr(HH, H);
    fp_mul4(I, HH);
    fp_mul(J, H, I);
    fp_add(t, P.Z, H);
    fp_sqr(Z3, t);
    fp_sub(Z3, Z3, Z1Z1);
    fp_sub(Z3, Z3, HH);                     // kills Z1Z1, H, HH (-24 regs) before lazy mul-sub!
    fp_mul(V, P.X, I);
    fp_sqr(X3, r);
    fp_sub(X3, X3, J);
    fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_sub(t, V, X3);
    fp_mul_sub_r64_lazy_x2(W3, r, t, P.Y, J); // r*(V-X3) - W1*J in ONE ILP=2 R64!
    fp_dbl(W3, W3);                         // W3 = 2*Y3!
    R.X = X3; R.Y = W3; R.Z = Z3; R.inf = false;
}

// Jacobian Mixed Addition (7M + 4S, v8.0 Lazy R64 Y3!)
static __device__ __forceinline__ void sm2_add_mixed(Jac& R, const Jac& P, const Affine& Q) {
    if (P.inf) { jac_from_aff(R, Q); return; }
    U256 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp_sqr(Z1Z1, P.Z);                      // 1S
    fp_mul(U2, Q.x, Z1Z1);                  // 1M
    fp_mul(t, P.Z, Z1Z1);                   // 2M
    fp_mul(S2, Q.y, t);                     // 3M
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.Y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { sm2_dbl(R, P); return; }
        jac_set_inf(R); return;
    }
    fp_dbl(r, r);
    fp_sqr(HH, H);                          // 2S
    fp_mul4(I, HH);                         // 4*HH (1-step Solinas!)
    fp_mul(J, H, I);                        // 4M
    fp_mul(V, P.X, I);                      // 5M
    fp_sqr(X3, r);                          // 3S
    fp_sub(X3, X3, J);
    fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_sub(t, V, X3);
    U256 y2; fp_dbl(y2, P.Y);
    fp_mul_sub_r64_lazy(Y3, r, t, y2, J);   // 6M+7M in ONE R64!
    fp_add(t, P.Z, H);
    fp_sqr(Z3, t);                          // 4S
    fp_sub(Z3, Z3, Z1Z1);
    fp_sub(Z3, Z3, HH);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}

static __device__ __forceinline__ Affine ldg_aff(const Affine* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    Affine r;
    uint4 a = __ldg(q + 0), b = __ldg(q + 1), c = __ldg(q + 2), d = __ldg(q + 3);
    r.x.v[0]=a.x; r.x.v[1]=a.y; r.x.v[2]=a.z; r.x.v[3]=a.w;
    r.x.v[4]=b.x; r.x.v[5]=b.y; r.x.v[6]=b.z; r.x.v[7]=b.w;
    r.y.v[0]=c.x; r.y.v[1]=c.y; r.y.v[2]=c.z; r.y.v[3]=c.w;
    r.y.v[4]=d.x; r.y.v[5]=d.y; r.y.v[6]=d.z; r.y.v[7]=d.w;
    return r;
}

static __device__ __forceinline__ Affine ldcs_aff(const Affine* p) {
    Affine r;
#if !defined(__MACACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];\n\t"
                 : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3) : "l"(p));
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4+32];\n\t"
                 : "=l"(b0), "=l"(b1), "=l"(b2), "=l"(b3) : "l"(p));
    r.x.v[0]=(uint32_t)a0; r.x.v[1]=(uint32_t)(a0>>32); r.x.v[2]=(uint32_t)a1; r.x.v[3]=(uint32_t)(a1>>32);
    r.x.v[4]=(uint32_t)a2; r.x.v[5]=(uint32_t)(a2>>32); r.x.v[6]=(uint32_t)a3; r.x.v[7]=(uint32_t)(a3>>32);
    r.y.v[0]=(uint32_t)b0; r.y.v[1]=(uint32_t)(b0>>32); r.y.v[2]=(uint32_t)b1; r.y.v[3]=(uint32_t)(b1>>32);
    r.y.v[4]=(uint32_t)b2; r.y.v[5]=(uint32_t)(b2>>32); r.y.v[6]=(uint32_t)b3; r.y.v[7]=(uint32_t)(b3>>32);
#else
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4 a = __ldcs(q + 0), b = __ldcs(q + 1), c = __ldcs(q + 2), d = __ldcs(q + 3);
    r.x.v[0]=a.x; r.x.v[1]=a.y; r.x.v[2]=a.z; r.x.v[3]=a.w;
    r.x.v[4]=b.x; r.x.v[5]=b.y; r.x.v[6]=b.z; r.x.v[7]=b.w;
    r.y.v[0]=c.x; r.y.v[1]=c.y; r.y.v[2]=c.z; r.y.v[3]=c.w;
    r.y.v[4]=d.x; r.y.v[5]=d.y; r.y.v[6]=d.z; r.y.v[7]=d.w;
#endif
    return r;
}

// v8.0 XYZZ Affine+Affine First Addition (ONLY 4M + 2S + 1 Lazy R64 -> saves 4 full fp_muls!)
static __device__ __forceinline__ void xyzz_add_aff_aff(XYZZ& R, const Affine& P, const Affine& Q) {
    U256 H, r, PP, PPP, Q1, X3, Y3, t;
    fp_sub(H, Q.x, P.x);
    fp_sub(r, Q.y, P.y);
    fp_sqr(PP, H);                          // 1S
    fp_mul(PPP, H, PP);                     // 1M
    fp_mul(Q1, P.x, PP);                    // 2M
    fp_sqr(X3, r);                          // 2S
    fp_sub(X3, X3, PPP);
    fp_dbl(t, Q1); fp_sub(X3, X3, t);
    fp_sub(t, Q1, X3);
    fp_mul_sub_r64_lazy(Y3, r, t, P.y, PPP);// 3M+4M in ONE R64!
    R.X = X3; R.Y = Y3; R.ZZ = PP; R.ZZZ = PPP; R.inf = false;
}

// XYZZ Mixed Addition for strictly disjoint fixed-base windows (v8.0 Lazy R64 Y3!)
template<bool X2 = false>
static __device__ __forceinline__ void xyzz_add_mixed_disjoint(XYZZ& R, const XYZZ& P, const Affine& Q) {
    if (P.inf) { xyzz_from_aff(R, Q); return; }
    U256 U2, S2, H, r, PP, PPP, Q1, X3, Y3, ZZ3, ZZZ3, t;
    fp_mul(U2, Q.x, P.ZZ);                  // 1M
    fp_mul(S2, Q.y, P.ZZZ);                 // 2M
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.Y);
    fp_sqr(PP, H);                          // 1S
    fp_mul(PPP, H, PP);                     // 3M
    fp_mul(Q1, P.X, PP);                    // 4M
    fp_sqr(X3, r);                          // 2S
    fp_sub(X3, X3, PPP);
    fp_dbl(t, Q1); fp_sub(X3, X3, t);
    fp_sub(t, Q1, X3);
    if constexpr (X2) fp_mul_sub_r64_lazy_x2(Y3, r, t, P.Y, PPP);
    else              fp_mul_sub_r64_lazy(Y3, r, t, P.Y, PPP);// 5M+6M in ONE R64!
    fp_mul(ZZ3, P.ZZ, PP);                  // 7M
    fp_mul(ZZZ3, P.ZZZ, PPP);               // 8M
    R.X = X3; R.Y = Y3; R.ZZ = ZZ3; R.ZZZ = ZZZ3; R.inf = false;
}

// XYZZ x-only Final Mixed Addition (ONLY 5M + 2S — skips Y3 & ZZZ3 for SM2 Sign!)
static __device__ __forceinline__ void xyzz_add_mixed_xonly(U256& X3, U256& ZZ3, const XYZZ& P, const Affine& Q) {
    if (P.inf) { X3 = Q.x; fp_set_one(ZZ3); return; }
    U256 U2, S2, H, r, PP, PPP, Q1, t;
    fp_mul(U2, Q.x, P.ZZ);                  // 1M
    fp_mul(S2, Q.y, P.ZZZ);                 // 2M
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.Y);
    fp_sqr(PP, H);                          // 1S
    fp_mul(PPP, H, PP);                     // 3M
    fp_mul(Q1, P.X, PP);                    // 4M
    fp_sqr(X3, r);                          // 2S
    fp_sub(X3, X3, PPP);
    fp_dbl(t, Q1); fp_sub(X3, X3, t);
    fp_mul(ZZ3, P.ZZ, PP);                  // 5M
}

// ============================================================================
// Fast Constant-Time Mod-N Divsteps2 (Wuille-Maxwell zeta=-1, centered md_s)
//   - Proven <= 590 steps (< 600 = 20*30) for ALL 256-bit inputs!
//   - Centered md_s in [-2^29, 2^29-1] guarantees max |cd| < 0.5 * 2^63 (ZERO int64 overflow!)
//   - Returns a^-1 * R^2 mod SM2_N (0 if a == 0)
// ============================================================================
static __device__ __constant__ uint32_t DC_SM2_N_R1[8] = {
    0xC62ABEDDu, 0xAC440BF6u, 0xDE39FAD4u, 0x8DFC2094u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u
};
static __device__ __constant__ uint32_t DC_SM2_N_R2[8] = {
    0x7C114F20u, 0x901192AFu, 0xDE6FA2FAu, 0x3464504Au,
    0x3AFFE0D4u, 0x620FC84Cu, 0xA22B3D3Bu, 0x1EB5E412u
};
static __device__ __constant__ uint32_t DC_SM2_B_M[8] = {
    0x2BC0DD42u, 0x90D23063u, 0xE9B537ABu, 0x71CF379Au,
    0x5EA51C3Cu, 0x52798150u, 0xBA20E2C8u, 0x240FE188u
};
static __device__ __constant__ uint32_t DC_SM2_NM2[8] = {
    0x39D54121u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};

static __device__ __forceinline__ void sm2_update_de_30_n(
    S288& d, S288& e, int32_t u, int32_t v, int32_t q, int32_t r)
{
    uint32_t t0d = (uint32_t)((int64_t)u * (uint64_t)d.v[0] + (int64_t)v * (uint64_t)e.v[0]);
    uint32_t t0e = (uint32_t)((int64_t)q * (uint64_t)d.v[0] + (int64_t)r * (uint64_t)e.v[0]);
    int64_t md = (int64_t)((int32_t)((t0d * SM2_N_INV32) << 2) >> 2); // centered in [-2^29, 2^29 - 1]
    int64_t me = (int64_t)((int32_t)((t0e * SM2_N_INV32) << 2) >> 2);
    int64_t cd = 0, ce = 0;
    uint32_t nd[9], ne[9];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int64_t di = (int64_t)(uint64_t)d.v[i], ei = (int64_t)(uint64_t)e.v[i];
        int64_t ni = (int64_t)(uint64_t)DC_SM2_N[i];
        cd += (int64_t)u * di + (int64_t)v * ei + md * ni;
        ce += (int64_t)q * di + (int64_t)r * ei + me * ni;
        nd[i] = (uint32_t)cd; cd >>= 32;
        ne[i] = (uint32_t)ce; ce >>= 32;
    }
    {
        int64_t d8 = (int64_t)(int32_t)d.v[8], e8 = (int64_t)(int32_t)e.v[8];
        cd += (int64_t)u * d8 + (int64_t)v * e8;
        ce += (int64_t)q * d8 + (int64_t)r * e8;
        nd[8] = (uint32_t)cd; cd >>= 32;
        ne[8] = (uint32_t)ce; ce >>= 32;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d.v[i] = __funnelshift_r(nd[i], nd[i + 1], 30);
        e.v[i] = __funnelshift_r(ne[i], ne[i + 1], 30);
    }
    d.v[8] = __funnelshift_r(nd[8], (uint32_t)cd, 30);
    e.v[8] = __funnelshift_r(ne[8], (uint32_t)ce, 30);
    // Branchless single-step clamp mapping [-1.5*N, 1.5*N) strictly into [-N, N):
    //   x < 0 -> x + N; x >= 0 -> x - N
    auto clamp_n = [](S288& x) {
        uint32_t s = ~((uint32_t)((int32_t)x.v[8] >> 31)); // 0 if x < 0 (+N), 0xFFFFFFFF if x >= 0 (-N)
#if defined(__MACACC__)
        uint64_t c = (s & 1u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c += (uint64_t)x.v[i] + (uint64_t)(DC_SM2_N[i] ^ s);
            x.v[i] = (uint32_t)c;
            c >>= 32;
        }
        x.v[8] = (uint32_t)(c + (uint64_t)x.v[8] + (uint64_t)s);
#else
        asm volatile(
            "{\n\t"
            ".reg .u32 _t;\n\t"
            "add.cc.u32  _t, %17, 0xFFFFFFFF;\n\t"
            "addc.cc.u32 %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
            "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
            "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
            "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
            "addc.u32    %8, %8, %17;\n\t"
            "}\n\t"
            : "+r"(x.v[0]),"+r"(x.v[1]),"+r"(x.v[2]),"+r"(x.v[3]),
              "+r"(x.v[4]),"+r"(x.v[5]),"+r"(x.v[6]),"+r"(x.v[7]),"+r"(x.v[8])
            : "r"(DC_SM2_N[0]^s),"r"(DC_SM2_N[1]^s),"r"(DC_SM2_N[2]^s),"r"(DC_SM2_N[3]^s),
              "r"(DC_SM2_N[4]^s),"r"(DC_SM2_N[5]^s),"r"(DC_SM2_N[6]^s),"r"(DC_SM2_N[7]^s),"r"(s)
        );
#endif
    };
    clamp_n(d); clamp_n(e);
}

// Constant-time mod-N inversion returning a^{-1} * R^2 mod SM2_N (for normal-domain a)
static __device__ __noinline__ void fn_inv_divsteps2(U256& out, const U256& a) {
    S288 f, g, d, e;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { f.v[i]=DC_SM2_N[i]; g.v[i]=a.v[i]; d.v[i]=0u; e.v[i]=DC_SM2_N_R2[i]; }
    f.v[8]=0u; g.v[8]=0u; d.v[8]=0u; e.v[8]=0u;
    int32_t zeta = -1;
    #pragma unroll 1
    for (int round = 0; round < 20; ++round) {
        uint32_t f0 = f.v[0], g0 = g.v[0];
        int32_t u = 1, v = 0, q = 0, r = 1;
        #pragma unroll
        for (int step = 0; step < 30; ++step) {
            int32_t swap = (zeta >> 31) & (-(int32_t)(g0 & 1u));
            int32_t nf0 = (int32_t)((f0 & ~(uint32_t)swap) | (g0 & (uint32_t)swap));
            int32_t ng0 = (int32_t)((g0 & ~(uint32_t)swap) | ((0u - f0) & (uint32_t)swap));
            int32_t nu  = (u  & ~swap) | (q  & swap);
            int32_t nv  = (v  & ~swap) | (r  & swap);
            int32_t nq  = (q  & ~swap) | ((int32_t)(0u - (uint32_t)u) & swap);
            int32_t nr  = (r  & ~swap) | ((int32_t)(0u - (uint32_t)v) & swap);
            zeta = (zeta ^ swap) - 1;
            int32_t addm = -(int32_t)(ng0 & 1);
            g0 = (uint32_t)(((uint32_t)ng0 + ((uint32_t)nf0 & (uint32_t)addm)) >> 1);
            f0 = (uint32_t)nf0;
            u = (int32_t)((uint32_t)nu << 1);
            v = (int32_t)((uint32_t)nv << 1);
            q = (int32_t)((uint32_t)nq + ((uint32_t)nu & (uint32_t)addm));
            r = (int32_t)((uint32_t)nr + ((uint32_t)nv & (uint32_t)addm));
        }
        sm2_update_fg_30(f, g, u, v, q, r);
        sm2_update_de_30_n(d, e, u, v, q, r);
    }
    uint32_t dneg = (uint32_t)((int32_t)d.v[8] >> 31);
    U256 res;
#if defined(__MACACC__)
    {
        uint64_t c = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c += (uint64_t)d.v[i] + (uint64_t)(DC_SM2_N[i] & dneg);
            res.v[i] = (uint32_t)c;
            c >>= 32;
        }
    }
#else
    asm volatile(
        "add.cc.u32  %0, %8,  %16;\n\t" "addc.cc.u32 %1, %9,  %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t" "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t" "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t" "addc.u32    %7, %15, %23;\n\t"
        : "=r"(res.v[0]),"=r"(res.v[1]),"=r"(res.v[2]),"=r"(res.v[3]),
          "=r"(res.v[4]),"=r"(res.v[5]),"=r"(res.v[6]),"=r"(res.v[7])
        : "r"(d.v[0]),"r"(d.v[1]),"r"(d.v[2]),"r"(d.v[3]),
          "r"(d.v[4]),"r"(d.v[5]),"r"(d.v[6]),"r"(d.v[7]),
          "r"(DC_SM2_N[0]&dneg),"r"(DC_SM2_N[1]&dneg),"r"(DC_SM2_N[2]&dneg),"r"(DC_SM2_N[3]&dneg),
          "r"(DC_SM2_N[4]&dneg),"r"(DC_SM2_N[5]&dneg),"r"(DC_SM2_N[6]&dneg),"r"(DC_SM2_N[7]&dneg)
    );
#endif
    if ((int32_t)f.v[8] < 0) {
        U256 zero = {{0,0,0,0,0,0,0,0}};
        fn_sub(res, zero, res);
    }
    out = res;
}

// Fast 8-bit Lim-Lee Comb Fixed-Base Multiplication [k]G in Scaled-Y (W = 2*Y) Jacobian coords!
// Uses compile-time 15.94 KiB DC_SM2_G_COMB[255] table (0 MB VRAM, 0 ms build, 31 dbls + <=32 adds!).
static __device__ __noinline__ void sm2_comb_mul_g_w(Jac& R, const U256& k) {
    jac_set_inf(R);
    #pragma unroll 1
    for (int bit = 31; bit >= 0; --bit) {
        if (!R.inf) sm2_dbl_w(R, R);
        uint32_t m = ((k.v[0] >> bit) & 1u)
                   | (((k.v[1] >> bit) & 1u) << 1)
                   | (((k.v[2] >> bit) & 1u) << 2)
                   | (((k.v[3] >> bit) & 1u) << 3)
                   | (((k.v[4] >> bit) & 1u) << 4)
                   | (((k.v[5] >> bit) & 1u) << 5)
                   | (((k.v[6] >> bit) & 1u) << 6)
                   | (((k.v[7] >> bit) & 1u) << 7);
        if (m != 0u) {
            Affine Qw;
            const uint32_t* row = DC_SM2_G_COMB[m - 1u];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { Qw.x.v[i] = row[i]; Qw.y.v[i] = row[8 + i]; }
            sm2_add_mixed_w(R, R, Qw);
        }
    }
}

// Zero-inversion Scaled-Y (W=2Y) Jacobian + Jacobian x-only addition (for public SM2 verify API!)
static __device__ __forceinline__ void sm2_add_jac_w_xonly(U256& X3, U256& Z3, bool& inf, const Jac& P, const Jac& Q) {
    if (P.inf) { X3 = Q.X; Z3 = Q.Z; inf = Q.inf; return; }
    if (Q.inf) { X3 = P.X; Z3 = P.Z; inf = P.inf; return; }
    U256 Z1Z1, Z2Z2, U1, U2, S1_2, S2_2, H, r, HH, I, J, V, t;
    fp_sqr(Z1Z1, P.Z);
    fp_sqr(Z2Z2, Q.Z);
    fp_mul(U1, P.X, Z2Z2);
    fp_mul(U2, Q.X, Z1Z1);
    fp_mul(t, Q.Z, Z2Z2); fp_mul(S1_2, P.Y, t); // 2*Y1*Z2^3
    fp_mul(t, P.Z, Z1Z1); fp_mul(S2_2, Q.Y, t); // 2*Y2*Z1^3
    fp_sub(H, U2, U1);
    fp_sub(r, S2_2, S1_2);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) {
            Jac D; sm2_dbl_w(D, P);
            X3 = D.X; Z3 = D.Z; inf = D.inf;
            return;
        }
        u256_zero(X3); u256_zero(Z3); inf = true; return;
    }
    fp_sqr(HH, H);
    fp_mul4(I, HH);
    fp_mul(J, H, I);
    fp_mul(V, U1, I);
    fp_sqr(X3, r); fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_add(t, P.Z, Q.Z); fp_sqr(Z3, t); fp_sub(Z3, Z3, Z1Z1); fp_sub(Z3, Z3, Z2Z2);
    fp_mul(Z3, Z3, H);
    inf = false;
}

// Bit extraction helper for windowed scalar multiplication
static __device__ __forceinline__ uint32_t get_bits(const U256& k, int bit_pos, int width) {
    if (bit_pos >= 256) return 0u;
    int w = bit_pos >> 5, o = bit_pos & 31;
    uint32_t lo = k.v[w] >> o;
    uint32_t hi = (o + width > 32 && w + 1 < 8) ? (k.v[w + 1] << (32 - o)) : 0u;
    return (lo | hi) & ((1u << width) - 1u);
}

// Single-thread w=5 Unknown PMul (shared by production verify API and benchmark reference checks)
static __device__ void sm2_unknown_mul_jac(Jac& acc, const Affine& P, const U256& k) {
    Affine T[16];
    U256 Z[15], pref[15], one; fp_set_one(one);
    T[0] = P;
    Jac cur; jac_from_aff(cur, P);
    sm2_dbl(cur, cur);
    #pragma unroll 1
    for (int i = 0; i < 15; ++i) {
        T[i + 1].x = cur.X; T[i + 1].y = cur.Y;
        U256 zv = u256_is_zero(cur.Z) ? one : cur.Z;
        Z[i] = zv;
        if (i == 0) pref[0] = zv; else fp_mul(pref[i], pref[i - 1], zv);
        if (i < 14) sm2_add_mixed(cur, cur, P);
    }
    U256 inv; fp_inv(inv, pref[14]);
    #pragma unroll 1
    for (int i = 14; i >= 0; --i) {
        U256 zi, z2, z3;
        if (i > 0) { fp_mul(zi, inv, pref[i - 1]); fp_mul(inv, inv, Z[i]); }
        else zi = inv;
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(T[i + 1].x, T[i + 1].x, z2);
        fp_mul(T[i + 1].y, T[i + 1].y, z3);
    }
    int8_t digits[52]; int carry = 0;
    #pragma unroll
    for (int i = 0; i < 51; ++i) {
        int val = (int)get_bits(k, i * 5, 5) + carry; carry = 0;
        if (val > 16) { val -= 32; carry = 1; }
        digits[i] = (int8_t)val;
    }
    digits[51] = (int8_t)((int)((k.v[7] >> 31) & 1u) + carry);
    if (digits[51] > 0) jac_from_aff(acc, T[digits[51] - 1]);
    else jac_set_inf(acc);
    #pragma unroll 1
    for (int i = 50; i >= 0; --i) {
        sm2_dbl_5x(acc);
        int d = digits[i];
        if (d != 0) {
            bool neg = (d < 0);
            int idx = neg ? -d : d;
            Affine pt = T[idx - 1];
            if (neg) fp_neg(pt.y, pt.y);
            sm2_add_mixed(acc, acc, pt);
        }
    }
}

} // namespace sm2
} // namespace guomi
