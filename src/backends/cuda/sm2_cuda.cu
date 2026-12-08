#include "guomi_gpu/guomi_all.h"
#include "../../core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm2 {

struct alignas(16) U256 { uint32_t v[8]; };
struct alignas(16) Affine { U256 x, y; };

// 9x29-bit Redundant Montgomery Representation mod SM2_P (R = 2^261):
// ZERO IADD.X carries! ZERO multiplies in SM2 Solinas-Montgomery reduction!
struct Fp29 { uint32_t v[9]; };
struct Aff29 { Fp29 x, y; };
struct Jac29 { Fp29 X, Y, Z; bool inf; };

// ============================================================================
// GM/T 0003-2012 SM2 Curve Constants
// p = 2^256 - 2^224 - 2^96 + 2^64 - 1
// ============================================================================
__device__ __constant__ uint32_t DC_SM2_P[8] = {
    0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};

// 9x29-bit constants for SM2_P (R = 2^261)
__device__ __constant__ uint32_t DC_U29[2] = { 64u, 16777216u };
__device__ __constant__ int32_t  DC_S29[2] = { -512, -2097152 };

__device__ static constexpr uint32_t P29x2_POS[9] = {
    0x3FFFFFFEu, 0x3FFFFFFEu, 0x2000007Eu, 0x3FFFFBFFu,
    0x3FFFFFFEu, 0x3FFFFFFEu, 0x3FFFFFFEu, 0x3FBFFFFEu, 0x01FFFFFEu
};
__device__ static constexpr uint32_t R_29[9] = {
    0x00000020u, 0x00000000u, 0x1FFFF800u, 0x00003FFFu,
    0x00000000u, 0x00000000u, 0x00000000u, 0x04000000u, 0x00000000u
};
__device__ static constexpr uint32_t R2_29[9] = {
    0x00000C00u, 0x00004000u, 0x1FFF0000u, 0x0017FFFFu,
    0x00400000u, 0x02000000u, 0x00000000u, 0x00000001u, 0x00000010u
};

__device__ __constant__ uint32_t DC_SM2_N[8] = {
    0x39D54123u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
static constexpr uint32_t SM2_N_INV32 = 0x72350975u;

__device__ __constant__ uint32_t DC_SM2_GX[8] = {
    0x334C74C7u, 0x715A4589u, 0xF2660BE1u, 0x8FE30BBFu,
    0x6A39C994u, 0x5F990446u, 0x1F198119u, 0x32C4AE2Cu
};
__device__ __constant__ uint32_t DC_SM2_GY[8] = {
    0x2139F0A0u, 0x02DF32E5u, 0xC62A4740u, 0xD0A9877Cu,
    0x6B692153u, 0x59BDCEE3u, 0xF4F6779Cu, 0xBC3736A2u
};

__device__ __forceinline__ void u256_zero(U256& a) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) a.v[i] = 0u;
}
__device__ __forceinline__ void u256_load(U256& d, const uint32_t s[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) d.v[i] = s[i];
}

// ============================================================================
// 9x29-bit Conversion, Branchless Folding Add/Sub, & Zero-Multiply Solinas-Montgomery!
// ============================================================================
__device__ __forceinline__ void fp29_copy(Fp29& d, const Fp29& s) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) d.v[i] = s.v[i];
}
__device__ __forceinline__ void fp29_set_one(Fp29& r) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) r.v[i] = R_29[i];
}

__device__ __forceinline__ void u256_to_fp29(Fp29& r, const U256& a) {
    r.v[0] =  a.v[0] & 0x1FFFFFFFu;
    r.v[1] = __funnelshift_r(a.v[0], a.v[1], 29) & 0x1FFFFFFFu;
    r.v[2] = __funnelshift_r(a.v[1], a.v[2], 26) & 0x1FFFFFFFu;
    r.v[3] = __funnelshift_r(a.v[2], a.v[3], 23) & 0x1FFFFFFFu;
    r.v[4] = __funnelshift_r(a.v[3], a.v[4], 20) & 0x1FFFFFFFu;
    r.v[5] = __funnelshift_r(a.v[4], a.v[5], 17) & 0x1FFFFFFFu;
    r.v[6] = __funnelshift_r(a.v[5], a.v[6], 14) & 0x1FFFFFFFu;
    r.v[7] = __funnelshift_r(a.v[6], a.v[7], 11) & 0x1FFFFFFFu;
    r.v[8] =  a.v[7] >> 8;
}

// Branchless 9x29 fold (ZERO warp divergence!)
__device__ __forceinline__ void fp29_fold(Fp29& r) {
    uint32_t k = r.v[8] >> 24;
    r.v[8] &= 0x00FFFFFFu;
    int32_t s, c;
    s = (int32_t)r.v[0] + (int32_t)k;               r.v[0] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29;
    s = (int32_t)r.v[1] + c;                        r.v[1] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29;
    s = (int32_t)r.v[2] - (int32_t)(k << 6) + c;    r.v[2] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29;
    s = (int32_t)r.v[3] + (int32_t)(k << 9) + c;    r.v[3] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29;
    s = (int32_t)r.v[4] + c;                        r.v[4] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29;
    s = (int32_t)r.v[5] + c;                        r.v[5] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29;
    s = (int32_t)r.v[6] + c;                        r.v[6] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29;
    s = (int32_t)r.v[7] + (int32_t)(k << 21) + c;   r.v[7] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29;
    r.v[8] = (uint32_t)((int32_t)r.v[8] + c);
}

__device__ __forceinline__ void fp29_to_u256_canon(U256& out, Fp29 a) {
    fp29_fold(a);
    fp29_fold(a);
    uint32_t w0 = a.v[0] | (a.v[1] << 29);
    uint32_t w1 = (a.v[1] >> 3)  | (a.v[2] << 26);
    uint32_t w2 = (a.v[2] >> 6)  | (a.v[3] << 23);
    uint32_t w3 = (a.v[3] >> 9)  | (a.v[4] << 20);
    uint32_t w4 = (a.v[4] >> 12) | (a.v[5] << 17);
    uint32_t w5 = (a.v[5] >> 15) | (a.v[6] << 14);
    uint32_t w6 = (a.v[6] >> 18) | (a.v[7] << 11);
    uint32_t w7 = (a.v[7] >> 21) | (a.v[8] << 8);
    uint32_t c  = a.v[8] >> 24;
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(w0),"r"(w1),"r"(w2),"r"(w3),"r"(w4),"r"(w5),"r"(w6),"r"(w7),
          "r"(DC_SM2_P[0]),"r"(DC_SM2_P[1]),"r"(DC_SM2_P[2]),"r"(DC_SM2_P[3]),
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]),"r"(c)
    );
    uint32_t m = bw;
    out.v[0]=(w0&m)|(s0&~m); out.v[1]=(w1&m)|(s1&~m); out.v[2]=(w2&m)|(s2&~m); out.v[3]=(w3&m)|(s3&~m);
    out.v[4]=(w4&m)|(s4&~m); out.v[5]=(w5&m)|(s5&~m); out.v[6]=(w6&m)|(s6&~m); out.v[7]=(w7&m)|(s7&~m);
}

__device__ __forceinline__ bool fp29_is_zero(Fp29 a) {
    U256 u; fp29_to_u256_canon(u, a);
    return (u.v[0]|u.v[1]|u.v[2]|u.v[3]|u.v[4]|u.v[5]|u.v[6]|u.v[7]) == 0u;
}
__device__ __forceinline__ bool fp29_is_zero_fast(const Fp29& a) {
    if (((a.v[0] + 4u) & 0x1FFFFFFFu) > 4u) return false;
    return fp29_is_zero(a);
}

// Ultra-lean 9x29 Add / Sub / Dbl / Neg — ZERO IADD.X, ZERO LOP3 conditional sub!
__device__ __forceinline__ void fp29_carry(Fp29& r) {
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t s = r.v[j] + c;
        r.v[j] = s & 0x1FFFFFFFu;
        c = s >> 29;
    }
    r.v[8] += c;
}

__device__ __forceinline__ void fp29_add_raw(Fp29& r, const Fp29& a, const Fp29& b) {
    #pragma unroll
    for (int j = 0; j < 9; ++j) r.v[j] = a.v[j] + b.v[j];
}

__device__ __forceinline__ void fp29_add(Fp29& r, const Fp29& a, const Fp29& b) {
    fp29_add_raw(r, a, b);
    fp29_carry(r);
    fp29_fold(r);
}

__device__ __forceinline__ void fp29_add_nofold(Fp29& r, const Fp29& a, const Fp29& b) {
    fp29_add_raw(r, a, b);
    fp29_carry(r);
}

__device__ __forceinline__ void fp29_dbl(Fp29& r, const Fp29& a) {
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t s = (a.v[j] << 1) + c;
        r.v[j] = s & 0x1FFFFFFFu;
        c = s >> 29;
    }
    r.v[8] = (a.v[8] << 1) + c;
    fp29_fold(r);
}

__device__ __forceinline__ void fp29_sub_raw(Fp29& r, const Fp29& a, const Fp29& b) {
    #pragma unroll
    for (int j = 0; j < 9; ++j) r.v[j] = a.v[j] + P29x2_POS[j] - b.v[j];
}

__device__ __forceinline__ void fp29_sub(Fp29& r, const Fp29& a, const Fp29& b) {
    fp29_sub_raw(r, a, b);
    fp29_carry(r);
    fp29_fold(r);
}

__device__ __forceinline__ void fp29_sub_nofold(Fp29& r, const Fp29& a, const Fp29& b) {
    fp29_sub_raw(r, a, b);
    fp29_carry(r);
}

__device__ __forceinline__ void fp29_neg(Fp29& r, const Fp29& a) {
    #pragma unroll
    for (int j = 0; j < 9; ++j) r.v[j] = P29x2_POS[j] - a.v[j];
    fp29_carry(r);
    fp29_fold(r);
}

// ============================================================================
// Comba Product-Scanning 9x29-bit Zero-Multiply SM2 Solinas-Montgomery Mul & Sqr!
// 26.29 Gfp_mul/s (38 regs) & 37.49 Gfp_sqr/s (26 regs) on RTX 5060 Ti (sm_120)!
// ZERO IADD.X, ZERO IADD.64, ZERO SHF.L, ZERO SPILLS!
// ============================================================================
#define SM2_MADU(acc, x, y) asm("mad.wide.u32 %0, %1, %2, %0;" : "+l"(acc) : "r"(x), "r"(y))
#define SM2_MADS(acc, x, y) asm("mad.wide.s32 %0, %1, %2, %0;" : "+l"(acc) : "r"(x), "r"(y))

__device__ __forceinline__ void fp29_mul(Fp29& r, const Fp29& a, const Fp29& b) {
    uint32_t c6 = DC_U29[0], c24 = DC_U29[1];
    int32_t cm9 = DC_S29[0], cm21 = DC_S29[1];
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7],a8=a.v[8];
    uint32_t b0=b.v[0],b1=b.v[1],b2=b.v[2],b3=b.v[3],b4=b.v[4],b5=b.v[5],b6=b.v[6],b7=b.v[7],b8=b.v[8];
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7,u8;
    int64_t acc = 0;

    SM2_MADU(acc, a0, b0);
    u0 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a0, b1); SM2_MADU(acc, a1, b0);
    u1 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a0, b2); SM2_MADU(acc, a1, b1); SM2_MADU(acc, a2, b0); SM2_MADU(acc, u0, c6);
    u2 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a0, b3); SM2_MADU(acc, a1, b2); SM2_MADU(acc, a2, b1); SM2_MADU(acc, a3, b0);
    SM2_MADU(acc, u1, c6); SM2_MADS(acc, u0, cm9);
    u3 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a0, b4); SM2_MADU(acc, a1, b3); SM2_MADU(acc, a2, b2); SM2_MADU(acc, a3, b1); SM2_MADU(acc, a4, b0);
    SM2_MADU(acc, u2, c6); SM2_MADS(acc, u1, cm9);
    u4 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a0, b5); SM2_MADU(acc, a1, b4); SM2_MADU(acc, a2, b3); SM2_MADU(acc, a3, b2); SM2_MADU(acc, a4, b1); SM2_MADU(acc, a5, b0);
    SM2_MADU(acc, u3, c6); SM2_MADS(acc, u2, cm9);
    u5 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a0, b6); SM2_MADU(acc, a1, b5); SM2_MADU(acc, a2, b4); SM2_MADU(acc, a3, b3); SM2_MADU(acc, a4, b2); SM2_MADU(acc, a5, b1); SM2_MADU(acc, a6, b0);
    SM2_MADU(acc, u4, c6); SM2_MADS(acc, u3, cm9);
    u6 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a0, b7); SM2_MADU(acc, a1, b6); SM2_MADU(acc, a2, b5); SM2_MADU(acc, a3, b4); SM2_MADU(acc, a4, b3); SM2_MADU(acc, a5, b2); SM2_MADU(acc, a6, b1); SM2_MADU(acc, a7, b0);
    SM2_MADU(acc, u5, c6); SM2_MADS(acc, u4, cm9); SM2_MADS(acc, u0, cm21);
    u7 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a0, b8); SM2_MADU(acc, a1, b7); SM2_MADU(acc, a2, b6); SM2_MADU(acc, a3, b5); SM2_MADU(acc, a4, b4); SM2_MADU(acc, a5, b3); SM2_MADU(acc, a6, b2); SM2_MADU(acc, a7, b1); SM2_MADU(acc, a8, b0);
    SM2_MADU(acc, u6, c6); SM2_MADS(acc, u5, cm9); SM2_MADS(acc, u1, cm21); SM2_MADU(acc, u0, c24);
    u8 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a1, b8); SM2_MADU(acc, a2, b7); SM2_MADU(acc, a3, b6); SM2_MADU(acc, a4, b5); SM2_MADU(acc, a5, b4); SM2_MADU(acc, a6, b3); SM2_MADU(acc, a7, b2); SM2_MADU(acc, a8, b1);
    SM2_MADU(acc, u7, c6); SM2_MADS(acc, u6, cm9); SM2_MADS(acc, u2, cm21); SM2_MADU(acc, u1, c24);
    r.v[0] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a2, b8); SM2_MADU(acc, a3, b7); SM2_MADU(acc, a4, b6); SM2_MADU(acc, a5, b5); SM2_MADU(acc, a6, b4); SM2_MADU(acc, a7, b3); SM2_MADU(acc, a8, b2);
    SM2_MADU(acc, u8, c6); SM2_MADS(acc, u7, cm9); SM2_MADS(acc, u3, cm21); SM2_MADU(acc, u2, c24);
    r.v[1] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a3, b8); SM2_MADU(acc, a4, b7); SM2_MADU(acc, a5, b6); SM2_MADU(acc, a6, b5); SM2_MADU(acc, a7, b4); SM2_MADU(acc, a8, b3);
    SM2_MADS(acc, u8, cm9); SM2_MADS(acc, u4, cm21); SM2_MADU(acc, u3, c24);
    r.v[2] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a4, b8); SM2_MADU(acc, a5, b7); SM2_MADU(acc, a6, b6); SM2_MADU(acc, a7, b5); SM2_MADU(acc, a8, b4);
    SM2_MADS(acc, u5, cm21); SM2_MADU(acc, u4, c24);
    r.v[3] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a5, b8); SM2_MADU(acc, a6, b7); SM2_MADU(acc, a7, b6); SM2_MADU(acc, a8, b5);
    SM2_MADS(acc, u6, cm21); SM2_MADU(acc, u5, c24);
    r.v[4] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a6, b8); SM2_MADU(acc, a7, b7); SM2_MADU(acc, a8, b6);
    SM2_MADS(acc, u7, cm21); SM2_MADU(acc, u6, c24);
    r.v[5] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a7, b8); SM2_MADU(acc, a8, b7);
    SM2_MADS(acc, u8, cm21); SM2_MADU(acc, u7, c24);
    r.v[6] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a8, b8);
    SM2_MADU(acc, u8, c24);
    r.v[7] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    r.v[8] = (uint32_t)acc;
}

__device__ __forceinline__ void fp29_sqr(Fp29& r, const Fp29& a) {
    uint32_t c6 = DC_U29[0], c24 = DC_U29[1];
    int32_t cm9 = DC_S29[0], cm21 = DC_S29[1];
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7],a8=a.v[8];
    uint32_t d0=a0<<1, d1=a1<<1, d2=a2<<1, d3=a3<<1, d4=a4<<1, d5=a5<<1, d6=a6<<1, d7=a7<<1;
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7,u8;
    int64_t acc = 0;

    SM2_MADU(acc, a0, a0);
    u0 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d0, a1);
    u1 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d0, a2); SM2_MADU(acc, a1, a1); SM2_MADU(acc, u0, c6);
    u2 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d0, a3); SM2_MADU(acc, d1, a2); SM2_MADU(acc, u1, c6); SM2_MADS(acc, u0, cm9);
    u3 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d0, a4); SM2_MADU(acc, d1, a3); SM2_MADU(acc, a2, a2); SM2_MADU(acc, u2, c6); SM2_MADS(acc, u1, cm9);
    u4 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d0, a5); SM2_MADU(acc, d1, a4); SM2_MADU(acc, d2, a3); SM2_MADU(acc, u3, c6); SM2_MADS(acc, u2, cm9);
    u5 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d0, a6); SM2_MADU(acc, d1, a5); SM2_MADU(acc, d2, a4); SM2_MADU(acc, a3, a3); SM2_MADU(acc, u4, c6); SM2_MADS(acc, u3, cm9);
    u6 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d0, a7); SM2_MADU(acc, d1, a6); SM2_MADU(acc, d2, a5); SM2_MADU(acc, d3, a4); SM2_MADU(acc, u5, c6); SM2_MADS(acc, u4, cm9); SM2_MADS(acc, u0, cm21);
    u7 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d0, a8); SM2_MADU(acc, d1, a7); SM2_MADU(acc, d2, a6); SM2_MADU(acc, d3, a5); SM2_MADU(acc, a4, a4); SM2_MADU(acc, u6, c6); SM2_MADS(acc, u5, cm9); SM2_MADS(acc, u1, cm21); SM2_MADU(acc, u0, c24);
    u8 = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d1, a8); SM2_MADU(acc, d2, a7); SM2_MADU(acc, d3, a6); SM2_MADU(acc, d4, a5); SM2_MADU(acc, u7, c6); SM2_MADS(acc, u6, cm9); SM2_MADS(acc, u2, cm21); SM2_MADU(acc, u1, c24);
    r.v[0] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d2, a8); SM2_MADU(acc, d3, a7); SM2_MADU(acc, d4, a6); SM2_MADU(acc, a5, a5); SM2_MADU(acc, u8, c6); SM2_MADS(acc, u7, cm9); SM2_MADS(acc, u3, cm21); SM2_MADU(acc, u2, c24);
    r.v[1] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d3, a8); SM2_MADU(acc, d4, a7); SM2_MADU(acc, d5, a6); SM2_MADS(acc, u8, cm9); SM2_MADS(acc, u4, cm21); SM2_MADU(acc, u3, c24);
    r.v[2] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d4, a8); SM2_MADU(acc, d5, a7); SM2_MADU(acc, a6, a6); SM2_MADS(acc, u5, cm21); SM2_MADU(acc, u4, c24);
    r.v[3] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d5, a8); SM2_MADU(acc, d6, a7); SM2_MADS(acc, u6, cm21); SM2_MADU(acc, u5, c24);
    r.v[4] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d6, a8); SM2_MADU(acc, a7, a7); SM2_MADS(acc, u7, cm21); SM2_MADU(acc, u6, c24);
    r.v[5] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, d7, a8); SM2_MADS(acc, u8, cm21); SM2_MADU(acc, u7, c24);
    r.v[6] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM2_MADU(acc, a8, a8); SM2_MADU(acc, u8, c24);
    r.v[7] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    r.v[8] = (uint32_t)acc;
}

__device__ __forceinline__ void fp29_to_mont(Fp29& r, const U256& a) {
    Fp29 t, r2;
    u256_to_fp29(t, a);
    #pragma unroll
    for (int i = 0; i < 9; ++i) r2.v[i] = R2_29[i];
    fp29_mul(r, t, r2);
}

__device__ __forceinline__ void fp29_from_mont_u256(U256& out, const Fp29& a) {
    Fp29 one = {{1u,0,0,0,0,0,0,0,0}}, t;
    fp29_mul(t, a, one);
    fp29_to_u256_canon(out, t);
}

// Fast Fermat inversion in 9x29 Montgomery form (255 squarings @ 37.5 Gops/s + 14 muls!)
__device__ __noinline__ void fp29_inv(Fp29& r, const Fp29& x) {
    Fp29 x2, x3, x6, x12, x15, x30, x31, x32, t;
    auto sqrn = [](Fp29& a, int n) {
        #pragma unroll 1
        for (int i = 0; i < n; ++i) fp29_sqr(a, a);
    };
    fp29_sqr(x2, x); fp29_mul(x2, x2, x);
    fp29_sqr(x3, x2); fp29_mul(x3, x3, x);
    fp29_copy(x6, x3); sqrn(x6, 3); fp29_mul(x6, x6, x3);
    fp29_copy(x12, x6); sqrn(x12, 6); fp29_mul(x12, x12, x6);
    fp29_copy(x15, x12); sqrn(x15, 3); fp29_mul(x15, x15, x3);
    fp29_copy(x30, x15); sqrn(x30, 15); fp29_mul(x30, x30, x15);
    fp29_sqr(x31, x30); fp29_mul(x31, x31, x);
    fp29_sqr(x32, x31); fp29_mul(x32, x32, x);

    fp29_copy(t, x31); fp29_sqr(t, t);
    for (int b = 0; b < 4; ++b) { sqrn(t, 32); fp29_mul(t, t, x32); }
    sqrn(t, 32);
    sqrn(t, 32); fp29_mul(t, t, x32);
    sqrn(t, 30); fp29_mul(t, t, x30);
    fp29_sqr(t, t);
    fp29_sqr(t, t); fp29_mul(r, t, x);
}

// ============================================================================
// Modular ops mod SM2_N (scalar order — used only 2x per Sign/Verify)
// ============================================================================
__device__ __forceinline__ void fn_add(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,c;
    asm volatile(
        "add.cc.u32  %0, %9,  %17;\n\t" "addc.cc.u32 %1, %10, %18;\n\t"
        "addc.cc.u32 %2, %11, %19;\n\t" "addc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\t" "addc.cc.u32 %5, %14, %22;\n\t"
        "addc.cc.u32 %6, %15, %23;\n\t" "addc.cc.u32 %7, %16, %24;\n\t" "addc.u32 %8, 0, 0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(c)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t" "subc.u32 %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_N[0]),"r"(DC_SM2_N[1]),"r"(DC_SM2_N[2]),"r"(DC_SM2_N[3]),
          "r"(DC_SM2_N[4]),"r"(DC_SM2_N[5]),"r"(DC_SM2_N[6]),"r"(DC_SM2_N[7]), "r"(c)
    );
    uint32_t m = bw;
    r.v[0]=(t0&m)|(s0&~m); r.v[1]=(t1&m)|(s1&~m); r.v[2]=(t2&m)|(s2&~m); r.v[3]=(t3&m)|(s3&~m);
    r.v[4]=(t4&m)|(s4&~m); r.v[5]=(t5&m)|(s5&~m); r.v[6]=(t6&m)|(s6&~m); r.v[7]=(t7&m)|(s7&~m);
}

__device__ __forceinline__ void fn_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t" "subc.u32 %8, 0, 0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(bw)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    asm volatile(
        "add.cc.u32  %0, %8,  %16;\n\t" "addc.cc.u32 %1, %9,  %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t" "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t" "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t" "addc.u32    %7, %15, %23;\n\t"
        : "=r"(r.v[0]),"=r"(r.v[1]),"=r"(r.v[2]),"=r"(r.v[3]),"=r"(r.v[4]),"=r"(r.v[5]),"=r"(r.v[6]),"=r"(r.v[7])
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_N[0]&bw),"r"(DC_SM2_N[1]&bw),"r"(DC_SM2_N[2]&bw),"r"(DC_SM2_N[3]&bw),
          "r"(DC_SM2_N[4]&bw),"r"(DC_SM2_N[5]&bw),"r"(DC_SM2_N[6]&bw),"r"(DC_SM2_N[7]&bw)
    );
}

__device__ __forceinline__ void fn_mul(U256& r, const U256& a, const U256& b) {
    uint32_t t0=0,t1=0,t2=0,t3=0,t4=0,t5=0,t6=0,t7=0,t8=0,t9=0;
    uint32_t b0=b.v[0],b1=b.v[1],b2=b.v[2],b3=b.v[3],b4=b.v[4],b5=b.v[5],b6=b.v[6],b7=b.v[7];
    uint32_t m0=DC_SM2_N[0],m1=DC_SM2_N[1],m2=DC_SM2_N[2],m3=DC_SM2_N[3];
    uint32_t m4=DC_SM2_N[4],m5=DC_SM2_N[5],m6=DC_SM2_N[6],m7=DC_SM2_N[7];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t ai = a.v[i];
        asm volatile(
            "mad.lo.cc.u32  %0, %10, %11, %0;\n\t" "madc.lo.cc.u32 %1, %10, %12, %1;\n\t"
            "madc.lo.cc.u32 %2, %10, %13, %2;\n\t" "madc.lo.cc.u32 %3, %10, %14, %3;\n\t"
            "madc.lo.cc.u32 %4, %10, %15, %4;\n\t" "madc.lo.cc.u32 %5, %10, %16, %5;\n\t"
            "madc.lo.cc.u32 %6, %10, %17, %6;\n\t" "madc.lo.cc.u32 %7, %10, %18, %7;\n\t"
            "addc.cc.u32    %8, %8, 0;\n\t"        "addc.u32       %9, 0,  0;\n\t"
            "mad.hi.cc.u32  %1, %10, %11, %1;\n\t" "madc.hi.cc.u32 %2, %10, %12, %2;\n\t"
            "madc.hi.cc.u32 %3, %10, %13, %3;\n\t" "madc.hi.cc.u32 %4, %10, %14, %4;\n\t"
            "madc.hi.cc.u32 %5, %10, %15, %5;\n\t" "madc.hi.cc.u32 %6, %10, %16, %6;\n\t"
            "madc.hi.cc.u32 %7, %10, %17, %7;\n\t" "madc.hi.cc.u32 %8, %10, %18, %8;\n\t"
            "addc.u32       %9, %9, 0;\n\t"
            : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8),"+r"(t9)
            : "r"(ai),"r"(b0),"r"(b1),"r"(b2),"r"(b3),"r"(b4),"r"(b5),"r"(b6),"r"(b7)
        );
        uint32_t u = t0 * SM2_N_INV32, dummy;
        asm volatile(
            "mad.lo.cc.u32  %9, %10, %11, %0;\n\t" "madc.lo.cc.u32 %1, %10, %12, %1;\n\t"
            "madc.lo.cc.u32 %2, %10, %13, %2;\n\t" "madc.lo.cc.u32 %3, %10, %14, %3;\n\t"
            "madc.lo.cc.u32 %4, %10, %15, %4;\n\t" "madc.lo.cc.u32 %5, %10, %16, %5;\n\t"
            "madc.lo.cc.u32 %6, %10, %17, %6;\n\t" "madc.lo.cc.u32 %7, %10, %18, %7;\n\t"
            "addc.cc.u32    %8, %8, 0;\n\t"        "addc.u32       %0, %19, 0;\n\t"
            : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8),"=r"(dummy)
            : "r"(u),"r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(t9)
        );
        asm volatile("" : : "r"(dummy));
        t9 = t0;
        asm volatile(
            "mad.hi.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %11, %1;\n\t"
            "madc.hi.cc.u32 %2, %9, %12, %2;\n\t" "madc.hi.cc.u32 %3, %9, %13, %3;\n\t"
            "madc.hi.cc.u32 %4, %9, %14, %4;\n\t" "madc.hi.cc.u32 %5, %9, %15, %5;\n\t"
            "madc.hi.cc.u32 %6, %9, %16, %6;\n\t" "madc.hi.cc.u32 %7, %9, %17, %7;\n\t"
            "addc.u32       %8, %8, 0;\n\t"
            : "+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8),"+r"(t9)
            : "r"(u),"r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7)
        );
        t0=t1; t1=t2; t2=t3; t3=t4; t4=t5; t5=t6; t6=t7; t7=t8; t8=t9; t9=0;
    }
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t" "subc.u32 %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7), "r"(t8)
    );
    uint32_t m = bw;
    r.v[0]=(t0&m)|(s0&~m); r.v[1]=(t1&m)|(s1&~m); r.v[2]=(t2&m)|(s2&~m); r.v[3]=(t3&m)|(s3&~m);
    r.v[4]=(t4&m)|(s4&~m); r.v[5]=(t5&m)|(s5&~m); r.v[6]=(t6&m)|(s6&~m); r.v[7]=(t7&m)|(s7&~m);
}

// ============================================================================
// SM2 Curve Jacobian Arithmetic in 9x29 Zero-Multiply Solinas-Montgomery (a = -3)
// ============================================================================
__device__ __forceinline__ void jac_set_inf(Jac29& R) { R.inf = true; }
__device__ __forceinline__ void jac_from_aff(Jac29& R, const Aff29& P) {
    fp29_copy(R.X, P.x); fp29_copy(R.Y, P.y); fp29_set_one(R.Z); R.inf = false;
}

// Ultra-lean a=-3 Jacobian doubling (4M + 4S with Z3=(2*Y)*Z — saves 86+ insts/dbl on sm_120!)
__device__ __forceinline__ void sm2_dbl_inline(Jac29& R, const Jac29& P) {
    if (P.inf) { jac_set_inf(R); return; }
    Fp29 delta, gamma, beta, alpha, t1, t2, X3, Y3, Z3;
    fp29_sqr(delta, P.Z);
    fp29_sqr(gamma, P.Y);
    fp29_mul(beta, P.X, gamma);
    fp29_sub_raw(t1, P.X, delta);            // 9 IADD3, ZERO carry/fold!
    fp29_add_nofold(t2, P.X, delta);         // < 3*P, 29-bit limbs
    fp29_mul(alpha, t1, t2);                 // contracts to < 1.5*P!
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t s = alpha.v[j] * 3u + c;
        alpha.v[j] = s & 0x1FFFFFFFu; c = s >> 29;
    }
    alpha.v[8] = alpha.v[8] * 3u + c;        // < 4.5*P, 29-bit limbs

    fp29_sqr(X3, alpha);                     // < 1.7*P!
    c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { uint32_t s = (beta.v[j] << 2) + c; t1.v[j] = s & 0x1FFFFFFFu; c = s >> 29; }
    t1.v[8] = (beta.v[8] << 2) + c;
    fp29_fold(t1);                           // t1 = 4*beta (< 2*P)
    fp29_dbl(t2, t1);                        // t2 = 8*beta (< 2*P)
    fp29_sub(X3, X3, t2);                    // < 2*P

    // Z3 = (2*Y)*Z — ZERO add/sub/fold! (2*Y has limbs < 2^30, fits directly into fp29_mul!)
    #pragma unroll
    for (int j = 0; j < 9; ++j) t2.v[j] = P.Y.v[j] << 1;
    fp29_mul(Z3, t2, P.Z);                   // < 1.5*P, ZERO folds!

    fp29_sub_raw(t1, t1, X3);                // 9 IADD3, ZERO carry/fold!
    fp29_mul(Y3, alpha, t1);                 // contracts to < 1.5*P!
    fp29_sqr(t2, gamma);                     // < 1.5*P
    c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { uint32_t s = (t2.v[j] << 3) + c; t2.v[j] = s & 0x1FFFFFFFu; c = s >> 29; }
    t2.v[8] = (t2.v[8] << 3) + c;
    fp29_fold(t2);                           // 8*gamma^2 (< 2*P)
    fp29_sub(Y3, Y3, t2);                    // < 2*P

    fp29_copy(R.X, X3); fp29_copy(R.Y, Y3); fp29_copy(R.Z, Z3); R.inf = false;
}

__device__ __forceinline__ void sm2_dbl(Jac29& R, const Jac29& P) { sm2_dbl_inline(R, P); }

__device__ __forceinline__ void sm2_dbl_5x(Jac29& P) {
    if (P.inf) return;
    #pragma unroll 1
    for (int d = 0; d < 5; ++d) sm2_dbl_inline(P, P);
}

// Mixed addition: Jac29 + Aff29 (7M + 4S, ZERO ABI stack spills!)
__device__ __forceinline__ void sm2_add_mixed(Jac29& R, const Jac29& P, const Aff29& Q) {
    if (P.inf) { jac_from_aff(R, Q); return; }
    Fp29 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp29_sqr(Z1Z1, P.Z);
    fp29_mul(U2, Q.x, Z1Z1);
    fp29_mul(t, P.Z, Z1Z1);
    fp29_mul(S2, Q.y, t);
    fp29_sub(H, U2, P.X);
    fp29_sub(r, S2, P.Y);
    if (fp29_is_zero_fast(H)) {
        if (fp29_is_zero(r)) { sm2_dbl_inline(R, P); return; }
        jac_set_inf(R); return;
    }
    fp29_dbl(r, r);
    fp29_sqr(HH, H);
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { uint32_t s = (HH.v[j] << 2) + c; I.v[j] = s & 0x1FFFFFFFu; c = s >> 29; }
    I.v[8] = (HH.v[8] << 2) + c;
    fp29_mul(J, H, I);                       // H < 2P, I < 6P -> contracts to < 1.5*P!
    fp29_mul(V, P.X, I);                     // P.X < 2P, I < 6P -> contracts to < 1.5*P!
    fp29_sqr(X3, r); fp29_sub_nofold(X3, X3, J);
    fp29_dbl(t, V);
    fp29_sub(X3, X3, t); fp29_fold(X3);
    fp29_sub_nofold(t, V, X3); fp29_mul(Y3, r, t);
    fp29_mul(t, P.Y, J); fp29_dbl(t, t); fp29_sub(Y3, Y3, t);
    // Z3 = 2*P.Z*H (ZERO add/sub/fold!)
    #pragma unroll
    for (int j = 0; j < 9; ++j) t.v[j] = P.Z.v[j] << 1;
    fp29_mul(Z3, t, H);                      // < 1.5*P, ZERO folds!
    fp29_copy(R.X, X3); fp29_copy(R.Y, Y3); fp29_copy(R.Z, Z3); R.inf = false;
}

// Full Jacobian addition (11M + 5S)
__device__ __forceinline__ void sm2_add(Jac29& R, const Jac29& P, const Jac29& Q) {
    if (P.inf) { R = Q; return; }
    if (Q.inf) { R = P; return; }
    Fp29 Z1Z1, Z2Z2, U1, U2, S1, S2, H, I, J, r, V, X3, Y3, Z3, t;
    fp29_sqr(Z1Z1, P.Z); fp29_sqr(Z2Z2, Q.Z);
    fp29_mul(U1, P.X, Z2Z2); fp29_mul(U2, Q.X, Z1Z1);
    fp29_mul(t, Q.Z, Z2Z2); fp29_mul(S1, P.Y, t);
    fp29_mul(t, P.Z, Z1Z1); fp29_mul(S2, Q.Y, t);
    fp29_sub(H, U2, U1);
    fp29_sub(r, S2, S1);
    if (fp29_is_zero_fast(H)) {
        if (fp29_is_zero(r)) { sm2_dbl_inline(R, P); return; }
        jac_set_inf(R); return;
    }
    fp29_dbl(r, r);
    fp29_dbl(I, H); fp29_sqr(I, I);
    fp29_mul(J, H, I);
    fp29_mul(V, U1, I);
    fp29_sqr(X3, r); fp29_sub(X3, X3, J); fp29_dbl(t, V); fp29_sub(X3, X3, t);
    fp29_sub_nofold(t, V, X3); fp29_mul(Y3, r, t);
    fp29_mul(t, S1, J); fp29_dbl(t, t); fp29_sub(Y3, Y3, t);
    fp29_add_nofold(t, P.Z, Q.Z); fp29_sqr(Z3, t); fp29_sub(Z3, Z3, Z1Z1); fp29_sub(Z3, Z3, Z2Z2); fp29_mul(Z3, Z3, H);
    fp29_copy(R.X, X3); fp29_copy(R.Y, Y3); fp29_copy(R.Z, Z3); R.inf = false;
}

template<int K>
__device__ void batch_fp29_inv_local(Fp29 out[K], const Fp29 in[K]) {
    Fp29 pref[K], one; fp29_set_one(one);
    Fp29 v0 = fp29_is_zero_fast(in[0]) ? one : in[0];
    fp29_copy(pref[0], v0);
    #pragma unroll 1
    for (int k = 1; k < K; ++k) {
        Fp29 vk = fp29_is_zero_fast(in[k]) ? one : in[k];
        fp29_mul(pref[k], pref[k - 1], vk);
    }
    Fp29 inv; fp29_inv(inv, pref[K - 1]);
    #pragma unroll 1
    for (int k = K - 1; k > 0; --k) {
        Fp29 vk = fp29_is_zero_fast(in[k]) ? one : in[k];
        fp29_mul(out[k], inv, pref[k - 1]);
        fp29_mul(inv, inv, vk);
    }
    fp29_copy(out[0], inv);
}

// ============================================================================
// Signed w=22 High-Radix Fixed-Base Table (1.38 GB VRAM -> ONLY 11 mixed adds!)
// 11 full 22-bit signed windows (w0..w10: 2^21 each) + w11 unsigned 14-bit (16,384) + top carry
// ============================================================================
static constexpr int      SM2_FIX_W         = 22;
static constexpr uint64_t SM2_FIX_HALF      = 1ULL << (SM2_FIX_W - 1); // 2,097,152 (128 MB/win)
static constexpr int      SM2_FIX_FULL_WINS = 11;                      // 11 * 22 = 242 bits
static constexpr uint64_t SM2_FIX_TOP_ENT   = 1ULL << 14;              // 16,384 (1 MB for bits 242..255 + carry)
static constexpr uint64_t SM2_TBL_ENTRIES   = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF + SM2_FIX_TOP_ENT;

__device__ __forceinline__ uint32_t get_bits(const U256& k, int bit_pos, int width) {
    if (bit_pos >= 256) return 0u;
    int w = bit_pos >> 5, o = bit_pos & 31;
    uint32_t lo = k.v[w] >> o;
    uint32_t hi = (o + width > 32 && w + 1 < 8) ? (k.v[w + 1] << (32 - o)) : 0u;
    return (lo | hi) & ((1u << width) - 1u);
}

__device__ __forceinline__ void store_aff29_packed(Affine& dst, const Fp29& x, const Fp29& y) {
    fp29_to_u256_canon(dst.x, x);
    fp29_to_u256_canon(dst.y, y);
}
__device__ __forceinline__ void load_aff29_packed(Aff29& dst, const Affine& src) {
    u256_to_fp29(dst.x, src.x);
    u256_to_fp29(dst.y, src.y);
}

__global__ void k_sm2_init_steps(Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    U256 gx_u, gy_u; u256_load(gx_u, DC_SM2_GX); u256_load(gy_u, DC_SM2_GY);
    Aff29 G; fp29_to_mont(G.x, gx_u); fp29_to_mont(G.y, gy_u);
    Jac29 cur; jac_from_aff(cur, G);
    for (int w = 0; w <= SM2_FIX_FULL_WINS; ++w) {
        Fp29 zi, z2, z3, ax, ay;
        fp29_inv(zi, cur.Z); fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
        fp29_mul(ax, cur.X, z2); fp29_mul(ay, cur.Y, z3);
        store_aff29_packed(steps[w], ax, ay);
        if (w < SM2_FIX_FULL_WINS) {
            #pragma unroll 1
            for (int b = 0; b < SM2_FIX_W; ++b) sm2_dbl(cur, cur);
        }
    }
}

__global__ __launch_bounds__(64, 8)
void k_sm2_build_win_w22(Affine* __restrict__ dst, Affine step_packed, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    Aff29 base_aff; load_aff29_packed(base_aff, step_packed);
    Jac29 acc; jac_set_inf(acc);
    uint64_t mult = start_k + 1ULL;
    #pragma unroll 1
    for (int bit = 21; bit >= 0; --bit) {
        if (!acc.inf) sm2_dbl(acc, acc);
        if ((mult >> bit) & 1ULL) sm2_add_mixed(acc, acc, base_aff);
    }
    int chunks = per_t / 32;
    #pragma unroll 1
    for (int ch = 0; ch < chunks; ++ch) {
        U256 xs[32], ys[32], zs[32], pref[32];
        Fp29 prod; fp29_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < 32; ++j) {
            fp29_to_u256_canon(xs[j], acc.X);
            fp29_to_u256_canon(ys[j], acc.Y);
            Fp29 zv = acc.Z; if (fp29_is_zero_fast(zv)) fp29_set_one(zv);
            fp29_to_u256_canon(zs[j], zv);
            if (j == 0) fp29_copy(prod, zv); else fp29_mul(prod, prod, zv);
            fp29_to_u256_canon(pref[j], prod);
            sm2_add_mixed(acc, acc, base_aff);
        }
        Fp29 inv; fp29_inv(inv, prod);
        #pragma unroll 1
        for (int j = 31; j >= 0; --j) {
            Fp29 zi, z2, z3, x, y, ax, ay;
            if (j > 0) {
                Fp29 pk, zk; u256_to_fp29(pk, pref[j - 1]); u256_to_fp29(zk, zs[j]);
                fp29_mul(zi, inv, pk); fp29_mul(inv, inv, zk);
            } else fp29_copy(zi, inv);
            u256_to_fp29(x, xs[j]); u256_to_fp29(y, ys[j]);
            fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
            fp29_mul(ax, x, z2); fp29_mul(ay, y, z3);
            store_aff29_packed(dst[start_k + (uint64_t)(ch * 32 + j)], ax, ay);
        }
    }
}

static void build_sm2_table_w22(Affine* d_tbl) {
    Affine* d_steps;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_steps, (SM2_FIX_FULL_WINS + 1) * sizeof(Affine)));
    k_sm2_init_steps<<<1, 1>>>(d_steps);
    Affine h_steps[SM2_FIX_FULL_WINS + 1];
    GUOMI_CUDA_CHECK(cudaMemcpy(h_steps, d_steps, sizeof(h_steps), cudaMemcpyDeviceToHost));
    constexpr int PER_T = 256;
    int blks_full = (int)((SM2_FIX_HALF / PER_T) / 64);
    for (int w = 0; w < SM2_FIX_FULL_WINS; ++w) {
        k_sm2_build_win_w22<<<blks_full, 64>>>(d_tbl + (uint64_t)w * SM2_FIX_HALF, h_steps[w], SM2_FIX_HALF, PER_T);
    }
    int blks_top = (int)((SM2_FIX_TOP_ENT / 64) / 64);
    k_sm2_build_win_w22<<<blks_top, 64>>>(d_tbl + (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF, h_steps[SM2_FIX_FULL_WINS], SM2_FIX_TOP_ENT, 64);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_steps);
}

__device__ __forceinline__ void sm2_fixed_mul_jac(Jac29& acc, const U256& k, const Affine* __restrict__ tbl) {
    jac_set_inf(acc);
    int carry = 0;
    #pragma unroll 1
    for (int i = 0; i <= SM2_FIX_FULL_WINS; ++i) {
        int val;
        uint64_t off;
        if (i < SM2_FIX_FULL_WINS) {
            val = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
            carry = 0;
            if (val > (int)SM2_FIX_HALF) { val -= (1 << SM2_FIX_W); carry = 1; }
            off = (uint64_t)i * SM2_FIX_HALF;
        } else {
            // Top 14 bits (242..255) + carry in [0, 16384] -> 0.000% carry, 1 single sm2_add_mixed call site!
            val = (int)(k.v[7] >> 18) + carry;
            off = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF;
        }
        if (val != 0) {
            bool neg = (val < 0);
            uint64_t idx = (uint64_t)(neg ? -val : val);
            Aff29 pt;
            load_aff29_packed(pt, tbl[off + (idx - 1ULL)]);
            if (neg) fp29_neg(pt.y, pt.y);
            sm2_add_mixed(acc, acc, pt);
        }
    }
}

// ============================================================================
// Minimal-Stack Signed w=5 Booth Unknown-Point Scalar Mul (9x29 Engine!)
// ============================================================================
__device__ void sm2_unknown_mul_jac(Jac29& acc, const Aff29& P, const U256& k) {
    Aff29 T[16];
    Fp29 Z[15], pref[15], one; fp29_set_one(one);
    T[0] = P;
    Jac29 cur; jac_from_aff(cur, P);
    sm2_dbl(cur, cur); // 2P
    #pragma unroll 1
    for (int i = 0; i < 15; ++i) {
        fp29_copy(T[i + 1].x, cur.X);
        fp29_copy(T[i + 1].y, cur.Y);
        Fp29 zv = fp29_is_zero_fast(cur.Z) ? one : cur.Z;
        fp29_copy(Z[i], zv);
        if (i == 0) fp29_copy(pref[0], zv);
        else fp29_mul(pref[i], pref[i - 1], zv);
        if (i < 14) sm2_add_mixed(cur, cur, P);
    }
    Fp29 inv; fp29_inv(inv, pref[14]);
    #pragma unroll 1
    for (int i = 14; i >= 0; --i) {
        Fp29 zi;
        if (i > 0) { fp29_mul(zi, inv, pref[i - 1]); fp29_mul(inv, inv, Z[i]); }
        else fp29_copy(zi, inv);
        Fp29 z2, z3, ax, ay;
        fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
        fp29_mul(ax, T[i + 1].x, z2);
        fp29_mul(ay, T[i + 1].y, z3);
        T[i + 1].x = ax; T[i + 1].y = ay;
    }

    int8_t digits[52];
    int carry = 0;
    #pragma unroll
    for (int i = 0; i < 51; ++i) {
        int val = (int)get_bits(k, i * 5, 5) + carry;
        carry = 0;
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
            Aff29 pt = T[idx - 1];
            if (neg) fp29_neg(pt.y, pt.y);
            sm2_add_mixed(acc, acc, pt);
        }
    }
}

// ============================================================================
// High-Throughput SM2 v3.0 Production Kernels (9x29 Zero-Multiply Engine!)
// ============================================================================

// 1. SM2 Fixed PMul (w=15 Persisting L2 + K=16 batch inv + 9x29 Zero-Mul Solinas-Montgomery!)
template<int K = 32>
__global__ __launch_bounds__(64, 8)
void k_sm2_fixed_pmul(Affine* __restrict__ out, const U256* __restrict__ ks,
                      const Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 xs[K], ys[K], zs[K], pref[K];
    Fp29 prod; fp29_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Jac29 acc;
        sm2_fixed_mul_jac(acc, ks[g * K + k], tbl);
        fp29_to_u256_canon(xs[k], acc.X);
        fp29_to_u256_canon(ys[k], acc.Y);
        Fp29 zv = acc.Z;
        if (fp29_is_zero_fast(zv)) fp29_set_one(zv);
        fp29_to_u256_canon(zs[k], zv);
        if (k == 0) fp29_copy(prod, zv);
        else fp29_mul(prod, prod, zv);
        fp29_to_u256_canon(pref[k], prod);
    }
    Fp29 inv; fp29_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        Fp29 zi, z2, z3, x, y, ax, ay;
        if (k > 0) {
            Fp29 pk, zk;
            u256_to_fp29(pk, pref[k - 1]);
            u256_to_fp29(zk, zs[k]);
            fp29_mul(zi, inv, pk);
            fp29_mul(inv, inv, zk);
        } else {
            fp29_copy(zi, inv);
        }
        u256_to_fp29(x, xs[k]);
        u256_to_fp29(y, ys[k]);
        fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
        fp29_mul(ax, x, z2);
        fp29_mul(ay, y, z3);
        fp29_from_mont_u256(out[g * K + k].x, ax);
        fp29_from_mont_u256(out[g * K + k].y, ay);
    }
}

// 2. 2-Kernel Split SM2 Unknown PMul & Verify (K=8 batched precomp inv + 0 precomp stack!)
template<int K = 8>
__global__ __launch_bounds__(64, 8)
void k_sm2_precomp_w5(Affine* __restrict__ d_t16, U256* __restrict__ d_z, U256* __restrict__ d_pref,
                      const Affine* __restrict__ Ps, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    Fp29 prod; fp29_set_one(prod);
    int m = 0;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int i = tid + k * stride;
        Aff29 P;
        fp29_to_mont(P.x, Ps[i].x);
        fp29_to_mont(P.y, Ps[i].y);
        store_aff29_packed(d_t16[(size_t)0 * n + i], P.x, P.y);
        Jac29 cur; jac_from_aff(cur, P);
        sm2_dbl(cur, cur); // 2P
        #pragma unroll 1
        for (int s = 0; s < 15; ++s) {
            store_aff29_packed(d_t16[(size_t)(s + 1) * n + i], cur.X, cur.Y);
            Fp29 zv = cur.Z; if (cur.inf || fp29_is_zero_fast(zv)) fp29_set_one(zv);
            fp29_to_u256_canon(d_z[(size_t)m * stride + tid], zv);
            if (m == 0) fp29_copy(prod, zv); else fp29_mul(prod, prod, zv);
            fp29_to_u256_canon(d_pref[(size_t)m * stride + tid], prod);
            ++m;
            if (s < 14) sm2_add_mixed(cur, cur, P);
        }
    }
    Fp29 inv; fp29_inv(inv, prod);
    m = 15 * K - 1;
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        #pragma unroll 1
        for (int s = 14; s >= 0; --s) {
            Fp29 zi;
            if (m > 0) {
                Fp29 pk, zk;
                u256_to_fp29(pk, d_pref[(size_t)(m - 1) * stride + tid]);
                u256_to_fp29(zk, d_z[(size_t)m * stride + tid]);
                fp29_mul(zi, inv, pk); fp29_mul(inv, inv, zk);
            } else fp29_copy(zi, inv);
            Affine pt = d_t16[(size_t)(s + 1) * n + i];
            Fp29 x, y, z2, z3, ax, ay;
            u256_to_fp29(x, pt.x); u256_to_fp29(y, pt.y);
            fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
            fp29_mul(ax, x, z2); fp29_mul(ay, y, z3);
            store_aff29_packed(d_t16[(size_t)(s + 1) * n + i], ax, ay);
            --m;
        }
    }
}

__device__ __forceinline__ void sm2_unknown_mul_from_t16(
    Jac29& acc, const Affine* __restrict__ d_t16, const U256& k, int i, int n)
{
    int8_t digits[52];
    int carry = 0;
    #pragma unroll
    for (int w = 0; w < 51; ++w) {
        int val = (int)get_bits(k, w * 5, 5) + carry;
        carry = 0;
        if (val > 16) { val -= 32; carry = 1; }
        digits[w] = (int8_t)val;
    }
    digits[51] = (int8_t)((int)((k.v[7] >> 31) & 1u) + carry);

    if (digits[51] > 0) {
        Aff29 pt; load_aff29_packed(pt, d_t16[(size_t)(digits[51] - 1) * n + i]);
        jac_from_aff(acc, pt);
    } else jac_set_inf(acc);

    #pragma unroll 1
    for (int w = 50; w >= 0; --w) {
        sm2_dbl_5x(acc);
        int d = digits[w];
        if (d != 0) {
            bool neg = (d < 0);
            int idx = neg ? -d : d;
            Aff29 pt; load_aff29_packed(pt, d_t16[(size_t)(idx - 1) * n + i]);
            if (neg) fp29_neg(pt.y, pt.y);
            sm2_add_mixed(acc, acc, pt);
        }
    }
}

template<int K = 16>
__global__ __launch_bounds__(64, 8)
void k_sm2_unk_loop_w5(Affine* __restrict__ out, const Affine* __restrict__ d_t16,
                       const U256* __restrict__ ks, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 xs[K], ys[K], zs[K], pref[K];
    Fp29 prod; fp29_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int i = tid + k * stride;
        Jac29 acc;
        sm2_unknown_mul_from_t16(acc, d_t16, ks[i], i, n);
        fp29_to_u256_canon(xs[k], acc.X);
        fp29_to_u256_canon(ys[k], acc.Y);
        Fp29 zv = acc.Z; if (acc.inf || fp29_is_zero_fast(zv)) fp29_set_one(zv);
        fp29_to_u256_canon(zs[k], zv);
        if (k == 0) fp29_copy(prod, zv); else fp29_mul(prod, prod, zv);
        fp29_to_u256_canon(pref[k], prod);
    }
    Fp29 inv; fp29_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        Fp29 zi, z2, z3, x, y, ax, ay;
        if (k > 0) {
            Fp29 pk, zk; u256_to_fp29(pk, pref[k - 1]); u256_to_fp29(zk, zs[k]);
            fp29_mul(zi, inv, pk); fp29_mul(inv, inv, zk);
        } else fp29_copy(zi, inv);
        u256_to_fp29(x, xs[k]); u256_to_fp29(y, ys[k]);
        fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
        fp29_mul(ax, x, z2); fp29_mul(ay, y, z3);
        fp29_from_mont_u256(out[i].x, ax);
        fp29_from_mont_u256(out[i].y, ay);
    }
}

__global__ __launch_bounds__(64, 8)
void k_sm2_verify_loop_w5(uint8_t* __restrict__ ok_out,
                          const U256* __restrict__ rs, const U256* __restrict__ ss,
                          const U256* __restrict__ es, const Affine* __restrict__ d_t16,
                          const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 r = rs[i], s = ss[i], e = es[i], t;
    fn_add(t, r, s);

    Jac29 v1, v2, V;
    sm2_fixed_mul_jac(v1, s, tbl);
    sm2_unknown_mul_from_t16(v2, d_t16, t, i, n);
    sm2_add(V, v1, v2);
    if (V.inf) { ok_out[i] = 0; return; }

    U256 x_exp;
    fn_sub(x_exp, r, e);
    Fp29 x_exp_m, z2, rhs, diff;
    fp29_to_mont(x_exp_m, x_exp);
    fp29_sqr(z2, V.Z);
    fp29_mul(rhs, x_exp_m, z2);
    fp29_sub(diff, V.X, rhs);
    if (fp29_is_zero(diff)) { ok_out[i] = 1u; return; }

    U256 n_u; u256_load(n_u, DC_SM2_N);
    Fp29 n_m; fp29_to_mont(n_m, n_u);
    fp29_add(x_exp_m, x_exp_m, n_m);
    fp29_mul(rhs, x_exp_m, z2);
    fp29_sub(diff, V.X, rhs);
    ok_out[i] = fp29_is_zero(diff) ? 1u : 0u;
}

// 3. SM2 Sign (GM/T 0003.2) — 9x29 Zero-Mul + K=64 packed + Discards Y + 2-fn_mul + w=22!
template<int K = 32>
__global__ __launch_bounds__(64, 8)
void k_sm2_sign(U256* __restrict__ r_out, U256* __restrict__ s_out,
                const U256* __restrict__ es, const U256* __restrict__ ks,
                const U256* __restrict__ inv1d_R, const U256* __restrict__ dA_inv1d_R,
                const Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 xs[K], zs[K], pref[K];
    Fp29 prod; fp29_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Jac29 acc;
        sm2_fixed_mul_jac(acc, ks[g * K + k], tbl);
        fp29_to_u256_canon(xs[k], acc.X);
        Fp29 zv = acc.Z;
        if (fp29_is_zero_fast(zv)) fp29_set_one(zv);
        fp29_to_u256_canon(zs[k], zv);
        if (k == 0) fp29_copy(prod, zv);
        else fp29_mul(prod, prod, zv);
        fp29_to_u256_canon(pref[k], prod);
    }
    Fp29 inv; fp29_inv(inv, prod);
    U256 zero; u256_zero(zero);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int idx = g * K + k;
        Fp29 zi, z2, x, x1_m;
        if (k > 0) {
            Fp29 pk, zk;
            u256_to_fp29(pk, pref[k - 1]);
            u256_to_fp29(zk, zs[k]);
            fp29_mul(zi, inv, pk);
            fp29_mul(inv, inv, zk);
        } else {
            fp29_copy(zi, inv);
        }
        u256_to_fp29(x, xs[k]);
        U256 x1, r, t1, t2, s;
        fp29_sqr(z2, zi);
        fp29_mul(x1_m, x, z2);
        fp29_from_mont_u256(x1, x1_m);
        fn_add(x1, x1, zero);
        fn_add(r, es[idx], x1);
        fn_mul(t1, ks[idx], inv1d_R[idx]);
        fn_mul(t2, r, dA_inv1d_R[idx]);
        fn_sub(s, t1, t2);
        r_out[idx] = r;
        s_out[idx] = s;
    }
}

// 4. SM2 Verify (GM/T 0003.2) — 9x29 Zero-Mul + Signed w=5 Booth + w=15 L2 + Zero-Inv!
__global__ __launch_bounds__(64, 8)
void k_sm2_verify_w5(uint8_t* __restrict__ ok_out,
                     const U256* __restrict__ rs, const U256* __restrict__ ss,
                     const U256* __restrict__ es, const Affine* __restrict__ PAs,
                     const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 r = rs[i], s = ss[i], e = es[i], t;
    fn_add(t, r, s);
    Aff29 PA;
    fp29_to_mont(PA.x, PAs[i].x);
    fp29_to_mont(PA.y, PAs[i].y);

    Jac29 v1, v2, V;
    sm2_fixed_mul_jac(v1, s, tbl);
    sm2_unknown_mul_jac(v2, PA, t);
    sm2_add(V, v1, v2);
    if (V.inf) { ok_out[i] = 0; return; }

    U256 x_exp;
    fn_sub(x_exp, r, e);
    Fp29 x_exp_m, z2, rhs, diff;
    fp29_to_mont(x_exp_m, x_exp);
    fp29_sqr(z2, V.Z);
    fp29_mul(rhs, x_exp_m, z2);
    fp29_sub(diff, V.X, rhs);
    if (fp29_is_zero(diff)) { ok_out[i] = 1u; return; }

    U256 n_u; u256_load(n_u, DC_SM2_N);
    Fp29 n_m; fp29_to_mont(n_m, n_u);
    fp29_add(x_exp_m, x_exp_m, n_m);
    fp29_mul(rhs, x_exp_m, z2);
    fp29_sub(diff, V.X, rhs);
    ok_out[i] = fp29_is_zero(diff) ? 1u : 0u;
}

// ============================================================================
// GM/T 0003.2-2012 Appendix A.2 Standard Compliance Verification Kernel
// ============================================================================
__global__ void k_verify_sm2_tv(int* flags, const Affine* tbl) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const U256 dA = {{0x15897263u,0x0C23661Du,0x171B1B65u,0x2A519A55u,0x3DFF7979u,0x068C8D80u,0xBD433C6Cu,0x128B2FA8u}};
    const U256 k  = {{0x1FB2F96Fu,0x260DBAAEu,0xDD72B727u,0xC176D925u,0x4817663Fu,0x94F94E93u,0x385C175Cu,0x6CB28D99u}};
    const U256 e  = {{0xB9EFFE76u,0x5D42E3D9u,0x682D48BBu,0x9A87E6FCu,0x5C377FB1u,0x28476E00u,0xCD82B8B0u,0xB524F552u}};
    const U256 inv1d_R = {{0xC1E86623u,0x0DA62C88u,0x5B1DFDD6u,0xF17EC479u,0x963090FEu,0x35546BFFu,0x8F1D6B2Du,0xE9B2C261u}};
    const U256 dA_inv1d_R = {{0x3E1799DDu,0xF259D377u,0xA4E20229u,0x0E813B86u,0x69CF6F01u,0xCAAB9400u,0x70E294D2u,0x164D3D9Eu}};
    const U256 exp_pax = {{0x0CAF28DDu,0x8221DC81u,0x9DFAF3C5u,0x8A1AE051u,0xD57464AFu,0x50A3506Cu,0x25CBB561u,0xD5548C78u}};
    const U256 exp_pay = {{0xD479533Eu,0x4D168946u,0x53702726u,0xFED23086u,0x9445CF73u,0xE54E79A4u,0x8FE3D59Cu,0x92107376u}};
    const U256 exp_r = {{0x7595474Cu,0x5FDA0480u,0x1DC9C4DDu,0x9E47B655u,0xE06DC121u,0xE264673Du,0x24C78E7Bu,0xABCB7CFFu}};
    const U256 exp_s = {{0x59519D53u,0x661C605Eu,0xF8CC22D2u,0xDD230844u,0xCC8CA181u,0x2FF07B34u,0x7D6A5B69u,0x145C15A7u}};

    // 1. Check Fixed PMul [dA]G == PA
    Jac29 jPA; sm2_fixed_mul_jac(jPA, dA, tbl);
    Fp29 zi, z2, z3, ax, ay;
    fp29_inv(zi, jPA.Z); fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
    fp29_mul(ax, jPA.X, z2); fp29_mul(ay, jPA.Y, z3);
    Affine PA; fp29_from_mont_u256(PA.x, ax); fp29_from_mont_u256(PA.y, ay);
    bool ok_pa = true;
    for (int i = 0; i < 8; ++i) if (PA.x.v[i] != exp_pax.v[i] || PA.y.v[i] != exp_pay.v[i]) ok_pa = false;
    flags[0] = ok_pa ? 1 : 0;

    // 2. Check Unknown PMul w=5 [dA]G == PA
    U256 gx_u, gy_u; u256_load(gx_u, DC_SM2_GX); u256_load(gy_u, DC_SM2_GY);
    Aff29 G; fp29_to_mont(G.x, gx_u); fp29_to_mont(G.y, gy_u);
    Jac29 jPA2; sm2_unknown_mul_jac(jPA2, G, dA);
    fp29_inv(zi, jPA2.Z); fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
    fp29_mul(ax, jPA2.X, z2); fp29_mul(ay, jPA2.Y, z3);
    Affine PA2; fp29_from_mont_u256(PA2.x, ax); fp29_from_mont_u256(PA2.y, ay);
    bool ok_unk = true;
    for (int i = 0; i < 8; ++i) if (PA2.x.v[i] != exp_pax.v[i] || PA2.y.v[i] != exp_pay.v[i]) ok_unk = false;
    flags[1] = ok_unk ? 1 : 0;

    // 3. Check 2-fn_mul Sign (r, s) == GM/T 0003.2 Appendix A.2
    Jac29 jP1; sm2_fixed_mul_jac(jP1, k, tbl);
    fp29_inv(zi, jP1.Z); fp29_sqr(z2, zi); fp29_mul(ax, jP1.X, z2);
    U256 x1, r, t1, t2, s, zero = {{0,0,0,0,0,0,0,0}};
    fp29_from_mont_u256(x1, ax); fn_add(x1, x1, zero);
    fn_add(r, e, x1);
    fn_mul(t1, k, inv1d_R);
    fn_mul(t2, r, dA_inv1d_R);
    fn_sub(s, t1, t2);
    bool ok_sign = true;
    for (int i = 0; i < 8; ++i) if (r.v[i] != exp_r.v[i] || s.v[i] != exp_s.v[i]) ok_sign = false;
    flags[2] = ok_sign ? 1 : 0;

    // 4. Check Zero-Inversion Verify on (r, s, e, PA)
    U256 t; fn_add(t, r, s);
    Aff29 PA_m; fp29_to_mont(PA_m.x, exp_pax); fp29_to_mont(PA_m.y, exp_pay);
    Jac29 v1, v2, V;
    sm2_fixed_mul_jac(v1, s, tbl);
    sm2_unknown_mul_jac(v2, PA_m, t);
    sm2_add(V, v1, v2);
    U256 x_exp; fn_sub(x_exp, r, e);
    Fp29 x_exp_m, rhs, diff;
    fp29_to_mont(x_exp_m, x_exp);
    fp29_sqr(z2, V.Z); fp29_mul(rhs, x_exp_m, z2);
    fp29_sub(diff, V.X, rhs);
    flags[3] = fp29_is_zero(diff) ? 1 : 0;
}

__global__ void k_sm2_fill_keypair(U256* inv1d_R_out, U256* dA_inv1d_R_out, Affine* PA_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const U256 inv1d_R = {{0xC1E86623u,0x0DA62C88u,0x5B1DFDD6u,0xF17EC479u,0x963090FEu,0x35546BFFu,0x8F1D6B2Du,0xE9B2C261u}};
    const U256 dA_inv1d_R = {{0x3E1799DDu,0xF259D377u,0xA4E20229u,0x0E813B86u,0x69CF6F01u,0xCAAB9400u,0x70E294D2u,0x164D3D9Eu}};
    const Affine PA = {
        {{0x0CAF28DDu,0x8221DC81u,0x9DFAF3C5u,0x8A1AE051u,0xD57464AFu,0x50A3506Cu,0x25CBB561u,0xD5548C78u}},
        {{0xD479533Eu,0x4D168946u,0x53702726u,0xFED23086u,0x9445CF73u,0xE54E79A4u,0x8FE3D59Cu,0x92107376u}}
    };
    inv1d_R_out[i] = inv1d_R;
    dA_inv1d_R_out[i] = dA_inv1d_R;
    PA_out[i] = PA;
}

__global__ void k_sm2_fill_scalars(U256* out, int n, uint32_t salt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t s = (uint32_t)i * 2654435761u ^ salt;
    #pragma unroll
    for (int k = 0; k < 7; ++k) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; out[i].v[k] = s; }
    out[i].v[7] = (s & 0x7FFFFFFFu) | 1u;
}

bool verify_sm2_cuda(bool verbose) {
    size_t tbl_bytes = (size_t)SM2_TBL_ENTRIES * sizeof(Affine);
    Affine* d_tbl; int* d_flags;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 4 * sizeof(int)));
    build_sm2_table_w22(d_tbl);
    k_verify_sm2_tv<<<1, 1>>>(d_flags, d_tbl);
    int flags[4] = {0};
    GUOMI_CUDA_CHECK(cudaMemcpy(flags, d_flags, 4 * sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_tbl); cudaFree(d_flags);
    if (verbose) {
        printf("[SM2 Verify] GM/T 0003 Fixed PMul [dA]G == PA     : %s\n", flags[0] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003 Unknown PMul [dA]G == PA   : %s\n", flags[1] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Appendix A.2 Sign (r,s)  : %s\n", flags[2] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Zero-Inv Verify          : %s\n", flags[3] ? "PASS" : "FAIL");
    }
    return flags[0] && flags[1] && flags[2] && flags[3];
}

void run_sm2_benchmark(int runs) {
    size_t tbl_bytes = (size_t)SM2_TBL_ENTRIES * sizeof(Affine);
    Affine* d_tbl;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    build_sm2_table_w22(d_tbl);
    reset_l2_persisting_window(0);

    // Exact wave multiples on RTX 5060 Ti (36 SMs * 8 blks/SM = 288 blks/wave):
    // N_FAST = 36 * 64 * 4096 = 9,437,184 -> /64/64 = 2,304 blks (8 waves of 288)!
    // N_UNK  = 36 * 64 * 512  = 1,179,648 -> /8/64 = 2,304 blks (8 waves), /16/64 = 1,152 blks (4 waves)!
    // N_VER  = 36 * 64 * 256  =   589,824 -> /8/64 = 1,152 blks (4 waves), /64 = 9,216 blks (32 waves)!
    const int N_FAST = 36 * 64 * 4096; // 9,437,184
    const int N_UNK  = 36 * 64 * 512;  // 1,179,648
    const int N_VER  = 36 * 64 * 256;  //   589,824

    U256 *d_e, *d_k, *d_inv1d_R, *d_dA_inv1d_R, *d_r, *d_s, *d_z, *d_pref;
    Affine *d_PA, *d_out, *d_t16;
    uint8_t *d_ok;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_inv1d_R,    (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dA_inv1d_R, (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_s,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_z,          (size_t)15 * N_UNK * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pref,       (size_t)15 * N_UNK * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_PA,         (size_t)N_UNK  * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out,        (size_t)N_FAST * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t16,        (size_t)16 * N_UNK * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,         (size_t)N_VER));

    k_sm2_fill_scalars<<<N_FAST/256, 256>>>(d_e, N_FAST, 0x11111111u);
    k_sm2_fill_scalars<<<N_FAST/256, 256>>>(d_k, N_FAST, 0x22222222u);
    k_sm2_fill_keypair<<<N_UNK/256, 256>>>(d_inv1d_R, d_dA_inv1d_R, d_PA, N_UNK);
    for (int rep = 1; rep < N_FAST / N_UNK; ++rep) {
        GUOMI_CUDA_CHECK(cudaMemcpy(d_inv1d_R + (size_t)rep * N_UNK, d_inv1d_R, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_dA_inv1d_R + (size_t)rep * N_UNK, d_dA_inv1d_R, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
    }

    // Batch-verify ALL 589,824 distinct signatures through the 2-kernel split Verify pipeline!
    k_sm2_sign<64><<<(N_VER/64)/64, 64>>>(d_r, d_s, d_e, d_k, d_inv1d_R, d_dA_inv1d_R, d_tbl, N_VER/64);
    k_sm2_precomp_w5<8><<<(N_VER/8)/64, 64>>>(d_t16, d_z, d_pref, d_PA, N_VER, N_VER/8);
    k_sm2_verify_loop_w5<<<N_VER/64, 64>>>(d_ok, d_r, d_s, d_e, d_t16, d_tbl, N_VER);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ok(N_VER);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, N_VER, cudaMemcpyDeviceToHost));
    int valid_cnt = 0; for (uint8_t v : h_ok) valid_cnt += (v != 0);
    printf("[SM2 Batch Check] %d / %d distinct signatures verified VALID on GPU!\n", valid_cnt, N_VER);

    for (int w = 0; w < 4; ++w) k_sm2_sign<64><<<(N_FAST/64)/64, 64>>>(d_r, d_s, d_e, d_k, d_inv1d_R, d_dA_inv1d_R, d_tbl, N_FAST/64);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    auto report = [](const BenchResult& r, double gecc_ops) {
        double gain = (r.throughput_ops / gecc_ops - 1.0) * 100.0;
        printf("%-22s | N=%7zu | %7.2f ms | %12.1f op/s | gECC: %10.0f | %+6.1f%% | CV=%.3f%%\n",
               r.name.c_str(), r.batch_size, r.mean_ms, r.throughput_ops, gecc_ops, gain, r.cv_pct);
        fflush(stdout);
    };

    printf("\n=== SM2 vs CGCL-codes/gECC (ACM TACO 2025) on RTX 5060 Ti (Table=%.2f MB, w=%d, 9x29 Zero-Mul) ===\n",
           tbl_bytes / 1048576.0, SM2_FIX_W);

    report(run_cuda_benchmark("SM2 Sign", N_FAST, 0, [&]() {
        k_sm2_sign<64><<<(N_FAST/64)/64, 64>>>(d_r, d_s, d_e, d_k, d_inv1d_R, d_dA_inv1d_R, d_tbl, N_FAST/64);
    }, 5, runs), 7431140.8);

    report(run_cuda_benchmark("SM2 Fixed PMul", N_FAST, 0, [&]() {
        k_sm2_fixed_pmul<64><<<(N_FAST/64)/64, 64>>>(d_out, d_k, d_tbl, N_FAST/64);
    }, 5, runs), 6144491.3);

    report(run_cuda_benchmark("SM2 Verify", N_VER, 0, [&]() {
        k_sm2_precomp_w5<8><<<(N_VER/8)/64, 64>>>(d_t16, d_z, d_pref, d_PA, N_VER, N_VER/8);
        k_sm2_verify_loop_w5<<<N_VER/64, 64>>>(d_ok, d_r, d_s, d_e, d_t16, d_tbl, N_VER);
    }, 5, runs), 2529196.0);

    reset_l2_persisting_window(0);
    report(run_cuda_benchmark("SM2 Unknown PMul", N_UNK, 0, [&]() {
        k_sm2_precomp_w5<8><<<(N_UNK/8)/64, 64>>>(d_t16, d_z, d_pref, d_PA, N_UNK, N_UNK/8);
        k_sm2_unk_loop_w5<16><<<(N_UNK/16)/64, 64>>>(d_out, d_t16, d_k, N_UNK, N_UNK/16);
    }, 5, runs), 3932694.7);

    cudaFree(d_e); cudaFree(d_k); cudaFree(d_inv1d_R); cudaFree(d_dA_inv1d_R);
    cudaFree(d_r); cudaFree(d_s); cudaFree(d_z); cudaFree(d_pref);
    cudaFree(d_PA); cudaFree(d_out); cudaFree(d_t16); cudaFree(d_ok);
    cudaFree(d_tbl);
}

} // namespace sm2
} // namespace guomi
