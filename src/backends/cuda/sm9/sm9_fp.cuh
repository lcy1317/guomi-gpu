#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include "guomi_gpu/sm9.h"

namespace guomi {
namespace sm9 {

// ============================================================================
// GM/T 0044-2016 SM9_P256 Constants (32-bit little-endian limbs)
// ============================================================================
// t = 0x600000000058F98A
// q = 36*t^4 + 36*t^3 + 24*t^2 + 6*t + 1
// N = 36*t^4 + 36*t^3 + 18*t^2 + 6*t + 1

__device__ __constant__ uint32_t DC_Q[8] = {
    0xE351457Du, 0xE56F9B27u, 0x1A7AEEDBu, 0x21F2934Bu,
    0xF58EC745u, 0xD603AB4Fu, 0x02A3A6F1u, 0xB6400000u
};
__device__ __constant__ uint32_t DC_Q_R[8] = {
    0x1CAEBA83u, 0x1A9064D8u, 0xE5851124u, 0xDE0D6CB4u,
    0x0A7138BAu, 0x29FC54B0u, 0xFD5C590Eu, 0x49BFFFFFu
};
__device__ __constant__ uint32_t DC_Q_R2[8] = {
    0xB417E2D2u, 0x27DEA312u, 0xAE1A5D3Fu, 0x88F8105Fu,
    0xD6706E7Bu, 0xE479B522u, 0x56F62FBDu, 0x2EA795A6u
};
static constexpr uint32_t SM9_Q_INV32 = 0x2F2EE42Bu;

__device__ __constant__ uint32_t DC_N[8] = {
    0xD69ECF25u, 0xE56EE19Cu, 0x18EA8BEEu, 0x49F2934Bu,
    0xF58EC744u, 0xD603AB4Fu, 0x02A3A6F1u, 0xB6400000u
};
__device__ __constant__ uint32_t DC_N_R[8] = {
    0x296130DBu, 0x1A911E63u, 0xE7157411u, 0xB60D6CB4u,
    0x0A7138BBu, 0x29FC54B0u, 0xFD5C590Eu, 0x49BFFFFFu
};
__device__ __constant__ uint32_t DC_N_R2[8] = {
    0xCD750C35u, 0x7598CD79u, 0xBB6DAEABu, 0xE4A08110u,
    0x7D78A1F9u, 0xBFEE4BAEu, 0x63695D0Eu, 0x8894F5D1u
};
static constexpr uint32_t SM9_N_INV32 = 0x51974B53u;

// Frobenius & curve constants in Montgomery form (mod q)
__device__ __constant__ uint32_t DC_FROB_W1[8] = {
    0x4575299Fu, 0x1A98DFBDu, 0x245C54FDu, 0x9EC8547Bu,
    0x13DF846Cu, 0xF51F5EACu, 0xD5A16393u, 0x9EF74015u
};
__device__ __constant__ uint32_t DC_FROB_V1[8] = {
    0xCE4736CAu, 0xB626197Du, 0x57ED0186u, 0x08296B35u,
    0xFD91512Au, 0x9C705DB2u, 0x8601C992u, 0x1C753E74u
};
__device__ __constant__ uint32_t DC_FROB_W3[8] = {
    0x3EE72529u, 0x39B4EF0Fu, 0x08582782u, 0xDB043BF5u,
    0x54AC91E3u, 0xB8554AB0u, 0x5498CAB5u, 0x9848EEC2u
};
__device__ __constant__ uint32_t DC_FROB_V2[8] = {
    0x94E9C1C4u, 0x81054FCDu, 0x8CE2DF3Eu, 0x4C0E91CBu,
    0xE8AEDFB4u, 0x4877B452u, 0x8B491776u, 0x88F53E74u
};
__device__ __constant__ uint32_t DC_FROB_W5[8] = {
    0xDCC34107u, 0x048BAA79u, 0xFE76C161u, 0x5E2E7AC4u,
    0x365BD4BCu, 0x99399754u, 0x819B0E13u, 0xAF91AEACu
};
__device__ __constant__ uint32_t DC_INV_FROB_V1[8] = {
    0x4E6783B9u, 0x646A4B5Au, 0x8D980F9Du, 0xD5E4017Fu,
    0x0CDFE790u, 0x8D8BF6FDu, 0x775A8F7Bu, 0x2D4AC18Bu
};
__device__ __constant__ uint32_t DC_INV_FROB_W3[8] = {
    0xA46A2054u, 0xABBAAC18u, 0x1222C759u, 0x46EE5756u,
    0xA0E23561u, 0x1DAE609Fu, 0xAE0ADC3Cu, 0x1DF7113Du
};
__device__ __constant__ uint32_t DC_INV_FROB_V1_SQ[8] = {
    0x150A0EB3u, 0x2F4981AAu, 0xC28DED55u, 0x19C92815u,
    0xF7FD761Bu, 0x39934D9Cu, 0x7CA1DD5Fu, 0x99CAC18Bu
};
__device__ __constant__ uint32_t DC_FIVE_M[8] = {
    0xC8C71995u, 0xB9F2C1E8u, 0x46A377FCu, 0x125DF8F2u,
    0x49188D1Cu, 0x25E650D0u, 0xED866F63u, 0x043FFFFFu
};
// 3*b' where b'=5u => 15*u, so 15 in Montgomery form
// Also 1/2 in Montgomery form: (q+1)/2 * R mod q = (R + q)/2 if R odd
// We compute fp_half(a) directly in 1 shift + conditional add!

// ============================================================================
// Low-level PTX 256-bit Modular Arithmetic over SM9_Q (and generic mod)
// ============================================================================

__device__ __forceinline__ void u256_zero(U256& a) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) a.v[i] = 0u;
}

__device__ __forceinline__ void u256_copy(U256& dst, const U256& src) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst.v[i] = src.v[i];
}

__device__ __forceinline__ void u256_load_const(U256& dst, const uint32_t src[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst.v[i] = src[i];
}

__device__ __forceinline__ bool u256_is_zero(const U256& a) {
    uint32_t x = a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4] | a.v[5] | a.v[6] | a.v[7];
    return x == 0u;
}

__device__ __forceinline__ void fp_set_one(U256& a) {
    u256_load_const(a, DC_Q_R);
}

// Divergence-free modular addition: r = (a + b) mod Q
__device__ __forceinline__ void fp_add(U256& r, const U256& a, const U256& b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, carry;
    asm volatile(
        "add.cc.u32  %0, %9,  %17;\n\t"
        "addc.cc.u32 %1, %10, %18;\n\t"
        "addc.cc.u32 %2, %11, %19;\n\t"
        "addc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\t"
        "addc.cc.u32 %5, %14, %22;\n\t"
        "addc.cc.u32 %6, %15, %23;\n\t"
        "addc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0, 0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(carry)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7, borrow;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(borrow)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_Q[0]),"r"(DC_Q[1]),"r"(DC_Q[2]),"r"(DC_Q[3]),"r"(DC_Q[4]),"r"(DC_Q[5]),"r"(DC_Q[6]),"r"(DC_Q[7]),
          "r"(carry)
    );
    // borrow == 0xFFFFFFFF if (t + carry*2^256) < Q, else 0
    uint32_t m = borrow;
    r.v[0] = (t0 & m) | (s0 & ~m);
    r.v[1] = (t1 & m) | (s1 & ~m);
    r.v[2] = (t2 & m) | (s2 & ~m);
    r.v[3] = (t3 & m) | (s3 & ~m);
    r.v[4] = (t4 & m) | (s4 & ~m);
    r.v[5] = (t5 & m) | (s5 & ~m);
    r.v[6] = (t6 & m) | (s6 & ~m);
    r.v[7] = (t7 & m) | (s7 & ~m);
}

// Divergence-free modular subtraction: r = (a - b) mod Q
__device__ __forceinline__ void fp_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, borrow;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, 0, 0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(borrow)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    // If borrow == 0xFFFFFFFF, add Q
    uint32_t q0 = DC_Q[0] & borrow, q1 = DC_Q[1] & borrow, q2 = DC_Q[2] & borrow, q3 = DC_Q[3] & borrow;
    uint32_t q4 = DC_Q[4] & borrow, q5 = DC_Q[5] & borrow, q6 = DC_Q[6] & borrow, q7 = DC_Q[7] & borrow;
    asm volatile(
        "add.cc.u32  %0, %8,  %16;\n\t"
        "addc.cc.u32 %1, %9,  %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t"
        "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t"
        "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t"
        "addc.u32    %7, %15, %23;\n\t"
        : "=r"(r.v[0]),"=r"(r.v[1]),"=r"(r.v[2]),"=r"(r.v[3]),"=r"(r.v[4]),"=r"(r.v[5]),"=r"(r.v[6]),"=r"(r.v[7])
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(q0),"r"(q1),"r"(q2),"r"(q3),"r"(q4),"r"(q5),"r"(q6),"r"(q7)
    );
}

__device__ __forceinline__ void fp_neg(U256& r, const U256& a) {
    uint32_t nz = a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4] | a.v[5] | a.v[6] | a.v[7];
    uint32_t mask = (nz == 0u) ? 0u : 0xFFFFFFFFu;
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm volatile(
        "sub.cc.u32  %0, %8,  %16;\n\t"
        "subc.cc.u32 %1, %9,  %17;\n\t"
        "subc.cc.u32 %2, %10, %18;\n\t"
        "subc.cc.u32 %3, %11, %19;\n\t"
        "subc.cc.u32 %4, %12, %20;\n\t"
        "subc.cc.u32 %5, %13, %21;\n\t"
        "subc.cc.u32 %6, %14, %22;\n\t"
        "subc.u32    %7, %15, %23;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7)
        : "r"(DC_Q[0]),"r"(DC_Q[1]),"r"(DC_Q[2]),"r"(DC_Q[3]),"r"(DC_Q[4]),"r"(DC_Q[5]),"r"(DC_Q[6]),"r"(DC_Q[7]),
          "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7])
    );
    r.v[0] = t0 & mask; r.v[1] = t1 & mask; r.v[2] = t2 & mask; r.v[3] = t3 & mask;
    r.v[4] = t4 & mask; r.v[5] = t5 & mask; r.v[6] = t6 & mask; r.v[7] = t7 & mask;
}

__device__ __forceinline__ void fp_dbl(U256& r, const U256& a) { fp_add(r, a, a); }
__device__ __forceinline__ void fp_tpl(U256& r, const U256& a) { U256 t; fp_add(t, a, a); fp_add(r, t, a); }

// Fast exact halving: r = a / 2 mod Q
__device__ __forceinline__ void fp_half(U256& r, const U256& a) {
    uint32_t odd = -(a.v[0] & 1u);
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, carry;
    asm volatile(
        "add.cc.u32  %0, %9,  %17;\n\t"
        "addc.cc.u32 %1, %10, %18;\n\t"
        "addc.cc.u32 %2, %11, %19;\n\t"
        "addc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\t"
        "addc.cc.u32 %5, %14, %22;\n\t"
        "addc.cc.u32 %6, %15, %23;\n\t"
        "addc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0, 0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(carry)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(DC_Q[0]&odd),"r"(DC_Q[1]&odd),"r"(DC_Q[2]&odd),"r"(DC_Q[3]&odd),
          "r"(DC_Q[4]&odd),"r"(DC_Q[5]&odd),"r"(DC_Q[6]&odd),"r"(DC_Q[7]&odd)
    );
    r.v[0] = __funnelshift_r(t0, t1, 1);
    r.v[1] = __funnelshift_r(t1, t2, 1);
    r.v[2] = __funnelshift_r(t2, t3, 1);
    r.v[3] = __funnelshift_r(t3, t4, 1);
    r.v[4] = __funnelshift_r(t4, t5, 1);
    r.v[5] = __funnelshift_r(t5, t6, 1);
    r.v[6] = __funnelshift_r(t6, t7, 1);
    r.v[7] = __funnelshift_r(t7, carry, 1);
}

// Carry-safe PTX CIOS Montgomery multiplication: r = a * b * R^{-1} mod MOD
template<bool USE_N = false>
__device__ __forceinline__ void mont_mul_ptx(U256& r, const U256& a, const U256& b) {
    const uint32_t* M = USE_N ? DC_N : DC_Q;
    const uint32_t INV32 = USE_N ? SM9_N_INV32 : SM9_Q_INV32;
    uint32_t t0=0, t1=0, t2=0, t3=0, t4=0, t5=0, t6=0, t7=0, t8=0, t9=0;
    uint32_t m0 = M[0], m1 = M[1], m2 = M[2], m3 = M[3], m4 = M[4], m5 = M[5], m6 = M[6], m7 = M[7];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t ai = a.v[i];
        // Step 1: t += ai * b (lo halves then hi halves)
        asm volatile(
            "mad.lo.cc.u32  %0, %10, %11, %0;\n\t"
            "madc.lo.cc.u32 %1, %10, %12, %1;\n\t"
            "madc.lo.cc.u32 %2, %10, %13, %2;\n\t"
            "madc.lo.cc.u32 %3, %10, %14, %3;\n\t"
            "madc.lo.cc.u32 %4, %10, %15, %4;\n\t"
            "madc.lo.cc.u32 %5, %10, %16, %5;\n\t"
            "madc.lo.cc.u32 %6, %10, %17, %6;\n\t"
            "madc.lo.cc.u32 %7, %10, %18, %7;\n\t"
            "addc.cc.u32    %8, %8, 0;\n\t"
            "addc.u32       %9, %9, 0;\n\t"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9)
            : "r"(ai), "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7])
        );
        asm volatile(
            "mad.hi.cc.u32  %0, %9, %10, %0;\n\t"
            "madc.hi.cc.u32 %1, %9, %11, %1;\n\t"
            "madc.hi.cc.u32 %2, %9, %12, %2;\n\t"
            "madc.hi.cc.u32 %3, %9, %13, %3;\n\t"
            "madc.hi.cc.u32 %4, %9, %14, %4;\n\t"
            "madc.hi.cc.u32 %5, %9, %15, %5;\n\t"
            "madc.hi.cc.u32 %6, %9, %16, %6;\n\t"
            "madc.hi.cc.u32 %7, %9, %17, %7;\n\t"
            "addc.u32       %8, %8, 0;\n\t"
            : "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9)
            : "r"(ai), "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7])
        );
        // Step 2: u = t0 * INV32; t = (t + u * M) >> 32
        uint32_t u = t0 * INV32;
        uint32_t dummy;
        asm volatile(
            "mad.lo.cc.u32  %9, %10, %11, %0;\n\t"
            "madc.lo.cc.u32 %1, %10, %12, %1;\n\t"
            "madc.lo.cc.u32 %2, %10, %13, %2;\n\t"
            "madc.lo.cc.u32 %3, %10, %14, %3;\n\t"
            "madc.lo.cc.u32 %4, %10, %15, %4;\n\t"
            "madc.lo.cc.u32 %5, %10, %16, %5;\n\t"
            "madc.lo.cc.u32 %6, %10, %17, %6;\n\t"
            "madc.lo.cc.u32 %7, %10, %18, %7;\n\t"
            "addc.cc.u32    %8, %8, 0;\n\t"
            "addc.u32       %0, %19, 0;\n\t"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "=r"(dummy)
            : "r"(u), "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7), "r"(t9)
        );
        t9 = t0; // carry propagated from t9
        asm volatile(
            "mad.hi.cc.u32  %0, %9, %10, %0;\n\t"
            "madc.hi.cc.u32 %1, %9, %11, %1;\n\t"
            "madc.hi.cc.u32 %2, %9, %12, %2;\n\t"
            "madc.hi.cc.u32 %3, %9, %13, %3;\n\t"
            "madc.hi.cc.u32 %4, %9, %14, %4;\n\t"
            "madc.hi.cc.u32 %5, %9, %15, %5;\n\t"
            "madc.hi.cc.u32 %6, %9, %16, %6;\n\t"
            "madc.hi.cc.u32 %7, %9, %17, %7;\n\t"
            "addc.u32       %8, %8, 0;\n\t"
            : "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9)
            : "r"(u), "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7)
        );
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t8; t8 = t9; t9 = 0;
    }

    // Final conditional subtraction: if (t8 != 0 || t >= M) t -= M
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7, borrow;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(borrow)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),
          "r"(t8)
    );
    uint32_t mask = borrow; // 0xFFFFFFFF if (t + t8*2^256) < M, else 0
    r.v[0] = (t0 & mask) | (s0 & ~mask);
    r.v[1] = (t1 & mask) | (s1 & ~mask);
    r.v[2] = (t2 & mask) | (s2 & ~mask);
    r.v[3] = (t3 & mask) | (s3 & ~mask);
    r.v[4] = (t4 & mask) | (s4 & ~mask);
    r.v[5] = (t5 & mask) | (s5 & ~mask);
    r.v[6] = (t6 & mask) | (s6 & ~mask);
    r.v[7] = (t7 & mask) | (s7 & ~mask);
}

// ============================================================================
// Pure-PTX 8x32 Comba MAD96 + Lazy U544 Extension Tower Engine (v4.0!)
// RTX 5060 Ti (sm_120): fp_mul 19.88 G/s, fp2_mul 7.24 G/s, fp2_sqr 8.90 G/s, fp6_mul 1,086+ M/s!
// ============================================================================
struct U512 { uint32_t v[16]; };
struct U544 { uint32_t v[16]; int32_t hi; };
struct Fp2Dbl { U512 c0, c1; };
struct Fp2Dbl544 { U544 c0, c1; };

__device__ static constexpr uint32_t SM9_Qx2[9] = {
    0xC6A28AFAu, 0xCADF364Fu, 0x34F5DDB7u, 0x43E52696u,
    0xEB1D8E8Au, 0xAC07569Fu, 0x05474DE3u, 0x6C800000u, 0x00000001u
};
__device__ static constexpr uint32_t SM9_Qx4[9] = {
    0x8D4515F4u, 0x95BE6C9Fu, 0x69EBBB6Fu, 0x87CA4D2Cu,
    0xD63B1D14u, 0x580EAD3Fu, 0x0A8E9BC7u, 0xD9000000u, 0x00000002u
};
__device__ static constexpr uint32_t SM9_Qx8[9] = {
    0x1A8A2BE8u, 0x2B7CD93Fu, 0xD3D776DFu, 0x0F949A58u,
    0xAC763A29u, 0xB01D5A7Fu, 0x151D378Eu, 0xB2000000u, 0x00000005u
};
__device__ static constexpr uint32_t SM9_Qx16[9] = {
    0x351457D0u, 0x56F9B27Eu, 0xA7AEEDBEu, 0x1F2934B1u,
    0x58EC7452u, 0x603AB4FFu, 0x2A3A6F1Du, 0x64000000u, 0x0000000Bu
};
static constexpr uint32_t SM9_Q_BARRETT_LO = 0x67980E09u; // floor(2^64 / (Q[7]+1)) - 2^32

#define SM9_MAD96(lo, mid, hi, x, y) asm volatile( \
    "mad.lo.cc.u32  %0, %3, %4, %0;\n\t" \
    "madc.hi.cc.u32 %1, %3, %4, %1;\n\t" \
    "addc.u32       %2, %2, 0;\n\t" \
    : "+r"(lo), "+r"(mid), "+r"(hi) : "r"(x), "r"(y))

#define SM9_ADD96(lo, mid, hi, x) asm volatile( \
    "add.cc.u32  %0, %0, %3;\n\t" \
    "addc.cc.u32 %1, %1, 0;\n\t" \
    "addc.u32    %2, %2, 0;\n\t" \
    : "+r"(lo), "+r"(mid), "+r"(hi) : "r"(x))

// v8.0 Interleaved Dual-Chain ILP=2 Comba 8x32 -> 512 multiply (2 independent products in lockstep!)
__device__ __forceinline__ void fp_mul_u512_x2(
    U512& r1, const U256& a1, const U256& b1,
    U512& r2, const U256& a2, const U256& b2)
{
    uint32_t l1=0, m1=0, h1=0, l2=0, m2=0, h2=0;
    #define ST2(i, j) \
        SM9_MAD96(l1, m1, h1, a1.v[i], b1.v[j]); \
        SM9_MAD96(l2, m2, h2, a2.v[i], b2.v[j]);
    #define FN2(k) \
        r1.v[k] = l1; l1 = m1; m1 = h1; h1 = 0; \
        r2.v[k] = l2; l2 = m2; m2 = h2; h2 = 0;
    ST2(0,0); FN2(0);
    ST2(0,1); ST2(1,0); FN2(1);
    ST2(0,2); ST2(1,1); ST2(2,0); FN2(2);
    ST2(0,3); ST2(1,2); ST2(2,1); ST2(3,0); FN2(3);
    ST2(0,4); ST2(1,3); ST2(2,2); ST2(3,1); ST2(4,0); FN2(4);
    ST2(0,5); ST2(1,4); ST2(2,3); ST2(3,2); ST2(4,1); ST2(5,0); FN2(5);
    ST2(0,6); ST2(1,5); ST2(2,4); ST2(3,3); ST2(4,2); ST2(5,1); ST2(6,0); FN2(6);
    ST2(0,7); ST2(1,6); ST2(2,5); ST2(3,4); ST2(4,3); ST2(5,2); ST2(6,1); ST2(7,0); FN2(7);
    ST2(1,7); ST2(2,6); ST2(3,5); ST2(4,4); ST2(5,3); ST2(6,2); ST2(7,1); FN2(8);
    ST2(2,7); ST2(3,6); ST2(4,5); ST2(5,4); ST2(6,3); ST2(7,2); FN2(9);
    ST2(3,7); ST2(4,6); ST2(5,5); ST2(6,4); ST2(7,3); FN2(10);
    ST2(4,7); ST2(5,6); ST2(6,5); ST2(7,4); FN2(11);
    ST2(5,7); ST2(6,6); ST2(7,5); FN2(12);
    ST2(6,7); ST2(7,6); FN2(13);
    ST2(7,7); FN2(14);
    r1.v[15] = l1; r2.v[15] = l2;
    #undef ST2
    #undef FN2
}

// Comba 8x32 -> 512 multiply (64 MAD96s, 3-reg accumulator!)
__device__ __forceinline__ void fp_mul_u512(U512& s, const U256& a, const U256& b) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7];
    uint32_t b0=b.v[0],b1=b.v[1],b2=b.v[2],b3=b.v[3],b4=b.v[4],b5=b.v[5],b6=b.v[6],b7=b.v[7];
    uint32_t lo=0, mid=0, hi=0;
    #define STEP(idx) s.v[idx] = lo; lo = mid; mid = hi; hi = 0;
    SM9_MAD96(lo,mid,hi,a0,b0); STEP(0);
    SM9_MAD96(lo,mid,hi,a0,b1); SM9_MAD96(lo,mid,hi,a1,b0); STEP(1);
    SM9_MAD96(lo,mid,hi,a0,b2); SM9_MAD96(lo,mid,hi,a1,b1); SM9_MAD96(lo,mid,hi,a2,b0); STEP(2);
    SM9_MAD96(lo,mid,hi,a0,b3); SM9_MAD96(lo,mid,hi,a1,b2); SM9_MAD96(lo,mid,hi,a2,b1); SM9_MAD96(lo,mid,hi,a3,b0); STEP(3);
    SM9_MAD96(lo,mid,hi,a0,b4); SM9_MAD96(lo,mid,hi,a1,b3); SM9_MAD96(lo,mid,hi,a2,b2); SM9_MAD96(lo,mid,hi,a3,b1); SM9_MAD96(lo,mid,hi,a4,b0); STEP(4);
    SM9_MAD96(lo,mid,hi,a0,b5); SM9_MAD96(lo,mid,hi,a1,b4); SM9_MAD96(lo,mid,hi,a2,b3); SM9_MAD96(lo,mid,hi,a3,b2); SM9_MAD96(lo,mid,hi,a4,b1); SM9_MAD96(lo,mid,hi,a5,b0); STEP(5);
    SM9_MAD96(lo,mid,hi,a0,b6); SM9_MAD96(lo,mid,hi,a1,b5); SM9_MAD96(lo,mid,hi,a2,b4); SM9_MAD96(lo,mid,hi,a3,b3); SM9_MAD96(lo,mid,hi,a4,b2); SM9_MAD96(lo,mid,hi,a5,b1); SM9_MAD96(lo,mid,hi,a6,b0); STEP(6);
    SM9_MAD96(lo,mid,hi,a0,b7); SM9_MAD96(lo,mid,hi,a1,b6); SM9_MAD96(lo,mid,hi,a2,b5); SM9_MAD96(lo,mid,hi,a3,b4); SM9_MAD96(lo,mid,hi,a4,b3); SM9_MAD96(lo,mid,hi,a5,b2); SM9_MAD96(lo,mid,hi,a6,b1); SM9_MAD96(lo,mid,hi,a7,b0); STEP(7);
    SM9_MAD96(lo,mid,hi,a1,b7); SM9_MAD96(lo,mid,hi,a2,b6); SM9_MAD96(lo,mid,hi,a3,b5); SM9_MAD96(lo,mid,hi,a4,b4); SM9_MAD96(lo,mid,hi,a5,b3); SM9_MAD96(lo,mid,hi,a6,b2); SM9_MAD96(lo,mid,hi,a7,b1); STEP(8);
    SM9_MAD96(lo,mid,hi,a2,b7); SM9_MAD96(lo,mid,hi,a3,b6); SM9_MAD96(lo,mid,hi,a4,b5); SM9_MAD96(lo,mid,hi,a5,b4); SM9_MAD96(lo,mid,hi,a6,b3); SM9_MAD96(lo,mid,hi,a7,b2); STEP(9);
    SM9_MAD96(lo,mid,hi,a3,b7); SM9_MAD96(lo,mid,hi,a4,b6); SM9_MAD96(lo,mid,hi,a5,b5); SM9_MAD96(lo,mid,hi,a6,b4); SM9_MAD96(lo,mid,hi,a7,b3); STEP(10);
    SM9_MAD96(lo,mid,hi,a4,b7); SM9_MAD96(lo,mid,hi,a5,b6); SM9_MAD96(lo,mid,hi,a6,b5); SM9_MAD96(lo,mid,hi,a7,b4); STEP(11);
    SM9_MAD96(lo,mid,hi,a5,b7); SM9_MAD96(lo,mid,hi,a6,b6); SM9_MAD96(lo,mid,hi,a7,b5); STEP(12);
    SM9_MAD96(lo,mid,hi,a6,b7); SM9_MAD96(lo,mid,hi,a7,b6); STEP(13);
    SM9_MAD96(lo,mid,hi,a7,b7); STEP(14);
    s.v[15] = lo;
    #undef STEP
}

// Comba 8x32 -> 512 squaring (ONLY 36 products!)
__device__ __forceinline__ void fp_sqr_u512(U512& s, const U256& a) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7];
    uint32_t lo=0, mid=0, hi=0;
    #define STEP(idx) s.v[idx] = lo; lo = mid; mid = hi; hi = 0;
    SM9_MAD96(lo,mid,hi,a0,a1); STEP(1);
    SM9_MAD96(lo,mid,hi,a0,a2); STEP(2);
    SM9_MAD96(lo,mid,hi,a0,a3); SM9_MAD96(lo,mid,hi,a1,a2); STEP(3);
    SM9_MAD96(lo,mid,hi,a0,a4); SM9_MAD96(lo,mid,hi,a1,a3); STEP(4);
    SM9_MAD96(lo,mid,hi,a0,a5); SM9_MAD96(lo,mid,hi,a1,a4); SM9_MAD96(lo,mid,hi,a2,a3); STEP(5);
    SM9_MAD96(lo,mid,hi,a0,a6); SM9_MAD96(lo,mid,hi,a1,a5); SM9_MAD96(lo,mid,hi,a2,a4); STEP(6);
    SM9_MAD96(lo,mid,hi,a0,a7); SM9_MAD96(lo,mid,hi,a1,a6); SM9_MAD96(lo,mid,hi,a2,a5); SM9_MAD96(lo,mid,hi,a3,a4); STEP(7);
    SM9_MAD96(lo,mid,hi,a1,a7); SM9_MAD96(lo,mid,hi,a2,a6); SM9_MAD96(lo,mid,hi,a3,a5); STEP(8);
    SM9_MAD96(lo,mid,hi,a2,a7); SM9_MAD96(lo,mid,hi,a3,a6); SM9_MAD96(lo,mid,hi,a4,a5); STEP(9);
    SM9_MAD96(lo,mid,hi,a3,a7); SM9_MAD96(lo,mid,hi,a4,a6); STEP(10);
    SM9_MAD96(lo,mid,hi,a4,a7); SM9_MAD96(lo,mid,hi,a5,a6); STEP(11);
    SM9_MAD96(lo,mid,hi,a5,a7); STEP(12);
    SM9_MAD96(lo,mid,hi,a6,a7); STEP(13);
    s.v[14] = lo;
    #undef STEP
    s.v[15] = s.v[14] >> 31;
    #pragma unroll
    for (int i = 14; i >= 2; --i) s.v[i] = __funnelshift_l(s.v[i-1], s.v[i], 1);
    s.v[1] <<= 1;
    asm volatile(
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

// v11.0 Interleaved Dual-Chain ILP=2 Comba 8x32 -> 512 squaring (2 independent squares in lockstep!)
__device__ __forceinline__ void fp_sqr_u512_x2(U512& s1, const U256& a, U512& s2, const U256& b) {
    uint32_t l1=0, m1=0, h1=0, l2=0, m2=0, h2=0;
    #define SQ2(i, j) \
        SM9_MAD96(l1, m1, h1, a.v[i], a.v[j]); \
        SM9_MAD96(l2, m2, h2, b.v[i], b.v[j]);
    #define SN2(k) \
        s1.v[k] = l1; l1 = m1; m1 = h1; h1 = 0; \
        s2.v[k] = l2; l2 = m2; m2 = h2; h2 = 0;
    SQ2(0,1); SN2(1);
    SQ2(0,2); SN2(2);
    SQ2(0,3); SQ2(1,2); SN2(3);
    SQ2(0,4); SQ2(1,3); SN2(4);
    SQ2(0,5); SQ2(1,4); SQ2(2,3); SN2(5);
    SQ2(0,6); SQ2(1,5); SQ2(2,4); SN2(6);
    SQ2(0,7); SQ2(1,6); SQ2(2,5); SQ2(3,4); SN2(7);
    SQ2(1,7); SQ2(2,6); SQ2(3,5); SN2(8);
    SQ2(2,7); SQ2(3,6); SQ2(4,5); SN2(9);
    SQ2(3,7); SQ2(4,6); SN2(10);
    SQ2(4,7); SQ2(5,6); SN2(11);
    SQ2(5,7); SN2(12);
    SQ2(6,7); SN2(13);
    s1.v[14] = l1; s2.v[14] = l2;
    #undef SQ2
    #undef SN2
    s1.v[15] = s1.v[14] >> 31; s2.v[15] = s2.v[14] >> 31;
    #pragma unroll
    for (int i = 14; i >= 2; --i) {
        s1.v[i] = __funnelshift_l(s1.v[i-1], s1.v[i], 1);
        s2.v[i] = __funnelshift_l(s2.v[i-1], s2.v[i], 1);
    }
    s1.v[1] <<= 1; s2.v[1] <<= 1;
    asm volatile(
        "mul.lo.u32     %0,  %16, %16;\n\t"     "mad.hi.cc.u32  %1,  %16, %16, %1;\n\t"
        "madc.lo.cc.u32 %2,  %17, %17, %2;\n\t" "madc.hi.cc.u32 %3,  %17, %17, %3;\n\t"
        "madc.lo.cc.u32 %4,  %18, %18, %4;\n\t" "madc.hi.cc.u32 %5,  %18, %18, %5;\n\t"
        "madc.lo.cc.u32 %6,  %19, %19, %6;\n\t" "madc.hi.cc.u32 %7,  %19, %19, %7;\n\t"
        "madc.lo.cc.u32 %8,  %20, %20, %8;\n\t" "madc.hi.cc.u32 %9,  %20, %20, %9;\n\t"
        "madc.lo.cc.u32 %10, %21, %21, %10;\n\t" "madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
        "madc.lo.cc.u32 %12, %22, %22, %12;\n\t" "madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
        "madc.lo.cc.u32 %14, %23, %23, %14;\n\t" "madc.hi.u32    %15, %23, %23, %15;\n\t"
        : "=r"(s1.v[0]),"+r"(s1.v[1]),"+r"(s1.v[2]),"+r"(s1.v[3]),"+r"(s1.v[4]),"+r"(s1.v[5]),"+r"(s1.v[6]),"+r"(s1.v[7]),
          "+r"(s1.v[8]),"+r"(s1.v[9]),"+r"(s1.v[10]),"+r"(s1.v[11]),"+r"(s1.v[12]),"+r"(s1.v[13]),"+r"(s1.v[14]),"+r"(s1.v[15])
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7])
    );
    asm volatile(
        "mul.lo.u32     %0,  %16, %16;\n\t"     "mad.hi.cc.u32  %1,  %16, %16, %1;\n\t"
        "madc.lo.cc.u32 %2,  %17, %17, %2;\n\t" "madc.hi.cc.u32 %3,  %17, %17, %3;\n\t"
        "madc.lo.cc.u32 %4,  %18, %18, %4;\n\t" "madc.hi.cc.u32 %5,  %18, %18, %5;\n\t"
        "madc.lo.cc.u32 %6,  %19, %19, %6;\n\t" "madc.hi.cc.u32 %7,  %19, %19, %7;\n\t"
        "madc.lo.cc.u32 %8,  %20, %20, %8;\n\t" "madc.hi.cc.u32 %9,  %20, %20, %9;\n\t"
        "madc.lo.cc.u32 %10, %21, %21, %10;\n\t" "madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
        "madc.lo.cc.u32 %12, %22, %22, %12;\n\t" "madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
        "madc.lo.cc.u32 %14, %23, %23, %14;\n\t" "madc.hi.u32    %15, %23, %23, %15;\n\t"
        : "=r"(s2.v[0]),"+r"(s2.v[1]),"+r"(s2.v[2]),"+r"(s2.v[3]),"+r"(s2.v[4]),"+r"(s2.v[5]),"+r"(s2.v[6]),"+r"(s2.v[7]),
          "+r"(s2.v[8]),"+r"(s2.v[9]),"+r"(s2.v[10]),"+r"(s2.v[11]),"+r"(s2.v[12]),"+r"(s2.v[13]),"+r"(s2.v[14]),"+r"(s2.v[15])
        : "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
}

// v11.0 Interleaved Dual-Chain ILP=2 Comba mul (a*b) + sqr (c^2) in lockstep!
__device__ __forceinline__ void fp_mul_sqr_u512_x2(
    U512& p1, const U256& a, const U256& b, U512& p2, const U256& c)
{
    uint32_t l1=0, m1=0, h1=0, l2=0, m2=0, h2=0;
    #define M1(i, j) SM9_MAD96(l1, m1, h1, a.v[i], b.v[j])
    #define S2(i, j) SM9_MAD96(l2, m2, h2, c.v[i], c.v[j])
    #define F1(k) p1.v[k] = l1; l1 = m1; m1 = h1; h1 = 0
    #define F2(k) p2.v[k] = l2; l2 = m2; m2 = h2; h2 = 0
    M1(0,0); F1(0);
    M1(0,1); S2(0,1); M1(1,0); F1(1); F2(1);
    M1(0,2); S2(0,2); M1(1,1); M1(2,0); F1(2); F2(2);
    M1(0,3); S2(0,3); M1(1,2); S2(1,2); M1(2,1); M1(3,0); F1(3); F2(3);
    M1(0,4); S2(0,4); M1(1,3); S2(1,3); M1(2,2); M1(3,1); M1(4,0); F1(4); F2(4);
    M1(0,5); S2(0,5); M1(1,4); S2(1,4); M1(2,3); S2(2,3); M1(3,2); M1(4,1); M1(5,0); F1(5); F2(5);
    M1(0,6); S2(0,6); M1(1,5); S2(1,5); M1(2,4); S2(2,4); M1(3,3); M1(4,2); M1(5,1); M1(6,0); F1(6); F2(6);
    M1(0,7); S2(0,7); M1(1,6); S2(1,6); M1(2,5); S2(2,5); M1(3,4); S2(3,4); M1(4,3); M1(5,2); M1(6,1); M1(7,0); F1(7); F2(7);
    M1(1,7); S2(1,7); M1(2,6); S2(2,6); M1(3,5); S2(3,5); M1(4,4); M1(5,3); M1(6,2); M1(7,1); F1(8); F2(8);
    M1(2,7); S2(2,7); M1(3,6); S2(3,6); M1(4,5); S2(4,5); M1(5,4); M1(6,3); M1(7,2); F1(9); F2(9);
    M1(3,7); S2(3,7); M1(4,6); S2(4,6); M1(5,5); M1(6,4); M1(7,3); F1(10); F2(10);
    M1(4,7); S2(4,7); M1(5,6); S2(5,6); M1(6,5); M1(7,4); F1(11); F2(11);
    M1(5,7); S2(5,7); M1(6,6); M1(7,5); F1(12); F2(12);
    M1(6,7); S2(6,7); M1(7,6); F1(13); F2(13);
    M1(7,7); F1(14);
    p1.v[15] = l1; p2.v[14] = l2;
    #undef M1
    #undef S2
    #undef F1
    #undef F2
    p2.v[15] = p2.v[14] >> 31;
    #pragma unroll
    for (int i = 14; i >= 2; --i) p2.v[i] = __funnelshift_l(p2.v[i-1], p2.v[i], 1);
    p2.v[1] <<= 1;
    asm volatile(
        "mul.lo.u32     %0,  %16, %16;\n\t"     "mad.hi.cc.u32  %1,  %16, %16, %1;\n\t"
        "madc.lo.cc.u32 %2,  %17, %17, %2;\n\t" "madc.hi.cc.u32 %3,  %17, %17, %3;\n\t"
        "madc.lo.cc.u32 %4,  %18, %18, %4;\n\t" "madc.hi.cc.u32 %5,  %18, %18, %5;\n\t"
        "madc.lo.cc.u32 %6,  %19, %19, %6;\n\t" "madc.hi.cc.u32 %7,  %19, %19, %7;\n\t"
        "madc.lo.cc.u32 %8,  %20, %20, %8;\n\t" "madc.hi.cc.u32 %9,  %20, %20, %9;\n\t"
        "madc.lo.cc.u32 %10, %21, %21, %10;\n\t" "madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
        "madc.lo.cc.u32 %12, %22, %22, %12;\n\t" "madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
        "madc.lo.cc.u32 %14, %23, %23, %14;\n\t" "madc.hi.u32    %15, %23, %23, %15;\n\t"
        : "=r"(p2.v[0]),"+r"(p2.v[1]),"+r"(p2.v[2]),"+r"(p2.v[3]),"+r"(p2.v[4]),"+r"(p2.v[5]),"+r"(p2.v[6]),"+r"(p2.v[7]),
          "+r"(p2.v[8]),"+r"(p2.v[9]),"+r"(p2.v[10]),"+r"(p2.v[11]),"+r"(p2.v[12]),"+r"(p2.v[13]),"+r"(p2.v[14]),"+r"(p2.v[15])
        : "r"(c.v[0]),"r"(c.v[1]),"r"(c.v[2]),"r"(c.v[3]),"r"(c.v[4]),"r"(c.v[5]),"r"(c.v[6]),"r"(c.v[7])
    );
}

// Comba Montgomery Reduction of U512 T in [0, M*2^256) -> r = T * R^{-1} mod M in [0, M-1]
template<bool USE_N = false>
__device__ __forceinline__ void mont_red_u512_comba(U256& r, const U512& T) {
    const uint32_t* M = USE_N ? DC_N : DC_Q;
    const uint32_t INV32 = USE_N ? SM9_N_INV32 : SM9_Q_INV32;
    uint32_t m0=M[0], m1=M[1], m2=M[2], m3=M[3], m4=M[4], m5=M[5], m6=M[6], m7=M[7];
    uint32_t lo=T.v[0], mid=0, hi=0;
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    #define SHIFT() lo = mid; mid = hi; hi = 0;
    u0 = lo * INV32; SM9_MAD96(lo,mid,hi,u0,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[1]); SM9_MAD96(lo,mid,hi,u0,m1);
    u1 = lo * INV32; SM9_MAD96(lo,mid,hi,u1,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[2]); SM9_MAD96(lo,mid,hi,u0,m2); SM9_MAD96(lo,mid,hi,u1,m1);
    u2 = lo * INV32; SM9_MAD96(lo,mid,hi,u2,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[3]); SM9_MAD96(lo,mid,hi,u0,m3); SM9_MAD96(lo,mid,hi,u1,m2); SM9_MAD96(lo,mid,hi,u2,m1);
    u3 = lo * INV32; SM9_MAD96(lo,mid,hi,u3,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[4]); SM9_MAD96(lo,mid,hi,u0,m4); SM9_MAD96(lo,mid,hi,u1,m3); SM9_MAD96(lo,mid,hi,u2,m2); SM9_MAD96(lo,mid,hi,u3,m1);
    u4 = lo * INV32; SM9_MAD96(lo,mid,hi,u4,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[5]); SM9_MAD96(lo,mid,hi,u0,m5); SM9_MAD96(lo,mid,hi,u1,m4); SM9_MAD96(lo,mid,hi,u2,m3); SM9_MAD96(lo,mid,hi,u3,m2); SM9_MAD96(lo,mid,hi,u4,m1);
    u5 = lo * INV32; SM9_MAD96(lo,mid,hi,u5,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[6]); SM9_MAD96(lo,mid,hi,u0,m6); SM9_MAD96(lo,mid,hi,u1,m5); SM9_MAD96(lo,mid,hi,u2,m4); SM9_MAD96(lo,mid,hi,u3,m3); SM9_MAD96(lo,mid,hi,u4,m2); SM9_MAD96(lo,mid,hi,u5,m1);
    u6 = lo * INV32; SM9_MAD96(lo,mid,hi,u6,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[7]); SM9_MAD96(lo,mid,hi,u0,m7); SM9_MAD96(lo,mid,hi,u1,m6); SM9_MAD96(lo,mid,hi,u2,m5); SM9_MAD96(lo,mid,hi,u3,m4); SM9_MAD96(lo,mid,hi,u4,m3); SM9_MAD96(lo,mid,hi,u5,m2); SM9_MAD96(lo,mid,hi,u6,m1);
    u7 = lo * INV32; SM9_MAD96(lo,mid,hi,u7,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[8]);  SM9_MAD96(lo,mid,hi,u1,m7); SM9_MAD96(lo,mid,hi,u2,m6); SM9_MAD96(lo,mid,hi,u3,m5); SM9_MAD96(lo,mid,hi,u4,m4); SM9_MAD96(lo,mid,hi,u5,m3); SM9_MAD96(lo,mid,hi,u6,m2); SM9_MAD96(lo,mid,hi,u7,m1); t0 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[9]);  SM9_MAD96(lo,mid,hi,u2,m7); SM9_MAD96(lo,mid,hi,u3,m6); SM9_MAD96(lo,mid,hi,u4,m5); SM9_MAD96(lo,mid,hi,u5,m4); SM9_MAD96(lo,mid,hi,u6,m3); SM9_MAD96(lo,mid,hi,u7,m2); t1 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[10]); SM9_MAD96(lo,mid,hi,u3,m7); SM9_MAD96(lo,mid,hi,u4,m6); SM9_MAD96(lo,mid,hi,u5,m5); SM9_MAD96(lo,mid,hi,u6,m4); SM9_MAD96(lo,mid,hi,u7,m3); t2 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[11]); SM9_MAD96(lo,mid,hi,u4,m7); SM9_MAD96(lo,mid,hi,u5,m6); SM9_MAD96(lo,mid,hi,u6,m5); SM9_MAD96(lo,mid,hi,u7,m4); t3 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[12]); SM9_MAD96(lo,mid,hi,u5,m7); SM9_MAD96(lo,mid,hi,u6,m6); SM9_MAD96(lo,mid,hi,u7,m5); t4 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[13]); SM9_MAD96(lo,mid,hi,u6,m7); SM9_MAD96(lo,mid,hi,u7,m6); t5 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[14]); SM9_MAD96(lo,mid,hi,u7,m7); t6 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[15]); t7 = lo; SHIFT();
    #undef SHIFT
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(lo)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}
__device__ __forceinline__ void fp_mont_red_u512(U256& r, const U512& T) {
    mont_red_u512_comba<false>(r, T);
}

// v11.0 Interleaved Dual-Chain ILP=2 Comba Montgomery Reduction (shares m0..m7 across both chains!)
__device__ __forceinline__ void mont_red_u512_comba_x2(
    U256& r1, const U512& T1, U256& r2, const U512& T2)
{
    uint32_t m0=DC_Q[0], m1=DC_Q[1], m2=DC_Q[2], m3=DC_Q[3];
    uint32_t m4=DC_Q[4], m5=DC_Q[5], m6=DC_Q[6], m7=DC_Q[7];
    uint32_t lo1=T1.v[0], mid1=0, hi1=0, lo2=T2.v[0], mid2=0, hi2=0;
    uint32_t u1_0,u1_1,u1_2,u1_3,u1_4,u1_5,u1_6,u1_7;
    uint32_t u2_0,u2_1,u2_2,u2_3,u2_4,u2_5,u2_6,u2_7;
    uint32_t t1_0,t1_1,t1_2,t1_3,t1_4,t1_5,t1_6,t1_7;
    uint32_t t2_0,t2_1,t2_2,t2_3,t2_4,t2_5,t2_6,t2_7;
    #define SH2() lo1=mid1; mid1=hi1; hi1=0; lo2=mid2; mid2=hi2; hi2=0;
    #define MD2(ua, ub, mv) SM9_MAD96(lo1,mid1,hi1,ua,mv); SM9_MAD96(lo2,mid2,hi2,ub,mv);
    #define AD2(k) SM9_ADD96(lo1,mid1,hi1,T1.v[k]); SM9_ADD96(lo2,mid2,hi2,T2.v[k]);
    u1_0 = lo1 * SM9_Q_INV32; u2_0 = lo2 * SM9_Q_INV32; MD2(u1_0,u2_0,m0); SH2();
    AD2(1); MD2(u1_0,u2_0,m1);
    u1_1 = lo1 * SM9_Q_INV32; u2_1 = lo2 * SM9_Q_INV32; MD2(u1_1,u2_1,m0); SH2();
    AD2(2); MD2(u1_0,u2_0,m2); MD2(u1_1,u2_1,m1);
    u1_2 = lo1 * SM9_Q_INV32; u2_2 = lo2 * SM9_Q_INV32; MD2(u1_2,u2_2,m0); SH2();
    AD2(3); MD2(u1_0,u2_0,m3); MD2(u1_1,u2_1,m2); MD2(u1_2,u2_2,m1);
    u1_3 = lo1 * SM9_Q_INV32; u2_3 = lo2 * SM9_Q_INV32; MD2(u1_3,u2_3,m0); SH2();
    AD2(4); MD2(u1_0,u2_0,m4); MD2(u1_1,u2_1,m3); MD2(u1_2,u2_2,m2); MD2(u1_3,u2_3,m1);
    u1_4 = lo1 * SM9_Q_INV32; u2_4 = lo2 * SM9_Q_INV32; MD2(u1_4,u2_4,m0); SH2();
    AD2(5); MD2(u1_0,u2_0,m5); MD2(u1_1,u2_1,m4); MD2(u1_2,u2_2,m3); MD2(u1_3,u2_3,m2); MD2(u1_4,u2_4,m1);
    u1_5 = lo1 * SM9_Q_INV32; u2_5 = lo2 * SM9_Q_INV32; MD2(u1_5,u2_5,m0); SH2();
    AD2(6); MD2(u1_0,u2_0,m6); MD2(u1_1,u2_1,m5); MD2(u1_2,u2_2,m4); MD2(u1_3,u2_3,m3); MD2(u1_4,u2_4,m2); MD2(u1_5,u2_5,m1);
    u1_6 = lo1 * SM9_Q_INV32; u2_6 = lo2 * SM9_Q_INV32; MD2(u1_6,u2_6,m0); SH2();
    AD2(7); MD2(u1_0,u2_0,m7); MD2(u1_1,u2_1,m6); MD2(u1_2,u2_2,m5); MD2(u1_3,u2_3,m4); MD2(u1_4,u2_4,m3); MD2(u1_5,u2_5,m2); MD2(u1_6,u2_6,m1);
    u1_7 = lo1 * SM9_Q_INV32; u2_7 = lo2 * SM9_Q_INV32; MD2(u1_7,u2_7,m0); SH2();
    AD2(8);  MD2(u1_1,u2_1,m7); MD2(u1_2,u2_2,m6); MD2(u1_3,u2_3,m5); MD2(u1_4,u2_4,m4); MD2(u1_5,u2_5,m3); MD2(u1_6,u2_6,m2); MD2(u1_7,u2_7,m1); t1_0=lo1; t2_0=lo2; SH2();
    AD2(9);  MD2(u1_2,u2_2,m7); MD2(u1_3,u2_3,m6); MD2(u1_4,u2_4,m5); MD2(u1_5,u2_5,m4); MD2(u1_6,u2_6,m3); MD2(u1_7,u2_7,m2); t1_1=lo1; t2_1=lo2; SH2();
    AD2(10); MD2(u1_3,u2_3,m7); MD2(u1_4,u2_4,m6); MD2(u1_5,u2_5,m5); MD2(u1_6,u2_6,m4); MD2(u1_7,u2_7,m3); t1_2=lo1; t2_2=lo2; SH2();
    AD2(11); MD2(u1_4,u2_4,m7); MD2(u1_5,u2_5,m6); MD2(u1_6,u2_6,m5); MD2(u1_7,u2_7,m4); t1_3=lo1; t2_3=lo2; SH2();
    AD2(12); MD2(u1_5,u2_5,m7); MD2(u1_6,u2_6,m6); MD2(u1_7,u2_7,m5); t1_4=lo1; t2_4=lo2; SH2();
    AD2(13); MD2(u1_6,u2_6,m7); MD2(u1_7,u2_7,m6); t1_5=lo1; t2_5=lo2; SH2();
    AD2(14); MD2(u1_7,u2_7,m7); t1_6=lo1; t2_6=lo2; SH2();
    AD2(15); t1_7=lo1; t2_7=lo2; SH2();
    #undef SH2
    #undef MD2
    #undef AD2
    {
        uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
        asm volatile(
            "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
            "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
            "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
            "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
            "subc.u32    %8, %25, 0;\n\t"
            : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
            : "r"(t1_0),"r"(t1_1),"r"(t1_2),"r"(t1_3),"r"(t1_4),"r"(t1_5),"r"(t1_6),"r"(t1_7),
              "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(lo1)
        );
        r1.v[0]=(t1_0&bw)|(s0&~bw); r1.v[1]=(t1_1&bw)|(s1&~bw); r1.v[2]=(t1_2&bw)|(s2&~bw); r1.v[3]=(t1_3&bw)|(s3&~bw);
        r1.v[4]=(t1_4&bw)|(s4&~bw); r1.v[5]=(t1_5&bw)|(s5&~bw); r1.v[6]=(t1_6&bw)|(s6&~bw); r1.v[7]=(t1_7&bw)|(s7&~bw);
    }
    {
        uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
        asm volatile(
            "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
            "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
            "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
            "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
            "subc.u32    %8, %25, 0;\n\t"
            : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
            : "r"(t2_0),"r"(t2_1),"r"(t2_2),"r"(t2_3),"r"(t2_4),"r"(t2_5),"r"(t2_6),"r"(t2_7),
              "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(lo2)
        );
        r2.v[0]=(t2_0&bw)|(s0&~bw); r2.v[1]=(t2_1&bw)|(s1&~bw); r2.v[2]=(t2_2&bw)|(s2&~bw); r2.v[3]=(t2_3&bw)|(s3&~bw);
        r2.v[4]=(t2_4&bw)|(s4&~bw); r2.v[5]=(t2_5&bw)|(s5&~bw); r2.v[6]=(t2_6&bw)|(s6&~bw); r2.v[7]=(t2_7&bw)|(s7&~bw);
    }
}

__device__ __forceinline__ void fp_mul_x2(
    U256& r1, const U256& a1, const U256& b1,
    U256& r2, const U256& a2, const U256& b2)
{
    U512 p1, p2;
    fp_mul_u512_x2(p1, a1, b1, p2, a2, b2);
    mont_red_u512_comba_x2(r1, p1, r2, p2);
}

__device__ __forceinline__ void fp_sqr_x2(
    U256& r1, const U256& a, U256& r2, const U256& b)
{
    U512 s1, s2;
    fp_sqr_u512_x2(s1, a, s2, b);
    mont_red_u512_comba_x2(r1, s1, r2, s2);
}

// 17-word signed U544 arithmetic (ZERO conditional +-Q*R reductions!)
__device__ __forceinline__ void u544_add(U544& r, const U544& a, const U544& b) {
    asm volatile(
        "add.cc.u32  %0,  %17, %34;\n\t" "addc.cc.u32 %1,  %18, %35;\n\t"
        "addc.cc.u32 %2,  %19, %36;\n\t" "addc.cc.u32 %3,  %20, %37;\n\t"
        "addc.cc.u32 %4,  %21, %38;\n\t" "addc.cc.u32 %5,  %22, %39;\n\t"
        "addc.cc.u32 %6,  %23, %40;\n\t" "addc.cc.u32 %7,  %24, %41;\n\t"
        "addc.cc.u32 %8,  %25, %42;\n\t" "addc.cc.u32 %9,  %26, %43;\n\t"
        "addc.cc.u32 %10, %27, %44;\n\t" "addc.cc.u32 %11, %28, %45;\n\t"
        "addc.cc.u32 %12, %29, %46;\n\t" "addc.cc.u32 %13, %30, %47;\n\t"
        "addc.cc.u32 %14, %31, %48;\n\t" "addc.cc.u32 %15, %32, %49;\n\t"
        "addc.u32    %16, %33, %50;\n\t"
        : "=r"(r.v[0]),"=r"(r.v[1]),"=r"(r.v[2]),"=r"(r.v[3]),"=r"(r.v[4]),"=r"(r.v[5]),"=r"(r.v[6]),"=r"(r.v[7]),
          "=r"(r.v[8]),"=r"(r.v[9]),"=r"(r.v[10]),"=r"(r.v[11]),"=r"(r.v[12]),"=r"(r.v[13]),"=r"(r.v[14]),"=r"(r.v[15]),"=r"(r.hi)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(a.v[8]),"r"(a.v[9]),"r"(a.v[10]),"r"(a.v[11]),"r"(a.v[12]),"r"(a.v[13]),"r"(a.v[14]),"r"(a.v[15]),"r"(a.hi),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7]),
          "r"(b.v[8]),"r"(b.v[9]),"r"(b.v[10]),"r"(b.v[11]),"r"(b.v[12]),"r"(b.v[13]),"r"(b.v[14]),"r"(b.v[15]),"r"(b.hi)
    );
}
__device__ __forceinline__ void u544_sub(U544& r, const U544& a, const U544& b) {
    asm volatile(
        "sub.cc.u32  %0,  %17, %34;\n\t" "subc.cc.u32 %1,  %18, %35;\n\t"
        "subc.cc.u32 %2,  %19, %36;\n\t" "subc.cc.u32 %3,  %20, %37;\n\t"
        "subc.cc.u32 %4,  %21, %38;\n\t" "subc.cc.u32 %5,  %22, %39;\n\t"
        "subc.cc.u32 %6,  %23, %40;\n\t" "subc.cc.u32 %7,  %24, %41;\n\t"
        "subc.cc.u32 %8,  %25, %42;\n\t" "subc.cc.u32 %9,  %26, %43;\n\t"
        "subc.cc.u32 %10, %27, %44;\n\t" "subc.cc.u32 %11, %28, %45;\n\t"
        "subc.cc.u32 %12, %29, %46;\n\t" "subc.cc.u32 %13, %30, %47;\n\t"
        "subc.cc.u32 %14, %31, %48;\n\t" "subc.cc.u32 %15, %32, %49;\n\t"
        "subc.u32    %16, %33, %50;\n\t"
        : "=r"(r.v[0]),"=r"(r.v[1]),"=r"(r.v[2]),"=r"(r.v[3]),"=r"(r.v[4]),"=r"(r.v[5]),"=r"(r.v[6]),"=r"(r.v[7]),
          "=r"(r.v[8]),"=r"(r.v[9]),"=r"(r.v[10]),"=r"(r.v[11]),"=r"(r.v[12]),"=r"(r.v[13]),"=r"(r.v[14]),"=r"(r.v[15]),"=r"(r.hi)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(a.v[8]),"r"(a.v[9]),"r"(a.v[10]),"r"(a.v[11]),"r"(a.v[12]),"r"(a.v[13]),"r"(a.v[14]),"r"(a.v[15]),"r"(a.hi),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7]),
          "r"(b.v[8]),"r"(b.v[9]),"r"(b.v[10]),"r"(b.v[11]),"r"(b.v[12]),"r"(b.v[13]),"r"(b.v[14]),"r"(b.v[15]),"r"(b.hi)
    );
}
__device__ __forceinline__ void u544_dbl(U544& r, const U544& a) {
    r.hi = (int32_t)__funnelshift_l(a.v[15], (uint32_t)a.hi, 1);
    #pragma unroll
    for (int i = 15; i >= 1; --i) r.v[i] = __funnelshift_l(a.v[i-1], a.v[i], 1);
    r.v[0] = a.v[0] << 1;
}
__device__ __forceinline__ void u544_sub2(U544& r, const U544& a, const U544& b) {
    U544 b2; u544_dbl(b2, b); u544_sub(r, a, b2);
}
__device__ __forceinline__ void u544_neg2(U544& r, const U544& b) {
    U544 z;
    #pragma unroll
    for (int i = 0; i < 16; ++i) z.v[i] = 0u;
    z.hi = 0;
    u544_sub2(r, z, b);
}

// Comba MontRed for signed U544 T in (-4*Q*R, +3*Q*R) (fp2_mul/fp2_sqr/fp4_sqr: ZERO k*Q multiply!)
template<bool RANGE_4Q = false>
__device__ __forceinline__ void fp_mont_red_u544_small(U256& r, const U544& T) {
    uint32_t m0=DC_Q[0], m1=DC_Q[1], m2=DC_Q[2], m3=DC_Q[3];
    uint32_t m4=DC_Q[4], m5=DC_Q[5], m6=DC_Q[6], m7=DC_Q[7];
    uint32_t lo=T.v[0], mid=0, hi=0;
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    #define SHIFT() lo = mid; mid = hi; hi = 0;
    u0 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u0,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[1]); SM9_MAD96(lo,mid,hi,u0,m1);
    u1 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u1,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[2]); SM9_MAD96(lo,mid,hi,u0,m2); SM9_MAD96(lo,mid,hi,u1,m1);
    u2 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u2,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[3]); SM9_MAD96(lo,mid,hi,u0,m3); SM9_MAD96(lo,mid,hi,u1,m2); SM9_MAD96(lo,mid,hi,u2,m1);
    u3 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u3,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[4]); SM9_MAD96(lo,mid,hi,u0,m4); SM9_MAD96(lo,mid,hi,u1,m3); SM9_MAD96(lo,mid,hi,u2,m2); SM9_MAD96(lo,mid,hi,u3,m1);
    u4 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u4,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[5]); SM9_MAD96(lo,mid,hi,u0,m5); SM9_MAD96(lo,mid,hi,u1,m4); SM9_MAD96(lo,mid,hi,u2,m3); SM9_MAD96(lo,mid,hi,u3,m2); SM9_MAD96(lo,mid,hi,u4,m1);
    u5 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u5,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[6]); SM9_MAD96(lo,mid,hi,u0,m6); SM9_MAD96(lo,mid,hi,u1,m5); SM9_MAD96(lo,mid,hi,u2,m4); SM9_MAD96(lo,mid,hi,u3,m3); SM9_MAD96(lo,mid,hi,u4,m2); SM9_MAD96(lo,mid,hi,u5,m1);
    u6 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u6,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[7]); SM9_MAD96(lo,mid,hi,u0,m7); SM9_MAD96(lo,mid,hi,u1,m6); SM9_MAD96(lo,mid,hi,u2,m5); SM9_MAD96(lo,mid,hi,u3,m4); SM9_MAD96(lo,mid,hi,u4,m3); SM9_MAD96(lo,mid,hi,u5,m2); SM9_MAD96(lo,mid,hi,u6,m1);
    u7 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u7,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[8]);  SM9_MAD96(lo,mid,hi,u1,m7); SM9_MAD96(lo,mid,hi,u2,m6); SM9_MAD96(lo,mid,hi,u3,m5); SM9_MAD96(lo,mid,hi,u4,m4); SM9_MAD96(lo,mid,hi,u5,m3); SM9_MAD96(lo,mid,hi,u6,m2); SM9_MAD96(lo,mid,hi,u7,m1); t0 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[9]);  SM9_MAD96(lo,mid,hi,u2,m7); SM9_MAD96(lo,mid,hi,u3,m6); SM9_MAD96(lo,mid,hi,u4,m5); SM9_MAD96(lo,mid,hi,u5,m4); SM9_MAD96(lo,mid,hi,u6,m3); SM9_MAD96(lo,mid,hi,u7,m2); t1 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[10]); SM9_MAD96(lo,mid,hi,u3,m7); SM9_MAD96(lo,mid,hi,u4,m6); SM9_MAD96(lo,mid,hi,u5,m5); SM9_MAD96(lo,mid,hi,u6,m4); SM9_MAD96(lo,mid,hi,u7,m3); t2 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[11]); SM9_MAD96(lo,mid,hi,u4,m7); SM9_MAD96(lo,mid,hi,u5,m6); SM9_MAD96(lo,mid,hi,u6,m5); SM9_MAD96(lo,mid,hi,u7,m4); t3 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[12]); SM9_MAD96(lo,mid,hi,u5,m7); SM9_MAD96(lo,mid,hi,u6,m6); SM9_MAD96(lo,mid,hi,u7,m5); t4 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[13]); SM9_MAD96(lo,mid,hi,u6,m7); SM9_MAD96(lo,mid,hi,u7,m6); t5 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[14]); SM9_MAD96(lo,mid,hi,u7,m7); t6 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[15]); t7 = lo; SHIFT();
    #undef SHIFT
    int32_t shi = (int32_t)lo + T.hi;
    uint32_t nmask = (uint32_t)(shi >> 31);
    const uint32_t* QADD = RANGE_4Q ? SM9_Qx4 : SM9_Qx2;
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
        "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
        "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
        "addc.u32    %8, %8, %17;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(shi)
        : "r"(QADD[0]&nmask),"r"(QADD[1]&nmask),"r"(QADD[2]&nmask),"r"(QADD[3]&nmask),
          "r"(QADD[4]&nmask),"r"(QADD[5]&nmask),"r"(QADD[6]&nmask),"r"(QADD[7]&nmask),"r"(QADD[8]&nmask)
    );
    uint32_t uhi = (uint32_t)shi;
    // Cond sub 2*Q (guaranteed to bring [0, 4*Q) into [0, 2*Q)!)
    {
        uint32_t s0,s1,s2,s3,s4,s5,s6,s7,s8,bw;
        asm volatile(
            "sub.cc.u32  %0, %10, %19;\n\t" "subc.cc.u32 %1, %11, %20;\n\t"
            "subc.cc.u32 %2, %12, %21;\n\t" "subc.cc.u32 %3, %13, %22;\n\t"
            "subc.cc.u32 %4, %14, %23;\n\t" "subc.cc.u32 %5, %15, %24;\n\t"
            "subc.cc.u32 %6, %16, %25;\n\t" "subc.cc.u32 %7, %17, %26;\n\t"
            "subc.cc.u32 %8, %18, %27;\n\t" "subc.u32    %9, 0,   0;\n\t"
            : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(s8),"=r"(bw)
            : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(uhi),
              "r"(SM9_Qx2[0]),"r"(SM9_Qx2[1]),"r"(SM9_Qx2[2]),"r"(SM9_Qx2[3]),
              "r"(SM9_Qx2[4]),"r"(SM9_Qx2[5]),"r"(SM9_Qx2[6]),"r"(SM9_Qx2[7]),"r"(SM9_Qx2[8])
        );
        t0=(t0&bw)|(s0&~bw); t1=(t1&bw)|(s1&~bw); t2=(t2&bw)|(s2&~bw); t3=(t3&bw)|(s3&~bw);
        t4=(t4&bw)|(s4&~bw); t5=(t5&bw)|(s5&~bw); t6=(t6&bw)|(s6&~bw); t7=(t7&bw)|(s7&~bw);
        uhi=(uhi&bw)|(s8&~bw);
    }
    // Cond sub Q -> strictly [0, Q)!
    {
        uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
        asm volatile(
            "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
            "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
            "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
            "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
            "subc.u32    %8, %25, 0;\n\t"
            : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
            : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
              "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(uhi)
        );
        r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
        r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
    }
}

// Comba MontRed for signed U544 T in (-8*Q*R, +7*Q*R) (ZERO-IMAD 8Q/4Q/2Q/1Q reduction for fp6_mul/sqr!)
__device__ __forceinline__ void fp_mont_red_u544_8q(U256& r, const U544& T) {
    uint32_t m0=DC_Q[0], m1=DC_Q[1], m2=DC_Q[2], m3=DC_Q[3];
    uint32_t m4=DC_Q[4], m5=DC_Q[5], m6=DC_Q[6], m7=DC_Q[7];
    uint32_t lo=T.v[0], mid=0, hi=0;
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    #define SHIFT() lo = mid; mid = hi; hi = 0;
    u0 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u0,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[1]); SM9_MAD96(lo,mid,hi,u0,m1);
    u1 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u1,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[2]); SM9_MAD96(lo,mid,hi,u0,m2); SM9_MAD96(lo,mid,hi,u1,m1);
    u2 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u2,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[3]); SM9_MAD96(lo,mid,hi,u0,m3); SM9_MAD96(lo,mid,hi,u1,m2); SM9_MAD96(lo,mid,hi,u2,m1);
    u3 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u3,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[4]); SM9_MAD96(lo,mid,hi,u0,m4); SM9_MAD96(lo,mid,hi,u1,m3); SM9_MAD96(lo,mid,hi,u2,m2); SM9_MAD96(lo,mid,hi,u3,m1);
    u4 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u4,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[5]); SM9_MAD96(lo,mid,hi,u0,m5); SM9_MAD96(lo,mid,hi,u1,m4); SM9_MAD96(lo,mid,hi,u2,m3); SM9_MAD96(lo,mid,hi,u3,m2); SM9_MAD96(lo,mid,hi,u4,m1);
    u5 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u5,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[6]); SM9_MAD96(lo,mid,hi,u0,m6); SM9_MAD96(lo,mid,hi,u1,m5); SM9_MAD96(lo,mid,hi,u2,m4); SM9_MAD96(lo,mid,hi,u3,m3); SM9_MAD96(lo,mid,hi,u4,m2); SM9_MAD96(lo,mid,hi,u5,m1);
    u6 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u6,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[7]); SM9_MAD96(lo,mid,hi,u0,m7); SM9_MAD96(lo,mid,hi,u1,m6); SM9_MAD96(lo,mid,hi,u2,m5); SM9_MAD96(lo,mid,hi,u3,m4); SM9_MAD96(lo,mid,hi,u4,m3); SM9_MAD96(lo,mid,hi,u5,m2); SM9_MAD96(lo,mid,hi,u6,m1);
    u7 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u7,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[8]);  SM9_MAD96(lo,mid,hi,u1,m7); SM9_MAD96(lo,mid,hi,u2,m6); SM9_MAD96(lo,mid,hi,u3,m5); SM9_MAD96(lo,mid,hi,u4,m4); SM9_MAD96(lo,mid,hi,u5,m3); SM9_MAD96(lo,mid,hi,u6,m2); SM9_MAD96(lo,mid,hi,u7,m1); t0 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[9]);  SM9_MAD96(lo,mid,hi,u2,m7); SM9_MAD96(lo,mid,hi,u3,m6); SM9_MAD96(lo,mid,hi,u4,m5); SM9_MAD96(lo,mid,hi,u5,m4); SM9_MAD96(lo,mid,hi,u6,m3); SM9_MAD96(lo,mid,hi,u7,m2); t1 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[10]); SM9_MAD96(lo,mid,hi,u3,m7); SM9_MAD96(lo,mid,hi,u4,m6); SM9_MAD96(lo,mid,hi,u5,m5); SM9_MAD96(lo,mid,hi,u6,m4); SM9_MAD96(lo,mid,hi,u7,m3); t2 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[11]); SM9_MAD96(lo,mid,hi,u4,m7); SM9_MAD96(lo,mid,hi,u5,m6); SM9_MAD96(lo,mid,hi,u6,m5); SM9_MAD96(lo,mid,hi,u7,m4); t3 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[12]); SM9_MAD96(lo,mid,hi,u5,m7); SM9_MAD96(lo,mid,hi,u6,m6); SM9_MAD96(lo,mid,hi,u7,m5); t4 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[13]); SM9_MAD96(lo,mid,hi,u6,m7); SM9_MAD96(lo,mid,hi,u7,m6); t5 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[14]); SM9_MAD96(lo,mid,hi,u7,m7); t6 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[15]); t7 = lo; SHIFT();
    #undef SHIFT
    int32_t shi = (int32_t)lo + T.hi;
    uint32_t nmask = (uint32_t)(shi >> 31);
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
        "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
        "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
        "addc.u32    %8, %8, %17;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(shi)
        : "r"(SM9_Qx8[0]&nmask),"r"(SM9_Qx8[1]&nmask),"r"(SM9_Qx8[2]&nmask),"r"(SM9_Qx8[3]&nmask),
          "r"(SM9_Qx8[4]&nmask),"r"(SM9_Qx8[5]&nmask),"r"(SM9_Qx8[6]&nmask),"r"(SM9_Qx8[7]&nmask),"r"(SM9_Qx8[8]&nmask)
    );
    uint32_t uhi = (uint32_t)shi;
    // Cond sub 4*Q -> [0, 4*Q)
    {
        uint32_t s0,s1,s2,s3,s4,s5,s6,s7,s8,bw;
        asm volatile(
            "sub.cc.u32  %0, %10, %19;\n\t" "subc.cc.u32 %1, %11, %20;\n\t"
            "subc.cc.u32 %2, %12, %21;\n\t" "subc.cc.u32 %3, %13, %22;\n\t"
            "subc.cc.u32 %4, %14, %23;\n\t" "subc.cc.u32 %5, %15, %24;\n\t"
            "subc.cc.u32 %6, %16, %25;\n\t" "subc.cc.u32 %7, %17, %26;\n\t"
            "subc.cc.u32 %8, %18, %27;\n\t" "subc.u32    %9, 0,   0;\n\t"
            : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(s8),"=r"(bw)
            : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(uhi),
              "r"(SM9_Qx4[0]),"r"(SM9_Qx4[1]),"r"(SM9_Qx4[2]),"r"(SM9_Qx4[3]),
              "r"(SM9_Qx4[4]),"r"(SM9_Qx4[5]),"r"(SM9_Qx4[6]),"r"(SM9_Qx4[7]),"r"(SM9_Qx4[8])
        );
        t0=(t0&bw)|(s0&~bw); t1=(t1&bw)|(s1&~bw); t2=(t2&bw)|(s2&~bw); t3=(t3&bw)|(s3&~bw);
        t4=(t4&bw)|(s4&~bw); t5=(t5&bw)|(s5&~bw); t6=(t6&bw)|(s6&~bw); t7=(t7&bw)|(s7&~bw);
        uhi=(uhi&bw)|(s8&~bw);
    }
    // Cond sub 2*Q -> [0, 2*Q)
    {
        uint32_t s0,s1,s2,s3,s4,s5,s6,s7,s8,bw;
        asm volatile(
            "sub.cc.u32  %0, %10, %19;\n\t" "subc.cc.u32 %1, %11, %20;\n\t"
            "subc.cc.u32 %2, %12, %21;\n\t" "subc.cc.u32 %3, %13, %22;\n\t"
            "subc.cc.u32 %4, %14, %23;\n\t" "subc.cc.u32 %5, %15, %24;\n\t"
            "subc.cc.u32 %6, %16, %25;\n\t" "subc.cc.u32 %7, %17, %26;\n\t"
            "subc.cc.u32 %8, %18, %27;\n\t" "subc.u32    %9, 0,   0;\n\t"
            : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(s8),"=r"(bw)
            : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(uhi),
              "r"(SM9_Qx2[0]),"r"(SM9_Qx2[1]),"r"(SM9_Qx2[2]),"r"(SM9_Qx2[3]),
              "r"(SM9_Qx2[4]),"r"(SM9_Qx2[5]),"r"(SM9_Qx2[6]),"r"(SM9_Qx2[7]),"r"(SM9_Qx2[8])
        );
        t0=(t0&bw)|(s0&~bw); t1=(t1&bw)|(s1&~bw); t2=(t2&bw)|(s2&~bw); t3=(t3&bw)|(s3&~bw);
        t4=(t4&bw)|(s4&~bw); t5=(t5&bw)|(s5&~bw); t6=(t6&bw)|(s6&~bw); t7=(t7&bw)|(s7&~bw);
        uhi=(uhi&bw)|(s8&~bw);
    }
    // Cond sub Q -> strictly [0, Q)
    {
        uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
        asm volatile(
            "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
            "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
            "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
            "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
            "subc.u32    %8, %25, 0;\n\t"
            : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
            : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
              "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(uhi)
        );
        r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
        r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
    }
}

// Comba MontRed for signed U544 T in (-16*Q*R, +16*Q*R) (exact for fp6_mul / fp6_sqr / fp6_mul_01!)
__device__ __forceinline__ void fp_mont_red_u544(U256& r, const U544& T) {
    uint32_t m0=DC_Q[0], m1=DC_Q[1], m2=DC_Q[2], m3=DC_Q[3];
    uint32_t m4=DC_Q[4], m5=DC_Q[5], m6=DC_Q[6], m7=DC_Q[7];
    uint32_t lo=T.v[0], mid=0, hi=0;
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    #define SHIFT() lo = mid; mid = hi; hi = 0;
    u0 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u0,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[1]); SM9_MAD96(lo,mid,hi,u0,m1);
    u1 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u1,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[2]); SM9_MAD96(lo,mid,hi,u0,m2); SM9_MAD96(lo,mid,hi,u1,m1);
    u2 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u2,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[3]); SM9_MAD96(lo,mid,hi,u0,m3); SM9_MAD96(lo,mid,hi,u1,m2); SM9_MAD96(lo,mid,hi,u2,m1);
    u3 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u3,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[4]); SM9_MAD96(lo,mid,hi,u0,m4); SM9_MAD96(lo,mid,hi,u1,m3); SM9_MAD96(lo,mid,hi,u2,m2); SM9_MAD96(lo,mid,hi,u3,m1);
    u4 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u4,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[5]); SM9_MAD96(lo,mid,hi,u0,m5); SM9_MAD96(lo,mid,hi,u1,m4); SM9_MAD96(lo,mid,hi,u2,m3); SM9_MAD96(lo,mid,hi,u3,m2); SM9_MAD96(lo,mid,hi,u4,m1);
    u5 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u5,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[6]); SM9_MAD96(lo,mid,hi,u0,m6); SM9_MAD96(lo,mid,hi,u1,m5); SM9_MAD96(lo,mid,hi,u2,m4); SM9_MAD96(lo,mid,hi,u3,m3); SM9_MAD96(lo,mid,hi,u4,m2); SM9_MAD96(lo,mid,hi,u5,m1);
    u6 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u6,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[7]); SM9_MAD96(lo,mid,hi,u0,m7); SM9_MAD96(lo,mid,hi,u1,m6); SM9_MAD96(lo,mid,hi,u2,m5); SM9_MAD96(lo,mid,hi,u3,m4); SM9_MAD96(lo,mid,hi,u4,m3); SM9_MAD96(lo,mid,hi,u5,m2); SM9_MAD96(lo,mid,hi,u6,m1);
    u7 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u7,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[8]);  SM9_MAD96(lo,mid,hi,u1,m7); SM9_MAD96(lo,mid,hi,u2,m6); SM9_MAD96(lo,mid,hi,u3,m5); SM9_MAD96(lo,mid,hi,u4,m4); SM9_MAD96(lo,mid,hi,u5,m3); SM9_MAD96(lo,mid,hi,u6,m2); SM9_MAD96(lo,mid,hi,u7,m1); t0 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[9]);  SM9_MAD96(lo,mid,hi,u2,m7); SM9_MAD96(lo,mid,hi,u3,m6); SM9_MAD96(lo,mid,hi,u4,m5); SM9_MAD96(lo,mid,hi,u5,m4); SM9_MAD96(lo,mid,hi,u6,m3); SM9_MAD96(lo,mid,hi,u7,m2); t1 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[10]); SM9_MAD96(lo,mid,hi,u3,m7); SM9_MAD96(lo,mid,hi,u4,m6); SM9_MAD96(lo,mid,hi,u5,m5); SM9_MAD96(lo,mid,hi,u6,m4); SM9_MAD96(lo,mid,hi,u7,m3); t2 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[11]); SM9_MAD96(lo,mid,hi,u4,m7); SM9_MAD96(lo,mid,hi,u5,m6); SM9_MAD96(lo,mid,hi,u6,m5); SM9_MAD96(lo,mid,hi,u7,m4); t3 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[12]); SM9_MAD96(lo,mid,hi,u5,m7); SM9_MAD96(lo,mid,hi,u6,m6); SM9_MAD96(lo,mid,hi,u7,m5); t4 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[13]); SM9_MAD96(lo,mid,hi,u6,m7); SM9_MAD96(lo,mid,hi,u7,m6); t5 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[14]); SM9_MAD96(lo,mid,hi,u7,m7); t6 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[15]); t7 = lo; SHIFT();
    #undef SHIFT
    int32_t shi = (int32_t)lo + T.hi;
    uint32_t nmask = (uint32_t)(shi >> 31);
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
        "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
        "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
        "addc.u32    %8, %8, %17;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(shi)
        : "r"(SM9_Qx16[0]&nmask),"r"(SM9_Qx16[1]&nmask),"r"(SM9_Qx16[2]&nmask),"r"(SM9_Qx16[3]&nmask),
          "r"(SM9_Qx16[4]&nmask),"r"(SM9_Qx16[5]&nmask),"r"(SM9_Qx16[6]&nmask),"r"(SM9_Qx16[7]&nmask),"r"(SM9_Qx16[8]&nmask)
    );
    uint32_t uhi = (uint32_t)shi;
    uint32_t k = uhi + (uint32_t)(((uint64_t)uhi * SM9_Q_BARRETT_LO + (uint64_t)__umulhi(t7, SM9_Q_BARRETT_LO)) >> 32);
    uint32_t p0,p1,p2,p3,p4,p5,p6,p7,p8;
    asm volatile(
        "mul.lo.u32     %0, %9, %10;\n\t" "mul.lo.u32     %1, %9, %11;\n\t"
        "mul.lo.u32     %2, %9, %12;\n\t" "mul.lo.u32     %3, %9, %13;\n\t"
        "mul.lo.u32     %4, %9, %14;\n\t" "mul.lo.u32     %5, %9, %15;\n\t"
        "mul.lo.u32     %6, %9, %16;\n\t" "mul.lo.u32     %7, %9, %17;\n\t"
        "mad.hi.cc.u32  %1, %9, %10, %1;\n\t" "madc.hi.cc.u32 %2, %9, %11, %2;\n\t"
        "madc.hi.cc.u32 %3, %9, %12, %3;\n\t" "madc.hi.cc.u32 %4, %9, %13, %4;\n\t"
        "madc.hi.cc.u32 %5, %9, %14, %5;\n\t" "madc.hi.cc.u32 %6, %9, %15, %6;\n\t"
        "madc.hi.cc.u32 %7, %9, %16, %7;\n\t" "madc.hi.u32    %8, %9, %17, 0;\n\t"
        : "=r"(p0),"=r"(p1),"=r"(p2),"=r"(p3),"=r"(p4),"=r"(p5),"=r"(p6),"=r"(p7),"=r"(p8)
        : "r"(k),"r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7)
    );
    asm volatile(
        "sub.cc.u32  %0, %0, %9;\n\t"  "subc.cc.u32 %1, %1, %10;\n\t"
        "subc.cc.u32 %2, %2, %11;\n\t" "subc.cc.u32 %3, %3, %12;\n\t"
        "subc.cc.u32 %4, %4, %13;\n\t" "subc.cc.u32 %5, %5, %14;\n\t"
        "subc.cc.u32 %6, %6, %15;\n\t" "subc.cc.u32 %7, %7, %16;\n\t"
        "subc.u32    %8, %8, %17;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(uhi)
        : "r"(p0),"r"(p1),"r"(p2),"r"(p3),"r"(p4),"r"(p5),"r"(p6),"r"(p7),"r"(p8)
    );
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(uhi)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}

// v8.0 Interleaved Dual-Chain ILP=2 Montgomery Reduction for two U544s!
// Mode 0: small<false>, Mode 1: small<true>, Mode 2: full (-16Q..+16Q)
template<int MODE>
__device__ __forceinline__ void fp_mont_red_u544_x2_impl(U256& r1, const U544& T1, U256& r2, const U544& T2) {
    uint32_t m0=DC_Q[0], m1=DC_Q[1], m2=DC_Q[2], m3=DC_Q[3],
             m4=DC_Q[4], m5=DC_Q[5], m6=DC_Q[6], m7=DC_Q[7];
    uint32_t l1=T1.v[0], mid1=0, h1=0, l2=T2.v[0], mid2=0, h2=0;
    uint32_t u0a,u1a,u2a,u3a,u4a,u5a,u6a,u7a;
    uint32_t u0b,u1b,u2b,u3b,u4b,u5b,u6b,u7b;
    uint32_t t0a,t1a,t2a,t3a,t4a,t5a,t6a,t7a;
    uint32_t t0b,t1b,t2b,t3b,t4b,t5b,t6b,t7b;
    #define SH2() do { l1=mid1; mid1=h1; h1=0; l2=mid2; mid2=h2; h2=0; } while(0)
    #define MD2(ua, ub, mj) SM9_MAD96(l1,mid1,h1,ua,mj); SM9_MAD96(l2,mid2,h2,ub,mj);
    #define AD2(k) SM9_ADD96(l1,mid1,h1,T1.v[k]); SM9_ADD96(l2,mid2,h2,T2.v[k]);
    u0a = l1 * SM9_Q_INV32; u0b = l2 * SM9_Q_INV32; MD2(u0a,u0b,m0); SH2();
    AD2(1); MD2(u0a,u0b,m1); u1a = l1 * SM9_Q_INV32; u1b = l2 * SM9_Q_INV32; MD2(u1a,u1b,m0); SH2();
    AD2(2); MD2(u0a,u0b,m2); MD2(u1a,u1b,m1); u2a = l1 * SM9_Q_INV32; u2b = l2 * SM9_Q_INV32; MD2(u2a,u2b,m0); SH2();
    AD2(3); MD2(u0a,u0b,m3); MD2(u1a,u1b,m2); MD2(u2a,u2b,m1); u3a = l1 * SM9_Q_INV32; u3b = l2 * SM9_Q_INV32; MD2(u3a,u3b,m0); SH2();
    AD2(4); MD2(u0a,u0b,m4); MD2(u1a,u1b,m3); MD2(u2a,u2b,m2); MD2(u3a,u3b,m1); u4a = l1 * SM9_Q_INV32; u4b = l2 * SM9_Q_INV32; MD2(u4a,u4b,m0); SH2();
    AD2(5); MD2(u0a,u0b,m5); MD2(u1a,u1b,m4); MD2(u2a,u2b,m3); MD2(u3a,u3b,m2); MD2(u4a,u4b,m1); u5a = l1 * SM9_Q_INV32; u5b = l2 * SM9_Q_INV32; MD2(u5a,u5b,m0); SH2();
    AD2(6); MD2(u0a,u0b,m6); MD2(u1a,u1b,m5); MD2(u2a,u2b,m4); MD2(u3a,u3b,m3); MD2(u4a,u4b,m2); MD2(u5a,u5b,m1); u6a = l1 * SM9_Q_INV32; u6b = l2 * SM9_Q_INV32; MD2(u6a,u6b,m0); SH2();
    AD2(7); MD2(u0a,u0b,m7); MD2(u1a,u1b,m6); MD2(u2a,u2b,m5); MD2(u3a,u3b,m4); MD2(u4a,u4b,m3); MD2(u5a,u5b,m2); MD2(u6a,u6b,m1); u7a = l1 * SM9_Q_INV32; u7b = l2 * SM9_Q_INV32; MD2(u7a,u7b,m0); SH2();
    AD2(8);  MD2(u1a,u1b,m7); MD2(u2a,u2b,m6); MD2(u3a,u3b,m5); MD2(u4a,u4b,m4); MD2(u5a,u5b,m3); MD2(u6a,u6b,m2); MD2(u7a,u7b,m1); t0a=l1; t0b=l2; SH2();
    AD2(9);  MD2(u2a,u2b,m7); MD2(u3a,u3b,m6); MD2(u4a,u4b,m5); MD2(u5a,u5b,m4); MD2(u6a,u6b,m3); MD2(u7a,u7b,m2); t1a=l1; t1b=l2; SH2();
    AD2(10); MD2(u3a,u3b,m7); MD2(u4a,u4b,m6); MD2(u5a,u5b,m5); MD2(u6a,u6b,m4); MD2(u7a,u7b,m3); t2a=l1; t2b=l2; SH2();
    AD2(11); MD2(u4a,u4b,m7); MD2(u5a,u5b,m6); MD2(u6a,u6b,m5); MD2(u7a,u7b,m4); t3a=l1; t3b=l2; SH2();
    AD2(12); MD2(u5a,u5b,m7); MD2(u6a,u6b,m6); MD2(u7a,u7b,m5); t4a=l1; t4b=l2; SH2();
    AD2(13); MD2(u6a,u6b,m7); MD2(u7a,u7b,m6); t5a=l1; t5b=l2; SH2();
    AD2(14); MD2(u7a,u7b,m7); t6a=l1; t6b=l2; SH2();
    AD2(15); t7a=l1; t7b=l2; SH2();
    #undef SH2
    #undef MD2
    #undef AD2

    auto fin = [&](U256& r, uint32_t t0,uint32_t t1,uint32_t t2,uint32_t t3,uint32_t t4,uint32_t t5,uint32_t t6,uint32_t t7, int32_t shi) {
        uint32_t nmask = (uint32_t)(shi >> 31);
        if constexpr (MODE < 2) {
            const uint32_t* QADD = (MODE == 1) ? SM9_Qx4 : SM9_Qx2;
            asm volatile("add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
                "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
                "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
                "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
                "addc.u32    %8, %8, %17;\n\t"
                : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(shi)
                : "r"(QADD[0]&nmask),"r"(QADD[1]&nmask),"r"(QADD[2]&nmask),"r"(QADD[3]&nmask),
                  "r"(QADD[4]&nmask),"r"(QADD[5]&nmask),"r"(QADD[6]&nmask),"r"(QADD[7]&nmask),"r"(QADD[8]&nmask));
            uint32_t uhi = (uint32_t)shi;
            {
                uint32_t s0,s1,s2,s3,s4,s5,s6,s7,s8,bw;
                asm volatile("sub.cc.u32  %0, %10, %19;\n\t" "subc.cc.u32 %1, %11, %20;\n\t"
                    "subc.cc.u32 %2, %12, %21;\n\t" "subc.cc.u32 %3, %13, %22;\n\t"
                    "subc.cc.u32 %4, %14, %23;\n\t" "subc.cc.u32 %5, %15, %24;\n\t"
                    "subc.cc.u32 %6, %16, %25;\n\t" "subc.cc.u32 %7, %17, %26;\n\t"
                    "subc.cc.u32 %8, %18, %27;\n\t" "subc.u32    %9, 0,   0;\n\t"
                    : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(s8),"=r"(bw)
                    : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(uhi),
                      "r"(SM9_Qx2[0]),"r"(SM9_Qx2[1]),"r"(SM9_Qx2[2]),"r"(SM9_Qx2[3]),
                      "r"(SM9_Qx2[4]),"r"(SM9_Qx2[5]),"r"(SM9_Qx2[6]),"r"(SM9_Qx2[7]),"r"(SM9_Qx2[8]));
                t0=(t0&bw)|(s0&~bw); t1=(t1&bw)|(s1&~bw); t2=(t2&bw)|(s2&~bw); t3=(t3&bw)|(s3&~bw);
                t4=(t4&bw)|(s4&~bw); t5=(t5&bw)|(s5&~bw); t6=(t6&bw)|(s6&~bw); t7=(t7&bw)|(s7&~bw);
                uhi=(uhi&bw)|(s8&~bw);
            }
            uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
            asm volatile("sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
                "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
                "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
                "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
                "subc.u32    %8, %25, 0;\n\t"
                : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
                : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
                  "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(uhi));
            r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
            r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
        } else if constexpr (MODE == 3) {
            asm volatile("add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
                "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
                "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
                "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
                "addc.u32    %8, %8, %17;\n\t"
                : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(shi)
                : "r"(SM9_Qx8[0]&nmask),"r"(SM9_Qx8[1]&nmask),"r"(SM9_Qx8[2]&nmask),"r"(SM9_Qx8[3]&nmask),
                  "r"(SM9_Qx8[4]&nmask),"r"(SM9_Qx8[5]&nmask),"r"(SM9_Qx8[6]&nmask),"r"(SM9_Qx8[7]&nmask),"r"(SM9_Qx8[8]&nmask));
            uint32_t uhi = (uint32_t)shi;
            {
                uint32_t s0,s1,s2,s3,s4,s5,s6,s7,s8,bw;
                asm volatile("sub.cc.u32  %0, %10, %19;\n\t" "subc.cc.u32 %1, %11, %20;\n\t"
                    "subc.cc.u32 %2, %12, %21;\n\t" "subc.cc.u32 %3, %13, %22;\n\t"
                    "subc.cc.u32 %4, %14, %23;\n\t" "subc.cc.u32 %5, %15, %24;\n\t"
                    "subc.cc.u32 %6, %16, %25;\n\t" "subc.cc.u32 %7, %17, %26;\n\t"
                    "subc.cc.u32 %8, %18, %27;\n\t" "subc.u32    %9, 0,   0;\n\t"
                    : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(s8),"=r"(bw)
                    : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(uhi),
                      "r"(SM9_Qx4[0]),"r"(SM9_Qx4[1]),"r"(SM9_Qx4[2]),"r"(SM9_Qx4[3]),
                      "r"(SM9_Qx4[4]),"r"(SM9_Qx4[5]),"r"(SM9_Qx4[6]),"r"(SM9_Qx4[7]),"r"(SM9_Qx4[8]));
                t0=(t0&bw)|(s0&~bw); t1=(t1&bw)|(s1&~bw); t2=(t2&bw)|(s2&~bw); t3=(t3&bw)|(s3&~bw);
                t4=(t4&bw)|(s4&~bw); t5=(t5&bw)|(s5&~bw); t6=(t6&bw)|(s6&~bw); t7=(t7&bw)|(s7&~bw);
                uhi=(uhi&bw)|(s8&~bw);
            }
            {
                uint32_t s0,s1,s2,s3,s4,s5,s6,s7,s8,bw;
                asm volatile("sub.cc.u32  %0, %10, %19;\n\t" "subc.cc.u32 %1, %11, %20;\n\t"
                    "subc.cc.u32 %2, %12, %21;\n\t" "subc.cc.u32 %3, %13, %22;\n\t"
                    "subc.cc.u32 %4, %14, %23;\n\t" "subc.cc.u32 %5, %15, %24;\n\t"
                    "subc.cc.u32 %6, %16, %25;\n\t" "subc.cc.u32 %7, %17, %26;\n\t"
                    "subc.cc.u32 %8, %18, %27;\n\t" "subc.u32    %9, 0,   0;\n\t"
                    : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(s8),"=r"(bw)
                    : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),"r"(uhi),
                      "r"(SM9_Qx2[0]),"r"(SM9_Qx2[1]),"r"(SM9_Qx2[2]),"r"(SM9_Qx2[3]),
                      "r"(SM9_Qx2[4]),"r"(SM9_Qx2[5]),"r"(SM9_Qx2[6]),"r"(SM9_Qx2[7]),"r"(SM9_Qx2[8]));
                t0=(t0&bw)|(s0&~bw); t1=(t1&bw)|(s1&~bw); t2=(t2&bw)|(s2&~bw); t3=(t3&bw)|(s3&~bw);
                t4=(t4&bw)|(s4&~bw); t5=(t5&bw)|(s5&~bw); t6=(t6&bw)|(s6&~bw); t7=(t7&bw)|(s7&~bw);
                uhi=(uhi&bw)|(s8&~bw);
            }
            uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
            asm volatile("sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
                "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
                "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
                "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
                "subc.u32    %8, %25, 0;\n\t"
                : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
                : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
                  "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(uhi));
            r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
            r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
        } else {
            asm volatile("add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
                "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
                "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
                "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
                "addc.u32    %8, %8, %17;\n\t"
                : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(shi)
                : "r"(SM9_Qx16[0]&nmask),"r"(SM9_Qx16[1]&nmask),"r"(SM9_Qx16[2]&nmask),"r"(SM9_Qx16[3]&nmask),
                  "r"(SM9_Qx16[4]&nmask),"r"(SM9_Qx16[5]&nmask),"r"(SM9_Qx16[6]&nmask),"r"(SM9_Qx16[7]&nmask),"r"(SM9_Qx16[8]&nmask));
            uint32_t uhi = (uint32_t)shi;
            uint32_t k = uhi + (uint32_t)(((uint64_t)uhi * SM9_Q_BARRETT_LO + (uint64_t)__umulhi(t7, SM9_Q_BARRETT_LO)) >> 32);
            uint32_t p0,p1,p2,p3,p4,p5,p6,p7,p8;
            asm volatile("mul.lo.u32     %0, %9, %10;\n\t" "mul.lo.u32     %1, %9, %11;\n\t"
                "mul.lo.u32     %2, %9, %12;\n\t" "mul.lo.u32     %3, %9, %13;\n\t"
                "mul.lo.u32     %4, %9, %14;\n\t" "mul.lo.u32     %5, %9, %15;\n\t"
                "mul.lo.u32     %6, %9, %16;\n\t" "mul.lo.u32     %7, %9, %17;\n\t"
                "mad.hi.cc.u32  %1, %9, %10, %1;\n\t" "madc.hi.cc.u32 %2, %9, %11, %2;\n\t"
                "madc.hi.cc.u32 %3, %9, %12, %3;\n\t" "madc.hi.cc.u32 %4, %9, %13, %4;\n\t"
                "madc.hi.cc.u32 %5, %9, %14, %5;\n\t" "madc.hi.cc.u32 %6, %9, %15, %6;\n\t"
                "madc.hi.cc.u32 %7, %9, %16, %7;\n\t" "madc.hi.u32    %8, %9, %17, 0;\n\t"
                : "=r"(p0),"=r"(p1),"=r"(p2),"=r"(p3),"=r"(p4),"=r"(p5),"=r"(p6),"=r"(p7),"=r"(p8)
                : "r"(k),"r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7));
            asm volatile("sub.cc.u32  %0, %0, %9;\n\t"  "subc.cc.u32 %1, %1, %10;\n\t"
                "subc.cc.u32 %2, %2, %11;\n\t" "subc.cc.u32 %3, %3, %12;\n\t"
                "subc.cc.u32 %4, %4, %13;\n\t" "subc.cc.u32 %5, %5, %14;\n\t"
                "subc.cc.u32 %6, %6, %15;\n\t" "subc.cc.u32 %7, %7, %16;\n\t"
                "subc.u32    %8, %8, %17;\n\t"
                : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(uhi)
                : "r"(p0),"r"(p1),"r"(p2),"r"(p3),"r"(p4),"r"(p5),"r"(p6),"r"(p7),"r"(p8));
            uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
            asm volatile("sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
                "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
                "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
                "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
                "subc.u32    %8, %25, 0;\n\t"
                : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
                : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
                  "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(uhi));
            r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
            r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
        }
    };
    fin(r1, t0a,t1a,t2a,t3a,t4a,t5a,t6a,t7a, (int32_t)l1 + T1.hi);
    fin(r2, t0b,t1b,t2b,t3b,t4b,t5b,t6b,t7b, (int32_t)l2 + T2.hi);
}
__device__ __forceinline__ void fp_mont_red_u544_x2(U256& r1, const U544& T1, U256& r2, const U544& T2) {
    fp_mont_red_u544_x2_impl<2>(r1, T1, r2, T2);
}
__device__ __forceinline__ void fp_mont_red_u544_8q_x2(U256& r1, const U544& T1, U256& r2, const U544& T2) {
    fp_mont_red_u544_x2_impl<3>(r1, T1, r2, T2);
}
template<bool RANGE_4Q = false>
__device__ __forceinline__ void fp_mont_red_u544_small_x2(U256& r1, const U544& T1, U256& r2, const U544& T2) {
    fp_mont_red_u544_x2_impl<RANGE_4Q ? 1 : 0>(r1, T1, r2, T2);
}

__device__ __forceinline__ void fp_mul(U256& r, const U256& a, const U256& b) {
    U512 s; fp_mul_u512(s, a, b); mont_red_u512_comba<false>(r, s);
}
__device__ __forceinline__ void fp_sqr(U256& r, const U256& a) {
    U512 s; fp_sqr_u512(s, a); mont_red_u512_comba<false>(r, s);
}
// v8.0 Lazy Fp mul-sub: r = (a*b - c*d)*R^{-1} mod Q using ONLY ONE Montgomery reduction!
// Exact bound: (a*b - c*d) in (-0.72*Q*R, +0.72*Q*R) => after MontRed in (-0.72*Q, +1.72*Q)!
__device__ __forceinline__ void fp_mul_sub_lazy(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U512 p1, p2;
    fp_mul_u512(p1, a, b);
    fp_mul_u512(p2, c, d);
    U544 T;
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
        : "=r"(T.v[0]),"=r"(T.v[1]),"=r"(T.v[2]),"=r"(T.v[3]),"=r"(T.v[4]),"=r"(T.v[5]),"=r"(T.v[6]),"=r"(T.v[7]),
          "=r"(T.v[8]),"=r"(T.v[9]),"=r"(T.v[10]),"=r"(T.v[11]),"=r"(T.v[12]),"=r"(T.v[13]),"=r"(T.v[14]),"=r"(T.v[15]),"=r"(T.hi)
        : "r"(p1.v[0]),"r"(p1.v[1]),"r"(p1.v[2]),"r"(p1.v[3]),"r"(p1.v[4]),"r"(p1.v[5]),"r"(p1.v[6]),"r"(p1.v[7]),
          "r"(p1.v[8]),"r"(p1.v[9]),"r"(p1.v[10]),"r"(p1.v[11]),"r"(p1.v[12]),"r"(p1.v[13]),"r"(p1.v[14]),"r"(p1.v[15]),
          "r"(p2.v[0]),"r"(p2.v[1]),"r"(p2.v[2]),"r"(p2.v[3]),"r"(p2.v[4]),"r"(p2.v[5]),"r"(p2.v[6]),"r"(p2.v[7]),
          "r"(p2.v[8]),"r"(p2.v[9]),"r"(p2.v[10]),"r"(p2.v[11]),"r"(p2.v[12]),"r"(p2.v[13]),"r"(p2.v[14]),"r"(p2.v[15])
    );
    uint32_t m0=DC_Q[0], m1=DC_Q[1], m2=DC_Q[2], m3=DC_Q[3];
    uint32_t m4=DC_Q[4], m5=DC_Q[5], m6=DC_Q[6], m7=DC_Q[7];
    uint32_t lo=T.v[0], mid=0, hi=0;
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    #define SHIFT() lo = mid; mid = hi; hi = 0;
    u0 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u0,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[1]); SM9_MAD96(lo,mid,hi,u0,m1);
    u1 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u1,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[2]); SM9_MAD96(lo,mid,hi,u0,m2); SM9_MAD96(lo,mid,hi,u1,m1);
    u2 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u2,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[3]); SM9_MAD96(lo,mid,hi,u0,m3); SM9_MAD96(lo,mid,hi,u1,m2); SM9_MAD96(lo,mid,hi,u2,m1);
    u3 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u3,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[4]); SM9_MAD96(lo,mid,hi,u0,m4); SM9_MAD96(lo,mid,hi,u1,m3); SM9_MAD96(lo,mid,hi,u2,m2); SM9_MAD96(lo,mid,hi,u3,m1);
    u4 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u4,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[5]); SM9_MAD96(lo,mid,hi,u0,m5); SM9_MAD96(lo,mid,hi,u1,m4); SM9_MAD96(lo,mid,hi,u2,m3); SM9_MAD96(lo,mid,hi,u3,m2); SM9_MAD96(lo,mid,hi,u4,m1);
    u5 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u5,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[6]); SM9_MAD96(lo,mid,hi,u0,m6); SM9_MAD96(lo,mid,hi,u1,m5); SM9_MAD96(lo,mid,hi,u2,m4); SM9_MAD96(lo,mid,hi,u3,m3); SM9_MAD96(lo,mid,hi,u4,m2); SM9_MAD96(lo,mid,hi,u5,m1);
    u6 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u6,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[7]); SM9_MAD96(lo,mid,hi,u0,m7); SM9_MAD96(lo,mid,hi,u1,m6); SM9_MAD96(lo,mid,hi,u2,m5); SM9_MAD96(lo,mid,hi,u3,m4); SM9_MAD96(lo,mid,hi,u4,m3); SM9_MAD96(lo,mid,hi,u5,m2); SM9_MAD96(lo,mid,hi,u6,m1);
    u7 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u7,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[8]);  SM9_MAD96(lo,mid,hi,u1,m7); SM9_MAD96(lo,mid,hi,u2,m6); SM9_MAD96(lo,mid,hi,u3,m5); SM9_MAD96(lo,mid,hi,u4,m4); SM9_MAD96(lo,mid,hi,u5,m3); SM9_MAD96(lo,mid,hi,u6,m2); SM9_MAD96(lo,mid,hi,u7,m1); t0 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[9]);  SM9_MAD96(lo,mid,hi,u2,m7); SM9_MAD96(lo,mid,hi,u3,m6); SM9_MAD96(lo,mid,hi,u4,m5); SM9_MAD96(lo,mid,hi,u5,m4); SM9_MAD96(lo,mid,hi,u6,m3); SM9_MAD96(lo,mid,hi,u7,m2); t1 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[10]); SM9_MAD96(lo,mid,hi,u3,m7); SM9_MAD96(lo,mid,hi,u4,m6); SM9_MAD96(lo,mid,hi,u5,m5); SM9_MAD96(lo,mid,hi,u6,m4); SM9_MAD96(lo,mid,hi,u7,m3); t2 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[11]); SM9_MAD96(lo,mid,hi,u4,m7); SM9_MAD96(lo,mid,hi,u5,m6); SM9_MAD96(lo,mid,hi,u6,m5); SM9_MAD96(lo,mid,hi,u7,m4); t3 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[12]); SM9_MAD96(lo,mid,hi,u5,m7); SM9_MAD96(lo,mid,hi,u6,m6); SM9_MAD96(lo,mid,hi,u7,m5); t4 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[13]); SM9_MAD96(lo,mid,hi,u6,m7); SM9_MAD96(lo,mid,hi,u7,m6); t5 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[14]); SM9_MAD96(lo,mid,hi,u7,m7); t6 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[15]); t7 = lo; SHIFT();
    #undef SHIFT
    int32_t shi = (int32_t)lo + T.hi;
    uint32_t nmask = (uint32_t)(shi >> 31);
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
        "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
        "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(shi)
        : "r"(m0&nmask),"r"(m1&nmask),"r"(m2&nmask),"r"(m3&nmask),
          "r"(m4&nmask),"r"(m5&nmask),"r"(m6&nmask),"r"(m7&nmask)
    );
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"((uint32_t)shi)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}
// v11.0 ILP=2 Lazy Fp mul-sub-sqr: r = (a*b - c^2)*R^{-1} mod Q using dual-chain mul+sqr & ONE MontRed!
__device__ __forceinline__ void fp_mul_sub_sqr_lazy(U256& r, const U256& a, const U256& b, const U256& c) {
    U512 p1, p2;
    fp_mul_sqr_u512_x2(p1, a, b, p2, c);
    U544 T;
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
        : "=r"(T.v[0]),"=r"(T.v[1]),"=r"(T.v[2]),"=r"(T.v[3]),"=r"(T.v[4]),"=r"(T.v[5]),"=r"(T.v[6]),"=r"(T.v[7]),
          "=r"(T.v[8]),"=r"(T.v[9]),"=r"(T.v[10]),"=r"(T.v[11]),"=r"(T.v[12]),"=r"(T.v[13]),"=r"(T.v[14]),"=r"(T.v[15]),"=r"(T.hi)
        : "r"(p1.v[0]),"r"(p1.v[1]),"r"(p1.v[2]),"r"(p1.v[3]),"r"(p1.v[4]),"r"(p1.v[5]),"r"(p1.v[6]),"r"(p1.v[7]),
          "r"(p1.v[8]),"r"(p1.v[9]),"r"(p1.v[10]),"r"(p1.v[11]),"r"(p1.v[12]),"r"(p1.v[13]),"r"(p1.v[14]),"r"(p1.v[15]),
          "r"(p2.v[0]),"r"(p2.v[1]),"r"(p2.v[2]),"r"(p2.v[3]),"r"(p2.v[4]),"r"(p2.v[5]),"r"(p2.v[6]),"r"(p2.v[7]),
          "r"(p2.v[8]),"r"(p2.v[9]),"r"(p2.v[10]),"r"(p2.v[11]),"r"(p2.v[12]),"r"(p2.v[13]),"r"(p2.v[14]),"r"(p2.v[15])
    );
    uint32_t m0=DC_Q[0], m1=DC_Q[1], m2=DC_Q[2], m3=DC_Q[3];
    uint32_t m4=DC_Q[4], m5=DC_Q[5], m6=DC_Q[6], m7=DC_Q[7];
    uint32_t lo=T.v[0], mid=0, hi=0;
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    #define SHIFT() lo = mid; mid = hi; hi = 0;
    u0 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u0,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[1]); SM9_MAD96(lo,mid,hi,u0,m1);
    u1 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u1,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[2]); SM9_MAD96(lo,mid,hi,u0,m2); SM9_MAD96(lo,mid,hi,u1,m1);
    u2 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u2,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[3]); SM9_MAD96(lo,mid,hi,u0,m3); SM9_MAD96(lo,mid,hi,u1,m2); SM9_MAD96(lo,mid,hi,u2,m1);
    u3 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u3,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[4]); SM9_MAD96(lo,mid,hi,u0,m4); SM9_MAD96(lo,mid,hi,u1,m3); SM9_MAD96(lo,mid,hi,u2,m2); SM9_MAD96(lo,mid,hi,u3,m1);
    u4 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u4,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[5]); SM9_MAD96(lo,mid,hi,u0,m5); SM9_MAD96(lo,mid,hi,u1,m4); SM9_MAD96(lo,mid,hi,u2,m3); SM9_MAD96(lo,mid,hi,u3,m2); SM9_MAD96(lo,mid,hi,u4,m1);
    u5 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u5,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[6]); SM9_MAD96(lo,mid,hi,u0,m6); SM9_MAD96(lo,mid,hi,u1,m5); SM9_MAD96(lo,mid,hi,u2,m4); SM9_MAD96(lo,mid,hi,u3,m3); SM9_MAD96(lo,mid,hi,u4,m2); SM9_MAD96(lo,mid,hi,u5,m1);
    u6 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u6,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[7]); SM9_MAD96(lo,mid,hi,u0,m7); SM9_MAD96(lo,mid,hi,u1,m6); SM9_MAD96(lo,mid,hi,u2,m5); SM9_MAD96(lo,mid,hi,u3,m4); SM9_MAD96(lo,mid,hi,u4,m3); SM9_MAD96(lo,mid,hi,u5,m2); SM9_MAD96(lo,mid,hi,u6,m1);
    u7 = lo * SM9_Q_INV32; SM9_MAD96(lo,mid,hi,u7,m0); SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[8]);  SM9_MAD96(lo,mid,hi,u1,m7); SM9_MAD96(lo,mid,hi,u2,m6); SM9_MAD96(lo,mid,hi,u3,m5); SM9_MAD96(lo,mid,hi,u4,m4); SM9_MAD96(lo,mid,hi,u5,m3); SM9_MAD96(lo,mid,hi,u6,m2); SM9_MAD96(lo,mid,hi,u7,m1); t0 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[9]);  SM9_MAD96(lo,mid,hi,u2,m7); SM9_MAD96(lo,mid,hi,u3,m6); SM9_MAD96(lo,mid,hi,u4,m5); SM9_MAD96(lo,mid,hi,u5,m4); SM9_MAD96(lo,mid,hi,u6,m3); SM9_MAD96(lo,mid,hi,u7,m2); t1 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[10]); SM9_MAD96(lo,mid,hi,u3,m7); SM9_MAD96(lo,mid,hi,u4,m6); SM9_MAD96(lo,mid,hi,u5,m5); SM9_MAD96(lo,mid,hi,u6,m4); SM9_MAD96(lo,mid,hi,u7,m3); t2 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[11]); SM9_MAD96(lo,mid,hi,u4,m7); SM9_MAD96(lo,mid,hi,u5,m6); SM9_MAD96(lo,mid,hi,u6,m5); SM9_MAD96(lo,mid,hi,u7,m4); t3 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[12]); SM9_MAD96(lo,mid,hi,u5,m7); SM9_MAD96(lo,mid,hi,u6,m6); SM9_MAD96(lo,mid,hi,u7,m5); t4 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[13]); SM9_MAD96(lo,mid,hi,u6,m7); SM9_MAD96(lo,mid,hi,u7,m6); t5 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[14]); SM9_MAD96(lo,mid,hi,u7,m7); t6 = lo; SHIFT();
    SM9_ADD96(lo,mid,hi,T.v[15]); t7 = lo; SHIFT();
    #undef SHIFT
    int32_t shi = (int32_t)lo + T.hi;
    uint32_t nmask = (uint32_t)(shi >> 31);
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
        "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
        "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(shi)
        : "r"(m0&nmask),"r"(m1&nmask),"r"(m2&nmask),"r"(m3&nmask),
          "r"(m4&nmask),"r"(m5&nmask),"r"(m6&nmask),"r"(m7&nmask)
    );
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"((uint32_t)shi)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}
// v11.0 ILP=2 Lazy Fp mul-sub-dbl: r = 2*(a*b - c*d)*R^{-1} mod Q using fp_mul_u512_x2 & ONE MontRed!
__device__ __forceinline__ void fp_mul_sub_dbl_lazy(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U512 p1, p2;
    fp_mul_u512_x2(p1, a, b, p2, c, d);
    U544 T;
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
        : "=r"(T.v[0]),"=r"(T.v[1]),"=r"(T.v[2]),"=r"(T.v[3]),"=r"(T.v[4]),"=r"(T.v[5]),"=r"(T.v[6]),"=r"(T.v[7]),
          "=r"(T.v[8]),"=r"(T.v[9]),"=r"(T.v[10]),"=r"(T.v[11]),"=r"(T.v[12]),"=r"(T.v[13]),"=r"(T.v[14]),"=r"(T.v[15]),"=r"(T.hi)
        : "r"(p1.v[0]),"r"(p1.v[1]),"r"(p1.v[2]),"r"(p1.v[3]),"r"(p1.v[4]),"r"(p1.v[5]),"r"(p1.v[6]),"r"(p1.v[7]),
          "r"(p1.v[8]),"r"(p1.v[9]),"r"(p1.v[10]),"r"(p1.v[11]),"r"(p1.v[12]),"r"(p1.v[13]),"r"(p1.v[14]),"r"(p1.v[15]),
          "r"(p2.v[0]),"r"(p2.v[1]),"r"(p2.v[2]),"r"(p2.v[3]),"r"(p2.v[4]),"r"(p2.v[5]),"r"(p2.v[6]),"r"(p2.v[7]),
          "r"(p2.v[8]),"r"(p2.v[9]),"r"(p2.v[10]),"r"(p2.v[11]),"r"(p2.v[12]),"r"(p2.v[13]),"r"(p2.v[14]),"r"(p2.v[15])
    );
    u544_dbl(T, T);
    fp_mont_red_u544_small<false>(r, T);
}
__device__ __forceinline__ void fn_mul(U256& r, const U256& a, const U256& b) {
    U512 s; fp_mul_u512(s, a, b); mont_red_u512_comba<true>(r, s);
}
__device__ __forceinline__ void fn_sqr(U256& r, const U256& a) {
    U512 s; fp_sqr_u512(s, a); mont_red_u512_comba<true>(r, s);
}

__device__ __forceinline__ void fp_to_mont(U256& r, const U256& a) {
    U256 r2; u256_load_const(r2, DC_Q_R2);
    fp_mul(r, a, r2);
}
__device__ __forceinline__ void fp_from_mont(U256& r, const U256& a) {
    U256 one = {{1u,0u,0u,0u,0u,0u,0u,0u}};
    fp_mul(r, a, one);
}

// Modular addition/subtraction mod N (order of SM9 curve)
__device__ __forceinline__ void fn_add(U256& r, const U256& a, const U256& b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, carry;
    asm volatile(
        "add.cc.u32  %0, %9,  %17;\n\t"
        "addc.cc.u32 %1, %10, %18;\n\t"
        "addc.cc.u32 %2, %11, %19;\n\t"
        "addc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\t"
        "addc.cc.u32 %5, %14, %22;\n\t"
        "addc.cc.u32 %6, %15, %23;\n\t"
        "addc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0, 0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(carry)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7, borrow;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(borrow)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_N[0]),"r"(DC_N[1]),"r"(DC_N[2]),"r"(DC_N[3]),"r"(DC_N[4]),"r"(DC_N[5]),"r"(DC_N[6]),"r"(DC_N[7]),
          "r"(carry)
    );
    uint32_t m = borrow;
    r.v[0] = (t0 & m) | (s0 & ~m); r.v[1] = (t1 & m) | (s1 & ~m);
    r.v[2] = (t2 & m) | (s2 & ~m); r.v[3] = (t3 & m) | (s3 & ~m);
    r.v[4] = (t4 & m) | (s4 & ~m); r.v[5] = (t5 & m) | (s5 & ~m);
    r.v[6] = (t6 & m) | (s6 & ~m); r.v[7] = (t7 & m) | (s7 & ~m);
}

__device__ __forceinline__ void fn_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, borrow;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, 0, 0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(borrow)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t n0 = DC_N[0] & borrow, n1 = DC_N[1] & borrow, n2 = DC_N[2] & borrow, n3 = DC_N[3] & borrow;
    uint32_t n4 = DC_N[4] & borrow, n5 = DC_N[5] & borrow, n6 = DC_N[6] & borrow, n7 = DC_N[7] & borrow;
    asm volatile(
        "add.cc.u32  %0, %8,  %16;\n\t"
        "addc.cc.u32 %1, %9,  %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t"
        "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t"
        "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t"
        "addc.u32    %7, %15, %23;\n\t"
        : "=r"(r.v[0]),"=r"(r.v[1]),"=r"(r.v[2]),"=r"(r.v[3]),"=r"(r.v[4]),"=r"(r.v[5]),"=r"(r.v[6]),"=r"(r.v[7])
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(n0),"r"(n1),"r"(n2),"r"(n3),"r"(n4),"r"(n5),"r"(n6),"r"(n7)
    );
}

__device__ __forceinline__ void fn_neg(U256& r, const U256& a) {
    uint32_t nz = a.v[0]|a.v[1]|a.v[2]|a.v[3]|a.v[4]|a.v[5]|a.v[6]|a.v[7];
    uint32_t mask = (nz != 0u) ? 0xFFFFFFFFu : 0u;
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm volatile(
        "sub.cc.u32  %0, %8,  %16;\n\t" "subc.cc.u32 %1, %9,  %17;\n\t"
        "subc.cc.u32 %2, %10, %18;\n\t" "subc.cc.u32 %3, %11, %19;\n\t"
        "subc.cc.u32 %4, %12, %20;\n\t" "subc.cc.u32 %5, %13, %21;\n\t"
        "subc.cc.u32 %6, %14, %22;\n\t" "subc.u32    %7, %15, %23;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7)
        : "r"(DC_N[0]),"r"(DC_N[1]),"r"(DC_N[2]),"r"(DC_N[3]),
          "r"(DC_N[4]),"r"(DC_N[5]),"r"(DC_N[6]),"r"(DC_N[7]),
          "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),
          "r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7])
    );
    r.v[0]=t0&mask; r.v[1]=t1&mask; r.v[2]=t2&mask; r.v[3]=t3&mask;
    r.v[4]=t4&mask; r.v[5]=t5&mask; r.v[6]=t6&mask; r.v[7]=t7&mask;
}

// ============================================================================
// v5.0 Warp-Uniform Early-Exit Bernstein-Yang divsteps-30 Modular Inversion
//   - 0 bytes stack frame, 0 bytes spill, ~88 regs, ~8-9x faster than Fermat!
//   - Exact 20 rounds (600 divsteps > 590 worst-case bound for 256-bit divsteps2)
//   - Warp-uniform early exit (__all_sync(__activemask(), g == 0)) after round 11
//   - Strict [-M, M-1] clamp invariant; handles a == 0 -> 0 cleanly
// ============================================================================
struct S288 { uint32_t v[9]; };

__device__ __forceinline__ void by_update_fg_30(
    S288& f, S288& g, int32_t u, int32_t v, int32_t q, int32_t r)
{
    int64_t cf = 0, cg = 0;
    uint32_t nf[9], ng[9];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int64_t fi = (int64_t)(uint64_t)f.v[i];
        int64_t gi = (int64_t)(uint64_t)g.v[i];
        cf += (int64_t)u * fi + (int64_t)v * gi;
        cg += (int64_t)q * fi + (int64_t)r * gi;
        nf[i] = (uint32_t)cf; cf >>= 32;
        ng[i] = (uint32_t)cg; cg >>= 32;
    }
    {
        int64_t f8 = (int64_t)(int32_t)f.v[8];
        int64_t g8 = (int64_t)(int32_t)g.v[8];
        cf += (int64_t)u * f8 + (int64_t)v * g8;
        cg += (int64_t)q * f8 + (int64_t)r * g8;
        nf[8] = (uint32_t)cf; cf >>= 32;
        ng[8] = (uint32_t)cg; cg >>= 32;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        f.v[i] = __funnelshift_r(nf[i], nf[i + 1], 30);
        g.v[i] = __funnelshift_r(ng[i], ng[i + 1], 30);
    }
    f.v[8] = __funnelshift_r(nf[8], (uint32_t)cf, 30);
    g.v[8] = __funnelshift_r(ng[8], (uint32_t)cg, 30);
}

template<bool USE_N>
__device__ __forceinline__ void by_update_de_30(
    S288& d, S288& e, int32_t u, int32_t v, int32_t q, int32_t r)
{
    const uint32_t* M = USE_N ? DC_N : DC_Q;
    const uint32_t INV32 = USE_N ? SM9_N_INV32 : SM9_Q_INV32;
    uint32_t t0d = (uint32_t)((int64_t)u * (uint64_t)d.v[0] + (int64_t)v * (uint64_t)e.v[0]);
    uint32_t t0e = (uint32_t)((int64_t)q * (uint64_t)d.v[0] + (int64_t)r * (uint64_t)e.v[0]);
    // Centered signed reduction multipliers in [-2^29, 2^29 - 1] keep |cd|,|ce| < 0.5 * 2^63 (zero overflow).
    int64_t md_s = (int64_t)((int32_t)((t0d * INV32) << 2) >> 2);
    int64_t me_s = (int64_t)((int32_t)((t0e * INV32) << 2) >> 2);

    int64_t cd = 0, ce = 0;
    uint32_t nd[9], ne[9];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int64_t di = (int64_t)(uint64_t)d.v[i];
        int64_t ei = (int64_t)(uint64_t)e.v[i];
        int64_t mi = (int64_t)(uint64_t)M[i];
        cd += (int64_t)u * di + (int64_t)v * ei + md_s * mi;
        ce += (int64_t)q * di + (int64_t)r * ei + me_s * mi;
        nd[i] = (uint32_t)cd; cd >>= 32;
        ne[i] = (uint32_t)ce; ce >>= 32;
    }
    {
        int64_t d8 = (int64_t)(int32_t)d.v[8];
        int64_t e8 = (int64_t)(int32_t)e.v[8];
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

    // Branchless single-step clamp from (-1.5*M, 1.5*M) into [-M, M):
    // if x < 0 -> x + M; else -> x - M (implemented as x + (M ^ inv) + (inv != 0)).
    auto clamp = [&](S288& x) {
        uint32_t inv = ~((uint32_t)((int32_t)x.v[8] >> 31));
        uint32_t dummy;
        asm volatile(
            "add.cc.u32   %9, %18, 1;\n\t"
            "addc.cc.u32  %0, %0, %10;\n\t" "addc.cc.u32 %1, %1, %11;\n\t"
            "addc.cc.u32  %2, %2, %12;\n\t" "addc.cc.u32 %3, %3, %13;\n\t"
            "addc.cc.u32  %4, %4, %14;\n\t" "addc.cc.u32 %5, %5, %15;\n\t"
            "addc.cc.u32  %6, %6, %16;\n\t" "addc.cc.u32 %7, %7, %17;\n\t"
            "addc.u32     %8, %8, %18;\n\t"
            : "+r"(x.v[0]),"+r"(x.v[1]),"+r"(x.v[2]),"+r"(x.v[3]),
              "+r"(x.v[4]),"+r"(x.v[5]),"+r"(x.v[6]),"+r"(x.v[7]),"+r"(x.v[8]),
              "=r"(dummy)
            : "r"(M[0]^inv),"r"(M[1]^inv),"r"(M[2]^inv),"r"(M[3]^inv),
              "r"(M[4]^inv),"r"(M[5]^inv),"r"(M[6]^inv),"r"(M[7]^inv),
              "r"(inv)
        );
        (void)dummy;
    };
    clamp(d);
    clamp(e);
}

template<bool USE_N, bool EARLY_EXIT = true>
__device__ __noinline__ void mod_inv_divsteps(U256& out, const U256& a) {
    const uint32_t* M  = USE_N ? DC_N    : DC_Q;
    const uint32_t* R2 = USE_N ? DC_N_R2 : DC_Q_R2;
    S288 f, g, d, e;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        f.v[i] = M[i];
        g.v[i] = a.v[i];
        d.v[i] = 0u;
        e.v[i] = R2[i];
    }
    f.v[8] = 0u; g.v[8] = 0u; d.v[8] = 0u; e.v[8] = 0u;

    // Bernstein-Yang / Wuille-Maxwell divsteps2 (proven <= 590 steps for all 256-bit inputs; 20*30 = 600 steps).
    int32_t zeta = -1;
    unsigned mask = __activemask();
    #pragma unroll 1
    for (int round = 0; round < 20; ++round) {
        if constexpr (EARLY_EXIT) {
            if (round >= 11) {
                uint32_t gnz = g.v[0]|g.v[1]|g.v[2]|g.v[3]|g.v[4]|g.v[5]|g.v[6]|g.v[7]|g.v[8];
                if (__all_sync(mask, gnz == 0u)) break;
            }
        }
        uint32_t f0 = f.v[0], g0 = g.v[0];
        uint32_t u = 1u, v = 0u, q = 0u, r = 1u;
        #pragma unroll
        for (int step = 0; step < 30; ++step) {
            int32_t swap = (zeta >> 31) & (-(int32_t)(g0 & 1u));
            uint32_t uswap = (uint32_t)swap;
            uint32_t nf0 = (f0 & ~uswap) | (g0 & uswap);
            uint32_t ng0 = (g0 & ~uswap) | ((0u - f0) & uswap);
            uint32_t nu  = (u  & ~uswap) | (q  & uswap);
            uint32_t nv  = (v  & ~uswap) | (r  & uswap);
            uint32_t nq  = (q  & ~uswap) | ((0u - u) & uswap);
            uint32_t nr  = (r  & ~uswap) | ((0u - v) & uswap);
            zeta = (zeta ^ swap) - 1;
            uint32_t addm = 0u - (ng0 & 1u);
            g0 = (ng0 + (nf0 & addm)) >> 1;
            f0 = nf0;
            u = nu << 1; v = nv << 1;
            q = nq + (nu & addm);
            r = nr + (nv & addm);
        }
        by_update_fg_30(f, g, (int32_t)u, (int32_t)v, (int32_t)q, (int32_t)r);
        by_update_de_30<USE_N>(d, e, (int32_t)u, (int32_t)v, (int32_t)q, (int32_t)r);
    }

    uint32_t dneg = (uint32_t)((int32_t)d.v[8] >> 31);
    U256 res;
    asm volatile(
        "add.cc.u32  %0, %8,  %16;\n\t" "addc.cc.u32 %1, %9,  %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t" "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t" "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t" "addc.u32    %7, %15, %23;\n\t"
        : "=r"(res.v[0]),"=r"(res.v[1]),"=r"(res.v[2]),"=r"(res.v[3]),
          "=r"(res.v[4]),"=r"(res.v[5]),"=r"(res.v[6]),"=r"(res.v[7])
        : "r"(d.v[0]),"r"(d.v[1]),"r"(d.v[2]),"r"(d.v[3]),
          "r"(d.v[4]),"r"(d.v[5]),"r"(d.v[6]),"r"(d.v[7]),
          "r"(M[0]&dneg),"r"(M[1]&dneg),"r"(M[2]&dneg),"r"(M[3]&dneg),
          "r"(M[4]&dneg),"r"(M[5]&dneg),"r"(M[6]&dneg),"r"(M[7]&dneg)
    );
    U256 neg_res;
    if constexpr (USE_N) fn_neg(neg_res, res);
    else                 fp_neg(neg_res, res);
    uint32_t fneg = (uint32_t)((int32_t)f.v[8] >> 31);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out.v[i] = (res.v[i] & ~fneg) | (neg_res.v[i] & fneg);
    }
}

__device__ __forceinline__ void fp_inv(U256& r, const U256& a)    { mod_inv_divsteps<false, true>(r, a); }
__device__ __forceinline__ void fn_inv(U256& r, const U256& a)    { mod_inv_divsteps<true,  true>(r, a); }
__device__ __forceinline__ void fp_inv_ct(U256& r, const U256& a) { mod_inv_divsteps<false, false>(r, a); }
__device__ __forceinline__ void fn_inv_ct(U256& r, const U256& a) { mod_inv_divsteps<true,  false>(r, a); }

// Reference Fermat inversion in Fp (retained for verification cross-checks)
static __device__ __noinline__ void fp_inv_fermat(U256& r, const U256& a) {
    // q - 2 = 0xB640000002A3A6F1D603AB4FF58EC74521F2934B1A7AEEDBE56F9B27E351457B
    const uint32_t exp[8] = {
        0xE351457Bu, 0xE56F9B27u, 0x1A7AEEDBu, 0x21F2934Bu,
        0xF58EC745u, 0xD603AB4Fu, 0x02A3A6F1u, 0xB6400000u
    };
    U256 tab[16];
    fp_set_one(tab[0]);
    u256_copy(tab[1], a);
    for (int i = 2; i < 16; ++i) fp_mul(tab[i], tab[i-1], a);

    U256 acc;
    fp_set_one(acc);
    bool started = false;
    for (int w = 7; w >= 0; --w) {
        uint32_t word = exp[w];
        for (int nib = 7; nib >= 0; --nib) {
            uint32_t d = (word >> (nib * 4)) & 0xFu;
            if (started) {
                fp_sqr(acc, acc); fp_sqr(acc, acc); fp_sqr(acc, acc); fp_sqr(acc, acc);
                if (d) fp_mul(acc, acc, tab[d]);
            } else if (d) {
                u256_copy(acc, tab[d]);
                started = true;
            }
        }
    }
    u256_copy(r, acc);
}

// Reference Fermat inversion mod N (retained for verification cross-checks)
static __device__ __noinline__ void fn_inv_fermat(U256& r, const U256& a) {
    // N - 2 = 0xB640000002A3A6F1D603AB4FF58EC74449F2934B18EA8BEEE56EE19CD69ECF23
    const uint32_t exp[8] = {
        0xD69ECF23u, 0xE56EE19Cu, 0x18EA8BEEu, 0x49F2934Bu,
        0xF58EC744u, 0xD603AB4Fu, 0x02A3A6F1u, 0xB6400000u
    };
    U256 tab[16];
    u256_load_const(tab[0], DC_N_R);
    u256_copy(tab[1], a);
    for (int i = 2; i < 16; ++i) fn_mul(tab[i], tab[i-1], a);

    U256 acc;
    u256_load_const(acc, DC_N_R);
    bool started = false;
    for (int w = 7; w >= 0; --w) {
        uint32_t word = exp[w];
        for (int nib = 7; nib >= 0; --nib) {
            uint32_t d = (word >> (nib * 4)) & 0xFu;
            if (started) {
                fn_sqr(acc, acc); fn_sqr(acc, acc); fn_sqr(acc, acc); fn_sqr(acc, acc);
                if (d) fn_mul(acc, acc, tab[d]);
            } else if (d) {
                u256_copy(acc, tab[d]);
                started = true;
            }
        }
    }
    u256_copy(r, acc);
}

// ============================================================================
// Fp2 = Fp[u] / (u^2 + 2)  (i.e. u^2 = -2)
// ============================================================================

__device__ __forceinline__ void fp2_zero(Fp2& r) { u256_zero(r.c0); u256_zero(r.c1); }
__device__ __forceinline__ void fp2_set_one(Fp2& r) { fp_set_one(r.c0); u256_zero(r.c1); }
__device__ __forceinline__ void fp2_copy(Fp2& r, const Fp2& a) { u256_copy(r.c0, a.c0); u256_copy(r.c1, a.c1); }
__device__ __forceinline__ void fp2_add(Fp2& r, const Fp2& a, const Fp2& b) { fp_add(r.c0, a.c0, b.c0); fp_add(r.c1, a.c1, b.c1); }
__device__ __forceinline__ void fp2_sub(Fp2& r, const Fp2& a, const Fp2& b) { fp_sub(r.c0, a.c0, b.c0); fp_sub(r.c1, a.c1, b.c1); }
__device__ __forceinline__ void fp2_neg(Fp2& r, const Fp2& a) { fp_neg(r.c0, a.c0); fp_neg(r.c1, a.c1); }
__device__ __forceinline__ void fp2_conj(Fp2& r, const Fp2& a) { u256_copy(r.c0, a.c0); fp_neg(r.c1, a.c1); }
__device__ __forceinline__ void fp2_dbl(Fp2& r, const Fp2& a) { fp_dbl(r.c0, a.c0); fp_dbl(r.c1, a.c1); }
__device__ __forceinline__ void fp2_tpl(Fp2& r, const Fp2& a) { fp_tpl(r.c0, a.c0); fp_tpl(r.c1, a.c1); }
__device__ __forceinline__ void fp2_half(Fp2& r, const Fp2& a) { fp_half(r.c0, a.c0); fp_half(r.c1, a.c1); }

// Multiply by u: (c0 + c1*u)*u = -2*c1 + c0*u
__device__ __forceinline__ void fp2_mul_u(Fp2& r, const Fp2& a) {
    U256 t;
    fp_dbl(t, a.c1);
    u256_copy(r.c1, a.c0);
    fp_neg(r.c0, t);
}

// Multiply by Fp scalar
__device__ __forceinline__ void fp2_mul_fp(Fp2& r, const Fp2& a, const U256& s) {
    fp_mul(r.c0, a.c0, s);
    fp_mul(r.c1, a.c1, s);
}

// Low-register sequential Karatsuba Fp2 -> signed U544 (lowest spill in Miller!)
__device__ __forceinline__ void fp2_mul_u544_lo(Fp2Dbl544& r, const Fp2& a, const Fp2& b) {
    U544 u0, u1, u2;
    {
        U512 v0; fp_mul_u512(v0, a.c0, b.c0);
        #pragma unroll
        for (int i = 0; i < 16; ++i) u0.v[i] = v0.v[i];
        u0.hi = 0;
    }
    {
        U512 v1; fp_mul_u512(v1, a.c1, b.c1);
        #pragma unroll
        for (int i = 0; i < 16; ++i) u1.v[i] = v1.v[i];
        u1.hi = 0;
    }
    u544_sub2(r.c0, u0, u1);
    u544_add(u0, u0, u1);
    {
        U256 s0, s1; fp_add(s0, a.c0, a.c1); fp_add(s1, b.c0, b.c1);
        U512 t2; fp_mul_u512(t2, s0, s1);
        #pragma unroll
        for (int i = 0; i < 16; ++i) u2.v[i] = t2.v[i];
        u2.hi = 0;
    }
    u544_sub(r.c1, u2, u0);
}

// Lazy Karatsuba Fp2 multiplication -> signed U544 Fp2Dbl544 (ILP=2 dual Comba!)
__device__ __forceinline__ void fp2_mul_u544(Fp2Dbl544& r, const Fp2& a, const Fp2& b) {
    U512 v0, v1, t2; U256 s0, s1;
    fp_mul_u512_x2(v0, a.c0, b.c0, v1, a.c1, b.c1);
    fp_add(s0, a.c0, a.c1); fp_add(s1, b.c0, b.c1);
    fp_mul_u512(t2, s0, s1);
    U544 u0, u1, u2;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { u0.v[i]=v0.v[i]; u1.v[i]=v1.v[i]; u2.v[i]=t2.v[i]; }
    u0.hi = 0; u1.hi = 0; u2.hi = 0;
    u544_sub(u2, u2, u0); u544_sub(r.c1, u2, u1);
    u544_sub2(r.c0, u0, u1);
}

// Lazy Complex Fp2 squaring -> signed U544 Fp2Dbl544 (ONLY 2 Fp muls, 100% ILP=2!)
__device__ __forceinline__ void fp2_sqr_u544(Fp2Dbl544& r, const Fp2& a) {
    U512 v0, t0; U256 s0, t1, s1;
    fp_add(s0, a.c0, a.c1);
    fp_dbl(t1, a.c1); fp_sub(s1, a.c0, t1);
    fp_mul_u512_x2(v0, a.c0, a.c1, t0, s0, s1);
    U544 u0, u1;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { u0.v[i]=t0.v[i]; u1.v[i]=v0.v[i]; }
    u0.hi = 0; u1.hi = 0;
    u544_add(r.c0, u0, u1);
    u544_add(r.c1, u1, u1);
}

// Low-register inlined Comba U544 Fp2 mul (ILP=2 dual Comba, 0 spill in 252-reg G2!)
__device__ __forceinline__ void fp2_mul_in(Fp2& r, const Fp2& a, const Fp2& b) {
    U512 v0, v1;
    fp_mul_u512_x2(v0, a.c0, b.c0, v1, a.c1, b.c1);
    U544 u0, u1, d0, sum01;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { u0.v[i] = v0.v[i]; u1.v[i] = v1.v[i]; }
    u0.hi = 0; u1.hi = 0;
    u544_sub2(d0, u0, u1);
    u544_add(sum01, u0, u1);
    U256 rc0;
    fp_mont_red_u544_small<false>(rc0, d0);
    U256 s0, s1;
    fp_add(s0, a.c0, a.c1);
    fp_add(s1, b.c0, b.c1);
    U512 t2;
    fp_mul_u512(t2, s0, s1);
    U544 u2, d1;
    #pragma unroll
    for (int i = 0; i < 16; ++i) u2.v[i] = t2.v[i];
    u2.hi = 0;
    u544_sub(d1, u2, sum01);
    fp_mont_red_u544_small<false>(r.c1, d1);
    r.c0 = rc0;
}

__device__ __forceinline__ void fp2_mul_lo_in(Fp2& r, const Fp2& a, const Fp2& b) {
    fp2_mul_in(r, a, b);
}

// Low-register inlined Comba U544 Fp2 sqr (ONLY 2 Fp muls + ILP=2 dual MontRed!)
__device__ __forceinline__ void fp2_sqr_in(Fp2& r, const Fp2& a) {
    Fp2Dbl544 d;
    fp2_sqr_u544(d, a);
    fp_mont_red_u544_small_x2<false>(r.c0, d.c0, r.c1, d.c1);
}

__device__ __forceinline__ void fp2_sqr_lo_in(Fp2& r, const Fp2& a) {
    Fp2Dbl544 d;
    fp2_sqr_u544(d, a);
    fp_mont_red_u544_small<false>(r.c0, d.c0);
    fp_mont_red_u544_small<false>(r.c1, d.c1);
}

// v9.0 Lazy Fp2 mul-sub: r = a*b - c*d (ILP=2 dual MontRed!)
__device__ __forceinline__ void fp2_mul_sub_lazy(Fp2& r, const Fp2& a, const Fp2& b, const Fp2& c, const Fp2& d) {
    Fp2Dbl544 p1, p2;
    fp2_mul_u544(p1, a, b);
    fp2_mul_u544(p2, c, d);
    u544_sub(p1.c0, p1.c0, p2.c0);
    u544_sub(p1.c1, p1.c1, p2.c1);
    fp_mont_red_u544_small_x2<true>(r.c0, p1.c0, r.c1, p1.c1);
}

// Low-register single-chain Fp2 mul-sub-sqr: r = a*b - c^2 (ONLY 2 MontReds instead of 4! Saves 126 MontReds/G2 PM!)
__device__ __forceinline__ void fp2_mul_sub_sqr_lazy_lo(Fp2& r, const Fp2& a, const Fp2& b, const Fp2& c) {
    Fp2Dbl544 p1, p2;
    fp2_mul_u544_lo(p1, a, b);
    fp2_sqr_u544(p2, c);
    u544_sub(p1.c0, p1.c0, p2.c0);
    u544_sub(p1.c1, p1.c1, p2.c1);
    fp_mont_red_u544_small<true>(r.c0, p1.c0);
    fp_mont_red_u544_small<true>(r.c1, p1.c1);
}

// Low-register single-chain Fp2 mul-sub for OCC=12 (168-reg) G2 kernels
__device__ __forceinline__ void fp2_mul_sub_lazy_lo(Fp2& r, const Fp2& a, const Fp2& b, const Fp2& c, const Fp2& d) {
    Fp2Dbl544 p1, p2;
    fp2_mul_u544_lo(p1, a, b);
    fp2_mul_u544_lo(p2, c, d);
    u544_sub(p1.c0, p1.c0, p2.c0);
    u544_sub(p1.c1, p1.c1, p2.c1);
    fp_mont_red_u544_small<true>(r.c0, p1.c0);
    fp_mont_red_u544_small<true>(r.c1, p1.c1);
}

// v9.0 Lazy Fp2 mul-sub2: r = a*b - 2*c*d (ILP=2 zero-IMAD 8Q dual MontRed!)
__device__ __forceinline__ void fp2_mul_sub2_lazy(Fp2& r, const Fp2& a, const Fp2& b, const Fp2& c, const Fp2& d) {
    Fp2Dbl544 p1, p2;
    fp2_mul_u544(p1, a, b);
    fp2_mul_u544(p2, c, d);
    u544_sub2(p1.c0, p1.c0, p2.c0);
    u544_sub2(p1.c1, p1.c1, p2.c1);
    fp_mont_red_u544_8q_x2(r.c0, p1.c0, r.c1, p1.c1);
}

__device__ __forceinline__ void fp2_mul_sub_dbl_lazy(Fp2& r, const Fp2& a, const Fp2& b, const Fp2& c, const Fp2& d) {
    Fp2Dbl544 p1, p2;
    fp2_mul_u544(p1, a, b);
    fp2_mul_u544(p2, c, d);
    u544_sub(p1.c0, p1.c0, p2.c0); u544_dbl(p1.c0, p1.c0);
    u544_sub(p1.c1, p1.c1, p2.c1); u544_dbl(p1.c1, p1.c1);
    fp_mont_red_u544_8q_x2(r.c0, p1.c0, r.c1, p1.c1);
}

__device__ __forceinline__ void fp2_mul_sub_dbl_lazy_lo(Fp2& r, const Fp2& a, const Fp2& b, const Fp2& c, const Fp2& d) {
    Fp2Dbl544 p1, p2;
    fp2_mul_u544(p1, a, b);
    fp2_mul_u544(p2, c, d);
    u544_sub(p1.c0, p1.c0, p2.c0); u544_dbl(p1.c0, p1.c0);
    u544_sub(p1.c1, p1.c1, p2.c1); u544_dbl(p1.c1, p1.c1);
    fp_mont_red_u544_8q(r.c0, p1.c0);
    fp_mont_red_u544_8q(r.c1, p1.c1);
}

// v9.0 Lazy Fp2 sqr-sub3: r = g^2 - 3*e^2 (ILP=2 zero-IMAD 8Q dual MontRed!)
__device__ __forceinline__ void fp2_sqr_sub3_lazy(Fp2& r, const Fp2& g, const Fp2& e) {
    Fp2Dbl544 p1, p2;
    fp2_sqr_u544(p1, g);
    fp2_sqr_u544(p2, e);
    u544_sub(p1.c0, p1.c0, p2.c0); u544_sub2(p1.c0, p1.c0, p2.c0);
    u544_sub(p1.c1, p1.c1, p2.c1); u544_sub2(p1.c1, p1.c1, p2.c1);
    fp_mont_red_u544_8q_x2(r.c0, p1.c0, r.c1, p1.c1);
}

// Lazy Karatsuba Comba U544 Fp2 multiplication (7.24 G/s on RTX 5060 Ti!)
static __device__ __noinline__ void fp2_mul(Fp2& r, const Fp2& a, const Fp2& b) {
    fp2_mul_in(r, a, b);
}

// Complex Comba U544 Fp2 squaring (8.90 G/s on RTX 5060 Ti!)
static __device__ __noinline__ void fp2_sqr(Fp2& r, const Fp2& a) {
    fp2_sqr_in(r, a);
}

__device__ __forceinline__ void fp2_inv(Fp2& r, const Fp2& a) {
    U256 t0, t1, t2;
    fp_sqr(t0, a.c0);
    fp_sqr(t1, a.c1);
    fp_dbl(t1, t1);
    fp_add(t0, t0, t1);
    fp_inv(t2, t0);
    fp_mul(r.c0, a.c0, t2);
    fp_mul(t0, a.c1, t2);
    fp_neg(r.c1, t0);
}

// ============================================================================
// Fp6 = Fp2[v] / (v^3 - u)
// ============================================================================

__device__ __forceinline__ void fp6_zero(Fp6& r) { fp2_zero(r.c0); fp2_zero(r.c1); fp2_zero(r.c2); }
__device__ __forceinline__ void fp6_set_one(Fp6& r) { fp2_set_one(r.c0); fp2_zero(r.c1); fp2_zero(r.c2); }
__device__ __forceinline__ void fp6_copy(Fp6& r, const Fp6& a) { fp2_copy(r.c0, a.c0); fp2_copy(r.c1, a.c1); fp2_copy(r.c2, a.c2); }
__device__ __forceinline__ void fp6_add(Fp6& r, const Fp6& a, const Fp6& b) {
    fp2_add(r.c0, a.c0, b.c0); fp2_add(r.c1, a.c1, b.c1); fp2_add(r.c2, a.c2, b.c2);
}
__device__ __forceinline__ void fp6_sub(Fp6& r, const Fp6& a, const Fp6& b) {
    fp2_sub(r.c0, a.c0, b.c0); fp2_sub(r.c1, a.c1, b.c1); fp2_sub(r.c2, a.c2, b.c2);
}
__device__ __forceinline__ void fp6_neg(Fp6& r, const Fp6& a) {
    fp2_neg(r.c0, a.c0); fp2_neg(r.c1, a.c1); fp2_neg(r.c2, a.c2);
}
__device__ __forceinline__ void fp6_mul_v(Fp6& r, const Fp6& a) {
    Fp2 t; fp2_mul_u(t, a.c2);
    fp2_copy(r.c2, a.c1);
    fp2_copy(r.c1, a.c0);
    fp2_copy(r.c0, t);
}

// Zero-Spill Karatsuba Comba U544 Fp6 mul (eliminates 884B spill storm in Torus/Pairing/GT!)
static __device__ __noinline__ void fp6_mul(Fp6& r, const Fp6& a, const Fp6& b) {
    Fp2 v0, v1, v2, t0, t1, s0, s1;
    fp2_mul_in(v0, a.c0, b.c0);
    fp2_mul_in(v1, a.c1, b.c1);
    fp2_mul_in(v2, a.c2, b.c2);

    fp2_add(s0, a.c1, a.c2); fp2_add(s1, b.c1, b.c2);
    fp2_mul_in(t0, s0, s1); fp2_sub(t0, t0, v1); fp2_sub(t0, t0, v2);
    fp2_mul_u(t0, t0); fp2_add(t0, t0, v0);

    fp2_add(s0, a.c0, a.c1); fp2_add(s1, b.c0, b.c1);
    fp2_mul_in(t1, s0, s1); fp2_sub(t1, t1, v0); fp2_sub(t1, t1, v1);
    Fp2 v2u; fp2_mul_u(v2u, v2); fp2_add(t1, t1, v2u);

    fp2_add(s0, a.c0, a.c2); fp2_add(s1, b.c0, b.c2);
    fp2_mul_in(s0, s0, s1); fp2_sub(s0, s0, v0); fp2_sub(s0, s0, v2);
    fp2_add(r.c2, s0, v1);
    r.c0 = t0; r.c1 = t1;
}

// Lazy Chung-Hasan SQR2 Comba U544 Fp6 squaring: 12 Fp muls + ONLY 6 reductions!
static __device__ __noinline__ void fp6_sqr(Fp6& r, const Fp6& a) {
    Fp2Dbl544 s0, s1, s2, s3, s4;
    Fp2 tmp, rc0, rc1, rc2;
    fp2_sqr_u544(s0, a.c0);
    fp2_mul_u544(s1, a.c0, a.c1); u544_dbl(s1.c0, s1.c0); u544_dbl(s1.c1, s1.c1);
    fp2_sub(tmp, a.c0, a.c1); fp2_add(tmp, tmp, a.c2); fp2_sqr_u544(s2, tmp);
    fp2_mul_u544(s3, a.c1, a.c2); u544_dbl(s3.c0, s3.c0); u544_dbl(s3.c1, s3.c1);
    fp2_sqr_u544(s4, a.c2);

    {
        U544 u0, u1;
        u544_sub2(u0, s0.c0, s3.c1); u544_add(u1, s0.c1, s3.c0);
        fp_mont_red_u544(rc0.c0, u0); fp_mont_red_u544(rc0.c1, u1);
    }
    {
        U544 u0, u1;
        u544_sub2(u0, s1.c0, s4.c1); u544_add(u1, s1.c1, s4.c0);
        fp_mont_red_u544(rc1.c0, u0); fp_mont_red_u544(rc1.c1, u1);
    }
    {
        U544 u0, u1;
        u544_add(u0, s1.c0, s2.c0); u544_add(u0, u0, s3.c0); u544_sub(u0, u0, s0.c0); u544_sub(u0, u0, s4.c0);
        u544_add(u1, s1.c1, s2.c1); u544_add(u1, u1, s3.c1); u544_sub(u1, u1, s0.c1); u544_sub(u1, u1, s4.c1);
        fp_mont_red_u544(rc2.c0, u0); fp_mont_red_u544(rc2.c1, u1);
    }
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

// Lazy Sparse Comba U544 Fp6 mul by (b0 + b1*v): 15 Fp muls + ONLY 6 reductions (0 spill w/ __noinline__ line ops!)
static __device__ __noinline__ void fp6_mul_01(Fp6& r, const Fp6& a, const Fp2& b0, const Fp2& b1) {
    Fp2Dbl544 a0b0, a1b1, t0;
    Fp2 s0, s1, rc0, rc1, rc2;
    fp2_mul_u544(a0b0, a.c0, b0);
    fp2_mul_u544(a1b1, a.c1, b1);

    fp2_mul_u544(t0, a.c2, b1);
    {
        U544 u0, u1;
        u544_sub2(u0, a0b0.c0, t0.c1);
        u544_add(u1, a0b0.c1, t0.c0);
        fp_mont_red_u544_small<true>(rc0.c0, u0);
        fp_mont_red_u544_small<true>(rc0.c1, u1);
    }

    fp2_add(s0, a.c0, a.c1); fp2_add(s1, b0, b1);
    fp2_mul_u544(t0, s0, s1);
    u544_sub(t0.c0, t0.c0, a0b0.c0); u544_sub(t0.c0, t0.c0, a1b1.c0);
    u544_sub(t0.c1, t0.c1, a0b0.c1); u544_sub(t0.c1, t0.c1, a1b1.c1);
    fp_mont_red_u544(rc1.c0, t0.c0);
    fp_mont_red_u544(rc1.c1, t0.c1);

    fp2_mul_u544(t0, a.c2, b0);
    u544_add(t0.c0, t0.c0, a1b1.c0);
    u544_add(t0.c1, t0.c1, a1b1.c1);
    fp_mont_red_u544_small<true>(rc2.c0, t0.c0);
    fp_mont_red_u544_small<true>(rc2.c1, t0.c1);

    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

// Sparse Comba U544 Fp6 mul by (b1*v): 9 Fp muls + ONLY 6 reductions!
static __device__ __noinline__ void fp6_mul_1(Fp6& r, const Fp6& a, const Fp2& b1) {
    Fp2Dbl544 t0;
    Fp2 rc0, rc1, rc2;
    fp2_mul_u544(t0, a.c2, b1);
    {
        U544 u0; u544_neg2(u0, t0.c1);
        fp_mont_red_u544_small<true>(rc0.c0, u0);
        fp_mont_red_u544_small<false>(rc0.c1, t0.c0);
    }
    fp2_mul_u544(t0, a.c0, b1);
    fp_mont_red_u544_small<false>(rc1.c0, t0.c0);
    fp_mont_red_u544_small<false>(rc1.c1, t0.c1);
    fp2_mul_u544(t0, a.c1, b1);
    fp_mont_red_u544_small<false>(rc2.c0, t0.c0);
    fp_mont_red_u544_small<false>(rc2.c1, t0.c1);
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

static __device__ __noinline__ void fp6_inv(Fp6& r, const Fp6& a) {
    Fp2 A, B, C, t0, t1, F, Finv;
    fp2_sqr(t0, a.c0); fp2_mul(t1, a.c1, a.c2); fp2_mul_u(t1, t1); fp2_sub(A, t0, t1);
    fp2_sqr(t0, a.c2); fp2_mul_u(t0, t0); fp2_mul(t1, a.c0, a.c1); fp2_sub(B, t0, t1);
    fp2_sqr(t0, a.c1); fp2_mul(t1, a.c0, a.c2); fp2_sub(C, t0, t1);

    fp2_mul(t0, a.c2, B); fp2_mul(t1, a.c1, C); fp2_add(t0, t0, t1); fp2_mul_u(t0, t0);
    fp2_mul(t1, a.c0, A); fp2_add(F, t1, t0);
    fp2_inv(Finv, F);
    fp2_mul(r.c0, A, Finv);
    fp2_mul(r.c1, B, Finv);
    fp2_mul(r.c2, C, Finv);
}

// ============================================================================
// Fp12 = Fp6[w] / (w^2 - v)
// ============================================================================

__device__ __forceinline__ void fp12_set_one(Fp12& r) { fp6_set_one(r.c0); fp6_zero(r.c1); }
__device__ __forceinline__ void fp12_copy(Fp12& r, const Fp12& a) { fp6_copy(r.c0, a.c0); fp6_copy(r.c1, a.c1); }
__device__ __forceinline__ void fp12_conj(Fp12& r, const Fp12& a) { fp6_copy(r.c0, a.c0); fp6_neg(r.c1, a.c1); }

static __device__ __noinline__ void fp12_mul(Fp12& r, const Fp12& a, const Fp12& b) {
    Fp6 t0, t1, t2, t3;
    fp6_mul(t0, a.c0, b.c0);
    fp6_mul(t1, a.c1, b.c1);
    fp6_add(t2, a.c0, a.c1);
    fp6_add(t3, b.c0, b.c1);
    fp6_mul(t2, t2, t3);
    fp6_sub(t2, t2, t0);
    fp6_sub(r.c1, t2, t1);
    fp6_mul_v(t3, t1);
    fp6_add(r.c0, t0, t3);
}

// Complex Fp12 squaring: 2 Fp6 muls (36 Fp muls instead of 54!)
static __device__ __noinline__ void fp12_sqr(Fp12& r, const Fp12& a) {
    Fp6 ab, t0, t1;
    fp6_mul(ab, a.c0, a.c1);
    fp6_add(t0, a.c0, a.c1);
    fp6_mul_v(t1, a.c1);
    fp6_add(t1, a.c0, t1);
    fp6_mul(t0, t0, t1);
    fp6_sub(t0, t0, ab);
    fp6_mul_v(t1, ab);
    fp6_sub(r.c0, t0, t1);
    fp6_add(r.c1, ab, ab);
}

// Sparse multiplication for M-type twist line: l = (l00 + l01*v) + (l11*v)*w
// Only 13 Fp2 muls = 39 Fp muls (saves 15 Fp muls per Miller step!)
static __device__ __noinline__ void fp12_mul_sparse(Fp12& r, const Fp12& a, const Fp2& l00, const Fp2& l01, const Fp2& l11) {
    Fp6 t0, t1, t2;
    Fp2 b01;
    fp6_mul_01(t0, a.c0, l00, l01);
    fp6_mul_1(t1, a.c1, l11);
    fp6_add(t2, a.c0, a.c1);
    fp2_add(b01, l01, l11);
    fp6_mul_01(t2, t2, l00, b01);
    fp6_sub(t2, t2, t0);
    fp6_sub(r.c1, t2, t1);
    fp6_mul_v(t2, t1);
    fp6_add(r.c0, t0, t2);
}

// Granger-Scott Cyclotomic Subgroup Squaring in G_{Phi_6}(Fp2):
// ONLY 6 Fp2 squarings = 12 Fp multiplications!! (3x faster than general Fp12 squaring!)
// Uses Fp4 squaring: (a + b*w)^2 where w^2 = v => (a^2 + b^2*v, 2*a*b)
// Lazy Comba U544 Fp4 squaring: 6 Fp muls + ONLY 4 small reductions (ZERO k*Q multiply!)
__device__ __forceinline__ void fp4_sqr_in(Fp2& r0, Fp2& r1, const Fp2& a, const Fp2& b) {
    Fp2Dbl544 t0, t1, t2;
    Fp2 ab;
    fp2_sqr_u544(t0, a);
    fp2_sqr_u544(t1, b);
    fp2_add(ab, a, b);
    fp2_sqr_u544(t2, ab);
    u544_sub(t2.c0, t2.c0, t0.c0); u544_sub(t2.c0, t2.c0, t1.c0);
    u544_sub(t2.c1, t2.c1, t0.c1); u544_sub(t2.c1, t2.c1, t1.c1);
    fp_mont_red_u544_small<true>(r1.c0, t2.c0);
    fp_mont_red_u544_small<true>(r1.c1, t2.c1);
    U544 u0, u1;
    u544_sub2(u0, t0.c0, t1.c1);
    u544_add(u1, t0.c1, t1.c0);
    fp_mont_red_u544_small<true>(r0.c0, u0);
    fp_mont_red_u544_small<true>(r0.c1, u1);
}

static __device__ __noinline__ void fp4_sqr(Fp2& r0, Fp2& r1, const Fp2& a, const Fp2& b) {
    fp4_sqr_in(r0, r1, a, b);
}

static __device__ __noinline__ void fp12_sqr_cyc(Fp12& r, const Fp12& a) {
    // Re-index Fp12 as 3 Fp4 elements:
    // z0 = a.c0.c0, z4 = a.c0.c1, z3 = a.c0.c2
    // z2 = a.c1.c0, z1 = a.c1.c1, z5 = a.c1.c2
    // Pairings: (a.c0.c0, a.c1.c1), (a.c1.c0, a.c0.c2), (a.c0.c1, a.c1.c2)
    Fp2 t00, t01, t10, t11, t20, t21, tmp;
    // Note: in Fp12 = Fp2[w]/(w^6 - u):
    // a = g0 + g1*w + g2*w^2 + g3*w^3 + g4*w^4 + g5*w^5
    // where g0=c0.c0, g2=c0.c1, g4=c0.c2, g1=c1.c0, g3=c1.c1, g5=c1.c2
    // Granger-Scott uses Fp4 = Fp2[y]/(y^2 - u) on pairs (g0,g3), (g1,g4), (g2,g5) since w^3 = y satisfies y^2 = w^6 = u!
    fp4_sqr_in(t00, t01, a.c0.c0, a.c1.c1); // (g0, g3)
    fp4_sqr_in(t10, t11, a.c1.c0, a.c0.c2); // (g1, g4)
    fp4_sqr_in(t20, t21, a.c0.c1, a.c1.c2); // (g2, g5)

    // r.g0 = 3*t00 - 2*g0
    fp2_sub(tmp, t00, a.c0.c0); fp2_dbl(tmp, tmp); fp2_add(r.c0.c0, t00, tmp);
    // r.g3 = 3*t01 + 2*g3
    fp2_add(tmp, t01, a.c1.c1); fp2_dbl(tmp, tmp); fp2_add(r.c1.c1, t01, tmp);
    // r.g2 = 3*t10 - 2*g2
    fp2_sub(tmp, t10, a.c0.c1); fp2_dbl(tmp, tmp); fp2_add(r.c0.c1, t10, tmp);
    // r.g5 = 3*t11 + 2*g5
    fp2_add(tmp, t11, a.c1.c2); fp2_dbl(tmp, tmp); fp2_add(r.c1.c2, t11, tmp);
    // r.g4 = 3*t20 - 2*g4
    fp2_sub(tmp, t20, a.c0.c2); fp2_dbl(tmp, tmp); fp2_add(r.c0.c2, t20, tmp);
    // r.g1 = 3*(t21*u) + 2*g1
    fp2_mul_u(t21, t21);
    fp2_add(tmp, t21, a.c1.c0); fp2_dbl(tmp, tmp); fp2_add(r.c1.c0, t21, tmp);
}

static __device__ void fp12_inv(Fp12& r, const Fp12& a) {
    Fp6 t0, t1, t2;
    fp6_sqr(t0, a.c0);
    fp6_sqr(t1, a.c1);
    fp6_mul_v(t1, t1);
    fp6_sub(t0, t0, t1);
    fp6_inv(t2, t0);
    fp6_mul(r.c0, a.c0, t2);
    fp6_mul(r.c1, a.c1, t2);
    fp6_neg(r.c1, r.c1);
}

// Frobenius maps pi_q, pi_q^2, pi_q^3 (ALL constants are pure Fp scalars!)
static __device__ void fp12_frob1(Fp12& r, const Fp12& a) {
    U256 w1, v1, w3, v2, w5;
    u256_load_const(w1, DC_FROB_W1); u256_load_const(v1, DC_FROB_V1);
    u256_load_const(w3, DC_FROB_W3); u256_load_const(v2, DC_FROB_V2);
    u256_load_const(w5, DC_FROB_W5);
    Fp2 t;
    fp2_conj(r.c0.c0, a.c0.c0);
    fp2_conj(t, a.c0.c1); fp2_mul_fp(r.c0.c1, t, v1);
    fp2_conj(t, a.c0.c2); fp2_mul_fp(r.c0.c2, t, v2);
    fp2_conj(t, a.c1.c0); fp2_mul_fp(r.c1.c0, t, w1);
    fp2_conj(t, a.c1.c1); fp2_mul_fp(r.c1.c1, t, w3);
    fp2_conj(t, a.c1.c2); fp2_mul_fp(r.c1.c2, t, w5);
}

static __device__ void fp12_frob2(Fp12& r, const Fp12& a) {
    // pi_q^2(w^k) = frob_w1^(2*k) * w^k:
    // k=0: 1, k=1: v1, k=2: v2, k=3: -1, k=4: -v1, k=5: -v2
    U256 v1, v2;
    u256_load_const(v1, DC_FROB_V1);
    u256_load_const(v2, DC_FROB_V2);
    Fp2 t;
    fp2_copy(r.c0.c0, a.c0.c0);
    fp2_mul_fp(r.c0.c1, a.c0.c1, v2);
    fp2_mul_fp(t, a.c0.c2, v1); fp2_neg(r.c0.c2, t);
    fp2_mul_fp(r.c1.c0, a.c1.c0, v1);
    fp2_neg(r.c1.c1, a.c1.c1);
    fp2_mul_fp(t, a.c1.c2, v2); fp2_neg(r.c1.c2, t);
}

static __device__ void fp12_frob3(Fp12& r, const Fp12& a) {
    // pi_q^3 = pi_q(pi_q^2):
    // k=0: 1, k=1: w3, k=2: -1, k=3: -w3, k=4: 1, k=5: w3 (all with fp2_conj)
    U256 w3;
    u256_load_const(w3, DC_FROB_W3);
    Fp2 t;
    fp2_conj(r.c0.c0, a.c0.c0);
    fp2_conj(t, a.c0.c1); fp2_neg(r.c0.c1, t);
    fp2_conj(r.c0.c2, a.c0.c2);
    fp2_conj(t, a.c1.c0); fp2_mul_fp(r.c1.c0, t, w3);
    fp2_conj(t, a.c1.c1); fp2_mul_fp(t, t, w3); fp2_neg(r.c1.c1, t);
    fp2_conj(t, a.c1.c2); fp2_mul_fp(r.c1.c2, t, w3);
}


// ============================================================================
// Hybrid v3.0 Comba 9x29 Engine (Fp29 / Fp2_29) + 5-Bit Montgomery Domain Bridge
// Exact R=2^256 <-> R=2^261 conversion in ~15 instructions (ZERO fp29_mul!)
// ============================================================================
__device__ __constant__ uint32_t DC_Q29[9] = {
    0x0351457Du, 0x0B7CD93Fu, 0x1EBBB6F9u, 0x05269634u,
    0x0C74521Fu, 0x15A7FAC7u, 0x1BC7580Eu, 0x00005474u, 0x00B64000u
};
__device__ static constexpr uint32_t Q29_INV = 0x0F2EE42Bu;
__device__ static constexpr uint64_t Q29_BMUL48 = 0x0167980CULL; // floor(2^48 / (Q29[8]+1))

__device__ static constexpr uint32_t R_29[9] = {
    0x0E080E84u, 0x068AA927u, 0x17BC8D24u, 0x1D5E2EE5u,
    0x1C01E2A4u, 0x0720E5BAu, 0x19BCDD7Au, 0x1FF17BE9u, 0x00ACFFFFu
};
__device__ static constexpr uint32_t R2_29[9] = {
    0x1A5E2A12u, 0x129BFFEDu, 0x0921E4AAu, 0x1D7FB69Fu,
    0x1FD6321Fu, 0x1BC238CCu, 0x10437C4Cu, 0x0B24A843u, 0x0018D699u
};
__device__ static constexpr uint32_t Q29x2_POS[9] = {
    0x26A28AFAu, 0x36F9B27Du, 0x3D776DF1u, 0x2A4D2C68u,
    0x38E8A43Du, 0x2B4FF58Du, 0x378EB01Cu, 0x2000A8E8u, 0x016C7FFFu
};
__device__ static constexpr uint32_t Q29x16[9] = {
    0x151457D0u, 0x17CD93F1u, 0x0BBB6F95u, 0x1269634Fu,
    0x074521F2u, 0x1A7FAC76u, 0x1C7580EAu, 0x0005474Du, 0x0B640000u
};

// Frobenius & curve constants in R = 2^261 Montgomery form (9x29-bit)
__device__ static constexpr uint32_t C29_FROB_W1[9]       = {0x1512DFB1u, 0x02B4D39Du, 0x04DB9C88u, 0x0A0CF181u, 0x18949447u, 0x0209CAF0u, 0x1BF44623u, 0x174D9D3Au, 0x00A62802u};
__device__ static constexpr uint32_t C29_FROB_V1[9]       = {0x1BA1C34Cu, 0x182618D1u, 0x0D1D59CBu, 0x0632FD27u, 0x1082C7D6u, 0x048FEDF7u, 0x1A30D7F4u, 0x1216B552u, 0x00B5A7CEu};
__device__ static constexpr uint32_t C29_FROB_W3[9]       = {0x06A3966Eu, 0x0A40FED6u, 0x022B7C7Au, 0x091200B5u, 0x1FF75EDEu, 0x17F5D288u, 0x089D3927u, 0x0949CF4Cu, 0x00869DD8u};
__device__ static constexpr uint32_t C29_FROB_V2[9]       = {0x0D99B4C8u, 0x119B6FAAu, 0x1560CCA7u, 0x08D4CE41u, 0x1480E531u, 0x1D6F083Cu, 0x0073FA79u, 0x12253969u, 0x0008A7CEu};
__device__ static constexpr uint32_t C29_FROB_W5[9]       = {0x14E1FC3Au, 0x13090477u, 0x1C0B96EBu, 0x042BA568u, 0x13D71CB6u, 0x0B94025Fu, 0x08704B13u, 0x11FC8686u, 0x0096B5D5u};
__device__ static constexpr uint32_t C29_INV_FROB_V1[9]   = {0x15B790B5u, 0x19E16994u, 0x095AEA51u, 0x1C51C7F3u, 0x17F36CEDu, 0x1838F28Au, 0x1B535D94u, 0x0DDB1B0Bu, 0x00AD9831u};
__device__ static constexpr uint32_t C29_INV_FROB_W3[9]   = {0x1CADAF0Fu, 0x013BDA68u, 0x1C903A7Fu, 0x1C14957Fu, 0x0C7CF340u, 0x1DB2283Eu, 0x132A1EE6u, 0x16B68528u, 0x002FA227u};
__device__ static constexpr uint32_t C29_INV_FROB_V1_SQ[9]= {0x07AF8231u, 0x1356C06Du, 0x119E5D2Du, 0x1EF3990Du, 0x1BF18A48u, 0x11180CCFu, 0x0196801Au, 0x0DE99F22u, 0x00009831u};


struct Fp29     { uint32_t v[9]; };
struct S522     { int32_t  d[18]; };
struct Fp2_29   { Fp29 c0, c1; };
struct Fp2Dbl29 { S522 c0, c1; };
struct G1Aff29  { Fp29 x, y; };
struct G2Aff29  { Fp2_29 x, y; };

__device__ __forceinline__ void fp29_zero(Fp29& a) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) a.v[i] = 0u;
}
__device__ __forceinline__ void fp29_copy(Fp29& d, const Fp29& s) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) d.v[i] = s.v[i];
}
__device__ __forceinline__ void fp29_load_c(Fp29& d, const uint32_t s[9]) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) d.v[i] = s[i];
}
__device__ __forceinline__ void fp29_set_one(Fp29& r) { fp29_load_c(r, R_29); }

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

// Branchless Barrett fold mod SM9_Q: reduces ANY positive Fp29 (< 32*Q) into [0, 1.0001*Q) < 2*Q!
__device__ __forceinline__ void fp29_fold_q(Fp29& r) {
    uint32_t m = (uint32_t)(((uint64_t)r.v[8] * Q29_BMUL48) >> 48);
    int64_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int64_t s = (int64_t)r.v[j] - (int64_t)((uint64_t)m * DC_Q29[j]) + c;
        r.v[j] = (uint32_t)s & 0x1FFFFFFFu;
        c = s >> 29;
    }
    r.v[8] = (uint32_t)((int64_t)r.v[8] - (int64_t)((uint64_t)m * DC_Q29[8]) + c);
}

__device__ __forceinline__ void fp29_to_u256_canon(U256& out, Fp29 a) {
    fp29_fold_q(a);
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
          "r"(DC_Q[0]),"r"(DC_Q[1]),"r"(DC_Q[2]),"r"(DC_Q[3]),
          "r"(DC_Q[4]),"r"(DC_Q[5]),"r"(DC_Q[6]),"r"(DC_Q[7]),"r"(c)
    );
    uint32_t m = bw;
    out.v[0]=(w0&m)|(s0&~m); out.v[1]=(w1&m)|(s1&~m); out.v[2]=(w2&m)|(s2&~m); out.v[3]=(w3&m)|(s3&~m);
    out.v[4]=(w4&m)|(s4&~m); out.v[5]=(w5&m)|(s5&~m); out.v[6]=(w6&m)|(s6&~m); out.v[7]=(w7&m)|(s7&~m);
}

__device__ __forceinline__ bool fp29_is_zero(Fp29 a) {
    U256 u; fp29_to_u256_canon(u, a);
    return u256_is_zero(u);
}
__device__ __forceinline__ bool fp29_is_zero_fast(const Fp29& a) {
    // Only 0, Q, 2*Q, 3*Q can be congruent to 0 mod Q; check v[0] against 0, Q0, 2*Q0, 3*Q0!
    uint32_t v0 = a.v[0];
    if (v0 != 0u && v0 != 0x0351457Du && v0 != 0x06A28AFAu && v0 != 0x09F3D077u) return false;
    return fp29_is_zero(a);
}

// ============================================================================
// Ultra-Lean 9x29 Add / Sub / Dbl / Tpl / Neg / Half — ZERO IADD.X!
// Because R = 2^261 = 44.95 * Q, add/sub/dbl/tpl NEVER need fp29_fold_q in hot paths!
// ============================================================================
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
__device__ __forceinline__ void fp29_add_nofold(Fp29& r, const Fp29& a, const Fp29& b) {
    fp29_add_raw(r, a, b); fp29_carry(r);
}
__device__ __forceinline__ void fp29_add(Fp29& r, const Fp29& a, const Fp29& b) {
    fp29_add_raw(r, a, b); fp29_carry(r); fp29_fold_q(r);
}
__device__ __forceinline__ void fp29_dbl_nofold(Fp29& r, const Fp29& a) {
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { uint32_t s = (a.v[j] << 1) + c; r.v[j] = s & 0x1FFFFFFFu; c = s >> 29; }
    r.v[8] = (a.v[8] << 1) + c;
}
__device__ __forceinline__ void fp29_dbl(Fp29& r, const Fp29& a) {
    fp29_dbl_nofold(r, a); fp29_fold_q(r);
}
__device__ __forceinline__ void fp29_tpl_nofold(Fp29& r, const Fp29& a) {
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { uint32_t s = a.v[j] * 3u + c; r.v[j] = s & 0x1FFFFFFFu; c = s >> 29; }
    r.v[8] = a.v[8] * 3u + c;
}
__device__ __forceinline__ void fp29_tpl(Fp29& r, const Fp29& a) {
    fp29_tpl_nofold(r, a); fp29_fold_q(r);
}
__device__ __forceinline__ void fp29_sub_raw(Fp29& r, const Fp29& a, const Fp29& b) {
    #pragma unroll
    for (int j = 0; j < 9; ++j) r.v[j] = a.v[j] + Q29x2_POS[j] - b.v[j];
}
__device__ __forceinline__ void fp29_sub_nofold(Fp29& r, const Fp29& a, const Fp29& b) {
    fp29_sub_raw(r, a, b); fp29_carry(r);
}
__device__ __forceinline__ void fp29_sub(Fp29& r, const Fp29& a, const Fp29& b) {
    fp29_sub_raw(r, a, b); fp29_carry(r); fp29_fold_q(r);
}
__device__ __forceinline__ void fp29_neg(Fp29& r, const Fp29& a) {
    #pragma unroll
    for (int j = 0; j < 9; ++j) r.v[j] = Q29x2_POS[j] - a.v[j];
    fp29_carry(r); fp29_fold_q(r);
}
__device__ __forceinline__ void fp29_half(Fp29& r, const Fp29& a) {
    uint32_t mask = (a.v[0] & 1u) ? 0xFFFFFFFFu : 0u;
    uint32_t t[9], c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t s = a.v[j] + (DC_Q29[j] & mask) + c;
        t[j] = s & 0x1FFFFFFFu; c = s >> 29;
    }
    t[8] = a.v[8] + (DC_Q29[8] & mask) + c;
    #pragma unroll
    for (int j = 0; j < 8; ++j) r.v[j] = (t[j] >> 1) | ((t[j + 1] & 1u) << 28);
    r.v[8] = t[8] >> 1;
}

// ============================================================================
// Comba Product-Scanning 9x29 Montgomery Mul (18.85 Gops/s) & Sqr (23.97 Gops/s)
// ZERO IADD.X, ZERO IADD.64, ZERO SPILLS (26-40 regs on Blackwell sm_120!)
// ============================================================================
#define SM9_MADU(acc, x, y) asm volatile("mad.wide.u32 %0, %1, %2, %0;" : "+l"(acc) : "r"(x), "r"(y))

__device__ __forceinline__ void fp29_mul(Fp29& r, const Fp29& a, const Fp29& b) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7],a8=a.v[8];
    uint32_t b0=b.v[0],b1=b.v[1],b2=b.v[2],b3=b.v[3],b4=b.v[4],b5=b.v[5],b6=b.v[6],b7=b.v[7],b8=b.v[8];
    uint32_t q0=DC_Q29[0],q1=DC_Q29[1],q2=DC_Q29[2],q3=DC_Q29[3],q4=DC_Q29[4],q5=DC_Q29[5],q6=DC_Q29[6],q7=DC_Q29[7],q8=DC_Q29[8];
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7,u8;
    uint64_t acc = 0;

    SM9_MADU(acc,a0,b0);
    u0 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u0,q0); acc >>= 29;
    SM9_MADU(acc,a0,b1); SM9_MADU(acc,a1,b0); SM9_MADU(acc,u0,q1);
    u1 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u1,q0); acc >>= 29;
    SM9_MADU(acc,a0,b2); SM9_MADU(acc,a1,b1); SM9_MADU(acc,a2,b0); SM9_MADU(acc,u0,q2); SM9_MADU(acc,u1,q1);
    u2 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u2,q0); acc >>= 29;
    SM9_MADU(acc,a0,b3); SM9_MADU(acc,a1,b2); SM9_MADU(acc,a2,b1); SM9_MADU(acc,a3,b0); SM9_MADU(acc,u0,q3); SM9_MADU(acc,u1,q2); SM9_MADU(acc,u2,q1);
    u3 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u3,q0); acc >>= 29;
    SM9_MADU(acc,a0,b4); SM9_MADU(acc,a1,b3); SM9_MADU(acc,a2,b2); SM9_MADU(acc,a3,b1); SM9_MADU(acc,a4,b0); SM9_MADU(acc,u0,q4); SM9_MADU(acc,u1,q3); SM9_MADU(acc,u2,q2); SM9_MADU(acc,u3,q1);
    u4 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u4,q0); acc >>= 29;
    SM9_MADU(acc,a0,b5); SM9_MADU(acc,a1,b4); SM9_MADU(acc,a2,b3); SM9_MADU(acc,a3,b2); SM9_MADU(acc,a4,b1); SM9_MADU(acc,a5,b0); SM9_MADU(acc,u0,q5); SM9_MADU(acc,u1,q4); SM9_MADU(acc,u2,q3); SM9_MADU(acc,u3,q2); SM9_MADU(acc,u4,q1);
    u5 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u5,q0); acc >>= 29;
    SM9_MADU(acc,a0,b6); SM9_MADU(acc,a1,b5); SM9_MADU(acc,a2,b4); SM9_MADU(acc,a3,b3); SM9_MADU(acc,a4,b2); SM9_MADU(acc,a5,b1); SM9_MADU(acc,a6,b0); SM9_MADU(acc,u0,q6); SM9_MADU(acc,u1,q5); SM9_MADU(acc,u2,q4); SM9_MADU(acc,u3,q3); SM9_MADU(acc,u4,q2); SM9_MADU(acc,u5,q1);
    u6 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u6,q0); acc >>= 29;
    SM9_MADU(acc,a0,b7); SM9_MADU(acc,a1,b6); SM9_MADU(acc,a2,b5); SM9_MADU(acc,a3,b4); SM9_MADU(acc,a4,b3); SM9_MADU(acc,a5,b2); SM9_MADU(acc,a6,b1); SM9_MADU(acc,a7,b0); SM9_MADU(acc,u0,q7); SM9_MADU(acc,u1,q6); SM9_MADU(acc,u2,q5); SM9_MADU(acc,u3,q4); SM9_MADU(acc,u4,q3); SM9_MADU(acc,u5,q2); SM9_MADU(acc,u6,q1);
    u7 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u7,q0); acc >>= 29;
    SM9_MADU(acc,a0,b8); SM9_MADU(acc,a1,b7); SM9_MADU(acc,a2,b6); SM9_MADU(acc,a3,b5); SM9_MADU(acc,a4,b4); SM9_MADU(acc,a5,b3); SM9_MADU(acc,a6,b2); SM9_MADU(acc,a7,b1); SM9_MADU(acc,a8,b0); SM9_MADU(acc,u0,q8); SM9_MADU(acc,u1,q7); SM9_MADU(acc,u2,q6); SM9_MADU(acc,u3,q5); SM9_MADU(acc,u4,q4); SM9_MADU(acc,u5,q3); SM9_MADU(acc,u6,q2); SM9_MADU(acc,u7,q1);
    u8 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u8,q0); acc >>= 29;

    SM9_MADU(acc,a1,b8); SM9_MADU(acc,a2,b7); SM9_MADU(acc,a3,b6); SM9_MADU(acc,a4,b5); SM9_MADU(acc,a5,b4); SM9_MADU(acc,a6,b3); SM9_MADU(acc,a7,b2); SM9_MADU(acc,a8,b1); SM9_MADU(acc,u1,q8); SM9_MADU(acc,u2,q7); SM9_MADU(acc,u3,q6); SM9_MADU(acc,u4,q5); SM9_MADU(acc,u5,q4); SM9_MADU(acc,u6,q3); SM9_MADU(acc,u7,q2); SM9_MADU(acc,u8,q1);
    r.v[0] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,a2,b8); SM9_MADU(acc,a3,b7); SM9_MADU(acc,a4,b6); SM9_MADU(acc,a5,b5); SM9_MADU(acc,a6,b4); SM9_MADU(acc,a7,b3); SM9_MADU(acc,a8,b2); SM9_MADU(acc,u2,q8); SM9_MADU(acc,u3,q7); SM9_MADU(acc,u4,q6); SM9_MADU(acc,u5,q5); SM9_MADU(acc,u6,q4); SM9_MADU(acc,u7,q3); SM9_MADU(acc,u8,q2);
    r.v[1] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,a3,b8); SM9_MADU(acc,a4,b7); SM9_MADU(acc,a5,b6); SM9_MADU(acc,a6,b5); SM9_MADU(acc,a7,b4); SM9_MADU(acc,a8,b3); SM9_MADU(acc,u3,q8); SM9_MADU(acc,u4,q7); SM9_MADU(acc,u5,q6); SM9_MADU(acc,u6,q5); SM9_MADU(acc,u7,q4); SM9_MADU(acc,u8,q3);
    r.v[2] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,a4,b8); SM9_MADU(acc,a5,b7); SM9_MADU(acc,a6,b6); SM9_MADU(acc,a7,b5); SM9_MADU(acc,a8,b4); SM9_MADU(acc,u4,q8); SM9_MADU(acc,u5,q7); SM9_MADU(acc,u6,q6); SM9_MADU(acc,u7,q5); SM9_MADU(acc,u8,q4);
    r.v[3] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,a5,b8); SM9_MADU(acc,a6,b7); SM9_MADU(acc,a7,b6); SM9_MADU(acc,a8,b5); SM9_MADU(acc,u5,q8); SM9_MADU(acc,u6,q7); SM9_MADU(acc,u7,q6); SM9_MADU(acc,u8,q5);
    r.v[4] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,a6,b8); SM9_MADU(acc,a7,b7); SM9_MADU(acc,a8,b6); SM9_MADU(acc,u6,q8); SM9_MADU(acc,u7,q7); SM9_MADU(acc,u8,q6);
    r.v[5] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,a7,b8); SM9_MADU(acc,a8,b7); SM9_MADU(acc,u7,q8); SM9_MADU(acc,u8,q7);
    r.v[6] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,a8,b8); SM9_MADU(acc,u8,q8);
    r.v[7] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    r.v[8] = (uint32_t)acc;
}

__device__ __forceinline__ void fp29_sqr(Fp29& r, const Fp29& a) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7],a8=a.v[8];
    uint32_t d0=a0<<1,d1=a1<<1,d2=a2<<1,d3=a3<<1,d4=a4<<1,d5=a5<<1,d6=a6<<1,d7=a7<<1;
    uint32_t q0=DC_Q29[0],q1=DC_Q29[1],q2=DC_Q29[2],q3=DC_Q29[3],q4=DC_Q29[4],q5=DC_Q29[5],q6=DC_Q29[6],q7=DC_Q29[7],q8=DC_Q29[8];
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7,u8;
    uint64_t acc = 0;

    SM9_MADU(acc,a0,a0);
    u0 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u0,q0); acc >>= 29;
    SM9_MADU(acc,d0,a1); SM9_MADU(acc,u0,q1);
    u1 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u1,q0); acc >>= 29;
    SM9_MADU(acc,d0,a2); SM9_MADU(acc,a1,a1); SM9_MADU(acc,u0,q2); SM9_MADU(acc,u1,q1);
    u2 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u2,q0); acc >>= 29;
    SM9_MADU(acc,d0,a3); SM9_MADU(acc,d1,a2); SM9_MADU(acc,u0,q3); SM9_MADU(acc,u1,q2); SM9_MADU(acc,u2,q1);
    u3 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u3,q0); acc >>= 29;
    SM9_MADU(acc,d0,a4); SM9_MADU(acc,d1,a3); SM9_MADU(acc,a2,a2); SM9_MADU(acc,u0,q4); SM9_MADU(acc,u1,q3); SM9_MADU(acc,u2,q2); SM9_MADU(acc,u3,q1);
    u4 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u4,q0); acc >>= 29;
    SM9_MADU(acc,d0,a5); SM9_MADU(acc,d1,a4); SM9_MADU(acc,d2,a3); SM9_MADU(acc,u0,q5); SM9_MADU(acc,u1,q4); SM9_MADU(acc,u2,q3); SM9_MADU(acc,u3,q2); SM9_MADU(acc,u4,q1);
    u5 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u5,q0); acc >>= 29;
    SM9_MADU(acc,d0,a6); SM9_MADU(acc,d1,a5); SM9_MADU(acc,d2,a4); SM9_MADU(acc,a3,a3); SM9_MADU(acc,u0,q6); SM9_MADU(acc,u1,q5); SM9_MADU(acc,u2,q4); SM9_MADU(acc,u3,q3); SM9_MADU(acc,u4,q2); SM9_MADU(acc,u5,q1);
    u6 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u6,q0); acc >>= 29;
    SM9_MADU(acc,d0,a7); SM9_MADU(acc,d1,a6); SM9_MADU(acc,d2,a5); SM9_MADU(acc,d3,a4); SM9_MADU(acc,u0,q7); SM9_MADU(acc,u1,q6); SM9_MADU(acc,u2,q5); SM9_MADU(acc,u3,q4); SM9_MADU(acc,u4,q3); SM9_MADU(acc,u5,q2); SM9_MADU(acc,u6,q1);
    u7 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u7,q0); acc >>= 29;
    SM9_MADU(acc,d0,a8); SM9_MADU(acc,d1,a7); SM9_MADU(acc,d2,a6); SM9_MADU(acc,d3,a5); SM9_MADU(acc,a4,a4); SM9_MADU(acc,u0,q8); SM9_MADU(acc,u1,q7); SM9_MADU(acc,u2,q6); SM9_MADU(acc,u3,q5); SM9_MADU(acc,u4,q4); SM9_MADU(acc,u5,q3); SM9_MADU(acc,u6,q2); SM9_MADU(acc,u7,q1);
    u8 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u8,q0); acc >>= 29;

    SM9_MADU(acc,d1,a8); SM9_MADU(acc,d2,a7); SM9_MADU(acc,d3,a6); SM9_MADU(acc,d4,a5); SM9_MADU(acc,u1,q8); SM9_MADU(acc,u2,q7); SM9_MADU(acc,u3,q6); SM9_MADU(acc,u4,q5); SM9_MADU(acc,u5,q4); SM9_MADU(acc,u6,q3); SM9_MADU(acc,u7,q2); SM9_MADU(acc,u8,q1);
    r.v[0] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,d2,a8); SM9_MADU(acc,d3,a7); SM9_MADU(acc,d4,a6); SM9_MADU(acc,a5,a5); SM9_MADU(acc,u2,q8); SM9_MADU(acc,u3,q7); SM9_MADU(acc,u4,q6); SM9_MADU(acc,u5,q5); SM9_MADU(acc,u6,q4); SM9_MADU(acc,u7,q3); SM9_MADU(acc,u8,q2);
    r.v[1] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,d3,a8); SM9_MADU(acc,d4,a7); SM9_MADU(acc,d5,a6); SM9_MADU(acc,u3,q8); SM9_MADU(acc,u4,q7); SM9_MADU(acc,u5,q6); SM9_MADU(acc,u6,q5); SM9_MADU(acc,u7,q4); SM9_MADU(acc,u8,q3);
    r.v[2] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,d4,a8); SM9_MADU(acc,d5,a7); SM9_MADU(acc,a6,a6); SM9_MADU(acc,u4,q8); SM9_MADU(acc,u5,q7); SM9_MADU(acc,u6,q6); SM9_MADU(acc,u7,q5); SM9_MADU(acc,u8,q4);
    r.v[3] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,d5,a8); SM9_MADU(acc,d6,a7); SM9_MADU(acc,u5,q8); SM9_MADU(acc,u6,q7); SM9_MADU(acc,u7,q6); SM9_MADU(acc,u8,q5);
    r.v[4] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,d6,a8); SM9_MADU(acc,a7,a7); SM9_MADU(acc,u6,q8); SM9_MADU(acc,u7,q7); SM9_MADU(acc,u8,q6);
    r.v[5] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,d7,a8); SM9_MADU(acc,u7,q8); SM9_MADU(acc,u8,q7);
    r.v[6] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    SM9_MADU(acc,a8,a8); SM9_MADU(acc,u8,q8);
    r.v[7] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    r.v[8] = (uint32_t)acc;
}

__device__ __forceinline__ void fp29_to_mont(Fp29& r, const U256& a) {
    Fp29 t, r2; u256_to_fp29(t, a); fp29_load_c(r2, R2_29); fp29_mul(r, t, r2);
}
__device__ __forceinline__ void fp29_from_mont_u256(U256& out, const Fp29& a) {
    Fp29 one = {{1u,0,0,0,0,0,0,0,0}}, t; fp29_mul(t, a, one); fp29_to_u256_canon(out, t);
}

// ============================================================================
// Signed S522 Lazy Comba Primitives (81 mul / 45 sqr / 81 red, ZERO IADD.X!)
// Enables Direct 12-Reduction Fp12_mul & Fp12_mul_sparse & Fp12_sqr!
// ============================================================================
__device__ __forceinline__ void s522_carry(S522& r) {
    int32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 17; ++j) {
        int32_t s = r.d[j] + c;
        r.d[j] = (int32_t)((uint32_t)s & 0x1FFFFFFFu);
        c = s >> 29;
    }
    r.d[17] += c;
}

__device__ __forceinline__ void fp29_mul_s522(S522& r, const Fp29& a, const Fp29& b) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7],a8=a.v[8];
    uint32_t b0=b.v[0],b1=b.v[1],b2=b.v[2],b3=b.v[3],b4=b.v[4],b5=b.v[5],b6=b.v[6],b7=b.v[7],b8=b.v[8];
    uint64_t acc = 0;
    SM9_MADU(acc,a0,b0); r.d[0]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a0,b1); SM9_MADU(acc,a1,b0); r.d[1]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a0,b2); SM9_MADU(acc,a1,b1); SM9_MADU(acc,a2,b0); r.d[2]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a0,b3); SM9_MADU(acc,a1,b2); SM9_MADU(acc,a2,b1); SM9_MADU(acc,a3,b0); r.d[3]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a0,b4); SM9_MADU(acc,a1,b3); SM9_MADU(acc,a2,b2); SM9_MADU(acc,a3,b1); SM9_MADU(acc,a4,b0); r.d[4]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a0,b5); SM9_MADU(acc,a1,b4); SM9_MADU(acc,a2,b3); SM9_MADU(acc,a3,b2); SM9_MADU(acc,a4,b1); SM9_MADU(acc,a5,b0); r.d[5]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a0,b6); SM9_MADU(acc,a1,b5); SM9_MADU(acc,a2,b4); SM9_MADU(acc,a3,b3); SM9_MADU(acc,a4,b2); SM9_MADU(acc,a5,b1); SM9_MADU(acc,a6,b0); r.d[6]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a0,b7); SM9_MADU(acc,a1,b6); SM9_MADU(acc,a2,b5); SM9_MADU(acc,a3,b4); SM9_MADU(acc,a4,b3); SM9_MADU(acc,a5,b2); SM9_MADU(acc,a6,b1); SM9_MADU(acc,a7,b0); r.d[7]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a0,b8); SM9_MADU(acc,a1,b7); SM9_MADU(acc,a2,b6); SM9_MADU(acc,a3,b5); SM9_MADU(acc,a4,b4); SM9_MADU(acc,a5,b3); SM9_MADU(acc,a6,b2); SM9_MADU(acc,a7,b1); SM9_MADU(acc,a8,b0); r.d[8]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a1,b8); SM9_MADU(acc,a2,b7); SM9_MADU(acc,a3,b6); SM9_MADU(acc,a4,b5); SM9_MADU(acc,a5,b4); SM9_MADU(acc,a6,b3); SM9_MADU(acc,a7,b2); SM9_MADU(acc,a8,b1); r.d[9]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a2,b8); SM9_MADU(acc,a3,b7); SM9_MADU(acc,a4,b6); SM9_MADU(acc,a5,b5); SM9_MADU(acc,a6,b4); SM9_MADU(acc,a7,b3); SM9_MADU(acc,a8,b2); r.d[10]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a3,b8); SM9_MADU(acc,a4,b7); SM9_MADU(acc,a5,b6); SM9_MADU(acc,a6,b5); SM9_MADU(acc,a7,b4); SM9_MADU(acc,a8,b3); r.d[11]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a4,b8); SM9_MADU(acc,a5,b7); SM9_MADU(acc,a6,b6); SM9_MADU(acc,a7,b5); SM9_MADU(acc,a8,b4); r.d[12]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a5,b8); SM9_MADU(acc,a6,b7); SM9_MADU(acc,a7,b6); SM9_MADU(acc,a8,b5); r.d[13]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a6,b8); SM9_MADU(acc,a7,b7); SM9_MADU(acc,a8,b6); r.d[14]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a7,b8); SM9_MADU(acc,a8,b7); r.d[15]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a8,b8); r.d[16]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    r.d[17]=(int32_t)acc;
}

__device__ __forceinline__ void fp29_sqr_s522(S522& r, const Fp29& a) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7],a8=a.v[8];
    uint32_t d0=a0<<1,d1=a1<<1,d2=a2<<1,d3=a3<<1,d4=a4<<1,d5=a5<<1,d6=a6<<1,d7=a7<<1;
    uint64_t acc = 0;
    SM9_MADU(acc,a0,a0); r.d[0]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d0,a1); r.d[1]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d0,a2); SM9_MADU(acc,a1,a1); r.d[2]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d0,a3); SM9_MADU(acc,d1,a2); r.d[3]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d0,a4); SM9_MADU(acc,d1,a3); SM9_MADU(acc,a2,a2); r.d[4]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d0,a5); SM9_MADU(acc,d1,a4); SM9_MADU(acc,d2,a3); r.d[5]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d0,a6); SM9_MADU(acc,d1,a5); SM9_MADU(acc,d2,a4); SM9_MADU(acc,a3,a3); r.d[6]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d0,a7); SM9_MADU(acc,d1,a6); SM9_MADU(acc,d2,a5); SM9_MADU(acc,d3,a4); r.d[7]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d0,a8); SM9_MADU(acc,d1,a7); SM9_MADU(acc,d2,a6); SM9_MADU(acc,d3,a5); SM9_MADU(acc,a4,a4); r.d[8]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d1,a8); SM9_MADU(acc,d2,a7); SM9_MADU(acc,d3,a6); SM9_MADU(acc,d4,a5); r.d[9]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d2,a8); SM9_MADU(acc,d3,a7); SM9_MADU(acc,d4,a6); SM9_MADU(acc,a5,a5); r.d[10]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d3,a8); SM9_MADU(acc,d4,a7); SM9_MADU(acc,d5,a6); r.d[11]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d4,a8); SM9_MADU(acc,d5,a7); SM9_MADU(acc,a6,a6); r.d[12]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d5,a8); SM9_MADU(acc,d6,a7); r.d[13]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d6,a8); SM9_MADU(acc,a7,a7); r.d[14]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,d7,a8); r.d[15]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    SM9_MADU(acc,a8,a8); r.d[16]=(int32_t)((uint32_t)acc & 0x1FFFFFFFu); acc>>=29;
    r.d[17]=(int32_t)acc;
}

// Comba 9-step Montgomery reduction of signed S522 -> canonical [0, 1.0001*Q) Fp29!
__device__ __forceinline__ void fp29_mont_red_s522(Fp29& r, const S522& t) {
    uint32_t q0=DC_Q29[0],q1=DC_Q29[1],q2=DC_Q29[2],q3=DC_Q29[3],q4=DC_Q29[4],q5=DC_Q29[5],q6=DC_Q29[6],q7=DC_Q29[7],q8=DC_Q29[8];
    uint32_t u0,u1,u2,u3,u4,u5,u6,u7,u8;
    int64_t acc = (int64_t)t.d[0];
    u0 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u0,q0); acc >>= 29;
    acc += (int64_t)t.d[1]; SM9_MADU(acc,u0,q1);
    u1 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u1,q0); acc >>= 29;
    acc += (int64_t)t.d[2]; SM9_MADU(acc,u0,q2); SM9_MADU(acc,u1,q1);
    u2 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u2,q0); acc >>= 29;
    acc += (int64_t)t.d[3]; SM9_MADU(acc,u0,q3); SM9_MADU(acc,u1,q2); SM9_MADU(acc,u2,q1);
    u3 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u3,q0); acc >>= 29;
    acc += (int64_t)t.d[4]; SM9_MADU(acc,u0,q4); SM9_MADU(acc,u1,q3); SM9_MADU(acc,u2,q2); SM9_MADU(acc,u3,q1);
    u4 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u4,q0); acc >>= 29;
    acc += (int64_t)t.d[5]; SM9_MADU(acc,u0,q5); SM9_MADU(acc,u1,q4); SM9_MADU(acc,u2,q3); SM9_MADU(acc,u3,q2); SM9_MADU(acc,u4,q1);
    u5 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u5,q0); acc >>= 29;
    acc += (int64_t)t.d[6]; SM9_MADU(acc,u0,q6); SM9_MADU(acc,u1,q5); SM9_MADU(acc,u2,q4); SM9_MADU(acc,u3,q3); SM9_MADU(acc,u4,q2); SM9_MADU(acc,u5,q1);
    u6 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u6,q0); acc >>= 29;
    acc += (int64_t)t.d[7]; SM9_MADU(acc,u0,q7); SM9_MADU(acc,u1,q6); SM9_MADU(acc,u2,q5); SM9_MADU(acc,u3,q4); SM9_MADU(acc,u4,q3); SM9_MADU(acc,u5,q2); SM9_MADU(acc,u6,q1);
    u7 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u7,q0); acc >>= 29;
    acc += (int64_t)t.d[8]; SM9_MADU(acc,u0,q8); SM9_MADU(acc,u1,q7); SM9_MADU(acc,u2,q6); SM9_MADU(acc,u3,q5); SM9_MADU(acc,u4,q4); SM9_MADU(acc,u5,q3); SM9_MADU(acc,u6,q2); SM9_MADU(acc,u7,q1);
    u8 = ((uint32_t)acc * Q29_INV) & 0x1FFFFFFFu; SM9_MADU(acc,u8,q0); acc >>= 29;

    acc += (int64_t)t.d[9];  SM9_MADU(acc,u1,q8); SM9_MADU(acc,u2,q7); SM9_MADU(acc,u3,q6); SM9_MADU(acc,u4,q5); SM9_MADU(acc,u5,q4); SM9_MADU(acc,u6,q3); SM9_MADU(acc,u7,q2); SM9_MADU(acc,u8,q1);
    r.v[0] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    acc += (int64_t)t.d[10]; SM9_MADU(acc,u2,q8); SM9_MADU(acc,u3,q7); SM9_MADU(acc,u4,q6); SM9_MADU(acc,u5,q5); SM9_MADU(acc,u6,q4); SM9_MADU(acc,u7,q3); SM9_MADU(acc,u8,q2);
    r.v[1] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    acc += (int64_t)t.d[11]; SM9_MADU(acc,u3,q8); SM9_MADU(acc,u4,q7); SM9_MADU(acc,u5,q6); SM9_MADU(acc,u6,q5); SM9_MADU(acc,u7,q4); SM9_MADU(acc,u8,q3);
    r.v[2] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    acc += (int64_t)t.d[12]; SM9_MADU(acc,u4,q8); SM9_MADU(acc,u5,q7); SM9_MADU(acc,u6,q6); SM9_MADU(acc,u7,q5); SM9_MADU(acc,u8,q4);
    r.v[3] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    acc += (int64_t)t.d[13]; SM9_MADU(acc,u5,q8); SM9_MADU(acc,u6,q7); SM9_MADU(acc,u7,q6); SM9_MADU(acc,u8,q5);
    r.v[4] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    acc += (int64_t)t.d[14]; SM9_MADU(acc,u6,q8); SM9_MADU(acc,u7,q7); SM9_MADU(acc,u8,q6);
    r.v[5] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    acc += (int64_t)t.d[15]; SM9_MADU(acc,u7,q8); SM9_MADU(acc,u8,q7);
    r.v[6] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    acc += (int64_t)t.d[16]; SM9_MADU(acc,u8,q8);
    r.v[7] = (uint32_t)acc & 0x1FFFFFFFu; acc >>= 29;
    int64_t r8 = acc + (int64_t)t.d[17];
    // Branchless add of 16*Q if negative, then Barrett fold to [0, 1.0001*Q)!
    uint32_t nmask = (r8 < 0) ? 0xFFFFFFFFu : 0u;
    int64_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int64_t s = (int64_t)r.v[j] + (int64_t)(Q29x16[j] & nmask) + c;
        r.v[j] = (uint32_t)s & 0x1FFFFFFFu;
        c = s >> 29;
    }
    r.v[8] = (uint32_t)(r8 + (int64_t)(Q29x16[8] & nmask) + c);
    fp29_fold_q(r);
}

// Fast Fermat inversion in 9x29 Montgomery form mod SM9_Q (23.97 Gops/s sqr + odd-window!)
static __device__ __noinline__ void fp29_inv(Fp29& r, const Fp29& a) {
    // q - 2 = 0xB640000002A3A6F1D603AB4FF58EC74521F2934B1A7AEEDBE56F9B27E351457B
    const uint32_t exp[8] = {
        0xE351457Bu, 0xE56F9B27u, 0x1A7AEEDBu, 0x21F2934Bu,
        0xF58EC745u, 0xD603AB4Fu, 0x02A3A6F1u, 0xB6400000u
    };
    Fp29 odd[8], a2;
    fp29_copy(odd[0], a);          // a^1
    fp29_sqr(a2, a);               // a^2
    #pragma unroll 1
    for (int i = 1; i < 8; ++i) fp29_mul(odd[i], odd[i - 1], a2); // a^(2i+1)

    Fp29 acc; fp29_set_one(acc);
    bool started = false;
    #pragma unroll 1
    for (int w = 7; w >= 0; --w) {
        uint32_t word = exp[w];
        #pragma unroll 1
        for (int nib = 7; nib >= 0; --nib) {
            uint32_t d = (word >> (nib * 4)) & 0xFu;
            if (started) {
                if (d == 0u) {
                    fp29_sqr(acc, acc); fp29_sqr(acc, acc); fp29_sqr(acc, acc); fp29_sqr(acc, acc);
                } else {
                    int tz = __ffs(d) - 1; // 0..3 trailing zeros
                    int pre = 4 - tz;
                    #pragma unroll 1
                    for (int s = 0; s < pre; ++s) fp29_sqr(acc, acc);
                    fp29_mul(acc, acc, odd[(d >> (tz + 1))]);
                    #pragma unroll 1
                    for (int s = 0; s < tz; ++s) fp29_sqr(acc, acc);
                }
            } else if (d) {
                int tz = __ffs(d) - 1;
                fp29_copy(acc, odd[d >> (tz + 1)]);
                #pragma unroll 1
                for (int s = 0; s < tz; ++s) fp29_sqr(acc, acc);
                started = true;
            }
        }
    }
    fp29_copy(r, acc);
}

// Exact 5-bit Montgomery domain bridge:
// R=2^256 -> R=2^261: a_261 = (a_256 << 5) mod Q (0 multiplies! Use uint64_t so 29+5=34 bits never overflows!)
__device__ __forceinline__ void u256_m256_to_fp29(Fp29& r, const U256& a) {
    u256_to_fp29(r, a);
    uint64_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint64_t s = ((uint64_t)r.v[j] << 5) | c;
        r.v[j] = (uint32_t)s & 0x1FFFFFFFu;
        c = s >> 29;
    }
    r.v[8] = (uint32_t)(((uint64_t)r.v[8] << 5) | c);
    fp29_fold_q(r);
}
// R=2^261 -> R=2^256: a_256 = (a_261 + u*Q) >> 5, u = (a_261[0] * Q29_INV) & 31 (0 multiplies!)
__device__ __forceinline__ void fp29_to_u256_m256(U256& out, Fp29 a) {
    fp29_fold_q(a);
    uint32_t u = (a.v[0] * Q29_INV) & 31u;
    uint64_t c = 0;
    uint32_t t[9];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint64_t s = (uint64_t)a.v[j] + (uint64_t)u * DC_Q29[j] + c;
        t[j] = (uint32_t)s & 0x1FFFFFFFu;
        c = s >> 29;
    }
    t[8] = (uint32_t)((uint64_t)a.v[8] + (uint64_t)u * DC_Q29[8] + c);
    #pragma unroll
    for (int j = 0; j < 8; ++j) a.v[j] = (t[j] >> 5) | ((t[j + 1] & 31u) << 24);
    a.v[8] = t[8] >> 5;
    fp29_to_u256_canon(out, a);
}
__device__ __forceinline__ void fp2_unpack(Fp2_29& r, const Fp2& a) { u256_to_fp29(r.c0, a.c0); u256_to_fp29(r.c1, a.c1); }
__device__ __forceinline__ void fp2_pack(Fp2& r, const Fp2_29& a) { fp29_to_u256_canon(r.c0, a.c0); fp29_to_u256_canon(r.c1, a.c1); }
__device__ __forceinline__ void g1_unpack(G1Aff29& r, const G1Affine& a) { u256_to_fp29(r.x, a.x); u256_to_fp29(r.y, a.y); }
__device__ __forceinline__ void g1_pack(G1Affine& r, const G1Aff29& a) { fp29_to_u256_canon(r.x, a.x); fp29_to_u256_canon(r.y, a.y); }
__device__ __forceinline__ void g2_unpack(G2Aff29& r, const G2Affine& a) { fp2_unpack(r.x, a.x); fp2_unpack(r.y, a.y); }
__device__ __forceinline__ void g2_pack(G2Affine& r, const G2Aff29& a) { fp2_pack(r.x, a.x); fp2_pack(r.y, a.y); }

__device__ __forceinline__ void fp2_29_zero(Fp2_29& r) { fp29_zero(r.c0); fp29_zero(r.c1); }
__device__ __forceinline__ void fp2_29_set_one(Fp2_29& r) { fp29_set_one(r.c0); fp29_zero(r.c1); }
__device__ __forceinline__ void fp2_29_copy(Fp2_29& r, const Fp2_29& a) { fp29_copy(r.c0, a.c0); fp29_copy(r.c1, a.c1); }
__device__ __forceinline__ bool fp2_29_is_zero(const Fp2_29& a) { return fp29_is_zero(a.c0) && fp29_is_zero(a.c1); }
__device__ __forceinline__ bool fp2_29_is_zero_fast(const Fp2_29& a) { return fp29_is_zero_fast(a.c0) && fp29_is_zero_fast(a.c1); }

__device__ __forceinline__ void fp2_29_add_nofold(Fp2_29& r, const Fp2_29& a, const Fp2_29& b) { fp29_add_nofold(r.c0, a.c0, b.c0); fp29_add_nofold(r.c1, a.c1, b.c1); }
__device__ __forceinline__ void fp2_29_add(Fp2_29& r, const Fp2_29& a, const Fp2_29& b) { fp29_add(r.c0, a.c0, b.c0); fp29_add(r.c1, a.c1, b.c1); }
__device__ __forceinline__ void fp2_29_sub(Fp2_29& r, const Fp2_29& a, const Fp2_29& b) { fp29_sub(r.c0, a.c0, b.c0); fp29_sub(r.c1, a.c1, b.c1); }
__device__ __forceinline__ void fp2_29_sub_nofold(Fp2_29& r, const Fp2_29& a, const Fp2_29& b) { fp29_sub_nofold(r.c0, a.c0, b.c0); fp29_sub_nofold(r.c1, a.c1, b.c1); }
__device__ __forceinline__ void fp2_29_dbl(Fp2_29& r, const Fp2_29& a) { fp29_dbl(r.c0, a.c0); fp29_dbl(r.c1, a.c1); }
__device__ __forceinline__ void fp2_29_tpl(Fp2_29& r, const Fp2_29& a) { fp29_tpl(r.c0, a.c0); fp29_tpl(r.c1, a.c1); }
__device__ __forceinline__ void fp2_29_neg(Fp2_29& r, const Fp2_29& a) { fp29_neg(r.c0, a.c0); fp29_neg(r.c1, a.c1); }
__device__ __forceinline__ void fp2_29_conj(Fp2_29& r, const Fp2_29& a) { fp29_copy(r.c0, a.c0); fp29_neg(r.c1, a.c1); }
__device__ __forceinline__ void fp2_29_half(Fp2_29& r, const Fp2_29& a) { fp29_half(r.c0, a.c0); fp29_half(r.c1, a.c1); }
__device__ __forceinline__ void fp2_29_mul_fp(Fp2_29& r, const Fp2_29& a, const Fp29& s) { fp29_mul(r.c0, a.c0, s); fp29_mul(r.c1, a.c1, s); }
__device__ __forceinline__ void fp2_29_mul_u(Fp2_29& r, const Fp2_29& a) {
    Fp29 t; fp29_dbl(t, a.c1); fp29_neg(t, t);
    fp29_copy(r.c1, a.c0); fp29_copy(r.c0, t);
}

// ============================================================================
// Engine B: 9x29 Comba S522 Lazy Fp2 / Fp6 (873.88 Mfp6/s = 2.06x v2.0, 664B stack!)
// ZERO Fp6Dbl29! Leaf __noinline__ fp2/fp4/fp6 return reduced Fp2_29/Fp6_29!
// ============================================================================
__device__ __forceinline__ void fp2_29_mul_s522(Fp2Dbl29& r, const Fp2_29& a, const Fp2_29& b) {
    S522 t0, t1, t2;
    Fp29 sa, sb;
    fp29_mul_s522(t0, a.c0, b.c0);
    fp29_mul_s522(t1, a.c1, b.c1);
    fp29_add_nofold(sa, a.c0, a.c1);
    fp29_add_nofold(sb, b.c0, b.c1);
    fp29_mul_s522(t2, sa, sb);
    #pragma unroll
    for (int j = 0; j < 18; ++j) {
        r.c0.d[j] = t0.d[j] - (t1.d[j] << 1);
        r.c1.d[j] = t2.d[j] - t0.d[j] - t1.d[j];
    }
    s522_carry(r.c0);
    s522_carry(r.c1);
}

__device__ __forceinline__ void fp2_29_sqr_s522(Fp2Dbl29& r, const Fp2_29& a) {
    Fp29 sa, a1x2, s1;
    S522 t0, t1;
    fp29_add_nofold(sa, a.c0, a.c1);
    fp29_dbl(a1x2, a.c1);
    fp29_sub_nofold(s1, a.c0, a1x2);
    fp29_mul_s522(t0, sa, s1);
    fp29_mul_s522(t1, a.c0, a.c1);
    #pragma unroll
    for (int j = 0; j < 18; ++j) {
        r.c0.d[j] = t0.d[j] + t1.d[j];
        r.c1.d[j] = t1.d[j] << 1;
    }
    s522_carry(r.c0);
    s522_carry(r.c1);
}

__device__ __forceinline__ void fp2_29_red(Fp2_29& r, const Fp2Dbl29& t) {
    fp29_mont_red_s522(r.c0, t.c0);
    fp29_mont_red_s522(r.c1, t.c1);
}

// Leaf __noinline__ Lazy Fp2 mul (3 half-muls + 2 reds) & sqr (2 half-muls + 2 reds)
static __device__ __noinline__ void fp2_29_mul(Fp2_29& r, const Fp2_29& a, const Fp2_29& b) {
    Fp2Dbl29 t; fp2_29_mul_s522(t, a, b); fp2_29_red(r, t);
}

static __device__ __noinline__ void fp2_29_sqr(Fp2_29& r, const Fp2_29& a) {
    Fp2Dbl29 t; fp2_29_sqr_s522(t, a); fp2_29_red(r, t);
}


__device__ __forceinline__ void fp2_unpack_m256(Fp2_29& r, const Fp2& a) { u256_m256_to_fp29(r.c0, a.c0); u256_m256_to_fp29(r.c1, a.c1); }
__device__ __forceinline__ void fp2_pack_m256(Fp2& r, const Fp2_29& a) { fp29_to_u256_m256(r.c0, a.c0); fp29_to_u256_m256(r.c1, a.c1); }
__device__ __forceinline__ void g1_unpack_m256(G1Aff29& r, const G1Affine& a) { u256_m256_to_fp29(r.x, a.x); u256_m256_to_fp29(r.y, a.y); }
__device__ __forceinline__ void g1_pack_m256(G1Affine& r, const G1Aff29& a) { fp29_to_u256_m256(r.x, a.x); fp29_to_u256_m256(r.y, a.y); }
__device__ __forceinline__ void g2_unpack_m256(G2Aff29& r, const G2Affine& a) { fp2_unpack_m256(r.x, a.x); fp2_unpack_m256(r.y, a.y); }
__device__ __forceinline__ void g2_pack_m256(G2Affine& r, const G2Aff29& a) { fp2_pack_m256(r.x, a.x); fp2_pack_m256(r.y, a.y); }

} // namespace sm9
} // namespace guomi
