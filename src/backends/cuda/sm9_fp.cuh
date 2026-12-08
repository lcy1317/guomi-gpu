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
// 512-bit Lazy Reduction Primitives mod Q * 2^256 (Q < 0.712 * 2^256 -> Q^2 < Q * 2^256!)
// Eliminates 33%..67% of Montgomery reductions across Fp2 / Fp4 / Fp6 / Fp12!
// ============================================================================
struct U512 { uint32_t v[16]; };
struct Fp2Dbl { U512 c0, c1; };

// Pure-PTX 256x256 -> 512 unreduced product (guaranteed < Q^2 < Q * 2^256!)
__device__ __forceinline__ void fp_mul_u512(U512& s, const U256& a, const U256& b) {
    uint32_t b0=b.v[0], b1=b.v[1], b2=b.v[2], b3=b.v[3];
    uint32_t b4=b.v[4], b5=b.v[5], b6=b.v[6], b7=b.v[7];
    {
        uint32_t ai = a.v[0];
        asm volatile(
            "mul.lo.u32     %0, %9, %10;\n\t" "mul.lo.u32     %1, %9, %11;\n\t"
            "mul.lo.u32     %2, %9, %12;\n\t" "mul.lo.u32     %3, %9, %13;\n\t"
            "mul.lo.u32     %4, %9, %14;\n\t" "mul.lo.u32     %5, %9, %15;\n\t"
            "mul.lo.u32     %6, %9, %16;\n\t" "mul.lo.u32     %7, %9, %17;\n\t"
            "mad.hi.cc.u32  %1, %9, %10, %1;\n\t" "madc.hi.cc.u32 %2, %9, %11, %2;\n\t"
            "madc.hi.cc.u32 %3, %9, %12, %3;\n\t" "madc.hi.cc.u32 %4, %9, %13, %4;\n\t"
            "madc.hi.cc.u32 %5, %9, %14, %5;\n\t" "madc.hi.cc.u32 %6, %9, %15, %6;\n\t"
            "madc.hi.cc.u32 %7, %9, %16, %7;\n\t" "madc.hi.u32    %8, %9, %17, 0;\n\t"
            : "=r"(s.v[0]),"=r"(s.v[1]),"=r"(s.v[2]),"=r"(s.v[3]),"=r"(s.v[4]),"=r"(s.v[5]),"=r"(s.v[6]),"=r"(s.v[7]),"=r"(s.v[8])
            : "r"(ai),"r"(b0),"r"(b1),"r"(b2),"r"(b3),"r"(b4),"r"(b5),"r"(b6),"r"(b7)
        );
    }
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        uint32_t ai = a.v[i];
        asm volatile(
            "mad.lo.cc.u32  %0, %9, %10, %0;\n\t" "madc.lo.cc.u32 %1, %9, %11, %1;\n\t"
            "madc.lo.cc.u32 %2, %9, %12, %2;\n\t" "madc.lo.cc.u32 %3, %9, %13, %3;\n\t"
            "madc.lo.cc.u32 %4, %9, %14, %4;\n\t" "madc.lo.cc.u32 %5, %9, %15, %5;\n\t"
            "madc.lo.cc.u32 %6, %9, %16, %6;\n\t" "madc.lo.cc.u32 %7, %9, %17, %7;\n\t"
            "addc.u32       %8, 0,  0;\n\t"
            "mad.hi.cc.u32  %1, %9, %10, %1;\n\t" "madc.hi.cc.u32 %2, %9, %11, %2;\n\t"
            "madc.hi.cc.u32 %3, %9, %12, %3;\n\t" "madc.hi.cc.u32 %4, %9, %13, %4;\n\t"
            "madc.hi.cc.u32 %5, %9, %14, %5;\n\t" "madc.hi.cc.u32 %6, %9, %15, %6;\n\t"
            "madc.hi.cc.u32 %7, %9, %16, %7;\n\t" "madc.hi.u32    %8, %9, %17, %8;\n\t"
            : "+r"(s.v[i]),"+r"(s.v[i+1]),"+r"(s.v[i+2]),"+r"(s.v[i+3]),"+r"(s.v[i+4]),"+r"(s.v[i+5]),"+r"(s.v[i+6]),"+r"(s.v[i+7]),"=r"(s.v[i+8])
            : "r"(ai),"r"(b0),"r"(b1),"r"(b2),"r"(b3),"r"(b4),"r"(b5),"r"(b6),"r"(b7)
        );
    }
}

// Pure-PTX 36-product 256-bit unreduced squaring (44% fewer multiplies than fp_mul_u512!)
__device__ __forceinline__ void fp_sqr_u512(U512& s, const U256& a) {
    uint32_t a0=a.v[0], a1=a.v[1], a2=a.v[2], a3=a.v[3];
    uint32_t a4=a.v[4], a5=a.v[5], a6=a.v[6], a7=a.v[7];
    uint32_t s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
    uint32_t s8=0, s9=0, s10=0, s11=0, s12=0, s13=0, s14=0, s15=0;

    asm volatile(
        "mul.lo.u32     %0, %8,  %9;\n\t"  "mul.lo.u32     %1, %8,  %10;\n\t"
        "mul.lo.u32     %2, %8,  %11;\n\t" "mul.lo.u32     %3, %8,  %12;\n\t"
        "mul.lo.u32     %4, %8,  %13;\n\t" "mul.lo.u32     %5, %8,  %14;\n\t"
        "mul.lo.u32     %6, %8,  %15;\n\t"
        "mad.hi.cc.u32  %1, %8,  %9,  %1;\n\t" "madc.hi.cc.u32 %2, %8,  %10, %2;\n\t"
        "madc.hi.cc.u32 %3, %8,  %11, %3;\n\t" "madc.hi.cc.u32 %4, %8,  %12, %4;\n\t"
        "madc.hi.cc.u32 %5, %8,  %13, %5;\n\t" "madc.hi.cc.u32 %6, %8,  %14, %6;\n\t"
        "madc.hi.u32    %7, %8,  %15, 0;\n\t"
        : "=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(s8)
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)
    );
    asm volatile(
        "mad.lo.cc.u32  %0, %7, %8,  %0;\n\t" "madc.lo.cc.u32 %1, %7, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %7, %10, %2;\n\t" "madc.lo.cc.u32 %3, %7, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %7, %12, %4;\n\t" "madc.lo.cc.u32 %5, %7, %13, %5;\n\t"
        "addc.u32       %6, 0,  0;\n\t"
        "mad.hi.cc.u32  %1, %7, %8,  %1;\n\t" "madc.hi.cc.u32 %2, %7, %9,  %2;\n\t"
        "madc.hi.cc.u32 %3, %7, %10, %3;\n\t" "madc.hi.cc.u32 %4, %7, %11, %4;\n\t"
        "madc.hi.cc.u32 %5, %7, %12, %5;\n\t" "madc.hi.u32    %6, %7, %13, %6;\n\t"
        : "+r"(s3),"+r"(s4),"+r"(s5),"+r"(s6),"+r"(s7),"+r"(s8),"=r"(s9)
        : "r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)
    );
    asm volatile(
        "mad.lo.cc.u32  %0, %6, %7,  %0;\n\t" "madc.lo.cc.u32 %1, %6, %8,  %1;\n\t"
        "madc.lo.cc.u32 %2, %6, %9,  %2;\n\t" "madc.lo.cc.u32 %3, %6, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %6, %11, %4;\n\t" "addc.u32       %5, 0,  0;\n\t"
        "mad.hi.cc.u32  %1, %6, %7,  %1;\n\t" "madc.hi.cc.u32 %2, %6, %8,  %2;\n\t"
        "madc.hi.cc.u32 %3, %6, %9,  %3;\n\t" "madc.hi.cc.u32 %4, %6, %10, %4;\n\t"
        "madc.hi.u32    %5, %6, %11, %5;\n\t"
        : "+r"(s5),"+r"(s6),"+r"(s7),"+r"(s8),"+r"(s9),"=r"(s10)
        : "r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)
    );
    asm volatile(
        "mad.lo.cc.u32  %0, %5, %6, %0;\n\t" "madc.lo.cc.u32 %1, %5, %7, %1;\n\t"
        "madc.lo.cc.u32 %2, %5, %8, %2;\n\t" "madc.lo.cc.u32 %3, %5, %9, %3;\n\t"
        "addc.u32       %4, 0,  0;\n\t"
        "mad.hi.cc.u32  %1, %5, %6, %1;\n\t" "madc.hi.cc.u32 %2, %5, %7, %2;\n\t"
        "madc.hi.cc.u32 %3, %5, %8, %3;\n\t" "madc.hi.u32    %4, %5, %9, %4;\n\t"
        : "+r"(s7),"+r"(s8),"+r"(s9),"+r"(s10),"=r"(s11)
        : "r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)
    );
    asm volatile(
        "mad.lo.cc.u32  %0, %4, %5, %0;\n\t" "madc.lo.cc.u32 %1, %4, %6, %1;\n\t"
        "madc.lo.cc.u32 %2, %4, %7, %2;\n\t" "addc.u32       %3, 0,  0;\n\t"
        "mad.hi.cc.u32  %1, %4, %5, %1;\n\t" "madc.hi.cc.u32 %2, %4, %6, %2;\n\t"
        "madc.hi.u32    %3, %4, %7, %3;\n\t"
        : "+r"(s9),"+r"(s10),"+r"(s11),"=r"(s12)
        : "r"(a4),"r"(a5),"r"(a6),"r"(a7)
    );
    asm volatile(
        "mad.lo.cc.u32  %0, %4, %5, %0;\n\t" "madc.lo.cc.u32 %1, %4, %6, %1;\n\t"
        "addc.u32       %2, 0,  0;\n\t"
        "mad.hi.cc.u32  %1, %4, %5, %1;\n\t" "madc.hi.u32    %2, %4, %6, %2;\n\t"
        "mad.lo.cc.u32  %2, %5, %6, %2;\n\t" "madc.hi.u32    %3, %5, %6, 0;\n\t"
        : "+r"(s11),"+r"(s12),"=r"(s13),"=r"(s14)
        : "r"(a5),"r"(a6),"r"(a7)
    );
    s15 = s14 >> 31;
    s14 = __funnelshift_l(s13, s14, 1); s13 = __funnelshift_l(s12, s13, 1);
    s12 = __funnelshift_l(s11, s12, 1); s11 = __funnelshift_l(s10, s11, 1);
    s10 = __funnelshift_l(s9,  s10, 1); s9  = __funnelshift_l(s8,  s9,  1);
    s8  = __funnelshift_l(s7,  s8,  1); s7  = __funnelshift_l(s6,  s7,  1);
    s6  = __funnelshift_l(s5,  s6,  1); s5  = __funnelshift_l(s4,  s5,  1);
    s4  = __funnelshift_l(s3,  s4,  1); s3  = __funnelshift_l(s2,  s3,  1);
    s2  = __funnelshift_l(s1,  s2,  1); s1  = s1 << 1;

    asm volatile(
        "mul.lo.u32     %0,  %16, %16;\n\t"     "mad.hi.cc.u32  %1,  %16, %16, %1;\n\t"
        "madc.lo.cc.u32 %2,  %17, %17, %2;\n\t" "madc.hi.cc.u32 %3,  %17, %17, %3;\n\t"
        "madc.lo.cc.u32 %4,  %18, %18, %4;\n\t" "madc.hi.cc.u32 %5,  %18, %18, %5;\n\t"
        "madc.lo.cc.u32 %6,  %19, %19, %6;\n\t" "madc.hi.cc.u32 %7,  %19, %19, %7;\n\t"
        "madc.lo.cc.u32 %8,  %20, %20, %8;\n\t" "madc.hi.cc.u32 %9,  %20, %20, %9;\n\t"
        "madc.lo.cc.u32 %10, %21, %21, %10;\n\t" "madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
        "madc.lo.cc.u32 %12, %22, %22, %12;\n\t" "madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
        "madc.lo.cc.u32 %14, %23, %23, %14;\n\t" "madc.hi.u32    %15, %23, %23, %15;\n\t"
        : "=r"(s0),"+r"(s1),"+r"(s2),"+r"(s3),"+r"(s4),"+r"(s5),"+r"(s6),"+r"(s7),
          "+r"(s8),"+r"(s9),"+r"(s10),"+r"(s11),"+r"(s12),"+r"(s13),"+r"(s14),"+r"(s15)
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)
    );
    s.v[0]=s0; s.v[1]=s1; s.v[2]=s2; s.v[3]=s3; s.v[4]=s4; s.v[5]=s5; s.v[6]=s6; s.v[7]=s7;
    s.v[8]=s8; s.v[9]=s9; s.v[10]=s10; s.v[11]=s11; s.v[12]=s12; s.v[13]=s13; s.v[14]=s14; s.v[15]=s15;
}

// 10-register Montgomery reduction of U512 T in [0, Q*2^256) -> r = T * R^{-1} mod Q in [0, Q-1]
__device__ __forceinline__ void fp_mont_red_u512(U256& r, const U512& T) {
    uint32_t m0=DC_Q[0], m1=DC_Q[1], m2=DC_Q[2], m3=DC_Q[3];
    uint32_t m4=DC_Q[4], m5=DC_Q[5], m6=DC_Q[6], m7=DC_Q[7];
    uint32_t t0=T.v[0], t1=T.v[1], t2=T.v[2], t3=T.v[3];
    uint32_t t4=T.v[4], t5=T.v[5], t6=T.v[6], t7=T.v[7], t8=T.v[8], t9=0u;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t u = t0 * SM9_Q_INV32, dummy;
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
        t0=t1; t1=t2; t2=t3; t3=t4; t4=t5; t5=t6; t6=t7; t7=t8; t8=t9; t9=0u;
        if (k < 7) {
            asm volatile(
                "add.cc.u32 %0, %0, %2;\n\t"
                "addc.u32   %1, 0,  0;\n\t"
                : "+r"(t8), "=r"(t9) : "r"(T.v[k + 9])
            );
        }
    }
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,borrow;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(borrow)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7),"r"(t8)
    );
    uint32_t mask = borrow;
    r.v[0]=(t0&mask)|(s0&~mask); r.v[1]=(t1&mask)|(s1&~mask);
    r.v[2]=(t2&mask)|(s2&~mask); r.v[3]=(t3&mask)|(s3&~mask);
    r.v[4]=(t4&mask)|(s4&~mask); r.v[5]=(t5&mask)|(s5&~mask);
    r.v[6]=(t6&mask)|(s6&~mask); r.v[7]=(t7&mask)|(s7&~mask);
}

// 512-bit modular add/sub/neg mod Q*2^256 (ONLY high 8 limbs reduced mod Q!)
__device__ __forceinline__ void u512_add_qR(U512& r, const U512& a, const U512& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7, t8,t9,t10,t11,t12,t13,t14,t15, carry;
    asm volatile(
        "add.cc.u32  %0,  %17, %33;\n\t" "addc.cc.u32 %1,  %18, %34;\n\t"
        "addc.cc.u32 %2,  %19, %35;\n\t" "addc.cc.u32 %3,  %20, %36;\n\t"
        "addc.cc.u32 %4,  %21, %37;\n\t" "addc.cc.u32 %5,  %22, %38;\n\t"
        "addc.cc.u32 %6,  %23, %39;\n\t" "addc.cc.u32 %7,  %24, %40;\n\t"
        "addc.cc.u32 %8,  %25, %41;\n\t" "addc.cc.u32 %9,  %26, %42;\n\t"
        "addc.cc.u32 %10, %27, %43;\n\t" "addc.cc.u32 %11, %28, %44;\n\t"
        "addc.cc.u32 %12, %29, %45;\n\t" "addc.cc.u32 %13, %30, %46;\n\t"
        "addc.cc.u32 %14, %31, %47;\n\t" "addc.cc.u32 %15, %32, %48;\n\t"
        "addc.u32    %16, 0,   0;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),
          "=r"(t8),"=r"(t9),"=r"(t10),"=r"(t11),"=r"(t12),"=r"(t13),"=r"(t14),"=r"(t15),"=r"(carry)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(a.v[8]),"r"(a.v[9]),"r"(a.v[10]),"r"(a.v[11]),"r"(a.v[12]),"r"(a.v[13]),"r"(a.v[14]),"r"(a.v[15]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7]),
          "r"(b.v[8]),"r"(b.v[9]),"r"(b.v[10]),"r"(b.v[11]),"r"(b.v[12]),"r"(b.v[13]),"r"(b.v[14]),"r"(b.v[15])
    );
    uint32_t s8,s9,s10,s11,s12,s13,s14,s15,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s8),"=r"(s9),"=r"(s10),"=r"(s11),"=r"(s12),"=r"(s13),"=r"(s14),"=r"(s15),"=r"(bw)
        : "r"(t8),"r"(t9),"r"(t10),"r"(t11),"r"(t12),"r"(t13),"r"(t14),"r"(t15),
          "r"(DC_Q[0]),"r"(DC_Q[1]),"r"(DC_Q[2]),"r"(DC_Q[3]),
          "r"(DC_Q[4]),"r"(DC_Q[5]),"r"(DC_Q[6]),"r"(DC_Q[7]),"r"(carry)
    );
    r.v[0]=t0; r.v[1]=t1; r.v[2]=t2; r.v[3]=t3; r.v[4]=t4; r.v[5]=t5; r.v[6]=t6; r.v[7]=t7;
    r.v[8]=(t8&bw)|(s8&~bw);   r.v[9]=(t9&bw)|(s9&~bw);   r.v[10]=(t10&bw)|(s10&~bw); r.v[11]=(t11&bw)|(s11&~bw);
    r.v[12]=(t12&bw)|(s12&~bw); r.v[13]=(t13&bw)|(s13&~bw); r.v[14]=(t14&bw)|(s14&~bw); r.v[15]=(t15&bw)|(s15&~bw);
}

__device__ __forceinline__ void u512_sub_qR(U512& r, const U512& a, const U512& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7, t8,t9,t10,t11,t12,t13,t14,t15, bw;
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
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),
          "=r"(t8),"=r"(t9),"=r"(t10),"=r"(t11),"=r"(t12),"=r"(t13),"=r"(t14),"=r"(t15),"=r"(bw)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(a.v[8]),"r"(a.v[9]),"r"(a.v[10]),"r"(a.v[11]),"r"(a.v[12]),"r"(a.v[13]),"r"(a.v[14]),"r"(a.v[15]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7]),
          "r"(b.v[8]),"r"(b.v[9]),"r"(b.v[10]),"r"(b.v[11]),"r"(b.v[12]),"r"(b.v[13]),"r"(b.v[14]),"r"(b.v[15])
    );
    r.v[0]=t0; r.v[1]=t1; r.v[2]=t2; r.v[3]=t3; r.v[4]=t4; r.v[5]=t5; r.v[6]=t6; r.v[7]=t7;
    asm volatile(
        "add.cc.u32  %0, %8,  %16;\n\t" "addc.cc.u32 %1, %9,  %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t" "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t" "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t" "addc.u32    %7, %15, %23;\n\t"
        : "=r"(r.v[8]),"=r"(r.v[9]),"=r"(r.v[10]),"=r"(r.v[11]),"=r"(r.v[12]),"=r"(r.v[13]),"=r"(r.v[14]),"=r"(r.v[15])
        : "r"(t8),"r"(t9),"r"(t10),"r"(t11),"r"(t12),"r"(t13),"r"(t14),"r"(t15),
          "r"(DC_Q[0]&bw),"r"(DC_Q[1]&bw),"r"(DC_Q[2]&bw),"r"(DC_Q[3]&bw),
          "r"(DC_Q[4]&bw),"r"(DC_Q[5]&bw),"r"(DC_Q[6]&bw),"r"(DC_Q[7]&bw)
    );
}

__device__ __forceinline__ void u512_neg_qR(U512& r, const U512& a) {
    U512 z;
    #pragma unroll
    for (int i = 0; i < 16; ++i) z.v[i] = 0u;
    u512_sub_qR(r, z, a);
}

__device__ __forceinline__ void fp_mul(U256& r, const U256& a, const U256& b) {
    mont_mul_ptx<false>(r, a, b);
}
__device__ __forceinline__ void fp_sqr(U256& r, const U256& a) {
    U512 s; fp_sqr_u512(s, a); fp_mont_red_u512(r, s);
}
__device__ __forceinline__ void fn_mul(U256& r, const U256& a, const U256& b) {
    mont_mul_ptx<true>(r, a, b);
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

// Fermat inversion in Fp (divergence-free, 255 squarings + ~50 muls using 4-bit window)
__device__ __noinline__ void fp_inv(U256& r, const U256& a) {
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

// Fermat inversion mod N (in Montgomery form mod N)
__device__ __noinline__ void fn_inv(U256& r, const U256& a) {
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
                fn_mul(acc, acc, acc); fn_mul(acc, acc, acc); fn_mul(acc, acc, acc); fn_mul(acc, acc, acc);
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

// Unreduced Fp2 arithmetic mod Q*2^256 (ZERO Montgomery reductions!)
__device__ __forceinline__ void fp2_dbl_add(Fp2Dbl& r, const Fp2Dbl& a, const Fp2Dbl& b) {
    u512_add_qR(r.c0, a.c0, b.c0);
    u512_add_qR(r.c1, a.c1, b.c1);
}
__device__ __forceinline__ void fp2_dbl_sub(Fp2Dbl& r, const Fp2Dbl& a, const Fp2Dbl& b) {
    u512_sub_qR(r.c0, a.c0, b.c0);
    u512_sub_qR(r.c1, a.c1, b.c1);
}
__device__ __forceinline__ void fp2_dbl_mul_u(Fp2Dbl& r, const Fp2Dbl& a) {
    U512 t;
    u512_add_qR(t, a.c1, a.c1);
    r.c1 = a.c0;
    u512_neg_qR(r.c0, t);
}
__device__ __forceinline__ void fp2_dbl_red(Fp2& r, const Fp2Dbl& a) {
    fp_mont_red_u512(r.c0, a.c0);
    fp_mont_red_u512(r.c1, a.c1);
}

// Lazy Karatsuba Fp2 multiplication -> unreduced Fp2Dbl (3 Fp muls, ZERO reductions!)
__device__ __forceinline__ void fp2_mul_u512(Fp2Dbl& r, const Fp2& a, const Fp2& b) {
    U512 v0, v1, t2;
    U256 s0, s1;
    fp_mul_u512(v0, a.c0, b.c0);
    fp_mul_u512(v1, a.c1, b.c1);
    fp_add(s0, a.c0, a.c1);
    fp_add(s1, b.c0, b.c1);
    fp_mul_u512(t2, s0, s1);
    u512_sub_qR(t2, t2, v0);
    u512_sub_qR(r.c1, t2, v1);
    u512_sub_qR(t2, v0, v1);
    u512_sub_qR(r.c0, t2, v1);
}

// Lazy Complex Fp2 squaring -> unreduced Fp2Dbl (ONLY 2 Fp muls, ZERO reductions!)
__device__ __forceinline__ void fp2_sqr_u512(Fp2Dbl& r, const Fp2& a) {
    U512 v0, t0;
    U256 s0, t1, s1;
    fp_mul_u512(v0, a.c0, a.c1);
    fp_add(s0, a.c0, a.c1);
    fp_dbl(t1, a.c1);
    fp_sub(s1, a.c0, t1);
    fp_mul_u512(t0, s0, s1);
    u512_add_qR(r.c0, t0, v0);
    u512_add_qR(r.c1, v0, v0);
}

// Lazy Karatsuba Fp2 multiplication: 3 Fp muls + ONLY 2 Montgomery reductions! (Saves 17%!)
__device__ __noinline__ void fp2_mul(Fp2& r, const Fp2& a, const Fp2& b) {
    Fp2Dbl d;
    fp2_mul_u512(d, a, b);
    fp2_dbl_red(r, d);
}

// Complex Fp2 squaring: ONLY 2 Fp muls + 2 reductions!
__device__ __noinline__ void fp2_sqr(Fp2& r, const Fp2& a) {
    Fp2Dbl d;
    fp2_sqr_u512(d, a);
    fp2_dbl_red(r, d);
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

// Lazy Karatsuba Fp6 mul: 18 Fp muls + ONLY 6 Montgomery reductions! (Saves 33.3% IMADs!)
__device__ __noinline__ void fp6_mul(Fp6& r, const Fp6& a, const Fp6& b) {
    Fp2Dbl v0, v1, v2, t2, u0;
    Fp2 s0, s1, rc0, rc1, rc2;
    fp2_mul_u512(v0, a.c0, b.c0);
    fp2_mul_u512(v1, a.c1, b.c1);
    fp2_mul_u512(v2, a.c2, b.c2);

    fp2_add(s0, a.c1, a.c2); fp2_add(s1, b.c1, b.c2);
    fp2_mul_u512(t2, s0, s1); fp2_dbl_sub(t2, t2, v1); fp2_dbl_sub(t2, t2, v2);
    fp2_dbl_mul_u(u0, t2); fp2_dbl_add(u0, v0, u0);
    fp2_dbl_red(rc0, u0);

    fp2_add(s0, a.c0, a.c1); fp2_add(s1, b.c0, b.c1);
    fp2_mul_u512(t2, s0, s1); fp2_dbl_sub(t2, t2, v0); fp2_dbl_sub(t2, t2, v1);
    fp2_dbl_mul_u(u0, v2); fp2_dbl_add(u0, t2, u0);
    fp2_dbl_red(rc1, u0);

    fp2_add(s0, a.c0, a.c2); fp2_add(s1, b.c0, b.c2);
    fp2_mul_u512(t2, s0, s1); fp2_dbl_sub(t2, t2, v0); fp2_dbl_sub(t2, t2, v2);
    fp2_dbl_add(t2, t2, v1);
    fp2_dbl_red(rc2, t2);

    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

// Lazy Chung-Hasan SQR2 Fp6 squaring: 12 Fp muls + ONLY 6 reductions!
__device__ __noinline__ void fp6_sqr(Fp6& r, const Fp6& a) {
    Fp2Dbl s0, s1, s2, s3, s4, t0;
    Fp2 tmp, rc0, rc1, rc2;
    fp2_sqr_u512(s0, a.c0);
    fp2_mul_u512(s1, a.c0, a.c1); fp2_dbl_add(s1, s1, s1);
    fp2_sub(tmp, a.c0, a.c1); fp2_add(tmp, tmp, a.c2); fp2_sqr_u512(s2, tmp);
    fp2_mul_u512(s3, a.c1, a.c2); fp2_dbl_add(s3, s3, s3);
    fp2_sqr_u512(s4, a.c2);

    fp2_dbl_mul_u(t0, s3); fp2_dbl_add(t0, s0, t0);
    fp2_dbl_red(rc0, t0);

    fp2_dbl_mul_u(t0, s4); fp2_dbl_add(t0, s1, t0);
    fp2_dbl_red(rc1, t0);

    fp2_dbl_add(t0, s1, s2); fp2_dbl_add(t0, t0, s3); fp2_dbl_sub(t0, t0, s0); fp2_dbl_sub(t0, t0, s4);
    fp2_dbl_red(rc2, t0);

    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

// Lazy Sparse Fp6 mul by (b0 + b1*v): 15 Fp muls + ONLY 6 reductions! (Saves 30% IMADs in Miller loop!)
__device__ __noinline__ void fp6_mul_01(Fp6& r, const Fp6& a, const Fp2& b0, const Fp2& b1) {
    Fp2Dbl a0b0, a1b1, t0, t1;
    Fp2 s0, s1, rc0, rc1, rc2;
    fp2_mul_u512(a0b0, a.c0, b0);
    fp2_mul_u512(a1b1, a.c1, b1);

    fp2_mul_u512(t0, a.c2, b1); fp2_dbl_mul_u(t1, t0); fp2_dbl_add(t1, a0b0, t1);
    fp2_dbl_red(rc0, t1);

    fp2_add(s0, a.c0, a.c1); fp2_add(s1, b0, b1);
    fp2_mul_u512(t0, s0, s1); fp2_dbl_sub(t0, t0, a0b0); fp2_dbl_sub(t0, t0, a1b1);
    fp2_dbl_red(rc1, t0);

    fp2_mul_u512(t0, a.c2, b0); fp2_dbl_add(t0, t0, a1b1);
    fp2_dbl_red(rc2, t0);

    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

// Sparse Fp6 mul by (b1*v): 9 Fp muls + ONLY 6 reductions!
__device__ __noinline__ void fp6_mul_1(Fp6& r, const Fp6& a, const Fp2& b1) {
    Fp2Dbl t0, t1;
    Fp2 rc0, rc1, rc2;
    fp2_mul_u512(t0, a.c2, b1); fp2_dbl_mul_u(t1, t0); fp2_dbl_red(rc0, t1);
    fp2_mul_u512(t0, a.c0, b1); fp2_dbl_red(rc1, t0);
    fp2_mul_u512(t0, a.c1, b1); fp2_dbl_red(rc2, t0);
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

__device__ __noinline__ void fp6_inv(Fp6& r, const Fp6& a) {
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

__device__ __noinline__ void fp12_mul(Fp12& r, const Fp12& a, const Fp12& b) {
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
__device__ __noinline__ void fp12_sqr(Fp12& r, const Fp12& a) {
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
__device__ __noinline__ void fp12_mul_sparse(Fp12& r, const Fp12& a, const Fp2& l00, const Fp2& l01, const Fp2& l11) {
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
// Lazy Fp4 squaring: 6 Fp muls + ONLY 4 Montgomery reductions! (Saves 17% in cyclotomic squaring!)
__device__ __noinline__ void fp4_sqr(Fp2& r0, Fp2& r1, const Fp2& a, const Fp2& b) {
    Fp2Dbl t0, t1, t2;
    Fp2 ab;
    fp2_sqr_u512(t0, a);
    fp2_sqr_u512(t1, b);
    fp2_add(ab, a, b);
    fp2_sqr_u512(t2, ab);
    fp2_dbl_sub(t2, t2, t0);
    fp2_dbl_sub(t2, t2, t1);
    fp2_dbl_red(r1, t2);
    fp2_dbl_mul_u(t1, t1);
    fp2_dbl_add(t0, t0, t1);
    fp2_dbl_red(r0, t0);
}

__device__ __noinline__ void fp12_sqr_cyc(Fp12& r, const Fp12& a) {
    // Re-index Fp12 as 3 Fp4 elements:
    // z0 = a.c0.c0, z4 = a.c0.c1, z3 = a.c0.c2
    // z2 = a.c1.c0, z1 = a.c1.c1, z5 = a.c1.c2
    // Pairings: (a.c0.c0, a.c1.c1), (a.c1.c0, a.c0.c2), (a.c0.c1, a.c1.c2)
    Fp2 t00, t01, t10, t11, t20, t21, tmp;
    // Note: in Fp12 = Fp2[w]/(w^6 - u):
    // a = g0 + g1*w + g2*w^2 + g3*w^3 + g4*w^4 + g5*w^5
    // where g0=c0.c0, g2=c0.c1, g4=c0.c2, g1=c1.c0, g3=c1.c1, g5=c1.c2
    // Granger-Scott uses Fp4 = Fp2[y]/(y^2 - u) on pairs (g0,g3), (g1,g4), (g2,g5) since w^3 = y satisfies y^2 = w^6 = u!
    fp4_sqr(t00, t01, a.c0.c0, a.c1.c1); // (g0, g3)
    fp4_sqr(t10, t11, a.c1.c0, a.c0.c2); // (g1, g4)
    fp4_sqr(t20, t21, a.c0.c1, a.c1.c2); // (g2, g5)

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

__device__ void fp12_inv(Fp12& r, const Fp12& a) {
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
__device__ void fp12_frob1(Fp12& r, const Fp12& a) {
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

__device__ void fp12_frob2(Fp12& r, const Fp12& a) {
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

__device__ void fp12_frob3(Fp12& r, const Fp12& a) {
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

} // namespace sm9
} // namespace guomi
