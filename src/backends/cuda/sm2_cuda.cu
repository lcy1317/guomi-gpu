#include "guomi_gpu/guomi_all.h"
#include "../../core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm2 {

struct alignas(16) U256 { uint32_t v[8]; };
struct alignas(16) Affine { U256 x, y; };
struct Jac { U256 X, Y, Z; bool inf; };

// ============================================================================
// GM/T 0003-2012 SM2 Curve Constants (Normal Domain — Solinas Fast Reduction!)
// p = 2^256 - 2^224 - 2^96 + 2^64 - 1
// ============================================================================
__device__ __constant__ uint32_t DC_SM2_P[8] = {
    0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
__device__ __constant__ uint32_t DC_SM2_ONE[8] = {1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

__device__ __constant__ uint32_t DC_SM2_N[8] = {
    0x39D54123u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
__device__ __constant__ uint32_t DC_SM2_N_R[8] = {
    0xC62ABEDDu, 0xAC440BF6u, 0xDE39FAD4u, 0x8DFC2094u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u
};
__device__ __constant__ uint32_t DC_SM2_N_R2[8] = {
    0x7C114F20u, 0x901192AFu, 0xDE6FA2FAu, 0x3464504Au,
    0x3AFFE0D4u, 0x620FC84Cu, 0xA22B3D3Bu, 0x1EB5E412u
};
static constexpr uint32_t SM2_N_INV32 = 0x72350975u;

// Standard GM/T 0003.1 Generator G (Normal Domain!)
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
__device__ __forceinline__ void u256_copy(U256& d, const U256& s) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) d.v[i] = s.v[i];
}
__device__ __forceinline__ void u256_load(U256& d, const uint32_t s[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) d.v[i] = s[i];
}
__device__ __forceinline__ bool u256_is_zero(const U256& a) {
    return (a.v[0]|a.v[1]|a.v[2]|a.v[3]|a.v[4]|a.v[5]|a.v[6]|a.v[7]) == 0u;
}

// Divergence-free PTX add/sub/neg mod SM2_P
__device__ __forceinline__ void fp_add(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,c;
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
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(c)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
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
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_P[0]),"r"(DC_SM2_P[1]),"r"(DC_SM2_P[2]),"r"(DC_SM2_P[3]),
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]), "r"(c)
    );
    uint32_t m = bw;
    r.v[0]=(t0&m)|(s0&~m); r.v[1]=(t1&m)|(s1&~m); r.v[2]=(t2&m)|(s2&~m); r.v[3]=(t3&m)|(s3&~m);
    r.v[4]=(t4&m)|(s4&~m); r.v[5]=(t5&m)|(s5&~m); r.v[6]=(t6&m)|(s6&~m); r.v[7]=(t7&m)|(s7&~m);
}

__device__ __forceinline__ void fp_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,bw;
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
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7),"=r"(bw)
        : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7]),
          "r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
    );
    uint32_t p0=DC_SM2_P[0]&bw, p1=DC_SM2_P[1]&bw, p2=0u, p3=DC_SM2_P[3]&bw;
    uint32_t p4=DC_SM2_P[4]&bw, p5=DC_SM2_P[5]&bw, p6=DC_SM2_P[6]&bw, p7=DC_SM2_P[7]&bw;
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
          "r"(p0),"r"(p1),"r"(p2),"r"(p3),"r"(p4),"r"(p5),"r"(p6),"r"(p7)
    );
}

__device__ __forceinline__ void fp_neg(U256& r, const U256& a) {
    U256 z; u256_zero(z); fp_sub(r, z, a);
}
__device__ __forceinline__ void fp_dbl(U256& r, const U256& a) { fp_add(r, a, a); }
__device__ __forceinline__ void fp_tpl(U256& r, const U256& a) { U256 t; fp_add(t, a, a); fp_add(r, t, a); }

// ============================================================================
// GM/T 0003.1 Pure-PTX 32-bit Solinas 512->256 Reduction mod SM2_P!
// ZERO int64_t, ZERO multiplies — 100% native 32-bit add.cc / addc.cc / sub.cc!
// ============================================================================
__device__ __forceinline__ void fp_solinas_reduce(
    U256& r,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    uint32_t s4, uint32_t s5, uint32_t s6, uint32_t s7,
    uint32_t s8, uint32_t s9, uint32_t s10, uint32_t s11,
    uint32_t s12, uint32_t s13, uint32_t s14, uint32_t s15)
{
    // 1. Compute W = W0 + W1 + W2 + W3, then double it (W = 2*(W0+W1+W2+W3)):
    //    W0 = (s15, 0, s15, s14, s13, 0, s15, s15)
    //    W1 = (s14, 0, 0,   0,   0,   0, s14, s14)
    //    W2 = (s13, 0, 0,   0,   0,   0, 0,   s13)
    //    W3 = (s12, 0, 0,   0,   0,   0, 0,   0  )
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7, wc;
    asm volatile(
        "add.cc.u32  %0, %9,  %10;\n\t"  // s15 + s14
        "addc.cc.u32 %1, %9,  %10;\n\t"  // s15 + s14 + c
        "addc.u32    %2, 0,   0;\n\t"    // carry into w2
        "add.cc.u32  %0, %0,  %11;\n\t"  // + s13
        "addc.cc.u32 %1, %1,  0;\n\t"
        "addc.u32    %2, %2,  0;\n\t"
        "add.cc.u32  %7, %9,  %10;\n\t"  // s15 + s14 at w7
        "addc.u32    %8, 0,   0;\n\t"
        "add.cc.u32  %7, %7,  %11;\n\t"  // + s13
        "addc.u32    %8, %8,  0;\n\t"
        "add.cc.u32  %7, %7,  %12;\n\t"  // + s12
        "addc.u32    %8, %8,  0;\n\t"
        : "=r"(w0),"=r"(w1),"=r"(w2),"=r"(w3),"=r"(w4),"=r"(w5),"=r"(w6),"=r"(w7),"=r"(wc)
        : "r"(s15),"r"(s14),"r"(s13),"r"(s12)
    );
    w3 = s13; w4 = s14; w5 = s15; w6 = 0u;
    // Double W: (wc, w7..w0) <<= 1
    wc = (wc << 1) | (w7 >> 31);
    w7 = __funnelshift_l(w6, w7, 1); w6 = __funnelshift_l(w5, w6, 1);
    w5 = __funnelshift_l(w4, w5, 1); w4 = __funnelshift_l(w3, w4, 1);
    w3 = __funnelshift_l(w2, w3, 1); w2 = __funnelshift_l(w1, w2, 1);
    w1 = __funnelshift_l(w0, w1, 1); w0 = w0 << 1;

    // 2. Accumulate T + 2*W + V0 + V1 + V2 + V3 + V4 into (t0..t7, c)
    uint32_t t0=s0, t1=s1, t2=s2, t3=s3, t4=s4, t5=s5, t6=s6, t7=s7, c=wc;
    // + 2*W
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, %11;\n\t" "addc.cc.u32 %3, %3, %12;\n\t"
        "addc.cc.u32 %4, %4, %13;\n\t" "addc.cc.u32 %5, %5, %14;\n\t"
        "addc.cc.u32 %6, %6, %15;\n\t" "addc.cc.u32 %7, %7, %16;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c)
        : "r"(w0),"r"(w1),"r"(w2),"r"(w3),"r"(w4),"r"(w5),"r"(w6),"r"(w7)
    );
    // + V0 = (s8, s11, s10, s9, s8, 0, s9, s8)
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %9;\n\t"
        "addc.cc.u32 %4, %4, %10;\n\t" "addc.cc.u32 %5, %5, %11;\n\t"
        "addc.cc.u32 %6, %6, %12;\n\t" "addc.cc.u32 %7, %7, %9;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c)
        : "r"(s8),"r"(s9),"r"(s10),"r"(s11)
    );
    // + V1 = (s9, s14, s13, s12, s11, 0, s10, s9)
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t" "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t" "addc.cc.u32 %7, %7, %9;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c)
        : "r"(s9),"r"(s10),"r"(s11),"r"(s12),"r"(s13),"r"(s14)
    );
    // + V2 = (s10, s15, s14, s13, s12, 0, s11, s10)
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t" "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t" "addc.cc.u32 %7, %7, %9;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c)
        : "r"(s10),"r"(s11),"r"(s12),"r"(s13),"r"(s14),"r"(s15)
    );
    // + V3 = (s11, 0, 0, s15, s14, 0, s12, s11)
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t" "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"   "addc.cc.u32 %7, %7, %9;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c)
        : "r"(s11),"r"(s12),"r"(s14),"r"(s15)
    );
    // + V4 = (s15, 0, 0, 0, s15, 0, s13, s12)
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"   "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"   "addc.cc.u32 %7, %7, %11;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c)
        : "r"(s12),"r"(s13),"r"(s15)
    );
    // 3. Subtract (s8 + s9 + s13 + s14) << 64 at limb 2!
    uint32_t nlo, nhi;
    asm volatile(
        "add.cc.u32  %0, %2, %3;\n\t" "addc.u32 %1, 0,  0;\n\t"
        "add.cc.u32  %0, %0, %4;\n\t" "addc.u32 %1, %1, 0;\n\t"
        "add.cc.u32  %0, %0, %5;\n\t" "addc.u32 %1, %1, 0;\n\t"
        : "=r"(nlo),"=r"(nhi)
        : "r"(s8),"r"(s9),"r"(s13),"r"(s14)
    );
    asm volatile(
        "sub.cc.u32  %0, %0, %7;\n\t"
        "subc.cc.u32 %1, %1, %8;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, %6, 0;\n\t"
        : "+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c)
        : "r"(nlo),"r"(nhi)
    );

    // 4. Fold c * 2^256 == c * (2^224 + 2^96 - 2^64 + 1) mod P (0 <= c <= 14)
    uint32_t c2;
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %9;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"   "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"   "addc.cc.u32 %7, %7, %9;\n\t"
        "addc.u32    %8, 0,  0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"=r"(c2)
        : "r"(c)
    );
    asm volatile(
        "sub.cc.u32  %0, %0, %7;\n\t"  "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"   "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"   "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, %6, 0;\n\t"
        : "+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c2)
        : "r"(c)
    );

    // 5. Final conditional subtract P
    uint32_t q0,q1,q2,q3,q4,q5,q6,q7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(q0),"=r"(q1),"=r"(q2),"=r"(q3),"=r"(q4),"=r"(q5),"=r"(q6),"=r"(q7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_P[0]),"r"(DC_SM2_P[1]),"r"(DC_SM2_P[2]),"r"(DC_SM2_P[3]),
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]), "r"(c2)
    );
    uint32_t m = bw;
    r.v[0]=(t0&m)|(q0&~m); r.v[1]=(t1&m)|(q1&~m); r.v[2]=(t2&m)|(q2&~m); r.v[3]=(t3&m)|(q3&~m);
    r.v[4]=(t4&m)|(q4&~m); r.v[5]=(t5&m)|(q5&~m); r.v[6]=(t6&m)|(q6&~m); r.v[7]=(t7&m)|(q7&~m);
}

// Pure-PTX 256x256 -> 512 Mul + Solinas Reduction mod SM2_P!
__device__ __forceinline__ void fp_mul(U256& r, const U256& a, const U256& b) {
    uint32_t s[16];
    uint32_t b0=b.v[0], b1=b.v[1], b2=b.v[2], b3=b.v[3];
    uint32_t b4=b.v[4], b5=b.v[5], b6=b.v[6], b7=b.v[7];
    // i = 0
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
            : "=r"(s[0]),"=r"(s[1]),"=r"(s[2]),"=r"(s[3]),"=r"(s[4]),"=r"(s[5]),"=r"(s[6]),"=r"(s[7]),"=r"(s[8])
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
            : "+r"(s[i]),"+r"(s[i+1]),"+r"(s[i+2]),"+r"(s[i+3]),"+r"(s[i+4]),"+r"(s[i+5]),"+r"(s[i+6]),"+r"(s[i+7]),"=r"(s[i+8])
            : "r"(ai),"r"(b0),"r"(b1),"r"(b2),"r"(b3),"r"(b4),"r"(b5),"r"(b6),"r"(b7)
        );
    }
    fp_solinas_reduce(r, s[0],s[1],s[2],s[3],s[4],s[5],s[6],s[7],s[8],s[9],s[10],s[11],s[12],s[13],s[14],s[15]);
}

// Pure-PTX 36-product Squaring + Solinas Reduction mod SM2_P!
__device__ __forceinline__ void fp_sqr(U256& r, const U256& a) {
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
    fp_solinas_reduce(r, s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15);
}

// Fast Fermat inversion for SM2_P (255 squarings + 14 muls, using ultra-fast Solinas fp_sqr!)
__device__ __noinline__ void fp_inv(U256& r, const U256& x) {
    U256 x2, x3, x6, x12, x15, x30, x31, x32, t;
    auto sqrn = [](U256& a, int n) { for (int i = 0; i < n; ++i) fp_sqr(a, a); };
    fp_sqr(x2, x); fp_mul(x2, x2, x);
    fp_sqr(x3, x2); fp_mul(x3, x3, x);
    u256_copy(x6, x3); sqrn(x6, 3); fp_mul(x6, x6, x3);
    u256_copy(x12, x6); sqrn(x12, 6); fp_mul(x12, x12, x6);
    u256_copy(x15, x12); sqrn(x15, 3); fp_mul(x15, x15, x3);
    u256_copy(x30, x15); sqrn(x30, 15); fp_mul(x30, x30, x15);
    fp_sqr(x31, x30); fp_mul(x31, x31, x);
    fp_sqr(x32, x31); fp_mul(x32, x32, x);

    u256_copy(t, x31); fp_sqr(t, t);
    for (int b = 0; b < 4; ++b) { sqrn(t, 32); fp_mul(t, t, x32); }
    sqrn(t, 32);
    sqrn(t, 32); fp_mul(t, t, x32);
    sqrn(t, 30); fp_mul(t, t, x30);
    fp_sqr(t, t);
    fp_sqr(t, t); fp_mul(r, t, x);
}

// Modular ops mod SM2_N (scalar order)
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
    uint32_t n0=DC_SM2_N[0]&bw, n1=DC_SM2_N[1]&bw, n2=DC_SM2_N[2]&bw, n3=DC_SM2_N[3]&bw;
    uint32_t n4=DC_SM2_N[4]&bw, n5=DC_SM2_N[5]&bw, n6=DC_SM2_N[6]&bw, n7=DC_SM2_N[7]&bw;
    asm volatile(
        "add.cc.u32  %0, %8,  %16;\n\t" "addc.cc.u32 %1, %9,  %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t" "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t" "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t" "addc.u32    %7, %15, %23;\n\t"
        : "=r"(r.v[0]),"=r"(r.v[1]),"=r"(r.v[2]),"=r"(r.v[3]),"=r"(r.v[4]),"=r"(r.v[5]),"=r"(r.v[6]),"=r"(r.v[7])
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(n0),"r"(n1),"r"(n2),"r"(n3),"r"(n4),"r"(n5),"r"(n6),"r"(n7)
    );
}

__device__ __forceinline__ void fn_mul(U256& r, const U256& a, const U256& b) {
    uint32_t t0=0,t1=0,t2=0,t3=0,t4=0,t5=0,t6=0,t7=0,t8=0,t9=0;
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
            "addc.cc.u32 %8, %8, 0;\n\t" "addc.u32 %9, %9, 0;\n\t"
            : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8),"+r"(t9)
            : "r"(ai),"r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
        );
        asm volatile(
            "mad.hi.cc.u32  %0, %9, %10, %0;\n\t" "madc.hi.cc.u32 %1, %9, %11, %1;\n\t"
            "madc.hi.cc.u32 %2, %9, %12, %2;\n\t" "madc.hi.cc.u32 %3, %9, %13, %3;\n\t"
            "madc.hi.cc.u32 %4, %9, %14, %4;\n\t" "madc.hi.cc.u32 %5, %9, %15, %5;\n\t"
            "madc.hi.cc.u32 %6, %9, %16, %6;\n\t" "madc.hi.cc.u32 %7, %9, %17, %7;\n\t"
            "addc.u32 %8, %8, 0;\n\t"
            : "+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8),"+r"(t9)
            : "r"(ai),"r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
        );
        uint32_t u = t0 * SM2_N_INV32, dummy;
        asm volatile(
            "mad.lo.cc.u32  %9, %10, %11, %0;\n\t" "madc.lo.cc.u32 %1, %10, %12, %1;\n\t"
            "madc.lo.cc.u32 %2, %10, %13, %2;\n\t" "madc.lo.cc.u32 %3, %10, %14, %3;\n\t"
            "madc.lo.cc.u32 %4, %10, %15, %4;\n\t" "madc.lo.cc.u32 %5, %10, %16, %5;\n\t"
            "madc.lo.cc.u32 %6, %10, %17, %6;\n\t" "madc.lo.cc.u32 %7, %10, %18, %7;\n\t"
            "addc.cc.u32 %8, %8, 0;\n\t" "addc.u32 %0, %19, 0;\n\t"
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
            "addc.u32 %8, %8, 0;\n\t"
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
// SM2 Curve Jacobian Arithmetic (a = -3 special doubling: ONLY 3M + 5S!)
// ============================================================================
__device__ __forceinline__ void jac_set_inf(Jac& R) { u256_zero(R.X); u256_load(R.Y, DC_SM2_ONE); u256_zero(R.Z); R.inf = true; }
__device__ __forceinline__ void jac_from_aff(Jac& R, const Affine& P) { u256_copy(R.X, P.x); u256_copy(R.Y, P.y); u256_load(R.Z, DC_SM2_ONE); R.inf = false; }

__device__ __forceinline__ void sm2_dbl_inline(Jac& R, const Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { jac_set_inf(R); return; }
    U256 delta, gamma, beta, b4, alpha, t0, t1, X3, Y3, Z3;
    fp_sqr(delta, P.Z);                     // Z1^2
    fp_sqr(gamma, P.Y);                     // Y1^2
    fp_mul(beta, P.X, gamma);               // X1 * Y1^2
    fp_sub(t0, P.X, delta);
    fp_add(t1, P.X, delta);
    fp_mul(alpha, t0, t1); fp_tpl(alpha, alpha); // alpha = 3*(X1 - Z1^2)*(X1 + Z1^2)
    fp_sqr(X3, alpha);
    fp_dbl(b4, beta); fp_dbl(b4, b4);       // 4*beta (reused!)
    fp_dbl(t0, b4);                         // 8*beta
    fp_sub(X3, X3, t0);                     // X3 = alpha^2 - 8*beta
    fp_add(t0, P.Y, P.Z); fp_sqr(Z3, t0); fp_sub(Z3, Z3, gamma); fp_sub(Z3, Z3, delta); // Z3 = 2*Y1*Z1
    fp_sub(t0, b4, X3);
    fp_mul(Y3, alpha, t0);
    fp_sqr(t1, gamma); fp_dbl(t1, t1); fp_dbl(t1, t1); fp_dbl(t1, t1); // 8*Y1^4
    fp_sub(Y3, Y3, t1);
    u256_copy(R.X, X3); u256_copy(R.Y, Y3); u256_copy(R.Z, Z3); R.inf = false;
}

__device__ __noinline__ void sm2_dbl(Jac& R, const Jac& P) { sm2_dbl_inline(R, P); }

// 5 consecutive a=-3 doublings in 1 call (#pragma unroll 1 -> ZERO code bloat & ZERO register spills!)
__device__ __noinline__ void sm2_dbl_5x(Jac& P) {
    if (P.inf) return;
    #pragma unroll 1
    for (int d = 0; d < 5; ++d) sm2_dbl_inline(P, P);
}

// Mixed addition: Jac + Affine (7M + 4S)
__device__ __noinline__ void sm2_add_mixed(Jac& R, const Jac& P, const Affine& Q) {
    if (P.inf) { jac_from_aff(R, Q); return; }
    U256 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp_sqr(Z1Z1, P.Z);
    fp_mul(U2, Q.x, Z1Z1);
    fp_mul(t, P.Z, Z1Z1);
    fp_mul(S2, Q.y, t);
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.Y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { sm2_dbl_inline(R, P); return; }
        jac_set_inf(R); return;
    }
    fp_dbl(r, r);
    fp_sqr(HH, H);
    fp_dbl(I, HH); fp_dbl(I, I);
    fp_mul(J, H, I);
    fp_mul(V, P.X, I);
    fp_sqr(X3, r); fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_sub(t, V, X3); fp_mul(Y3, r, t);
    fp_mul(t, P.Y, J); fp_dbl(t, t); fp_sub(Y3, Y3, t);
    fp_add(t, P.Z, H); fp_sqr(Z3, t); fp_sub(Z3, Z3, Z1Z1); fp_sub(Z3, Z3, HH);
    u256_copy(R.X, X3); u256_copy(R.Y, Y3); u256_copy(R.Z, Z3); R.inf = false;
}

// Full Jacobian addition (11M + 5S)
__device__ __noinline__ void sm2_add(Jac& R, const Jac& P, const Jac& Q) {
    if (P.inf) { R = Q; return; }
    if (Q.inf) { R = P; return; }
    U256 Z1Z1, Z2Z2, U1, U2, S1, S2, H, I, J, r, V, X3, Y3, Z3, t;
    fp_sqr(Z1Z1, P.Z); fp_sqr(Z2Z2, Q.Z);
    fp_mul(U1, P.X, Z2Z2); fp_mul(U2, Q.X, Z1Z1);
    fp_mul(t, Q.Z, Z2Z2); fp_mul(S1, P.Y, t);
    fp_mul(t, P.Z, Z1Z1); fp_mul(S2, Q.Y, t);
    fp_sub(H, U2, U1);
    fp_sub(r, S2, S1);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { sm2_dbl_inline(R, P); return; }
        jac_set_inf(R); return;
    }
    fp_dbl(r, r);
    fp_dbl(I, H); fp_sqr(I, I);
    fp_mul(J, H, I);
    fp_mul(V, U1, I);
    fp_sqr(X3, r); fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_sub(t, V, X3); fp_mul(Y3, r, t);
    fp_mul(t, S1, J); fp_dbl(t, t); fp_sub(Y3, Y3, t);
    fp_add(t, P.Z, Q.Z); fp_sqr(Z3, t); fp_sub(Z3, Z3, Z1Z1); fp_sub(Z3, Z3, Z2Z2); fp_mul(Z3, Z3, H);
    u256_copy(R.X, X3); u256_copy(R.Y, Y3); u256_copy(R.Z, Z3); R.inf = false;
}

template<int K>
__device__ void batch_fp_inv_local(U256 out[K], const U256 in[K]) {
    U256 pref[K], one; u256_load(one, DC_SM2_ONE);
    U256 v0 = u256_is_zero(in[0]) ? one : in[0];
    u256_copy(pref[0], v0);
    #pragma unroll
    for (int k = 1; k < K; ++k) {
        U256 vk = u256_is_zero(in[k]) ? one : in[k];
        fp_mul(pref[k], pref[k - 1], vk);
    }
    U256 inv; fp_inv(inv, pref[K - 1]);
    #pragma unroll
    for (int k = K - 1; k > 0; --k) {
        U256 vk = u256_is_zero(in[k]) ? one : in[k];
        fp_mul(out[k], inv, pref[k - 1]);
        fp_mul(inv, inv, vk);
    }
    u256_copy(out[0], inv);
}

// ============================================================================
// Signed w=15 L2-Persisting Fixed-Base Table (ONLY 17 mixed adds for 256-bit!)
// 17 full windows * 16,384 + 2 top entries (2^255*G, 2^256*G) = 278,530 Affine = 17.00 MB <= 20 MB PersistL2!
// ============================================================================
static constexpr int SM2_FIX_W = 15;
static constexpr int SM2_FIX_HALF = 1 << (SM2_FIX_W - 1); // 16,384
static constexpr int SM2_FIX_FULL_WINS = 17;              // 17 * 15 = 255 bits!
static constexpr int SM2_TBL_ENTRIES = SM2_FIX_FULL_WINS * SM2_FIX_HALF + 2;

__device__ __forceinline__ uint32_t get_bits(const U256& k, int bit_pos, int width) {
    if (bit_pos >= 256) return 0u;
    int w = bit_pos >> 5, o = bit_pos & 31;
    uint32_t lo = k.v[w] >> o;
    uint32_t hi = (o + width > 32 && w + 1 < 8) ? (k.v[w + 1] << (32 - o)) : 0u;
    return (lo | hi) & ((1u << width) - 1u);
}

// Fast parallel GPU table builder (17 blocks * 64 threads, each thread builds 256 points w/ batch fp_inv<64>!)
__global__ void k_sm2_build_table(Affine* tbl) {
    int win = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    Affine G; u256_load(G.x, DC_SM2_GX); u256_load(G.y, DC_SM2_GY);
    if (win == SM2_FIX_FULL_WINS) {
        if (tid > 1) return;
        Jac step; jac_from_aff(step, G);
        int bits = 255 + tid; // tid=0 -> 2^255*G, tid=1 -> 2^256*G
        for (int b = 0; b < bits; ++b) sm2_dbl(step, step);
        U256 zi, z2, z3;
        fp_inv(zi, step.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(tbl[SM2_FIX_FULL_WINS * SM2_FIX_HALF + tid].x, step.X, z2);
        fp_mul(tbl[SM2_FIX_FULL_WINS * SM2_FIX_HALF + tid].y, step.Y, z3);
        return;
    }
    if (win > SM2_FIX_FULL_WINS) return;
    // Compute base = 2^(win*15) * G
    Jac base_j; jac_from_aff(base_j, G);
    for (int b = 0; b < win * SM2_FIX_W; ++b) sm2_dbl(base_j, base_j);
    U256 zi, z2, z3;
    fp_inv(zi, base_j.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
    Affine base_aff; fp_mul(base_aff.x, base_j.X, z2); fp_mul(base_aff.y, base_j.Y, z3);

    // Thread tid handles indices [start_k .. start_k + 255] (1-based multipliers = start_k+1 .. start_k+256)
    int start_k = tid * 256; // 0, 256, ..., 16128
    // Compute (start_k + 1) * base_aff by binary double-and-add
    Jac acc; jac_set_inf(acc);
    int mult = start_k + 1;
    for (int bit = 15; bit >= 0; --bit) {
        if (!acc.inf) sm2_dbl(acc, acc);
        if ((mult >> bit) & 1) sm2_add_mixed(acc, acc, base_aff);
    }
    // Generate 256 consecutive points in 4 chunks of 64 using batch_fp_inv_local<64>!
    for (int ch = 0; ch < 4; ++ch) {
        Jac pts[64];
        U256 zs[64], zinvs[64];
        for (int j = 0; j < 64; ++j) {
            pts[j] = acc;
            u256_copy(zs[j], acc.Z);
            sm2_add_mixed(acc, acc, base_aff);
        }
        batch_fp_inv_local<64>(zinvs, zs);
        for (int j = 0; j < 64; ++j) {
            fp_sqr(z2, zinvs[j]); fp_mul(z3, z2, zinvs[j]);
            int dst = win * SM2_FIX_HALF + start_k + ch * 64 + j;
            fp_mul(tbl[dst].x, pts[j].X, z2);
            fp_mul(tbl[dst].y, pts[j].Y, z3);
        }
    }
}

__device__ void sm2_fixed_mul_jac(Jac& acc, const U256& k, const Affine* __restrict__ tbl) {
    jac_set_inf(acc);
    int carry = 0;
    #pragma unroll 1
    for (int i = 0; i < SM2_FIX_FULL_WINS; ++i) {
        int val = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
        carry = 0;
        if (val > SM2_FIX_HALF) { val -= (1 << SM2_FIX_W); carry = 1; }
        if (val != 0) {
            bool neg = (val < 0);
            int idx = neg ? -val : val;
            Affine pt = tbl[i * SM2_FIX_HALF + (idx - 1)];
            if (neg) fp_neg(pt.y, pt.y);
            sm2_add_mixed(acc, acc, pt);
        }
    }
    // Bit 255 + carry in {0, 1, 2} -> adds 2^255*G (1) or 2^256*G (2)!
    int top = (int)((k.v[7] >> 31) & 1u) + carry;
    if (top > 0) {
        Affine pt = tbl[SM2_FIX_FULL_WINS * SM2_FIX_HALF + (top - 1)];
        sm2_add_mixed(acc, acc, pt);
    }
}

// ============================================================================
// Signed w=5 Booth Unknown-Point Scalar Mul (ONLY 51 windows + sm2_dbl_5x!)
// Uses pre-inverted 16-entry Affine table T[0..15] = [1..16]*P!
// ============================================================================
__device__ void sm2_unknown_mul_from_tbl(Jac& acc, const Affine T[16], const U256& k) {
    int8_t digits[52];
    int carry = 0;
    #pragma unroll
    for (int i = 0; i < 51; ++i) {
        int val = (int)get_bits(k, i * 5, 5) + carry;
        carry = 0;
        if (val > 16) { val -= 32; carry = 1; }
        digits[i] = (int8_t)val;
    }
    digits[51] = (int8_t)((int)((k.v[7] >> 31) & 1u) + carry); // 0, 1, or 2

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

// In-place minimal-stack Signed w=5 Booth (NO Jac J[16], NO zinvs[15] -> 60% less local mem!)
__device__ void sm2_unknown_mul_jac(Jac& acc, const Affine& P, const U256& k) {
    Affine T[16];
    U256 Z[15], pref[15], one; u256_load(one, DC_SM2_ONE);
    T[0] = P;
    Jac cur; jac_from_aff(cur, P);
    sm2_dbl(cur, cur); // 2P
    #pragma unroll 1
    for (int i = 0; i < 15; ++i) {
        u256_copy(T[i + 1].x, cur.X);
        u256_copy(T[i + 1].y, cur.Y);
        U256 zv = u256_is_zero(cur.Z) ? one : cur.Z;
        u256_copy(Z[i], zv);
        if (i == 0) u256_copy(pref[0], zv);
        else fp_mul(pref[i], pref[i - 1], zv);
        if (i < 14) sm2_add_mixed(cur, cur, P);
    }
    U256 inv; fp_inv(inv, pref[14]);
    #pragma unroll 1
    for (int i = 14; i >= 0; --i) {
        U256 zi;
        if (i > 0) {
            fp_mul(zi, inv, pref[i - 1]);
            fp_mul(inv, inv, Z[i]);
        } else {
            u256_copy(zi, inv);
        }
        U256 z2, z3, ax, ay;
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(ax, T[i + 1].x, z2);
        fp_mul(ay, T[i + 1].y, z3);
        T[i + 1].x = ax; T[i + 1].y = ay;
    }
    sm2_unknown_mul_from_tbl(acc, T, k);
}

// ============================================================================
// High-Throughput SM2 v2.0 Production Kernels (>99.4% SM Active!)
// ============================================================================

// 1. SM2 Fixed PMul (w=15 Persisting L2 + K=16 batch fp_inv + 168 regs/thread -> ~100M+ op/s!)
template<int K = 16>
__global__ __launch_bounds__(64, 6)
void k_sm2_fixed_pmul(Affine* __restrict__ out, const U256* __restrict__ ks,
                      const Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    Jac acc[K];
    U256 zs[K], zinvs[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        sm2_fixed_mul_jac(acc[k], ks[g * K + k], tbl);
        u256_copy(zs[k], acc[k].Z);
    }
    batch_fp_inv_local<K>(zinvs, zs);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 z2, z3;
        fp_sqr(z2, zinvs[k]); fp_mul(z3, z2, zinvs[k]);
        fp_mul(out[g * K + k].x, acc[k].X, z2);
        fp_mul(out[g * K + k].y, acc[k].Y, z3);
    }
}

// 2. SM2 Unknown PMul (Minimal-Stack Signed w=5 Booth + sm2_dbl_5x + K=4 batch inv + 168 regs!)
__global__ __launch_bounds__(64, 6)
void k_sm2_unknown_pmul_w5(Affine* __restrict__ out, const Affine* __restrict__ Ps,
                           const U256* __restrict__ ks, int n_groups) {
    constexpr int K = 4;
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 xs[K], ys[K], zs[K], zinvs[K];
    #pragma unroll 1
    for (int m = 0; m < K; ++m) {
        Jac acc;
        sm2_unknown_mul_jac(acc, Ps[g * K + m], ks[g * K + m]);
        u256_copy(xs[m], acc.X);
        u256_copy(ys[m], acc.Y);
        u256_copy(zs[m], acc.Z);
    }
    batch_fp_inv_local<K>(zinvs, zs);
    #pragma unroll 1
    for (int m = 0; m < K; ++m) {
        U256 z2, z3;
        fp_sqr(z2, zinvs[m]); fp_mul(z3, z2, zinvs[m]);
        fp_mul(out[g * K + m].x, xs[m], z2);
        fp_mul(out[g * K + m].y, ys[m], z3);
    }
}

// 3. SM2 Sign (GM/T 0003.2) — Discards unused Y coordinate (saves 33% stack) + 2-fn_mul + w=15 L2 + 168 regs!
template<int K = 16>
__global__ __launch_bounds__(64, 6)
void k_sm2_sign(U256* __restrict__ r_out, U256* __restrict__ s_out,
                const U256* __restrict__ es, const U256* __restrict__ ks,
                const U256* __restrict__ inv1d_R, const U256* __restrict__ dA_inv1d_R,
                const Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 xs[K], zs[K], zinvs[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Jac acc;
        sm2_fixed_mul_jac(acc, ks[g * K + k], tbl);
        u256_copy(xs[k], acc.X);
        u256_copy(zs[k], acc.Z);
    }
    batch_fp_inv_local<K>(zinvs, zs);
    U256 zero; u256_zero(zero);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        U256 z2, x1, r, t1, t2, s;
        fp_sqr(z2, zinvs[k]);
        fp_mul(x1, xs[k], z2);
        fn_add(x1, x1, zero);
        fn_add(r, es[idx], x1);
        fn_mul(t1, ks[idx], inv1d_R[idx]);
        fn_mul(t2, r, dA_inv1d_R[idx]);
        fn_sub(s, t1, t2);
        r_out[idx] = r;
        s_out[idx] = s;
    }
}

// 4. SM2 Verify (GM/T 0003.2) — Minimal-Stack Signed w=5 Booth + w=15 Persisting L2 + 168 regs!
__global__ __launch_bounds__(64, 6)
void k_sm2_verify_w5(uint8_t* __restrict__ ok_out,
                     const U256* __restrict__ rs, const U256* __restrict__ ss,
                     const U256* __restrict__ es, const Affine* __restrict__ PAs,
                     const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 r = rs[i], s = ss[i], e = es[i], t;
    fn_add(t, r, s);
    Jac v1, v2, V;
    sm2_fixed_mul_jac(v1, s, tbl);
    sm2_unknown_mul_jac(v2, PAs[i], t);
    sm2_add(V, v1, v2);
    if (V.inf) { ok_out[i] = 0; return; }

    U256 x_exp, z2, rhs;
    fn_sub(x_exp, r, e);
    fp_sqr(z2, V.Z);
    fp_mul(rhs, x_exp, z2);
    uint32_t diff1 = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) diff1 |= (V.X.v[k] ^ rhs.v[k]);
    if (diff1 == 0u) { ok_out[i] = 1u; return; }
    U256 x_alt, n_u; u256_load(n_u, DC_SM2_N);
    fp_add(x_alt, x_exp, n_u);
    fp_mul(rhs, x_alt, z2);
    uint32_t diff2 = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) diff2 |= (V.X.v[k] ^ rhs.v[k]);
    ok_out[i] = (diff2 == 0u) ? 1u : 0u;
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
    Jac jPA; sm2_fixed_mul_jac(jPA, dA, tbl);
    U256 zi, z2, z3; fp_inv(zi, jPA.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
    Affine PA; fp_mul(PA.x, jPA.X, z2); fp_mul(PA.y, jPA.Y, z3);
    bool ok_pa = true;
    for (int i = 0; i < 8; ++i) if (PA.x.v[i] != exp_pax.v[i] || PA.y.v[i] != exp_pay.v[i]) ok_pa = false;
    flags[0] = ok_pa ? 1 : 0;

    // 2. Check Unknown PMul w=5 [dA]G == PA
    Affine G; u256_load(G.x, DC_SM2_GX); u256_load(G.y, DC_SM2_GY);
    Jac jPA2; sm2_unknown_mul_jac(jPA2, G, dA);
    fp_inv(zi, jPA2.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
    Affine PA2; fp_mul(PA2.x, jPA2.X, z2); fp_mul(PA2.y, jPA2.Y, z3);
    bool ok_unk = true;
    for (int i = 0; i < 8; ++i) if (PA2.x.v[i] != exp_pax.v[i] || PA2.y.v[i] != exp_pay.v[i]) ok_unk = false;
    flags[1] = ok_unk ? 1 : 0;

    // 3. Check 2-fn_mul Sign (r, s) == GM/T 0003.2 Appendix A.2
    Jac jP1; sm2_fixed_mul_jac(jP1, k, tbl);
    fp_inv(zi, jP1.Z); fp_sqr(z2, zi);
    U256 x1, r, t1, t2, s, zero = {{0,0,0,0,0,0,0,0}};
    fp_mul(x1, jP1.X, z2); fn_add(x1, x1, zero);
    fn_add(r, e, x1);
    fn_mul(t1, k, inv1d_R);
    fn_mul(t2, r, dA_inv1d_R);
    fn_sub(s, t1, t2);
    bool ok_sign = true;
    for (int i = 0; i < 8; ++i) if (r.v[i] != exp_r.v[i] || s.v[i] != exp_s.v[i]) ok_sign = false;
    flags[2] = ok_sign ? 1 : 0;

    // 4. Check Zero-Inversion Verify on (r, s, e, PA)
    U256 t; fn_add(t, r, s);
    Jac v1, v2, V;
    sm2_fixed_mul_jac(v1, s, tbl);
    sm2_unknown_mul_jac(v2, PA, t);
    sm2_add(V, v1, v2);
    U256 x_exp, rhs;
    fn_sub(x_exp, r, e);
    fp_sqr(z2, V.Z); fp_mul(rhs, x_exp, z2);
    bool ok_ver = true;
    for (int i = 0; i < 8; ++i) if (V.X.v[i] != rhs.v[i]) ok_ver = false;
    flags[3] = ok_ver ? 1 : 0;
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
    k_sm2_build_table<<<SM2_FIX_FULL_WINS + 1, 64>>>(d_tbl);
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
    k_sm2_build_table<<<SM2_FIX_FULL_WINS + 1, 64>>>(d_tbl);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    configure_l2_persisting_window(0, d_tbl, tbl_bytes);

    // Wave-aligned batch sizes on RTX 5060 Ti (36 SMs * 6 blocks/SM = 216 blocks/wave -> >99.5% SM active!)
    const int N_FAST = 36 * 64 * 3456; // 7,962,624 (K=16 -> 7,776 blocks = 36 exact full waves of 216!)
    const int N_UNK  = 36 * 64 * 576;  // 1,327,104 (K=4  -> 5,184 blocks = 24 exact full waves of 216!)
    const int N_VER  = 36 * 64 * 252;  // 580,608   (9,072 blocks = 42 exact full waves of 216!)

    U256 *d_e, *d_k, *d_inv1d_R, *d_dA_inv1d_R, *d_r, *d_s;
    Affine *d_PA, *d_out;
    uint8_t *d_ok;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_inv1d_R,    (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dA_inv1d_R, (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_s,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_PA,         (size_t)N_UNK  * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out,        (size_t)N_FAST * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,         (size_t)N_VER));

    k_sm2_fill_scalars<<<N_FAST/256, 256>>>(d_e, N_FAST, 0x11111111u);
    k_sm2_fill_scalars<<<N_FAST/256, 256>>>(d_k, N_FAST, 0x22222222u);
    k_sm2_fill_keypair<<<N_UNK/256, 256>>>(d_inv1d_R, d_dA_inv1d_R, d_PA, N_UNK);
    for (int rep = 1; rep < N_FAST / N_UNK; ++rep) {
        GUOMI_CUDA_CHECK(cudaMemcpy(d_inv1d_R + (size_t)rep * N_UNK, d_inv1d_R, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_dA_inv1d_R + (size_t)rep * N_UNK, d_dA_inv1d_R, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
    }

    k_sm2_sign<16><<<(N_VER/16)/64, 64>>>(d_r, d_s, d_e, d_k, d_inv1d_R, d_dA_inv1d_R, d_tbl, N_VER/16);
    k_sm2_verify_w5<<<N_VER/64, 64>>>(d_ok, d_r, d_s, d_e, d_PA, d_tbl, N_VER);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ok(N_VER);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, N_VER, cudaMemcpyDeviceToHost));
    int valid_cnt = 0; for (uint8_t v : h_ok) valid_cnt += (v != 0);
    printf("[SM2 Batch Check] %d / %d distinct signatures verified VALID on GPU!\n", valid_cnt, N_VER);

    // Stabilize GPU clocks before timed runs
    for (int w = 0; w < 4; ++w) k_sm2_sign<16><<<(N_FAST/16)/64, 64>>>(d_r, d_s, d_e, d_k, d_inv1d_R, d_dA_inv1d_R, d_tbl, N_FAST/16);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    auto report = [](const BenchResult& r, double gecc_ops) {
        double gain = (r.throughput_ops / gecc_ops - 1.0) * 100.0;
        printf("%-22s | N=%7zu | %7.2f ms | %12.1f op/s | gECC: %10.0f | %+6.1f%% | CV=%.3f%%\n",
               r.name.c_str(), r.batch_size, r.mean_ms, r.throughput_ops, gecc_ops, gain, r.cv_pct);
        fflush(stdout);
    };

    printf("\n=== SM2 vs CGCL-codes/gECC (ACM TACO 2025) on RTX 5060 Ti (Table=%.2f MB, w=%d) ===\n",
           tbl_bytes / 1048576.0, SM2_FIX_W);

    report(run_cuda_benchmark("SM2 Sign", N_FAST, 0, [&]() {
        k_sm2_sign<16><<<(N_FAST/16)/64, 64>>>(d_r, d_s, d_e, d_k, d_inv1d_R, d_dA_inv1d_R, d_tbl, N_FAST/16);
    }, 5, runs), 7431140.8);

    report(run_cuda_benchmark("SM2 Fixed PMul", N_FAST, 0, [&]() {
        k_sm2_fixed_pmul<16><<<(N_FAST/16)/64, 64>>>(d_out, d_k, d_tbl, N_FAST/16);
    }, 5, runs), 6144491.3);

    // Release 17 MB Persisting L2 & restore Normal L2 caching for stack-heavy w=5 Booth Verify & Unknown PMul!
    reset_l2_persisting_window(0);
    report(run_cuda_benchmark("SM2 Verify", N_VER, 0, [&]() {
        k_sm2_verify_w5<<<N_VER/64, 64>>>(d_ok, d_r, d_s, d_e, d_PA, d_tbl, N_VER);
    }, 5, runs), 2529196.0);

    report(run_cuda_benchmark("SM2 Unknown PMul", N_UNK, 0, [&]() {
        k_sm2_unknown_pmul_w5<<<(N_UNK/4)/64, 64>>>(d_out, d_PA, d_k, N_UNK/4);
    }, 5, runs), 3932694.7);

    cudaFree(d_e); cudaFree(d_k); cudaFree(d_inv1d_R); cudaFree(d_dA_inv1d_R);
    cudaFree(d_r); cudaFree(d_s); cudaFree(d_PA); cudaFree(d_out); cudaFree(d_ok);
    cudaFree(d_tbl);
}

} // namespace sm2
} // namespace guomi
