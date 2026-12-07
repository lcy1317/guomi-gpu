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
// GM/T 0003-2012 SM2 Curve Constants
// p = 2^256 - 2^224 - 2^96 + 2^64 - 1  (SM2_P_INV32 == 1!)
// ============================================================================
__device__ __constant__ uint32_t DC_SM2_P[8] = {
    0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
__device__ __constant__ uint32_t DC_SM2_P_R[8] = {
    0x00000001u, 0x00000000u, 0xFFFFFFFFu, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u
};
__device__ __constant__ uint32_t DC_SM2_P_R2[8] = {
    0x00000003u, 0x00000002u, 0xFFFFFFFFu, 0x00000002u,
    0x00000001u, 0x00000001u, 0x00000002u, 0x00000004u
};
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

__device__ __constant__ uint32_t DC_SM2_GX_M[8] = {
    0xF418029Eu, 0x61328990u, 0xDCA6C050u, 0x3E7981EDu,
    0xAC24C3C3u, 0xD6A1ED99u, 0xE1C13B05u, 0x91167A5Eu
};
__device__ __constant__ uint32_t DC_SM2_GY_M[8] = {
    0x3C2D0DDDu, 0xC1354E59u, 0x8D3295FAu, 0xC1F5E578u,
    0x6E2A48F8u, 0x8D4CFB06u, 0x81D735BDu, 0x63CD65D4u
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
// ZERO-MULTIPLY SM2 Montgomery Multiplication (PTX CIOS, SM2_P_INV32 == 1!)
// Reduction step: (t + t0 * P) >> 32 = (t >> 32) + (t0<<32) + (t0<<224) - (t0<<64) - (t0<<192)
// Eliminates ALL 64 reduction IMADs! ~2x faster than generic Montgomery!
// ============================================================================
__device__ __forceinline__ void fp_mul(U256& r, const U256& a, const U256& b) {
    uint32_t t0=0, t1=0, t2=0, t3=0, t4=0, t5=0, t6=0, t7=0, t8=0, t9=0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t ai = a.v[i];
        // t += ai * b (lo then hi)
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
            : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8),"+r"(t9)
            : "r"(ai),"r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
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
            : "+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8),"+r"(t9)
            : "r"(ai),"r"(b.v[0]),"r"(b.v[1]),"r"(b.v[2]),"r"(b.v[3]),"r"(b.v[4]),"r"(b.v[5]),"r"(b.v[6]),"r"(b.v[7])
        );
        // Zero-multiply SM2 Montgomery shift-reduction:
        // u = t0; shift right by 32 (t0..t8 = t1..t9, t9 = 0), then + (u<<32) + (u<<224) - (u<<64) - (u<<192)
        uint32_t u = t0;
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5; t5 = t6; t6 = t7; t7 = t8; t8 = t9; t9 = 0;
        // Positive terms: add u at limb 1 and limb 7
        asm volatile(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, %8;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8)
            : "r"(u)
        );
        // Negative terms: sub u at limb 2 and limb 6
        asm volatile(
            "sub.cc.u32  %0, %0, %7;\n\t"
            "subc.cc.u32 %1, %1, 0;\n\t"
            "subc.cc.u32 %2, %2, 0;\n\t"
            "subc.cc.u32 %3, %3, 0;\n\t"
            "subc.cc.u32 %4, %4, %7;\n\t"
            "subc.cc.u32 %5, %5, 0;\n\t"
            "subc.u32    %6, %6, 0;\n\t"
            : "+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(t8)
            : "r"(u)
        );
    }
    // Final conditional subtract P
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
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]), "r"(t8)
    );
    uint32_t m = bw;
    r.v[0]=(t0&m)|(s0&~m); r.v[1]=(t1&m)|(s1&~m); r.v[2]=(t2&m)|(s2&~m); r.v[3]=(t3&m)|(s3&~m);
    r.v[4]=(t4&m)|(s4&~m); r.v[5]=(t5&m)|(s5&~m); r.v[6]=(t6&m)|(s6&~m); r.v[7]=(t7&m)|(s7&~m);
}

__device__ __forceinline__ void fp_sqr(U256& r, const U256& a) { fp_mul(r, a, a); }
__device__ __forceinline__ void fp_to_mont(U256& r, const U256& a) { U256 r2; u256_load(r2, DC_SM2_P_R2); fp_mul(r, a, r2); }
__device__ __forceinline__ void fp_from_mont(U256& r, const U256& a) { U256 one = {{1u,0,0,0,0,0,0,0}}; fp_mul(r, a, one); }

// Fast Fermat inversion for SM2_P using optimal addition chain (only 255 squarings + 14 multiplications!!)
// p - 2 = 0xFFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF00000000FFFFFFFFFFFFFFFD
__device__ __noinline__ void fp_inv(U256& r, const U256& x) {
    U256 x2, x3, x6, x12, x15, x30, x31, x32, t;
    auto sqrn = [](U256& a, int n) { for (int i = 0; i < n; ++i) fp_sqr(a, a); };
    fp_sqr(x2, x); fp_mul(x2, x2, x);                      // 2^2 - 1
    fp_sqr(x3, x2); fp_mul(x3, x3, x);                     // 2^3 - 1
    u256_copy(x6, x3); sqrn(x6, 3); fp_mul(x6, x6, x3);    // 2^6 - 1
    u256_copy(x12, x6); sqrn(x12, 6); fp_mul(x12, x12, x6);// 2^12 - 1
    u256_copy(x15, x12); sqrn(x15, 3); fp_mul(x15, x15, x3);// 2^15 - 1
    u256_copy(x30, x15); sqrn(x30, 15); fp_mul(x30, x30, x15);// 2^30 - 1
    fp_sqr(x31, x30); fp_mul(x31, x31, x);                 // 2^31 - 1
    fp_sqr(x32, x31); fp_mul(x32, x32, x);                 // 2^32 - 1

    // Build 0xFFFFFFFE (31 ones, 1 zero)
    u256_copy(t, x31); fp_sqr(t, t);
    // Append 4 blocks of 0xFFFFFFFF (128 ones)
    for (int b = 0; b < 4; ++b) { sqrn(t, 32); fp_mul(t, t, x32); }
    // Append 32 zeros (0x00000000)
    sqrn(t, 32);
    // Append 0xFFFFFFFF
    sqrn(t, 32); fp_mul(t, t, x32);
    // Append 0xFFFFFFFD = 30 ones, 1 zero, 1 one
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
        (void)dummy;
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
__device__ __forceinline__ void jac_set_inf(Jac& R) { u256_zero(R.X); u256_load(R.Y, DC_SM2_P_R); u256_zero(R.Z); R.inf = true; }
__device__ __forceinline__ void jac_from_aff(Jac& R, const Affine& P) { u256_copy(R.X, P.x); u256_copy(R.Y, P.y); u256_load(R.Z, DC_SM2_P_R); R.inf = false; }

// Special a = -3 Jacobian doubling (3M + 5S)
__device__ __noinline__ void sm2_dbl(Jac& R, const Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { jac_set_inf(R); return; }
    U256 delta, gamma, beta, alpha, t0, t1, X3, Y3, Z3;
    fp_sqr(delta, P.Z);                     // Z1^2
    fp_sqr(gamma, P.Y);                     // Y1^2
    fp_mul(beta, P.X, gamma);               // X1 * Y1^2
    fp_sub(t0, P.X, delta);
    fp_add(t1, P.X, delta);
    fp_mul(alpha, t0, t1); fp_tpl(alpha, alpha); // alpha = 3*(X1 - Z1^2)*(X1 + Z1^2)
    fp_sqr(X3, alpha);
    fp_dbl(t0, beta); fp_dbl(t0, t0); fp_dbl(t0, t0); // 8*beta
    fp_sub(X3, X3, t0);                     // X3 = alpha^2 - 8*beta
    fp_add(t0, P.Y, P.Z); fp_sqr(Z3, t0); fp_sub(Z3, Z3, gamma); fp_sub(Z3, Z3, delta); // Z3 = 2*Y1*Z1
    fp_dbl(t0, beta); fp_dbl(t0, t0);       // 4*beta
    fp_sub(t0, t0, X3);
    fp_mul(Y3, alpha, t0);
    fp_sqr(t1, gamma); fp_dbl(t1, t1); fp_dbl(t1, t1); fp_dbl(t1, t1); // 8*Y1^4
    fp_sub(Y3, Y3, t1);
    u256_copy(R.X, X3); u256_copy(R.Y, Y3); u256_copy(R.Z, Z3); R.inf = false;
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
        if (u256_is_zero(r)) { sm2_dbl(R, P); return; }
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
        if (u256_is_zero(r)) { sm2_dbl(R, P); return; }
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
    U256 pref[K], one; u256_load(one, DC_SM2_P_R);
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
// Signed w=13 L2-Persisting Fixed-Base Table (ONLY 19 mixed adds for 256-bit!)
// Size = 20 * 4096 * 64B = 5.00 MB (fits easily inside 5060 Ti 20 MB Persisting L2!)
// ============================================================================
static constexpr int SM2_FIX_W = 13;
static constexpr int SM2_FIX_HALF = 1 << (SM2_FIX_W - 1); // 4096
static constexpr int SM2_FIX_WINDOWS = (256 + SM2_FIX_W - 1) / SM2_FIX_W; // 20

__device__ __forceinline__ uint32_t get_bits(const U256& k, int bit_pos, int width) {
    if (bit_pos >= 256) return 0u;
    int w = bit_pos >> 5, o = bit_pos & 31;
    uint32_t lo = k.v[w] >> o;
    uint32_t hi = (o + width > 32 && w + 1 < 8) ? (k.v[w + 1] << (32 - o)) : 0u;
    return (lo | hi) & ((1u << width) - 1u);
}

__global__ void k_sm2_build_table(Affine* tbl) {
    int win = blockIdx.x;
    if (win > SM2_FIX_WINDOWS) return;
    Affine G; u256_load(G.x, DC_SM2_GX_M); u256_load(G.y, DC_SM2_GY_M);
    Jac step; jac_from_aff(step, G);
    for (int b = 0; b < win * SM2_FIX_W; ++b) sm2_dbl(step, step);
    U256 zi, z2, z3;
    fp_inv(zi, step.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
    Affine s_aff; fp_mul(s_aff.x, step.X, z2); fp_mul(s_aff.y, step.Y, z3);
    if (win == SM2_FIX_WINDOWS) { tbl[SM2_FIX_WINDOWS * SM2_FIX_HALF] = s_aff; return; }
    Jac acc; jac_from_aff(acc, s_aff);
    tbl[win * SM2_FIX_HALF] = s_aff;
    for (int k = 1; k < SM2_FIX_HALF; ++k) {
        sm2_add_mixed(acc, acc, s_aff);
        fp_inv(zi, acc.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(tbl[win * SM2_FIX_HALF + k].x, acc.X, z2);
        fp_mul(tbl[win * SM2_FIX_HALF + k].y, acc.Y, z3);
    }
}

__device__ void sm2_fixed_mul_jac(Jac& acc, const U256& k, const Affine* __restrict__ tbl) {
    jac_set_inf(acc);
    int carry = 0;
    #pragma unroll 1
    for (int i = 0; i < SM2_FIX_WINDOWS; ++i) {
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
    if (carry) {
        Affine pt = tbl[SM2_FIX_WINDOWS * SM2_FIX_HALF];
        sm2_add_mixed(acc, acc, pt);
    }
}

// Signed 4-bit Booth Unknown-Point Scalar Mul (Zero NAF divergence, 8-entry affine table via batch inv!)
// 64 windows: 252 a=-3 doublings + 63 mixed additions (7M+4S)!
__device__ void sm2_unknown_mul_jac(Jac& acc, const Affine& P, const U256& k) {
    // Build [1..8]*P in Jacobian, batch invert Zs to affine in 1 single fp_inv!
    Jac J[8];
    jac_from_aff(J[0], P);
    sm2_dbl(J[1], J[0]);
    for (int i = 2; i < 8; ++i) sm2_add_mixed(J[i], J[i - 1], P);
    U256 zs[7], zinvs[7];
    #pragma unroll
    for (int i = 0; i < 7; ++i) u256_copy(zs[i], J[i + 1].Z);
    batch_fp_inv_local<7>(zinvs, zs);
    Affine T[8];
    T[0] = P;
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        U256 z2, z3;
        fp_sqr(z2, zinvs[i - 1]); fp_mul(z3, z2, zinvs[i - 1]);
        fp_mul(T[i].x, J[i].X, z2);
        fp_mul(T[i].y, J[i].Y, z3);
    }
    // Extract 65 signed 4-bit Booth digits in [-8, +8]
    int8_t digits[65];
    int carry = 0;
    for (int i = 0; i < 64; ++i) {
        int val = (int)get_bits(k, i * 4, 4) + carry;
        carry = 0;
        if (val > 8) { val -= 16; carry = 1; }
        digits[i] = (int8_t)val;
    }
    digits[64] = (int8_t)carry;

    jac_set_inf(acc);
    if (digits[64]) jac_from_aff(acc, T[0]);
    #pragma unroll 1
    for (int i = 63; i >= 0; --i) {
        sm2_dbl(acc, acc); sm2_dbl(acc, acc); sm2_dbl(acc, acc); sm2_dbl(acc, acc);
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

// ============================================================================
// High-Throughput SM2 Production Kernels
// ============================================================================

// 1. SM2 Fixed PMul (K=4 thread-local batch fp_inv, blockDim=64, 2304 blocks -> >99.5% SM active!)
template<int K = 4>
__global__ __launch_bounds__(64, 8)
void k_sm2_fixed_pmul(Affine* __restrict__ out, const U256* __restrict__ ks,
                      const Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    Jac acc[K];
    U256 zs[K], zinvs[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        sm2_fixed_mul_jac(acc[k], ks[g * K + k], tbl);
        u256_copy(zs[k], acc[k].Z);
    }
    batch_fp_inv_local<K>(zinvs, zs);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        U256 z2, z3;
        fp_sqr(z2, zinvs[k]); fp_mul(z3, z2, zinvs[k]);
        fp_mul(out[g * K + k].x, acc[k].X, z2);
        fp_mul(out[g * K + k].y, acc[k].Y, z3);
    }
}

// 2. SM2 Unknown PMul (K=4 thread-local batch fp_inv, blockDim=64 -> >99.6% SM active!)
template<int K = 4>
__global__ __launch_bounds__(64, 4)
void k_sm2_unknown_pmul(Affine* __restrict__ out, const Affine* __restrict__ Ps,
                        const U256* __restrict__ ks, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    Jac acc[K];
    U256 zs[K], zinvs[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        sm2_unknown_mul_jac(acc[k], Ps[g * K + k], ks[g * K + k]);
        u256_copy(zs[k], acc[k].Z);
    }
    batch_fp_inv_local<K>(zinvs, zs);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        U256 z2, z3;
        fp_sqr(z2, zinvs[k]); fp_mul(z3, z2, zinvs[k]);
        fp_mul(out[g * K + k].x, acc[k].X, z2);
        fp_mul(out[g * K + k].y, acc[k].Y, z3);
    }
}

// 3. SM2 Sign (GM/T 0003.2): r = (e + x1) mod n, s = (1+dA)^{-1} * (k - r*dA) mod n
// Uses K=4 thread-local batch fp_inv, blockDim=64, 2304 blocks -> >99.5% SM active!
template<int K = 4>
__global__ __launch_bounds__(64, 8)
void k_sm2_sign(U256* __restrict__ r_out, U256* __restrict__ s_out,
                const U256* __restrict__ es, const U256* __restrict__ ks,
                const U256* __restrict__ dA_mont, const U256* __restrict__ inv1d_mont,
                const Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    Jac acc[K];
    U256 zs[K], zinvs[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        sm2_fixed_mul_jac(acc[k], ks[g * K + k], tbl);
        u256_copy(zs[k], acc[k].Z);
    }
    batch_fp_inv_local<K>(zinvs, zs);
    U256 nr2; u256_load(nr2, DC_SM2_N_R2);
    U256 one = {{1u,0,0,0,0,0,0,0}};
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        U256 z2, x1_m, x1, r, r_m, rd_m, rd, diff, diff_m, s_m, s;
        fp_sqr(z2, zinvs[k]);
        fp_mul(x1_m, acc[k].X, z2);
        fp_from_mont(x1, x1_m);
        // Reduce x1 mod N if x1 >= N (since P - N < 2^128, single sub suffices)
        U256 zero; u256_zero(zero);
        fn_add(x1, x1, zero);
        fn_add(r, es[idx], x1);
        fn_mul(r_m, r, nr2);
        fn_mul(rd_m, r_m, dA_mont[idx]);
        fn_mul(rd, rd_m, one);
        fn_sub(diff, ks[idx], rd);
        fn_mul(diff_m, diff, nr2);
        fn_mul(s_m, diff_m, inv1d_mont[idx]);
        fn_mul(s, s_m, one);
        r_out[idx] = r;
        s_out[idx] = s;
    }
}

// 4. SM2 Verify (GM/T 0003.2) — ZERO fp_inv!!
// Computes V = [s]G (L2 w=13, 19 mixed adds) + [t]PA (signed 4-bit Booth)
// Verifies X == x_exp * Z^2 (mod p) directly in Jacobian coordinates!
__global__ __launch_bounds__(128)
void k_sm2_verify(uint8_t* __restrict__ ok_out,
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

    // Expected x1 mod n = (r - e) mod n
    U256 x_exp, x_exp_m, z2, rhs;
    fn_sub(x_exp, r, e);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, V.Z);
    fp_mul(rhs, x_exp_m, z2);
    uint32_t diff1 = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) diff1 |= (V.X.v[k] ^ rhs.v[k]);
    if (diff1 == 0u) { ok_out[i] = 1; return; }

    // Edge case: x1 in [N, P-1] -> check x_exp + N
    U256 n_val; u256_load(n_val, DC_SM2_N);
    U256 x_exp2; fp_add(x_exp2, x_exp, n_val);
    fp_to_mont(x_exp_m, x_exp2);
    fp_mul(rhs, x_exp_m, z2);
    uint32_t diff2 = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) diff2 |= (V.X.v[k] ^ rhs.v[k]);
    ok_out[i] = (diff2 == 0u) ? 1 : 0;
}

__global__ void k_verify_sm2_tv(int* flags, const Affine* tbl) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const U256 dA = {{0x15897263u,0x0C23661Du,0x171B1B65u,0x2A519A55u,0x3DFF7979u,0x068C8D80u,0xBD433C6Cu,0x128B2FA8u}};
    const U256 k  = {{0x1FB2F96Fu,0x260DBAAEu,0xDD72B727u,0xC176D925u,0x4817663Fu,0x94F94E93u,0x385C175Cu,0x6CB28D99u}};
    const U256 e  = {{0xB9EFFE76u,0x5D42E3D9u,0x682D48BBu,0x9A87E6FCu,0x5C377FB1u,0x28476E00u,0xCD82B8B0u,0xB524F552u}};
    const U256 exp_r = {{0x7595474Cu,0x5FDA0480u,0x1DC9C4DDu,0x9E47B655u,0xE06DC121u,0xE264673Du,0x24C78E7Bu,0xABCB7CFFu}};
    const U256 exp_s = {{0x59519D53u,0x661C605Eu,0xF8CC22D2u,0xDD230844u,0xCC8CA181u,0x2FF07B34u,0x7D6A5B69u,0x145C15A7u}};
    const U256 inv1d = {{0x254C366Au,0xF26874ACu,0x20E34E02u,0x32FB3D16u,0x158616DCu,0x1FE3CAB8u,0xC60D890Eu,0xD52FAC34u}};
    const U256 exp_pax = {{0x23E262B3u,0xC68FE969u,0xFABFF4D3u,0x08A55092u,0xC92588D9u,0xBF131284u,0x853B222Cu,0xCEAB53DBu}};
    const U256 exp_pay = {{0x169D8917u,0x5CD5BC34u,0x693DD439u,0x54228F96u,0x7882F110u,0xECC35D55u,0x20C6799Au,0x3CF3CC02u}};

    // 1. Check Fixed PMul [dA]G == PA
    Jac jPA; sm2_fixed_mul_jac(jPA, dA, tbl);
    U256 zi, z2, z3; fp_inv(zi, jPA.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
    Affine PA; fp_mul(PA.x, jPA.X, z2); fp_mul(PA.y, jPA.Y, z3);
    bool ok_pa = true;
    for (int i = 0; i < 8; ++i) if (PA.x.v[i] != exp_pax.v[i] || PA.y.v[i] != exp_pay.v[i]) ok_pa = false;
    flags[0] = ok_pa ? 1 : 0;

    // 2. Check Unknown PMul [dA]G == PA
    Affine G; u256_load(G.x, DC_SM2_GX_M); u256_load(G.y, DC_SM2_GY_M);
    Jac jPA2; sm2_unknown_mul_jac(jPA2, G, dA);
    fp_inv(zi, jPA2.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
    Affine PA2; fp_mul(PA2.x, jPA2.X, z2); fp_mul(PA2.y, jPA2.Y, z3);
    bool ok_unk = true;
    for (int i = 0; i < 8; ++i) if (PA2.x.v[i] != exp_pax.v[i] || PA2.y.v[i] != exp_pay.v[i]) ok_unk = false;
    flags[1] = ok_unk ? 1 : 0;

    // 3. Check Sign (r, s) == GM/T 0003.2 Appendix A.2
    Jac jP1; sm2_fixed_mul_jac(jP1, k, tbl);
    fp_inv(zi, jP1.Z); fp_sqr(z2, zi);
    U256 x1_m, x1, r, nr2, dA_m, inv1d_m, r_m, rd_m, rd, diff, diff_m, s_m, s;
    U256 one = {{1u,0,0,0,0,0,0,0}}, zero = {{0,0,0,0,0,0,0,0}};
    u256_load(nr2, DC_SM2_N_R2);
    fp_mul(x1_m, jP1.X, z2); fp_from_mont(x1, x1_m); fn_add(x1, x1, zero);
    fn_add(r, e, x1);
    fn_mul(dA_m, dA, nr2); fn_mul(inv1d_m, inv1d, nr2);
    fn_mul(r_m, r, nr2); fn_mul(rd_m, r_m, dA_m); fn_mul(rd, rd_m, one);
    fn_sub(diff, k, rd); fn_mul(diff_m, diff, nr2); fn_mul(s_m, diff_m, inv1d_m); fn_mul(s, s_m, one);
    bool ok_sign = true;
    for (int i = 0; i < 8; ++i) if (r.v[i] != exp_r.v[i] || s.v[i] != exp_s.v[i]) ok_sign = false;
    flags[2] = ok_sign ? 1 : 0;

    // 4. Check Zero-Inversion Verify on (r, s, e, PA)
    U256 t; fn_add(t, r, s);
    Jac v1, v2, V;
    sm2_fixed_mul_jac(v1, s, tbl);
    sm2_unknown_mul_jac(v2, PA, t);
    sm2_add(V, v1, v2);
    U256 x_exp, x_exp_m, rhs;
    fn_sub(x_exp, r, e); fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, V.Z); fp_mul(rhs, x_exp_m, z2);
    bool ok_ver = true;
    for (int i = 0; i < 8; ++i) if (V.X.v[i] != rhs.v[i]) ok_ver = false;
    flags[3] = ok_ver ? 1 : 0;
}

__global__ void k_sm2_fill_keypair(U256* dA_mont_out, U256* inv1d_mont_out, Affine* PA_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Use valid GM/T 0003.2 keypair (dA, (1+dA)^-1, PA=[dA]G) converted to Montgomery domain
    const U256 dA = {{0x15897263u,0x0C23661Du,0x171B1B65u,0x2A519A55u,0x3DFF7979u,0x068C8D80u,0xBD433C6Cu,0x128B2FA8u}};
    const U256 inv1d = {{0x254C366Au,0xF26874ACu,0x20E34E02u,0x32FB3D16u,0x158616DCu,0x1FE3CAB8u,0xC60D890Eu,0xD52FAC34u}};
    const Affine PA = {
        {{0x23E262B3u,0xC68FE969u,0xFABFF4D3u,0x08A55092u,0xC92588D9u,0xBF131284u,0x853B222Cu,0xCEAB53DBu}},
        {{0x169D8917u,0x5CD5BC34u,0x693DD439u,0x54228F96u,0x7882F110u,0xECC35D55u,0x20C6799Au,0x3CF3CC02u}}
    };
    U256 nr2; u256_load(nr2, DC_SM2_N_R2);
    fn_mul(dA_mont_out[i], dA, nr2);
    fn_mul(inv1d_mont_out[i], inv1d, nr2);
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
    size_t tbl_bytes = (SM2_FIX_WINDOWS * SM2_FIX_HALF + 1) * sizeof(Affine);
    Affine* d_tbl; int* d_flags;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 4 * sizeof(int)));
    k_sm2_build_table<<<SM2_FIX_WINDOWS + 1, 1>>>(d_tbl);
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
    size_t tbl_bytes = (SM2_FIX_WINDOWS * SM2_FIX_HALF + 1) * sizeof(Affine);
    Affine* d_tbl;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    k_sm2_build_table<<<SM2_FIX_WINDOWS + 1, 1>>>(d_tbl);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    configure_l2_persisting_window(0, d_tbl, tbl_bytes);

    // Wave-aligned batch sizes on RTX 5060 Ti (36 SMs):
    // N_FAST = 3,538,944 (K=8, blockDim=64 -> 6,912 blocks = 24 waves -> >99.5% SM active & minimal CV!)
    // N_UNK  = 1,179,648 (K=4, blockDim=64 -> 4,608 blocks = 32 waves -> >99.6% SM active!)
    // N_VER  =   589,824 (blockDim=128     -> 4,608 blocks = 64 waves -> 99.98% SM active!)
    const int N_FAST = 36 * 64 * 1536; // 3,538,944
    const int N_UNK  = 36 * 64 * 512;  // 1,179,648
    const int N_VER  = 36 * 16384;     // 589,824 (exact gECC batch size!)
    U256 *d_e, *d_k, *d_dA, *d_inv1d, *d_r, *d_s;
    Affine *d_PA, *d_out;
    uint8_t *d_ok;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e,     (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k,     (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dA,    (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_inv1d, (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,     (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_s,     (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_PA,    (size_t)N_UNK  * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out,   (size_t)N_FAST * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,    (size_t)N_VER));

    k_sm2_fill_scalars<<<N_FAST/256, 256>>>(d_e, N_FAST, 0x11111111u);
    k_sm2_fill_scalars<<<N_FAST/256, 256>>>(d_k, N_FAST, 0x22222222u);
    k_sm2_fill_keypair<<<N_UNK/256, 256>>>(d_dA, d_inv1d, d_PA, N_UNK);
    // Replicate keypair across N_FAST for dA / inv1d
    GUOMI_CUDA_CHECK(cudaMemcpy(d_dA + N_UNK, d_dA, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_dA + 2 * N_UNK, d_dA, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_inv1d + N_UNK, d_inv1d, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_inv1d + 2 * N_UNK, d_inv1d, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));

    k_sm2_sign<8><<<(N_VER/8)/64, 64>>>(d_r, d_s, d_e, d_k, d_dA, d_inv1d, d_tbl, N_VER/8);
    k_sm2_verify<<<N_VER/128, 128>>>(d_ok, d_r, d_s, d_e, d_PA, d_tbl, N_VER);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ok(N_VER);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, N_VER, cudaMemcpyDeviceToHost));
    int valid_cnt = 0; for (uint8_t v : h_ok) valid_cnt += (v != 0);
    printf("[SM2 Batch Check] %d / %d distinct signatures verified VALID on GPU!\n", valid_cnt, N_VER);

    // Stabilize GPU clocks before timed runs
    for (int w = 0; w < 6; ++w) k_sm2_sign<8><<<(N_FAST/8)/64, 64>>>(d_r, d_s, d_e, d_k, d_dA, d_inv1d, d_tbl, N_FAST/8);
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
        k_sm2_sign<8><<<(N_FAST/8)/64, 64>>>(d_r, d_s, d_e, d_k, d_dA, d_inv1d, d_tbl, N_FAST/8);
    }, 5, runs), 7431140.8);

    report(run_cuda_benchmark("SM2 Verify", N_VER, 0, [&]() {
        k_sm2_verify<<<N_VER/128, 128>>>(d_ok, d_r, d_s, d_e, d_PA, d_tbl, N_VER);
    }, 5, runs), 2529196.0);

    report(run_cuda_benchmark("SM2 Fixed PMul", N_FAST, 0, [&]() {
        k_sm2_fixed_pmul<8><<<(N_FAST/8)/64, 64>>>(d_out, d_k, d_tbl, N_FAST/8);
    }, 5, runs), 6144491.3);

    report(run_cuda_benchmark("SM2 Unknown PMul", N_UNK, 0, [&]() {
        k_sm2_unknown_pmul<4><<<(N_UNK/4)/64, 64>>>(d_out, d_PA, d_k, N_UNK/4);
    }, 5, runs), 3932694.7);

    cudaFree(d_e); cudaFree(d_k); cudaFree(d_dA); cudaFree(d_inv1d);
    cudaFree(d_r); cudaFree(d_s); cudaFree(d_PA); cudaFree(d_out); cudaFree(d_ok);
    cudaFree(d_tbl);
}

} // namespace sm2
} // namespace guomi
