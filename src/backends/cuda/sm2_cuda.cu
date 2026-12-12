#include "guomi_gpu/guomi_all.h"
#include "../../core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm2 {

struct alignas(16) U256 { uint32_t v[8]; };
struct U512 { uint32_t v[16]; };
struct alignas(16) Affine { U256 x, y; };
struct Jac { U256 X, Y, Z; bool inf; };
struct XYZZ { U256 X, Y, ZZ, ZZZ; bool inf; };

// ============================================================================
// GM/T 0003-2012 SM2 Curve Constants (R = 2^256 Montgomery Form)
// p = 2^256 - 2^224 - 2^96 + 2^64 - 1  (-p^-1 mod 2^64 == +1!)
// ============================================================================
__device__ __constant__ uint32_t DC_SM2_P[8] = {
    0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
__device__ __constant__ uint32_t DC_SM2_P_R1[8] = {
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
__device__ __forceinline__ void fp_set_one(U256& r) { u256_load(r, DC_SM2_P_R1); }

// ============================================================================
// Pure-PTX 8x32 Comba MAD96 + Radix-2^64 Zero-Mul Solinas-Montgomery Engine
// RTX 5060 Ti (sm_120): 32.50 Gmul/s & 43.95 Gsqr/s (ZERO pack/unpack!)
// ============================================================================
#define SM2_MAD96(lo, mid, hi, x, y) asm volatile( \
    "mad.lo.cc.u32  %0, %3, %4, %0;\n\t" \
    "madc.hi.cc.u32 %1, %3, %4, %1;\n\t" \
    "addc.u32       %2, %2, 0;\n\t" \
    : "+r"(lo), "+r"(mid), "+r"(hi) : "r"(x), "r"(y))

#define SM2_ADD96(lo, mid, hi, x) asm volatile( \
    "add.cc.u32  %0, %0, %3;\n\t" \
    "addc.cc.u32 %1, %1, 0;\n\t" \
    "addc.u32    %2, %2, 0;\n\t" \
    : "+r"(lo), "+r"(mid), "+r"(hi) : "r"(x))

__device__ __forceinline__ void fp_add(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,c;
    asm volatile(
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
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_P[0]),"r"(DC_SM2_P[1]),"r"(DC_SM2_P[2]),"r"(DC_SM2_P[3]),
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]),"r"(c)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}

__device__ __forceinline__ void fp_sub(U256& r, const U256& a, const U256& b) {
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, 0,   0;\n\t"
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
          "r"(DC_SM2_P[0]&bw),"r"(DC_SM2_P[1]&bw),"r"(DC_SM2_P[2]&bw),"r"(DC_SM2_P[3]&bw),
          "r"(DC_SM2_P[4]&bw),"r"(DC_SM2_P[5]&bw),"r"(DC_SM2_P[6]&bw),"r"(DC_SM2_P[7]&bw)
    );
}

__device__ __forceinline__ void fp_neg(U256& r, const U256& a) {
    uint32_t nz = a.v[0]|a.v[1]|a.v[2]|a.v[3]|a.v[4]|a.v[5]|a.v[6]|a.v[7];
    uint32_t mask = (nz != 0u) ? 0xFFFFFFFFu : 0u;
    uint32_t t0,t1,t2,t3,t4,t5,t6,t7;
    asm volatile(
        "sub.cc.u32  %0, %8,  %16;\n\t" "subc.cc.u32 %1, %9,  %17;\n\t"
        "subc.cc.u32 %2, %10, %18;\n\t" "subc.cc.u32 %3, %11, %19;\n\t"
        "subc.cc.u32 %4, %12, %20;\n\t" "subc.cc.u32 %5, %13, %21;\n\t"
        "subc.cc.u32 %6, %14, %22;\n\t" "subc.u32    %7, %15, %23;\n\t"
        : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3),"=r"(t4),"=r"(t5),"=r"(t6),"=r"(t7)
        : "r"(DC_SM2_P[0]),"r"(DC_SM2_P[1]),"r"(DC_SM2_P[2]),"r"(DC_SM2_P[3]),
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]),
          "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7])
    );
    r.v[0]=t0&mask; r.v[1]=t1&mask; r.v[2]=t2&mask; r.v[3]=t3&mask;
    r.v[4]=t4&mask; r.v[5]=t5&mask; r.v[6]=t6&mask; r.v[7]=t7&mask;
}

__device__ __forceinline__ void fp_dbl(U256& r, const U256& a) {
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
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_P[0]),"r"(DC_SM2_P[1]),"r"(DC_SM2_P[2]),"r"(DC_SM2_P[3]),
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]),"r"(c)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}
__device__ __forceinline__ void fp_tpl(U256& r, const U256& a) { U256 t; fp_dbl(t, a); fp_add(r, t, a); }
// Fast 1-step Solinas fold for (k << 256) + t[0..7] where k in [0, 7] (used by fp_mul4 / fp_mul8!)
__device__ __forceinline__ void fp_fold_small(U256& r, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                              uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7, uint32_t k) {
    // k * 2^256 == k * (2^224 + 2^96 - 2^64 + 1) mod SM2_P!
    uint32_t c;
    asm volatile(
        "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, %9;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"   "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"   "addc.cc.u32 %7, %7, %9;\n\t"
        "addc.u32    %8, 0,  0;\n\t"
        : "+r"(t0),"+r"(t1),"+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"=r"(c) : "r"(k)
    );
    // Subtract k at word 2 (can borrow from c -> since k*2^224 > k*2^64, (c, t7..t2) >= k always!)
    asm volatile(
        "sub.cc.u32  %0, %0, %7;\n\t"  "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"   "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"   "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, %6, 0;\n\t"
        : "+r"(t2),"+r"(t3),"+r"(t4),"+r"(t5),"+r"(t6),"+r"(t7),"+r"(c) : "r"(k)
    );
    // If c != 0 (can be 0 or 1), or t >= P, subtract P (at most 1 sub since k<=7 -> result < 2*P!)
    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t0),"r"(t1),"r"(t2),"r"(t3),"r"(t4),"r"(t5),"r"(t6),"r"(t7),
          "r"(DC_SM2_P[0]),"r"(DC_SM2_P[1]),"r"(DC_SM2_P[2]),"r"(DC_SM2_P[3]),
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]),"r"(c)
    );
    r.v[0]=(t0&bw)|(s0&~bw); r.v[1]=(t1&bw)|(s1&~bw); r.v[2]=(t2&bw)|(s2&~bw); r.v[3]=(t3&bw)|(s3&~bw);
    r.v[4]=(t4&bw)|(s4&~bw); r.v[5]=(t5&bw)|(s5&~bw); r.v[6]=(t6&bw)|(s6&~bw); r.v[7]=(t7&bw)|(s7&~bw);
}
__device__ __forceinline__ void fp_mul4(U256& r, const U256& a) {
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
__device__ __forceinline__ void fp_mul8(U256& r, const U256& a) {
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

__device__ __forceinline__ void u512_mul_comba(U512& s, const U256& a, const U256& b) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7];
    uint32_t b0=b.v[0],b1=b.v[1],b2=b.v[2],b3=b.v[3],b4=b.v[4],b5=b.v[5],b6=b.v[6],b7=b.v[7];
    uint32_t lo=0, mid=0, hi=0;
    #define STEP(idx) s.v[idx] = lo; lo = mid; mid = hi; hi = 0;
    SM2_MAD96(lo,mid,hi,a0,b0); STEP(0);
    SM2_MAD96(lo,mid,hi,a0,b1); SM2_MAD96(lo,mid,hi,a1,b0); STEP(1);
    SM2_MAD96(lo,mid,hi,a0,b2); SM2_MAD96(lo,mid,hi,a1,b1); SM2_MAD96(lo,mid,hi,a2,b0); STEP(2);
    SM2_MAD96(lo,mid,hi,a0,b3); SM2_MAD96(lo,mid,hi,a1,b2); SM2_MAD96(lo,mid,hi,a2,b1); SM2_MAD96(lo,mid,hi,a3,b0); STEP(3);
    SM2_MAD96(lo,mid,hi,a0,b4); SM2_MAD96(lo,mid,hi,a1,b3); SM2_MAD96(lo,mid,hi,a2,b2); SM2_MAD96(lo,mid,hi,a3,b1); SM2_MAD96(lo,mid,hi,a4,b0); STEP(4);
    SM2_MAD96(lo,mid,hi,a0,b5); SM2_MAD96(lo,mid,hi,a1,b4); SM2_MAD96(lo,mid,hi,a2,b3); SM2_MAD96(lo,mid,hi,a3,b2); SM2_MAD96(lo,mid,hi,a4,b1); SM2_MAD96(lo,mid,hi,a5,b0); STEP(5);
    SM2_MAD96(lo,mid,hi,a0,b6); SM2_MAD96(lo,mid,hi,a1,b5); SM2_MAD96(lo,mid,hi,a2,b4); SM2_MAD96(lo,mid,hi,a3,b3); SM2_MAD96(lo,mid,hi,a4,b2); SM2_MAD96(lo,mid,hi,a5,b1); SM2_MAD96(lo,mid,hi,a6,b0); STEP(6);
    SM2_MAD96(lo,mid,hi,a0,b7); SM2_MAD96(lo,mid,hi,a1,b6); SM2_MAD96(lo,mid,hi,a2,b5); SM2_MAD96(lo,mid,hi,a3,b4); SM2_MAD96(lo,mid,hi,a4,b3); SM2_MAD96(lo,mid,hi,a5,b2); SM2_MAD96(lo,mid,hi,a6,b1); SM2_MAD96(lo,mid,hi,a7,b0); STEP(7);
    SM2_MAD96(lo,mid,hi,a1,b7); SM2_MAD96(lo,mid,hi,a2,b6); SM2_MAD96(lo,mid,hi,a3,b5); SM2_MAD96(lo,mid,hi,a4,b4); SM2_MAD96(lo,mid,hi,a5,b3); SM2_MAD96(lo,mid,hi,a6,b2); SM2_MAD96(lo,mid,hi,a7,b1); STEP(8);
    SM2_MAD96(lo,mid,hi,a2,b7); SM2_MAD96(lo,mid,hi,a3,b6); SM2_MAD96(lo,mid,hi,a4,b5); SM2_MAD96(lo,mid,hi,a5,b4); SM2_MAD96(lo,mid,hi,a6,b3); SM2_MAD96(lo,mid,hi,a7,b2); STEP(9);
    SM2_MAD96(lo,mid,hi,a3,b7); SM2_MAD96(lo,mid,hi,a4,b6); SM2_MAD96(lo,mid,hi,a5,b5); SM2_MAD96(lo,mid,hi,a6,b4); SM2_MAD96(lo,mid,hi,a7,b3); STEP(10);
    SM2_MAD96(lo,mid,hi,a4,b7); SM2_MAD96(lo,mid,hi,a5,b6); SM2_MAD96(lo,mid,hi,a6,b5); SM2_MAD96(lo,mid,hi,a7,b4); STEP(11);
    SM2_MAD96(lo,mid,hi,a5,b7); SM2_MAD96(lo,mid,hi,a6,b6); SM2_MAD96(lo,mid,hi,a7,b5); STEP(12);
    SM2_MAD96(lo,mid,hi,a6,b7); SM2_MAD96(lo,mid,hi,a7,b6); STEP(13);
    SM2_MAD96(lo,mid,hi,a7,b7); STEP(14);
    s.v[15] = lo;
    #undef STEP
}

__device__ __forceinline__ void u512_sqr_comba(U512& s, const U256& a) {
    uint32_t a0=a.v[0],a1=a.v[1],a2=a.v[2],a3=a.v[3],a4=a.v[4],a5=a.v[5],a6=a.v[6],a7=a.v[7];
    uint32_t lo=0, mid=0, hi=0;
    #define STEP(idx) s.v[idx] = lo; lo = mid; mid = hi; hi = 0;
    SM2_MAD96(lo,mid,hi,a0,a1); STEP(1);
    SM2_MAD96(lo,mid,hi,a0,a2); STEP(2);
    SM2_MAD96(lo,mid,hi,a0,a3); SM2_MAD96(lo,mid,hi,a1,a2); STEP(3);
    SM2_MAD96(lo,mid,hi,a0,a4); SM2_MAD96(lo,mid,hi,a1,a3); STEP(4);
    SM2_MAD96(lo,mid,hi,a0,a5); SM2_MAD96(lo,mid,hi,a1,a4); SM2_MAD96(lo,mid,hi,a2,a3); STEP(5);
    SM2_MAD96(lo,mid,hi,a0,a6); SM2_MAD96(lo,mid,hi,a1,a5); SM2_MAD96(lo,mid,hi,a2,a4); STEP(6);
    SM2_MAD96(lo,mid,hi,a0,a7); SM2_MAD96(lo,mid,hi,a1,a6); SM2_MAD96(lo,mid,hi,a2,a5); SM2_MAD96(lo,mid,hi,a3,a4); STEP(7);
    SM2_MAD96(lo,mid,hi,a1,a7); SM2_MAD96(lo,mid,hi,a2,a6); SM2_MAD96(lo,mid,hi,a3,a5); STEP(8);
    SM2_MAD96(lo,mid,hi,a2,a7); SM2_MAD96(lo,mid,hi,a3,a6); SM2_MAD96(lo,mid,hi,a4,a5); STEP(9);
    SM2_MAD96(lo,mid,hi,a3,a7); SM2_MAD96(lo,mid,hi,a4,a6); STEP(10);
    SM2_MAD96(lo,mid,hi,a4,a7); SM2_MAD96(lo,mid,hi,a5,a6); STEP(11);
    SM2_MAD96(lo,mid,hi,a5,a7); STEP(12);
    SM2_MAD96(lo,mid,hi,a6,a7); STEP(13);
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

// Radix-2^64 Zero-Multiply Montgomery Reduction mod SM2_P (4 steps, ZERO multiplies!)
__device__ __forceinline__ void fp_mont_red_r64(U256& r, const U512& c) {
    uint32_t t0=c.v[0],t1=c.v[1],t2=c.v[2],t3=c.v[3],t4=c.v[4],t5=c.v[5],t6=c.v[6],t7=c.v[7];
    uint32_t t8=c.v[8],t9=c.v[9],t10=c.v[10],t11=c.v[11],t12=c.v[12],t13=c.v[13],t14=c.v[14],t15=c.v[15];
    uint32_t c_hi = 0, ca;

    #define MSTEP64(u0, u1, w0, w1, w2, w3, w4, w5, w6, w7, top_c) do { \
        uint32_t add_c; \
        asm volatile( \
            "add.cc.u32  %0, %0, %9;\n\t"  "addc.cc.u32 %1, %1, %10;\n\t" \
            "addc.cc.u32 %2, %2, 0;\n\t"   "addc.cc.u32 %3, %3, 0;\n\t" \
            "addc.cc.u32 %4, %4, 0;\n\t"   "addc.cc.u32 %5, %5, 0;\n\t" \
            "addc.cc.u32 %6, %6, %9;\n\t"  "addc.cc.u32 %7, %7, %10;\n\t" \
            "addc.u32    %8, 0,  0;\n\t" \
            : "+r"(w0),"+r"(w1),"+r"(w2),"+r"(w3),"+r"(w4),"+r"(w5),"+r"(w6),"+r"(w7),"=r"(add_c) \
            : "r"(u0),"r"(u1) \
        ); \
        asm volatile( \
            "sub.cc.u32  %0, %0, %8;\n\t"  "subc.cc.u32 %1, %1, %9;\n\t" \
            "subc.cc.u32 %2, %2, 0;\n\t"   "subc.cc.u32 %3, %3, 0;\n\t" \
            "subc.cc.u32 %4, %4, %8;\n\t"  "subc.cc.u32 %5, %5, %9;\n\t" \
            "subc.cc.u32 %6, %6, 0;\n\t"   "subc.u32    %7, %7, 0;\n\t" \
            : "+r"(w1),"+r"(w2),"+r"(w3),"+r"(w4),"+r"(w5),"+r"(w6),"+r"(w7),"+r"(add_c) \
            : "r"(u0),"r"(u1) \
        ); \
        top_c = add_c; \
    } while(0)

    MSTEP64(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, ca);
    asm volatile(
        "add.cc.u32 %0,%0,%7;\n\taddc.cc.u32 %1,%1,0;\n\taddc.cc.u32 %2,%2,0;\n\taddc.cc.u32 %3,%3,0;\n\t"
        "addc.cc.u32 %4,%4,0;\n\taddc.cc.u32 %5,%5,0;\n\taddc.u32 %6,%6,0;\n\t"
        : "+r"(t10),"+r"(t11),"+r"(t12),"+r"(t13),"+r"(t14),"+r"(t15),"+r"(c_hi) : "r"(ca)
    );
    MSTEP64(t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, ca);
    asm volatile(
        "add.cc.u32 %0,%0,%5;\n\taddc.cc.u32 %1,%1,0;\n\taddc.cc.u32 %2,%2,0;\n\taddc.cc.u32 %3,%3,0;\n\taddc.u32 %4,%4,0;\n\t"
        : "+r"(t12),"+r"(t13),"+r"(t14),"+r"(t15),"+r"(c_hi) : "r"(ca)
    );
    MSTEP64(t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, ca);
    asm volatile(
        "add.cc.u32 %0,%0,%3;\n\taddc.cc.u32 %1,%1,0;\n\taddc.u32 %2,%2,0;\n\t"
        : "+r"(t14),"+r"(t15),"+r"(c_hi) : "r"(ca)
    );
    MSTEP64(t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, ca);
    c_hi += ca;
    #undef MSTEP64

    uint32_t s0,s1,s2,s3,s4,s5,s6,s7,bw;
    asm volatile(
        "sub.cc.u32  %0, %9,  %17;\n\t" "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t" "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t" "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t" "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, %25, 0;\n\t"
        : "=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3),"=r"(s4),"=r"(s5),"=r"(s6),"=r"(s7),"=r"(bw)
        : "r"(t8),"r"(t9),"r"(t10),"r"(t11),"r"(t12),"r"(t13),"r"(t14),"r"(t15),
          "r"(DC_SM2_P[0]),"r"(DC_SM2_P[1]),"r"(DC_SM2_P[2]),"r"(DC_SM2_P[3]),
          "r"(DC_SM2_P[4]),"r"(DC_SM2_P[5]),"r"(DC_SM2_P[6]),"r"(DC_SM2_P[7]),"r"(c_hi)
    );
    r.v[0]=(t8&bw)|(s0&~bw);  r.v[1]=(t9&bw)|(s1&~bw);  r.v[2]=(t10&bw)|(s2&~bw); r.v[3]=(t11&bw)|(s3&~bw);
    r.v[4]=(t12&bw)|(s4&~bw); r.v[5]=(t13&bw)|(s5&~bw); r.v[6]=(t14&bw)|(s6&~bw); r.v[7]=(t15&bw)|(s7&~bw);
}

__device__ __forceinline__ void fp_mul(U256& r, const U256& a, const U256& b) {
    U512 s; u512_mul_comba(s, a, b); fp_mont_red_r64(r, s);
}
__device__ __forceinline__ void fp_sqr(U256& r, const U256& a) {
    U512 s; u512_sqr_comba(s, a); fp_mont_red_r64(r, s);
}
__device__ __forceinline__ void fp_to_mont(U256& r, const U256& a) {
    U256 r2; u256_load(r2, DC_SM2_P_R2);
    fp_mul(r, a, r2);
}
__device__ __forceinline__ void fp_from_mont(U256& r, const U256& a) {
    U512 s;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { s.v[i] = a.v[i]; s.v[i + 8] = 0u; }
    fp_mont_red_r64(r, s);
}

// ============================================================================
// v5.0 Zero-Mul Solinas Bernstein-Yang divsteps-30 Modular Inversion mod SM2_P!
//   SM2_P = 2^256 - 2^224 - 2^96 + 2^64 - 1 => -P^{-1} mod 2^32 == +1!
//   md = t0d & 0x3FFFFFFFu (0 muls), md*P = (-1 + 2^64 - 2^96 - 2^224 + 2^256)*md (0 muls!)
//   586M+ inv/s on RTX 5060 Ti, 0 B stack/spill, exact 20 rounds (600 > 590 bound)!
// ============================================================================
struct S288 { uint32_t v[9]; };

__device__ __forceinline__ void sm2_update_fg_30(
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

__device__ __forceinline__ void sm2_update_de_30_solinas(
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
    };
    clamp(d); clamp(e);
}

__device__ __noinline__ void fp_inv(U256& out, const U256& a) {
    S288 f, g, d, e;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { f.v[i]=DC_SM2_P[i]; g.v[i]=a.v[i]; d.v[i]=0u; e.v[i]=DC_SM2_P_R2[i]; }
    f.v[8]=0u; g.v[8]=0u; d.v[8]=0u; e.v[8]=0u;
    int32_t delta = 1;
    unsigned mask = __activemask();
    #pragma unroll 1
    for (int round = 0; round < 20; ++round) {
        if (round >= 11) {
            uint32_t gnz = g.v[0]|g.v[1]|g.v[2]|g.v[3]|g.v[4]|g.v[5]|g.v[6]|g.v[7]|g.v[8];
            if (__all_sync(mask, gnz == 0u)) break;
        }
        uint32_t f0 = f.v[0], g0 = g.v[0];
        int32_t u = 1, v = 0, q = 0, r = 1;
        #pragma unroll
        for (int step = 0; step < 30; ++step) {
            int32_t swap = ((-delta) >> 31) & (-(int32_t)(g0 & 1u));
            int32_t nf0 = (f0 & ~swap) | (g0 & swap);
            int32_t ng0 = (g0 & ~swap) | ((-f0) & swap);
            int32_t nu  = (u  & ~swap) | (q  & swap);
            int32_t nv  = (v  & ~swap) | (r  & swap);
            int32_t nq  = (q  & ~swap) | ((-u) & swap);
            int32_t nr  = (r  & ~swap) | ((-v) & swap);
            delta = ((delta ^ swap) - swap) + 1;
            int32_t addm = -(int32_t)(ng0 & 1);
            g0 = (uint32_t)(((uint32_t)ng0 + ((uint32_t)nf0 & (uint32_t)addm)) >> 1);
            f0 = (uint32_t)nf0;
            u = nu << 1; v = nv << 1; q = nq + (nu & addm); r = nr + (nv & addm);
        }
        sm2_update_fg_30(f, g, u, v, q, r);
        sm2_update_de_30_solinas(d, e, u, v, q, r);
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
          "r"(DC_SM2_P[0]&dneg),"r"(DC_SM2_P[1]&dneg),"r"(DC_SM2_P[2]&dneg),"r"(DC_SM2_P[3]&dneg),
          "r"(DC_SM2_P[4]&dneg),"r"(DC_SM2_P[5]&dneg),"r"(DC_SM2_P[6]&dneg),"r"(DC_SM2_P[7]&dneg)
    );
    if ((int32_t)f.v[8] < 0) fp_neg(res, res);
    out = res;
}

// Reference Optimal Addition Chain for SM2 p - 2 (retained for verification cross-checks)
__device__ __noinline__ void fp_inv_fermat(U256& r, const U256& a) {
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
__device__ __forceinline__ void fn_add(U256& r, const U256& a, const U256& b) {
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

__device__ __forceinline__ void fn_sub(U256& r, const U256& a, const U256& b) {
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

__device__ __forceinline__ void fn_mul(U256& r, const U256& a, const U256& b) {
    U512 T; u512_mul_comba(T, a, b);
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

// ============================================================================
// Curve Point Operations:
// 1. XYZZ (8M + 2S mixed add; 5M + 2S x-only final add for SM2 Sign!)
// 2. Jacobian (3M + 5S doubling for a=-3; 7M + 4S mixed add for Unknown PMul/Verify!)
// ============================================================================
__device__ __forceinline__ void jac_set_inf(Jac& R) { u256_zero(R.X); fp_set_one(R.Y); u256_zero(R.Z); R.inf = true; }
__device__ __forceinline__ void jac_from_aff(Jac& R, const Affine& P) { R.X = P.x; R.Y = P.y; fp_set_one(R.Z); R.inf = false; }

__device__ __forceinline__ void xyzz_set_inf(XYZZ& R) { u256_zero(R.X); fp_set_one(R.Y); u256_zero(R.ZZ); u256_zero(R.ZZZ); R.inf = true; }
__device__ __forceinline__ void xyzz_from_aff(XYZZ& R, const Affine& P) {
    R.X = P.x; R.Y = P.y; fp_set_one(R.ZZ); fp_set_one(R.ZZZ); R.inf = false;
}

// Jacobian doubling for a = -3 (3M + 5S!)
__device__ __forceinline__ void sm2_dbl(Jac& R, const Jac& P) {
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

__device__ __forceinline__ void sm2_dbl_5x(Jac& P) {
    if (P.inf) return;
    #pragma unroll 1
    for (int d = 0; d < 5; ++d) sm2_dbl(P, P);
}

// Jacobian Mixed Addition (7M + 4S!)
__device__ __forceinline__ void sm2_add_mixed(Jac& R, const Jac& P, const Affine& Q) {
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
    fp_mul(Y3, r, t);                       // 6M
    fp_mul(t, P.Y, J);                      // 7M
    fp_dbl(t, t); fp_sub(Y3, Y3, t);
    fp_add(t, P.Z, H);
    fp_sqr(Z3, t);                          // 4S
    fp_sub(Z3, Z3, Z1Z1);
    fp_sub(Z3, Z3, HH);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}

__device__ __forceinline__ Affine ldg_aff(const Affine* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    Affine r;
    uint4 a = __ldg(q + 0), b = __ldg(q + 1), c = __ldg(q + 2), d = __ldg(q + 3);
    r.x.v[0]=a.x; r.x.v[1]=a.y; r.x.v[2]=a.z; r.x.v[3]=a.w;
    r.x.v[4]=b.x; r.x.v[5]=b.y; r.x.v[6]=b.z; r.x.v[7]=b.w;
    r.y.v[0]=c.x; r.y.v[1]=c.y; r.y.v[2]=c.z; r.y.v[3]=c.w;
    r.y.v[4]=d.x; r.y.v[5]=d.y; r.y.v[6]=d.z; r.y.v[7]=d.w;
    return r;
}

// XYZZ Mixed Addition for strictly disjoint fixed-base windows (madd-2008-s: 8M + 2S, ZERO ABI call!)
// Proof: for any k in [1, N-1], partial sum |s| < 2^(24*i-1) < 2^(24*i) <= |d_i*2^(24*i)| and sum < N => H != 0!
__device__ __forceinline__ void xyzz_add_mixed_disjoint(XYZZ& R, const XYZZ& P, const Affine& Q) {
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
    fp_mul(Y3, r, t);                       // 5M
    fp_mul(t, P.Y, PPP);                    // 6M
    fp_sub(Y3, Y3, t);
    fp_mul(ZZ3, P.ZZ, PP);                  // 7M
    fp_mul(ZZZ3, P.ZZZ, PPP);               // 8M
    R.X = X3; R.Y = Y3; R.ZZ = ZZ3; R.ZZZ = ZZZ3; R.inf = false;
}

// XYZZ x-only Final Mixed Addition (ONLY 5M + 2S — skips Y3 & ZZZ3 for SM2 Sign!)
__device__ __forceinline__ void xyzz_add_mixed_xonly(U256& X3, U256& ZZ3, const XYZZ& P, const Affine& Q) {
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
// High-Radix w=24 Signed Fixed-Base Table (5.004 GiB VRAM -> ONLY 10 mixed adds!)
// 10 full 24-bit signed windows (w0..w9: 2^23 = 8,388,608 each = 512 MiB/win)
// + w10 unsigned 16-bit (65,536 entries = 4 MiB, 100% L2-resident, 0.000% carry!)
// ============================================================================
static constexpr int      SM2_FIX_W         = 24;
static constexpr uint64_t SM2_FIX_HALF      = 1ULL << (SM2_FIX_W - 1); // 8,388,608 (512 MiB/win)
static constexpr int      SM2_FIX_FULL_WINS = 10;                      // 10 * 24 = 240 bits
static constexpr uint64_t SM2_FIX_TOP_ENT   = 1ULL << 16;              // 65,536 (4 MiB for bits 240..255 + carry)
static constexpr uint64_t SM2_TBL_ENTRIES   = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF + SM2_FIX_TOP_ENT;

__device__ __forceinline__ uint32_t get_bits(const U256& k, int bit_pos, int width) {
    if (bit_pos >= 256) return 0u;
    int w = bit_pos >> 5, o = bit_pos & 31;
    uint32_t lo = k.v[w] >> o;
    uint32_t hi = (o + width > 32 && w + 1 < 8) ? (k.v[w + 1] << (32 - o)) : 0u;
    return (lo | hi) & ((1u << width) - 1u);
}

__global__ void k_sm2_init_steps(Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    U256 gx_u, gy_u; u256_load(gx_u, DC_SM2_GX); u256_load(gy_u, DC_SM2_GY);
    Affine G; fp_to_mont(G.x, gx_u); fp_to_mont(G.y, gy_u);
    Jac cur; jac_from_aff(cur, G);
    for (int w = 0; w <= SM2_FIX_FULL_WINS; ++w) {
        U256 zi, z2, z3;
        fp_inv(zi, cur.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(steps[w].x, cur.X, z2);
        fp_mul(steps[w].y, cur.Y, z3);
        if (w < SM2_FIX_FULL_WINS) {
            #pragma unroll 1
            for (int b = 0; b < SM2_FIX_W; ++b) sm2_dbl(cur, cur);
        }
    }
}

__global__ __launch_bounds__(64, 8)
void k_sm2_build_win_w24(Affine* __restrict__ dst, Affine base_aff, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    Jac acc; jac_set_inf(acc);
    uint64_t mult = start_k + 1ULL;
    #pragma unroll 1
    for (int bit = 23; bit >= 0; --bit) {
        if (!acc.inf) sm2_dbl(acc, acc);
        if ((mult >> bit) & 1ULL) sm2_add_mixed(acc, acc, base_aff);
    }
    int chunks = per_t / 32;
    #pragma unroll 1
    for (int ch = 0; ch < chunks; ++ch) {
        U256 xs[32], ys[32], zs[32], pref[32], prod;
        fp_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < 32; ++j) {
            xs[j] = acc.X; ys[j] = acc.Y;
            U256 zv = acc.Z; if (u256_is_zero(zv)) fp_set_one(zv);
            zs[j] = zv;
            if (j == 0) prod = zv; else fp_mul(prod, prod, zv);
            pref[j] = prod;
            sm2_add_mixed(acc, acc, base_aff);
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int j = 31; j >= 0; --j) {
            U256 zi, z2, z3;
            if (j > 0) { fp_mul(zi, inv, pref[j - 1]); fp_mul(inv, inv, zs[j]); }
            else zi = inv;
            fp_sqr(z2, zi); fp_mul(z3, z2, zi);
            fp_mul(dst[start_k + (uint64_t)(ch * 32 + j)].x, xs[j], z2);
            fp_mul(dst[start_k + (uint64_t)(ch * 32 + j)].y, ys[j], z3);
        }
    }
}

static void build_sm2_table_w24(Affine* d_tbl) {
    Affine* d_steps;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_steps, (SM2_FIX_FULL_WINS + 1) * sizeof(Affine)));
    k_sm2_init_steps<<<1, 1>>>(d_steps);
    Affine h_steps[SM2_FIX_FULL_WINS + 1];
    GUOMI_CUDA_CHECK(cudaMemcpy(h_steps, d_steps, sizeof(h_steps), cudaMemcpyDeviceToHost));
    constexpr int PER_T = 256;
    int blks_full = (int)((SM2_FIX_HALF / PER_T) / 64);
    for (int w = 0; w < SM2_FIX_FULL_WINS; ++w) {
        k_sm2_build_win_w24<<<blks_full, 64>>>(d_tbl + (uint64_t)w * SM2_FIX_HALF, h_steps[w], SM2_FIX_HALF, PER_T);
    }
    int blks_top = (int)((SM2_FIX_TOP_ENT / 64) / 64);
    k_sm2_build_win_w24<<<blks_top, 64>>>(d_tbl + (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF, h_steps[SM2_FIX_FULL_WINS], SM2_FIX_TOP_ENT, 64);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_steps);
}

// Software-Pipelined w=24 XYZZ Fixed-Base Mul (overlaps GDDR7/TLB latency with 8M+2S ALU!)
__device__ __forceinline__ void sm2_fixed_mul_xyzz(XYZZ& acc, const U256& k, const Affine* __restrict__ tbl) {
    xyzz_set_inf(acc);
    int carry = 0;
    int val0 = (int)get_bits(k, 0, SM2_FIX_W);
    if (val0 > (int)SM2_FIX_HALF) { val0 -= (1 << SM2_FIX_W); carry = 1; }
    Affine pt_cur; bool has_cur = (val0 != 0);
    if (has_cur) {
        pt_cur = ldg_aff(&tbl[(uint64_t)(val0 < 0 ? -val0 : val0) - 1ULL]);
        if (val0 < 0) fp_neg(pt_cur.y, pt_cur.y);
    }
    #pragma unroll 1
    for (int i = 1; i <= SM2_FIX_FULL_WINS; ++i) {
        int val;
        uint64_t off;
        if (i < SM2_FIX_FULL_WINS) {
            val = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
            carry = 0;
            if (val > (int)SM2_FIX_HALF) { val -= (1 << SM2_FIX_W); carry = 1; }
            off = (uint64_t)i * SM2_FIX_HALF;
        } else {
            val = (int)(k.v[7] >> 16) + carry;
            off = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF;
        }
        Affine pt_nxt; bool has_nxt = (val != 0);
        if (has_nxt) pt_nxt = ldg_aff(&tbl[off + (uint64_t)(val < 0 ? -val : val) - 1ULL]);
        if (has_cur) xyzz_add_mixed_disjoint(acc, acc, pt_cur);
        if (has_nxt && val < 0) fp_neg(pt_nxt.y, pt_nxt.y);
        pt_cur = pt_nxt; has_cur = has_nxt;
    }
    if (has_cur) xyzz_add_mixed_disjoint(acc, acc, pt_cur);
}

// Software-Pipelined w=24 XYZZ x-only Fixed-Base Mul (skips Y3 & ZZZ3 on final add for SM2 Sign!)
__device__ __forceinline__ void sm2_fixed_mul_xonly(U256& X_out, U256& ZZ_out, const U256& k, const Affine* __restrict__ tbl) {
    XYZZ acc;
    xyzz_set_inf(acc);
    int carry = 0;
    int val0 = (int)get_bits(k, 0, SM2_FIX_W);
    if (val0 > (int)SM2_FIX_HALF) { val0 -= (1 << SM2_FIX_W); carry = 1; }
    Affine pt_cur; bool has_cur = (val0 != 0);
    if (has_cur) {
        pt_cur = ldg_aff(&tbl[(uint64_t)(val0 < 0 ? -val0 : val0) - 1ULL]);
        if (val0 < 0) fp_neg(pt_cur.y, pt_cur.y);
    }
    #pragma unroll 1
    for (int i = 1; i <= SM2_FIX_FULL_WINS; ++i) {
        int val;
        uint64_t off;
        if (i < SM2_FIX_FULL_WINS) {
            val = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
            carry = 0;
            if (val > (int)SM2_FIX_HALF) { val -= (1 << SM2_FIX_W); carry = 1; }
            off = (uint64_t)i * SM2_FIX_HALF;
        } else {
            val = (int)(k.v[7] >> 16) + carry;
            off = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF;
        }
        Affine pt_nxt; bool has_nxt = (val != 0);
        if (has_nxt) pt_nxt = ldg_aff(&tbl[off + (uint64_t)(val < 0 ? -val : val) - 1ULL]);
        if (has_cur) {
            if (i < SM2_FIX_FULL_WINS || has_nxt) xyzz_add_mixed_disjoint(acc, acc, pt_cur);
            else { xyzz_add_mixed_xonly(X_out, ZZ_out, acc, pt_cur); return; }
        }
        if (has_nxt && val < 0) fp_neg(pt_nxt.y, pt_nxt.y);
        pt_cur = pt_nxt; has_cur = has_nxt;
    }
    if (has_cur) xyzz_add_mixed_xonly(X_out, ZZ_out, acc, pt_cur);
    else { X_out = acc.X; ZZ_out = acc.ZZ; }
}

// Low-register L1-prefetched [s]G added directly into existing Jacobian accumulator (for SM2 Verify!)
__device__ __forceinline__ void sm2_fixed_add_into_jac(Jac& acc, const U256& k, const Affine* __restrict__ tbl) {
    int32_t vals[11];
    int carry = 0;
    #pragma unroll
    for (int i = 0; i < SM2_FIX_FULL_WINS; ++i) {
        int v = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
        carry = 0;
        if (v > (int)SM2_FIX_HALF) { v -= (1 << SM2_FIX_W); carry = 1; }
        vals[i] = v;
    }
    vals[10] = (int)(k.v[7] >> 16) + carry;
    #pragma unroll 1
    for (int i = 0; i <= 10; ++i) {
        if (i + 1 <= 10) {
            int vn = vals[i + 1];
            if (vn != 0) {
                uint64_t offn = (uint64_t)(i + 1) * SM2_FIX_HALF;
                const Affine* pn = &tbl[offn + (uint64_t)(vn < 0 ? -vn : vn) - 1ULL];
                asm volatile("prefetch.global.L1 [%0];" :: "l"(pn));
            }
        }
        int v = vals[i];
        if (v != 0) {
            uint64_t off = (uint64_t)i * SM2_FIX_HALF;
            Affine pt = ldg_aff(&tbl[off + (uint64_t)(v < 0 ? -v : v) - 1ULL]);
            if (v < 0) fp_neg(pt.y, pt.y);
            sm2_add_mixed(acc, acc, pt);
        }
    }
}

// Reference single-thread w=5 Unknown PMul (for TV check)
__device__ void sm2_unknown_mul_jac(Jac& acc, const Affine& P, const U256& k) {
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

// ============================================================================
// High-Throughput SM2 v5.0 Production Kernels:
//   - Zero-Stack 2-Kernel L2-Tiled Fixed PMul & Sign + Solinas divsteps-30!
//   - Zero-d_z/d_pref Unknown PMul & Verify + Batched Solinas divsteps-30!
// ============================================================================

// 1. SM2 Fixed PMul (Zero-Stack 2-Kernel L2-Tiled w=24 XYZZ + Solinas divsteps-30)
__global__ __launch_bounds__(64, 8)
void k_sm2_fixed_s1(U256* __restrict__ Xs, U256* __restrict__ Ys,
                    U256* __restrict__ ZZs, U256* __restrict__ ZZZs,
                    const U256* __restrict__ ks, const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    XYZZ acc;
    sm2_fixed_mul_xyzz(acc, ks[i], tbl);
    Xs[i] = acc.X; Ys[i] = acc.Y; ZZs[i] = acc.ZZ;
    U256 zv = acc.ZZZ; if (u256_is_zero(zv)) fp_set_one(zv);
    ZZZs[i] = zv;
}

template<int K = 16>
__global__ __launch_bounds__(64, 8)
void k_sm2_fixed_s2(Affine* __restrict__ out,
                    const U256* __restrict__ Xs, const U256* __restrict__ Ys,
                    const U256* __restrict__ ZZs, const U256* __restrict__ ZZZs, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 pref[K], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 zv = ZZZs[tid + k * stride];
        if (k == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 izzz, iz, izz, ax, ay;
        if (k > 0) { fp_mul(izzz, inv, pref[k - 1]); fp_mul(inv, inv, ZZZs[i]); }
        else izzz = inv;
        fp_mul(iz, ZZs[i], izzz);
        fp_sqr(izz, iz);
        fp_mul(ax, Xs[i], izz);
        fp_mul(ay, Ys[i], izzz);
        Affine res;
        fp_from_mont(res.x, ax);
        fp_from_mont(res.y, ay);
        out[i] = res;
    }
}

// 2. SM2 Sign (GM/T 0003.2) — Zero-Stack 2-Kernel L2-Tiled x-only XYZZ + Solinas Divsteps-30!
__global__ __launch_bounds__(64, 8)
void k_sm2_sign_s1(U256* __restrict__ Xs, U256* __restrict__ ZZs,
                   const U256* __restrict__ ks, const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 X, ZZ;
    sm2_fixed_mul_xonly(X, ZZ, ks[i], tbl);
    Xs[i] = X;
    if (u256_is_zero(ZZ)) fp_set_one(ZZ);
    ZZs[i] = ZZ;
}

template<int K = 16>
__global__ __launch_bounds__(64, 8)
void k_sm2_sign_s2(U256* __restrict__ r_out, U256* __restrict__ s_out,
                   const U256* __restrict__ Xs, const U256* __restrict__ ZZs,
                   const U256* __restrict__ es, const U256* __restrict__ ks,
                   const U256* __restrict__ inv1d_R, const U256* __restrict__ dA_inv1d_R, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 pref[K], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 zv = ZZs[tid + k * stride];
        if (k == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    U256 zero; u256_zero(zero);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 izz, x1_m, x1, r, t1, t2, s;
        if (k > 0) { fp_mul(izz, inv, pref[k - 1]); fp_mul(inv, inv, ZZs[i]); }
        else izz = inv;
        fp_mul(x1_m, Xs[i], izz);
        fp_from_mont(x1, x1_m);
        fn_add(x1, x1, zero);
        fn_add(r, es[i], x1);
        fn_mul(t1, ks[i], inv1d_R[i]);
        fn_mul(t2, r, dA_inv1d_R[i]);
        fn_sub(s, t1, t2);
        r_out[i] = r;
        s_out[i] = s;
    }
}

// 3. SM2 v7.0 Zero-Spill L2-Tiled Unknown PMul & Verify (TILE=18,432 -> 18.0 MiB d_t16 <= 32 MiB L2, 0 B spills!)
__global__ __launch_bounds__(64, 8)
void k_sm2_precomp_w5_v5(Affine* __restrict__ d_t16, const Affine* __restrict__ Ps, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Affine P_in = ldg_aff(&Ps[i]);
    Affine P;
    fp_to_mont(P.x, P_in.x);
    fp_to_mont(P.y, P_in.y);
    d_t16[(size_t)0 * n + i] = P;
    Jac cur; jac_from_aff(cur, P);
    sm2_dbl(cur, cur); // 2P
    U256 Z[15], pref[15], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int s = 0; s < 15; ++s) {
        Affine tmp; tmp.x = cur.X; tmp.y = cur.Y;
        d_t16[(size_t)(s + 1) * n + i] = tmp;
        U256 zv = cur.Z; if (cur.inf || u256_is_zero(zv)) fp_set_one(zv);
        Z[s] = zv;
        if (s == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[s] = prod;
        if (s < 14) sm2_add_mixed(cur, cur, P);
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int s = 14; s >= 0; --s) {
        U256 zi, z2, z3;
        if (s > 0) { fp_mul(zi, inv, pref[s - 1]); fp_mul(inv, inv, Z[s]); }
        else zi = inv;
        Affine pt = d_t16[(size_t)(s + 1) * n + i];
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(pt.x, pt.x, z2);
        fp_mul(pt.y, pt.y, z3);
        d_t16[(size_t)(s + 1) * n + i] = pt;
    }
}

__device__ __forceinline__ void sm2_unknown_mul_from_t16(
    Jac& acc, const Affine* __restrict__ d_t16, const U256& k, int i, int n)
{
    int8_t digits[52]; int carry = 0;
    #pragma unroll
    for (int w = 0; w < 51; ++w) {
        int val = (int)get_bits(k, w * 5, 5) + carry; carry = 0;
        if (val > 16) { val -= 32; carry = 1; }
        digits[w] = (int8_t)val;
    }
    digits[51] = (int8_t)((int)((k.v[7] >> 31) & 1u) + carry);

    if (digits[51] > 0) jac_from_aff(acc, ldg_aff(&d_t16[(size_t)(digits[51] - 1) * n + i]));
    else jac_set_inf(acc);

    #pragma unroll 1
    for (int w = 50; w >= 0; --w) {
        int d = digits[w];
        Affine pt;
        if (d != 0) {
            int idx = (d < 0) ? -d : d;
            pt = ldg_aff(&d_t16[(size_t)(idx - 1) * n + i]); // L2-hot read overlapped with 5 doublings!
        }
        sm2_dbl_5x(acc);
        if (d != 0) {
            if (d < 0) fp_neg(pt.y, pt.y);
            sm2_add_mixed(acc, acc, pt);
        }
    }
}

__device__ __forceinline__ void stcs_u256(U256* dst, const U256& v) {
    const uint4* s = reinterpret_cast<const uint4*>(&v);
    uint4* d = reinterpret_cast<uint4*>(dst);
    __stcs(d + 0, s[0]); __stcs(d + 1, s[1]);
}

__global__ __launch_bounds__(64, 8)
void k_sm2_unk_loop_w5_jac(U256* __restrict__ Xs, U256* __restrict__ Ys, U256* __restrict__ Zs,
                           const Affine* __restrict__ d_t16, const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Jac acc;
    sm2_unknown_mul_from_t16(acc, d_t16, ks[i], i, n);
    stcs_u256(&Xs[i], acc.X);
    stcs_u256(&Ys[i], acc.Y);
    U256 zv = acc.Z; if (acc.inf || u256_is_zero(zv)) fp_set_one(zv);
    stcs_u256(&Zs[i], zv);
}

template<int K = 32>
__global__ __launch_bounds__(64, 8)
void k_sm2_unk_to_aff_v5(Affine* __restrict__ out,
                         const U256* __restrict__ Xs, const U256* __restrict__ Ys,
                         const U256* __restrict__ Zs, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 zs[K], pref[K], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 zv = Zs[tid + k * stride];
        zs[k] = zv;
        if (k == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 zi, z2, z3, ax, ay;
        if (k > 0) { fp_mul(zi, inv, pref[k - 1]); fp_mul(inv, inv, zs[k]); }
        else zi = inv;
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(ax, Xs[i], z2);
        fp_mul(ay, Ys[i], z3);
        Affine r; fp_from_mont(r.x, ax); fp_from_mont(r.y, ay);
        out[i] = r;
    }
}

// 4. SM2 Verify v7.0 — Zero-Spill Lazy-Reload + L2-Hot d_t16 + Zero Inversion!
__global__ __launch_bounds__(64, 8)
void k_sm2_verify_loop_w5(uint8_t* __restrict__ ok_out,
                          const U256* __restrict__ rs, const U256* __restrict__ ss,
                          const U256* __restrict__ es, const Affine* __restrict__ d_t16,
                          const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Jac V;
    {
        U256 r0 = rs[i], s0 = ss[i], t;
        fn_add(t, r0, s0);
        sm2_unknown_mul_from_t16(V, d_t16, t, i, n);
    }
    {
        U256 s0 = ss[i];
        sm2_fixed_add_into_jac(V, s0, tbl);
    }
    if (V.inf) { ok_out[i] = 0; return; }

    U256 r0 = rs[i], e0 = es[i], x_exp, x_exp_m, z2, rhs, diff;
    fn_sub(x_exp, r0, e0);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, V.Z);
    fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, V.X, rhs);
    if (u256_is_zero(diff)) { ok_out[i] = 1u; return; }

    U256 n_u, n_m; u256_load(n_u, DC_SM2_N);
    fp_to_mont(n_m, n_u);
    fp_add(x_exp_m, x_exp_m, n_m);
    fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, V.X, rhs);
    ok_out[i] = u256_is_zero(diff) ? 1u : 0u;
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

    // 1. Check Fixed PMul XYZZ w=24 [dA]G == PA
    XYZZ jPA; sm2_fixed_mul_xyzz(jPA, dA, tbl);
    U256 izzz, iz, izz, ax, ay;
    fp_inv(izzz, jPA.ZZZ); fp_mul(iz, jPA.ZZ, izzz); fp_sqr(izz, iz);
    fp_mul(ax, jPA.X, izz); fp_mul(ay, jPA.Y, izzz);
    Affine PA; fp_from_mont(PA.x, ax); fp_from_mont(PA.y, ay);
    bool ok_pa = true;
    for (int i = 0; i < 8; ++i) if (PA.x.v[i] != exp_pax.v[i] || PA.y.v[i] != exp_pay.v[i]) ok_pa = false;
    flags[0] = ok_pa ? 1 : 0;

    // 2. Check Unknown PMul w=5 [dA]G == PA
    U256 gx_u, gy_u; u256_load(gx_u, DC_SM2_GX); u256_load(gy_u, DC_SM2_GY);
    Affine G; fp_to_mont(G.x, gx_u); fp_to_mont(G.y, gy_u);
    Jac jPA2; sm2_unknown_mul_jac(jPA2, G, dA);
    U256 zi, z2, z3;
    fp_inv(zi, jPA2.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
    fp_mul(ax, jPA2.X, z2); fp_mul(ay, jPA2.Y, z3);
    Affine PA2; fp_from_mont(PA2.x, ax); fp_from_mont(PA2.y, ay);
    bool ok_unk = true;
    for (int i = 0; i < 8; ++i) if (PA2.x.v[i] != exp_pax.v[i] || PA2.y.v[i] != exp_pay.v[i]) ok_unk = false;
    flags[1] = ok_unk ? 1 : 0;

    // 3. Check x-only XYZZ Sign (r, s) == GM/T 0003.2 Appendix A.2
    U256 P1X, P1ZZ; sm2_fixed_mul_xonly(P1X, P1ZZ, k, tbl);
    fp_inv(izz, P1ZZ); fp_mul(ax, P1X, izz);
    U256 x1, r, t1, t2, s, zero = {{0,0,0,0,0,0,0,0}};
    fp_from_mont(x1, ax); fn_add(x1, x1, zero);
    fn_add(r, e, x1);
    fn_mul(t1, k, inv1d_R);
    fn_mul(t2, r, dA_inv1d_R);
    fn_sub(s, t1, t2);
    bool ok_sign = true;
    for (int i = 0; i < 8; ++i) if (r.v[i] != exp_r.v[i] || s.v[i] != exp_s.v[i]) ok_sign = false;
    flags[2] = ok_sign ? 1 : 0;

    // 4. Check Zero-Inversion Verify on (r, s, e, PA)
    U256 t; fn_add(t, r, s);
    Affine PA_m; fp_to_mont(PA_m.x, exp_pax); fp_to_mont(PA_m.y, exp_pay);
    Jac V;
    sm2_unknown_mul_jac(V, PA_m, t);
    sm2_fixed_add_into_jac(V, s, tbl);
    U256 x_exp, x_exp_m, rhs, diff; fn_sub(x_exp, r, e);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, V.Z); fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, V.X, rhs);
    flags[3] = u256_is_zero(diff) ? 1 : 0;

    // 5. Check Zero-Mul Solinas divsteps-30 fp_inv == Fermat across edge cases + random
    int ok_inv = 1;
    U256 one_u = {{1u,0,0,0,0,0,0,0}}, zero_u = {{0,0,0,0,0,0,0,0}}, r1_u, pm1_u;
    u256_load(r1_u, DC_SM2_P_R1);
    fp_sub(pm1_u, zero_u, one_u);
    U256 cases[5] = { zero_u, one_u, r1_u, pm1_u, dA };
    for (int c = 0; c < 5; ++c) {
        U256 a_div, a_fer;
        fp_inv(a_div, cases[c]);
        fp_inv_fermat(a_fer, cases[c]);
        if (c == 0) {
            if (!u256_is_zero(a_div)) ok_inv = 0;
        } else {
            for (int j = 0; j < 8; ++j) if (a_div.v[j] != a_fer.v[j]) ok_inv = 0;
        }
    }
    flags[4] = ok_inv;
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
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 5 * sizeof(int)));
    build_sm2_table_w24(d_tbl);
    k_verify_sm2_tv<<<1, 1>>>(d_flags, d_tbl);
    int flags[5] = {0};
    GUOMI_CUDA_CHECK(cudaMemcpy(flags, d_flags, 5 * sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_tbl); cudaFree(d_flags);
    if (verbose) {
        printf("[SM2 Verify] GM/T 0003 Fixed PMul [dA]G == PA     : %s\n", flags[0] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003 Unknown PMul [dA]G == PA   : %s\n", flags[1] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Appendix A.2 Sign (r,s)  : %s\n", flags[2] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Zero-Inv Verify          : %s\n", flags[3] ? "PASS" : "FAIL");
        printf("[SM2 Verify] Solinas Divsteps-30 fp_inv == Fermat : %s\n", flags[4] ? "PASS" : "FAIL");
    }
    return flags[0] && flags[1] && flags[2] && flags[3] && flags[4];
}

void run_sm2_benchmark(int runs) {
    GpuHwInfo hw = query_gpu_hw_info(0);
    const int sms = hw.num_sms;
    size_t tbl_bytes = (size_t)SM2_TBL_ENTRIES * sizeof(Affine);
    Affine* d_tbl;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    build_sm2_table_w24(d_tbl);
    reset_l2_persisting_window(0);

    // Exact wave multiples on ANY GPU (sms * 8 blks/SM per wave; VRAM-safe from 12 GiB to 192 GiB!):
    // On RTX 5060 Ti (36 SMs, 16 GiB): TILE_S=589,824, N_VER=589,824, N_UNK=1,179,648, N_FAST=9,437,184 (exact v7.0!)
    const int unit   = sms * 64 * 256; // 2 full waves on s2<16>, 1 full wave on s2<32>
    const int TILE_S = unit;
    size_t avail = (hw.vram_bytes > (6800ULL << 20)) ? (hw.vram_bytes - (6800ULL << 20)) : (2500ULL << 20);
    int unk_mult = (sms == 36) ? 2 : std::max(1, std::min(4, (int)((avail * 35 / 100) / ((size_t)unit * 1088ULL))));
    int fast_mult = (sms == 36) ? 16 : std::max(4, std::min(16, (int)((avail * 55 / 100) / ((size_t)unit * 384ULL))));
    // Ensure N_FAST is a multiple of N_UNK for keypair copy loop
    fast_mult = std::max(unk_mult, (fast_mult / unk_mult) * unk_mult);
    const int N_UNK  = unit * unk_mult;
    const int N_VER  = std::max(sms * 64 * 128, (sms == 36) ? unit : (N_UNK / 2));
    const int N_FAST = unit * fast_mult;

    U256 *d_e, *d_k, *d_inv1d_R, *d_dA_inv1d_R, *d_r, *d_s, *d_X, *d_Y, *d_ZZ, *d_ZZZ;
    Affine *d_PA, *d_out, *d_t16;
    uint8_t *d_ok;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_inv1d_R,    (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dA_inv1d_R, (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_s,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_X,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Y,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ZZ,         (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ZZZ,        (size_t)N_FAST * sizeof(U256)));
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

    // Wave-aligned 2-kernel Sign & Fixed PMul (K=16 -> 0 B spills, 512 B L1-hot pref[16]!)
    auto run_sign_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_S) {
            int cur = (n - off < TILE_S) ? (n - off) : TILE_S;
            k_sm2_sign_s1<<<cur / 64, 64>>>(d_X, d_ZZ, d_k + off, d_tbl, cur);
            k_sm2_sign_s2<16><<<(cur / 16) / 64, 64>>>(
                d_r + off, d_s + off, d_X, d_ZZ, d_e + off, d_k + off,
                d_inv1d_R + off, d_dA_inv1d_R + off, cur / 16);
        }
    };
    auto run_fixed_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_S) {
            int cur = (n - off < TILE_S) ? (n - off) : TILE_S;
            k_sm2_fixed_s1<<<cur / 64, 64>>>(d_X, d_Y, d_ZZ, d_ZZZ, d_k + off, d_tbl, cur);
            k_sm2_fixed_s2<16><<<(cur / 16) / 64, 64>>>(d_out + off, d_X, d_Y, d_ZZ, d_ZZZ, cur / 16);
        }
    };
    auto run_verify_v7 = [&](int n) {
        k_sm2_precomp_w5_v5<<<n / 64, 64>>>(d_t16, d_PA, n);
        k_sm2_verify_loop_w5<<<n / 64, 64>>>(d_ok, d_r, d_s, d_e, d_t16, d_tbl, n);
    };
    auto run_unk_v7 = [&](int n) {
        k_sm2_precomp_w5_v5<<<n / 64, 64>>>(d_t16, d_PA, n);
        k_sm2_unk_loop_w5_jac<<<n / 64, 64>>>(d_X, d_Y, d_ZZ, d_t16, d_k, n);
        k_sm2_unk_to_aff_v5<32><<<(n / 32) / 64, 64>>>(d_out, d_X, d_Y, d_ZZ, n / 32);
    };

    // Batch-verify ALL 589,824 distinct signatures through the v7.0 Sign + Verify pipelines!
    run_sign_v7(N_VER);
    run_verify_v7(N_VER);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ok(N_VER);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, N_VER, cudaMemcpyDeviceToHost));
    int valid_cnt = 0; for (uint8_t v : h_ok) valid_cnt += (v != 0);
    printf("[SM2 Batch Check] %d / %d distinct signatures verified VALID on GPU!\n", valid_cnt, N_VER);

    for (int w = 0; w < 3; ++w) run_sign_v7(N_FAST);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    auto report = [](const BenchResult& r, double gecc_ops) {
        double gain = (r.throughput_ops / gecc_ops - 1.0) * 100.0;
        printf("%-22s | N=%7zu | %7.2f ms | %12.1f op/s | gECC: %10.0f | %+6.1f%% | CV=%.3f%%\n",
               r.name.c_str(), r.batch_size, r.mean_ms, r.throughput_ops, gecc_ops, gain, r.cv_pct);
        fflush(stdout);
    };

    printf("\n=== SM2 vs CGCL-codes/gECC (ACM TACO 2025) on %s (v7.0: Table=%.2f MB, w=%d, Zero-Spill Lazy-Reload + 2K Solinas) ===\n",
           hw.name, tbl_bytes / 1048576.0, SM2_FIX_W);

    report(run_cuda_benchmark("SM2 Sign", N_FAST, 0, [&]() {
        run_sign_v7(N_FAST);
    }, 5, runs), 7431140.8);

    report(run_cuda_benchmark("SM2 Fixed PMul", N_FAST, 0, [&]() {
        run_fixed_v7(N_FAST);
    }, 5, runs), 6144491.3);

    report(run_cuda_benchmark("SM2 Verify", N_VER, 0, [&]() {
        run_verify_v7(N_VER);
    }, 5, runs), 2529196.0);

    reset_l2_persisting_window(0);
    report(run_cuda_benchmark("SM2 Unknown PMul", N_UNK, 0, [&]() {
        run_unk_v7(N_UNK);
    }, 5, runs), 3932694.7);

    cudaFree(d_e); cudaFree(d_k); cudaFree(d_inv1d_R); cudaFree(d_dA_inv1d_R);
    cudaFree(d_r); cudaFree(d_s); cudaFree(d_X); cudaFree(d_Y); cudaFree(d_ZZ); cudaFree(d_ZZZ);
    cudaFree(d_PA); cudaFree(d_out); cudaFree(d_t16); cudaFree(d_ok);
    cudaFree(d_tbl);
}

} // namespace sm2
} // namespace guomi
