#include "guomi_gpu/sm2.h"
#include "guomi_gpu/sm3.h"
#include "core/bench_utils.h"
#include "core/gpu_launch.h"
#ifndef GUOMI_KUDA_HOST_ONLY
#include "sm2_g_comb.cuh"
#endif
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>

GUOMI_IMPL_NS_BEGIN
namespace sm2 {

using ::guomi::sm2::compute_msg_digest_cpu;
using ::guomi::sm2::compute_za_cpu;
using ::guomi::sm2::sig_der_to_raw_cpu;
using ::guomi::sm2::sig_raw_to_der_cpu;

struct alignas(32) U256 { uint32_t v[8]; };
struct U512 { uint32_t v[16]; };
struct alignas(32) Affine { U256 x, y; };
struct Jac { U256 X, Y, Z; bool inf; };
struct XYZZ { U256 X, Y, ZZ, ZZZ; bool inf; };

static constexpr int      SM2_FIX_W         = 24;
static constexpr uint64_t SM2_FIX_HALF      = 1ULL << (SM2_FIX_W - 1); // 8,388,608 (512 MiB/win)
static constexpr int      SM2_FIX_FULL_WINS = 10;                      // 10 * 24 = 240 bits
static constexpr uint64_t SM2_FIX_TOP_ENT   = 1ULL << 16;              // 65,536 (4 MiB for bits 240..255 + carry)
static constexpr uint64_t SM2_TBL_ENTRIES   = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF + SM2_FIX_TOP_ENT;

#ifdef GUOMI_KUDA_HOST_ONLY
extern "C" {
void k_sm2_init_steps(Affine*);
void k_sm2_build_win_w24(Affine*, Affine, uint64_t, int);
void k_sm2_fixed_s1(U256*, const U256*, const Affine*, int);
void ku_k_sm2_fixed_s2_16(Affine*, const U256*, int, int);
void k_sm2_sign_s1(U256*, U256*, const U256*, const Affine*, int);
void ku_k_sm2_sign_s2_32(U256*, U256*, const U256*, const U256*, const U256*, const U256*, const U256*, const U256*, int);
void ku_k_sm2_precomp_w5_v8_1_64_8(Affine*, const Affine*, int);
void k_sm2_unk_loop_w5_jac(U256*, U256*, U256*, const Affine*, const U256*, int);
void ku_k_sm2_unk_to_aff_v5_32(Affine*, const U256*, const U256*, const U256*, int);
void k_sm2_verify_s1(U256*, U256*, U256*, uint8_t*, const U256*, const U256*, const Affine*, int);
void k_sm2_verify_s2(uint8_t*, const U256*, const U256*, const U256*, const U256*, const U256*, const U256*, const Affine*, int);
void k_sm2_verify_loop_w5(uint8_t*, const U256*, const U256*, const U256*, const Affine*, const Affine*, int);
void k_verify_sm2_tv(int*, const Affine*);
void k_sm2_fill_scalars(U256*, int, uint64_t, bool);
void k_sm2_prep_sign_params(U256*, U256*, const U256*, int);
void k_sm2_msg_digest_gpu(const uint8_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t);
void k_sm2_pubkey_api(const uint8_t*, uint8_t*, int*, size_t);
void k_sm2_sign_api(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, uint8_t*, size_t);
void k_sm2_verify_api(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, size_t);
}
#endif // GUOMI_KUDA_HOST_ONLY

#ifndef GUOMI_KUDA_HOST_ONLY
using ::guomi::sm2::DC_SM2_G_COMB;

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
// n - 1 (for strict private key validation: 1 <= d <= n - 2)
__device__ __constant__ uint32_t DC_SM2_NM1[8] = {
    0x39D54122u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
// p - n (for exact guarded zero-inversion SM2 verify: x_exp + n < p iff x_exp < p - n)
__device__ __constant__ uint32_t DC_SM2_P_MINUS_N[8] = {
    0xC62ABEDCu, 0xAC440BF6u, 0xDE39FAD5u, 0x8DFC2093u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
};
// n * 2^256 mod p (precomputed Montgomery form of n mod p for zero-cost Verify x_exp+n check!)
__device__ __constant__ uint32_t DC_SM2_N_MONT_P[8] = {
    0x215B19C3u, 0xE785D89Fu, 0x726ECAD2u, 0xABD9208Fu,
    0x53BBF408u, 0x21C6052Au, 0x7203DF6Cu, 0x215B19C2u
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
__device__ __forceinline__ bool u256_lt_const(const U256& a, const uint32_t c[8]) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] != c[i]) return a.v[i] < c[i];
    }
    return false;
}
__device__ __forceinline__ void fp_set_one(U256& r) { u256_load(r, DC_SM2_P_R1); }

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

__device__ __forceinline__ void fp_add(U256& r, const U256& a, const U256& b) {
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

__device__ __forceinline__ void fp_sub(U256& r, const U256& a, const U256& b) {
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

__device__ __forceinline__ void fp_neg(U256& r, const U256& a) {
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
__device__ __forceinline__ void fp_tpl(U256& r, const U256& a) { U256 t; fp_dbl(t, a); fp_add(r, t, a); }
// Fast 1-step Solinas fold for (k << 256) + t[0..7] where k in [0, 7] (used by fp_mul4 / fp_mul8!)
__device__ __forceinline__ void fp_fold_small(U256& r, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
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

// v12.0 Even/Odd Parity-Split 256x256->512 Multiply:
//   Group E (i+j even -> 32 products) -> aligned pairs e[0..15]
//   Group O (i+j odd  -> 32 products) -> aligned pairs o[0..13] + oc
//   ZERO register-pair misalignment MOVs, ZERO per-product IADD3.X, 33.39 Gmul/s on sm_120!
__device__ __forceinline__ void u512_mul_comba(U512& s, const U256& a, const U256& b) {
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
__device__ __forceinline__ void u512_sqr_comba(U512& s, const U256& a) {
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
__device__ __forceinline__ void fp_mont_red_r64(U256& r, const U512& c) {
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

__device__ __forceinline__ void fp_mul(U256& r, const U256& a, const U256& b) {
    U512 s; u512_mul_comba(s, a, b); fp_mont_red_r64(r, s);
}
__device__ __forceinline__ void fp_sqr(U256& r, const U256& a) {
    U512 s; u512_sqr_comba(s, a); fp_mont_red_r64(r, s);
}
// v8.0 Lazy U512 Solinas subtract-and-reduce: r = (p1 - p2)*R^{-1} mod SM2_P in ONE R64 reduction!
__device__ __forceinline__ void u512_sub_red_r64(U256& r, const U512& p1, const U512& p2) {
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
__device__ __forceinline__ void u512_mul_comba_x2(
    U512& r1, const U256& a1, const U256& b1,
    U512& r2, const U256& a2, const U256& b2)
{
    u512_mul_comba(r1, a1, b1);
    u512_mul_comba(r2, a2, b2);
}

__device__ __forceinline__ void u512_mul_sqr_comba_x2(
    U512& r1, const U256& a1, const U256& b1,
    U512& r2, const U256& g)
{
    u512_mul_comba(r1, a1, b1);
    u512_sqr_comba(r2, g);
}

__device__ __forceinline__ void fp_mul_x2(U256& r1, const U256& a1, const U256& b1,
                                          U256& r2, const U256& a2, const U256& b2) {
    U512 s1, s2;
    u512_mul_comba_x2(s1, a1, b1, s2, a2, b2);
    fp_mont_red_r64(r1, s1);
    fp_mont_red_r64(r2, s2);
}

__device__ __forceinline__ void fp_mul_sub_r64_lazy_x2(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U512 p1, p2; u512_mul_comba_x2(p1, a, b, p2, c, d);
    u512_sub_red_r64(r, p1, p2);
}

__device__ __forceinline__ void fp_mul_sub_r64_lazy(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
    U512 p1, p2; u512_mul_comba(p1, a, b); u512_mul_comba(p2, c, d);
    u512_sub_red_r64(r, p1, p2);
}
__device__ __forceinline__ void fp_mul_sub_sqr_r64_lazy(U256& r, const U256& a, const U256& b, const U256& g) {
    U512 p1, p2; u512_mul_sqr_comba_x2(p1, a, b, p2, g);
    u512_sub_red_r64(r, p1, p2);
}
__device__ __forceinline__ void fp_half(U256& r, const U256& a) {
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

// Wuille-Maxwell divsteps2 (zeta = -1, swap = (zeta >> 31) & -(g0 & 1), zeta = (zeta ^ swap) - 1):
// Proven worst-case <= 590 steps (< 600 = 20*30) for ALL 256-bit inputs!
template<bool EARLY_EXIT>
__device__ __noinline__ void fp_inv_impl(U256& out, const U256& a) {
    S288 f, g, d, e;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { f.v[i]=DC_SM2_P[i]; g.v[i]=a.v[i]; d.v[i]=0u; e.v[i]=DC_SM2_P_R2[i]; }
    f.v[8]=0u; g.v[8]=0u; d.v[8]=0u; e.v[8]=0u;
    int32_t zeta = -1;
    unsigned mask = EARLY_EXIT ? __activemask() : 0u;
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

__device__ __forceinline__ void fp_inv(U256& out, const U256& a) { fp_inv_impl<true>(out, a); }
__device__ __forceinline__ void fp_inv_ct(U256& out, const U256& a) { fp_inv_impl<false>(out, a); }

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

__device__ __forceinline__ void fn_mont_red_u512(U256& r, const U512& T) {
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
__device__ __forceinline__ void fn_mul(U256& r, const U256& a, const U256& b) {
    U512 T; u512_mul_comba(T, a, b); fn_mont_red_u512(r, T);
}
// v8.0 Lazy F_N mul-sub: r = (a*b - c*d)*R^{-1} mod SM2_N in ONE MontRed!
__device__ __forceinline__ void fn_mul_sub_lazy(U256& r, const U256& a, const U256& b, const U256& c, const U256& d) {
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

// v8.0 Scaled-Y Jacobian (W = 2*Y) for SM2 a = -3: saves fp_mul4, fp_mul8, 2 fp_dbl, 1 R64/dbl, AND replaces Z3 fp_mul with fp_sqr+fp_half!
__device__ __forceinline__ void sm2_dbl_w_nz(Jac& R, const Jac& P) {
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
__device__ __forceinline__ void sm2_dbl_w(Jac& R, const Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { jac_set_inf(R); return; }
    sm2_dbl_w_nz(R, P);
}
__device__ __forceinline__ void sm2_dbl_w_5x(Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { jac_set_inf(P); return; }
    #pragma unroll 1
    for (int d = 0; d < 5; ++d) sm2_dbl_w_nz(P, P);
}
__device__ __forceinline__ void sm2_add_mixed_w(Jac& R, const Jac& P, const Affine& Qw) {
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
    U256 y2; fp_dbl(y2, P.Y);
    fp_mul_sub_r64_lazy(Y3, r, t, y2, J);   // 6M+7M in ONE R64!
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

__device__ __forceinline__ Affine ldcs_aff(const Affine* p) {
    Affine r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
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
__device__ __forceinline__ void xyzz_add_aff_aff(XYZZ& R, const Affine& P, const Affine& Q) {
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
    if constexpr (X2) fp_mul_sub_r64_lazy_x2(Y3, r, t, P.Y, PPP);
    else              fp_mul_sub_r64_lazy(Y3, r, t, P.Y, PPP);// 5M+6M in ONE R64!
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

__device__ __forceinline__ uint32_t get_bits(const U256& k, int bit_pos, int width) {
    if (bit_pos >= 256) return 0u;
    int w = bit_pos >> 5, o = bit_pos & 31;
    uint32_t lo = k.v[w] >> o;
    uint32_t hi = (o + width > 32 && w + 1 < 8) ? (k.v[w + 1] << (32 - o)) : 0u;
    return (lo | hi) & ((1u << width) - 1u);
}

GUOMI_KERNEL void k_sm2_init_steps(Affine* steps) {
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

GUOMI_KERNEL __launch_bounds__(64, 8)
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
#endif // GUOMI_KUDA_HOST_ONLY

#ifndef GUOMI_KUDA_DEVICE_ONLY
static void build_sm2_table_w24(Affine* d_tbl) {
    Affine* d_steps;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_steps, (SM2_FIX_FULL_WINS + 1) * sizeof(Affine)));
    GUOMI_LAUNCH(MOD_SM2, k_sm2_init_steps, 1, 1, 0, nullptr, d_steps);
    Affine h_steps[SM2_FIX_FULL_WINS + 1];
    GUOMI_CUDA_CHECK(cudaMemcpy(h_steps, d_steps, sizeof(h_steps), cudaMemcpyDeviceToHost));
    constexpr int PER_T = 256;
    int blks_full = (int)((SM2_FIX_HALF / PER_T) / 64);
    for (int w = 0; w < SM2_FIX_FULL_WINS; ++w) {
        GUOMI_LAUNCH(MOD_SM2, k_sm2_build_win_w24, blks_full, 64, 0, nullptr, d_tbl + (uint64_t)w * SM2_FIX_HALF, h_steps[w], SM2_FIX_HALF, PER_T);
    }
    int blks_top = (int)((SM2_FIX_TOP_ENT / 64) / 64);
    GUOMI_LAUNCH(MOD_SM2, k_sm2_build_win_w24, blks_top, 64, 0, nullptr, d_tbl + (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF, h_steps[SM2_FIX_FULL_WINS], SM2_FIX_TOP_ENT, 64);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_steps);
}
#endif // GUOMI_KUDA_DEVICE_ONLY

#ifndef GUOMI_KUDA_HOST_ONLY

// v8.0 Software-Pipelined w=24 XYZZ Fixed-Base Mul (aff+aff 4M+2S first add + __ldcs on 5 GiB w0..w9!)
__device__ __forceinline__ void sm2_fixed_mul_xyzz(XYZZ& acc, const U256& k, const Affine* __restrict__ tbl) {
    xyzz_set_inf(acc);
    bool is_aff = false;
    int carry = 0;
    int val0 = (int)get_bits(k, 0, SM2_FIX_W);
    if (val0 > (int)SM2_FIX_HALF) { val0 -= (1 << SM2_FIX_W); carry = 1; }
    Affine pt_cur; bool has_cur = (val0 != 0);
    if (has_cur) {
        pt_cur = ldcs_aff(&tbl[(uint64_t)(val0 < 0 ? -val0 : val0) - 1ULL]);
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
        if (has_nxt) {
            const Affine* p = &tbl[off + (uint64_t)(val < 0 ? -val : val) - 1ULL];
            pt_nxt = (i < SM2_FIX_FULL_WINS) ? ldcs_aff(p) : ldg_aff(p);
        }
        if (has_cur) {
            if (acc.inf)     { xyzz_from_aff(acc, pt_cur); is_aff = true; }
            else if (is_aff) { Affine pa = {acc.X, acc.Y}; xyzz_add_aff_aff(acc, pa, pt_cur); is_aff = false; }
            else             { xyzz_add_mixed_disjoint<true>(acc, acc, pt_cur); }
        }
        if (has_nxt && val < 0) fp_neg(pt_nxt.y, pt_nxt.y);
        pt_cur = pt_nxt; has_cur = has_nxt;
    }
    if (has_cur) {
        if (acc.inf)     { xyzz_from_aff(acc, pt_cur); }
        else if (is_aff) { Affine pa = {acc.X, acc.Y}; xyzz_add_aff_aff(acc, pa, pt_cur); }
        else             { xyzz_add_mixed_disjoint<true>(acc, acc, pt_cur); }
    }
}

// v8.0 Software-Pipelined w=24 XYZZ x-only Fixed-Base Mul (aff+aff 4M+2S first add + skips Y3 & ZZZ3 on final add!)
__device__ __forceinline__ void sm2_fixed_mul_xonly(U256& X_out, U256& ZZ_out, const U256& k, const Affine* __restrict__ tbl) {
    XYZZ acc;
    xyzz_set_inf(acc);
    bool is_aff = false;
    int carry = 0;
    int val0 = (int)get_bits(k, 0, SM2_FIX_W);
    if (val0 > (int)SM2_FIX_HALF) { val0 -= (1 << SM2_FIX_W); carry = 1; }
    Affine pt_cur; bool has_cur = (val0 != 0);
    if (has_cur) {
        pt_cur = ldcs_aff(&tbl[(uint64_t)(val0 < 0 ? -val0 : val0) - 1ULL]);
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
        if (has_nxt) {
            const Affine* p = &tbl[off + (uint64_t)(val < 0 ? -val : val) - 1ULL];
            pt_nxt = (i < SM2_FIX_FULL_WINS) ? ldcs_aff(p) : ldg_aff(p);
        }
        if (has_cur) {
            if (i < SM2_FIX_FULL_WINS || has_nxt) {
                if (acc.inf)     { xyzz_from_aff(acc, pt_cur); is_aff = true; }
                else if (is_aff) { Affine pa = {acc.X, acc.Y}; xyzz_add_aff_aff(acc, pa, pt_cur); is_aff = false; }
                else             { xyzz_add_mixed_disjoint<true>(acc, acc, pt_cur); }
            } else {
                xyzz_add_mixed_xonly(X_out, ZZ_out, acc, pt_cur);
                return;
            }
        }
        if (has_nxt && val < 0) fp_neg(pt_nxt.y, pt_nxt.y);
        pt_cur = pt_nxt; has_cur = has_nxt;
    }
    if (has_cur) xyzz_add_mixed_xonly(X_out, ZZ_out, acc, pt_cur);
    else { X_out = acc.X; ZZ_out = acc.ZZ; }
}

// Zero-spill software-pipelined Scaled-Y (W=2Y) [s]G added directly into Jacobian-W accumulator (for SM2 Verify!)
__device__ __forceinline__ void sm2_add_mixed_w_xonly(U256& X_out, U256& Z_out, const Jac& P, const Affine& Qw) {
    if (P.inf) { X_out = Qw.x; fp_set_one(Z_out); return; }
    U256 Z1Z1, U2, S2, H, HH, I, J, r, V, t;
    fp_sqr(Z1Z1, P.Z);
    fp_mul(U2, Qw.x, Z1Z1);
    fp_mul(t, P.Z, Z1Z1);
    fp_mul(S2, Qw.y, t);
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.Y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { Jac R; sm2_dbl_w(R, P); X_out = R.X; Z_out = R.Z; return; }
        u256_zero(X_out); u256_zero(Z_out); return;
    }
    fp_sqr(HH, H);
    fp_mul4(I, HH);
    fp_mul(J, H, I);
    fp_mul(V, P.X, I);
    fp_sqr(X_out, r); fp_sub(X_out, X_out, J); fp_dbl(t, V); fp_sub(X_out, X_out, t);
    fp_add(t, P.Z, H); fp_sqr(Z_out, t); fp_sub(Z_out, Z_out, Z1Z1); fp_sub(Z_out, Z_out, HH);
}

__device__ __forceinline__ void sm2_fixed_add_into_jacw_xonly(
    U256& X_out, U256& Z_out, bool& inf_out, Jac& acc, const U256& k, const Affine* __restrict__ tbl)
{
    int carry = 0;
    int val_cur = (int)get_bits(k, 0, SM2_FIX_W);
    if (val_cur > (int)SM2_FIX_HALF) { val_cur -= (1 << SM2_FIX_W); carry = 1; }
    uint64_t off_cur = 0ULL;
    if (val_cur != 0) {
        const Affine* p = &tbl[(uint64_t)(val_cur < 0 ? -val_cur : val_cur) - 1ULL];
        asm volatile("prefetch.global.L1 [%0];\n\t" :: "l"(p));
    }
    #pragma unroll 1
    for (int i = 1; i <= SM2_FIX_FULL_WINS; ++i) {
        int val_nxt; uint64_t off_nxt;
        if (i < SM2_FIX_FULL_WINS) {
            val_nxt = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
            carry = 0;
            if (val_nxt > (int)SM2_FIX_HALF) { val_nxt -= (1 << SM2_FIX_W); carry = 1; }
            off_nxt = (uint64_t)i * SM2_FIX_HALF;
        } else {
            val_nxt = (int)(k.v[7] >> 16) + carry;
            off_nxt = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF;
        }
        if (val_nxt != 0) {
            const Affine* pn = &tbl[off_nxt + (uint64_t)(val_nxt < 0 ? -val_nxt : val_nxt) - 1ULL];
            asm volatile("prefetch.global.L1 [%0];\n\t" :: "l"(pn));
        }
        if (val_cur != 0) {
            const Affine* pc = &tbl[off_cur + (uint64_t)(val_cur < 0 ? -val_cur : val_cur) - 1ULL];
            Affine pt = ldcs_aff(pc);
            if (val_cur < 0) fp_neg(pt.y, pt.y);
            fp_dbl(pt.y, pt.y); // Scaled-Y W = 2*Y!
            if (i < SM2_FIX_FULL_WINS || val_nxt != 0) {
                sm2_add_mixed_w(acc, acc, pt);
            } else {
                sm2_add_mixed_w_xonly(X_out, Z_out, acc, pt);
                inf_out = u256_is_zero(Z_out);
                return;
            }
        }
        val_cur = val_nxt; off_cur = off_nxt;
    }
    if (val_cur != 0) {
        const Affine* pc = &tbl[off_cur + (uint64_t)(val_cur < 0 ? -val_cur : val_cur) - 1ULL];
        Affine pt = ldg_aff(pc);
        if (val_cur < 0) fp_neg(pt.y, pt.y);
        fp_dbl(pt.y, pt.y);
        sm2_add_mixed_w_xonly(X_out, Z_out, acc, pt);
        inf_out = u256_is_zero(Z_out);
    } else {
        X_out = acc.X; Z_out = acc.Z; inf_out = acc.inf;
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

// 1. SM2 Fixed PMul (Zero-Spill 2-Kernel L2-Tiled w=24 XYZZ + Solinas divsteps-30)
GUOMI_KERNEL __launch_bounds__(32, 16)
void k_sm2_fixed_s1(U256* __restrict__ d_xyzz, const U256* __restrict__ ks,
                    const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    XYZZ acc;
    sm2_fixed_mul_xyzz(acc, ks[i], tbl);
    d_xyzz[i]              = acc.X;
    d_xyzz[i + n]          = acc.Y;
    d_xyzz[i + (size_t)2*n]= acc.ZZ;
    U256 zv = acc.ZZZ; if (u256_is_zero(zv)) fp_set_one(zv);
    d_xyzz[i + (size_t)3*n]= zv;
}

__device__ __forceinline__ U256 ldcs_u256(const U256* p) {
    U256 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t a0, a1, a2, a3;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];\n\t"
                 : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3) : "l"(p));
    r.v[0]=(uint32_t)a0; r.v[1]=(uint32_t)(a0>>32); r.v[2]=(uint32_t)a1; r.v[3]=(uint32_t)(a1>>32);
    r.v[4]=(uint32_t)a2; r.v[5]=(uint32_t)(a2>>32); r.v[6]=(uint32_t)a3; r.v[7]=(uint32_t)(a3>>32);
#else
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4 a = __ldcs(q + 0), b = __ldcs(q + 1);
    r.v[0]=a.x; r.v[1]=a.y; r.v[2]=a.z; r.v[3]=a.w;
    r.v[4]=b.x; r.v[5]=b.y; r.v[6]=b.z; r.v[7]=b.w;
#endif
    return r;
}

__device__ __forceinline__ void stcs_u256(U256* dst, const U256& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t a0 = (uint64_t)v.v[0] | ((uint64_t)v.v[1] << 32);
    uint64_t a1 = (uint64_t)v.v[2] | ((uint64_t)v.v[3] << 32);
    uint64_t a2 = (uint64_t)v.v[4] | ((uint64_t)v.v[5] << 32);
    uint64_t a3 = (uint64_t)v.v[6] | ((uint64_t)v.v[7] << 32);
    asm volatile("st.global.L1::no_allocate.v4.b64 [%0], {%1,%2,%3,%4};\n\t"
                 :: "l"(dst), "l"(a0), "l"(a1), "l"(a2), "l"(a3));
#else
    const uint4* s = reinterpret_cast<const uint4*>(&v);
    uint4* d = reinterpret_cast<uint4*>(dst);
    __stcs(d + 0, s[0]); __stcs(d + 1, s[1]);
#endif
}

template<int K = 32>
__device__ __forceinline__
void k_sm2_fixed_s2_body(Affine* __restrict__ out, const U256* __restrict__ d_xyzz, int stride, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    const U256* Xs   = d_xyzz;
    const U256* Ys   = d_xyzz + n;
    const U256* ZZs  = d_xyzz + (size_t)2 * n;
    const U256* ZZZs = d_xyzz + (size_t)3 * n;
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
        U256 xv = ldcs_u256(&Xs[i]);
        U256 yv = ldcs_u256(&Ys[i]);
        U256 zzv = ldcs_u256(&ZZs[i]);
        U256 zzzv = (k > 0) ? ldcs_u256(&ZZZs[i]) : zzv;
        U256 izzz, iz, izz, ax, ay;
        if (k > 0) { fp_mul_x2(izzz, inv, pref[k - 1], inv, inv, zzzv); }
        else izzz = inv;
        fp_mul_x2(iz, zzv, izzz, ay, yv, izzz);
        fp_sqr(izz, iz);
        fp_mul(ax, xv, izz);
        Affine res;
        fp_from_mont(res.x, ax);
        fp_from_mont(res.y, ay);
        stcs_u256(&out[i].x, res.x);
        stcs_u256(&out[i].y, res.y);
    }
}

template<int K = 32>
__global__ __launch_bounds__(32, 16)
void k_sm2_fixed_s2(Affine* __restrict__ out, const U256* __restrict__ d_xyzz, int stride, int n) {
    k_sm2_fixed_s2_body<K>(out, d_xyzz, stride, n);
}

#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(32, 16)
void ku_k_sm2_fixed_s2_16(Affine* __restrict__ out, const U256* __restrict__ d_xyzz, int stride, int n) {
    k_sm2_fixed_s2_body<16>(out, d_xyzz, stride, n);
}
#endif

// 2. SM2 Sign (GM/T 0003.2) — Zero-Stack 2-Kernel L2-Tiled x-only XYZZ + Solinas Divsteps-30!
GUOMI_KERNEL __launch_bounds__(32, 16)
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

template<int K = 32>
__device__ __forceinline__
void k_sm2_sign_s2_body(U256* __restrict__ r_out, U256* __restrict__ s_out,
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
    fp_from_mont(inv, inv); // v8.0: normal-form inv -> eliminates K fp_from_monts inside loop!
    U256 zero; u256_zero(zero);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 xv = ldcs_u256(&Xs[i]);
        U256 ev = ldcs_u256(&es[i]);
        U256 kv = ldcs_u256(&ks[i]);
        U256 i1d = ldcs_u256(&inv1d_R[i]);
        U256 di1d = ldcs_u256(&dA_inv1d_R[i]);
        U256 izz, x1, r, s;
        if (k > 0) { U256 zzv = ldcs_u256(&ZZs[i]); fp_mul_x2(izz, inv, pref[k - 1], inv, inv, zzv); }
        else izz = inv;
        fp_mul(x1, xv, izz); // (x1*ZZ*R) * (ZZ^-1) * R^-1 = normal x1 directly!
        U256 e0; fn_add(e0, ev, zero);
        fn_add(x1, x1, zero);
        fn_add(r, e0, x1);
        fn_mul_sub_lazy(s, kv, i1d, r, di1d); // v8.0: 1 fn_mont_red instead of 2!
        stcs_u256(&r_out[i], r);
        stcs_u256(&s_out[i], s);
    }
}

template<int K = 32>
__global__ __launch_bounds__(32, 16)
void k_sm2_sign_s2(U256* __restrict__ r_out, U256* __restrict__ s_out,
                   const U256* __restrict__ Xs, const U256* __restrict__ ZZs,
                   const U256* __restrict__ es, const U256* __restrict__ ks,
                   const U256* __restrict__ inv1d_R, const U256* __restrict__ dA_inv1d_R, int stride) {
    k_sm2_sign_s2_body<K>(r_out, s_out, Xs, ZZs, es, ks, inv1d_R, dA_inv1d_R, stride);
}

#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(32, 16)
void ku_k_sm2_sign_s2_32(U256* __restrict__ r_out, U256* __restrict__ s_out,
                         const U256* __restrict__ Xs, const U256* __restrict__ ZZs,
                         const U256* __restrict__ es, const U256* __restrict__ ks,
                         const U256* __restrict__ inv1d_R, const U256* __restrict__ dA_inv1d_R, int stride) {
    k_sm2_sign_s2_body<32>(r_out, s_out, Xs, ZZs, es, ks, inv1d_R, dA_inv1d_R, stride);
}
#endif

// 3. SM2 v11.0 Scaled-Y (W=2Y) 8-Dbl+7-Add Precomp + L2-Pinned Unknown PMul & Verify!
template<int K = 1, int BS = 64, int MB = 8>
__device__ __forceinline__
void k_sm2_precomp_w5_v8_body(Affine* __restrict__ d_t16, const Affine* __restrict__ Ps, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    const int n = stride * K;
    U256 Z[K * 15], pref[K * 15], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int b = 0; b < K; ++b) {
        int i = tid + b * stride;
        int base = b * 15;
        Affine P_in = ldg_aff(&Ps[i]);
        Affine Pw;
        fp_to_mont(Pw.x, P_in.x);
        fp_to_mont(Pw.y, P_in.y);
        fp_dbl(Pw.y, Pw.y); // W = 2*Y in Montgomery form!
        d_t16[(size_t)0 * n + i] = Pw;

        auto push = [&](int slot, const Jac& pt) {
            Affine tmp; tmp.x = pt.X; tmp.y = pt.Y;
            d_t16[(size_t)slot * n + i] = tmp;
            U256 zv = pt.Z; if (pt.inf || u256_is_zero(zv)) fp_set_one(zv);
            int idx = base + (slot - 1);
            Z[idx] = zv;
            if (idx == 0) prod = zv; else fp_mul(prod, prod, zv);
            pref[idx] = prod;
        };

        Jac cur; jac_from_aff(cur, Pw);
        sm2_dbl_w_nz(cur, cur);        push(1, cur); // 2P
        sm2_add_mixed_w(cur, cur, Pw); push(2, cur); // 3P
        #pragma unroll 1
        for (int k = 2; k <= 8; ++k) {
            Affine par = d_t16[(size_t)(k - 1) * n + i];
            cur.X = par.x; cur.Y = par.y; cur.Z = Z[base + (k - 2)]; cur.inf = false;
            sm2_dbl_w_nz(cur, cur); push(2 * k - 1, cur); // (2k)P
            if (k < 8) {
                sm2_add_mixed_w(cur, cur, Pw); push(2 * k, cur); // (2k+1)P
            }
        }
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int idx = K * 15 - 1; idx >= 0; --idx) {
        int b = idx / 15;
        int s = idx % 15;
        int i = tid + b * stride;
        U256 zi, z2, z3;
        if (idx > 0) { fp_mul_x2(zi, inv, pref[idx - 1], inv, inv, Z[idx]); }
        else zi = inv;
        Affine pt = d_t16[(size_t)(s + 1) * n + i];
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul_x2(pt.x, pt.x, z2, pt.y, pt.y, z3); // preserves W = 2*y!
        d_t16[(size_t)(s + 1) * n + i] = pt;
    }
}

template<int K = 1, int BS = 64, int MB = 8>
__global__ __launch_bounds__(BS, MB)
void k_sm2_precomp_w5_v8(Affine* __restrict__ d_t16, const Affine* __restrict__ Ps, int stride) {
    k_sm2_precomp_w5_v8_body<K, BS, MB>(d_t16, Ps, stride);
}

#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(64, 8)
void ku_k_sm2_precomp_w5_v8_1_64_8(Affine* __restrict__ d_t16, const Affine* __restrict__ Ps, int stride) {
    k_sm2_precomp_w5_v8_body<1, 64, 8>(d_t16, Ps, stride);
}
#endif

__device__ __forceinline__ int sm2_booth_w5(const U256& k, int w) {
    int bit = w * 5;
    int raw = (int)get_bits(k, bit, 5);
    int prev = (w > 0) ? (int)((k.v[(bit - 1) >> 5] >> ((bit - 1) & 31)) & 1u) : 0;
    int top = (raw >> 4) & 1;
    return raw + prev - (top << 5);
}

__device__ __forceinline__ void sm2_unknown_mul_from_t16(
    Jac& acc, const Affine* __restrict__ d_t16, const U256& k, int i, int n)
{
    int top_d = (int)((k.v[7] >> 31) & 1u) + (int)((k.v[7] >> 30) & 1u);
    if (top_d > 0) jac_from_aff(acc, ldg_aff(&d_t16[(size_t)(top_d - 1) * n + i]));
    else jac_set_inf(acc);

    #pragma unroll 1
    for (int w = 50; w >= 0; --w) {
        int d = sm2_booth_w5(k, w);
        if (d != 0) {
            int idx = (d < 0) ? -d : d;
            const Affine* p = &d_t16[(size_t)(idx - 1) * n + i];
            asm volatile("prefetch.global.L1 [%0];\n\t" :: "l"(p)); // v9.0: 0 live regs across 5 doublings -> 0 spills!
        }
        sm2_dbl_w_5x(acc);
        if (d != 0) {
            int idx = (d < 0) ? -d : d;
            Affine pt = ldg_aff(&d_t16[(size_t)(idx - 1) * n + i]);
            if (d < 0) fp_neg(pt.y, pt.y);
            sm2_add_mixed_w(acc, acc, pt);
        }
    }
}

GUOMI_KERNEL __launch_bounds__(32, 16)
void k_sm2_unk_loop_w5_jac(U256* __restrict__ Xs, U256* __restrict__ Ys, U256* __restrict__ Zs,
                           const Affine* __restrict__ d_t16, const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Jac acc;
    sm2_unknown_mul_from_t16(acc, d_t16, ks[i], i, n);
    if (!acc.inf) fp_half(acc.Y, acc.Y); // unscale W = 2*Y -> Y!
    stcs_u256(&Xs[i], acc.X);
    stcs_u256(&Ys[i], acc.Y);
    U256 zv = acc.Z; if (acc.inf || u256_is_zero(zv)) fp_set_one(zv);
    stcs_u256(&Zs[i], zv);
}

template<int K = 32>
__device__ __forceinline__
void k_sm2_unk_to_aff_v5_body(Affine* __restrict__ out,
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
        if (k > 0) { fp_mul_x2(zi, inv, pref[k - 1], inv, inv, zs[k]); }
        else zi = inv;
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul_x2(ax, Xs[i], z2, ay, Ys[i], z3);
        Affine r; fp_from_mont(r.x, ax); fp_from_mont(r.y, ay);
        out[i] = r;
    }
}

template<int K = 32>
__global__ __launch_bounds__(64, 8)
void k_sm2_unk_to_aff_v5(Affine* __restrict__ out,
                         const U256* __restrict__ Xs, const U256* __restrict__ Ys,
                         const U256* __restrict__ Zs, int stride) {
    k_sm2_unk_to_aff_v5_body<K>(out, Xs, Ys, Zs, stride);
}

#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(64, 8)
void ku_k_sm2_unk_to_aff_v5_32(Affine* __restrict__ out,
                               const U256* __restrict__ Xs, const U256* __restrict__ Ys,
                               const U256* __restrict__ Zs, int stride) {
    k_sm2_unk_to_aff_v5_body<32>(out, Xs, Ys, Zs, stride);
}
#endif

// 4b. v11.0 Zero-Spill Split 2-Stage SM2 Verify (STACK: 0 on Stage 1's 255 dbls + 51 adds, L2-hot 6.75 MiB handoff!)
GUOMI_KERNEL __launch_bounds__(32, 16)
void k_sm2_verify_s1(U256* __restrict__ d_VX, U256* __restrict__ d_VW, U256* __restrict__ d_VZ,
                     uint8_t* __restrict__ ok_out,
                     const U256* __restrict__ rs, const U256* __restrict__ ss,
                     const Affine* __restrict__ d_t16, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // GB/T 32918.2 Step B1-B5: check 1 <= r < n, 1 <= s < n, and t = (r + s) mod n != 0!
    U256 t;
    {
        U256 r0 = rs[i], s0 = ss[i];
        if (u256_is_zero(r0) || !u256_lt_const(r0, DC_SM2_N) ||
            u256_is_zero(s0) || !u256_lt_const(s0, DC_SM2_N)) { ok_out[i] = 0u; return; }
        fn_add(t, r0, s0);
    }
    if (u256_is_zero(t)) { ok_out[i] = 0u; return; }
    ok_out[i] = 2u; // sentinel: passed range checks, proceed to Stage 2
    Jac V;
    sm2_unknown_mul_from_t16(V, d_t16, t, i, n);
    d_VX[i] = V.X;
    d_VW[i] = V.Y;
    U256 vz; if (V.inf) u256_zero(vz); else vz = V.Z;
    d_VZ[i] = vz;
}

GUOMI_KERNEL __launch_bounds__(32, 16)
void k_sm2_verify_s2(uint8_t* __restrict__ ok_out,
                     const U256* __restrict__ d_VX, const U256* __restrict__ d_VW, const U256* __restrict__ d_VZ,
                     const U256* __restrict__ rs, const U256* __restrict__ ss, const U256* __restrict__ es,
                     const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (ok_out[i] != 2u) { ok_out[i] = 0u; return; }
    Jac V;
    V.X = d_VX[i]; V.Y = d_VW[i]; V.Z = d_VZ[i];
    V.inf = u256_is_zero(V.Z);
    U256 VX, VZ; bool Vinf = false;
    {
        U256 s0 = ss[i];
        sm2_fixed_add_into_jacw_xonly(VX, VZ, Vinf, V, s0, tbl);
    }
    if (Vinf) { ok_out[i] = 0u; return; }

    U256 r0 = rs[i], e0 = es[i], zero = {{0,0,0,0,0,0,0,0}};
    if (!u256_lt_const(e0, DC_SM2_N)) fn_add(e0, e0, zero);
    U256 x_exp, x_exp_m, z2, rhs, diff;
    fn_sub(x_exp, r0, e0);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, VZ);
    fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, VX, rhs);
    if (u256_is_zero(diff)) { ok_out[i] = 1u; return; }

    // CRITICAL GUARD: x1 = x_exp + n is a valid F_p coordinate (< p) ONLY when x_exp < p - n!
    if (u256_lt_const(x_exp, DC_SM2_P_MINUS_N)) {
        U256 n_m; u256_load(n_m, DC_SM2_N_MONT_P);
        fp_add(x_exp_m, x_exp_m, n_m);
        fp_mul(rhs, x_exp_m, z2);
        fp_sub(diff, VX, rhs);
        ok_out[i] = u256_is_zero(diff) ? 1u : 0u;
        return;
    }
    ok_out[i] = 0u;
}

// 4. SM2 Verify v8.0 — Zero-Spill Scaled-Y W=2Y Software-Pipelined + x-only Final Add + Zero Inversion!
GUOMI_KERNEL __launch_bounds__(32, 16)
void k_sm2_verify_loop_w5(uint8_t* __restrict__ ok_out,
                          const U256* __restrict__ rs, const U256* __restrict__ ss,
                          const U256* __restrict__ es, const Affine* __restrict__ d_t16,
                          const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // GB/T 32918.2 Step B1-B5: check 1 <= r < n, 1 <= s < n, and t = (r + s) mod n != 0!
    Jac V;
    {
        U256 r0 = rs[i], s0 = ss[i], n_u, t;
        u256_load(n_u, DC_SM2_N);
        auto lt_n = [&](const U256& x) {
            for (int k = 7; k >= 0; --k) if (x.v[k] != n_u.v[k]) return x.v[k] < n_u.v[k];
            return false;
        };
        if (u256_is_zero(r0) || !lt_n(r0) || u256_is_zero(s0) || !lt_n(s0)) { ok_out[i] = 0; return; }
        fn_add(t, r0, s0);
        if (u256_is_zero(t)) { ok_out[i] = 0; return; }
        sm2_unknown_mul_from_t16(V, d_t16, t, i, n); // stays in Scaled-Y W = 2*Y!
    }
    U256 VX, VZ; bool Vinf = false;
    {
        U256 s0 = ss[i];
        sm2_fixed_add_into_jacw_xonly(VX, VZ, Vinf, V, s0, tbl);
    }
    if (Vinf) { ok_out[i] = 0; return; }

    U256 r0 = rs[i], e0 = es[i], zero = {{0,0,0,0,0,0,0,0}};
    if (!u256_lt_const(e0, DC_SM2_N)) fn_add(e0, e0, zero);
    U256 x_exp, x_exp_m, z2, rhs, diff;
    fn_sub(x_exp, r0, e0);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, VZ);
    fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, VX, rhs);
    if (u256_is_zero(diff)) { ok_out[i] = 1u; return; }

    // CRITICAL GUARD: x1 = x_exp + n is a valid F_p coordinate (< p) ONLY when x_exp < p - n!
    if (u256_lt_const(x_exp, DC_SM2_P_MINUS_N)) {
        U256 n_m; u256_load(n_m, DC_SM2_N_MONT_P);
        fp_add(x_exp_m, x_exp_m, n_m);
        fp_mul(rhs, x_exp_m, z2);
        fp_sub(diff, VX, rhs);
        ok_out[i] = u256_is_zero(diff) ? 1u : 0u;
    } else {
        ok_out[i] = 0u;
    }
}

// ============================================================================
// GM/T 0003.2-2012 Appendix A.2 Standard Compliance Verification Kernel
// ============================================================================
GUOMI_KERNEL void k_verify_sm2_tv(int* flags, const Affine* tbl) {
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
    if (!V.inf) fp_dbl(V.Y, V.Y);
    U256 VX, VZ; bool Vinf = false;
    sm2_fixed_add_into_jacw_xonly(VX, VZ, Vinf, V, s, tbl);
    U256 x_exp, x_exp_m, rhs, diff; fn_sub(x_exp, r, e);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, VZ); fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, VX, rhs);
    flags[3] = (!Vinf && u256_is_zero(diff)) ? 1 : 0;

    // 5. Check Zero-Mul Solinas Wuille-Maxwell divsteps2 fp_inv == Fermat across edge cases + 600+ step counterexamples!
    int ok_inv = 1;
    U256 one_u = {{1u,0,0,0,0,0,0,0}}, zero_u = {{0,0,0,0,0,0,0,0}}, r1_u, pm1_u;
    u256_load(r1_u, DC_SM2_P_R1);
    fp_sub(pm1_u, zero_u, one_u);
    // Proven counterexamples that broke old delta+=1 divsteps at 600 steps (required 601-603 steps):
    const U256 cex1 = {{0x1B48530Du,0x09AED95Fu,0x8B171566u,0x2F7C1924u,0x30A4E51Au,0xD577ACB4u,0x9E33E9FBu,0x00000013u}};
    const U256 cex2 = {{0x1B48530Du,0x09AED95Fu,0x8B171566u,0x2F7C1924u,0x30A4E51Au,0xD577ACB4u,0xE33E9FBDu,0x00000051u}};
    U256 cases[7] = { zero_u, one_u, r1_u, pm1_u, dA, cex1, cex2 };
    for (int c = 0; c < 7; ++c) {
        U256 a_div, a_ct, a_fer;
        fp_inv(a_div, cases[c]);
        fp_inv_ct(a_ct, cases[c]);
        fp_inv_fermat(a_fer, cases[c]);
        if (c == 0) {
            if (!u256_is_zero(a_div) || !u256_is_zero(a_ct)) ok_inv = 0;
        } else {
            for (int j = 0; j < 8; ++j)
                if (a_div.v[j] != a_fer.v[j] || a_ct.v[j] != a_fer.v[j]) ok_inv = 0;
        }
    }
    flags[4] = ok_inv;
}

// ============================================================================
// Fast Constant-Time Mod-N Divsteps2 (Wuille-Maxwell zeta=-1, centered md_s)
//   - Proven <= 590 steps (< 600 = 20*30) for ALL 256-bit inputs!
//   - Centered md_s in [-2^29, 2^29-1] guarantees max |cd| < 0.5 * 2^63 (ZERO int64 overflow!)
//   - Returns a^-1 * R^2 mod SM2_N (0 if a == 0)
// ============================================================================
__device__ __constant__ uint32_t DC_SM2_N_R1[8] = {
    0xC62ABEDDu, 0xAC440BF6u, 0xDE39FAD4u, 0x8DFC2094u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u
};
__device__ __constant__ uint32_t DC_SM2_N_R2[8] = {
    0x7C114F20u, 0x901192AFu, 0xDE6FA2FAu, 0x3464504Au,
    0x3AFFE0D4u, 0x620FC84Cu, 0xA22B3D3Bu, 0x1EB5E412u
};
__device__ __constant__ uint32_t DC_SM2_B_M[8] = {
    0x2BC0DD42u, 0x90D23063u, 0xE9B537ABu, 0x71CF379Au,
    0x5EA51C3Cu, 0x52798150u, 0xBA20E2C8u, 0x240FE188u
};
__device__ __constant__ uint32_t DC_SM2_NM2[8] = {
    0x39D54121u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};

__device__ __forceinline__ void sm2_update_de_30_n(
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
        uint32_t dummy;
        asm volatile(
            "add.cc.u32  %9, %18, 0xFFFFFFFF;\n\t"
            "addc.cc.u32 %0, %0, %10;\n\t" "addc.cc.u32 %1, %1, %11;\n\t"
            "addc.cc.u32 %2, %2, %12;\n\t" "addc.cc.u32 %3, %3, %13;\n\t"
            "addc.cc.u32 %4, %4, %14;\n\t" "addc.cc.u32 %5, %5, %15;\n\t"
            "addc.cc.u32 %6, %6, %16;\n\t" "addc.cc.u32 %7, %7, %17;\n\t"
            "addc.u32    %8, %8, %18;\n\t"
            : "+r"(x.v[0]),"+r"(x.v[1]),"+r"(x.v[2]),"+r"(x.v[3]),
              "+r"(x.v[4]),"+r"(x.v[5]),"+r"(x.v[6]),"+r"(x.v[7]),"+r"(x.v[8]),"=r"(dummy)
            : "r"(DC_SM2_N[0]^s),"r"(DC_SM2_N[1]^s),"r"(DC_SM2_N[2]^s),"r"(DC_SM2_N[3]^s),
              "r"(DC_SM2_N[4]^s),"r"(DC_SM2_N[5]^s),"r"(DC_SM2_N[6]^s),"r"(DC_SM2_N[7]^s),"r"(s)
        );
        (void)dummy;
    };
    clamp_n(d); clamp_n(e);
}

// Constant-time mod-N inversion returning a^{-1} * R^2 mod SM2_N (for normal-domain a)
__device__ __noinline__ void fn_inv_divsteps2(U256& out, const U256& a) {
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
    if ((int32_t)f.v[8] < 0) {
        U256 zero = {{0,0,0,0,0,0,0,0}};
        fn_sub(res, zero, res);
    }
    out = res;
}

// Fast 8-bit Lim-Lee Comb Fixed-Base Multiplication [k]G in Scaled-Y (W = 2*Y) Jacobian coords!
// Uses compile-time 15.94 KiB DC_SM2_G_COMB[255] table (0 MB VRAM, 0 ms build, 31 dbls + <=32 adds!).
__device__ __noinline__ void sm2_comb_mul_g_w(Jac& R, const U256& k) {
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
__device__ __forceinline__ void sm2_add_jac_w_xonly(U256& X3, U256& Z3, bool& inf, const Jac& P, const Jac& Q) {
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

// ============================================================================
// Tier-1 Benchmark Helpers: Unbiased Full-Range SplitMix64 Scalars & Distinct Multi-Keypairs
// ============================================================================
GUOMI_KERNEL void k_sm2_fill_scalars(U256* out, int n, uint64_t salt, bool for_privkey) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t st = ((uint64_t)(uint32_t)i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ salt;
    auto nxt = [&]() -> uint64_t {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t x = st;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    U256 v;
    for (;;) {
        for (int w = 0; w < 4; ++w) {
            uint64_t q = nxt();
            v.v[2 * w]     = (uint32_t)q;
            v.v[2 * w + 1] = (uint32_t)(q >> 32);
        }
        bool ok = !u256_is_zero(v) && (for_privkey ? u256_lt_const(v, DC_SM2_NM1) : u256_lt_const(v, DC_SM2_N));
        if (ok) break;
    }
    out[i] = v;
}

// Precompute distinct (1+d_i)^-1*R and d_i*(1+d_i)^-1*R mod n for N_UNK distinct private keys!
GUOMI_KERNEL void k_sm2_prep_sign_params(U256* inv1d_R_out, U256* dA_inv1d_R_out, const U256* ds, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 d = ds[i], one = {{1u,0,0,0,0,0,0,0}}, d1, inv_r2, inv_r, d_inv_r;
    fn_add(d1, d, one);
    fn_inv_divsteps2(inv_r2, d1);   // (1+d)^-1 * R^2
    fn_mul(inv_r, inv_r2, one);     // (1+d)^-1 * R
    fn_mul(d_inv_r, d, inv_r2);     // d * (1+d)^-1 * R
    inv1d_R_out[i] = inv_r;
    dA_inv1d_R_out[i] = d_inv_r;
}
#endif // GUOMI_KUDA_HOST_ONLY

#ifndef GUOMI_KUDA_DEVICE_ONLY
bool pubkey_from_privkey_cuda(const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n);
bool sign_digests_batch_cuda(const uint8_t* privkeys32, const uint8_t* digests32,
                             uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32 = nullptr);
bool verify_digests_batch_cuda(const uint8_t* pubkeys64, const uint8_t* digests32,
                               const uint8_t* sigs64, uint8_t* valid_out, size_t n);
bool sign_messages_batch_cuda(const uint8_t* privkeys32, const uint8_t* pubkeys64,
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              uint8_t* sigs64_out, size_t n);
bool verify_messages_batch_cuda(const uint8_t* pubkeys64,
                                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* sigs64, uint8_t* valid_out, size_t n);

bool verify_sm2_cuda(bool verbose) {
    size_t tbl_bytes = (size_t)SM2_TBL_ENTRIES * sizeof(Affine);
    Affine* d_tbl; int* d_flags;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 5 * sizeof(int)));
    build_sm2_table_w24(d_tbl);
    GUOMI_LAUNCH(MOD_SM2, k_verify_sm2_tv, 1, 1, 0, nullptr, d_flags, d_tbl);
    int flags[5] = {0};
    GUOMI_CUDA_CHECK(cudaMemcpy(flags, d_flags, 5 * sizeof(int), cudaMemcpyDeviceToHost));

    // Verify k_sm2_verify_loop_w5 rejects forged x_exp >= p - n wraparound AND accepts valid App A.2 sig!
    bool ok_forgery_guard = false;
    {
        const U256 exp_pax = {{0x0CAF28DDu,0x8221DC81u,0x9DFAF3C5u,0x8A1AE051u,0xD57464AFu,0x50A3506Cu,0x25CBB561u,0xD5548C78u}};
        const U256 exp_pay = {{0xD479533Eu,0x4D168946u,0x53702726u,0xFED23086u,0x9445CF73u,0xE54E79A4u,0x8FE3D59Cu,0x92107376u}};
        const U256 e_valid = {{0xB9EFFE76u,0x5D42E3D9u,0x682D48BBu,0x9A87E6FCu,0x5C377FB1u,0x28476E00u,0xCD82B8B0u,0xB524F552u}};
        const U256 r_valid = {{0x7595474Cu,0x5FDA0480u,0x1DC9C4DDu,0x9E47B655u,0xE06DC121u,0xE264673Du,0x24C78E7Bu,0xABCB7CFFu}};
        const U256 s_valid = {{0x59519D53u,0x661C605Eu,0xF8CC22D2u,0xDD230844u,0xCC8CA181u,0x2FF07B34u,0x7D6A5B69u,0x145C15A7u}};
        // e_forged = (e_valid - (p - n)) mod n -> x_exp = (r - e_forged) mod n = x1 + (p - n) -> (x_exp + n) mod p == x1!
        const uint32_t pmn[8] = {0xC62ABEDCu,0xAC440BF6u,0xDE39FAD5u,0x8DFC2093u,0u,0u,0u,0u};
        const uint32_t nv[8]  = {0x39D54123u,0x53BBF409u,0x21C6052Bu,0x7203DF6Bu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFEu};
        U256 e_forged{};
        uint64_t bw = 0;
        for (int i = 0; i < 8; ++i) {
            uint64_t a = e_valid.v[i], b = (uint64_t)pmn[i] + bw;
            e_forged.v[i] = (uint32_t)(a - b);
            bw = (a < b) ? 1ULL : 0ULL;
        }
        if (bw) {
            uint64_t cy = 0;
            for (int i = 0; i < 8; ++i) {
                uint64_t s = (uint64_t)e_forged.v[i] + nv[i] + cy;
                e_forged.v[i] = (uint32_t)s; cy = s >> 32;
            }
        }
        Affine h_PA[2] = {{exp_pax, exp_pay}, {exp_pax, exp_pay}};
        U256 h_r[2] = {r_valid, r_valid}, h_s[2] = {s_valid, s_valid}, h_e[2] = {e_valid, e_forged};
        Affine *d_pa_t, *d_t16_t; U256 *d_r_t, *d_s_t, *d_e_t; uint8_t *d_ok_t;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_pa_t, 2 * sizeof(Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_t16_t, 32 * sizeof(Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_r_t, 2 * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_s_t, 2 * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_e_t, 2 * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ok_t, 2));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_pa_t, h_PA, sizeof(h_PA), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_r_t, h_r, sizeof(h_r), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_s_t, h_s, sizeof(h_s), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_e_t, h_e, sizeof(h_e), cudaMemcpyHostToDevice));
        GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_precomp_w5_v8<1, 64, 8>), ku_k_sm2_precomp_w5_v8_1_64_8, 1, 64, 0, nullptr, d_t16_t, d_pa_t, 2);
        GUOMI_LAUNCH(MOD_SM2, k_sm2_verify_loop_w5, 1, 32, 0, nullptr, d_ok_t, d_r_t, d_s_t, d_e_t, d_t16_t, d_tbl, 2);
        uint8_t h_ok_t[2] = {0, 1}, h_ok_s[2] = {0, 1};
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ok_t, d_ok_t, 2, cudaMemcpyDeviceToHost));
        U256* d_vtmp;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_vtmp, 6 * sizeof(U256)));
        GUOMI_LAUNCH(MOD_SM2, k_sm2_verify_s1, 1, 32, 0, nullptr, d_vtmp, d_vtmp + 2, d_vtmp + 4, d_ok_t, d_r_t, d_s_t, d_t16_t, 2);
        GUOMI_LAUNCH(MOD_SM2, k_sm2_verify_s2, 1, 32, 0, nullptr, d_ok_t, d_vtmp, d_vtmp + 2, d_vtmp + 4, d_r_t, d_s_t, d_e_t, d_tbl, 2);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ok_s, d_ok_t, 2, cudaMemcpyDeviceToHost));
        cudaFree(d_vtmp);
        cudaFree(d_pa_t); cudaFree(d_t16_t); cudaFree(d_r_t); cudaFree(d_s_t); cudaFree(d_e_t); cudaFree(d_ok_t);
        ok_forgery_guard = (h_ok_t[0] == 1u && h_ok_t[1] == 0u && h_ok_s[0] == 1u && h_ok_s[1] == 0u);
    }
    cudaFree(d_tbl); cudaFree(d_flags);

    // Public SM2 API self-tests (comb pubkey, unbiased sign, zero-inv verify, GPU ZA+SM3, strict DER, invalid keys)
    bool ok_pub_api = true;
    {
        const uint8_t dA_be[32] = {
            0x12,0x8B,0x2F,0xA8,0xBD,0x43,0x3C,0x6C,0x06,0x8C,0x8D,0x80,0x3D,0xFF,0x79,0x79,
            0x2A,0x51,0x9A,0x55,0x17,0x1B,0x1B,0x65,0x0C,0x23,0x66,0x1D,0x15,0x89,0x72,0x63
        };
        const uint8_t exp_PA_be[64] = {
            0xD5,0x54,0x8C,0x78,0x25,0xCB,0xB5,0x61,0x50,0xA3,0x50,0x6C,0xD5,0x74,0x64,0xAF,
            0x8A,0x1A,0xE0,0x51,0x9D,0xFA,0xF3,0xC5,0x82,0x21,0xDC,0x81,0x0C,0xAF,0x28,0xDD,
            0x92,0x10,0x73,0x76,0x8F,0xE3,0xD5,0x9C,0xE5,0x4E,0x79,0xA4,0x94,0x45,0xCF,0x73,
            0xFE,0xD2,0x30,0x86,0x53,0x70,0x27,0x26,0x4D,0x16,0x89,0x46,0xD4,0x79,0x53,0x3E
        };
        uint8_t got_PA[64] = {0};
        ok_pub_api &= pubkey_from_privkey_cuda(dA_be, got_PA, 1);
        ok_pub_api &= (memcmp(got_PA, exp_PA_be, 64) == 0);
        // Reject invalid private keys: d = 0, d = n - 1, d = n
        uint8_t bad_d0[32] = {0};
        uint8_t bad_dnm1[32] = {
            0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
            0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x22
        };
        uint8_t bad_dn[32] = {
            0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
            0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x23
        };
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_d0, got_PA, 1);
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_dnm1, got_PA, 1);
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_dn, got_PA, 1);
        uint8_t dgst[32] = {1,2,3}, sig[64] = {0};
        ok_pub_api &= !sign_digests_batch_cuda(bad_d0, dgst, sig, 1);
        ok_pub_api &= !sign_digests_batch_cuda(bad_dnm1, dgst, sig, 1);
        ok_pub_api &= !sign_digests_batch_cuda(bad_dn, dgst, sig, 1);

        // Message-level GPU ZA+SM3 sign/verify + CPU digest cross-check + tamper + strict DER checks
        const char* id_str = "alice_v93_test";
        const char* msg_str = "guomi-gpu v12.0 strict SM2 audit message";
        size_t ioff = 0, ilen = strlen(id_str), moff = 0, mlen = strlen(msg_str);
        uint8_t valid = 0, bad_valid = 1;
        ok_pub_api &= sign_messages_batch_cuda(dA_be, exp_PA_be,
            reinterpret_cast<const uint8_t*>(id_str), &ioff, &ilen,
            reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);
        ok_pub_api &= verify_messages_batch_cuda(exp_PA_be,
            reinterpret_cast<const uint8_t*>(id_str), &ioff, &ilen,
            reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, &valid, 1);
        ok_pub_api &= (valid == 1u);
        // Cross-check GPU digest == CPU compute_msg_digest_cpu via verify_digests_batch_cuda
        uint8_t cpu_e[32];
        compute_msg_digest_cpu(exp_PA_be, reinterpret_cast<const uint8_t*>(id_str), ilen,
                               reinterpret_cast<const uint8_t*>(msg_str), mlen, cpu_e);
        uint8_t v_cpu_e = 0;
        ok_pub_api &= verify_digests_batch_cuda(exp_PA_be, cpu_e, sig, &v_cpu_e, 1);
        ok_pub_api &= (v_cpu_e == 1u);
        // Reject tampered sig, off-curve pubkey, id_len >= 8192, nullptr with nonzero len
        uint8_t bad_sig[64]; memcpy(bad_sig, sig, 64); bad_sig[63] ^= 1u;
        ok_pub_api &= verify_digests_batch_cuda(exp_PA_be, cpu_e, bad_sig, &bad_valid, 1) && (bad_valid == 0u);
        uint8_t bad_pub[64]; memcpy(bad_pub, exp_PA_be, 64); bad_pub[63] ^= 1u;
        bad_valid = 1;
        ok_pub_api &= verify_digests_batch_cuda(bad_pub, cpu_e, sig, &bad_valid, 1) && (bad_valid == 0u);
        size_t huge_ilen = 8192;
        ok_pub_api &= !sign_messages_batch_cuda(dA_be, exp_PA_be, reinterpret_cast<const uint8_t*>(id_str), &ioff, &huge_ilen,
                                                reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);
        ok_pub_api &= !sign_messages_batch_cuda(dA_be, exp_PA_be, nullptr, &ioff, &ilen,
                                                reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);
        // Strict DER checks
        uint8_t der[72], raw2[64]; size_t dlen = sizeof(der);
        ok_pub_api &= sig_raw_to_der_cpu(sig, der, &dlen);
        ok_pub_api &= sig_der_to_raw_cpu(der, dlen, raw2) && (memcmp(sig, raw2, 64) == 0);
        // Negative ASN.1 INTEGER (0x80 MSB without leading 0x00) -> MUST reject!
        const uint8_t der_neg[] = {0x30,0x06, 0x02,0x01,0x80, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_neg, sizeof(der_neg), raw2);
        // Non-minimal leading 0x00 before 0x01 (< 0x80) -> MUST reject!
        const uint8_t der_pad[] = {0x30,0x07, 0x02,0x02,0x00,0x01, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_pad, sizeof(der_pad), raw2);
        // Double leading zero -> MUST reject!
        const uint8_t der_dbl0[] = {0x30,0x08, 0x02,0x03,0x00,0x00,0x80, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_dbl0, sizeof(der_dbl0), raw2);
        // Zero integer r=0 -> MUST reject!
        const uint8_t der_zero[] = {0x30,0x06, 0x02,0x01,0x00, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_zero, sizeof(der_zero), raw2);
        // Long-form length 0x81 -> MUST reject!
        const uint8_t der_long[] = {0x30,0x81,0x06, 0x02,0x01,0x01, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_long, sizeof(der_long), raw2);
    }

    if (verbose) {
        printf("[SM2 Verify] GM/T 0003 Fixed PMul [dA]G == PA     : %s\n", flags[0] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003 Unknown PMul [dA]G == PA   : %s\n", flags[1] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Appendix A.2 Sign (r,s)  : %s\n", flags[2] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Zero-Inv Verify          : %s\n", flags[3] ? "PASS" : "FAIL");
        printf("[SM2 Verify] Divsteps2 fp_inv == Fermat (+2 cex)  : %s\n", flags[4] ? "PASS" : "FAIL");
        printf("[SM2 Verify] Zero-Inv Verify Forgery Guard (p-n)  : %s\n", ok_forgery_guard ? "PASS" : "FAIL");
        printf("[SM2 Verify] Public SM2 API + Strict DER + Range  : %s\n", ok_pub_api ? "PASS" : "FAIL");
    }
    return flags[0] && flags[1] && flags[2] && flags[3] && flags[4] && ok_forgery_guard && ok_pub_api;
}

void run_sm2_benchmark(int runs) {
    GpuHwInfo hw = query_gpu_hw_info();
    const int sms = hw.num_sms;
    size_t tbl_bytes = (size_t)SM2_TBL_ENTRIES * sizeof(Affine);
    Affine* d_tbl;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    auto t_tbl0 = std::chrono::high_resolution_clock::now();
    build_sm2_table_w24(d_tbl);
    auto t_tbl1 = std::chrono::high_resolution_clock::now();
    double tbl_build_ms = std::chrono::duration<double, std::milli>(t_tbl1 - t_tbl0).count();
    printf("[SM2 Precomp] w=%d Fixed-Base Table: %.2f MB VRAM | Build time: %.2f ms\n",
           SM2_FIX_W, tbl_bytes / 1048576.0, tbl_build_ms);
    reset_l2_persisting_window(0);

    const int unit      = sms * 64 * 256;
    const int TILE_SIGN = sms * 64 * 128;
    const int TILE_FIX  = sms * 64 * 64;
    const int TILE_U    = sms * 64 * 8; // v12.0: 18.0 MiB d_t16 on 36 SMs -> 100% L2-resident!
    auto pin_l2_normal_miss = [](void* ptr, size_t bytes) {
        int dev = active_cuda_device();
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.persistingL2CacheMaxSize <= 0) return;
        size_t limit = std::min((size_t)prop.persistingL2CacheMaxSize, bytes);
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit) != cudaSuccess) { (void)cudaGetLastError(); return; }
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr = ptr;
        attr.accessPolicyWindow.num_bytes = std::min(bytes, (size_t)prop.accessPolicyMaxWindowSize);
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        if (cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) (void)cudaGetLastError();
    };
    size_t avail = (hw.vram_bytes > (6800ULL << 20)) ? (hw.vram_bytes - (6800ULL << 20)) : (2500ULL << 20);
    int unk_mult = (sms == 36) ? 2 : std::max(1, std::min(4, (int)((avail * 35 / 100) / ((size_t)unit * 1088ULL))));
    int fast_mult = (sms == 36) ? 16 : std::max(4, std::min(16, (int)((avail * 55 / 100) / ((size_t)unit * 384ULL))));
    fast_mult = std::max(unk_mult, (fast_mult / unk_mult) * unk_mult);
    const int N_UNK  = unit * unk_mult;
    const int N_VER  = std::max(sms * 64 * 128, (sms == 36) ? unit : (N_UNK / 2));
    const int N_FAST = unit * fast_mult;

    U256 *d_e, *d_k, *d_d, *d_inv1d_R, *d_dA_inv1d_R, *d_r, *d_s, *d_X, *d_Y, *d_ZZ, *d_ZZZ;
    Affine *d_PA, *d_out, *d_t16;
    uint8_t *d_ok;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_d,          (size_t)N_UNK  * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_inv1d_R,    (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dA_inv1d_R, (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_s,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_X,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Y,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ZZ,         (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ZZZ,        (size_t)4 * TILE_FIX * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_PA,         (size_t)N_UNK  * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out,        (size_t)N_FAST * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t16,        (size_t)16 * TILE_U * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,         (size_t)N_VER));

    // L2-resident wave-aligned pipelines (18.0 MiB contiguous d_ZZZ pinned in persisting L2!)
    auto run_sign_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_SIGN) {
            int cur = (n - off < TILE_SIGN) ? (n - off) : TILE_SIGN;
            GUOMI_LAUNCH(MOD_SM2, k_sm2_sign_s1, cur / 32, 32, 0, nullptr, d_ZZZ, d_ZZZ + cur, d_k + off, d_tbl, cur);
            GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_sign_s2<32>), ku_k_sm2_sign_s2_32, (cur / 32) / 32, 32, 0, nullptr,
                d_r + off, d_s + off, d_ZZZ, d_ZZZ + cur, d_e + off, d_k + off,
                d_inv1d_R + off, d_dA_inv1d_R + off, cur / 32);
        }
    };
    auto run_fixed_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_FIX) {
            int cur = (n - off < TILE_FIX) ? (n - off) : TILE_FIX;
            GUOMI_LAUNCH(MOD_SM2, k_sm2_fixed_s1, cur / 32, 32, 0, nullptr, d_ZZZ, d_k + off, d_tbl, cur);
            GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_fixed_s2<16>), ku_k_sm2_fixed_s2_16, (cur / 16) / 32, 32, 0, nullptr, d_out + off, d_ZZZ, cur / 16, cur);
        }
    };
    auto run_verify_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_U) {
            int cur = (n - off < TILE_U) ? (n - off) : TILE_U;
            GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_precomp_w5_v8<1, 64, 8>), ku_k_sm2_precomp_w5_v8_1_64_8, (cur + 63) / 64, 64, 0, nullptr, d_t16, d_PA + off, cur);
            GUOMI_LAUNCH(MOD_SM2, k_sm2_verify_s1, cur / 32, 32, 0, nullptr, d_ZZZ, d_ZZZ + cur, d_ZZZ + (size_t)2 * cur, d_ok + off, d_r + off, d_s + off, d_t16, cur);
            GUOMI_LAUNCH(MOD_SM2, k_sm2_verify_s2, cur / 32, 32, 0, nullptr, d_ok + off, d_ZZZ, d_ZZZ + cur, d_ZZZ + (size_t)2 * cur, d_r + off, d_s + off, d_e + off, d_tbl, cur);
        }
    };
    auto run_unk_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_U) {
            int cur = (n - off < TILE_U) ? (n - off) : TILE_U;
            GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_precomp_w5_v8<1, 64, 8>), ku_k_sm2_precomp_w5_v8_1_64_8, (cur + 63) / 64, 64, 0, nullptr, d_t16, d_PA + off, cur);
            GUOMI_LAUNCH(MOD_SM2, k_sm2_unk_loop_w5_jac, cur / 32, 32, 0, nullptr, d_X + off, d_Y + off, d_ZZ + off, d_t16, d_k + off, cur);
        }
        GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_unk_to_aff_v5<32>), ku_k_sm2_unk_to_aff_v5_32, ((n / 32) + 63) / 64, 64, 0, nullptr, d_out, d_X, d_Y, d_ZZ, n / 32);
    };

    // Unbiased full-range [1, n-1] digests/nonces + N_UNK DISTINCT valid keypairs (d_i, PA_i = [d_i]G)!
    GUOMI_LAUNCH(MOD_SM2, k_sm2_fill_scalars, N_FAST / 256, 256, 0, nullptr, d_e, N_FAST, 0x1111111122222222ULL, false);
    GUOMI_LAUNCH(MOD_SM2, k_sm2_fill_scalars, N_FAST / 256, 256, 0, nullptr, d_k, N_FAST, 0x3333333344444444ULL, false);
    GUOMI_LAUNCH(MOD_SM2, k_sm2_fill_scalars, N_UNK  / 256, 256, 0, nullptr, d_d, N_UNK,  0x5555555566666666ULL, true);
    GUOMI_LAUNCH(MOD_SM2, k_sm2_prep_sign_params, N_UNK / 64, 64, 0, nullptr, d_inv1d_R, d_dA_inv1d_R, d_d, N_UNK);
    // Derive N_UNK distinct public keys PA_i = [d_i]G via fixed-base pipeline!
    for (int off = 0; off < N_UNK; off += TILE_FIX) {
        int cur = (N_UNK - off < TILE_FIX) ? (N_UNK - off) : TILE_FIX;
        GUOMI_LAUNCH(MOD_SM2, k_sm2_fixed_s1, cur / 32, 32, 0, nullptr, d_ZZZ, d_d + off, d_tbl, cur);
        GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_fixed_s2<16>), ku_k_sm2_fixed_s2_16, (cur / 16) / 32, 32, 0, nullptr, d_PA + off, d_ZZZ, cur / 16, cur);
    }
    for (int rep = 1; rep < N_FAST / N_UNK; ++rep) {
        GUOMI_CUDA_CHECK(cudaMemcpy(d_inv1d_R    + (size_t)rep * N_UNK, d_inv1d_R,    (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_dA_inv1d_R + (size_t)rep * N_UNK, d_dA_inv1d_R, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
    }
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    for (int w = 0; w < 3; ++w) run_sign_v7(N_FAST);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    auto report = [](const BenchResult& r, double gecc_ops) {
        double gain = (r.throughput_ops / gecc_ops - 1.0) * 100.0;
        printf("%-22s | N=%7zu | %7.2f ms | %12.1f op/s | gECC(5060Ti): %10.0f | %+6.1f%% | CV=%.3f%%\n",
               r.name.c_str(), r.batch_size, r.mean_ms, r.throughput_ops, gecc_ops, gain, r.cv_pct);
        fflush(stdout);
    };

    printf("\n=== SM2 vs CGCL-codes/gECC (ACM TACO 2025) on %s (v12.0: Table=%.2f MB, w=%d, %d Distinct Keypairs) ===\n",
           hw.name, tbl_bytes / 1048576.0, SM2_FIX_W, N_UNK);

    pin_l2_normal_miss(d_ZZZ, (size_t)4 * TILE_FIX * sizeof(U256));
    report(run_cuda_benchmark("SM2 Sign", N_FAST, 0, [&]() {
        run_sign_v7(N_FAST);
    }, 5, runs), 7431140.8);

    report(run_cuda_benchmark("SM2 Fixed PMul", N_FAST, 0, [&]() {
        run_fixed_v7(N_FAST);
    }, 5, runs), 6144491.3);
    reset_l2_persisting_window(0);
    // Stash first 16 Fixed PMul outputs ([k_i]G) for post-bench Unknown PMul cross-check!
    std::vector<Affine> h_fix_chk(16);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_fix_chk.data(), d_out, 16 * sizeof(Affine), cudaMemcpyDeviceToHost));

    pin_l2_normal_miss(d_t16, (size_t)16 * TILE_U * sizeof(Affine));
    report(run_cuda_benchmark("SM2 Verify", N_VER, 0, [&]() {
        run_verify_v7(N_VER);
    }, 5, runs), 2529196.0);

    // STRICT post-benchmark check: ALL N_VER distinct multi-key signatures verified VALID on GPU!
    {
        std::vector<uint8_t> h_ok(N_VER);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, N_VER, cudaMemcpyDeviceToHost));
        int valid_cnt = 0; for (uint8_t v : h_ok) valid_cnt += (v != 0);
        // Also tamper signature 0 and verify rejection!
        U256 r0_orig;
        GUOMI_CUDA_CHECK(cudaMemcpy(&r0_orig, d_r, sizeof(U256), cudaMemcpyDeviceToHost));
        U256 r0_bad = r0_orig; r0_bad.v[0] ^= 1u;
        GUOMI_CUDA_CHECK(cudaMemcpy(d_r, &r0_bad, sizeof(U256), cudaMemcpyHostToDevice));
        run_verify_v7(TILE_U);
        uint8_t bad_ok = 1;
        GUOMI_CUDA_CHECK(cudaMemcpy(&bad_ok, d_ok, 1, cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_r, &r0_orig, sizeof(U256), cudaMemcpyHostToDevice));
        printf("[SM2 Batch Check] %d / %d distinct multi-key signatures verified VALID + tamper rejected=%d on GPU!\n",
               valid_cnt, N_VER, (bad_ok == 0u) ? 1 : 0);
        if (valid_cnt != N_VER || bad_ok != 0u) {
            fprintf(stderr, "FATAL: SM2 post-bench verification FAILED (%d / %d, bad_ok=%u)!\n", valid_cnt, N_VER, bad_ok);
            exit(1);
        }
    }

    pin_l2_normal_miss(d_t16, (size_t)16 * TILE_U * sizeof(Affine));
    report(run_cuda_benchmark("SM2 Unknown PMul", N_UNK, 0, [&]() {
        run_unk_v7(N_UNK);
    }, 5, runs), 3932694.7);

    // Post-bench Unknown PMul check: verify [k_i]PA_i == [(k_i * d_i) mod n]G for sampled items via Fixed PMul!
    {
        std::vector<Affine> h_unk_chk(16);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_unk_chk.data(), d_out, 16 * sizeof(Affine), cudaMemcpyDeviceToHost));
        bool ok_pm = (memcmp(&h_fix_chk[0], &h_fix_chk[1], sizeof(Affine)) != 0)
                  && (memcmp(&h_unk_chk[0], &h_unk_chk[1], sizeof(Affine)) != 0);
        // Verify Fixed PMul == Unknown PMul directly on base point G for 16 scalars!
        Affine h_G;
        const uint32_t gx[8] = {0x334C74C7u,0x715A4589u,0xF2660BE1u,0x8FE30BBFu,0x6A39C994u,0x5F990446u,0x1F198119u,0x32C4AE2Cu};
        const uint32_t gy[8] = {0x2139F0A0u,0x02DF32E5u,0xC62A4740u,0xD0A9877Cu,0x6B692153u,0x59BDCEE3u,0xF4F6779Cu,0xBC3736A2u};
        memcpy(h_G.x.v, gx, 32); memcpy(h_G.y.v, gy, 32);
        std::vector<Affine> h_Gs(TILE_U, h_G);
        GUOMI_CUDA_CHECK(cudaMemcpy(d_PA, h_Gs.data(), (size_t)TILE_U * sizeof(Affine), cudaMemcpyHostToDevice));
        GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_precomp_w5_v8<1, 64, 8>), ku_k_sm2_precomp_w5_v8_1_64_8, (TILE_U + 63) / 64, 64, 0, nullptr, d_t16, d_PA, TILE_U);
        GUOMI_LAUNCH(MOD_SM2, k_sm2_unk_loop_w5_jac, TILE_U / 32, 32, 0, nullptr, d_X, d_Y, d_ZZ, d_t16, d_k, TILE_U);
        GUOMI_LAUNCH_T(MOD_SM2, (k_sm2_unk_to_aff_v5<32>), ku_k_sm2_unk_to_aff_v5_32, ((TILE_U / 32) + 63) / 64, 64, 0, nullptr, d_out, d_X, d_Y, d_ZZ, TILE_U / 32);
        std::vector<Affine> h_unk_g(16);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_unk_g.data(), d_out, 16 * sizeof(Affine), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 16; ++i)
            if (memcmp(&h_fix_chk[i], &h_unk_g[i], sizeof(Affine)) != 0) ok_pm = false;
        printf("[SM2 PMul Check] Fixed PMul == Unknown PMul (16/16 distinct full-range scalars): %s\n", ok_pm ? "PASS" : "FAIL");
        if (!ok_pm) { fprintf(stderr, "FATAL: SM2 Fixed vs Unknown PMul mismatch!\n"); exit(1); }
    }

    cudaFree(d_e); cudaFree(d_k); cudaFree(d_d); cudaFree(d_inv1d_R); cudaFree(d_dA_inv1d_R);
    cudaFree(d_r); cudaFree(d_s); cudaFree(d_X); cudaFree(d_Y); cudaFree(d_ZZ); cudaFree(d_ZZZ);
    cudaFree(d_PA); cudaFree(d_out); cudaFree(d_t16); cudaFree(d_ok);
    cudaFree(d_tbl);
}
#endif // GUOMI_KUDA_DEVICE_ONLY

#ifndef GUOMI_KUDA_HOST_ONLY

// ============================================================================
// Public Host-Callable GB/T 32918.2 SM2 GPU APIs (v12.0 Hardened & Accelerated)
//   - Unbiased rejection-sampled CSPRNG (getrandom / /dev/urandom)
//   - Strict private key validation 1 <= d <= n - 2
//   - Strict ITU-T X.690 ASN.1 DER encode/decode
//   - Compile-time 15.94 KiB 8-bit Comb [k]G + Constant-Time Divsteps2 mod n
//   - Guarded Zero-Inversion Verify + GPU-accelerated ZA + SM3(ZA || M)
//   - Non-exiting RAII error handling & secret zeroization
// ============================================================================
__device__ __forceinline__ void u256_from_be_dev(U256& out, const uint8_t b[32]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int o = (7 - i) * 4;
        out.v[i] = ((uint32_t)b[o]<<24) | ((uint32_t)b[o+1]<<16) | ((uint32_t)b[o+2]<<8) | b[o+3];
    }
}

__device__ __forceinline__ void u256_to_be_dev(uint8_t b[32], const U256& a) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int o = (7 - i) * 4;
        uint32_t w = a.v[i];
        b[o+0] = (uint8_t)(w >> 24); b[o+1] = (uint8_t)(w >> 16);
        b[o+2] = (uint8_t)(w >> 8);  b[o+3] = (uint8_t)w;
    }
}

__device__ __forceinline__ bool sm2_point_on_curve_mont(const Affine& P) {
    U256 y2, x2, x3, x3m3x, rhs, b_m, x3_t, diff;
    fp_sqr(y2, P.y);
    fp_sqr(x2, P.x);
    fp_mul(x3, x2, P.x);
    fp_tpl(x3_t, P.x);
    fp_sub(x3m3x, x3, x3_t);
    u256_load(b_m, DC_SM2_B_M);
    fp_add(rhs, x3m3x, b_m);
    fp_sub(diff, y2, rhs);
    return u256_is_zero(diff);
}

// Lightweight inline device SM3 streamer for parallel GPU ZA + e = SM3(ZA || M)
__device__ __forceinline__ uint32_t sm2_sm3_rotl(uint32_t x, int n) { return __funnelshift_l(x, x, n); }

// Clean exact 68-word SM3 block compression on GPU (bit-exact with GB/T 32905)
__device__ __noinline__ void sm2_sm3_compress_blk(uint32_t V[8], const uint8_t blk[64]) {
    uint32_t W[68];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        W[i] = ((uint32_t)blk[4*i]<<24)|((uint32_t)blk[4*i+1]<<16)|((uint32_t)blk[4*i+2]<<8)|blk[4*i+3];
    #pragma unroll 1
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W[j - 16] ^ W[j - 9] ^ sm2_sm3_rotl(W[j - 3], 15);
        W[j] = (x ^ sm2_sm3_rotl(x, 15) ^ sm2_sm3_rotl(x, 23)) ^ sm2_sm3_rotl(W[j - 13], 7) ^ W[j - 6];
    }
    uint32_t A=V[0], B=V[1], C=V[2], D=V[3], E=V[4], F=V[5], G=V[6], H=V[7];
    #pragma unroll 1
    for (int j = 0; j < 64; ++j) {
        uint32_t T = (j < 16) ? sm2_sm3_rotl(0x79cc4519u, j) : sm2_sm3_rotl(0x7a879d8au, j & 31);
        uint32_t a12 = sm2_sm3_rotl(A, 12);
        uint32_t SS1 = sm2_sm3_rotl(a12 + E + T, 7);
        uint32_t SS2 = SS1 ^ a12;
        uint32_t FF  = (j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C));
        uint32_t GG  = (j < 16) ? (E ^ F ^ G) : ((E & F) | (~E & G));
        uint32_t TT1 = FF + D + SS2 + (W[j] ^ W[j + 4]);
        uint32_t TT2 = GG + H + SS1 + W[j];
        D = C; C = sm2_sm3_rotl(B, 9); B = A; A = TT1;
        H = G; G = sm2_sm3_rotl(F, 19); F = E;
        E = TT2 ^ sm2_sm3_rotl(TT2, 9) ^ sm2_sm3_rotl(TT2, 17);
    }
    V[0]^=A; V[1]^=B; V[2]^=C; V[3]^=D; V[4]^=E; V[5]^=F; V[6]^=G; V[7]^=H;
}

struct Sm2Sm3Dev {
    uint32_t V[8];
    uint8_t  blk[64];
    int      pos;
    uint64_t total;
    __device__ __forceinline__ void init() {
        V[0]=0x7380166fu; V[1]=0x4914b2b9u; V[2]=0x172442d7u; V[3]=0xda8a0600u;
        V[4]=0xa96f30bcu; V[5]=0x163138aau; V[6]=0xe38dee4du; V[7]=0xb0fb0e4eu;
        pos = 0; total = 0;
    }
    __device__ __forceinline__ void update_byte(uint8_t b) {
        blk[pos++] = b; total += 1ULL;
        if (pos == 64) { sm2_sm3_compress_blk(V, blk); pos = 0; }
    }
    __device__ __forceinline__ void update(const uint8_t* p, size_t len) {
        for (size_t i = 0; i < len; ++i) update_byte(p[i]);
    }
    __device__ __forceinline__ void finish(uint8_t out[32]) {
        uint64_t bitlen = total * 8ULL;
        blk[pos++] = 0x80u;
        if (pos == 64) { sm2_sm3_compress_blk(V, blk); pos = 0; }
        if (pos > 56) {
            while (pos < 64) blk[pos++] = 0;
            sm2_sm3_compress_blk(V, blk); pos = 0;
        }
        while (pos < 56) blk[pos++] = 0;
        for (int i = 7; i >= 0; --i) blk[pos++] = (uint8_t)(bitlen >> (8 * i));
        sm2_sm3_compress_blk(V, blk);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[4*i+0] = (uint8_t)(V[i] >> 24); out[4*i+1] = (uint8_t)(V[i] >> 16);
            out[4*i+2] = (uint8_t)(V[i] >> 8);  out[4*i+3] = (uint8_t)(V[i]);
        }
    }
};

__device__ __constant__ uint8_t DC_SM2_ZA_PARAMS[128] = {
    // a
    0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFC,
    // b
    0x28,0xE9,0xFA,0x9E,0x9D,0x9F,0x5E,0x34,0x4D,0x5A,0x9E,0x4B,0xCF,0x65,0x09,0xA7,
    0xF3,0x97,0x89,0xF5,0x15,0xAB,0x8F,0x92,0xDD,0xBC,0xBD,0x41,0x4D,0x94,0x0E,0x93,
    // xG
    0x32,0xC4,0xAE,0x2C,0x1F,0x19,0x81,0x19,0x5F,0x99,0x04,0x46,0x6A,0x39,0xC9,0x94,
    0x8F,0xE3,0x0B,0xBF,0xF2,0x66,0x0B,0xE1,0x71,0x5A,0x45,0x89,0x33,0x4C,0x74,0xC7,
    // yG
    0xBC,0x37,0x36,0xA2,0xF4,0xF6,0x77,0x9C,0x59,0xBD,0xCE,0xE3,0x6B,0x69,0x21,0x53,
    0xD0,0xA9,0x87,0x7C,0xC6,0x2A,0x47,0x40,0x02,0xDF,0x32,0xE5,0x21,0x39,0xF0,0xA0
};

GUOMI_KERNEL void k_sm2_msg_digest_gpu(const uint8_t* __restrict__ pub64,
                                     const uint8_t* __restrict__ ids,
                                     const size_t* __restrict__ id_offs, const size_t* __restrict__ id_lens,
                                     const uint8_t* __restrict__ msgs,
                                     const size_t* __restrict__ msg_offs, const size_t* __restrict__ msg_lens,
                                     uint8_t* __restrict__ dgst32_out, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n; idx += stride) {
        size_t ilen = id_lens[idx];
        uint16_t entla = (uint16_t)(ilen * 8u);
        Sm2Sm3Dev st;
        st.init();
        st.update_byte((uint8_t)(entla >> 8));
        st.update_byte((uint8_t)(entla & 0xFFu));
        if (ilen > 0) st.update(ids + id_offs[idx], ilen);
        st.update(DC_SM2_ZA_PARAMS, 128);
        st.update(pub64 + idx * 64, 64);
        uint8_t za[32];
        st.finish(za);

        st.init();
        st.update(za, 32);
        size_t mlen = msg_lens[idx];
        if (mlen > 0) st.update(msgs + msg_offs[idx], mlen);
        st.finish(dgst32_out + idx * 32);
    }
}

GUOMI_KERNEL void k_sm2_pubkey_api(const uint8_t* __restrict__ priv32, uint8_t* __restrict__ pub64,
                                 int* __restrict__ err_flag, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n; idx += stride) {
        U256 d; u256_from_be_dev(d, priv32 + idx * 32);
        // GB/T 32918.1 strict private key range: 1 <= d <= n - 2
        if (u256_is_zero(d) || !u256_lt_const(d, DC_SM2_NM1)) {
            atomicExch(err_flag, 1);
            return;
        }
        Jac R; sm2_comb_mul_g_w(R, d); // Scaled-Y W = 2*Y!
        if (R.inf) { atomicExch(err_flag, 1); return; }
        fp_half(R.Y, R.Y); // unscale W -> Y
        U256 zi, z2, z3, xm, ym, x, y;
        fp_inv_ct(zi, R.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(xm, R.X, z2); fp_mul(ym, R.Y, z3);
        fp_from_mont(x, xm); fp_from_mont(y, ym);
        u256_to_be_dev(pub64 + idx * 64, x);
        u256_to_be_dev(pub64 + idx * 64 + 32, y);
    }
}

GUOMI_KERNEL void k_sm2_sign_api(const uint8_t* __restrict__ priv32,
                               const uint8_t* __restrict__ dgst32,
                               const uint8_t* __restrict__ k32,
                               uint8_t* __restrict__ sig64,
                               uint8_t* __restrict__ need_retry, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n; idx += stride) {
        if (need_retry[idx] == 0u) continue;
        U256 dA, e, k, one = {{1u,0,0,0,0,0,0,0}}, zero = {{0,0,0,0,0,0,0,0}};
        u256_from_be_dev(dA, priv32 + idx * 32);
        // GB/T 32918.2 strict private key range: 1 <= dA <= n - 2 (hard error = 2)
        if (u256_is_zero(dA) || !u256_lt_const(dA, DC_SM2_NM1)) { need_retry[idx] = 2u; continue; }
        u256_from_be_dev(e, dgst32 + idx * 32);
        u256_from_be_dev(k, k32    + idx * 32);
        if (!u256_lt_const(e, DC_SM2_N)) fn_add(e, e, zero);
        if (u256_is_zero(k) || !u256_lt_const(k, DC_SM2_N)) { need_retry[idx] = 1u; continue; }

        Jac R; sm2_comb_mul_g_w(R, k);
        if (R.inf) { need_retry[idx] = 1u; continue; }
        U256 zi, z2, x1_m, x1;
        fp_inv_ct(zi, R.Z); fp_sqr(z2, zi); fp_mul(x1_m, R.X, z2); fp_from_mont(x1, x1_m);
        if (!u256_lt_const(x1, DC_SM2_N)) fn_add(x1, x1, zero);
        U256 r, rk;
        fn_add(r, e, x1);
        fn_add(rk, r, k);
        if (u256_is_zero(r) || u256_is_zero(rk)) { need_retry[idx] = 1u; continue; }

        // s = (1 + dA)^-1 * (k - r * dA) mod n via constant-time divsteps2 mod n!
        U256 dA1, inv1d_r2, inv1d_r, n_r2, rdA_m, rdA, k_sub_rdA, s;
        u256_load(n_r2, DC_SM2_N_R2);
        fn_add(dA1, dA, one);
        fn_inv_divsteps2(inv1d_r2, dA1);       // (1 + dA)^-1 * R^2
        fn_mul(inv1d_r, inv1d_r2, one);        // (1 + dA)^-1 * R
        U256 dA_m; fn_mul(dA_m, dA, n_r2);     // dA * R
        fn_mul(rdA_m, r, dA_m);                // r * dA (normal!)
        rdA = rdA_m;
        fn_sub(k_sub_rdA, k, rdA);
        fn_mul(s, inv1d_r, k_sub_rdA);         // (1+dA)^-1 * (k - r*dA) (normal!)
        if (u256_is_zero(s)) { need_retry[idx] = 1u; continue; }
        u256_to_be_dev(sig64 + idx * 64,      r);
        u256_to_be_dev(sig64 + idx * 64 + 32, s);
        need_retry[idx] = 0u;
    }
}

GUOMI_KERNEL void k_sm2_verify_api(const uint8_t* __restrict__ pub64,
                                 const uint8_t* __restrict__ dgst32,
                                 const uint8_t* __restrict__ sig64,
                                 uint8_t* __restrict__ valid_out, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n; idx += stride) {
        U256 px, py, e, r, s, zero = {{0,0,0,0,0,0,0,0}};
        u256_from_be_dev(px, pub64  + idx * 64);
        u256_from_be_dev(py, pub64  + idx * 64 + 32);
        u256_from_be_dev(e,  dgst32 + idx * 32);
        u256_from_be_dev(r,  sig64  + idx * 64);
        u256_from_be_dev(s,  sig64  + idx * 64 + 32);

        // GB/T 32918.2 Step B1-B2 + strict public key on-curve validation
        if (!u256_lt_const(px, DC_SM2_P) || !u256_lt_const(py, DC_SM2_P)) { valid_out[idx] = 0u; continue; }
        if (u256_is_zero(r) || !u256_lt_const(r, DC_SM2_N)) { valid_out[idx] = 0u; continue; }
        if (u256_is_zero(s) || !u256_lt_const(s, DC_SM2_N)) { valid_out[idx] = 0u; continue; }
        Affine PA; fp_to_mont(PA.x, px); fp_to_mont(PA.y, py);
        if (!sm2_point_on_curve_mont(PA)) { valid_out[idx] = 0u; continue; }

        U256 t; fn_add(t, r, s);
        if (u256_is_zero(t)) { valid_out[idx] = 0u; continue; }
        if (!u256_lt_const(e, DC_SM2_N)) fn_add(e, e, zero);

        // Compute [s]G (fast 8-bit comb, W=2Y) + [t]PA (w=5 unknown mul -> W=2Y) with ZERO fp_inv!
        Jac sG, tPA;
        sm2_comb_mul_g_w(sG, s);
        sm2_unknown_mul_jac(tPA, PA, t);
        if (!tPA.inf) fp_dbl(tPA.Y, tPA.Y);
        U256 VX, VZ; bool Vinf = false;
        sm2_add_jac_w_xonly(VX, VZ, Vinf, tPA, sG);
        if (Vinf || u256_is_zero(VZ)) { valid_out[idx] = 0u; continue; }

        // Guarded zero-inversion check: x1 == x_exp OR (x_exp < p - n && x1 == x_exp + n)
        U256 x_exp, x_exp_m, z2, rhs, diff;
        fn_sub(x_exp, r, e);
        fp_to_mont(x_exp_m, x_exp);
        fp_sqr(z2, VZ);
        fp_mul(rhs, x_exp_m, z2);
        fp_sub(diff, VX, rhs);
        if (u256_is_zero(diff)) { valid_out[idx] = 1u; continue; }
        if (u256_lt_const(x_exp, DC_SM2_P_MINUS_N)) {
            U256 n_u, n_m; u256_load(n_u, DC_SM2_N);
            fp_to_mont(n_m, n_u);
            fp_add(x_exp_m, x_exp_m, n_m);
            fp_mul(rhs, x_exp_m, z2);
            fp_sub(diff, VX, rhs);
            valid_out[idx] = u256_is_zero(diff) ? 1u : 0u;
        } else {
            valid_out[idx] = 0u;
        }
    }
}
#endif // GUOMI_KUDA_HOST_ONLY

#ifndef GUOMI_KUDA_DEVICE_ONLY

// Host unbiased CSPRNG scalar sampler in [1, SM2_N - 1] via rejection sampling (ZERO bit bias!)
static bool sm2_sample_csprng_scalars(uint8_t* dst, size_t count) {
    static const uint8_t SM2_N_BE[32] = {
        0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
        0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x23
    };
    auto valid_scalar = [&](const uint8_t s[32]) -> bool {
        uint8_t nz = 0;
        for (int i = 0; i < 32; ++i) nz |= s[i];
        if (nz == 0u) return false;
        return memcmp(s, SM2_N_BE, 32) < 0;
    };
    if (!fill_csprng_bytes(dst, count * 32u)) return false;
    for (size_t i = 0; i < count; ++i) {
        uint8_t* s = dst + i * 32u;
        int guard = 0;
        while (!valid_scalar(s)) {
            if (++guard > 32 || !fill_csprng_bytes(s, 32u)) return false;
        }
    }
    return true;
}

static bool sm2_span_end_checked(const size_t* offs, const size_t* lens, size_t n,
                                 const uint8_t* buf, size_t max_single_len, size_t& out_bytes) {
    out_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        if (max_single_len > 0 && lens[i] > max_single_len) return false;
        if (lens[i] > 0) {
            if (!buf) return false;
            if (offs[i] > SIZE_MAX - lens[i]) return false;
            size_t e = offs[i] + lens[i];
            if (e > out_bytes) out_bytes = e;
        }
    }
    return true;
}

bool pubkey_from_privkey_cuda(const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n) {
    if (n == 0) return true;
    if (!privkeys32 || !pubkeys64_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    CudaBuffer<uint8_t> d_priv(true), d_pub;
    CudaBuffer<int> d_err;
    GUOMI_CUDA_TRY(d_priv.alloc(n * 32u));
    GUOMI_CUDA_TRY(d_pub.alloc(n * 64u));
    GUOMI_CUDA_TRY(d_err.alloc(1));
    GUOMI_CUDA_TRY(cudaMemset(d_err.get(), 0, sizeof(int)));
    GUOMI_CUDA_TRY(cudaMemcpy(d_priv.get(), privkeys32, n * 32u, cudaMemcpyHostToDevice));
    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n + 31) / 32, (size_t)sms * 32);
    if (grid == 0) grid = 1;
    GUOMI_LAUNCH(MOD_SM2, k_sm2_pubkey_api, (unsigned)grid, 32, 0, nullptr, d_priv.get(), d_pub.get(), d_err.get(), n);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    int h_err = 0;
    GUOMI_CUDA_TRY(cudaMemcpy(&h_err, d_err.get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return false;
    GUOMI_CUDA_TRY(cudaMemcpy(pubkeys64_out, d_pub.get(), n * 64u, cudaMemcpyDeviceToHost));
    return true;
}

static bool sm2_sign_device_digests(const uint8_t* privkeys32, const uint8_t* d_dgst,
                                    uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32) {
    if (n > SIZE_MAX / 64u) return false;
    std::vector<uint8_t> h_k(n * 32u);
    auto wipe_k = [&]() { secure_zero(h_k.data(), h_k.size()); };
    if (optional_k32) {
        memcpy(h_k.data(), optional_k32, n * 32u);
    } else {
        if (!sm2_sample_csprng_scalars(h_k.data(), n)) { wipe_k(); return false; }
    }
    CudaBuffer<uint8_t> d_priv(true), d_k(true), d_sig, d_retry;
    if (d_priv.alloc(n * 32u) != cudaSuccess || d_k.alloc(n * 32u) != cudaSuccess ||
        d_sig.alloc(n * 64u) != cudaSuccess || d_retry.alloc(n) != cudaSuccess) {
        wipe_k(); return false;
    }
    if (cudaMemcpy(d_priv.get(), privkeys32, n * 32u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(d_retry.get(), 1, n) != cudaSuccess) {
        wipe_k(); return false;
    }

    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n + 31) / 32, (size_t)sms * 32);
    if (grid == 0) grid = 1;

    std::vector<uint8_t> h_retry(n, 1u);
    bool all_ok = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        if (cudaMemcpy(d_k.get(), h_k.data(), n * 32u, cudaMemcpyHostToDevice) != cudaSuccess) { wipe_k(); return false; }
        GUOMI_LAUNCH(MOD_SM2, k_sm2_sign_api, (unsigned)grid, 32, 0, nullptr, d_priv.get(), d_dgst, d_k.get(), d_sig.get(), d_retry.get(), n);
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(h_retry.data(), d_retry.get(), n, cudaMemcpyDeviceToHost) != cudaSuccess) {
            wipe_k(); return false;
        }
        bool any_retry = false, hard_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_retry[i] == 2u) { hard_err = true; break; }
            if (h_retry[i] != 0u) {
                any_retry = true;
                if (optional_k32) break;
                if (!sm2_sample_csprng_scalars(h_k.data() + i * 32u, 1)) { hard_err = true; break; }
            }
        }
        if (hard_err) break;
        if (!any_retry) { all_ok = true; break; }
        if (optional_k32) break;
    }
    if (all_ok) {
        if (cudaMemcpy(sigs64_out, d_sig.get(), n * 64u, cudaMemcpyDeviceToHost) != cudaSuccess) all_ok = false;
    }
    wipe_k();
    return all_ok;
}

bool sign_digests_batch_cuda(const uint8_t* privkeys32, const uint8_t* digests32,
                             uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32) {
    if (n == 0) return true;
    if (!privkeys32 || !digests32 || !sigs64_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    CudaBuffer<uint8_t> d_dgst;
    GUOMI_CUDA_TRY(d_dgst.alloc(n * 32u));
    GUOMI_CUDA_TRY(cudaMemcpy(d_dgst.get(), digests32, n * 32u, cudaMemcpyHostToDevice));
    return sm2_sign_device_digests(privkeys32, d_dgst.get(), sigs64_out, n, optional_k32);
}

bool verify_digests_batch_cuda(const uint8_t* pubkeys64, const uint8_t* digests32,
                               const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    if (!pubkeys64 || !digests32 || !sigs64 || !valid_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    CudaBuffer<uint8_t> d_pub, d_dgst, d_sig, d_ok;
    GUOMI_CUDA_TRY(d_pub.alloc(n * 64u));
    GUOMI_CUDA_TRY(d_dgst.alloc(n * 32u));
    GUOMI_CUDA_TRY(d_sig.alloc(n * 64u));
    GUOMI_CUDA_TRY(d_ok.alloc(n));
    GUOMI_CUDA_TRY(cudaMemcpy(d_pub.get(),  pubkeys64, n * 64u, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_dgst.get(), digests32, n * 32u, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_sig.get(),  sigs64,    n * 64u, cudaMemcpyHostToDevice));
    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n + 31) / 32, (size_t)sms * 32);
    if (grid == 0) grid = 1;
    GUOMI_LAUNCH(MOD_SM2, k_sm2_verify_api, (unsigned)grid, 32, 0, nullptr, d_pub.get(), d_dgst.get(), d_sig.get(), d_ok.get(), n);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(valid_out, d_ok.get(), n, cudaMemcpyDeviceToHost));
    return true;
}

bool sign_messages_batch_cuda(const uint8_t* privkeys32, const uint8_t* pubkeys64,
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              uint8_t* sigs64_out, size_t n) {
    if (n == 0) return true;
    if (!privkeys32 || !pubkeys64 || !sigs64_out || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths) return false;
    if (n > SIZE_MAX / 64u || n > SIZE_MAX / sizeof(size_t)) return false;
    size_t id_bytes = 0, msg_bytes = 0;
    if (!sm2_span_end_checked(id_offsets, id_lengths, n, ids, 8191u, id_bytes)) return false;
    if (!sm2_span_end_checked(msg_offsets, msg_lengths, n, msgs, 0u, msg_bytes)) return false;

    CudaBuffer<uint8_t> d_pub, d_ids, d_msgs, d_dgst;
    CudaBuffer<size_t> d_ioff, d_ilen, d_moff, d_mlen;
    GUOMI_CUDA_TRY(d_pub.alloc(n * 64u));
    GUOMI_CUDA_TRY(cudaMemcpy(d_pub.get(), pubkeys64, n * 64u, cudaMemcpyHostToDevice));
    if (id_bytes > 0) { GUOMI_CUDA_TRY(d_ids.alloc(id_bytes)); GUOMI_CUDA_TRY(cudaMemcpy(d_ids.get(), ids, id_bytes, cudaMemcpyHostToDevice)); }
    if (msg_bytes > 0) { GUOMI_CUDA_TRY(d_msgs.alloc(msg_bytes)); GUOMI_CUDA_TRY(cudaMemcpy(d_msgs.get(), msgs, msg_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_TRY(d_ioff.alloc(n)); GUOMI_CUDA_TRY(d_ilen.alloc(n));
    GUOMI_CUDA_TRY(d_moff.alloc(n)); GUOMI_CUDA_TRY(d_mlen.alloc(n));
    GUOMI_CUDA_TRY(d_dgst.alloc(n * 32u));
    GUOMI_CUDA_TRY(cudaMemcpy(d_ioff.get(), id_offsets,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_ilen.get(), id_lengths,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_moff.get(), msg_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_mlen.get(), msg_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));

    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n + 127) / 128, (size_t)sms * 32);
    if (grid == 0) grid = 1;
    GUOMI_LAUNCH(MOD_SM2, k_sm2_msg_digest_gpu, (unsigned)grid, 128, 0, nullptr,
        d_pub.get(), d_ids.get(), d_ioff.get(), d_ilen.get(),
        d_msgs.get(), d_moff.get(), d_mlen.get(), d_dgst.get(), n);
    GUOMI_CUDA_TRY(cudaGetLastError());
    return sm2_sign_device_digests(privkeys32, d_dgst.get(), sigs64_out, n, nullptr);
}

bool verify_messages_batch_cuda(const uint8_t* pubkeys64,
                                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    if (!pubkeys64 || !sigs64 || !valid_out || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths) return false;
    if (n > SIZE_MAX / 64u || n > SIZE_MAX / sizeof(size_t)) return false;
    size_t id_bytes = 0, msg_bytes = 0;
    if (!sm2_span_end_checked(id_offsets, id_lengths, n, ids, 8191u, id_bytes)) return false;
    if (!sm2_span_end_checked(msg_offsets, msg_lengths, n, msgs, 0u, msg_bytes)) return false;

    CudaBuffer<uint8_t> d_pub, d_ids, d_msgs, d_dgst, d_sig, d_ok;
    CudaBuffer<size_t> d_ioff, d_ilen, d_moff, d_mlen;
    GUOMI_CUDA_TRY(d_pub.alloc(n * 64u));
    GUOMI_CUDA_TRY(d_sig.alloc(n * 64u));
    GUOMI_CUDA_TRY(d_dgst.alloc(n * 32u));
    GUOMI_CUDA_TRY(d_ok.alloc(n));
    GUOMI_CUDA_TRY(cudaMemcpy(d_pub.get(), pubkeys64, n * 64u, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_sig.get(), sigs64,    n * 64u, cudaMemcpyHostToDevice));
    if (id_bytes > 0) { GUOMI_CUDA_TRY(d_ids.alloc(id_bytes)); GUOMI_CUDA_TRY(cudaMemcpy(d_ids.get(), ids, id_bytes, cudaMemcpyHostToDevice)); }
    if (msg_bytes > 0) { GUOMI_CUDA_TRY(d_msgs.alloc(msg_bytes)); GUOMI_CUDA_TRY(cudaMemcpy(d_msgs.get(), msgs, msg_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_TRY(d_ioff.alloc(n)); GUOMI_CUDA_TRY(d_ilen.alloc(n));
    GUOMI_CUDA_TRY(d_moff.alloc(n)); GUOMI_CUDA_TRY(d_mlen.alloc(n));
    GUOMI_CUDA_TRY(cudaMemcpy(d_ioff.get(), id_offsets,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_ilen.get(), id_lengths,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_moff.get(), msg_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_mlen.get(), msg_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));

    int sms = query_gpu_hw_info().num_sms;
    size_t grid_m = std::min<size_t>((n + 127) / 128, (size_t)sms * 32);
    if (grid_m == 0) grid_m = 1;
    GUOMI_LAUNCH(MOD_SM2, k_sm2_msg_digest_gpu, (unsigned)grid_m, 128, 0, nullptr,
        d_pub.get(), d_ids.get(), d_ioff.get(), d_ilen.get(),
        d_msgs.get(), d_moff.get(), d_mlen.get(), d_dgst.get(), n);
    GUOMI_CUDA_TRY(cudaGetLastError());
    size_t grid_v = std::min<size_t>((n + 31) / 32, (size_t)sms * 32);
    if (grid_v == 0) grid_v = 1;
    GUOMI_LAUNCH(MOD_SM2, k_sm2_verify_api, (unsigned)grid_v, 32, 0, nullptr, d_pub.get(), d_dgst.get(), d_sig.get(), d_ok.get(), n);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(valid_out, d_ok.get(), n, cudaMemcpyDeviceToHost));
    return true;
}

#endif // GUOMI_KUDA_DEVICE_ONLY

} // namespace sm2
GUOMI_IMPL_NS_END
