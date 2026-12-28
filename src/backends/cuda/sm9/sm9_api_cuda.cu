#include "guomi_gpu/sm9.h"
#include "sm9_curve.cuh"
#include "sm9_window_bases.cuh"
#ifdef GUOMI_SM9_P1_W8
#include "sm9_p1_w8.cuh"
#endif
#include "sm9_public_pairing.h"
#include "sm9_small_pairing.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
#include "core/cuda_transfer_team.h"
#endif
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

namespace guomi {
namespace sm9 {

// ============================================================================
// Device Serialization, Subgroup Checks, Constant-Time Affine & Fast Tier-3 Tables
// (GB/T 38635.2 / GmSSL 3.x Wire Bytes)
// ============================================================================
__device__ __forceinline__ void sm9_u256_from_be(U256& out, const uint8_t b[32]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int o = (7 - i) * 4;
        out.v[i] = ((uint32_t)b[o]<<24) | ((uint32_t)b[o+1]<<16) | ((uint32_t)b[o+2]<<8) | b[o+3];
    }
}

__device__ __forceinline__ void sm9_u256_to_be(uint8_t b[32], const U256& a) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int o = (7 - i) * 4;
        uint32_t w = a.v[i];
        b[o+0] = (uint8_t)(w >> 24); b[o+1] = (uint8_t)(w >> 16);
        b[o+2] = (uint8_t)(w >> 8);  b[o+3] = (uint8_t)w;
    }
}

__device__ __forceinline__ bool sm9_u256_lt_const(const U256& a, const uint32_t c[8]) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] != c[i]) return a.v[i] < c[i];
    }
    return false;
}

__device__ __forceinline__ void g1_to_affine_ct(G1Affine& out, const G1Jac& P) {
    if (P.inf) { u256_zero(out.x); u256_zero(out.y); return; }
    U256 zinv, zinv2, zinv3;
    fp_inv_ct(zinv, P.Z);
    fp_sqr(zinv2, zinv);
    fp_mul(zinv3, zinv2, zinv);
    fp_mul(out.x, P.X, zinv2);
    fp_mul(out.y, P.Y, zinv3);
}

__device__ __forceinline__ void g2_to_affine_ct(G2Affine& out, const G2Jac& P) {
    if (P.inf) { fp2_zero(out.x); fp2_zero(out.y); return; }
    U256 t0, t1, norm, ninv;
    fp_sqr(t0, P.Z.c0);
    fp_sqr(t1, P.Z.c1);
    fp_dbl(t1, t1);
    fp_add(norm, t0, t1);
    fp_inv_ct(ninv, norm);
    Fp2 zinv, zinv2, zinv3;
    fp_mul(zinv.c0, P.Z.c0, ninv);
    fp_mul(t0, P.Z.c1, ninv);
    fp_neg(zinv.c1, t0);
    fp2_sqr_in(zinv2, zinv);
    fp2_mul_in(zinv3, zinv2, zinv);
    fp2_mul_in(out.x, P.X, zinv2);
    fp2_mul_in(out.y, P.Y, zinv3);
}

__device__ __forceinline__ void g1_to_bytes65(uint8_t out[65], const G1Affine& P_m) {
    U256 x, y; fp_from_mont(x, P_m.x); fp_from_mont(y, P_m.y);
    out[0] = 0x04u;
    sm9_u256_to_be(out + 1, x);
    sm9_u256_to_be(out + 33, y);
}

__device__ __forceinline__ bool g1_from_bytes65_checked(G1Affine& P_m, const uint8_t in[65]) {
    if (in[0] != 0x04u) return false;
    U256 x, y;
    sm9_u256_from_be(x, in + 1);
    sm9_u256_from_be(y, in + 33);
    if (!sm9_u256_lt_const(x, DC_Q) || !sm9_u256_lt_const(y, DC_Q)) return false;
    fp_to_mont(P_m.x, x);
    fp_to_mont(P_m.y, y);
    // Check y^2 == x^3 + 5 (mod q). E(Fq) has prime order N (cofactor 1), so on-curve => in G1.
    U256 y2, x2, x3, five_n = {{5u,0,0,0,0,0,0,0}}, five_m, rhs, diff;
    fp_sqr(y2, P_m.y);
    fp_sqr(x2, P_m.x);
    fp_mul(x3, x2, P_m.x);
    fp_to_mont(five_m, five_n);
    fp_add(rhs, x3, five_m);
    fp_sub(diff, y2, rhs);
    return u256_is_zero(diff);
}

__device__ __forceinline__ void g2_to_bytes129(uint8_t out[129], const G2Affine& Q_m) {
    U256 x1, x0, y1, y0;
    fp_from_mont(x1, Q_m.x.c1); fp_from_mont(x0, Q_m.x.c0);
    fp_from_mont(y1, Q_m.y.c1); fp_from_mont(y0, Q_m.y.c0);
    out[0] = 0x04u;
    sm9_u256_to_be(out + 1,  x1);
    sm9_u256_to_be(out + 33, x0);
    sm9_u256_to_be(out + 65, y1);
    sm9_u256_to_be(out + 97, y0);
}

// Two adjacent lanes duplicate the same Jacobian state and share each
// pair of independent operations in a scaled-Y doubling. Each exchange
// has an explicit two-lane mask, so other points may fail validation.
__device__ __forceinline__ Fp2 subgroup_lane(const Fp2& v, unsigned lane) {
    const unsigned mask = 3u << (threadIdx.x & 30);
    Fp2 t;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        t.c0.v[j] = __shfl_sync(mask, v.c0.v[j], lane, 2);
        t.c1.v[j] = __shfl_sync(mask, v.c1.v[j], lane, 2);
    }
    return t;
}

// P.Y stores 2Y on both input and output (as in g2w_dbl_lo_in).
__device__ __forceinline__ void subgroup_dbl(G2Jac& P) {
    if (P.inf || fp2_is_zero(P.Y)) { g2_set_inf(P); return; }
    const bool second = threadIdx.x & 1;
    Fp2 a, b, tmp;
    fp2_sqr_in(tmp, second ? P.Y : P.X);
    const Fp2 A = subgroup_lane(tmp, 0);
    const Fp2 B = subgroup_lane(tmp, 1);
    fp2_mul_in(tmp, second ? P.Y : P.X, second ? P.Z : B);
    const Fp2 S = subgroup_lane(tmp, 0);
    P.Z = subgroup_lane(tmp, 1);
    fp2_tpl(a, A);
    fp2_sqr_in(tmp, second ? B : a);
    const Fp2 E2 = subgroup_lane(tmp, 0);
    const Fp2 B2 = subgroup_lane(tmp, 1);
    fp2_dbl(b, S); fp2_sub(P.X, E2, b);
    fp2_sub(b, S, P.X); fp2_dbl(a, a);
    fp2_mul_in(tmp, a, b); fp2_sub(P.Y, tmp, B2);
}

// Fast exact Frobenius G2 subgroup membership check on E'(Fp2):
//   [2t](Q + psi^2(Q)) + Q + psi^3(Q) == O   (2t = 0xC000000000B1F314, HW = 14)
// Proven exact kernel: Norm(R(psi)) = 0 (mod N) and gcd(Norm(R(psi)) / N, h2) == 1.
template<bool Duo>
__device__ __noinline__ bool g2_is_in_subgroup(const G2Affine& Q) {
    G2Affine Q2, Q3;
    g2_frob2(Q2, Q);
    g2_frob3(Q3, Q);

    G2Jac s0;
    g2_from_affine(s0, Q);
    g2_add_mixed_in(s0, s0, Q2);

    G2Jac acc;
    if (s0.inf) {
        g2_set_inf(acc);
    } else {
        G2Affine s0a;
        g2_to_affine(s0a, s0);
        constexpr uint64_t TWO_T = 0xC000000000B1F314ULL; // bit 63 is 1
        g2_from_affine(acc, s0a);
        if constexpr (Duo) fp2_dbl(acc.Y, acc.Y);
        #pragma unroll 1
        for (int bit = 62; bit >= 0; --bit) {
            if constexpr (Duo) subgroup_dbl(acc);
            else g2_dbl_in(acc, acc);
            if ((TWO_T >> bit) & 1ULL) {
                if constexpr (Duo) fp2_half(acc.Y, acc.Y);
                g2_add_mixed_in(acc, acc, s0a);
                if constexpr (Duo) fp2_dbl(acc.Y, acc.Y);
            }
        }
        if constexpr (Duo) fp2_half(acc.Y, acc.Y);
    }
    g2_add_mixed_in(acc, acc, Q);
    g2_add_mixed_in(acc, acc, Q3);
    return acc.inf;
}

template<bool Duo = false>
__device__ __forceinline__ bool g2_from_bytes129_checked(G2Affine& Q_m, const uint8_t in[129]) {
    if (in[0] != 0x04u) return false;
    U256 x1, x0, y1, y0;
    sm9_u256_from_be(x1, in + 1);  sm9_u256_from_be(x0, in + 33);
    sm9_u256_from_be(y1, in + 65); sm9_u256_from_be(y0, in + 97);
    if (!sm9_u256_lt_const(x1, DC_Q) || !sm9_u256_lt_const(x0, DC_Q) ||
        !sm9_u256_lt_const(y1, DC_Q) || !sm9_u256_lt_const(y0, DC_Q)) return false;
    fp_to_mont(Q_m.x.c1, x1); fp_to_mont(Q_m.x.c0, x0);
    fp_to_mont(Q_m.y.c1, y1); fp_to_mont(Q_m.y.c0, y0);
    // Check y^2 == x^3 + 5*u (mod q) on M-type sextic twist
    Fp2 y2, x2, x3, b2, rhs, diff;
    fp2_sqr_in(y2, Q_m.y);
    fp2_sqr_in(x2, Q_m.x);
    fp2_mul_in(x3, x2, Q_m.x);
    U256 five_n = {{5u,0,0,0,0,0,0,0}}, five_m;
    fp_to_mont(five_m, five_n);
    u256_zero(b2.c0); b2.c1 = five_m;
    fp2_add(rhs, x3, b2);
    fp2_sub(diff, y2, rhs);
    if (!u256_is_zero(diff.c0) || !u256_is_zero(diff.c1)) return false;
    // Exact order-N subgroup check (rejects small-subgroup / cofactor twist points)
    return g2_is_in_subgroup<Duo>(Q_m);
}

__device__ __forceinline__ void g2_jac_frob1(G2Jac& P) {
    if (P.inf) return;
    U256 iv1, iw3;
    u256_load_const(iv1, DC_INV_FROB_V1);
    u256_load_const(iw3, DC_INV_FROB_W3);
    Fp2 t;
    fp2_conj(t, P.X); fp2_mul_fp(P.X, t, iv1);
    fp2_conj(t, P.Y); fp2_mul_fp(P.Y, t, iw3);
    fp2_conj(P.Z, P.Z);
}

// ============================================================================
// Tier-3 fixed-base tables. GT depends on the master key. P1 and P2 are public
// module data shared by all calls and workspaces on the device.
//   - GT g_base: 13 x 16 = 208 Fp12 (78 KiB) -> 0 sqrs, 3 frob1, ~48 muls
//   - G2 P2:     13 x 16 = 208 G2Affine (26 KiB) -> 0 dbls, 3 frob1, ~48 mixed adds
//   - G1 P1:     64 x 8 + 1 = 513 G1Affine (32 KiB) -> 0 dbls, ~56 mixed adds
// ============================================================================
static constexpr int API_GT_TBL_LEN = 13 * 16; // 208
// Cap temporary storage for two Fp12 values per session at 6 MiB.
static constexpr size_t API_PARALLEL_PAIR_LIMIT = (6u << 20) / (2 * sizeof(Fp12));

__device__ __noinline__ void fp12_pow_gls_w5_tbl(Fp12& out, const Fp12* __restrict__ tbl, const U256& e) {
    uint32_t digits[13];
    gls_decompose_4d_tight_w5(digits, e);
    Fp12 acc; fp12_set_one(acc);
    bool init = false;
    #pragma unroll 1
    for (int j = 3; j >= 0; --j) {
        if (init) fp12_frob1(acc, acc);
        #pragma unroll 1
        for (int w = 0; w < 13; ++w) {
            int d = (int)(int8_t)((digits[w] >> (8 * j)) & 0xFFu);
            if (d != 0) {
                int ad = (d < 0) ? -d : d;
                Fp12 term = tbl[w * 16 + (ad - 1)];
                if (d < 0) fp12_conj(term, term);
                if (!init) { acc = term; init = true; }
                else fp12_mul(acc, acc, term);
            }
        }
    }
    out = acc;
}

// Four lanes per request reduce latency on small batches. At higher
// occupancy use one lane to keep the full warp available for distinct items.
static constexpr size_t API_COOP_LIMIT = 1024;

// A group stays within one warp. All lanes follow the same validation
// path. Only lane zero reads a mutable status byte or commits an output.
struct Sm9Group {
    unsigned width, lane, mask;
    __device__ explicit Sm9Group(bool parallel)
        : width(parallel ? 4u : 1u), lane(threadIdx.x & (width - 1)),
          mask(0xfu << (threadIdx.x & 28u)) {}
    __device__ size_t first() const {
        return ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / width;
    }
    __device__ size_t stride() const {
        return (size_t)gridDim.x * blockDim.x / width;
    }
    __device__ unsigned flag(const uint8_t* p) const {
        if (width == 1) return *p;
        const unsigned value = lane == 0 ? *p : 0u;
        return __shfl_sync(mask, value, 0, 4);
    }
};

__device__ __forceinline__ Fp2 sm9_gt_sibling(const Fp2& a, unsigned mask, int delta) {
    Fp2 b;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        b.c0.v[k] = __shfl_xor_sync(mask, a.c0.v[k], delta, 4);
        b.c1.v[k] = __shfl_xor_sync(mask, a.c1.v[k], delta, 4);
    }
    return b;
}

__device__ __noinline__ void sm9_gt_power4(Fp12& out, const Fp12* __restrict__ tbl, const U256& e, Sm9Group group) {
    uint32_t digits[13];
    gls_decompose_4d_tight_w5(digits, e);
    Fp12 acc; fp12_set_one(acc);
    bool init = false;
    #pragma unroll 1
    for (int w = 0; w < 13; ++w) {
        int d = (int)(int8_t)(digits[w] >> (8 * group.lane));
        if (d != 0) {
            int ad = d < 0 ? -d : d;
            Fp12 term = tbl[w * 16 + (ad - 1)];
            if (d < 0) fp12_conj(term, term);
            if (!init) { acc = term; init = true; }
            else fp12_mul(acc, acc, term);
        }
    }
    // (A0 * A1^q) * (A2 * A3^q)^(q^2). Every member participates
    // in both shuffles even for an all-zero component (acc = 1).
    #pragma unroll 1
    for (int delta = 1; delta <= 2; ++delta) {
        Fp12 b;
        b.c0.c0 = sm9_gt_sibling(acc.c0.c0, group.mask, delta);
        b.c0.c1 = sm9_gt_sibling(acc.c0.c1, group.mask, delta);
        b.c0.c2 = sm9_gt_sibling(acc.c0.c2, group.mask, delta);
        b.c1.c0 = sm9_gt_sibling(acc.c1.c0, group.mask, delta);
        b.c1.c1 = sm9_gt_sibling(acc.c1.c1, group.mask, delta);
        b.c1.c2 = sm9_gt_sibling(acc.c1.c2, group.mask, delta);
        if ((group.lane & (2 * delta - 1)) == 0) {
            if (delta == 1) fp12_frob1(b, b);
            else            fp12_frob2(b, b);
            fp12_mul(acc, acc, b);
        }
    }
    if (!group.lane) out = acc;
}

// Each lane visits every Lanes-th window. The previous window's
// high bit supplies the Booth carry. W8 absorbs it in the top row.
template<unsigned Bits, unsigned Lanes>
__device__ __forceinline__ void sm9_g1_accumulate(G1Jac& acc, const U256& k, unsigned lane, const G1Affine* table) {
    constexpr unsigned rows = 256 / Bits, half = 1u << (Bits - 1);
    #pragma unroll 1
    for (unsigned w = lane; w < rows; w += Lanes) {
        const unsigned bit = w * Bits, limb = bit / 32, shift = bit % 32;
        const unsigned word = k.v[limb];
        const unsigned carry = shift ? (word >> (shift - 1)) & 1u : (limb ? k.v[limb - 1] >> 31 : 0u);
        int digit = int((word >> shift) & (half - 1)) - int((word >> shift) & half) + int(carry);
        if constexpr (Bits == 8) {
            if (w == rows - 1) digit = int((word >> shift) + carry);
        }
        if (digit) {
            G1Affine pt = table[w * half + abs(digit) - 1];
            if (digit < 0) fp_neg(pt.y, pt.y);
            g1_add_mixed_in(acc, acc, pt);
        }
    }
    if constexpr (Bits == 4) {
        if (lane == 0 && (k.v[7] >> 31)) g1_add_mixed(acc, acc, table[rows * half]);
    }
}

template<unsigned Lanes>
__device__ __forceinline__ void sm9_p1_accumulate(G1Jac& acc, const U256& k, unsigned lane) {
#ifdef GUOMI_SM9_P1_W8
    sm9_g1_accumulate<8, Lanes>(acc, k, lane, SM9_P1_TABLE_W8);
#else
    sm9_g1_accumulate<4, Lanes>(acc, k, lane, SM9_P1_TABLE);
#endif
}

template<unsigned Lanes>
__device__ __forceinline__ void sm9_g1_reduce(G1Jac& acc, unsigned lane, unsigned mask) {
    #pragma unroll 1
    for (unsigned delta = 1; delta < Lanes; delta <<= 1) {
        G1Jac peer;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            peer.X.v[j] = __shfl_xor_sync(mask, acc.X.v[j], delta, Lanes);
            peer.Y.v[j] = __shfl_xor_sync(mask, acc.Y.v[j], delta, Lanes);
            peer.Z.v[j] = __shfl_xor_sync(mask, acc.Z.v[j], delta, Lanes);
        }
        peer.inf = __shfl_xor_sync(mask, int(acc.inf), delta, Lanes) != 0;
        if ((lane & (2 * delta - 1)) == 0) g1_add(acc, acc, peer);
    }
}

__device__ __forceinline__ void sm9_p1_mul4(G1Jac& acc, const U256& k, Sm9Group group) {
    g1_set_inf(acc);
    sm9_p1_accumulate<4>(acc, k, group.lane);
    sm9_g1_reduce<4>(acc, group.lane, group.mask);
}

__device__ __noinline__ void g2_mul_p2_gls_w5_tbl(G2Jac& out, const G2Affine* __restrict__ tbl, const U256& e) {
    uint32_t digits[13];
    gls_decompose_4d_tight_w5(digits, e);
    G2Jac acc; g2_set_inf(acc);
    #pragma unroll 1
    for (int j = 3; j >= 0; --j) {
        if (!acc.inf) g2_jac_frob1(acc);
        #pragma unroll 1
        for (int w = 0; w < 13; ++w) {
            int d = (int)(int8_t)((digits[w] >> (8 * j)) & 0xFFu);
            if (d != 0) {
                int ad = (d < 0) ? -d : d;
                G2Affine pt = tbl[w * 16 + (ad - 1)];
                if (d < 0) fp2_neg(pt.y, pt.y);
                g2_add_mixed_in(acc, acc, pt);
            }
        }
    }
    out = acc;
}

__device__ __noinline__ void g1_mul_p1_w4_tbl(G1Jac& out, const G1Affine* __restrict__ tbl, const U256& k) {
    G1Jac acc; g1_set_inf(acc);
    int carry = 0;
    #pragma unroll 1
    for (int w = 0; w < 64; ++w) {
        int nib = (int)((k.v[w >> 3] >> ((w & 7) * 4)) & 0xFu) + carry;
        carry = 0;
        if (nib >= 8) { nib -= 16; carry = 1; }
        if (nib != 0) {
            int an = (nib < 0) ? -nib : nib;
            G1Affine pt = tbl[w * 8 + (an - 1)];
            if (nib < 0) fp_neg(pt.y, pt.y);
            g1_add_mixed_in(acc, acc, pt);
        }
    }
    if (carry) g1_add_mixed_in(acc, acc, tbl[512]);
    out = acc;
}

// Split the three independent Fp4 squares in fp12_sqr_cyc across lanes
// 0..2 of the preparation warp. Each lane owns one coefficient of each Fp6.
__device__ __forceinline__ Fp2 sm9_gt_shuffle(const Fp2& a, int src) {
    Fp2 x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x.c0.v[i] = __shfl_sync(0x7u, a.c0.v[i], src);
        x.c1.v[i] = __shfl_sync(0x7u, a.c1.v[i], src);
    }
    return x;
}

__device__ __noinline__ void sm9_gt_window_bases(Fp12* bases, const Fp12& g) {
    const int lane = threadIdx.x;
    Fp2 a = lane == 0 ? g.c0.c0 : (lane == 1 ? g.c0.c1 : g.c0.c2);
    Fp2 b = lane == 0 ? g.c1.c0 : (lane == 1 ? g.c1.c1 : g.c1.c2);
    #pragma unroll 1
    for (int w = 0; w < 13; ++w) {
        if (lane == 0) { bases[w].c0.c0 = a; bases[w].c1.c0 = b; }
        if (lane == 1) { bases[w].c0.c1 = a; bases[w].c1.c1 = b; }
        if (lane == 2) { bases[w].c0.c2 = a; bases[w].c1.c2 = b; }
        if (w == 12) break;
        #pragma unroll 1
        for (int i = 0; i < 5; ++i) {
            Fp2 x = sm9_gt_shuffle(a, lane == 0 ? 0 : 3 - lane);
            Fp2 y = sm9_gt_shuffle(b, lane == 2 ? 2 : 1 - lane);
            Fp2 u, v, t;
            fp4_sqr_in(u, v, lane == 1 ? y : x, lane == 1 ? x : y);
            fp2_sub(t, u, a); fp2_dbl(t, t); fp2_add(a, u, t);
            v = sm9_gt_shuffle(v, lane == 0 ? 2 : lane - 1);
            if (lane == 0) fp2_mul_u(v, v);
            fp2_add(t, v, b); fp2_dbl(t, t); fp2_add(b, v, t);
        }
    }
}

// Build 13 x 16 Fp12 powers for g_base.
__device__ __forceinline__ void fill_gt_w5_tbl_block(Fp12* __restrict__ d_tbl, const Fp12& g_base, int ok_flag) {
    __shared__ Fp12 s_base[13];
    if (threadIdx.x < 3 && ok_flag && d_tbl != nullptr)
        sm9_gt_window_bases(s_base, g_base);
    __syncthreads();
    if (!ok_flag || d_tbl == nullptr || threadIdx.x >= 13) return;
    int w = threadIdx.x;
    Fp12 g1 = s_base[w];
    Fp12* row = d_tbl + w * 16;
    row[0] = g1;
    #pragma unroll 1
    for (int k = 1; k <= 7; ++k) {
        Fp12 e = row[k - 1];
        fp12_sqr_cyc(e, e);
        row[2 * k - 1] = e;
        fp12_mul(e, e, g1);
        row[2 * k] = e;
    }
    Fp12 e = row[7];
    fp12_sqr_cyc(e, e);
    row[15] = e;
}

// The standalone API can prepare the single shared public pairing on the
// host while the GPU handles independent batch work. Build all powers afresh.
template<class Master>
static cudaError_t sm9_expand_public(const Master& master, Fp12* table) {
    std::unique_ptr<Fp12[]> powers(new (std::nothrow) Fp12[API_GT_TBL_LEN]);
    if (!powers) return cudaErrorMemoryAllocation;
    detail::public_window_table(detail::public_pairing(master), powers.get());
    return cudaMemcpy(table, powers.get(), API_GT_TBL_LEN * sizeof(Fp12), cudaMemcpyHostToDevice);
}

// Per-call storage for g^r or g^h. With two pairings per KA session the
// independent power can run beside the validation pass. For IBS the shorter
// preparation pass leaves more room for Miller on the original stream.
class PreparedPowers {
    CudaBuffer<Fp12> values{true};
    cudaStream_t stream = nullptr;
public:
    Fp12* get() const { return values.get(); }

    bool prepare(size_t n, bool overlap = false) {
        if (n > API_COOP_LIMIT) return true;
        const auto err = values.alloc(n);
        if (err != cudaSuccess) return err == cudaErrorMemoryAllocation;
        if (!overlap) return true;
        const auto created = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (created != cudaSuccess) return false;
        // Make the scalar upload visible to the independent stream.
        return cudaStreamSynchronize(nullptr) == cudaSuccess;
    }
    cudaError_t run(const uint8_t* scalars, const Fp12* table, size_t n) const {
        return get() ? detail::small_gt_power(get(), scalars, table, static_cast<int>(n), stream)
                     : cudaSuccess;
    }
    template<class Master>
    cudaError_t expand_and_run(const Master& master, Fp12* table, const uint8_t* scalars, size_t n) {
        if (!stream) {
            const auto err = sm9_expand_public(master, table);
            return err == cudaSuccess ? run(scalars, table, n) : err;
        }
        std::unique_ptr<Fp12[]> powers(new (std::nothrow) Fp12[API_GT_TBL_LEN]);
        if (!powers) return cudaErrorMemoryAllocation;
        detail::public_window_table(detail::public_pairing(master), powers.get());
        auto err = cudaMemcpyAsync(table, powers.get(), API_GT_TBL_LEN * sizeof(Fp12),
                                   cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) err = run(scalars, table, n);
        const auto sync = cudaStreamSynchronize(stream);
        return err == cudaSuccess ? sync : err;
    }
    ~PreparedPowers() {
        if (stream) (void)cudaStreamDestroy(stream);
    }
};

__global__ void k_api_sm9_prep_ibs(const uint8_t* __restrict__ ppubs129,
                                   G2Affine* __restrict__ ppubs_aff_out,
                                   Fp12* __restrict__ g_out,
                                   Fp12* __restrict__ d_gt_tbl,
                                   int* __restrict__ ok) {
    __shared__ int s_ok;
    __shared__ Fp12 s_g;
    if (threadIdx.x == 0) {
        G2Affine Ppubs;
        if (!g2_from_bytes129_checked(Ppubs, ppubs129)) {
            s_ok = 0;
            *ok = 0;
        } else {
            G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
            Fp12 g; sm9_pairing_dev(g, P1, Ppubs);
            if (ppubs_aff_out) *ppubs_aff_out = Ppubs;
            *g_out = g;
            s_g = g;
            s_ok = 1;
            *ok = 1;
        }
    }
    __syncthreads();
    fill_gt_w5_tbl_block(d_gt_tbl, s_g, s_ok);
}

__global__ void k_api_sm9_prep_ibe(const uint8_t* __restrict__ ppube65,
                                   G1Affine* __restrict__ ppube_aff_out,
                                   Fp12* __restrict__ g_out,
                                   Fp12* __restrict__ d_gt_tbl,
                                   int* __restrict__ ok) {
    __shared__ int s_ok;
    __shared__ Fp12 s_g;
    if (threadIdx.x == 0) {
        G1Affine Ppube;
        if (!g1_from_bytes65_checked(Ppube, ppube65)) {
            s_ok = 0;
            *ok = 0;
        } else {
            G2Affine P2;
            u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
            u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);
            Fp12 g; sm9_pairing_dev(g, Ppube, P2);
            if (ppube_aff_out) *ppube_aff_out = Ppube;
            *g_out = g;
            s_g = g;
            s_ok = 1;
            *ok = 1;
        }
    }
    __syncthreads();
    fill_gt_w5_tbl_block(d_gt_tbl, s_g, s_ok);
}

// ============================================================================
// Standard GB/T 38635.2 Public API Kernels (Grid-Stride, Hardened)
// ============================================================================
__global__ void k_api_sm9_h1(const uint8_t* __restrict__ ids,
                             const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                             uint8_t hid, uint8_t* __restrict__ out32, size_t n) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        U256 h1;
        const uint8_t* ptr = (lens[i] > 0) ? (ids + offs[i]) : nullptr;
        sm9_h1_generic(h1, ptr, (int)lens[i], hid);
        sm9_u256_to_be(out32 + i * 32, h1);
    }
}

__global__ void k_api_sm9_ibs_mpk(const uint8_t* __restrict__ ks32, uint8_t* __restrict__ ppubs129, int* __restrict__ ok) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    U256 ks; sm9_u256_from_be(ks, ks32);
    if (u256_is_zero(ks) || !sm9_u256_lt_const(ks, DC_N)) { *ok = 0; return; }
    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);
    G2Jac jpub; g2_scalar_mul_gls_jac(jpub, P2, ks);
    if (jpub.inf) { *ok = 0; return; }
    G2Affine Ppub; g2_to_affine_ct(Ppub, jpub);
    g2_to_bytes129(ppubs129, Ppub);
    *ok = 1;
}

__global__ void k_api_sm9_ibe_mpk(const uint8_t* __restrict__ ke32, uint8_t* __restrict__ ppube65, int* __restrict__ ok) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    U256 ke; sm9_u256_from_be(ke, ke32);
    if (u256_is_zero(ke) || !sm9_u256_lt_const(ke, DC_N)) { *ok = 0; return; }
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    G1Jac jpub; g1_scalar_mul_glv_jac(jpub, P1, ke);
    if (jpub.inf) { *ok = 0; return; }
    G1Affine Ppub; g1_to_affine_ct(Ppub, jpub);
    g1_to_bytes65(ppube65, Ppub);
    *ok = 1;
}

__global__ void k_api_sm9_ibs_keygen(const uint8_t* __restrict__ ks32,
                                     const uint8_t* __restrict__ ids,
                                     const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                     uint8_t* __restrict__ dsa65_out, int* __restrict__ err_flag, size_t n, bool coop) {
    const Sm9Group group(coop);
    for (size_t i = group.first(); i < n; i += group.stride()) {
        U256 ks, h1, t1, t1_inv, t2, one = {{1u,0,0,0,0,0,0,0}};
        sm9_u256_from_be(ks, ks32);
        const uint8_t* ptr = (lens[i] > 0) ? (ids + offs[i]) : nullptr;
        sm9_h1_generic(h1, ptr, (int)lens[i], HID_SIGN);
        fn_add(t1, h1, ks);
        if (u256_is_zero(t1)) {
            if (!group.lane) atomicExch(err_flag, 1);
            continue;
        }
        fn_inv_ct(t1_inv, t1);      // t1^{-1} * R^2 (constant-time!)
        fn_mul(t2, t1_inv, ks);     // ks * t1^{-1} * R
        fn_mul(t2, t2, one);        // ks * t1^{-1} (normal domain)
        G1Jac jds;
        if (coop) sm9_p1_mul4(jds, t2, group);
        else g1_mul_p1_w4_tbl(jds, SM9_P1_TABLE, t2);
        if (group.lane) continue;
        if (jds.inf) { atomicExch(err_flag, 1); continue; }
        G1Affine ds; g1_to_affine_ct(ds, jds);
        g1_to_bytes65(dsa65_out + i * 65, ds);
    }
}

__global__ void k_api_sm9_g2_keygen(const uint8_t* __restrict__ ke32, uint8_t hid,
                                    const uint8_t* __restrict__ ids,
                                    const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                    uint8_t* __restrict__ de129_out, int* __restrict__ err_flag, size_t n) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        U256 ke, h1, t1, t1_inv, t2, one = {{1u,0,0,0,0,0,0,0}};
        sm9_u256_from_be(ke, ke32);
        const uint8_t* ptr = (lens[i] > 0) ? (ids + offs[i]) : nullptr;
        sm9_h1_generic(h1, ptr, (int)lens[i], hid);
        fn_add(t1, h1, ke);
        if (u256_is_zero(t1)) { atomicExch(err_flag, 1); continue; }
        fn_inv_ct(t1_inv, t1);
        fn_mul(t2, t1_inv, ke);
        fn_mul(t2, t2, one);
        G2Jac jde;
        g2_mul_p2_gls_w5_tbl(jde, SM9_P2_TABLE, t2);
        if (jde.inf) { atomicExch(err_flag, 1); continue; }
        G2Affine de; g2_to_affine_ct(de, jde);
        g2_to_bytes129(de129_out + i * 129, de);
    }
}

static __device__ __noinline__ void small_mul_g1(G1Jac& out, const G1Affine& p, const U256& k) {
    G1Affine tbl[16];
    g1_pm_pre_w5(tbl, &p, 1, 0);
    U256 beta;
    u256_load_const(beta, DC_FROB_V2);
    unsigned __int128 a, b;
    bool sign_a, sign_b;
    glv_decompose_g1_tight(a, sign_a, b, sign_b, k);
    G1JacW acc{};
    g1w_set_inf(acc);
    #pragma unroll 1
    for (int w = 25; w >= 0; --w) {
        if (!acc.inf) {
            #pragma unroll 1
            for (int j = 0; j < 5; ++j) g1w_dbl_nz(acc, acc);
        }
        #pragma unroll 1
        for (int t = 0; t < 2; ++t) {
            const int digit = t ? booth_w5_128(b, w, sign_b) : booth_w5_128(a, w, sign_a);
            if (digit) {
                G1Affine q = tbl[abs(digit) - 1];
                if (t) fp_mul(q.x, q.x, beta);
                if (digit < 0) fp_neg(q.y, q.y);
                g1w_add_mixed_in(acc, acc, q);
            }
        }
    }
    if (acc.inf) g1_set_inf(out);
    else {
        out.inf = false;
        out.X = acc.X; out.Z = acc.Z;
        fp_half(out.Y, acc.W);
    }
}

__global__ void k_api_sm9_ibs_sign(const Fp12* __restrict__ g_base,
                                   const Fp12* __restrict__ gt_tbl,
                                   const uint8_t* __restrict__ dsa65_list,
                                   const uint8_t* __restrict__ msgs,
                                   const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                   const uint8_t* __restrict__ r32_list,
                                   uint8_t* __restrict__ h32_out, uint8_t* __restrict__ s65_out,
                                   uint8_t* __restrict__ retry_out, size_t n, bool coop = false, const Fp12* powers = nullptr) {
    const Sm9Group group(coop && !powers);
    for (size_t i = group.first(); i < n; i += group.stride()) {
        if (group.flag(retry_out + i) == 0u) continue;
        G1Affine dsA;
        if (!g1_from_bytes65_checked(dsA, dsa65_list + i * 65)) {
            if (!group.lane) retry_out[i] = 2u;
            continue;
        }
        U256 r; sm9_u256_from_be(r, r32_list + i * 32);
        if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) {
            if (!group.lane) retry_out[i] = 1u;
            continue;
        }
        Fp12 w;
        if (powers) w = powers[i];
        else if (coop) sm9_gt_power4(w, gt_tbl, r, group);
        else if (gt_tbl) fp12_pow_gls_w5_tbl(w, gt_tbl, r);
        else        gt_exp_gls(w, *g_base, r);
        if (group.lane) continue;
        U256 h;
        const uint8_t* ptr = (lens[i] > 0) ? (msgs + offs[i]) : nullptr;
        sm9_h2_full(h, ptr, (int)lens[i], w);
        U256 l; fn_sub(l, r, h);
        if (u256_is_zero(l)) { retry_out[i] = 1u; continue; }
        G1Jac jS; small_mul_g1(jS, dsA, l);
        if (jS.inf) { retry_out[i] = 2u; continue; }
        G1Affine S; g1_to_affine_ct(S, jS);
        sm9_u256_to_be(h32_out + i * 32, h);
        g1_to_bytes65(s65_out + i * 65, S);
        retry_out[i] = 0u;
    }
}

// Populate every slot before the cooperative kernel, including rejected
// items. A dummy pairing never changes a failure status or reaches the KDF.
struct PairingInputs {
    G1Affine* p = nullptr;
    G2Affine* q = nullptr;

    __device__ void dummy(size_t i) const {
        p[i] = SM9_P1_TABLE[0];
        q[i] = SM9_P2_TABLE[0];
    }
};

// All addresses are local to this call. The pool is wiped on every exit,
// including failures. Keep the existing scalar path if scratch is unavailable.
struct SmallPairingBatch {
    CudaBuffer<uint8_t> pool{true};
    PairingInputs inputs;
    Fp12* result = nullptr;
    int count = 0;

    bool prepare(size_t n, Fp12* existing = nullptr) {
        if (n > detail::small_pairing_limit) return true;
        const size_t bytes = detail::small_pairing_bytes(n);
        const size_t extra = sizeof(G1Affine) + sizeof(G2Affine) + (existing ? 0 : sizeof(Fp12));
        const cudaError_t err = pool.alloc(bytes + extra * n);
        if (err != cudaSuccess) return err == cudaErrorMemoryAllocation;
        count = static_cast<int>(n);
        inputs.p = reinterpret_cast<G1Affine*>(pool.get() + bytes);
        inputs.q = reinterpret_cast<G2Affine*>(inputs.p + n);
        result = existing ? existing : reinterpret_cast<Fp12*>(inputs.q + n);
        return true;
    }

    cudaError_t run() const {
        return detail::small_pairing(result, inputs.p, inputs.q, pool.get(), count);
    }
};

// Pair the validated public master key in block zero while the other blocks
// process independent message or peer pairings. A kernel boundary publishes
// the GT table and per-item results to the second pass on the same stream.
template<class Affine>
__global__ void k_api_sm9_check_master(const uint8_t* encoded, Affine* mpk, int* ok) {
    Affine point;
    if constexpr (std::is_same_v<Affine, G2Affine>) *ok = g2_from_bytes129_checked(point, encoded);
    else                                           *ok = g1_from_bytes65_checked(point, encoded);
    if (*ok) *mpk = point;
}


// Match the layout of SM9_P1_TABLE. Build the eight positive multiples
// of each public row in parallel, plus the input to the final carry.
static constexpr int G1_TABLE_POINTS = 64 * 8 + 1;
__global__ void k_sm9_public_g1_expand(const G1Affine* bases, G1Affine* table) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = (t % 64) * 8 + t / 64;
    if (i == 0) table[512] = bases[64];
    const G1Affine p = bases[i / 8];
    const int k = i % 8 + 1;
    G1Jac q;
    g1_from_affine(q, p);
    #pragma unroll 1
    for (int bit = 30 - __clz(k); bit >= 0; --bit) {
        g1_dbl_in(q, q);
        if ((k >> bit) & 1) g1_add_mixed_in(q, q, p);
    }
    G1Affine out;
    g1_to_affine(out, q);
    table[i] = out;
}

static cudaError_t expand_public_g1(const G1Affine& master, G1Affine* table) {
    G1Affine bases[detail::g1_rows];
    if constexpr (detail::host_pairing_available) detail::public_g1_windows(master, bases);
    else return cudaErrorNotSupported;
    auto e = cudaMemcpy(table + G1_TABLE_POINTS, bases, sizeof(bases), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return e;
    k_sm9_public_g1_expand<<<16, 32>>>(table + G1_TABLE_POINTS, table);
    return cudaGetLastError();
}

// KA can overlap the fixed-base product with CPU generation of the
// public row bases. Both passes validate r before accessing the per-lane
// partial products. KEM and the low-memory KA path use a single pass.
enum class G1Pass { Full, Fixed, Finish };

// g1_set_inf stores Z=0; all finite Jacobians have Z!=0. Store only
// coordinates so the two passes never exchange structure padding.
struct G1Partial { U256 x, y, z; };
static_assert(sizeof(G1Partial) == 3 * sizeof(U256));

// [r]([H1(ID)]P1 + Ppub) = [r H1(ID) mod n]P1 + [r]Ppub.
// A nonzero scalar preserves the infinity test on the original sum.
// Each octet accumulates both products. Only lane zero writes final results.
// The KEM retry byte stays set until its KDF also succeeds.
template<G1Pass Pass = G1Pass::Full>
__global__ void k_sm9_public_g1_batch(const G1Affine* table, const uint8_t* ids,
                                      const size_t* offs, const size_t* lens, const uint8_t* scalars,
                                      uint8_t* points, uint8_t* status, size_t n, uint8_t hid,
                                      G1Partial* partial = nullptr) {
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 8;
    if (i >= n) return;
    const unsigned lane = threadIdx.x & 7u;
    const unsigned mask = 0xffu << (threadIdx.x & 24u);
    U256 r;
    sm9_u256_from_be(r, scalars + 32 * i);
    if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) {
        if (!lane && hid == HID_EXCH) status[i] = 0;
        return;
    }
    G1Jac a;
    if constexpr (Pass == G1Pass::Finish) {
        const auto p = partial[8 * i + lane];
        a = {p.x, p.y, p.z, u256_is_zero(p.z)};
    } else {
        U256 h, t, r2, k;
        sm9_h1_generic(h, lens[i] ? ids + offs[i] : nullptr, (int)lens[i], hid);
        u256_load_const(r2, DC_N_R2);
        fn_mul(t, h, r2);
        fn_mul(k, t, r);
        g1_set_inf(a);
        sm9_p1_accumulate<8>(a, k, lane);
        if constexpr (Pass == G1Pass::Fixed) {
            partial[8 * i + lane] = {a.X, a.Y, a.Z};
            return;
        }
    }
    sm9_g1_accumulate<4, 8>(a, r, lane, table);
    sm9_g1_reduce<8>(a, lane, mask);
    if (lane) return;
    if (a.inf) {
        status[i] = hid == HID_EXCH ? 0 : 2;
        return;
    }
    G1Affine q;
    g1_to_affine_ct(q, a);
    g1_to_bytes65(points + 65 * i, q);
    if (hid == HID_EXCH) status[i] = 1;
}

__device__ __forceinline__ void sm9_master_pairing(const G1Affine& P, const G2Affine& Q, Fp12* table) {
    __shared__ Fp12 g;
    if (threadIdx.x == 0) {
        Fp12 result;
        sm9_pairing_dev(result, P, Q);
        g = result;
    }
    __syncthreads();
    fill_gt_w5_tbl_block(table, g, 1);
}

// The four Frobenius components of the fixed P2 product are independent.
// Reduce as (A0 + psi(A1)) + psi^2(A2 + psi(A3)).
static __device__ __noinline__ void public_p2_mul(G2Jac& acc, const U256& h, Sm9Group group) {
    uint32_t digits[13];
    gls_decompose_4d_tight_w5(digits, h);
    g2_set_inf(acc);
    #pragma unroll 1
    for (int w = 0; w < 13; ++w) {
        const int d = (int)(int8_t)(digits[w] >> (8 * group.lane));
        if (d) {
            G2Affine pt = SM9_P2_TABLE[16 * w + abs(d) - 1];
            if (d < 0) fp2_neg(pt.y, pt.y);
            g2_add_mixed_in(acc, acc, pt);
        }
    }
    #pragma unroll 1
    for (int delta = 1; delta <= 2; ++delta) {
        G2Jac peer;
        peer.X = sm9_gt_sibling(acc.X, group.mask, delta);
        peer.Y = sm9_gt_sibling(acc.Y, group.mask, delta);
        peer.Z = sm9_gt_sibling(acc.Z, group.mask, delta);
        peer.inf = __shfl_xor_sync(group.mask, int(acc.inf), delta, 4) != 0;
        if ((group.lane & (2 * delta - 1)) == 0) {
            g2_jac_frob1(peer);
            if (delta == 2) g2_jac_frob1(peer);
            g2_add(acc, acc, peer);
        }
    }
}

__device__ __noinline__ bool sm9_ibs_message_pair(Fp12& u, const G2Affine& Ppubs, const U256& h,
                                                 const uint8_t* sig, const uint8_t* id_ptr, int id_len,
                                                 PairingInputs inputs = {}, size_t index = 0, bool multi = false) {
    if (u256_is_zero(h) || !sm9_u256_lt_const(h, DC_N)) return false;
    G1Affine S;
    if (!g1_from_bytes65_checked(S, sig)) return false;
    U256 h1; sm9_h1_generic(h1, id_ptr, id_len, HID_SIGN);
    G2Jac jP;
    if (multi) {
        const Sm9Group group(true);
        public_p2_mul(jP, h1, group);
        if (group.lane) return false;
    } else g2_mul_p2_gls_w5_tbl(jP, SM9_P2_TABLE, h1);
    g2_add_mixed_in(jP, jP, Ppubs);
    if (jP.inf) return false;
    G2Affine P; g2_to_affine(P, jP);
    if (inputs.p) {
        inputs.p[index] = S;
        inputs.q[index] = P;
    } else {
        sm9_pairing_dev(u, S, P);
    }
    return true;
}

__global__ void k_api_sm9_ibs_pairings(const G2Affine* ppubs, Fp12* table,
                                       const uint8_t* ids, const size_t* offs, const size_t* lens,
                                       const uint8_t* h32, const uint8_t* s65,
                                       uint8_t* valid, Fp12* pairs, size_t n, PairingInputs inputs) {
    if (blockIdx.x == 0) {
        if (!inputs.p) sm9_master_pairing(SM9_P1_TABLE[0], *ppubs, table);
        return;
    }
    const Sm9Group group(inputs.p && n <= API_COOP_LIMIT);
    const size_t i = ((size_t)(blockIdx.x - 1) * blockDim.x + threadIdx.x) / group.width;
    if (i >= n) return;
    U256 h; sm9_u256_from_be(h, h32 + i * 32);
    const uint8_t* id = lens[i] ? ids + offs[i] : nullptr;
    Fp12 u;
    const bool ok = sm9_ibs_message_pair(u, *ppubs, h, s65 + i * 65, id, (int)lens[i], inputs, i, group.width == 4);
    if (group.lane) return;
    valid[i] = ok;
    if (inputs.p) {
        if (!valid[i]) inputs.dummy(i);
    } else if (valid[i]) {
        pairs[i] = u;
    }
}

__global__ void k_api_sm9_ibs_verify(const G2Affine* __restrict__ ppubs_aff,
                                     const Fp12* __restrict__ g_base,
                                     const Fp12* __restrict__ gt_tbl,
                                     const uint8_t* __restrict__ ids,
                                     const size_t* __restrict__ id_offs, const size_t* __restrict__ id_lens,
                                     const uint8_t* __restrict__ msgs,
                                     const size_t* __restrict__ msg_offs, const size_t* __restrict__ msg_lens,
                                     const uint8_t* __restrict__ h32_list,
                                     const uint8_t* __restrict__ s65_list,
                                     uint8_t* __restrict__ valid_out, size_t n, const Fp12* pairs = nullptr, bool coop = false, const Fp12* powers = nullptr) {
    const Sm9Group group(coop && !powers);
    G2Affine Ppubs = *ppubs_aff;
    for (size_t i = group.first(); i < n; i += group.stride()) {
        U256 h; sm9_u256_from_be(h, h32_list + i * 32);
        Fp12 u, w;
        if (pairs) {
            if (!group.flag(valid_out + i)) continue;
            u = pairs[i];
        } else {
            const uint8_t* id = id_lens[i] ? ids + id_offs[i] : nullptr;
            if (!sm9_ibs_message_pair(u, Ppubs, h, s65_list + i * 65, id, (int)id_lens[i])) {
                valid_out[i] = 0u;
                continue;
            }
        }
        Fp12 t;
        if (powers) t = powers[i];
        else if (coop) sm9_gt_power4(t, gt_tbl, h, group);
        else if (gt_tbl) fp12_pow_gls_w5_tbl(t, gt_tbl, h);
        else        gt_exp_gls(t, *g_base, h);

        if (group.lane) continue;
        fp12_mul(w, u, t);
        U256 h2;
        const uint8_t* msg_ptr = (msg_lens[i] > 0) ? (msgs + msg_offs[i]) : nullptr;
        sm9_h2_full(h2, msg_ptr, (int)msg_lens[i], w);
        uint32_t diff = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) diff |= (h2.v[k] ^ h.v[k]);
        valid_out[i] = (diff == 0u) ? 1u : 0u;
    }
}

__device__ __noinline__ bool sm9_ibe_cipher_point(G1Affine& C, const G1Affine& Ppube,
                                                 const uint8_t* id, int len, const U256& r) {
    U256 h1; sm9_h1_generic(h1, id, len, HID_ENC);
    G1Jac jQ;
    g1_mul_p1_w4_tbl(jQ, SM9_P1_TABLE, h1);
    g1_add_mixed_in(jQ, jQ, Ppube);
    if (jQ.inf) return false;
    G1Affine QB; g1_to_affine(QB, jQ);
    G1Jac jC; g1_scalar_mul_glv_jac(jC, QB, r);
    if (jC.inf) return false;
    g1_to_affine_ct(C, jC);
    return true;
}

// C = [r]QB is independent of the MPK pairing. Stage the public points
// in the existing output buffer. On the device-only path block zero
// also builds the GT table. Otherwise the caller submits the table later.
__global__ void k_api_sm9_ibe_points(const G1Affine* ppube, Fp12* table,
                                     const uint8_t* ids, const size_t* offs, const size_t* lens,
                                     const uint8_t* r32, uint8_t* c65, uint8_t* retry, size_t n) {
    if (blockIdx.x == 0) {
        if (table) sm9_master_pairing(*ppube, SM9_P2_TABLE[0], table);
        return;
    }
    const size_t i = (size_t)(blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 r; sm9_u256_from_be(r, r32 + i * 32);
    if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) return;
    const uint8_t* id = lens[i] ? ids + offs[i] : nullptr;
    G1Affine C;
    if (!sm9_ibe_cipher_point(C, *ppube, id, (int)lens[i], r)) {
        retry[i] = 2u;
        return;
    }
    g1_to_bytes65(c65 + i * 65, C);
}

__global__ void k_api_sm9_ibe_kem_encap(const G1Affine* __restrict__ ppube_aff,
                                        const Fp12* __restrict__ g_base,
                                        const Fp12* __restrict__ gt_tbl,
                                        const uint8_t* __restrict__ ids,
                                        const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                        const uint8_t* __restrict__ r32_list,
                                        int klen, uint8_t* __restrict__ c65_out,
                                        uint8_t* __restrict__ key_out,
                                        uint8_t* __restrict__ retry_out, size_t n, bool staged = false, bool coop = false, const Fp12* powers = nullptr) {
    const Sm9Group group(coop && !powers);
    G1Affine Ppube = *ppube_aff;
    for (size_t i = group.first(); i < n; i += group.stride()) {
        if (group.flag(retry_out + i) != 1u) continue;
        U256 r; sm9_u256_from_be(r, r32_list + i * 32);
        if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) {
            if (!group.lane) retry_out[i] = 1u;
            continue;
        }
        const uint8_t* id_ptr = (lens[i] > 0) ? (ids + offs[i]) : nullptr;
        G1Affine C;
        if (staged ? !g1_from_bytes65_checked(C, c65_out + i * 65)
                   : !sm9_ibe_cipher_point(C, Ppube, id_ptr, (int)lens[i], r)) {
            if (!group.lane) retry_out[i] = 2u;
            continue;
        }
        Fp12 w;
        if (powers) w = powers[i];
        else if (coop) sm9_gt_power4(w, gt_tbl, r, group);
        else if (gt_tbl) fp12_pow_gls_w5_tbl(w, gt_tbl, r);
        else        gt_exp_gls(w, *g_base, r);

        if (group.lane) continue;
        Sm3StreamDev st;
        st.init();
        st.update_u256_mont_be(C.x);
        st.update_u256_mont_be(C.y);
        st.update_fp12_mont_be(w);
        st.update(id_ptr, (int)lens[i]);
        uint8_t* dst = key_out + i * (size_t)klen;
        st.finish_kdf(dst, klen);
        uint8_t nz = 0;
        for (int j = 0; j < klen; ++j) nz |= dst[j];
        if (nz == 0u) { retry_out[i] = 1u; continue; }
        if (!staged) g1_to_bytes65(c65_out + i * 65, C);
        retry_out[i] = 0u;
    }
}

__global__ void k_api_sm9_decap_inputs(const uint8_t* deb129, const uint8_t* c65,
                                        uint8_t* ok, size_t n, PairingInputs inputs) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 2;
    if (i >= n) return;
    G1Affine C;
    G2Affine de;
    const bool valid = g2_from_bytes129_checked<true>(de, deb129 + i * 129);
    if (threadIdx.x & 1) return;
    ok[i] = valid && g1_from_bytes65_checked(C, c65 + i * 65);
    if (ok[i]) {
        inputs.p[i] = C;
        inputs.q[i] = de;
    } else {
        inputs.dummy(i);
    }
}

__global__ void k_api_sm9_ibe_kem_decap(const uint8_t* __restrict__ deb129_list,
                                        const uint8_t* __restrict__ ids,
                                        const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                        const uint8_t* __restrict__ c65_list,
                                        int klen, uint8_t* __restrict__ key_out,
                                        uint8_t* __restrict__ ok_out, size_t n,
                                        const G1Affine* points = nullptr, const Fp12* pairs = nullptr) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        G1Affine C;
        Fp12 w;
        if (pairs) {
            if (!ok_out[i]) continue;
            C = points[i];
            w = pairs[i];
        } else {
            G2Affine deB;
            if (!g2_from_bytes129_checked(deB, deb129_list + i * 129) ||
                !g1_from_bytes65_checked(C, c65_list + i * 65)) {
                ok_out[i] = 0u; continue;
            }
            sm9_pairing_dev(w, C, deB);
        }
        Sm3StreamDev st;
        st.init();
        st.update_u256_mont_be(C.x);
        st.update_u256_mont_be(C.y);
        st.update_fp12_mont_be(w);
        const uint8_t* id_ptr = (lens[i] > 0) ? (ids + offs[i]) : nullptr;
        st.update(id_ptr, (int)lens[i]);
        uint8_t* dst = key_out + i * (size_t)klen;
        st.finish_kdf(dst, klen);
        uint8_t nz = 0;
        for (int j = 0; j < klen; ++j) nz |= dst[j];
        ok_out[i] = (nz != 0u) ? 1u : 0u;
    }
}

__global__ void k_api_sm9_ka_msg_exch(const uint8_t* __restrict__ ppube65,
                                      const uint8_t* __restrict__ peer_ids,
                                      const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                      const uint8_t* __restrict__ r32_list,
                                      uint8_t* __restrict__ r_pt65_out,
                                      uint8_t* __restrict__ ok_out, size_t n, bool coop) {
    const Sm9Group group(coop);
    G1Affine Ppube;
    bool mpk_ok = g1_from_bytes65_checked(Ppube, ppube65);
    for (size_t i = group.first(); i < n; i += group.stride()) {
        if (!mpk_ok) {
            if (!group.lane) ok_out[i] = 0u;
            continue;
        }
        U256 r; sm9_u256_from_be(r, r32_list + i * 32);
        if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) {
            if (!group.lane) ok_out[i] = 0u;
            continue;
        }
        const uint8_t* id_ptr = (lens[i] > 0) ? (peer_ids + offs[i]) : nullptr;
        U256 h1; sm9_h1_generic(h1, id_ptr, (int)lens[i], HID_EXCH);
        G1Jac jQ;
        if (coop) sm9_p1_mul4(jQ, h1, group);
        else g1_mul_p1_w4_tbl(jQ, SM9_P1_TABLE, h1);
        if (group.lane) continue;
        g1_add_mixed_in(jQ, jQ, Ppube);
        if (jQ.inf) { ok_out[i] = 0u; continue; }
        G1Affine Q; g1_to_affine(Q, jQ);
        G1Jac jR; g1_scalar_mul_glv_jac(jR, Q, r);
        if (jR.inf) { ok_out[i] = 0u; continue; }
        G1Affine R; g1_to_affine_ct(R, jR);
        g1_to_bytes65(r_pt65_out + i * 65, R);
        ok_out[i] = 1u;
    }
}

__global__ void k_api_sm9_ka_pairings(const G1Affine* ppube, Fp12* table,
                                      const uint8_t* self_de129, const uint8_t* self_r32,
                                      const uint8_t* self_R65, const uint8_t* peer_R65,
                                      uint8_t* valid, Fp12* pairs, size_t n, bool split, PairingInputs inputs) {
    if (blockIdx.x == 0) {
        if (!inputs.p) sm9_master_pairing(*ppube, SM9_P2_TABLE[0], table);
        return;
    }
    // For small batches, compute e(R,de) and e([r]R,de) concurrently.
    // Bilinearity gives the same g3 = e(R,de)^r on validated points.
    // The second group uses a disjoint status byte and output per item.
    const unsigned per_block = inputs.p ? blockDim.x / 2 : blockDim.x;
    const unsigned groups = unsigned((n + per_block - 1) / per_block);
    const bool scaled = split && blockIdx.x > groups;
    const size_t index = (size_t)(blockIdx.x - 1 - (scaled ? groups : 0)) * blockDim.x + threadIdx.x;
    const bool paired = inputs.p && !scaled;
    const size_t i = paired ? index / 2 : index;
    if (i >= n) return;
    G2Affine de;
    bool de_ok = true;
    if (paired) {
        de_ok = g2_from_bytes129_checked<true>(de, self_de129 + i * 129);
        if (threadIdx.x & 1) return;
    } else if (!inputs.p) {
        de_ok = g2_from_bytes129_checked(de, self_de129 + i * 129);
    }
    const size_t dst = scaled ? n + i : i;
    valid[dst] = 0;
    // When staging both pairings, the first group validates de once and
    // publishes both copies. The second group computes [r]R concurrently.
    if (inputs.p) {
        inputs.p[dst] = SM9_P1_TABLE[0];
        if (!scaled) {
            inputs.q[i] = SM9_P2_TABLE[0];
            if (split) inputs.q[n + i] = SM9_P2_TABLE[0];
        }
    }
    G1Affine sR, pR;
    if (!de_ok || !g1_from_bytes65_checked(sR, self_R65 + i * 65) ||
        !g1_from_bytes65_checked(pR, peer_R65 + i * 65)) return;
    U256 r; sm9_u256_from_be(r, self_r32 + i * 32);
    if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) return;
    if (scaled) {
        G1Jac jR;
        small_mul_g1(jR, pR, r);
        if (jR.inf) return;
        g1_to_affine_ct(pR, jR);
    }
    if (inputs.p) {
        inputs.p[dst] = pR;
        if (!scaled) {
            inputs.q[i] = de;
            if (split) inputs.q[n + i] = de;
        }
        valid[dst] = 1;
        return;
    }
    Fp12 peer;
    sm9_pairing_dev(peer, pR, de);
    pairs[dst] = peer;
    if (!split) {
        Fp12 g3;
        gt_exp_gls(g3, peer, r);
        pairs[n + i] = g3;
    }
    valid[dst] = 1;
}

__global__ void k_api_sm9_ka_skey(int is_initiator, const Fp12* __restrict__ g_base,
                                  const Fp12* __restrict__ gt_tbl,
                                  const uint8_t* __restrict__ self_de129,
                                  const uint8_t* __restrict__ self_r32,
                                  const uint8_t* __restrict__ self_R65,
                                  const uint8_t* __restrict__ peer_R65,
                                  const uint8_t* __restrict__ self_ids,
                                  const size_t* __restrict__ self_id_offs, const size_t* __restrict__ self_id_lens,
                                  const uint8_t* __restrict__ peer_ids,
                                  const size_t* __restrict__ peer_id_offs, const size_t* __restrict__ peer_id_lens,
                                  int klen, uint8_t* __restrict__ sk_out,
                                  uint8_t* __restrict__ ok_out, size_t n, const Fp12* pairs, bool coop = false, const Fp12* powers = nullptr) {
    const Sm9Group group(coop && !powers);
    for (size_t i = group.first(); i < n; i += group.stride()) {
        G2Affine de; G1Affine sR, pR;
        const bool valid = pairs
            ? group.flag(ok_out + i) && (!coop || group.flag(ok_out + n + i))
            : g2_from_bytes129_checked(de, self_de129 + i * 129);
        if (!valid ||
            !g1_from_bytes65_checked(sR, self_R65 + i * 65) ||
            !g1_from_bytes65_checked(pR, peer_R65 + i * 65)) {
            if (!group.lane) ok_out[i] = 0u;
            continue;
        }
        U256 r; sm9_u256_from_be(r, self_r32 + i * 32);
        if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) {
            if (!group.lane) ok_out[i] = 0u;
            continue;
        }

        Fp12 g1, g2, g3;
        if (pairs) {
            Fp12 local;
            if (powers) local = powers[i];
            else if (coop) sm9_gt_power4(local, gt_tbl, r, group);
            else      fp12_pow_gls_w5_tbl(local, gt_tbl, r);
            if (group.lane) continue;
            g1 = is_initiator ? local : pairs[i];
            g2 = is_initiator ? pairs[i] : local;
            g3 = pairs[n + i];
        } else if (is_initiator) {
            if (gt_tbl) fp12_pow_gls_w5_tbl(g1, gt_tbl, r);
            else        gt_exp_gls(g1, *g_base, r);
            sm9_pairing_dev(g2, pR, de);
            gt_exp_gls(g3, g2, r);
        } else {
            sm9_pairing_dev(g1, pR, de);
            if (gt_tbl) fp12_pow_gls_w5_tbl(g2, gt_tbl, r);
            else        gt_exp_gls(g2, *g_base, r);
            gt_exp_gls(g3, g1, r);
        }

        const uint8_t* s_ptr = (self_id_lens[i] > 0) ? (self_ids + self_id_offs[i]) : nullptr;
        const uint8_t* p_ptr = (peer_id_lens[i] > 0) ? (peer_ids + peer_id_offs[i]) : nullptr;
        const uint8_t* idA = is_initiator ? s_ptr : p_ptr;
        int idA_len        = is_initiator ? (int)self_id_lens[i] : (int)peer_id_lens[i];
        const uint8_t* idB = is_initiator ? p_ptr : s_ptr;
        int idB_len        = is_initiator ? (int)peer_id_lens[i] : (int)self_id_lens[i];
        const G1Affine& RA = is_initiator ? sR : pR;
        const G1Affine& RB = is_initiator ? pR : sR;

        Sm3StreamDev st;
        st.init();
        st.update(idA, idA_len);
        st.update(idB, idB_len);
        st.update_u256_mont_be(RA.x); st.update_u256_mont_be(RA.y);
        st.update_u256_mont_be(RB.x); st.update_u256_mont_be(RB.y);
        st.update_fp12_mont_be(g1);
        st.update_fp12_mont_be(g2);
        st.update_fp12_mont_be(g3);
        uint8_t* dst = sk_out + i * (size_t)klen;
        st.finish_kdf(dst, klen);
        uint8_t nz = 0;
        for (int j = 0; j < klen; ++j) nz |= dst[j];
        ok_out[i] = (nz != 0u) ? 1u : 0u;
    }
}

// ============================================================================
// Host Validation, Unbiased CSPRNG Sampling, and Safe RAII Wrappers
// ============================================================================
static const uint8_t SM9_N_BE[32] = {
    0xB6,0x40,0x00,0x00,0x02,0xA3,0xA6,0xF1, 0xD6,0x03,0xAB,0x4F,0xF5,0x8E,0xC7,0x44,
    0x49,0xF2,0x93,0x4B,0x18,0xEA,0x8B,0xEE, 0xE5,0x6E,0xE1,0x9C,0xD6,0x9E,0xCF,0x25
};

static bool sm9_scalar_is_valid_host(const uint8_t s[32]) {
    uint8_t nz = 0;
    for (int i = 0; i < 32; ++i) nz |= s[i];
    if (nz == 0) return false;
    return std::memcmp(s, SM9_N_BE, 32) < 0;
}

static bool sm9_sample_csprng_scalar(uint8_t out32[32]) {
    // Unbiased rejection sampling uniformly over [1, N - 1] (accept prob = N / 2^256 ~= 71.2%)
    for (int tries = 0; tries < 256; ++tries) {
        if (!fill_csprng_bytes(out32, 32)) return false;
        if (sm9_scalar_is_valid_host(out32)) return true;
    }
    return false;
}

static bool sm9_sample_range(uint8_t* dst, size_t n) {
    if (n == 0) return true;
    if (!fill_csprng_bytes(dst, n * 32)) return false;
    if (n < 32) {
        for (size_t i = 0; i < n; ++i) {
            auto* s = dst + 32 * i;
            if (!sm9_scalar_is_valid_host(s) && !sm9_sample_csprng_scalar(s)) return false;
        }
        return true;
    }
    // Redraw rejected candidates in small batches from the same OS RNG.
    // Each retry consumes a fresh, disjoint 32-byte sample. Wipe leftovers
    // even when a refill fails. Keep the original 256 retries per scalar.
    uint8_t pool[64 * 32];
    SecureZeroGuard guard(pool, sizeof(pool));
    size_t next = sizeof(pool);
    for (size_t i = 0; i < n; ++i) {
        auto* s = dst + 32 * i;
        for (int tries = 0; !sm9_scalar_is_valid_host(s); ++tries) {
            if (tries == 256) return false;
            if (next == sizeof(pool)) {
                if (!fill_csprng_bytes(pool, sizeof(pool))) return false;
                next = 0;
            }
            std::memcpy(s, pool + next, 32);
            next += 32;
        }
    }
    return true;
}

// Partition fresh OS draws into disjoint ranges. Each range still uses the
// same rejection checks, retry bound and local wipe. The caller drains the
// queue too, so an unavailable helper never leaves an unfilled range.
static bool sm9_sample_csprng_scalars(uint8_t* dst, size_t n) {
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
    if (n >= 512) {
        cuda_team::Team team;
        if (team.claim(2)) {
            constexpr size_t chunk = 128;
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
            auto fill = [&]() noexcept {
                for (;;) {
                    const auto off = next.fetch_add(chunk, std::memory_order_relaxed);
                    if (off >= n) return;
                    if (!sm9_sample_range(dst + 32 * off, std::min(n - off, chunk))) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            };
            auto run = [](void* p) noexcept { (*static_cast<decltype(fill)*>(p))(); };
            team.submit_optional(0, run, &fill);
            team.submit_optional(1, run, &fill);
            fill();
            team.cancel_or_join();
            return ok.load(std::memory_order_relaxed);
        }
    }
#endif
    return sm9_sample_range(dst, n);
}

static bool sm9_checked_span_end(const size_t* offs, const size_t* lens, size_t n, size_t& out_bytes) {
    size_t mx = 0;
    for (size_t i = 0; i < n; ++i) {
        if (lens[i] > (size_t)INT_MAX) return false;
        if (lens[i] > 0) {
            if (offs[i] > std::numeric_limits<size_t>::max() - lens[i]) return false;
            size_t e = offs[i] + lens[i];
            if (e > mx) mx = e;
        }
    }
    out_bytes = mx;
    return true;
}

// The GT table can also pay off for a single request. On allocation
// failure the null pointer selects scalar exponentiation in the caller.
static bool sm9_prepare_optional_gt_storage(CudaBuffer<Fp12>& table) {
    const cudaError_t err = table.alloc(API_GT_TBL_LEN);
    return err == cudaSuccess || err == cudaErrorMemoryAllocation;
}

// Optional scratch for one public encryption master. The first 513 entries
// hold the expanded table and the trailing 65 entries stage the row bases.
static bool sm9_prepare_g1_windows(CudaBuffer<G1Affine>& windows, size_t n) {
    if (!detail::host_pairing_available || n > API_COOP_LIMIT) return true;
    const auto err = windows.alloc(G1_TABLE_POINTS + detail::g1_rows);
    return err == cudaSuccess || err == cudaErrorMemoryAllocation;
}

static inline unsigned sm9_grid_dim(size_t n, unsigned block_dim) {
    size_t g = (n + block_dim - 1) / block_dim;
    return (unsigned)std::min<size_t>(g, 65535u);
}

bool sm9_h1_batch_cuda(const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                       uint8_t hid, uint8_t* h1_32_out, size_t n) {
    if (n == 0) return true;
    if (!id_offsets || !id_lengths || !h1_32_out) return false;
    if (n > std::numeric_limits<size_t>::max() / 32 ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !ids) return false;

    CudaBuffer<uint8_t> d_ids, d_out;
    CudaBuffer<size_t> d_off, d_len;
    if (id_bytes) {
        if ((d_ids.alloc(id_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ids.get(), ids, id_bytes, cudaMemcpyHostToDevice));
    }
    if ((d_off.alloc(n) != cudaSuccess) || (d_len.alloc(n) != cudaSuccess) || (d_out.alloc(n * 32) != cudaSuccess)) return false;
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_off.get(), id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_len.get(), id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));

    k_api_sm9_h1<<<sm9_grid_dim(n, 64), 64>>>(d_ids.get(), d_off.get(), d_len.get(), hid, d_out.get(), n);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(h1_32_out, d_out.get(), n * 32, cudaMemcpyDeviceToHost));
    return true;
}

bool sm9_ibs_master_pubkey_cuda(const uint8_t ks32[32], uint8_t ppubs129_out[129]) {
    if (!ks32 || !ppubs129_out) return false;
    if (!sm9_scalar_is_valid_host(ks32)) return false;
    CudaBuffer<uint8_t> d_k(true), d_p;
    CudaBuffer<int> d_ok;
    if ((d_k.alloc(32) != cudaSuccess) || (d_p.alloc(129) != cudaSuccess) || (d_ok.alloc(1) != cudaSuccess)) return false;
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_k.get(), ks32, 32, cudaMemcpyHostToDevice));
    k_api_sm9_ibs_mpk<<<1, 1>>>(d_k.get(), d_p.get(), d_ok.get());
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    int h_ok = 0;
    GUOMI_CUDA_TRY(cudaMemcpy(&h_ok, d_ok.get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (!h_ok) return false;
    GUOMI_CUDA_TRY(cudaMemcpy(ppubs129_out, d_p.get(), 129, cudaMemcpyDeviceToHost));
    return true;
}

bool sm9_ibe_master_pubkey_cuda(const uint8_t ke32[32], uint8_t ppube65_out[65]) {
    if (!ke32 || !ppube65_out) return false;
    if (!sm9_scalar_is_valid_host(ke32)) return false;
    CudaBuffer<uint8_t> d_k(true), d_p;
    CudaBuffer<int> d_ok;
    if ((d_k.alloc(32) != cudaSuccess) || (d_p.alloc(65) != cudaSuccess) || (d_ok.alloc(1) != cudaSuccess)) return false;
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_k.get(), ke32, 32, cudaMemcpyHostToDevice));
    k_api_sm9_ibe_mpk<<<1, 1>>>(d_k.get(), d_p.get(), d_ok.get());
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    int h_ok = 0;
    GUOMI_CUDA_TRY(cudaMemcpy(&h_ok, d_ok.get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (!h_ok) return false;
    GUOMI_CUDA_TRY(cudaMemcpy(ppube65_out, d_p.get(), 65, cudaMemcpyDeviceToHost));
    return true;
}

bool sm9_ibs_keygen_batch_cuda(const uint8_t ks32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* dsa65_out, size_t n) {
    if (n == 0) return true;
    if (!ks32 || !id_offsets || !id_lengths || !dsa65_out) return false;
    if (!sm9_scalar_is_valid_host(ks32)) return false;
    if (n > std::numeric_limits<size_t>::max() / 65 ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !ids) return false;

    // One allocation for the fixed-size fields, scrubbed as a unit.
    constexpr size_t stride = 2 * sizeof(size_t) + 65;
    if (n > (SIZE_MAX - 32 - sizeof(int)) / stride) return false;
    CudaBuffer<uint8_t> fields(true), d_ids;
    GUOMI_CUDA_TRY(fields.alloc(n * stride + 32 + sizeof(int)));
    uint8_t* d_k = fields.get();
    auto* d_off = reinterpret_cast<size_t*>(d_k + 32);
    auto* d_len = d_off + n;
    auto* d_err = reinterpret_cast<int*>(d_len + n);
    auto* d_out = reinterpret_cast<uint8_t*>(d_err + 1);
    GUOMI_CUDA_TRY(cudaMemsetAsync(d_err, 0, sizeof(int)));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_k, ks32, 32, cudaMemcpyHostToDevice));
    if (id_bytes) {
        if ((d_ids.alloc(id_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ids.get(), ids, id_bytes, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_off, id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_len, id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    const bool coop = n <= API_COOP_LIMIT;
    k_api_sm9_ibs_keygen<<<sm9_grid_dim(n, coop ? 8 : 32), 32>>>(
        d_k, d_ids.get(), d_off, d_len, d_out, d_err, n, coop);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    int h_err = 0;
    GUOMI_CUDA_TRY(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return false;
    GUOMI_CUDA_TRY(cudaMemcpy(dsa65_out, d_out, n * 65, cudaMemcpyDeviceToHost));
    return true;
}

static bool sm9_g2_keygen_common(const uint8_t ke32[32], uint8_t hid,
                                 const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                 uint8_t* de129_out, size_t n) {
    if (n == 0) return true;
    if (!ke32 || !id_offsets || !id_lengths || !de129_out) return false;
    if (!sm9_scalar_is_valid_host(ke32)) return false;
    if (n > std::numeric_limits<size_t>::max() / 129 ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !ids) return false;

    CudaBuffer<uint8_t> d_k(true), d_ids, d_out(true);
    CudaBuffer<size_t> d_off, d_len;
    CudaBuffer<int> d_err;
    if ((d_k.alloc(32) != cudaSuccess) || (d_off.alloc(n) != cudaSuccess) || (d_len.alloc(n) != cudaSuccess) || (d_out.alloc(n * 129) != cudaSuccess) || (d_err.alloc(1) != cudaSuccess)) return false;
    GUOMI_CUDA_TRY(cudaMemsetAsync(d_err.get(), 0, sizeof(int)));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_k.get(), ke32, 32, cudaMemcpyHostToDevice));
    if (id_bytes) {
        if ((d_ids.alloc(id_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ids.get(), ids, id_bytes, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_off.get(), id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_len.get(), id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    k_api_sm9_g2_keygen<<<sm9_grid_dim(n, 32), 32>>>(
        d_k.get(), hid, d_ids.get(), d_off.get(), d_len.get(), d_out.get(), d_err.get(), n);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    int h_err = 0;
    GUOMI_CUDA_TRY(cudaMemcpy(&h_err, d_err.get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return false;
    GUOMI_CUDA_TRY(cudaMemcpy(de129_out, d_out.get(), n * 129, cudaMemcpyDeviceToHost));
    return true;
}

bool sm9_ibe_keygen_batch_cuda(const uint8_t ke32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* deb129_out, size_t n) {
    return sm9_g2_keygen_common(ke32, HID_ENC, ids, id_offsets, id_lengths, deb129_out, n);
}

bool sm9_ka_keygen_batch_cuda(const uint8_t ke32[32],
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              uint8_t* de129_out, size_t n) {
    return sm9_g2_keygen_common(ke32, HID_EXCH, ids, id_offsets, id_lengths, de129_out, n);
}

bool sm9_ibs_sign_batch_cuda(const uint8_t ppubs129[129], const uint8_t* dsa65_list,
                             const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                             uint8_t* h32_out, uint8_t* s65_out, size_t n,
                             const uint8_t* optional_r32) {
    if (n == 0) return true;
    if (!ppubs129 || !dsa65_list || !msg_offsets || !msg_lengths || !h32_out || !s65_out) return false;
    if (n > std::numeric_limits<size_t>::max() / 65 ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t msg_bytes = 0;
    if (!sm9_checked_span_end(msg_offsets, msg_lengths, n, msg_bytes)) return false;
    if (msg_bytes > 0 && !msgs) return false;

    if constexpr (detail::host_pairing_available) {
        if (n >= 512) detail::prepare_public_workers();
    }
    CudaBuffer<uint8_t> d_mpk;
    CudaBuffer<Fp12> d_g, d_gt_tbl;
    CudaBuffer<int> d_ok;
    if (!sm9_prepare_optional_gt_storage(d_gt_tbl)) return false;
    const bool use_gt_tbl = d_gt_tbl.get() != nullptr;
    const bool host_pair = detail::host_pairing_available && use_gt_tbl;
    if (!host_pair) {
        GUOMI_CUDA_TRY(d_mpk.alloc(129));
        GUOMI_CUDA_TRY(d_ok.alloc(1));
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_mpk.get(), ppubs129, 129, cudaMemcpyHostToDevice));
        GUOMI_CUDA_TRY(d_g.alloc(1));
        k_api_sm9_prep_ibs<<<1, use_gt_tbl ? 13 : 1>>>(d_mpk.get(), nullptr, d_g.get(), d_gt_tbl.get(), d_ok.get());
        GUOMI_CUDA_TRY(cudaGetLastError());
    }
    // Validate the public key before using caller-supplied scalars or uploading secrets.
    SecureByteVector h_r(n * 32);
    const bool rng_ok = optional_r32 || sm9_sample_csprng_scalars(h_r.data(), n);
    G2Affine master;
    int h_ok = 0;
    if constexpr (detail::host_pairing_available) {
        if (host_pair) h_ok = detail::decode_signing_master(master, ppubs129);
    }
    if (!host_pair)
        GUOMI_CUDA_TRY(cudaMemcpy(&h_ok, d_ok.get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (!h_ok || !rng_ok) return false;
    if (optional_r32) std::memcpy(h_r.data(), optional_r32, n * 32);

    CudaBuffer<uint8_t> d_dsa(true), d_msgs, d_r(true), d_h, d_s, d_ret;
    CudaBuffer<size_t> d_off, d_len;
    if ((d_dsa.alloc(n * 65) != cudaSuccess) || (d_off.alloc(n) != cudaSuccess) || (d_len.alloc(n) != cudaSuccess) ||
        (d_r.alloc(n * 32) != cudaSuccess) || (d_h.alloc(n * 32) != cudaSuccess) || (d_s.alloc(n * 65) != cudaSuccess) || (d_ret.alloc(n) != cudaSuccess)) {
        return false;
    }
    if (msg_bytes) {
        if ((d_msgs.alloc(msg_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_msgs.get(), msgs, msg_bytes, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_dsa.get(), dsa65_list,  n * 65,             cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_off.get(), msg_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_len.get(), msg_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemsetAsync(d_ret.get(), 1, n));

    if constexpr (detail::host_pairing_available) {
        if (host_pair) GUOMI_CUDA_TRY(sm9_expand_public(master, d_gt_tbl.get()));
    }

    PreparedPowers pre;
    if (use_gt_tbl && !pre.prepare(n)) return false;
    std::vector<uint8_t> h_ret(n, 1u);
    bool success = false;
    int max_attempts = optional_r32 ? 1 : 8;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (cudaMemcpyAsync(d_r.get(), h_r.data(), n * 32, cudaMemcpyHostToDevice) != cudaSuccess) break;
        const bool coop = use_gt_tbl && n <= API_COOP_LIMIT;
        if (coop && pre.run(d_r.get(), d_gt_tbl.get(), n) != cudaSuccess) break;
        k_api_sm9_ibs_sign<<<sm9_grid_dim(n, coop && !pre.get() ? 8 : 32), 32>>>(
            d_g.get(), d_gt_tbl.get(), d_dsa.get(), d_msgs.get(), d_off.get(), d_len.get(),
            d_r.get(), d_h.get(), d_s.get(), d_ret.get(), n, coop, pre.get());
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) break;
        if (cudaMemcpy(h_ret.data(), d_ret.get(), n, cudaMemcpyDeviceToHost) != cudaSuccess) break;
        bool any_retry = false, hard_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_ret[i] == 2u) { hard_err = true; break; }
            if (h_ret[i] != 0u) {
                any_retry = true;
                if (optional_r32) break;
                if (!sm9_sample_csprng_scalar(h_r.data() + i * 32)) { hard_err = true; break; }
            }
        }
        if (hard_err) break;
        if (!any_retry) { success = true; break; }
    }
    h_r.wipe();
    if (success) {
        GUOMI_CUDA_TRY(cudaMemcpy(h32_out, d_h.get(), n * 32, cudaMemcpyDeviceToHost));
        GUOMI_CUDA_TRY(cudaMemcpy(s65_out, d_s.get(), n * 65, cudaMemcpyDeviceToHost));
    }
    return success;
}

bool sm9_ibs_verify_batch_cuda(const uint8_t ppubs129[129],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                               const uint8_t* h32_list, const uint8_t* s65_list,
                               uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    if (!ppubs129 || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths || !h32_list || !s65_list || !valid_out)
        return false;
    if (n > std::numeric_limits<size_t>::max() / 65 ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t id_bytes = 0, msg_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes) ||
        !sm9_checked_span_end(msg_offsets, msg_lengths, n, msg_bytes)) return false;
    if ((id_bytes > 0 && !ids) || (msg_bytes > 0 && !msgs)) return false;

    CudaBuffer<uint8_t> d_mpk;
    CudaBuffer<G2Affine> d_ppubs_aff;
    CudaBuffer<Fp12> d_g, d_gt_tbl;
    CudaBuffer<int> d_ok;
    if ((d_mpk.alloc(129) != cudaSuccess) || (d_ppubs_aff.alloc(1) != cudaSuccess) || (d_g.alloc(1) != cudaSuccess) || (d_ok.alloc(1) != cudaSuccess)) return false;
    if (!sm9_prepare_optional_gt_storage(d_gt_tbl)) return false;
    const bool use_gt_tbl = d_gt_tbl.get() != nullptr;

    CudaBuffer<Fp12> d_pairs;
    if (use_gt_tbl && n <= API_PARALLEL_PAIR_LIMIT) {
        const cudaError_t err = d_pairs.alloc(n);
        if (err != cudaSuccess && err != cudaErrorMemoryAllocation) return false;
    }
    const bool parallel = d_pairs.get() != nullptr;
    const bool host_check = detail::host_pairing_available && parallel;
    G2Affine master;
    if constexpr (detail::host_pairing_available) {
        if (host_check) {
            if (!detail::decode_signing_master(master, ppubs129)) return false;
            GUOMI_CUDA_TRY(cudaMemcpy(d_ppubs_aff.get(), &master, sizeof(master), cudaMemcpyHostToDevice));
        }
    }
    if (!host_check) {
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_mpk.get(), ppubs129, 129, cudaMemcpyHostToDevice));
        if (parallel) {
            k_api_sm9_check_master<<<1, 1>>>(d_mpk.get(), d_ppubs_aff.get(), d_ok.get());
        } else {
            k_api_sm9_prep_ibs<<<1, use_gt_tbl ? 13 : 1>>>(d_mpk.get(), d_ppubs_aff.get(), d_g.get(), d_gt_tbl.get(), d_ok.get());
        }
        GUOMI_CUDA_TRY(cudaGetLastError());
        int h_ok = 0;
        GUOMI_CUDA_TRY(cudaMemcpy(&h_ok, d_ok.get(), sizeof(int), cudaMemcpyDeviceToHost));
        if (!h_ok) return false;
    }

    CudaBuffer<uint8_t> d_ids, d_msgs, d_h, d_s, d_v;
    CudaBuffer<size_t> d_ioff, d_ilen, d_moff, d_mlen;
    if (id_bytes) {
        if ((d_ids.alloc(id_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ids.get(), ids, id_bytes, cudaMemcpyHostToDevice));
    }
    if (msg_bytes) {
        if ((d_msgs.alloc(msg_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_msgs.get(), msgs, msg_bytes, cudaMemcpyHostToDevice));
    }
    if ((d_ioff.alloc(n) != cudaSuccess) || (d_ilen.alloc(n) != cudaSuccess) || (d_moff.alloc(n) != cudaSuccess) || (d_mlen.alloc(n) != cudaSuccess) ||
        (d_h.alloc(n * 32) != cudaSuccess) || (d_s.alloc(n * 65) != cudaSuccess) || (d_v.alloc(n) != cudaSuccess)) return false;
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ioff.get(), id_offsets,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ilen.get(), id_lengths,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_moff.get(), msg_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_mlen.get(), msg_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_h.get(),    h32_list,    n * 32,             cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_s.get(),    s65_list,    n * 65,             cudaMemcpyHostToDevice));

    SmallPairingBatch batch;
    if (host_check && !batch.prepare(n, d_pairs.get())) return false;
    PreparedPowers pre;
    if (batch.result && !pre.prepare(n)) return false;
    if (parallel) {
        k_api_sm9_ibs_pairings<<<sm9_grid_dim(n, batch.result && n <= API_COOP_LIMIT ? 8 : 32) + 1, 32>>>(
            d_ppubs_aff.get(), d_gt_tbl.get(), d_ids.get(), d_ioff.get(), d_ilen.get(),
            d_h.get(), d_s.get(), d_v.get(), d_pairs.get(), n, batch.inputs);
        GUOMI_CUDA_TRY(cudaGetLastError());
        if constexpr (detail::host_pairing_available) {
            if (batch.result) {
                GUOMI_CUDA_TRY(batch.run());
                GUOMI_CUDA_TRY(pre.expand_and_run(master, d_gt_tbl.get(), d_h.get(), n));
            }
        }
    }
    const bool coop = parallel && n <= API_COOP_LIMIT;
    k_api_sm9_ibs_verify<<<sm9_grid_dim(n, coop && !pre.get() ? 8 : 32), 32>>>(
        d_ppubs_aff.get(), d_g.get(), d_gt_tbl.get(),
        d_ids.get(), d_ioff.get(), d_ilen.get(),
        d_msgs.get(), d_moff.get(), d_mlen.get(),
        d_h.get(), d_s.get(), d_v.get(), n, d_pairs.get(), coop, pre.get());
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(valid_out, d_v.get(), n, cudaMemcpyDeviceToHost));
    return true;
}

bool sm9_ibe_kem_encap_batch_cuda(const uint8_t ppube65[65],
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  size_t klen, uint8_t* c65_out, uint8_t* key_out, size_t n,
                                  const uint8_t* optional_r32) {
    if (n == 0) return true;
    if (!ppube65 || !id_offsets || !id_lengths || !c65_out || !key_out || klen == 0 || klen > (size_t)INT_MAX)
        return false;
    if (n > std::numeric_limits<size_t>::max() / 65 ||
        n > std::numeric_limits<size_t>::max() / klen ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !ids) return false;

    if constexpr (detail::host_pairing_available) {
        if (n >= 512) detail::prepare_public_workers();
    }
    CudaBuffer<uint8_t> d_mpk;
    CudaBuffer<G1Affine> d_ppube_aff;
    CudaBuffer<Fp12> d_g, d_gt_tbl;
    CudaBuffer<int> d_ok;
    if ((d_mpk.alloc(65) != cudaSuccess) || (d_ppube_aff.alloc(1) != cudaSuccess) || (d_g.alloc(1) != cudaSuccess) || (d_ok.alloc(1) != cudaSuccess)) return false;
    if (!sm9_prepare_optional_gt_storage(d_gt_tbl)) return false;
    const bool use_gt_tbl = d_gt_tbl.get() != nullptr;

    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_mpk.get(), ppube65, 65, cudaMemcpyHostToDevice));
    const bool parallel = use_gt_tbl && n <= API_PARALLEL_PAIR_LIMIT;
    if (parallel) {
        k_api_sm9_check_master<<<1, 1>>>(d_mpk.get(), d_ppube_aff.get(), d_ok.get());
    } else {
        k_api_sm9_prep_ibe<<<1, use_gt_tbl ? 13 : 1>>>(d_mpk.get(), d_ppube_aff.get(), d_g.get(), d_gt_tbl.get(), d_ok.get());
    }
    GUOMI_CUDA_TRY(cudaGetLastError());
    // Generate fresh scalars while the device validates the MPK.
    // Wait for validation before using any caller-supplied scalars or uploading secrets.
    SecureByteVector h_r(n * 32);
    const bool rng_ok = optional_r32 || sm9_sample_csprng_scalars(h_r.data(), n);
    int h_ok = 0;
    GUOMI_CUDA_TRY(cudaMemcpy(&h_ok, d_ok.get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (!h_ok || !rng_ok) return false;
    if (optional_r32) std::memcpy(h_r.data(), optional_r32, n * 32);

    const bool host_pair = detail::host_pairing_available && parallel;
    G1Affine master;
    if (host_pair)
        GUOMI_CUDA_TRY(cudaMemcpy(&master, d_ppube_aff.get(), sizeof(master), cudaMemcpyDeviceToHost));

    CudaBuffer<uint8_t> d_ids, d_r(true), d_c, d_k(true), d_ret;
    CudaBuffer<size_t> d_off, d_len;
    if ((d_off.alloc(n) != cudaSuccess) || (d_len.alloc(n) != cudaSuccess) || (d_r.alloc(n * 32) != cudaSuccess) ||
        (d_c.alloc(n * 65) != cudaSuccess) || (d_k.alloc(n * klen) != cudaSuccess) || (d_ret.alloc(n) != cudaSuccess)) {
        return false;
    }
    if (id_bytes) {
        if ((d_ids.alloc(id_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ids.get(), ids, id_bytes, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_off.get(), id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_len.get(), id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemsetAsync(d_ret.get(), 1, n));

    CudaBuffer<G1Affine> windows;
    if (host_pair && !sm9_prepare_g1_windows(windows, n)) return false;
    PreparedPowers pre;
    if (parallel && !pre.prepare(n)) return false;
    std::vector<uint8_t> h_ret(n, 1u);
    bool success = false;
    int max_attempts = optional_r32 ? 1 : 8;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (cudaMemcpyAsync(d_r.get(), h_r.data(), n * 32, cudaMemcpyHostToDevice) != cudaSuccess) break;
        // For retries, recompute the point with the fresh r and reuse the GT table.
        const bool staged = parallel && attempt == 0;
        if (staged) {
            if (windows.get()) {
                if (expand_public_g1(master, windows.get()) != cudaSuccess) break;
                k_sm9_public_g1_batch<<<sm9_grid_dim(n, 4), 32>>>(
                    windows.get(), d_ids.get(), d_off.get(), d_len.get(), d_r.get(), d_c.get(), d_ret.get(), n, HID_ENC);
            } else {
                k_api_sm9_ibe_points<<<sm9_grid_dim(n, 32) + 1, 32>>>(
                    d_ppube_aff.get(), host_pair ? nullptr : d_gt_tbl.get(), d_ids.get(), d_off.get(), d_len.get(),
                    d_r.get(), d_c.get(), d_ret.get(), n);
            }
            if (cudaGetLastError() != cudaSuccess) break;
            if constexpr (detail::host_pairing_available) {
                if (sm9_expand_public(master, d_gt_tbl.get()) != cudaSuccess) break;
            }
        }
        const bool coop = staged && n <= API_COOP_LIMIT;
        if (coop && pre.run(d_r.get(), d_gt_tbl.get(), n) != cudaSuccess) break;
        k_api_sm9_ibe_kem_encap<<<sm9_grid_dim(n, coop && !pre.get() ? 8 : 32), 32>>>(
            d_ppube_aff.get(), d_g.get(), d_gt_tbl.get(),
            d_ids.get(), d_off.get(), d_len.get(), d_r.get(), (int)klen,
            d_c.get(), d_k.get(), d_ret.get(), n, staged, coop, coop ? pre.get() : nullptr);
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) break;
        if (cudaMemcpy(h_ret.data(), d_ret.get(), n, cudaMemcpyDeviceToHost) != cudaSuccess) break;
        bool any_retry = false, hard_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_ret[i] == 2u) { hard_err = true; break; }
            if (h_ret[i] != 0u) {
                any_retry = true;
                if (optional_r32) break;
                if (!sm9_sample_csprng_scalar(h_r.data() + i * 32)) { hard_err = true; break; }
            }
        }
        if (hard_err) break;
        if (!any_retry) { success = true; break; }
    }
    h_r.wipe();
    if (success) {
        GUOMI_CUDA_TRY(cudaMemcpy(c65_out, d_c.get(), n * 65,   cudaMemcpyDeviceToHost));
        GUOMI_CUDA_TRY(cudaMemcpy(key_out, d_k.get(), n * klen, cudaMemcpyDeviceToHost));
    }
    return success;
}

bool sm9_ibe_kem_decap_batch_cuda(const uint8_t* deb129_list,
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  const uint8_t* c65_list, size_t klen, uint8_t* key_out, size_t n) {
    if (n == 0) return true;
    if (!deb129_list || !id_offsets || !id_lengths || !c65_list || !key_out || klen == 0 || klen > (size_t)INT_MAX)
        return false;
    if (n > std::numeric_limits<size_t>::max() / 129 ||
        n > std::numeric_limits<size_t>::max() / klen ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !ids) return false;

    CudaBuffer<uint8_t> d_de(true), d_ids, d_c, d_k(true), d_ok;
    CudaBuffer<size_t> d_off, d_len;
    if ((d_de.alloc(n * 129) != cudaSuccess) || (d_off.alloc(n) != cudaSuccess) || (d_len.alloc(n) != cudaSuccess) ||
        (d_c.alloc(n * 65) != cudaSuccess) || (d_k.alloc(n * klen) != cudaSuccess) || (d_ok.alloc(n) != cudaSuccess)) return false;
    if (id_bytes) {
        if ((d_ids.alloc(id_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ids.get(), ids, id_bytes, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_de.get(),  deb129_list, n * 129,            cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_off.get(), id_offsets,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_len.get(), id_lengths,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_c.get(),   c65_list,    n * 65,             cudaMemcpyHostToDevice));

    SmallPairingBatch batch;
    if (!batch.prepare(n)) return false;
    if (batch.result) {
        k_api_sm9_decap_inputs<<<sm9_grid_dim(n, 16), 32>>>(d_de.get(), d_c.get(), d_ok.get(), n, batch.inputs);
        GUOMI_CUDA_TRY(cudaGetLastError());
        GUOMI_CUDA_TRY(batch.run());
    }
    k_api_sm9_ibe_kem_decap<<<sm9_grid_dim(n, 32), 32>>>(
        d_de.get(), d_ids.get(), d_off.get(), d_len.get(), d_c.get(), (int)klen, d_k.get(), d_ok.get(), n,
        batch.inputs.p, batch.result);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ok(n);
    GUOMI_CUDA_TRY(cudaMemcpy(h_ok.data(), d_ok.get(), n, cudaMemcpyDeviceToHost));
    bool all_ok = true;
    for (uint8_t v : h_ok) if (!v) all_ok = false;
    if (all_ok) GUOMI_CUDA_TRY(cudaMemcpy(key_out, d_k.get(), n * klen, cudaMemcpyDeviceToHost));
    return all_ok;
}

bool sm9_ka_msg_exchange_batch_cuda(const uint8_t ppube65[65],
                                    const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                    const uint8_t* r32_list, uint8_t* r_pt65_out, size_t n) {
    if (n == 0) return true;
    if (!ppube65 || !peer_id_offsets || !peer_id_lengths || !r32_list || !r_pt65_out) return false;
    if (n > std::numeric_limits<size_t>::max() / 65 ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(peer_id_offsets, peer_id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !peer_ids) return false;

    constexpr size_t stride = 2 * sizeof(size_t) + 32 + 65 + 1;
    if (n > SIZE_MAX / stride) return false;
    CudaBuffer<uint8_t> fields(true), d_mpk, d_ids;
    if (id_bytes) GUOMI_CUDA_TRY(d_ids.alloc(id_bytes));
    // Reserve at most 768 KiB for the eight partial points per scalar.
    size_t extra = (detail::host_pairing_available && n <= API_COOP_LIMIT) ? n * 8 * sizeof(G1Partial) : 0;
    if (extra) {
        const auto err = fields.alloc(n * stride + extra);
        if (err == cudaErrorMemoryAllocation) extra = 0;
        else if (err != cudaSuccess) return false;
    }
    if (!extra) GUOMI_CUDA_TRY(fields.alloc(n * stride));
    auto* partial = extra ? reinterpret_cast<G1Partial*>(fields.get()) : nullptr;
    auto* d_off = reinterpret_cast<size_t*>(fields.get() + extra);
    auto* d_len = d_off + n;
    auto* d_r = reinterpret_cast<uint8_t*>(d_len + n);
    auto* d_out = d_r + n * 32;
    auto* d_ok = d_out + n * 65;
    CudaBuffer<G1Affine> windows;
    if (!sm9_prepare_g1_windows(windows, n)) return false;
    G1Affine master;
    if constexpr (detail::host_pairing_available) {
        if (windows && !detail::decode_encryption_master(master, ppube65)) return false;
    }
    if (!windows) {
        GUOMI_CUDA_TRY(d_mpk.alloc(65));
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_mpk.get(), ppube65, 65, cudaMemcpyHostToDevice));
    }
    if (id_bytes) GUOMI_CUDA_TRY(cudaMemcpyAsync(d_ids.get(), peer_ids, id_bytes, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_off, peer_id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_len, peer_id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_r,   r32_list,        n * 32,             cudaMemcpyHostToDevice));

    const bool coop = n <= API_COOP_LIMIT;
    if (windows) {
        if (partial) {
            k_sm9_public_g1_batch<G1Pass::Fixed><<<sm9_grid_dim(n, 4), 32>>>(
                nullptr, d_ids.get(), d_off, d_len, d_r, nullptr, d_ok, n, HID_EXCH, partial);
            GUOMI_CUDA_TRY(cudaGetLastError());
        }
        GUOMI_CUDA_TRY(expand_public_g1(master, windows.get()));
        if (partial)
            k_sm9_public_g1_batch<G1Pass::Finish><<<sm9_grid_dim(n, 4), 32>>>(
                windows.get(), nullptr, nullptr, nullptr, d_r, d_out, d_ok, n, HID_EXCH, partial);
        else
            k_sm9_public_g1_batch<<<sm9_grid_dim(n, 4), 32>>>(
                windows.get(), d_ids.get(), d_off, d_len, d_r, d_out, d_ok, n, HID_EXCH);
    } else {
        k_api_sm9_ka_msg_exch<<<sm9_grid_dim(n, coop ? 8 : 32), 32>>>(
            d_mpk.get(), d_ids.get(), d_off, d_len, d_r, d_out, d_ok, n, coop);
    }
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ok(n);
    GUOMI_CUDA_TRY(cudaMemcpy(h_ok.data(), d_ok, n, cudaMemcpyDeviceToHost));
    bool all_ok = true;
    for (uint8_t v : h_ok) if (!v) all_ok = false;
    if (all_ok) GUOMI_CUDA_TRY(cudaMemcpy(r_pt65_out, d_out, n * 65, cudaMemcpyDeviceToHost));
    return all_ok;
}

bool sm9_ka_session_key_batch_cuda(bool is_initiator, const uint8_t ppube65[65],
                                   const uint8_t* self_de129_list, const uint8_t* self_r32_list,
                                   const uint8_t* self_R65_list, const uint8_t* peer_R65_list,
                                   const uint8_t* self_ids, const size_t* self_id_offsets, const size_t* self_id_lengths,
                                   const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                   size_t klen, uint8_t* sk_out, size_t n) {
    if (n == 0) return true;
    if (!ppube65 || !self_de129_list || !self_r32_list || !self_R65_list || !peer_R65_list ||
        !self_id_offsets || !self_id_lengths || !peer_id_offsets || !peer_id_lengths ||
        !sk_out || klen == 0 || klen > (size_t)INT_MAX)
        return false;
    if (n > std::numeric_limits<size_t>::max() / 129 ||
        n > std::numeric_limits<size_t>::max() / klen ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return false;
    size_t s_id_bytes = 0, p_id_bytes = 0;
    if (!sm9_checked_span_end(self_id_offsets, self_id_lengths, n, s_id_bytes) ||
        !sm9_checked_span_end(peer_id_offsets, peer_id_lengths, n, p_id_bytes)) return false;
    if ((s_id_bytes > 0 && !self_ids) || (p_id_bytes > 0 && !peer_ids)) return false;

    CudaBuffer<uint8_t> d_mpk;
    CudaBuffer<Fp12> d_g, d_gt_tbl;
    CudaBuffer<int> d_ok;
    if ((d_mpk.alloc(65) != cudaSuccess) || (d_g.alloc(1) != cudaSuccess) || (d_ok.alloc(1) != cudaSuccess)) return false;
    if (!sm9_prepare_optional_gt_storage(d_gt_tbl)) return false;
    const bool use_gt_tbl = d_gt_tbl.get() != nullptr;
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_mpk.get(), ppube65, 65, cudaMemcpyHostToDevice));
    CudaBuffer<Fp12> d_pairs(true);
    CudaBuffer<G1Affine> d_ppube;
    if (use_gt_tbl && n <= API_PARALLEL_PAIR_LIMIT) {
        cudaError_t err = d_ppube.alloc(1);
        if (err == cudaSuccess) err = d_pairs.alloc(n * 2);
        if (err != cudaSuccess && err != cudaErrorMemoryAllocation) return false;
    }
    const bool parallel = d_pairs.get() != nullptr;
    if (parallel) {
        k_api_sm9_check_master<<<1, 1>>>(d_mpk.get(), d_ppube.get(), d_ok.get());
    } else {
        k_api_sm9_prep_ibe<<<1, use_gt_tbl ? 13 : 1>>>(d_mpk.get(), nullptr, d_g.get(), d_gt_tbl.get(), d_ok.get());
    }
    GUOMI_CUDA_TRY(cudaGetLastError());
    int h_ok = 0;
    GUOMI_CUDA_TRY(cudaMemcpy(&h_ok, d_ok.get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (!h_ok) return false;

    // The two pairing groups publish separate success flags. The final
    // kernel combines both flags before reading either result.
    const bool coop = parallel && n <= API_COOP_LIMIT;
    CudaBuffer<uint8_t> d_de(true), d_r(true), d_sR, d_pR, d_sids, d_pids, d_sk(true), d_res;
    CudaBuffer<size_t> d_soff, d_slen, d_poff, d_plen;
    if ((d_de.alloc(n * 129) != cudaSuccess) || (d_r.alloc(n * 32) != cudaSuccess) || (d_sR.alloc(n * 65) != cudaSuccess) || (d_pR.alloc(n * 65) != cudaSuccess) ||
        (d_soff.alloc(n) != cudaSuccess) || (d_slen.alloc(n) != cudaSuccess) || (d_poff.alloc(n) != cudaSuccess) || (d_plen.alloc(n) != cudaSuccess) ||
        (d_sk.alloc(n * klen) != cudaSuccess) || (d_res.alloc(coop ? 2 * n : n) != cudaSuccess)) return false;
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_de.get(), self_de129_list, n * 129, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_r.get(),  self_r32_list,   n * 32,  cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_sR.get(), self_R65_list,   n * 65,  cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_pR.get(), peer_R65_list,   n * 65,  cudaMemcpyHostToDevice));
    if (s_id_bytes) {
        if ((d_sids.alloc(s_id_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_sids.get(), self_ids, s_id_bytes, cudaMemcpyHostToDevice));
    }
    if (p_id_bytes) {
        if ((d_pids.alloc(p_id_bytes) != cudaSuccess)) return false;
        GUOMI_CUDA_TRY(cudaMemcpyAsync(d_pids.get(), peer_ids, p_id_bytes, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_soff.get(), self_id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_slen.get(), self_id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_poff.get(), peer_id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpyAsync(d_plen.get(), peer_id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));

    SmallPairingBatch batch;
    G1Affine master;
    if constexpr (detail::host_pairing_available) {
        if (coop && !batch.prepare(2 * n, d_pairs.get())) return false;
        if (batch.result)
            GUOMI_CUDA_TRY(cudaMemcpy(&master, d_ppube.get(), sizeof(master), cudaMemcpyDeviceToHost));
    }
    PreparedPowers pre;
    if (batch.result && !pre.prepare(n, true)) return false;
    if (parallel) {
        const unsigned groups = sm9_grid_dim(n, batch.inputs.p ? 16 : 32);
        k_api_sm9_ka_pairings<<<groups + (coop ? sm9_grid_dim(n, 32) : 0) + 1, 32>>>(
            d_ppube.get(), d_gt_tbl.get(), d_de.get(), d_r.get(), d_sR.get(), d_pR.get(),
            d_res.get(), d_pairs.get(), n, coop, batch.inputs);
        GUOMI_CUDA_TRY(cudaGetLastError());
        if constexpr (detail::host_pairing_available) {
            if (batch.result) {
                GUOMI_CUDA_TRY(batch.run());
                GUOMI_CUDA_TRY(pre.expand_and_run(master, d_gt_tbl.get(), d_r.get(), n));
            }
        }
    }
    k_api_sm9_ka_skey<<<sm9_grid_dim(n, coop && !pre.get() ? 8 : 32), 32>>>(
        is_initiator ? 1 : 0, d_g.get(), d_gt_tbl.get(), d_de.get(), d_r.get(), d_sR.get(), d_pR.get(),
        d_sids.get(), d_soff.get(), d_slen.get(), d_pids.get(), d_poff.get(), d_plen.get(),
        (int)klen, d_sk.get(), d_res.get(), n, d_pairs.get(), coop, pre.get());
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    std::vector<uint8_t> h_res(n);
    GUOMI_CUDA_TRY(cudaMemcpy(h_res.data(), d_res.get(), n, cudaMemcpyDeviceToHost));
    bool all_ok = true;
    for (uint8_t v : h_res) if (!v) all_ok = false;
    if (all_ok) GUOMI_CUDA_TRY(cudaMemcpy(sk_out, d_sk.get(), n * klen, cudaMemcpyDeviceToHost));
    return all_ok;
}

// ============================================================================
// v13.0 Reusable-Workspace, Dedicated-Stream & Cached-MPK SM9 APIs
// ============================================================================
namespace {

struct Sm9IbsCacheView {
    uint8_t*  d_mpk;
    G2Affine* d_ppubs_aff;
    Fp12*     d_g;
    Fp12*     d_gt_tbl;
    int*      d_ok;
};

static size_t sm9_ibs_slab_bytes() noexcept {
    return GpuWorkspace::Impl::align256(129u)
         + GpuWorkspace::Impl::align256(sizeof(G2Affine))
         + GpuWorkspace::Impl::align256(sizeof(Fp12))
         + GpuWorkspace::Impl::align256((size_t)API_GT_TBL_LEN * sizeof(Fp12))
         + GpuWorkspace::Impl::align256(sizeof(int));
}

static Sm9IbsCacheView sm9_ibs_slab_view(uint8_t* base) noexcept {
    Sm9IbsCacheView v{};
    size_t off = 0;
    v.d_mpk       = base + off; off += GpuWorkspace::Impl::align256(129u);
    v.d_ppubs_aff = reinterpret_cast<G2Affine*>(base + off); off += GpuWorkspace::Impl::align256(sizeof(G2Affine));
    v.d_g         = reinterpret_cast<Fp12*>(base + off); off += GpuWorkspace::Impl::align256(sizeof(Fp12));
    v.d_gt_tbl    = reinterpret_cast<Fp12*>(base + off); off += GpuWorkspace::Impl::align256((size_t)API_GT_TBL_LEN * sizeof(Fp12));
    v.d_ok        = reinterpret_cast<int*>(base + off);
    return v;
}

static Status sm9_prepare_ibs_cache(GpuWorkspace::Impl* impl, const uint8_t ppubs129[129],
                                    Sm9IbsCacheView& view_out) {
    Status sst = impl->ensure_sm9_ibs_slab(sm9_ibs_slab_bytes());
    if (sst != Status::Ok) return sst;
    view_out = sm9_ibs_slab_view(impl->sm9_ibs_dev);

    bool key_match = impl->sm9_ibs_valid && (std::memcmp(impl->sm9_ibs_key, ppubs129, 129) == 0);
    if (key_match) {
        impl->stats.sm9_mpk_cache_hits++;
        return Status::Ok;
    }

    impl->stats.sm9_mpk_cache_misses++;
    cudaStream_t stream = impl->stream;
    impl->sm9_ibs_valid = false;
    cudaError_t err = cudaMemcpyAsync(view_out.d_mpk, ppubs129, 129, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    k_api_sm9_prep_ibs<<<1, 13, 0, stream>>>(view_out.d_mpk, view_out.d_ppubs_aff, view_out.d_g, view_out.d_gt_tbl, view_out.d_ok);
    err = cudaGetLastError();
    int h_ok = 0;
    if (err == cudaSuccess) err = cudaMemcpyAsync(&h_ok, view_out.d_ok, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    if (!h_ok) { impl->last_st = Status::InvalidArg; return Status::InvalidArg; }
    std::memcpy(impl->sm9_ibs_key, ppubs129, 129);
    impl->sm9_ibs_valid = true;
    return Status::Ok;
}

struct Sm9IbeCacheView {
    uint8_t*  d_mpk;
    G1Affine* d_ppube_aff;
    Fp12*     d_g;
    Fp12*     d_gt_tbl;
    int*      d_ok;
};

static size_t sm9_ibe_slab_bytes() noexcept {
    return GpuWorkspace::Impl::align256(65u)
         + GpuWorkspace::Impl::align256(sizeof(G1Affine))
         + GpuWorkspace::Impl::align256(sizeof(Fp12))
         + GpuWorkspace::Impl::align256((size_t)API_GT_TBL_LEN * sizeof(Fp12))
         + GpuWorkspace::Impl::align256(sizeof(int));
}

static Sm9IbeCacheView sm9_ibe_slab_view(uint8_t* base) noexcept {
    Sm9IbeCacheView v{};
    size_t off = 0;
    v.d_mpk       = base + off; off += GpuWorkspace::Impl::align256(65u);
    v.d_ppube_aff = reinterpret_cast<G1Affine*>(base + off); off += GpuWorkspace::Impl::align256(sizeof(G1Affine));
    v.d_g         = reinterpret_cast<Fp12*>(base + off); off += GpuWorkspace::Impl::align256(sizeof(Fp12));
    v.d_gt_tbl    = reinterpret_cast<Fp12*>(base + off); off += GpuWorkspace::Impl::align256((size_t)API_GT_TBL_LEN * sizeof(Fp12));
    v.d_ok        = reinterpret_cast<int*>(base + off);
    return v;
}

static Status sm9_prepare_ibe_cache(GpuWorkspace::Impl* impl, const uint8_t ppube65[65],
                                    Sm9IbeCacheView& view_out) {
    Status sst = impl->ensure_sm9_ibe_slab(sm9_ibe_slab_bytes());
    if (sst != Status::Ok) return sst;
    view_out = sm9_ibe_slab_view(impl->sm9_ibe_dev);

    bool key_match = impl->sm9_ibe_valid && (std::memcmp(impl->sm9_ibe_key, ppube65, 65) == 0);
    if (key_match) {
        impl->stats.sm9_mpk_cache_hits++;
        return Status::Ok;
    }

    impl->stats.sm9_mpk_cache_misses++;
    cudaStream_t stream = impl->stream;
    impl->sm9_ibe_valid = false;
    cudaError_t err = cudaMemcpyAsync(view_out.d_mpk, ppube65, 65, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    k_api_sm9_prep_ibe<<<1, 13, 0, stream>>>(view_out.d_mpk, view_out.d_ppube_aff, view_out.d_g, view_out.d_gt_tbl, view_out.d_ok);
    err = cudaGetLastError();
    int h_ok = 0;
    if (err == cudaSuccess) err = cudaMemcpyAsync(&h_ok, view_out.d_ok, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    if (!h_ok) { impl->last_st = Status::InvalidArg; return Status::InvalidArg; }
    std::memcpy(impl->sm9_ibe_key, ppube65, 65);
    impl->sm9_ibe_valid = true;
    return Status::Ok;
}

} // namespace

Status h1_batch(GpuWorkspace& ws,
                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                uint8_t hid, uint8_t* h1_32_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!id_offsets || !id_lengths || !h1_32_out) return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 32u || n > std::numeric_limits<size_t>::max() / sizeof(size_t))
        return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return Status::Overflow;
    if (id_bytes > 0 && !ids) return Status::InvalidArg;

    auto* impl = ws.impl();
    const size_t off_bytes = n * sizeof(size_t);
    const size_t need = GpuWorkspace::Impl::align256(id_bytes)
                      + GpuWorkspace::Impl::align256(off_bytes) * 2u
                      + GpuWorkspace::Impl::align256(n * 32u);
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_ids = id_bytes ? impl->bump_dev<uint8_t>(id_bytes) : nullptr;
    size_t*  d_off = impl->bump_dev<size_t>(n);
    size_t*  d_len = impl->bump_dev<size_t>(n);
    uint8_t* d_out = impl->bump_dev<uint8_t>(n * 32u);
    cudaStream_t stream = impl->stream;

    cudaError_t err = cudaSuccess;
    if (id_bytes) err = cudaMemcpyAsync(d_ids, ids, id_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_off, id_offsets, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_len, id_lengths, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    k_api_sm9_h1<<<sm9_grid_dim(n, 64), 64, 0, stream>>>(d_ids, d_off, d_len, hid, d_out, n);
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaMemcpyAsync(h1_32_out, d_out, n * 32u, cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status ibs_sign_batch(GpuWorkspace& ws, const uint8_t ppubs129[129], const uint8_t* dsa65_list,
                      const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                      uint8_t* h32_out, uint8_t* s65_out, size_t n,
                      const uint8_t* optional_r32) {
    if (n == 0) return Status::Ok;
    if (!ppubs129 || !dsa65_list || !msg_offsets || !msg_lengths || !h32_out || !s65_out) return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 65u || n > std::numeric_limits<size_t>::max() / sizeof(size_t))
        return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t msg_bytes = 0;
    if (!sm9_checked_span_end(msg_offsets, msg_lengths, n, msg_bytes)) return Status::Overflow;
    if (msg_bytes > 0 && !msgs) return Status::InvalidArg;

    auto* impl = ws.impl();
    Sm9IbsCacheView cache{};
    Status cst = sm9_prepare_ibs_cache(impl, ppubs129, cache);
    if (cst != Status::Ok) return cst;

    SecureByteVector h_r(n * 32u);
    if (optional_r32) {
        std::memcpy(h_r.data(), optional_r32, n * 32u);
    } else if (!sm9_sample_csprng_scalars(h_r.data(), n)) {
        return Status::RngFailed;
    }

    const size_t off_bytes = n * sizeof(size_t);
    const size_t dev_need = GpuWorkspace::Impl::align256(msg_bytes)
                          + GpuWorkspace::Impl::align256(off_bytes) * 2u
                          + GpuWorkspace::Impl::align256(n * 32u)
                          + GpuWorkspace::Impl::align256(n * 65u)
                          + GpuWorkspace::Impl::align256(n);
    const size_t sec_need = GpuWorkspace::Impl::align256(n * 65u)
                          + GpuWorkspace::Impl::align256(n * 32u);
    Status ast = impl->ensure_dev_arena(dev_need);
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_secret_arena(sec_need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_msgs = msg_bytes ? impl->bump_dev<uint8_t>(msg_bytes) : nullptr;
    size_t*  d_off  = impl->bump_dev<size_t>(n);
    size_t*  d_len  = impl->bump_dev<size_t>(n);
    uint8_t* d_h    = impl->bump_dev<uint8_t>(n * 32u);
    uint8_t* d_s    = impl->bump_dev<uint8_t>(n * 65u);
    uint8_t* d_ret  = impl->bump_dev<uint8_t>(n);
    uint8_t* d_dsa  = impl->bump_secret<uint8_t>(n * 65u);
    uint8_t* d_r    = impl->bump_secret<uint8_t>(n * 32u);

    cudaStream_t stream = impl->stream;
    auto fail_cuda = [&](cudaError_t e) -> Status {
        (void)cudaGetLastError();
        impl->scrub_secret_async();
        h_r.wipe();
        impl->last_st = cuda_err_to_status(e);
        return impl->last_st;
    };

    cudaError_t err = cudaSuccess;
    if (msg_bytes) err = cudaMemcpyAsync(d_msgs, msgs, msg_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_dsa, dsa65_list, n * 65u, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_off, msg_offsets, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_len, msg_lengths, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(d_ret, 1, n, stream);
    if (err != cudaSuccess) return fail_cuda(err);

    std::vector<uint8_t> h_ret(n, 1u);
    Status res_st = Status::VerifyFailed;
    int max_attempts = optional_r32 ? 1 : 8;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        err = cudaMemcpyAsync(d_r, h_r.data(), n * 32u, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return fail_cuda(err);
        k_api_sm9_ibs_sign<<<sm9_grid_dim(n, 32), 32, 0, stream>>>(
            cache.d_g, cache.d_gt_tbl, d_dsa, d_msgs, d_off, d_len, d_r, d_h, d_s, d_ret, n);
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaMemcpyAsync(h_ret.data(), d_ret, n, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_cuda(err);
        bool any_retry = false, hard_err = false, rng_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_ret[i] == 2u) { hard_err = true; break; }
            if (h_ret[i] != 0u) {
                any_retry = true;
                if (optional_r32) { hard_err = true; break; }
                if (!sm9_sample_csprng_scalar(h_r.data() + i * 32u)) { rng_err = true; break; }
            }
        }
        if (hard_err) { res_st = Status::InvalidArg; break; }
        if (rng_err)  { res_st = Status::RngFailed;  break; }
        if (!any_retry) { res_st = Status::Ok; break; }
    }
    if (res_st == Status::Ok) {
        err = cudaMemcpyAsync(h32_out, d_h, n * 32u, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaMemcpyAsync(s65_out, d_s, n * 65u, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_cuda(err);
    }
    impl->scrub_secret_async();
    h_r.wipe();
    impl->last_st = res_st;
    return res_st;
}

Status ibs_verify_batch_async(GpuWorkspace& ws, const uint8_t ppubs129[129],
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              const uint8_t* h32_list, const uint8_t* s65_list,
                              uint8_t* valid_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!ppubs129 || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths || !h32_list || !s65_list || !valid_out)
        return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 65u || n > std::numeric_limits<size_t>::max() / sizeof(size_t))
        return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t id_bytes = 0, msg_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes) ||
        !sm9_checked_span_end(msg_offsets, msg_lengths, n, msg_bytes)) return Status::Overflow;
    if ((id_bytes > 0 && !ids) || (msg_bytes > 0 && !msgs)) return Status::InvalidArg;

    auto* impl = ws.impl();
    Sm9IbsCacheView cache{};
    Status cst = sm9_prepare_ibs_cache(impl, ppubs129, cache);
    if (cst != Status::Ok) return cst;

    const size_t off_bytes = n * sizeof(size_t);
    const size_t need = GpuWorkspace::Impl::align256(id_bytes)
                      + GpuWorkspace::Impl::align256(msg_bytes)
                      + GpuWorkspace::Impl::align256(off_bytes) * 4u
                      + GpuWorkspace::Impl::align256(n * 32u)
                      + GpuWorkspace::Impl::align256(n * 65u)
                      + GpuWorkspace::Impl::align256(n);
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_ids  = id_bytes  ? impl->bump_dev<uint8_t>(id_bytes)  : nullptr;
    uint8_t* d_msgs = msg_bytes ? impl->bump_dev<uint8_t>(msg_bytes) : nullptr;
    size_t*  d_ioff = impl->bump_dev<size_t>(n);
    size_t*  d_ilen = impl->bump_dev<size_t>(n);
    size_t*  d_moff = impl->bump_dev<size_t>(n);
    size_t*  d_mlen = impl->bump_dev<size_t>(n);
    uint8_t* d_h    = impl->bump_dev<uint8_t>(n * 32u);
    uint8_t* d_s    = impl->bump_dev<uint8_t>(n * 65u);
    uint8_t* d_v    = impl->bump_dev<uint8_t>(n);

    cudaStream_t stream = impl->stream;
    cudaError_t err = cudaSuccess;
    if (id_bytes)  err = cudaMemcpyAsync(d_ids,  ids,  id_bytes,  cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && msg_bytes) err = cudaMemcpyAsync(d_msgs, msgs, msg_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_ioff, id_offsets,  off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_ilen, id_lengths,  off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_moff, msg_offsets, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_mlen, msg_lengths, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_h,    h32_list,    n * 32u,   cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_s,    s65_list,    n * 65u,   cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    k_api_sm9_ibs_verify<<<sm9_grid_dim(n, 32), 32, 0, stream>>>(
        cache.d_ppubs_aff, cache.d_g, cache.d_gt_tbl,
        d_ids, d_ioff, d_ilen, d_msgs, d_moff, d_mlen, d_h, d_s, d_v, n);
    err = cudaGetLastError();
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    err = cudaMemcpyAsync(valid_out, d_v, n, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status ibs_verify_batch(GpuWorkspace& ws, const uint8_t ppubs129[129],
                        const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                        const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                        const uint8_t* h32_list, const uint8_t* s65_list,
                        uint8_t* valid_out, size_t n) {
    Status st = ibs_verify_batch_async(ws, ppubs129, ids, id_offsets, id_lengths,
                                       msgs, msg_offsets, msg_lengths, h32_list, s65_list, valid_out, n);
    if (st != Status::Ok || n == 0) return st;
    return ws.synchronize();
}

Status ibe_kem_encap_batch(GpuWorkspace& ws, const uint8_t ppube65[65],
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           size_t klen, uint8_t* c65_out, uint8_t* key_out, size_t n,
                           const uint8_t* optional_r32) {
    if (n == 0) return Status::Ok;
    if (!ppube65 || !id_offsets || !id_lengths || !c65_out || !key_out || klen == 0 || klen > (size_t)INT_MAX)
        return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 65u || n > std::numeric_limits<size_t>::max() / klen ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return Status::Overflow;
    if (id_bytes > 0 && !ids) return Status::InvalidArg;

    auto* impl = ws.impl();
    Sm9IbeCacheView cache{};
    Status cst = sm9_prepare_ibe_cache(impl, ppube65, cache);
    if (cst != Status::Ok) return cst;

    SecureByteVector h_r(n * 32u);
    if (optional_r32) {
        std::memcpy(h_r.data(), optional_r32, n * 32u);
    } else if (!sm9_sample_csprng_scalars(h_r.data(), n)) {
        return Status::RngFailed;
    }

    const size_t off_bytes = n * sizeof(size_t);
    const size_t dev_need = GpuWorkspace::Impl::align256(id_bytes)
                          + GpuWorkspace::Impl::align256(off_bytes) * 2u
                          + GpuWorkspace::Impl::align256(n * 65u)
                          + GpuWorkspace::Impl::align256(n);
    const size_t sec_need = GpuWorkspace::Impl::align256(n * 32u)
                          + GpuWorkspace::Impl::align256(n * klen);
    Status ast = impl->ensure_dev_arena(dev_need);
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_secret_arena(sec_need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_ids = id_bytes ? impl->bump_dev<uint8_t>(id_bytes) : nullptr;
    size_t*  d_off = impl->bump_dev<size_t>(n);
    size_t*  d_len = impl->bump_dev<size_t>(n);
    uint8_t* d_c   = impl->bump_dev<uint8_t>(n * 65u);
    uint8_t* d_ret = impl->bump_dev<uint8_t>(n);
    uint8_t* d_r   = impl->bump_secret<uint8_t>(n * 32u);
    uint8_t* d_k   = impl->bump_secret<uint8_t>(n * klen);

    cudaStream_t stream = impl->stream;
    auto fail_cuda = [&](cudaError_t e) -> Status {
        (void)cudaGetLastError();
        impl->scrub_secret_async();
        h_r.wipe();
        impl->last_st = cuda_err_to_status(e);
        return impl->last_st;
    };

    cudaError_t err = cudaSuccess;
    if (id_bytes) err = cudaMemcpyAsync(d_ids, ids, id_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_off, id_offsets, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_len, id_lengths, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(d_ret, 1, n, stream);
    if (err != cudaSuccess) return fail_cuda(err);

    std::vector<uint8_t> h_ret(n, 1u);
    Status res_st = Status::VerifyFailed;
    int max_attempts = optional_r32 ? 1 : 8;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        err = cudaMemcpyAsync(d_r, h_r.data(), n * 32u, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return fail_cuda(err);
        k_api_sm9_ibe_kem_encap<<<sm9_grid_dim(n, 32), 32, 0, stream>>>(
            cache.d_ppube_aff, cache.d_g, cache.d_gt_tbl,
            d_ids, d_off, d_len, d_r, (int)klen, d_c, d_k, d_ret, n);
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaMemcpyAsync(h_ret.data(), d_ret, n, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_cuda(err);
        bool any_retry = false, hard_err = false, rng_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_ret[i] == 2u) { hard_err = true; break; }
            if (h_ret[i] != 0u) {
                any_retry = true;
                if (optional_r32) { hard_err = true; break; }
                if (!sm9_sample_csprng_scalar(h_r.data() + i * 32u)) { rng_err = true; break; }
            }
        }
        if (hard_err) { res_st = Status::InvalidArg; break; }
        if (rng_err)  { res_st = Status::RngFailed;  break; }
        if (!any_retry) { res_st = Status::Ok; break; }
    }
    if (res_st == Status::Ok) {
        err = cudaMemcpyAsync(c65_out, d_c, n * 65u,  cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaMemcpyAsync(key_out, d_k, n * klen, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_cuda(err);
    }
    impl->scrub_secret_async();
    h_r.wipe();
    impl->last_st = res_st;
    return res_st;
}

Status ibe_kem_decap_batch(GpuWorkspace& ws, const uint8_t* deb129_list,
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           const uint8_t* c65_list, size_t klen, uint8_t* key_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!deb129_list || !id_offsets || !id_lengths || !c65_list || !key_out || klen == 0 || klen > (size_t)INT_MAX)
        return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 129u || n > std::numeric_limits<size_t>::max() / klen ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return Status::Overflow;
    if (id_bytes > 0 && !ids) return Status::InvalidArg;

    auto* impl = ws.impl();
    const size_t off_bytes = n * sizeof(size_t);
    const size_t dev_need = GpuWorkspace::Impl::align256(id_bytes)
                          + GpuWorkspace::Impl::align256(off_bytes) * 2u
                          + GpuWorkspace::Impl::align256(n * 65u)
                          + GpuWorkspace::Impl::align256(n);
    const size_t sec_need = GpuWorkspace::Impl::align256(n * 129u)
                          + GpuWorkspace::Impl::align256(n * klen);
    Status ast = impl->ensure_dev_arena(dev_need);
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_secret_arena(sec_need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_ids = id_bytes ? impl->bump_dev<uint8_t>(id_bytes) : nullptr;
    size_t*  d_off = impl->bump_dev<size_t>(n);
    size_t*  d_len = impl->bump_dev<size_t>(n);
    uint8_t* d_c   = impl->bump_dev<uint8_t>(n * 65u);
    uint8_t* d_ok  = impl->bump_dev<uint8_t>(n);
    uint8_t* d_de  = impl->bump_secret<uint8_t>(n * 129u);
    uint8_t* d_k   = impl->bump_secret<uint8_t>(n * klen);

    cudaStream_t stream = impl->stream;
    auto fail_cuda = [&](cudaError_t e) -> Status {
        (void)cudaGetLastError();
        impl->scrub_secret_async();
        impl->last_st = cuda_err_to_status(e);
        return impl->last_st;
    };

    cudaError_t err = cudaSuccess;
    if (id_bytes) err = cudaMemcpyAsync(d_ids, ids, id_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_de,  deb129_list, n * 129u,  cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_off, id_offsets,  off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_len, id_lengths,  off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_c,   c65_list,    n * 65u,   cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return fail_cuda(err);

    k_api_sm9_ibe_kem_decap<<<sm9_grid_dim(n, 32), 32, 0, stream>>>(
        d_de, d_ids, d_off, d_len, d_c, (int)klen, d_k, d_ok, n);
    err = cudaGetLastError();
    std::vector<uint8_t> h_ok(n);
    if (err == cudaSuccess) err = cudaMemcpyAsync(h_ok.data(), d_ok, n, cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return fail_cuda(err);

    bool all_ok = true;
    for (uint8_t v : h_ok) if (!v) all_ok = false;
    Status res_st = all_ok ? Status::Ok : Status::VerifyFailed;
    if (all_ok) {
        err = cudaMemcpyAsync(key_out, d_k, n * klen, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_cuda(err);
    }
    impl->scrub_secret_async();
    impl->last_st = res_st;
    return res_st;
}

} // namespace sm9
} // namespace guomi
