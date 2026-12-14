#include "guomi_gpu/sm9.h"
#include "sm9_curve.cuh"
#include "sm9_v6_coop.cuh"
#include "core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm9 {

// ============================================================================
// Parallel GPU High-Radix Native 8x32 MAD96 Comba Precomputation Table Builders (v4.0):
// 1. G1 w=26 (8x32 R=2^256): 2D-GLV 4x26 + 25-bit top (0% carry, 9 adds!) -> 9.025 GiB
// 2. G2 w=22 (8x32 R=2^256): 4D-GLS 2x22 + 21-bit top (0% carry, 11 adds) -> 0.750 GiB
// 3. GT Torus T_2(Fp6) w=22: 4D-GLS 2x22 + 21-bit top (22 fp6_muls vs 33) -> 1.125 GiB
// ============================================================================
__global__ void k_init_g1_steps_w26(G1Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G1Affine base; u256_load_const(base.x, DC_P1_X); u256_load_const(base.y, DC_P1_Y);
    G1Jac cur; g1_from_affine(cur, base);
    for (int w = 0; w < 5; ++w) {
        g1_to_affine(steps[w], cur);
        if (w < 4) {
            #pragma unroll 1
            for (int b = 0; b < 26; ++b) g1_dbl(cur, cur);
        }
    }
}

__global__ __launch_bounds__(64, 8)
void k_build_g1_win_w26(G1Affine* __restrict__ dst, G1Affine step_p, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    G1Jac acc; g1_set_inf(acc);
    uint64_t mult = start_k + 1ULL;
    #pragma unroll 1
    for (int bit = 25; bit >= 0; --bit) {
        if (!acc.inf) g1_dbl_in(acc, acc);
        if ((mult >> bit) & 1ULL) g1_add_mixed_in(acc, acc, step_p);
    }
    int chunks = per_t / 32;
    #pragma unroll 1
    for (int ch = 0; ch < chunks; ++ch) {
        U256 xs[32], ys[32], zs[32], pref[32], prod; fp_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < 32; ++j) {
            xs[j] = acc.X; ys[j] = acc.Y;
            U256 zv = acc.Z; if (acc.inf || u256_is_zero(zv)) fp_set_one(zv);
            zs[j] = zv;
            if (j == 0) prod = zv; else fp_mul(prod, prod, zv);
            pref[j] = prod;
            g1_add_mixed_in(acc, acc, step_p);
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int j = 31; j >= 0; --j) {
            U256 zi, z2, z3;
            if (j > 0) { fp_mul(zi, inv, pref[j - 1]); fp_mul(inv, inv, zs[j]); }
            else zi = inv;
            fp_sqr(z2, zi); fp_mul(z3, z2, zi);
            G1Affine o; fp_mul(o.x, xs[j], z2); fp_mul(o.y, ys[j], z3);
            dst[start_k + (uint64_t)(ch * 32 + j)] = o;
        }
    }
}

__global__ void k_init_g2_steps_w26j(G2Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G2Affine base;
    u256_load_const(base.x.c0, DC_P2_X0); u256_load_const(base.x.c1, DC_P2_X1);
    u256_load_const(base.y.c0, DC_P2_Y0); u256_load_const(base.y.c1, DC_P2_Y1);
    G2Jac cur; g2_from_affine(cur, base);
    g2_to_affine(steps[0], cur); // P2
    #pragma unroll 1
    for (int b = 0; b < 26; ++b) g2_dbl(cur, cur);
    g2_to_affine(steps[1], cur); // [2^26]P2
    #pragma unroll 1
    for (int b = 0; b < 26; ++b) g2_dbl(cur, cur);
    g2_to_affine(steps[2], cur); // [2^52]P2
    g2_frob1(steps[3], steps[2]); // psi([2^52]P2)
}

__global__ __launch_bounds__(64, 4)
void k_build_g2_win_w26(G2Affine* __restrict__ dst, G2Affine step_p, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    G2Jac acc; g2_set_inf(acc);
    uint64_t mult = start_k + 1ULL;
    #pragma unroll 1
    for (int bit = 25; bit >= 0; --bit) {
        if (!acc.inf) g2_dbl_in(acc, acc);
        if ((mult >> bit) & 1ULL) g2_add_mixed_in(acc, acc, step_p);
    }
    int chunks = per_t / 16;
    #pragma unroll 1
    for (int ch = 0; ch < chunks; ++ch) {
        Fp2 xs[16], ys[16], zs[16];
        U256 norms[16], pref[16], prod; fp_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            xs[j] = acc.X; ys[j] = acc.Y; zs[j] = acc.Z;
            U256 t0, t1, nm;
            fp_sqr(t0, acc.Z.c0); fp_sqr(t1, acc.Z.c1); fp_dbl(t1, t1); fp_add(nm, t0, t1);
            if (u256_is_zero(nm)) fp_set_one(nm);
            norms[j] = nm;
            if (j == 0) prod = nm; else fp_mul(prod, prod, nm);
            pref[j] = prod;
            g2_add_mixed_in(acc, acc, step_p);
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int j = 15; j >= 0; --j) {
            U256 ni, t0;
            if (j > 0) { fp_mul(ni, inv, pref[j - 1]); fp_mul(inv, inv, norms[j]); }
            else ni = inv;
            Fp2 zinv, z2, z3;
            fp_mul(zinv.c0, zs[j].c0, ni); fp_mul(t0, zs[j].c1, ni); fp_neg(zinv.c1, t0);
            fp2_sqr_in(z2, zinv); fp2_mul_in(z3, z2, zinv);
            G2Affine o; fp2_mul_in(o.x, xs[j], z2); fp2_mul_in(o.y, ys[j], z3);
            dst[start_k + (uint64_t)(ch * 16 + j)] = o;
        }
    }
}

__global__ __launch_bounds__(64, 4)
void k_build_g2_joint12(G2Affine* __restrict__ dst, G2Affine P52, G2Affine Q52, G2Affine negQ52,
                        int max_a, int cols, int chunks_per_row, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int ca = (int)(tid / (uint64_t)chunks_per_row);
    int col0 = (int)(tid % (uint64_t)chunks_per_row) * per_t;
    if (ca > max_a || col0 >= cols) return;
    int cnt = cols - col0;
    if (cnt > per_t) cnt = per_t;
    int cb0 = col0 - max_a;
    G2Affine Qb = (cb0 < 0) ? negQ52 : Q52;
    int acb0 = (cb0 < 0) ? -cb0 : cb0;
    G2Jac acc; g2_set_inf(acc);
    #pragma unroll 1
    for (int bit = 11; bit >= 0; --bit) {
        if (!acc.inf) g2_dbl_in(acc, acc);
        if ((ca >> bit) & 1) g2_add_mixed_in(acc, acc, P52);
        if ((acb0 >> bit) & 1) g2_add_mixed_in(acc, acc, Qb);
    }
    uint64_t row_off = (uint64_t)ca * (uint64_t)cols + (uint64_t)col0;
    #pragma unroll 1
    for (int off = 0; off < cnt; off += 16) {
        int m = cnt - off; if (m > 16) m = 16;
        Fp2 xs[16], ys[16], zs[16];
        bool infs[16];
        U256 norms[16], pref[16], prod; fp_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < m; ++j) {
            infs[j] = acc.inf;
            xs[j] = acc.X; ys[j] = acc.Y; zs[j] = acc.Z;
            U256 t0, t1, nm;
            if (acc.inf) {
                fp_set_one(nm);
            } else {
                fp_sqr(t0, acc.Z.c0); fp_sqr(t1, acc.Z.c1); fp_dbl(t1, t1); fp_add(nm, t0, t1);
                if (u256_is_zero(nm)) fp_set_one(nm);
            }
            norms[j] = nm;
            if (j == 0) prod = nm; else fp_mul(prod, prod, nm);
            pref[j] = prod;
            g2_add_mixed_in(acc, acc, Q52);
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int j = m - 1; j >= 0; --j) {
            U256 ni, t0;
            if (j > 0) { fp_mul(ni, inv, pref[j - 1]); fp_mul(inv, inv, norms[j]); }
            else ni = inv;
            G2Affine o;
            if (infs[j]) {
                fp2_zero(o.x); fp2_zero(o.y);
            } else {
                Fp2 zinv, z2, z3;
                fp_mul(zinv.c0, zs[j].c0, ni); fp_mul(t0, zs[j].c1, ni); fp_neg(zinv.c1, t0);
                fp2_sqr_in(z2, zinv); fp2_mul_in(z3, z2, zinv);
                fp2_mul_in(o.x, xs[j], z2); fp2_mul_in(o.y, ys[j], z3);
            }
            dst[row_off + (uint64_t)(off + j)] = o;
        }
    }
}

__global__ void k_init_g2_steps_w22(G2Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G2Affine base;
    u256_load_const(base.x.c0, DC_P2_X0); u256_load_const(base.x.c1, DC_P2_X1);
    u256_load_const(base.y.c0, DC_P2_Y0); u256_load_const(base.y.c1, DC_P2_Y1);
    G2Jac cur; g2_from_affine(cur, base);
    for (int w = 0; w < 3; ++w) {
        g2_to_affine(steps[w], cur);
        if (w < 2) {
            #pragma unroll 1
            for (int b = 0; b < 22; ++b) g2_dbl(cur, cur);
        }
    }
}

__global__ __launch_bounds__(64, 4)
void k_build_g2_win_w22(G2Affine* __restrict__ dst, G2Affine step_p, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    G2Jac acc; g2_set_inf(acc);
    uint64_t mult = start_k + 1ULL;
    #pragma unroll 1
    for (int bit = 21; bit >= 0; --bit) {
        if (!acc.inf) g2_dbl_in(acc, acc);
        if ((mult >> bit) & 1ULL) g2_add_mixed_in(acc, acc, step_p);
    }
    int chunks = per_t / 16;
    #pragma unroll 1
    for (int ch = 0; ch < chunks; ++ch) {
        Fp2 xs[16], ys[16], zs[16];
        U256 norms[16], pref[16], prod; fp_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            xs[j] = acc.X; ys[j] = acc.Y; zs[j] = acc.Z;
            U256 t0, t1, nm;
            fp_sqr(t0, acc.Z.c0); fp_sqr(t1, acc.Z.c1); fp_dbl(t1, t1); fp_add(nm, t0, t1);
            if (u256_is_zero(nm)) fp_set_one(nm);
            norms[j] = nm;
            if (j == 0) prod = nm; else fp_mul(prod, prod, nm);
            pref[j] = prod;
            g2_add_mixed_in(acc, acc, step_p);
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int j = 15; j >= 0; --j) {
            U256 ni, t0;
            if (j > 0) { fp_mul(ni, inv, pref[j - 1]); fp_mul(inv, inv, norms[j]); }
            else ni = inv;
            Fp2 zinv, z2, z3;
            fp_mul(zinv.c0, zs[j].c0, ni); fp_mul(t0, zs[j].c1, ni); fp_neg(zinv.c1, t0);
            fp2_sqr_in(z2, zinv); fp2_mul_in(z3, z2, zinv);
            G2Affine o; fp2_mul_in(o.x, xs[j], z2); fp2_mul_in(o.y, ys[j], z3);
            dst[start_k + (uint64_t)(ch * 16 + j)] = o;
        }
    }
}

__global__ void k_init_gt_steps_w22(Fp12* steps, Fp12 g_base) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    Fp12 cur = g_base;
    steps[0] = cur;
    #pragma unroll 1
    for (int b = 0; b < 22; ++b) fp12_sqr_cyc(cur, cur);
    steps[1] = cur;
    #pragma unroll 1
    for (int b = 0; b < 22; ++b) fp12_sqr_cyc(cur, cur);
    steps[2] = cur;
}

__global__ void k_init_gt_steps_w25(Fp12* steps, Fp12 g_base) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    Fp12 cur = g_base;
    steps[0] = cur;
    #pragma unroll 1
    for (int b = 0; b < 25; ++b) fp12_sqr_cyc(cur, cur);
    steps[1] = cur;
    #pragma unroll 1
    for (int b = 0; b < 24; ++b) fp12_sqr_cyc(cur, cur);
    steps[2] = cur;
}

__global__ void k_init_gt_steps_w26j(Fp12* steps, Fp12 g_base) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    Fp12 cur = g_base;
    steps[0] = cur; // g
    #pragma unroll 1
    for (int b = 0; b < 26; ++b) fp12_sqr_cyc(cur, cur);
    steps[1] = cur; // g^{2^26}
    #pragma unroll 1
    for (int b = 0; b < 26; ++b) fp12_sqr_cyc(cur, cur);
    steps[2] = cur; // g^{2^52}
    fp12_frob1(steps[3], cur); // frob1(g^{2^52})
    fp12_conj(steps[4], steps[3]); // conj(frob1(g^{2^52})) = frob1(g^{2^52})^{-1}
}

__global__ __launch_bounds__(64, 4)
void k_build_torus_win_w22(Fp6* __restrict__ dst, Fp12 step, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    uint64_t mult = start_k + 1ULL;
    Fp12 acc; fp12_set_one(acc);
    bool started = false;
    #pragma unroll 1
    for (int bit = 25; bit >= 0; --bit) {
        if (started) fp12_sqr_cyc(acc, acc);
        if ((mult >> bit) & 1ULL) {
            if (!started) { acc = step; started = true; }
            else fp12_mul(acc, acc, step);
        }
    }
    int chunks = per_t / 16;
    U256 one; fp_set_one(one);
    #pragma unroll 1
    for (int ch = 0; ch < chunks; ++ch) {
        Fp6 c0s[16];
        Fp2 As[16], Bs[16], Cs[16], Fs[16];
        U256 norms[16], pref[16], prod; fp_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            Fp6 c0p1 = acc.c0;
            fp_add(c0p1.c0.c0, c0p1.c0.c0, one);
            c0s[j] = c0p1;
            const Fp6& a = acc.c1;
            Fp2 A, B, C, F, t0, t1;
            fp2_sqr_in(t0, a.c0); fp2_mul_in(t1, a.c1, a.c2); fp2_mul_u(t1, t1); fp2_sub(A, t0, t1);
            fp2_sqr_in(t0, a.c2); fp2_mul_u(t0, t0); fp2_mul_in(t1, a.c0, a.c1); fp2_sub(B, t0, t1);
            fp2_sqr_in(t0, a.c1); fp2_mul_in(t1, a.c0, a.c2); fp2_sub(C, t0, t1);
            fp2_mul_in(t0, a.c2, B); fp2_mul_in(t1, a.c1, C); fp2_add(t0, t0, t1); fp2_mul_u(t0, t0);
            fp2_mul_in(t1, a.c0, A); fp2_add(F, t1, t0);
            As[j] = A; Bs[j] = B; Cs[j] = C; Fs[j] = F;
            U256 u0, u1, nm;
            fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
            if (u256_is_zero(nm)) fp_set_one(nm);
            norms[j] = nm;
            if (j == 0) prod = nm; else fp_mul(prod, prod, nm);
            pref[j] = prod;
            fp12_mul(acc, acc, step);
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int j = 15; j >= 0; --j) {
            U256 ni, t0;
            if (j > 0) { fp_mul(ni, inv, pref[j - 1]); fp_mul(inv, inv, norms[j]); }
            else ni = inv;
            Fp2 Finv;
            fp_mul(Finv.c0, Fs[j].c0, ni); fp_mul(t0, Fs[j].c1, ni); fp_neg(Finv.c1, t0);
            Fp6 c1inv, b;
            fp2_mul_in(c1inv.c0, As[j], Finv);
            fp2_mul_in(c1inv.c1, Bs[j], Finv);
            fp2_mul_in(c1inv.c2, Cs[j], Finv);
            fp6_mul(b, c0s[j], c1inv);
            dst[start_k + (uint64_t)(ch * 16 + j)] = b;
        }
    }
}

__global__ __launch_bounds__(64, 4)
void k_build_torus_joint11(Fp6* __restrict__ dst, Fp12 G52, Fp12 Q52, Fp12 negQ52,
                           int max_a, int cols, int chunks_per_row, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int ca = (int)(tid / (uint64_t)chunks_per_row);
    int col0 = (int)(tid % (uint64_t)chunks_per_row) * per_t;
    if (ca > max_a || col0 >= cols) return;
    int cnt = cols - col0;
    if (cnt > per_t) cnt = per_t;
    int cb0 = col0 - max_a;
    Fp12 Qb = (cb0 < 0) ? negQ52 : Q52;
    int acb0 = (cb0 < 0) ? -cb0 : cb0;
    Fp12 acc; fp12_set_one(acc);
    bool started = false;
    #pragma unroll 1
    for (int bit = 11; bit >= 0; --bit) {
        if (started) fp12_sqr_cyc(acc, acc);
        if ((ca >> bit) & 1) {
            if (!started) { acc = G52; started = true; }
            else fp12_mul(acc, acc, G52);
        }
        if ((acb0 >> bit) & 1) {
            if (!started) { acc = Qb; started = true; }
            else fp12_mul(acc, acc, Qb);
        }
    }
    uint64_t row_off = (uint64_t)ca * (uint64_t)cols + (uint64_t)col0;
    U256 one; fp_set_one(one);
    #pragma unroll 1
    for (int off = 0; off < cnt; off += 16) {
        int m = cnt - off; if (m > 16) m = 16;
        Fp6 c0s[16];
        Fp2 As[16], Bs[16], Cs[16], Fs[16];
        bool is_id[16];
        U256 norms[16], pref[16], prod; fp_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < m; ++j) {
            int cb = cb0 + off + j;
            is_id[j] = (ca == 0 && cb == 0);
            Fp6 c0p1 = acc.c0;
            fp_add(c0p1.c0.c0, c0p1.c0.c0, one);
            c0s[j] = c0p1;
            const Fp6& a = acc.c1;
            Fp2 A, B, C, F, t0, t1;
            fp2_sqr_in(t0, a.c0); fp2_mul_in(t1, a.c1, a.c2); fp2_mul_u(t1, t1); fp2_sub(A, t0, t1);
            fp2_sqr_in(t0, a.c2); fp2_mul_u(t0, t0); fp2_mul_in(t1, a.c0, a.c1); fp2_sub(B, t0, t1);
            fp2_sqr_in(t0, a.c1); fp2_mul_in(t1, a.c0, a.c2); fp2_sub(C, t0, t1);
            fp2_mul_in(t0, a.c2, B); fp2_mul_in(t1, a.c1, C); fp2_add(t0, t0, t1); fp2_mul_u(t0, t0);
            fp2_mul_in(t1, a.c0, A); fp2_add(F, t1, t0);
            As[j] = A; Bs[j] = B; Cs[j] = C; Fs[j] = F;
            U256 u0, u1, nm;
            if (is_id[j]) {
                fp_set_one(nm);
            } else {
                fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
                if (u256_is_zero(nm)) fp_set_one(nm);
            }
            norms[j] = nm;
            if (j == 0) prod = nm; else fp_mul(prod, prod, nm);
            pref[j] = prod;
            fp12_mul(acc, acc, Q52);
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int j = m - 1; j >= 0; --j) {
            U256 ni, t0;
            if (j > 0) { fp_mul(ni, inv, pref[j - 1]); fp_mul(inv, inv, norms[j]); }
            else ni = inv;
            Fp6 b;
            if (is_id[j]) {
                fp6_zero(b);
            } else {
                Fp2 Finv;
                fp_mul(Finv.c0, Fs[j].c0, ni); fp_mul(t0, Fs[j].c1, ni); fp_neg(Finv.c1, t0);
                Fp6 c1inv;
                fp2_mul_in(c1inv.c0, As[j], Finv);
                fp2_mul_in(c1inv.c1, Bs[j], Finv);
                fp2_mul_in(c1inv.c2, Cs[j], Finv);
                fp6_mul(b, c0s[j], c1inv);
            }
            dst[row_off + (uint64_t)(off + j)] = b;
        }
    }
}

// ============================================================================
// 1. G1 Fixed-Base w=26 2-Kernel SoA XYZZ (v9.0: 0-Stack, 0 Spills, stcs s2!)
// ============================================================================
__global__ __launch_bounds__(64, 8)
void k_sm9_g1_w26_s1(G1Affine* __restrict__ d_xy, U256* __restrict__ d_ZZ, U256* __restrict__ d_ZZZ,
                     const U256* __restrict__ ks, const G1Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned __int128 d1_u, d2_u; bool neg1, neg2;
    glv_decompose_g1_tight(d1_u, neg1, d2_u, neg2, ks[i]);
    auto enc_dim = [](unsigned __int128 d, bool flip,
                      int32_t& s0, int32_t& s1, int32_t& s2, int32_t& s3, int32_t& s4) {
        int c = 0;
        auto enc = [&](uint32_t base_off, int raw) -> int32_t {
            if (raw == 0) return 0;
            int32_t pos = (int32_t)(base_off + (uint32_t)(raw < 0 ? -raw : raw));
            return (raw < 0) ? -pos : pos;
        };
        int r0 = (int)((uint64_t)d & 0x3FFFFFFULL); if (r0 > (int)G1_26_H) { r0 -= (1 << 26); c = 1; }
        int r1 = (int)((uint64_t)(d >> 26) & 0x3FFFFFFULL) + c; c = 0; if (r1 > (int)G1_26_H) { r1 -= (1 << 26); c = 1; }
        int r2 = (int)((uint64_t)(d >> 52) & 0x3FFFFFFULL) + c; c = 0; if (r2 > (int)G1_26_H) { r2 -= (1 << 26); c = 1; }
        int r3 = (int)((uint64_t)(d >> 78) & 0x3FFFFFFULL) + c; c = 0; if (r3 > (int)G1_26_H) { r3 -= (1 << 26); c = 1; }
        int r4 = (int)(uint64_t)(d >> 104) + c;
        if (flip) { r0 = -r0; r1 = -r1; r2 = -r2; r3 = -r3; r4 = -r4; }
        s0 = enc(0u, r0);
        s1 = enc((uint32_t)G1_26_H, r1);
        s2 = enc((uint32_t)(2ULL * G1_26_H), r2);
        s3 = enc((uint32_t)(3ULL * G1_26_H), r3);
        s4 = enc((uint32_t)G1_26_OT, r4);
    };
    int32_t s0, s1, s2, s3, s4, s5, s6, s7, s8, s9;
    enc_dim(d2_u, neg2, s0, s1, s2, s3, s4);
    enc_dim(d1_u, neg1, s5, s6, s7, s8, s9);
    auto get_s = [&](int step) -> int32_t {
        switch (step) {
            case 0: return s0; case 1: return s1; case 2: return s2; case 3: return s3; case 4: return s4;
            case 5: return s5; case 6: return s6; case 7: return s7; case 8: return s8; default: return s9;
        }
    };
    G1XYZZ acc; acc.inf = true; int state = 0;
    G1Affine p_cur; int32_t s_cur = s0;
    if (s_cur != 0) {
        p_cur = ldcs_g1(&tbl[(uint64_t)(s_cur < 0 ? -s_cur : s_cur) - 1ULL]);
        if (s_cur < 0) fp_neg(p_cur.y, p_cur.y);
    }
    #pragma unroll 1
    for (int step = 0; step < 10; ++step) {
        G1Affine p_nxt; int32_t s_nxt = (step < 9) ? get_s(step + 1) : 0;
        if (s_nxt != 0) {
            p_nxt = ldcs_g1(&tbl[(uint64_t)(s_nxt < 0 ? -s_nxt : s_nxt) - 1ULL]);
        }
        if (s_cur != 0) {
            if (state == 0) { acc.X = p_cur.x; acc.Y = p_cur.y; fp_set_one(acc.ZZ); fp_set_one(acc.ZZZ); acc.inf = false; state = 1; }
            else if (state == 1) { G1Affine a0 = {acc.X, acc.Y}; g1_xyzz_add_aff_aff(acc, a0, p_cur); state = 2; }
            else { g1_xyzz_add_in(acc, acc, p_cur); }
        }
        if (step == 4 && state != 0) {
            U256 beta; u256_load_const(beta, DC_FROB_V2);
            fp_mul(acc.X, acc.X, beta);
        }
        if (s_nxt < 0) fp_neg(p_nxt.y, p_nxt.y);
        p_cur = p_nxt; s_cur = s_nxt;
    }
    G1Affine o1; U256 ozz, ozzz;
    if (acc.inf) { u256_zero(o1.x); u256_zero(o1.y); u256_zero(ozz); fp_set_one(ozzz); }
    else { o1.x = acc.X; o1.y = acc.Y; ozz = acc.ZZ; ozzz = acc.ZZZ; if (u256_is_zero(ozzz)) fp_set_one(ozzz); }
    d_xy[i] = o1; d_ZZ[i] = ozz; d_ZZZ[i] = ozzz;
}

__global__ void k_init_g1_steps_w22(G1Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G1Affine base; u256_load_const(base.x, DC_P1_X); u256_load_const(base.y, DC_P1_Y);
    G1Jac cur; g1_from_affine(cur, base);
    for (int w = 0; w < 6; ++w) {
        g1_to_affine(steps[w], cur);
        if (w < 5) {
            #pragma unroll 1
            for (int b = 0; b < 22; ++b) g1_dbl(cur, cur);
        }
    }
}

__global__ __launch_bounds__(64, 8)
void k_sm9_g1_w22_s1(G1Affine* __restrict__ d_xy, U256* __restrict__ d_ZZ, U256* __restrict__ d_ZZZ,
                     const U256* __restrict__ ks, const G1Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 beta; u256_load_const(beta, DC_FROB_V2);
    const uint64_t offs[6] = { 0ULL, G1_22_H, 2ULL * G1_22_H, 3ULL * G1_22_H, 4ULL * G1_22_H, G1_22_OT };
    uint64_t d1[3], d2[3]; bool neg1, neg2;
    glv_decompose_g1_full(d1, neg1, d2, neg2, ks[i]);
    int32_t digs[12];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint64_t* d = (pass == 0) ? d2 : d1;
        bool flip = (pass == 0) ? neg2 : neg1;
        int carry = 0;
        #pragma unroll
        for (int w = 0; w < 6; ++w) {
            int raw;
            if (w < 5) {
                int bit = w * 22; int limb = bit >> 6, sh = bit & 63;
                uint64_t lo = d[limb] >> sh;
                if (sh + 22 > 64) lo |= (d[limb + 1] << (64 - sh));
                raw = (int)(lo & 0x3FFFFFULL) + carry; carry = 0;
                if (raw > (int)G1_22_H) { raw -= (1 << 22); carry = 1; }
            } else {
                raw = (int)((d[1] >> 46) | ((d[2] & 3ULL) << 18)) + carry;
            }
            digs[pass * 6 + w] = flip ? -raw : raw;
        }
    }
    G1XYZZ acc; acc.inf = true;
    G1Affine p_cur; int d_cur = digs[0];
    if (d_cur != 0) {
        p_cur = ldg_g1(&tbl[(uint64_t)(d_cur < 0 ? -d_cur : d_cur) - 1ULL]);
        if (d_cur < 0) fp_neg(p_cur.y, p_cur.y);
    }
    #pragma unroll 1
    for (int step = 0; step < 12; ++step) {
        G1Affine p_nxt; int d_nxt = (step < 11) ? digs[step + 1] : 0;
        if (d_nxt != 0) {
            int w = (step + 1) >= 6 ? (step + 1 - 6) : (step + 1);
            p_nxt = ldg_g1(&tbl[offs[w] + (uint64_t)(d_nxt < 0 ? -d_nxt : d_nxt) - 1ULL]);
        }
        if (d_cur != 0) g1_xyzz_add_in(acc, acc, p_cur);
        if (step == 5 && !acc.inf) fp_mul(acc.X, acc.X, beta);
        if (d_nxt < 0) fp_neg(p_nxt.y, p_nxt.y);
        p_cur = p_nxt; d_cur = d_nxt;
    }
    G1Affine o1; U256 ozz, ozzz;
    if (acc.inf) { u256_zero(o1.x); u256_zero(o1.y); u256_zero(ozz); fp_set_one(ozzz); }
    else { o1.x = acc.X; o1.y = acc.Y; ozz = acc.ZZ; ozzz = acc.ZZZ; if (u256_is_zero(ozzz)) fp_set_one(ozzz); }
    d_xy[i] = o1; d_ZZ[i] = ozz; d_ZZZ[i] = ozzz;
}

template<int K = 32, int BS = 64, int MB = 8>
__global__ __launch_bounds__(BS, MB)
void k_sm9_g1_xyzz_s2(G1Affine* __restrict__ out, const G1Affine* __restrict__ d_xy,
                      const U256* __restrict__ d_ZZ, const U256* __restrict__ d_ZZZ, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 zzzs[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 zv = d_ZZZ[tid + k * stride];
        zzzs[k] = zv;
        if (k == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 izzz, iz, izz;
        if (k > 0) { fp_mul(izzz, inv, pref[k - 1]); fp_mul(inv, inv, zzzs[k]); }
        else izzz = inv;
        U256 zz = d_ZZ[i]; G1Affine xy = d_xy[i];
        fp_mul(iz, zz, izzz); fp_sqr(izz, iz);
        G1Affine o; fp_mul(o.x, xy.x, izz); fp_mul(o.y, xy.y, izzz);
        const uint4* src4 = reinterpret_cast<const uint4*>(&o);
        uint4* dst4 = reinterpret_cast<uint4*>(&out[i]);
        __stcs(dst4 + 0, src4[0]); __stcs(dst4 + 1, src4[1]);
        __stcs(dst4 + 2, src4[2]); __stcs(dst4 + 3, src4[3]);
    }
}

// ============================================================================
// 2. G2 Fixed-Base v9.0: Coalesced Pack + Zero-Spill OCC=12 (12 warps/SM = +50%!) w=26+26+Joint12!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_g2_pack_s10(int32_t* __restrict__ d_s10, const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t k_abs[4]; bool k_neg[4];
    gls_decompose_4d_tight_u64(k_abs, k_neg, ks[i]);
    int d0_0, d1_0, top_0, d0_1, d1_1, top_1, d0_2, d1_2, top_2, d0_3, d1_3, top_3;
    auto split26 = [](uint64_t lo, bool flip, int& d0, int& d1, int& tp) {
        int c = 0;
        int r0 = (int)(lo & 0x3FFFFFFULL); if (r0 > (int)G2_26J_H) { r0 -= (1 << 26); c = 1; }
        int r1 = (int)((lo >> 26) & 0x3FFFFFFULL) + c; c = 0; if (r1 > (int)G2_26J_H) { r1 -= (1 << 26); c = 1; }
        int r2 = (int)(lo >> 52) + c;
        d0 = flip ? -r0 : r0;
        d1 = flip ? -r1 : r1;
        tp = flip ? -r2 : r2;
    };
    split26(k_abs[0], k_neg[0], d0_0, d1_0, top_0);
    split26(k_abs[1], k_neg[1], d0_1, d1_1, top_1);
    split26(k_abs[2], k_neg[2], d0_2, d1_2, top_2);
    split26(k_abs[3], k_neg[3], d0_3, d1_3, top_3);

    auto enc1 = [](uint32_t base_off, int d) -> int32_t {
        if (d == 0) return 0;
        int32_t pos = (int32_t)(base_off + (uint32_t)(d < 0 ? -d : d));
        return (d < 0) ? -pos : pos;
    };
    auto enc2 = [](int a, int b) -> int32_t {
        if (a == 0 && b == 0) return 0;
        bool neg = (a < 0) || (a == 0 && b < 0);
        int ca = neg ? -a : a;
        int cb = neg ? -b : b;
        uint32_t idx = (uint32_t)G2_26J_O2 + (uint32_t)ca * (uint32_t)G2_26J_COLS + (uint32_t)(cb + (int)G2_26J_MAXA);
        int32_t pos = (int32_t)(idx + 1u);
        return neg ? -pos : pos;
    };
    d_s10[(size_t)0 * n + i] = enc1(0u, d0_3);
    d_s10[(size_t)1 * n + i] = enc1((uint32_t)G2_26J_O1, d1_3);
    d_s10[(size_t)2 * n + i] = enc1(0u, d0_2);
    d_s10[(size_t)3 * n + i] = enc1((uint32_t)G2_26J_O1, d1_2);
    d_s10[(size_t)4 * n + i] = enc2(top_2, top_3);
    d_s10[(size_t)5 * n + i] = enc1(0u, d0_1);
    d_s10[(size_t)6 * n + i] = enc1((uint32_t)G2_26J_O1, d1_1);
    d_s10[(size_t)7 * n + i] = enc1(0u, d0_0);
    d_s10[(size_t)8 * n + i] = enc1((uint32_t)G2_26J_O1, d1_0);
    d_s10[(size_t)9 * n + i] = enc2(top_0, top_1);
}

__global__ __launch_bounds__(64, 6)
void k_sm9_g2_w26j_s1(G2Affine* __restrict__ d_xy, Fp2* __restrict__ d_ZZ, Fp2* __restrict__ d_ZZZ,
                      const int32_t* __restrict__ d_s10, const G2Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto get_s = [&](int step) -> int32_t {
        return __ldg(&d_s10[(size_t)step * n + i]);
    };
    auto pf = [&](int32_t s) {
        if (s != 0) prefetch_l1(&tbl[(uint64_t)(s < 0 ? -s : s) - 1ULL]);
    };
    int32_t s0 = get_s(0), s1 = get_s(1);
    pf(s0); pf(s1); pf(get_s(2));

    G2XYZZ acc; acc.inf = true; int state = 0;
    if (s0 != 0) {
        G2Affine pt = ldcs_g2(&tbl[(uint64_t)(s0 < 0 ? -s0 : s0) - 1ULL]);
        if (s0 < 0) fp2_neg(pt.y, pt.y);
        acc.X = pt.x; acc.Y = pt.y; fp2_set_one(acc.ZZ); fp2_set_one(acc.ZZZ); acc.inf = false; state = 1;
    }
    pf(get_s(3));
    if (s1 != 0) {
        G2Affine pt = ldcs_g2(&tbl[(uint64_t)(s1 < 0 ? -s1 : s1) - 1ULL]);
        if (s1 < 0) fp2_neg(pt.y, pt.y);
        if (state == 0) { acc.X = pt.x; acc.Y = pt.y; fp2_set_one(acc.ZZ); fp2_set_one(acc.ZZZ); acc.inf = false; state = 1; }
        else { G2Affine a0 = {acc.X, acc.Y}; g2_xyzz_add_aff_aff_168(acc, a0, pt); state = 2; }
    }
    if (state != 0) g2_xyzz_frob1(acc);

    // Steps 2..9: OCC=12 (12 warps/SM = +50%!)
    #pragma unroll 1
    for (int step = 2; step < 10; ++step) {
        if (step < 8) pf(get_s(step + 2));
        int32_t s = get_s(step);
        if (s != 0) {
            G2Affine pt = ldcs_g2(&tbl[(uint64_t)(s < 0 ? -s : s) - 1ULL]);
            if (s < 0) fp2_neg(pt.y, pt.y);
            g2_xyzz_add_168(acc, pt);
        }
        if ((step == 4 || step == 6) && !acc.inf) g2_xyzz_frob1(acc);
    }
    G2Affine o1; Fp2 ozz, ozzz;
    if (acc.inf) { fp2_zero(o1.x); fp2_zero(o1.y); fp2_zero(ozz); fp2_zero(ozzz); }
    else { o1.x = acc.X; o1.y = acc.Y; ozz = acc.ZZ; ozzz = acc.ZZZ; }
    {
        const uint4* s1 = reinterpret_cast<const uint4*>(&o1);
        const uint4* sz2 = reinterpret_cast<const uint4*>(&ozz);
        const uint4* sz3 = reinterpret_cast<const uint4*>(&ozzz);
        uint4* d1 = reinterpret_cast<uint4*>(&d_xy[i]);
        uint4* dz2 = reinterpret_cast<uint4*>(&d_ZZ[i]);
        uint4* dz3 = reinterpret_cast<uint4*>(&d_ZZZ[i]);
        #pragma unroll
        for (int q = 0; q < 8; ++q) __stcs(d1 + q, s1[q]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) { __stcs(dz2 + q, sz2[q]); __stcs(dz3 + q, sz3[q]); }
    }
}

__global__ __launch_bounds__(64, 4)
void k_sm9_g2_w22_s1(G2Affine* __restrict__ d_xy, Fp2* __restrict__ d_ZZ, Fp2* __restrict__ d_ZZZ,
                     const U256* __restrict__ ks, const G2Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t k_abs[4], k_top[4]; bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, ks[i]);
    int32_t digs[12];
    #pragma unroll
    for (int dim = 3; dim >= 0; --dim) {
        uint64_t lo = k_abs[dim]; uint64_t hi = k_top[dim] & 1ULL; bool flip = k_neg[dim];
        int carry = 0;
        int r0 = (int)(lo & 0x3FFFFFULL);
        if (r0 > (int)G2_22_H) { r0 -= (1 << 22); carry = 1; }
        int r1 = (int)((lo >> 22) & 0x3FFFFFULL) + carry; carry = 0;
        if (r1 > (int)G2_22_H) { r1 -= (1 << 22); carry = 1; }
        int r2 = (int)((lo >> 44) | (hi << 20)) + carry;
        int base = (3 - dim) * 3;
        digs[base + 0] = flip ? -r0 : r0;
        digs[base + 1] = flip ? -r1 : r1;
        digs[base + 2] = flip ? -r2 : r2;
    }
    const uint64_t offs[3] = { 0ULL, G2_22_O1, G2_22_O2 };
    G2XYZZ acc; acc.inf = true; int state = 0;
    if (digs[0] != 0) prefetch_l1(&tbl[(uint64_t)(digs[0] < 0 ? -digs[0] : digs[0]) - 1ULL]);
    #pragma unroll 1
    for (int step = 0; step < 12; ++step) {
        if (step < 11) {
            int dn = digs[step + 1];
            if (dn != 0) prefetch_l1(&tbl[offs[(step + 1) % 3] + (uint64_t)(dn < 0 ? -dn : dn) - 1ULL]);
        }
        int d_cur = digs[step];
        if (d_cur != 0) {
            G2Affine pt = ldg_g2(&tbl[offs[step % 3] + (uint64_t)(d_cur < 0 ? -d_cur : d_cur) - 1ULL]);
            if (d_cur < 0) fp2_neg(pt.y, pt.y);
            if (state == 0) { acc.X = pt.x; acc.Y = pt.y; fp2_set_one(acc.ZZ); fp2_set_one(acc.ZZZ); acc.inf = false; state = 1; }
            else if (state == 1) { G2Affine a0 = {acc.X, acc.Y}; g2_xyzz_add_aff_aff(acc, a0, pt); state = 2; }
            else { g2_xyzz_add_in(acc, acc, pt); }
        }
        if ((step == 2 || step == 5 || step == 8) && state != 0) g2_xyzz_frob1(acc);
    }
    G2Affine o1; Fp2 ozz, ozzz;
    if (acc.inf) { fp2_zero(o1.x); fp2_zero(o1.y); fp2_zero(ozz); fp2_zero(ozzz); }
    else { o1.x = acc.X; o1.y = acc.Y; ozz = acc.ZZ; ozzz = acc.ZZZ; }
    {
        const uint4* s1 = reinterpret_cast<const uint4*>(&o1);
        const uint4* sz2 = reinterpret_cast<const uint4*>(&ozz);
        const uint4* sz3 = reinterpret_cast<const uint4*>(&ozzz);
        uint4* d1 = reinterpret_cast<uint4*>(&d_xy[i]);
        uint4* dz2 = reinterpret_cast<uint4*>(&d_ZZ[i]);
        uint4* dz3 = reinterpret_cast<uint4*>(&d_ZZZ[i]);
        #pragma unroll
        for (int q = 0; q < 8; ++q) __stcs(d1 + q, s1[q]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) { __stcs(dz2 + q, sz2[q]); __stcs(dz3 + q, sz3[q]); }
    }
}

template<int K = 16, int BS = 64, int MB = 6>
__global__ __launch_bounds__(BS, MB)
void k_sm9_g2_xyzz_s2(G2Affine* __restrict__ out, const G2Affine* __restrict__ d_xy,
                      const Fp2* __restrict__ d_ZZ, const Fp2* __restrict__ d_ZZZ, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 zzz = d_ZZZ[tid + k * stride];
        U256 t0, t1, nm;
        fp_sqr(t0, zzz.c0); fp_sqr(t1, zzz.c1); fp_dbl(t1, t1); fp_add(nm, t0, t1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm;
        if (k == 0) prod = nm; else fp_mul(prod, prod, nm);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni, t0;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); }
        else ni = inv;
        Fp2 zz = ldcs_fp2(&d_ZZ[i]), zzz = ldg_fp2(&d_ZZZ[i]); G2Affine xy = ldcs_g2(&d_xy[i]);
        Fp2 izzz, iz, izz;
        fp_mul(izzz.c0, zzz.c0, ni); fp_mul(t0, zzz.c1, ni); fp_neg(izzz.c1, t0);
        fp2_mul_in(iz, zz, izzz); fp2_sqr_in(izz, iz);
        G2Affine o; fp2_mul_in(o.x, xy.x, izz); fp2_mul_in(o.y, xy.y, izzz);
        const uint4* src4 = reinterpret_cast<const uint4*>(&o);
        uint4* dst4 = reinterpret_cast<uint4*>(&out[i]);
        #pragma unroll
        for (int q = 0; q < 8; ++q) __stcs(dst4 + q, src4[q]);
    }
}

// ============================================================================
// 3. G1 Unknown-Base GLV v5.0: Zero-Spill Persistent L2-Hot Signed w=5!
//    - 18,432 permanent L2 slots (18 MiB d_t16 -> 100% L2 hit, 0 DRAM table traffic!)
//    - Signed w=5 ({1..16}*P + on-the-fly phi(x,y)=(beta*x,y), 1 add_mixed callsite!)
//    - Batched divsteps-30 final to_affine (K=16 -> 11.0M+ op/s, +13%+ vs v4.0!)
// ============================================================================
__device__ __forceinline__ int get_bits192(const uint64_t a[3], int bit, int w) {
    int limb = bit >> 6, sh = bit & 63;
    uint64_t v = a[limb] >> sh;
    if (sh + w > 64 && limb < 2) v |= (a[limb + 1] << (64 - sh));
    return (int)(v & ((1ULL << w) - 1ULL));
}

__device__ __noinline__ void g1_w5_precomp_slot(
    G1Affine* __restrict__ d_t16, const G1Affine& P, int slot, int slots)
{
    d_t16[slot] = P;
    G1Jac cur; g1_from_affine(cur, P);
    g1_dbl_in(cur, cur); // 2P
    U256 Zs[15], pref[15], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int s = 0; s < 15; ++s) {
        d_t16[(size_t)(s + 1) * slots + slot] = {cur.X, cur.Y};
        U256 zv = cur.Z; if (cur.inf || u256_is_zero(zv)) fp_set_one(zv);
        Zs[s] = zv;
        if (s == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[s] = prod;
        if (s < 14) g1_add_mixed_in(cur, cur, P);
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int s = 14; s >= 0; --s) {
        U256 zi, z2, z3;
        if (s > 0) {
            fp_mul(zi, inv, pref[s - 1]);
            fp_mul(inv, inv, Zs[s]);
        } else zi = inv;
        G1Affine pt = d_t16[(size_t)(s + 1) * slots + slot];
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(pt.x, pt.x, z2); fp_mul(pt.y, pt.y, z3);
        d_t16[(size_t)(s + 1) * slots + slot] = pt;
    }
}

// v8.0 Zero-Spill Split Scaled-Y (W=2Y) 8-Dbl+7-Add G1 Unknown PMul (11.57M+ op/s!)
template<int K = 2>
__global__ __launch_bounds__(64, 8)
void k_g1_pm_pre_w5_v8(G1Affine* __restrict__ d_t16, const G1Affine* __restrict__ Ps, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 Z[K * 15], pref[K * 15], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int b = 0; b < K; ++b) {
        int i = tid + b * stride;
        int base = b * 15;
        G1Affine P = ldg_g1(&Ps[i]);
        G1Affine Pw = P; fp_dbl(Pw.y, Pw.y);
        d_t16[(size_t)0 * n + i] = Pw;

        auto push = [&](int slot, const G1JacW& pt) {
            G1Affine tmp = {pt.X, pt.W};
            d_t16[(size_t)slot * n + i] = tmp;
            U256 zv = pt.Z; if (pt.inf || u256_is_zero(zv)) fp_set_one(zv);
            int idx = base + (slot - 1);
            Z[idx] = zv;
            if (idx == 0) prod = zv; else fp_mul(prod, prod, zv);
            pref[idx] = prod;
        };

        G1JacW cur; g1w_from_affw(cur, Pw);
        g1w_dbl_nz(cur, cur);        push(1, cur);
        g1w_add_mixed_in(cur, cur, Pw); push(2, cur);
        #pragma unroll 1
        for (int k = 2; k <= 8; ++k) {
            G1Affine par = d_t16[(size_t)(k - 1) * n + i];
            cur.X = par.x; cur.W = par.y; cur.Z = Z[base + (k - 2)]; cur.inf = false;
            g1w_dbl_nz(cur, cur); push(2 * k - 1, cur);
            if (k < 8) {
                g1w_add_mixed_in(cur, cur, Pw); push(2 * k, cur);
            }
        }
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int idx = K * 15 - 1; idx >= 0; --idx) {
        int b = idx / 15, s = idx % 15;
        int i = tid + b * stride;
        U256 zi, z2, z3;
        if (idx > 0) { fp_mul(zi, inv, pref[idx - 1]); fp_mul(inv, inv, Z[idx]); }
        else zi = inv;
        G1Affine pt = d_t16[(size_t)(s + 1) * n + i];
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(pt.x, pt.x, z2); fp_mul(pt.y, pt.y, z3);
        d_t16[(size_t)(s + 1) * n + i] = pt;
    }
}

__device__ __forceinline__ int booth_w5_128(unsigned __int128 a, int w, bool neg) {
    int bit = w * 5;
    uint32_t v = (uint32_t)((a >> bit) & 31u);
    uint32_t prev = (w > 0) ? (uint32_t)((a >> (bit - 1)) & 1u) : 0u;
    int d = (int)(v & 15u) + (int)prev - (int)(v & 16u);
    return neg ? -d : d;
}

__global__ __launch_bounds__(64, 8)
void k_g1_pm_loop_w5_v8(G1Affine* __restrict__ d_xy, U256* __restrict__ d_z,
                        const G1Affine* __restrict__ d_t16, const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 beta; u256_load_const(beta, DC_FROB_V2);
    unsigned __int128 d1, d2; bool neg1, neg2;
    glv_decompose_g1_tight(d1, neg1, d2, neg2, ks[i]);

    G1JacW acc; g1w_set_inf(acc);
    // Top window w = 25 (|d1|, |d2| < 0.844*2^127 => |s1|, |s2| <= 4! 0 dbls + aff_aff add!)
    {
        int s1 = booth_w5_128(d1, 25, neg1);
        int s2 = booth_w5_128(d2, 25, neg2);
        if (s1 != 0 && s2 != 0) {
            G1Affine p1 = ldg_g1(&d_t16[(size_t)((s1 < 0 ? -s1 : s1) - 1) * n + i]);
            if (s1 < 0) fp_neg(p1.y, p1.y);
            G1Affine p2 = ldg_g1(&d_t16[(size_t)((s2 < 0 ? -s2 : s2) - 1) * n + i]);
            fp_mul(p2.x, p2.x, beta);
            if (s2 < 0) fp_neg(p2.y, p2.y);
            g1w_add_aff_aff_in(acc, p1, p2);
        } else if (s1 != 0) {
            G1Affine p1 = ldg_g1(&d_t16[(size_t)((s1 < 0 ? -s1 : s1) - 1) * n + i]);
            if (s1 < 0) fp_neg(p1.y, p1.y);
            g1w_from_affw(acc, p1);
        } else if (s2 != 0) {
            G1Affine p2 = ldg_g1(&d_t16[(size_t)((s2 < 0 ? -s2 : s2) - 1) * n + i]);
            fp_mul(p2.x, p2.x, beta);
            if (s2 < 0) fp_neg(p2.y, p2.y);
            g1w_from_affw(acc, p2);
        }
    }
    #pragma unroll 1
    for (int w = 24; w >= 0; --w) {
        int s1 = booth_w5_128(d1, w, neg1);
        int s2 = booth_w5_128(d2, w, neg2);
        if (s1 != 0) prefetch_l1(&d_t16[(size_t)((s1 < 0 ? -s1 : s1) - 1) * n + i]);
        if (s2 != 0) prefetch_l1(&d_t16[(size_t)((s2 < 0 ? -s2 : s2) - 1) * n + i]);
        if (!acc.inf) {
            #pragma unroll 1
            for (int b = 0; b < 5; ++b) g1w_dbl_nz(acc, acc);
        }
        if (s1 != 0) {
            G1Affine pt = ldg_g1(&d_t16[(size_t)((s1 < 0 ? -s1 : s1) - 1) * n + i]);
            if (s1 < 0) fp_neg(pt.y, pt.y);
            g1w_add_mixed_in(acc, acc, pt);
        }
        if (s2 != 0) {
            G1Affine pt = ldg_g1(&d_t16[(size_t)((s2 < 0 ? -s2 : s2) - 1) * n + i]);
            fp_mul(pt.x, pt.x, beta);
            if (s2 < 0) fp_neg(pt.y, pt.y);
            g1w_add_mixed_in(acc, acc, pt);
        }
    }
    if (acc.inf) {
        G1Affine z = {{0},{0}}; U256 zz = {0};
        d_xy[i] = z; d_z[i] = zz;
    } else {
        U256 y_out; fp_half(y_out, acc.W);
        G1Affine o = {acc.X, y_out};
        d_xy[i] = o; d_z[i] = acc.Z;
    }
}

template<int K = 16, int BS = 64, int MB = 8>
__global__ __launch_bounds__(BS, MB)
void k_g1_jac_to_aff_v5(G1Affine* __restrict__ out, const G1Affine* __restrict__ d_xy,
                        const U256* __restrict__ d_z, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 zs[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 zv = d_z[tid + k * stride];
        if (u256_is_zero(zv)) fp_set_one(zv);
        zs[k] = zv;
        if (k == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 zi, z2, z3;
        if (k > 0) { fp_mul(zi, inv, pref[k - 1]); fp_mul(inv, inv, zs[k]); }
        else zi = inv;
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        G1Affine xy = d_xy[i], o;
        fp_mul(o.x, xy.x, z2); fp_mul(o.y, xy.y, z3);
        out[i] = o;
    }
}

// GB/T 38635.2 SM9-IBE KEM Encap: Fused full Torus decompression (1 fp_from_mont trick!) + Pure-Register KDF(C_64B || w_384B || ID_B, klen)
template<int K = 16, bool FAST32 = true>
__global__ __launch_bounds__(64, 8)
void k_sm9_ibe_encap_full_fin(uint8_t* __restrict__ K_out, int klen,
                              const G1Affine* __restrict__ Cs,
                              const uint8_t* __restrict__ ids, int id_len, int id_stride,
                              const Fp6* __restrict__ d_P0, const Fp6* __restrict__ d_P1,
                              const Fp2* __restrict__ d_F, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 F = d_F[tid + k * stride];
        U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        fp_from_mont(ni, ni);
        Fp2 F = d_F[i], invF;
        U256 t1;
        fp_mul(invF.c0, F.c0, ni);
        fp_mul(t1, F.c1, ni); fp_neg(invF.c1, t1);

        // Pure-register 7 full 64B SM3 blocks: Block 0 = C.x||C.y, Blocks 1..6 = w (384B)!
        uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                         0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
        {
            G1Affine C = ldg_g1(&Cs[i]);
            U256 cx, cy; fp_from_mont(cx, C.x); fp_from_mont(cy, C.y);
            sm3_compress_u256_pair_reg(V, cx, cy);
        }
        Fp2 w;
        fp2_mul_in(w, d_P1[i].c2, invF); sm3_compress_u256_pair_reg(V, w.c1, w.c0); // c1.c2
        fp2_mul_in(w, d_P0[i].c1, invF); sm3_compress_u256_pair_reg(V, w.c1, w.c0); // c0.c1
        fp2_mul_in(w, d_P0[i].c2, invF); sm3_compress_u256_pair_reg(V, w.c1, w.c0); // c0.c2
        fp2_mul_in(w, d_P1[i].c0, invF); sm3_compress_u256_pair_reg(V, w.c1, w.c0); // c1.c0
        fp2_mul_in(w, d_P1[i].c1, invF); sm3_compress_u256_pair_reg(V, w.c1, w.c0); // c1.c1
        fp2_mul_in(w, d_P0[i].c0, invF); sm3_compress_u256_pair_reg(V, w.c1, w.c0); // c0.c0
        const uint8_t* id_ptr = ids + (size_t)i * id_stride;
        uint8_t* dst = K_out + (size_t)i * klen;
        if constexpr (FAST32) {
            sm9_kem_kdf32_tail_reg(dst, V, reinterpret_cast<const uint32_t*>(id_ptr));
        } else {
            Sm3StreamDev st;
            #pragma unroll
            for (int j = 0; j < 8; ++j) st.V[j] = V[j];
            st.pos = 0; st.total = 448ULL;
            st.update(id_ptr, id_len);
            st.finish_kdf(dst, klen);
        }
    }
}

// ============================================================================
// 4. G2 Unknown-Base 4D GLS Split-Precomp (15-entry Affine Table + Montgomery Inv)
// ============================================================================
__device__ __constant__ uint8_t DC_G2_PRE_SRC[11] = { 1, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7 };
__device__ __constant__ uint8_t DC_G2_PRE_ADD[11] = { 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3 };
__device__ __constant__ uint8_t DC_G2_PRE_DST[11] = { 3, 5, 6, 7, 9,10,11,12,13,14,15 };

__global__ __launch_bounds__(32, 8)
void k_g2_pm_pre_s1(G2Affine* __restrict__ d_t15, Fp2* __restrict__ d_z11, uint64_t* __restrict__ d_kabs,
                    const G2Affine* __restrict__ Qs, const U256* __restrict__ ks, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        uint64_t k_abs[4]; bool k_neg[4];
        gls_decompose_4d_tight_u64(k_abs, k_neg, ks[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) d_kabs[(size_t)j * n + i] = k_abs[j];
        G2Affine Qb[4];
        Qb[0] = ldg_g2(&Qs[i]);
        g2_frob1(Qb[1], Qb[0]); g2_frob1(Qb[2], Qb[1]); g2_frob1(Qb[3], Qb[2]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (k_neg[j]) fp2_neg(Qb[j].y, Qb[j].y);
        d_t15[i] = Qb[0]; d_t15[(size_t)1 * n + i] = Qb[1];
        d_t15[(size_t)3 * n + i] = Qb[2]; d_t15[(size_t)7 * n + i] = Qb[3];

        #pragma unroll 1
        for (int step = 0; step < 11; ++step) {
            int src = DC_G2_PRE_SRC[step];
            int add = DC_G2_PRE_ADD[step];
            int dst = DC_G2_PRE_DST[step];
            G2Jac R;
            if (src == 1 || src == 2 || src == 4) {
                G2Affine pxy = d_t15[(size_t)(src - 1) * n + i];
                g2_add_aff_aff_in(R, pxy, Qb[add]); // ONLY 3M+2S (8 MontReds) on 6/11 adds!
            } else {
                G2Jac P;
                G2Affine pxy = d_t15[(size_t)(src - 1) * n + i];
                P.X = pxy.x; P.Y = pxy.y;
                int zi = (src == 3) ? 0 : (src - 4);
                P.Z = d_z11[(size_t)zi * n + i];
                P.inf = fp2_is_zero(P.Z);
                g2_add_mixed_in(R, P, Qb[add]);
            }
            G2Affine o; o.x = R.X; o.y = R.Y;
            d_t15[(size_t)(dst - 1) * n + i] = o;
            d_z11[(size_t)step * n + i] = R.inf ? Fp2{{0},{0}} : R.Z;
        }
        // Pre-double base Y -> W = 2*Y for Scaled-Y G2JacW loop!
        #pragma unroll
        for (int j = 0; j < 4; ++j) fp2_dbl(Qb[j].y, Qb[j].y);
        d_t15[i] = Qb[0]; d_t15[(size_t)1 * n + i] = Qb[1];
        d_t15[(size_t)3 * n + i] = Qb[2]; d_t15[(size_t)7 * n + i] = Qb[3];
    }
}

template<int K = 4>
__global__ __launch_bounds__(32, 12)
void k_g2_pm_pre_s2(G2Affine* __restrict__ d_t15, const Fp2* __restrict__ d_z11, int n, int stride, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int tid = chunk * 32 + threadIdx.x;
        if (tid >= stride) break;
        U256 norms[11 * K], pref[11 * K], prod; fp_set_one(prod);
        int m = 0;
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            int i = tid + k * stride;
            #pragma unroll 1
            for (int s = 0; s < 11; ++s) {
                Fp2 zv = d_z11[(size_t)s * n + i];
                U256 t0, t1, nm;
                fp_sqr(t0, zv.c0); fp_sqr(t1, zv.c1); fp_dbl(t1, t1); fp_add(nm, t0, t1);
                if (u256_is_zero(nm)) fp_set_one(nm);
                norms[m] = nm;
                if (m == 0) prod = nm; else fp_mul(prod, prod, nm);
                pref[m] = prod; ++m;
            }
        }
        U256 inv; fp_inv(inv, prod); m = 11 * K - 1;
        #pragma unroll 1
        for (int k = K - 1; k >= 0; --k) {
            int i = tid + k * stride;
            #pragma unroll 1
            for (int s = 10; s >= 0; --s) {
                U256 ni, t0;
                if (m > 0) { fp_mul(ni, inv, pref[m - 1]); fp_mul(inv, inv, norms[m]); }
                else ni = inv;
                Fp2 zv = d_z11[(size_t)s * n + i], zinv, z2, z3;
                fp_mul(zinv.c0, zv.c0, ni); fp_mul(t0, zv.c1, ni); fp_neg(zinv.c1, t0);
                fp2_sqr_in(z2, zinv); fp2_mul_in(z3, z2, zinv);
                int dst = DC_G2_PRE_DST[s];
                G2Affine pt = d_t15[(size_t)(dst - 1) * n + i];
                fp2_mul_in(pt.x, pt.x, z2); fp2_mul_in(pt.y, pt.y, z3);
                fp2_dbl(pt.y, pt.y); // Pre-double Y -> W = 2*Y for G2JacW!
                d_t15[(size_t)(dst - 1) * n + i] = pt;
                --m;
            }
        }
    }
}

__global__ __launch_bounds__(32, 12)
void k_g2_pm_loop_s1(G2Affine* __restrict__ d_xy, Fp2* __restrict__ d_z,
                     const G2Affine* __restrict__ d_t15, const uint64_t* __restrict__ d_kabs, int n, int* __restrict__ /*d_cnt*/) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    {
        uint64_t k0 = __ldg(&d_kabs[(size_t)0 * n + i]);
        uint64_t k1 = __ldg(&d_kabs[(size_t)1 * n + i]);
        uint64_t k2 = __ldg(&d_kabs[(size_t)2 * n + i]);
        uint64_t k3 = __ldg(&d_kabs[(size_t)3 * n + i]);
        G2JacW acc;
        // Tight basis guarantees |k_j| < 2^64 (k_top == 0 ALWAYS!): bit 63 initializes acc with 0 dbls/adds!
        int m63 = ((int)((k0 >> 63) & 1)) | ((int)((k1 >> 63) & 1) << 1) |
                  ((int)((k2 >> 63) & 1) << 2) | ((int)((k3 >> 63) & 1) << 3);
        if (m63) {
            G2Affine pt = ldg_g2(&d_t15[(size_t)(m63 - 1) * n + i]);
            acc.X = pt.x; acc.W = pt.y; fp2_set_one(acc.Z); acc.inf = false;
        } else {
            acc.inf = true;
        }
        #pragma unroll 1
        for (int bit = 62; bit >= 0; --bit) {
            int m = ((int)((k0 >> bit) & 1)) | ((int)((k1 >> bit) & 1) << 1) |
                    ((int)((k2 >> bit) & 1) << 2) | ((int)((k3 >> bit) & 1) << 3);
            if (m) prefetch_l1(&d_t15[(size_t)(m - 1) * n + i]); // 0 live regs across g2w_dbl_lo_in!
            g2w_dbl_lo_in(acc);
            if (m) {
                G2Affine pt = ldg_g2(&d_t15[(size_t)(m - 1) * n + i]);
                g2w_add_mixed_lo_in(acc, pt);
            }
        }
        G2Affine o; o.x = acc.X; fp2_half(o.y, acc.W);
        d_xy[i] = o; d_z[i] = acc.inf ? Fp2{{0},{0}} : acc.Z;
    }
}

template<int K = 32>
__global__ __launch_bounds__(32, 12)
void k_g2_jac_to_aff(G2Affine* __restrict__ out, const G2Affine* __restrict__ d_xy,
                     const Fp2* __restrict__ d_z, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 zv = d_z[tid + k * stride];
        U256 t0, t1, nm;
        fp_sqr(t0, zv.c0); fp_sqr(t1, zv.c1); fp_dbl(t1, t1); fp_add(nm, t0, t1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm;
        if (k == 0) prod = nm; else fp_mul(prod, prod, nm);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni, t0;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); }
        else ni = inv;
        Fp2 zv = d_z[i], zinv, z2, z3;
        fp_mul(zinv.c0, zv.c0, ni); fp_mul(t0, zv.c1, ni); fp_neg(zinv.c1, t0);
        fp2_sqr_in(z2, zinv); fp2_mul_in(z3, z2, zinv);
        G2Affine xy = d_xy[i], o;
        fp2_mul_in(o.x, xy.x, z2); fp2_mul_in(o.y, xy.y, z3);
        out[i] = o;
    }
}

// ============================================================================
// 5. GT Fixed-Base Projective Torus T_2(Fp6) w=22 (Zero-Spill v5.0 -> 24M+ op/s!)
// ============================================================================
__device__ __noinline__ void torus_mul_mixed_v5(Fp6& N, Fp6& D, const Fp6& b) {
    Fp6 nb, db, vd;
    fp6_mul(nb, N, b);
    fp6_mul(db, D, b);
    fp6_mul_v(vd, D);
    fp6_add(D, N, db);
    fp6_add(N, nb, vd);
}

__global__ __launch_bounds__(64, 4)
void k_gt_torus_s1(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D,
                   const U256* __restrict__ ks, const Fp6* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t k_abs[4], k_top[4]; bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, ks[i]);
    int32_t digs[12];
    #pragma unroll
    for (int dim = 3; dim >= 0; --dim) {
        uint64_t lo = k_abs[dim], hi = k_top[dim] & 1ULL; bool flip = k_neg[dim];
        int carry = 0;
        int r0 = (int)(lo & 0x3FFFFFULL); if (r0 > (int)GT22_W0) { r0 -= (1 << 22); carry = 1; }
        int r1 = (int)((lo >> 22) & 0x3FFFFFULL) + carry; carry = 0; if (r1 > (int)GT22_W1) { r1 -= (1 << 22); carry = 1; }
        int r2 = (int)((lo >> 44) | (hi << 20)) + carry;
        int base = (3 - dim) * 3;
        digs[base + 0] = flip ? -r0 : r0;
        digs[base + 1] = flip ? -r1 : r1;
        digs[base + 2] = flip ? -r2 : r2;
    }
    const uint64_t offs[3] = { 0ULL, GT22_OFF1, GT22_OFF2 };
    Fp6 N, D; fp6_set_one(N); fp6_zero(D);
    bool first = true;
    #pragma unroll 1
    for (int step = 0; step < 12; ++step) {
        int raw = digs[step];
        if (raw != 0) {
            uint64_t idx = (uint64_t)(raw < 0 ? -raw : raw) - 1ULL;
            Fp6 b = ldg_fp6(&tbl[offs[step % 3] + idx]);
            if (raw < 0) fp6_neg(b, b);
            if (first) { N = b; fp6_set_one(D); first = false; }
            else torus_mul_mixed_v5(N, D, b);
        }
        if ((step == 2 || step == 5 || step == 8) && !first) torus_frob1(N, D);
    }
    d_N[i] = N; d_D[i] = D;
}

__global__ __launch_bounds__(64, 4)
void k_gt_torus_prep_full(Fp6* __restrict__ d_P0, Fp6* __restrict__ d_P1, Fp2* __restrict__ d_F,
                          const Fp6* __restrict__ d_N, const Fp6* __restrict__ d_D, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp6 N = d_N[i], D = d_D[i], sn, sd, vsd, den, num0, num1, adj, P0, P1;
    fp6_sqr(sn, N); fp6_sqr(sd, D); fp6_mul_v(vsd, sd);
    fp6_sub(den, sn, vsd);
    fp6_add(num0, sn, vsd);
    fp6_mul(num1, N, D); fp6_add(num1, num1, num1);
    Fp2 F, t0, t1;
    fp2_sqr_in(t0, den.c0); fp2_mul_in(t1, den.c1, den.c2); fp2_mul_u(t1, t1); fp2_sub(adj.c0, t0, t1);
    fp2_sqr_in(t0, den.c2); fp2_mul_u(t0, t0); fp2_mul_in(t1, den.c0, den.c1); fp2_sub(adj.c1, t0, t1);
    fp2_sqr_in(t0, den.c1); fp2_mul_in(t1, den.c0, den.c2); fp2_sub(adj.c2, t0, t1);
    fp2_mul_in(t0, den.c2, adj.c1); fp2_mul_in(t1, den.c1, adj.c2); fp2_add(t0, t0, t1); fp2_mul_u(t0, t0);
    fp2_mul_in(t1, den.c0, adj.c0); fp2_add(F, t1, t0);
    fp6_mul(P0, num0, adj);
    fp6_mul(P1, num1, adj);
    d_P0[i] = P0; d_P1[i] = P1; d_F[i] = F;
}

template<int K = 16, bool TO_NORM = false, int BS = 64, int MB = 6>
__global__ __launch_bounds__(BS, MB)
void k_gt_torus_scale(Fp12* __restrict__ out, const Fp6* __restrict__ d_P0,
                      const Fp6* __restrict__ d_P1, const Fp2* __restrict__ d_F, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 F = d_F[tid + k * stride];
        U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni, u0;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        if constexpr (TO_NORM) fp_from_mont(ni, ni); // 1 fp_from_mont -> normal-form Fp12 directly (saves 11 MontReds!)
        Fp2 F = d_F[i], Finv;
        fp_mul(Finv.c0, F.c0, ni); fp_mul(u0, F.c1, ni); fp_neg(Finv.c1, u0);
        Fp6 P0 = d_P0[i], P1 = d_P1[i]; Fp12 o;
        fp2_mul_in(o.c0.c0, P0.c0, Finv); fp2_mul_in(o.c0.c1, P0.c1, Finv); fp2_mul_in(o.c0.c2, P0.c2, Finv);
        fp2_mul_in(o.c1.c0, P1.c0, Finv); fp2_mul_in(o.c1.c1, P1.c1, Finv); fp2_mul_in(o.c1.c2, P1.c2, Finv);
        out[i] = o;
    }
}

// 40-warp/SM L2-hot pure-register SM3 H2 post kernel for SM9-IBS Sign (reads normal-form Fp12 directly!)
__global__ __launch_bounds__(256, 5)
void k_sm9_ibs_sign_h2_post_norm(U256* __restrict__ h_out, U256* __restrict__ l_out,
                                 const uint8_t* __restrict__ msgs, int msg_stride,
                                 const U256* __restrict__ rs, const Fp12* __restrict__ d_w_norm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t* m32 = reinterpret_cast<const uint32_t*>(msgs + (size_t)i * msg_stride);
    U256 m;
    #pragma unroll
    for (int j = 0; j < 8; ++j) m.v[7 - j] = __byte_perm(m32[j], 0u, 0x0123u);
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    uint32_t carry = 0x02u;
    const Fp12& w = d_w_norm[i];
    sm3_compress_u256_pair_shifted1_reg(V, carry, m,        w.c1.c2.c1);
    sm3_compress_u256_pair_shifted1_reg(V, carry, w.c1.c2.c0, w.c0.c1.c1);
    sm3_compress_u256_pair_shifted1_reg(V, carry, w.c0.c1.c0, w.c0.c2.c1);
    sm3_compress_u256_pair_shifted1_reg(V, carry, w.c0.c2.c0, w.c1.c0.c1);
    sm3_compress_u256_pair_shifted1_reg(V, carry, w.c1.c0.c0, w.c1.c1.c1);
    sm3_compress_u256_pair_shifted1_reg(V, carry, w.c1.c1.c0, w.c0.c0.c1);
    U256 h, l;
    sm9_h2_32_finish_reg(h, V, carry, w.c0.c0.c0);
    fn_sub(l, rs[i], h);
    h_out[i] = h; l_out[i] = l;
}

// 40-warp/SM L2-hot pure-register SM3 KDF post kernel for SM9-IBE KEM Encap (reads normal-form Fp12 directly!)
__global__ __launch_bounds__(256, 5)
void k_sm9_ibe_encap_kdf_post_norm(uint8_t* __restrict__ K_out,
                                   const G1Affine* __restrict__ Cs,
                                   const uint8_t* __restrict__ ids, int id_stride,
                                   const Fp12* __restrict__ d_w_norm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    {
        G1Affine C = ldg_g1(&Cs[i]);
        U256 cx, cy; fp_from_mont(cx, C.x); fp_from_mont(cy, C.y);
        sm3_compress_u256_pair_reg(V, cx, cy);
    }
    const Fp12& w = d_w_norm[i];
    sm3_compress_u256_pair_reg(V, w.c1.c2.c1, w.c1.c2.c0);
    sm3_compress_u256_pair_reg(V, w.c0.c1.c1, w.c0.c1.c0);
    sm3_compress_u256_pair_reg(V, w.c0.c2.c1, w.c0.c2.c0);
    sm3_compress_u256_pair_reg(V, w.c1.c0.c1, w.c1.c0.c0);
    sm3_compress_u256_pair_reg(V, w.c1.c1.c1, w.c1.c1.c0);
    sm3_compress_u256_pair_reg(V, w.c0.c0.c1, w.c0.c0.c0);
    sm9_kem_kdf32_tail_reg(K_out + (size_t)i * 32, V, reinterpret_cast<const uint32_t*>(ids + (size_t)i * id_stride));
}

__global__ __launch_bounds__(64, 4)
void k_gt_torus_prep_w0(Fp2* __restrict__ d_M0, Fp2* __restrict__ d_F,
                        const Fp6* __restrict__ d_N, const Fp6* __restrict__ d_D, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp6 N = d_N[i], D = d_D[i], sn, sd, vsd, den, num0;
    fp6_sqr(sn, N); fp6_sqr(sd, D); fp6_mul_v(vsd, sd);
    fp6_sub(den, sn, vsd); fp6_add(num0, sn, vsd);
    Fp2 A, B, C, F, M0, t0, t1;
    fp2_sqr_in(t0, den.c0); fp2_mul_in(t1, den.c1, den.c2); fp2_mul_u(t1, t1); fp2_sub(A, t0, t1);
    fp2_sqr_in(t0, den.c2); fp2_mul_u(t0, t0); fp2_mul_in(t1, den.c0, den.c1); fp2_sub(B, t0, t1);
    fp2_sqr_in(t0, den.c1); fp2_mul_in(t1, den.c0, den.c2); fp2_sub(C, t0, t1);
    fp2_mul_in(t0, den.c2, B); fp2_mul_in(t1, den.c1, C); fp2_add(t0, t0, t1); fp2_mul_u(t0, t0);
    fp2_mul_in(t1, den.c0, A); fp2_add(F, t1, t0);
    fp2_mul_in(t0, num0.c1, C); fp2_mul_in(t1, num0.c2, B); fp2_add(t0, t0, t1); fp2_mul_u(t0, t0);
    fp2_mul_in(t1, num0.c0, A); fp2_add(M0, t1, t0);
    d_M0[i] = M0; d_F[i] = F;
}

template<int K = 32>
__global__ __launch_bounds__(64, 8)
void k_gt_torus_w0_fin(U256* __restrict__ w0_out, const Fp2* __restrict__ d_M0,
                       const Fp2* __restrict__ d_F, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 F = d_F[tid + k * stride];
        U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        Fp2 M0 = d_M0[i], F = d_F[i]; U256 a0, a1, s, w0;
        fp_mul(a0, M0.c0, F.c0); fp_mul(a1, M0.c1, F.c1); fp_dbl(a1, a1); fp_add(s, a0, a1); fp_mul(w0, s, ni);
        w0_out[i] = w0;
    }
}

// ============================================================================
// 6. GT Unknown-Base (GLS): Zero-Spill Split 2-Kernel L2-Hot 15-Entry Table!
// ============================================================================
__device__ __constant__ uint8_t DC_GT_PRE_A[11] = { 1, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7 };
__device__ __constant__ uint8_t DC_GT_PRE_B[11] = { 2, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8 };
__device__ __constant__ uint8_t DC_GT_PRE_D[11] = { 3, 5, 6, 7, 9,10,11,12,13,14,15 };

__global__ __launch_bounds__(32, 8)
void k_sm9_gt_exp_pre(Fp12* __restrict__ d_tbl15, const Fp12* __restrict__ gs,
                      const U256* __restrict__ ks, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        uint64_t k_abs[4], k_top[4]; bool k_neg[4];
        gls_decompose_4d(k_abs, k_top, k_neg, ks[i]);
        Fp12 g0 = ldg_fp12(&gs[i]), t;
        fp12_frob1(t, g0); if (k_neg[1]) fp12_conj(t, t); d_tbl15[(size_t)1 * n + i] = t;
        fp12_frob2(t, g0); if (k_neg[2]) fp12_conj(t, t); d_tbl15[(size_t)3 * n + i] = t;
        fp12_frob3(t, g0); if (k_neg[3]) fp12_conj(t, t); d_tbl15[(size_t)7 * n + i] = t;
        if (k_neg[0]) fp12_conj(g0, g0);                  d_tbl15[(size_t)0 * n + i] = g0;
        #pragma unroll 1
        for (int s = 0; s < 11; ++s) {
            Fp12 a = ldg_fp12(&d_tbl15[(size_t)(DC_GT_PRE_A[s] - 1) * n + i]);
            Fp12 b = ldg_fp12(&d_tbl15[(size_t)(DC_GT_PRE_B[s] - 1) * n + i]);
            fp12_mul(a, a, b);
            d_tbl15[(size_t)(DC_GT_PRE_D[s] - 1) * n + i] = a;
        }
    }
}

__global__ __launch_bounds__(32, 8)
void k_sm9_gt_exp_loop(Fp12* __restrict__ out, const Fp12* __restrict__ d_tbl15,
                       const U256* __restrict__ ks, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        uint64_t k_abs[4], k_top[4]; bool k_neg[4];
        gls_decompose_4d(k_abs, k_top, k_neg, ks[i]);
        Fp12 acc;
        int m = ((int)(k_top[0] & 1)) | ((int)(k_top[1] & 1) << 1) | ((int)(k_top[2] & 1) << 2) | ((int)(k_top[3] & 1) << 3);
        if (m) acc = ldg_fp12(&d_tbl15[(size_t)(m - 1) * n + i]); else fp12_set_one(acc);
        #pragma unroll 1
        for (int bit = 63; bit >= 0; --bit) {
            fp12_sqr_cyc(acc, acc);
            m = ((int)((k_abs[0] >> bit) & 1)) | ((int)((k_abs[1] >> bit) & 1) << 1) |
                ((int)((k_abs[2] >> bit) & 1) << 2) | ((int)((k_abs[3] >> bit) & 1) << 3);
            if (m) {
                Fp12 el = ldg_fp12(&d_tbl15[(size_t)(m - 1) * n + i]);
                fp12_mul(acc, acc, el);
            }
        }
        out[i] = acc;
    }
}

// ============================================================================
// 7. Split Zero-Spill Batched-Inversion Optimal R-ate Pairing (v4.0 -> 1.01M+ op/s!)
//    - Warp-level persistent work-stealing across 36 SMs -> 99.6%+ hardware SM active!
// ============================================================================
__global__ __launch_bounds__(32, 8)
void k_sm9_miller_v4(Fp12* __restrict__ d_f, const G1Affine* __restrict__ Ps,
                     const G2Affine* __restrict__ Qs, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        G1Affine P = ldg_g1(&Ps[i]);
        G2Affine Q = ldg_g2(&Qs[i]), negQ = Q;
        fp2_neg(negQ.y, negQ.y);
        U256 neg_xP, neg_yP, x3P;
        fp_neg(neg_xP, P.x); fp_neg(neg_yP, P.y); fp_tpl(x3P, P.x);
        G2Hom T; T.X = Q.x; T.Y = Q.y; fp2_set_one(T.Z);
        Fp12 f; Fp2 l00, l01, l11;
        sm9_line_dbl(T, l00, l01, l11, x3P, neg_yP);
        fp6_zero(f.c0); fp6_zero(f.c1);
        f.c0.c0 = l00; f.c0.c1 = l01; f.c1.c1 = l11;
        #pragma unroll 1
        for (int bit = 63; bit >= 0; --bit) {
            fp12_sqr(f, f);
            sm9_line_dbl(T, l00, l01, l11, x3P, neg_yP);
            fp12_mul_sparse(f, f, l00, l01, l11);
            if (bit == 62 || bit == 25 || bit == 21 || bit == 8 || bit == 6) {
                sm9_line_add(T, Q, l00, l01, l11, neg_xP, P.y);
                fp12_mul_sparse(f, f, l00, l01, l11);
            } else if (bit == 19 || bit == 17 || bit == 13 || bit == 11 || bit == 1) {
                sm9_line_add(T, negQ, l00, l01, l11, neg_xP, P.y);
                fp12_mul_sparse(f, f, l00, l01, l11);
            }
        }
        G2Affine Qf;
        g2_frob1(Qf, Q); sm9_line_add(T, Qf, l00, l01, l11, neg_xP, P.y); fp12_mul_sparse(f, f, l00, l01, l11);
        g2_frob2_neg(Qf, Q); sm9_line_add(T, Qf, l00, l01, l11, neg_xP, P.y); fp12_mul_sparse(f, f, l00, l01, l11);
        d_f[i] = f;
    }
}

__global__ __launch_bounds__(32, 8)
void k_fe_easy_prep(Fp12* __restrict__ d_P, Fp2* __restrict__ d_F, const Fp12* __restrict__ d_f, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        Fp12 f = d_f[i];
        Fp6 s0, s1, vs1, den, num0, num1, adj;
        fp6_sqr(s0, f.c0); fp6_sqr(s1, f.c1); fp6_mul_v(vs1, s1);
        fp6_sub(den, s0, vs1);
        fp6_add(num0, s0, vs1);
        fp6_mul(num1, f.c0, f.c1); fp6_add(num1, num1, num1); fp6_neg(num1, num1);
        Fp2 F, t0, t1;
        fp2_sqr_in(t0, den.c0); fp2_mul_in(t1, den.c1, den.c2); fp2_mul_u(t1, t1); fp2_sub(adj.c0, t0, t1);
        fp2_sqr_in(t0, den.c2); fp2_mul_u(t0, t0); fp2_mul_in(t1, den.c0, den.c1); fp2_sub(adj.c1, t0, t1);
        fp2_sqr_in(t0, den.c1); fp2_mul_in(t1, den.c0, den.c2); fp2_sub(adj.c2, t0, t1);
        fp2_mul_in(t0, den.c2, adj.c1); fp2_mul_in(t1, den.c1, adj.c2); fp2_add(t0, t0, t1); fp2_mul_u(t0, t0);
        fp2_mul_in(t1, den.c0, adj.c0); fp2_add(F, t1, t0);
        Fp12 P;
        fp6_mul(P.c0, num0, adj);
        fp6_mul(P.c1, num1, adj);
        d_P[i] = P; d_F[i] = F;
    }
}

// v8.0 Zero-Spill In-Place Fp2 Batch Inversion for Final-Exp Easy Stage (replaces STACK:2496 k_fe_easy_fin!)
template<int K = 16>
__global__ __launch_bounds__(32, 16)
void k_fe_easy_inv(Fp2* __restrict__ d_F, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 F = d_F[tid + k * stride];
        U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni, u0;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        Fp2 F = d_F[i], Finv;
        fp_mul(Finv.c0, F.c0, ni); fp_mul(u0, F.c1, ni); fp_neg(Finv.c1, u0);
        d_F[i] = Finv;
    }
}

template<int K = 32>
__global__ __launch_bounds__(32, 8)
void k_fe_easy_fin(Fp12* __restrict__ d_f, KaraComp* __restrict__ d_kc,
                   const Fp12* __restrict__ d_P, const Fp2* __restrict__ d_F,
                   int stride, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int tid = chunk * 32 + threadIdx.x;
        if (tid >= stride) break;
        U256 norms[K], pref[K], prod; fp_set_one(prod);
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            Fp2 F = d_F[tid + k * stride];
            U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
            if (u256_is_zero(nm)) fp_set_one(nm);
            norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int k = K - 1; k >= 0; --k) {
            int i = tid + k * stride;
            U256 ni, u0;
            if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
            Fp2 F = d_F[i], Finv;
            fp_mul(Finv.c0, F.c0, ni); fp_mul(u0, F.c1, ni); fp_neg(Finv.c1, u0);
            Fp12 P = d_P[i], t0, t1, f_val;
            fp2_mul_in(t0.c0.c0, P.c0.c0, Finv); fp2_mul_in(t0.c0.c1, P.c0.c1, Finv); fp2_mul_in(t0.c0.c2, P.c0.c2, Finv);
            fp2_mul_in(t0.c1.c0, P.c1.c0, Finv); fp2_mul_in(t0.c1.c1, P.c1.c1, Finv); fp2_mul_in(t0.c1.c2, P.c1.c2, Finv);
            fp12_frob2(t1, t0);
            fp12_mul(f_val, t1, t0);
            d_f[i] = f_val;
            // Fused KaraComp prologue (a^4 * conj(a)) for k_exp_t_p1_v7_coop2 (0 extra global reads!)
            fp12_conj(t0, f_val);
            fp12_sqr_cyc(t1, f_val);
            fp12_sqr_cyc(t1, t1);
            fp12_mul(t1, t1, t0);
            KaraComp kc; kc.g1 = t1.c1.c0; kc.g2 = t1.c0.c1; kc.g4 = t1.c0.c2; kc.g5 = t1.c1.c2;
            d_kc[i] = kc;
        }
    }
}

__global__ __launch_bounds__(32, 8)
void k_exp_t_p1(KaraComp* __restrict__ d_kc, const Fp12* __restrict__ d_in, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        Fp12 a = d_in[i], ainv, r = a;
        fp12_conj(ainv, a);
        fp12_sqr_cyc(r, r);
        fp12_sqr_cyc(r, r);
        fp12_mul(r, r, ainv);
        Fp2 g1 = r.c1.c0, g2 = r.c0.c1, g4 = r.c0.c2, g5 = r.c1.c2;
        #pragma unroll 1
        for (int s = 0; s < 38; ++s) karabina_sqr_step(g1, g2, g4, g5);
        KaraComp kc; kc.g1 = g1; kc.g2 = g2; kc.g4 = g4; kc.g5 = g5;
        d_kc[i] = kc;
    }
}

template<int K = 32>
__global__ __launch_bounds__(32, 8)
void k_exp_t_p2(Fp12* __restrict__ d_out, const KaraComp* __restrict__ d_kc, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        KaraComp kc = d_kc[tid + k * stride];
        Fp2 t0, t1, det;
        fp2_mul_in(t0, kc.g4, kc.g5); fp2_mul_u(t0, t0);
        fp2_mul_in(t1, kc.g1, kc.g2);
        fp2_sub(det, t0, t1); fp2_dbl(det, det);
        U256 u0, u1, nm; fp_sqr(u0, det.c0); fp_sqr(u1, det.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni, u0;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        KaraComp kc = d_kc[i];
        Fp2 rhs1, rhs2, det, inv_d, t0, t1;
        fp2_sqr_in(t0, kc.g1); fp2_sqr_in(t1, kc.g4); fp2_mul_u(t1, t1); fp2_sub(rhs1, t0, t1);
        fp2_sqr_in(t0, kc.g5); fp2_mul_u(t0, t0); fp2_sqr_in(t1, kc.g2); fp2_sub(rhs2, t0, t1);
        fp2_mul_in(t0, kc.g4, kc.g5); fp2_mul_u(t0, t0); fp2_mul_in(t1, kc.g1, kc.g2);
        fp2_sub(det, t0, t1); fp2_dbl(det, det);
        fp_mul(inv_d.c0, det.c0, ni); fp_mul(u0, det.c1, ni); fp_neg(inv_d.c1, u0);
        Fp12 r;
        fp2_mul_in(t0, kc.g5, rhs2); fp2_mul_u(t0, t0); fp2_mul_in(t1, kc.g1, rhs1); fp2_sub(t0, t0, t1);
        fp2_mul_in(r.c0.c0, t0, inv_d);
        fp2_mul_in(t0, kc.g2, rhs2); fp2_mul_in(t1, kc.g4, rhs1); fp2_sub(t0, t0, t1);
        fp2_mul_in(r.c1.c1, t0, inv_d);
        r.c1.c0 = kc.g1; r.c0.c1 = kc.g2; r.c0.c2 = kc.g4; r.c1.c2 = kc.g5;
        d_out[i] = r;
    }
}

__global__ __launch_bounds__(32, 8)
void k_exp_t_p3(Fp12* __restrict__ d_r, const Fp12* __restrict__ d_a, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        Fp12 a = d_a[i], ainv, r = d_r[i];
        fp12_conj(ainv, a);
        fp12_mul(r, r, a);
        #pragma unroll 1
        for (int bit = 22; bit >= 0; --bit) {
            fp12_sqr_cyc(r, r);
            if (bit == 16 || bit == 9 || bit == 3 || bit == 1) fp12_mul(r, r, a);
            else if (bit == 21 || bit == 19 || bit == 11 || bit == 7) fp12_mul(r, r, ainv);
        }
        d_r[i] = r;
    }
}

__device__ __forceinline__ void fe_combine_core(Fp12& res, const Fp12* __restrict__ d_f,
                                                const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2,
                                                const Fp12* __restrict__ d_ft3, int i) {
    Fp12 T0 = d_ft3[i], T1, tmp;
    fp12_frob1(tmp, T0); fp12_mul(T0, T0, tmp); fp12_conj(T0, T0);
    fp12_sqr_cyc(T0, T0);
    {
        Fp12 ft2 = d_ft2[i], ft1 = d_ft1[i];
        fp12_frob1(tmp, ft2); fp12_mul(tmp, ft1, tmp); fp12_conj(tmp, tmp);
        fp12_mul(T0, T0, tmp);
        fp12_conj(tmp, ft2);
        fp12_mul(T0, T0, tmp);
        fp12_mul(T1, T0, tmp);
        fp12_frob1(tmp, ft1); fp12_conj(tmp, tmp);
        fp12_mul(T1, T1, tmp);
        fp12_frob2(tmp, ft2);
        fp12_mul(T0, T0, tmp);
    }
    fp12_sqr_cyc(T1, T1);
    fp12_mul(T1, T1, T0);
    fp12_sqr_cyc(T1, T1);
    {
        Fp12 f = d_f[i];
        fp12_conj(tmp, f);
        fp12_mul(T0, T1, tmp);
        fp12_sqr_cyc(T0, T0);
        Fp12 a, b;
        fp12_frob1(a, f); fp12_frob2(b, f); fp12_mul(tmp, a, b);
        fp12_frob3(a, f); fp12_mul(tmp, tmp, a);
        fp12_mul(T1, T1, tmp);
    }
    fp12_mul(res, T0, T1);
}

__global__ __launch_bounds__(32, 8)
void k_fe_combine(Fp12* __restrict__ out, const Fp12* __restrict__ d_f,
                  const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2,
                  const Fp12* __restrict__ d_ft3, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe_combine_core(out[i], d_f, d_ft1, d_ft2, d_ft3, i);
}

// ============================================================================
// 8. High-Throughput SM9 Full Scheme Kernels (IBS / IBE / KA — v4.0!)
// ============================================================================

// Stage 0 for IBS / IBE / KA KeyGen: GB/T 38635.2 H1(0x01 || ID || hid || ct) + t2 = k * (H1 + k)^{-1} mod N!
// v9.0 100%-Coalesced Strided Layout + 3-fn_mul/item Zero-Montgomery-Conversion Batch Inverse!
template<int K = 16>
__global__ __launch_bounds__(64, 8)
void k_sm9_keygen_scalars(U256* __restrict__ t2_out, const uint8_t* __restrict__ ids,
                          int id_len, int id_stride, uint8_t hid, U256 k_norm, int n) {
    int stride = (n + K - 1) / K;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 one = {{1u,0,0,0,0,0,0,0}};
    U256 t1_a[K], pref[K], prod;
    int cnt = 0;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int i = tid + k * stride;
        if (i >= n) break;
        U256 h1, t1;
        const uint8_t* ptr = ids + (size_t)i * id_stride;
        if (id_len == 32 && (((uintptr_t)ptr & 3u) == 0u))
            sm9_h1_32(h1, reinterpret_cast<const uint32_t*>(ptr), hid);
        else
            sm9_h1_generic(h1, ptr, id_len, hid);
        fn_add(t1, h1, k_norm);
        t1_a[k] = t1;
        if (k == 0) prod = t1; else fn_mul(prod, prod, t1);
        pref[k] = prod;
        cnt = k + 1;
    }
    if (cnt == 0) return;
    // prod = (prod t1_k) * R^{-(cnt-1)} => fn_inv(prod) = prod^{-1} * R^2 = (prod t1_k)^{-1} * R^{cnt+1}
    // Multiply ONCE by k_norm (*R^{-1}) and ONCE by 1 (*R^{-1}) => inv = k * (prod t1_k)^{-1} * R^{cnt-1}!
    U256 inv; fn_inv(inv, prod);
    fn_mul(inv, inv, k_norm);
    fn_mul(inv, inv, one);
    #pragma unroll 1
    for (int k = cnt - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 t2;
        if (k > 0) {
            fn_mul(t2, inv, pref[k - 1]);
            fn_mul(inv, inv, t1_a[k]);
        } else {
            t2 = inv;
        }
        const uint4* s4 = reinterpret_cast<const uint4*>(&t2);
        uint4* d4 = reinterpret_cast<uint4*>(&t2_out[i]);
        __stcs(d4 + 0, s4[0]);
        __stcs(d4 + 1, s4[1]);
    }
}

// Helper: compute (H1(ID, hid) + k) mod N for generating public verification/encryption points [H1 + k]P
__global__ void k_sm9_h1_plus_k(U256* __restrict__ out, const uint8_t* __restrict__ ids,
                                int id_len, int id_stride, uint8_t hid, U256 k_norm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 h1, s;
    const uint8_t* ptr = ids + (size_t)i * id_stride;
    if (id_len == 32 && (((uintptr_t)ptr & 3u) == 0u))
        sm9_h1_32(h1, reinterpret_cast<const uint32_t*>(ptr), hid);
    else
        sm9_h1_generic(h1, ptr, id_len, hid);
    fn_add(s, h1, k_norm);
    out[i] = s;
}

// Compute real SM9-KA ephemeral G1 scalar: out[i] = r[i] * (H1(peer_ID[i], hid) + ke) mod N
// so [out[i]]P1 = [r[i]]Q_peer = R_self (distinct bilateral exchange points RA, RB!)
__global__ void k_sm9_ka_ephemeral_mul(U256* __restrict__ out, const U256* __restrict__ r_in,
                                       const uint8_t* __restrict__ peer_ids, int id_len, int id_stride,
                                       uint8_t hid, U256 ke_norm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 h1, s, r2n, s_m, res;
    const uint8_t* ptr = peer_ids + (size_t)i * id_stride;
    if (id_len == 32 && (((uintptr_t)ptr & 3u) == 0u))
        sm9_h1_32(h1, reinterpret_cast<const uint32_t*>(ptr), hid);
    else
        sm9_h1_generic(h1, ptr, id_len, hid);
    fn_add(s, h1, ke_norm);
    u256_load_const(r2n, DC_N_R2);
    fn_mul(s_m, s, r2n);        // s * R mod N
    fn_mul(res, r_in[i], s_m);  // r * s mod N (normal domain)
    out[i] = res;
}

// GB/T 38635.2 SM9-IBS Sign: Fused full Torus decompression (1 fp_from_mont trick!) + Pure-Register H2(0x02 || M || w_384B, N) + l = r - h mod N!
template<int K = 16, bool FAST32 = true>
__global__ __launch_bounds__(64, 8)
void k_sm9_ibs_sign_full_fin(U256* __restrict__ h_out, U256* __restrict__ l_out,
                             const uint8_t* __restrict__ msgs, int msg_len, int msg_stride,
                             const U256* __restrict__ rs,
                             const Fp6* __restrict__ d_P0, const Fp6* __restrict__ d_P1,
                             const Fp2* __restrict__ d_F, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 F = d_F[tid + k * stride];
        U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        fp_from_mont(ni, ni);
        Fp2 F = d_F[i], invF;
        U256 t1;
        fp_mul(invF.c0, F.c0, ni);
        fp_mul(t1, F.c1, ni); fp_neg(invF.c1, t1);

        const uint8_t* mptr = msgs + (size_t)i * msg_stride;
        U256 h, l;
        if constexpr (FAST32) {
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mptr);
            U256 m;
            #pragma unroll
            for (int j = 0; j < 8; ++j) m.v[7 - j] = __byte_perm(m32[j], 0u, 0x0123u);
            uint32_t carry = 0x02u;
            Fp2 wa, wb;
            fp2_mul_in(wa, d_P1[i].c2, invF); sm3_compress_u256_pair_shifted1_reg(V, carry, m, wa.c1);
            fp2_mul_in(wb, d_P0[i].c1, invF); sm3_compress_u256_pair_shifted1_reg(V, carry, wa.c0, wb.c1);
            fp2_mul_in(wa, d_P0[i].c2, invF); sm3_compress_u256_pair_shifted1_reg(V, carry, wb.c0, wa.c1);
            fp2_mul_in(wb, d_P1[i].c0, invF); sm3_compress_u256_pair_shifted1_reg(V, carry, wa.c0, wb.c1);
            fp2_mul_in(wa, d_P1[i].c1, invF); sm3_compress_u256_pair_shifted1_reg(V, carry, wb.c0, wa.c1);
            fp2_mul_in(wb, d_P0[i].c0, invF); sm3_compress_u256_pair_shifted1_reg(V, carry, wa.c0, wb.c1);
            sm9_h2_32_finish_reg(h, V, carry, wb.c0);
        } else {
            Sm3StreamDev st;
            st.init();
            st.update_byte(0x02u);
            st.update(mptr, msg_len);
            Fp2 w;
            fp2_mul_in(w, d_P1[i].c2, invF); st.update_fp2_be(w);
            fp2_mul_in(w, d_P0[i].c1, invF); st.update_fp2_be(w);
            fp2_mul_in(w, d_P0[i].c2, invF); st.update_fp2_be(w);
            fp2_mul_in(w, d_P1[i].c0, invF); st.update_fp2_be(w);
            fp2_mul_in(w, d_P1[i].c1, invF); st.update_fp2_be(w);
            fp2_mul_in(w, d_P0[i].c0, invF); st.update_fp2_be(w);
            st.finish_h_scalar(h);
        }
        fn_sub(l, rs[i], h);
        h_out[i] = h; l_out[i] = l;
    }
}

// 100%-coalesced warp-SMEM post-H2 kernel for SM9-IBS Verify (0-stack FAST32 + W_NORM skips 12 fp_from_monts!)
template<bool FAST32 = true, bool W_NORM = false>
__global__ __launch_bounds__(64, 4)
void k_sm9_ibs_verify_h2_post(uint8_t* __restrict__ ok_out,
                              const uint8_t* __restrict__ msgs, int msg_len, int msg_stride,
                              const U256* __restrict__ hs, const Fp12* __restrict__ d_w, int n) {
    __shared__ uint4 s_w[2][32 * 24]; // 24 KB/block -> 100%-coalesced __ldcs 384B Fp12 reads!
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_base = (blockIdx.x * 2 + warp_id) * 32;
    int cnt = n - warp_base;
    if (cnt <= 0) return;
    if (cnt > 32) cnt = 32;
    const uint4* g4 = reinterpret_cast<const uint4*>(d_w + warp_base);
    uint4* s4 = s_w[warp_id];
    int total_q = cnt * 24;
    #pragma unroll 4
    for (int q = lane; q < total_q; q += 32) s4[q] = __ldcs(g4 + q);
    __syncwarp();

    int i = warp_base + lane;
    if (i >= n) return;
    U256 h = hs[i], Nv, h2;
    u256_load_const(Nv, DC_N);
    bool h_lt_n = false;
    for (int k = 7; k >= 0; --k) {
        if (h.v[k] != Nv.v[k]) { h_lt_n = (h.v[k] < Nv.v[k]); break; }
    }
    if (u256_is_zero(h) || !h_lt_n) { ok_out[i] = 0u; return; }
    const uint8_t* mptr = msgs + (size_t)i * msg_stride;
    const Fp12& w = reinterpret_cast<const Fp12*>(s4)[lane];
    if constexpr (FAST32) {
        if constexpr (W_NORM) {
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mptr);
            U256 m;
            #pragma unroll
            for (int j = 0; j < 8; ++j) m.v[7 - j] = __byte_perm(m32[j], 0u, 0x0123u);
            uint32_t carry = 0x02u;
            sm3_compress_u256_pair_shifted1_reg(V, carry, m,         w.c1.c2.c1);
            sm3_compress_u256_pair_shifted1_reg(V, carry, w.c1.c2.c0, w.c0.c1.c1);
            sm3_compress_u256_pair_shifted1_reg(V, carry, w.c0.c1.c0, w.c0.c2.c1);
            sm3_compress_u256_pair_shifted1_reg(V, carry, w.c0.c2.c0, w.c1.c0.c1);
            sm3_compress_u256_pair_shifted1_reg(V, carry, w.c1.c0.c0, w.c1.c1.c1);
            sm3_compress_u256_pair_shifted1_reg(V, carry, w.c1.c1.c0, w.c0.c0.c1);
            sm9_h2_32_finish_reg(h2, V, carry, w.c0.c0.c0);
        } else {
            sm9_h2_32_mont_reg(h2, reinterpret_cast<const uint32_t*>(mptr), w);
        }
    } else {
        sm9_h2_full(h2, mptr, msg_len, w);
    }
    uint32_t diff = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) diff |= (h2.v[k] ^ h.v[k]);
    ok_out[i] = (diff == 0u) ? 1u : 0u;
}

// 100%-coalesced warp-SMEM post-KDF kernel for SM9-IBE KEM Decap (0-stack FAST32 + W_NORM skips 12 fp_from_monts!)
template<bool FAST32 = true, bool W_NORM = false>
__global__ __launch_bounds__(64, 4)
void k_sm9_ibe_decap_kdf_post(uint8_t* __restrict__ K_out, int klen,
                              const G1Affine* __restrict__ Cs,
                              const uint8_t* __restrict__ ids, int id_len, int id_stride,
                              const Fp12* __restrict__ d_w, int n) {
    __shared__ uint4 s_w[2][32 * 24];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_base = (blockIdx.x * 2 + warp_id) * 32;
    int cnt = n - warp_base;
    if (cnt <= 0) return;
    if (cnt > 32) cnt = 32;
    const uint4* g4 = reinterpret_cast<const uint4*>(d_w + warp_base);
    uint4* s4 = s_w[warp_id];
    int total_q = cnt * 24;
    #pragma unroll 4
    for (int q = lane; q < total_q; q += 32) s4[q] = __ldcs(g4 + q);
    __syncwarp();

    int i = warp_base + lane;
    if (i >= n) return;
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    {
        G1Affine C = ldg_g1(&Cs[i]);
        U256 cx, cy; fp_from_mont(cx, C.x); fp_from_mont(cy, C.y);
        sm3_compress_u256_pair_reg(V, cx, cy);
    }
    const Fp12& w = reinterpret_cast<const Fp12*>(s4)[lane];
    if constexpr (W_NORM) {
        sm3_compress_u256_pair_reg(V, w.c1.c2.c1, w.c1.c2.c0);
        sm3_compress_u256_pair_reg(V, w.c0.c1.c1, w.c0.c1.c0);
        sm3_compress_u256_pair_reg(V, w.c0.c2.c1, w.c0.c2.c0);
        sm3_compress_u256_pair_reg(V, w.c1.c0.c1, w.c1.c0.c0);
        sm3_compress_u256_pair_reg(V, w.c1.c1.c1, w.c1.c1.c0);
        sm3_compress_u256_pair_reg(V, w.c0.c0.c1, w.c0.c0.c0);
    } else {
        auto feed_fp2 = [&](const Fp2& a_m) {
            U256 a1, a0; fp_from_mont(a1, a_m.c1); fp_from_mont(a0, a_m.c0);
            sm3_compress_u256_pair_reg(V, a1, a0);
        };
        feed_fp2(w.c1.c2); feed_fp2(w.c0.c1); feed_fp2(w.c0.c2);
        feed_fp2(w.c1.c0); feed_fp2(w.c1.c1); feed_fp2(w.c0.c0);
    }
    const uint8_t* id_ptr = ids + (size_t)i * id_stride;
    uint8_t* dst = K_out + (size_t)i * klen;
    if constexpr (FAST32) {
        sm9_kem_kdf32_tail_reg(dst, V, reinterpret_cast<const uint32_t*>(id_ptr));
    } else {
        Sm3StreamDev st;
        #pragma unroll
        for (int j = 0; j < 8; ++j) st.V[j] = V[j];
        st.pos = 0; st.total = 448ULL;
        st.update(id_ptr, id_len);
        st.finish_kdf(dst, klen);
    }
}

// Fused Torus-fin + SM3 prefix state V_mid = SM3(ID_A[32] || ID_B[32] || R_A[64] || R_B[64] || g1[384])!
// Zero Fp12 DRAM write (32B V_mid instead of 384B g1 = 12x smaller!) + 1-fp_from_mont trick!
template<int K = 16>
__global__ __launch_bounds__(64, 6)
void k_sm9_ka_g1_mid_fin(U256* __restrict__ d_Vmid,
                         const G1Affine* __restrict__ d_RA, const G1Affine* __restrict__ d_RB,
                         const uint8_t* __restrict__ idA, int idA_stride,
                         const uint8_t* __restrict__ idB, int idB_stride,
                         const Fp6* __restrict__ d_P0, const Fp6* __restrict__ d_P1,
                         const Fp2* __restrict__ d_F, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 F = d_F[tid + k * stride];
        U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        fp_from_mont(ni, ni); // 1-fp_from_mont trick: produces canonical normal-domain g1!
        Fp2 F = d_F[i], invF;
        U256 t1;
        fp_mul(invF.c0, F.c0, ni);
        fp_mul(t1, F.c1, ni); fp_neg(invF.c1, t1);

        uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                         0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
        {
            const uint32_t* a32 = reinterpret_cast<const uint32_t*>(idA + (size_t)i * idA_stride);
            const uint32_t* b32 = reinterpret_cast<const uint32_t*>(idB + (size_t)i * idB_stride);
            uint32_t W[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                W[j]     = __byte_perm(a32[j], 0u, 0x0123u);
                W[8 + j] = __byte_perm(b32[j], 0u, 0x0123u);
            }
            sm3_compress_reg_sm9(V, W);
        }
        {
            G1Affine RA = ldg_g1(&d_RA[i]);
            U256 rx, ry; fp_from_mont(rx, RA.x); fp_from_mont(ry, RA.y);
            sm3_compress_u256_pair_reg(V, rx, ry);
            G1Affine RB = ldg_g1(&d_RB[i]);
            fp_from_mont(rx, RB.x); fp_from_mont(ry, RB.y);
            sm3_compress_u256_pair_reg(V, rx, ry);
        }
        auto feed_w = [&](const Fp2& p_val) {
            Fp2 w; fp2_mul_in(w, p_val, invF);
            sm3_compress_u256_pair_reg(V, w.c1, w.c0);
        };
        feed_w(d_P1[i].c2); feed_w(d_P0[i].c1); feed_w(d_P0[i].c2);
        feed_w(d_P1[i].c0); feed_w(d_P1[i].c1); feed_w(d_P0[i].c0);
        U256 vo;
        #pragma unroll
        for (int j = 0; j < 8; ++j) vo.v[j] = V[j];
        d_Vmid[i] = vo;
    }
}

// 100%-coalesced warp-SMEM finalizer for SM9-KA SKeyGen starting from V_mid! (G3_NORM skips 12 fp_from_monts!)
template<bool G3_NORM = true>
__global__ __launch_bounds__(64, 4)
void k_sm9_ka_kdf_post_mid(uint8_t* __restrict__ SK_out,
                           const U256* __restrict__ d_Vmid,
                           const Fp12* __restrict__ d_g2,
                           const Fp12* __restrict__ d_g3, int n) {
    __shared__ uint4 s_w[2][32 * 24];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_base = (blockIdx.x * 2 + warp_id) * 32;
    int cnt = n - warp_base;
    if (cnt <= 0) return;
    if (cnt > 32) cnt = 32;
    uint4* s4 = s_w[warp_id];
    int total_q = cnt * 24;
    int i = warp_base + lane;

    uint32_t V[8];
    if (i < n) {
        U256 vm = d_Vmid[i];
        #pragma unroll
        for (int j = 0; j < 8; ++j) V[j] = vm.v[j];
    }
    auto feed_fp12_smem = [&](const Fp12* d_src, bool is_norm) {
        const uint4* g4 = reinterpret_cast<const uint4*>(d_src + warp_base);
        #pragma unroll 4
        for (int q = lane; q < total_q; q += 32) s4[q] = __ldcs(g4 + q);
        __syncwarp();
        if (i < n) {
            const Fp12& w = reinterpret_cast<const Fp12*>(s4)[lane];
            if (is_norm) {
                sm3_compress_u256_pair_reg(V, w.c1.c2.c1, w.c1.c2.c0);
                sm3_compress_u256_pair_reg(V, w.c0.c1.c1, w.c0.c1.c0);
                sm3_compress_u256_pair_reg(V, w.c0.c2.c1, w.c0.c2.c0);
                sm3_compress_u256_pair_reg(V, w.c1.c0.c1, w.c1.c0.c0);
                sm3_compress_u256_pair_reg(V, w.c1.c1.c1, w.c1.c1.c0);
                sm3_compress_u256_pair_reg(V, w.c0.c0.c1, w.c0.c0.c0);
            } else {
                auto f2 = [&](const Fp2& a_m) {
                    U256 a1, a0; fp_from_mont(a1, a_m.c1); fp_from_mont(a0, a_m.c0);
                    sm3_compress_u256_pair_reg(V, a1, a0);
                };
                f2(w.c1.c2); f2(w.c0.c1); f2(w.c0.c2);
                f2(w.c1.c0); f2(w.c1.c1); f2(w.c0.c0);
            }
        }
        __syncwarp();
    };
    feed_fp12_smem(d_g2, false);
    feed_fp12_smem(d_g3, G3_NORM);
    if (i < n) {
        uint32_t W[16] = {1u, 0x80000000u, 0,0,0,0,0,0, 0,0,0,0,0,0, 0u, 1348u * 8u};
        sm3_compress_reg_sm9(V, W);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(SK_out + (size_t)i * 32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) d32[j] = __byte_perm(V[j], 0u, 0x0123u);
    }
}

// Responder-B post-benchmark bilateral verification kernels (GB/T 38635.2):
// Responder computes g1' = e(R_A, de_B) [pairing], g2' = g_e^{r_B} [Torus], g3' = (g1')^{r_B} [GT exp],
// and derives SK_B = KDF(ID_A || ID_B || R_A || R_B || g1' || g2' || g3', 32) to cross-check SK_A == SK_B!
__global__ void k_sm9_ka_resp_v1_mid(U256* __restrict__ d_Vmid,
                                     const G1Affine* __restrict__ d_RA, const G1Affine* __restrict__ d_RB,
                                     const uint8_t* __restrict__ idA, const uint8_t* __restrict__ idB,
                                     const Fp12* __restrict__ d_g1_mont, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    {
        const uint32_t* a32 = reinterpret_cast<const uint32_t*>(idA + (size_t)i * 32);
        const uint32_t* b32 = reinterpret_cast<const uint32_t*>(idB + (size_t)i * 32);
        uint32_t W[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            W[j]     = __byte_perm(a32[j], 0u, 0x0123u);
            W[8 + j] = __byte_perm(b32[j], 0u, 0x0123u);
        }
        sm3_compress_reg_sm9(V, W);
    }
    {
        G1Affine RA = ldg_g1(&d_RA[i]);
        U256 rx, ry; fp_from_mont(rx, RA.x); fp_from_mont(ry, RA.y);
        sm3_compress_u256_pair_reg(V, rx, ry);
        G1Affine RB = ldg_g1(&d_RB[i]);
        fp_from_mont(rx, RB.x); fp_from_mont(ry, RB.y);
        sm3_compress_u256_pair_reg(V, rx, ry);
    }
    const Fp12 w = d_g1_mont[i];
    auto f2 = [&](const Fp2& a_m) {
        U256 a1, a0; fp_from_mont(a1, a_m.c1); fp_from_mont(a0, a_m.c0);
        sm3_compress_u256_pair_reg(V, a1, a0);
    };
    f2(w.c1.c2); f2(w.c0.c1); f2(w.c0.c2);
    f2(w.c1.c0); f2(w.c1.c1); f2(w.c0.c0);
    U256 vo;
    #pragma unroll
    for (int j = 0; j < 8; ++j) vo.v[j] = V[j];
    d_Vmid[i] = vo;
}

template<int K = 16>
__global__ __launch_bounds__(64, 8)
void k_sm9_ka_resp_g2_torus_mid(U256* __restrict__ d_Vmid,
                                const Fp6* __restrict__ d_P0, const Fp6* __restrict__ d_P1,
                                const Fp2* __restrict__ d_F, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        Fp2 F = d_F[tid + k * stride];
        U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        fp_from_mont(ni, ni);
        Fp2 F = d_F[i], invF;
        U256 t1;
        fp_mul(invF.c0, F.c0, ni);
        fp_mul(t1, F.c1, ni); fp_neg(invF.c1, t1);
        U256 vm = d_Vmid[i];
        uint32_t V[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) V[j] = vm.v[j];
        auto feed_w = [&](const Fp2& p_val) {
            Fp2 w; fp2_mul_in(w, p_val, invF);
            sm3_compress_u256_pair_reg(V, w.c1, w.c0);
        };
        feed_w(d_P1[i].c2); feed_w(d_P0[i].c1); feed_w(d_P0[i].c2);
        feed_w(d_P1[i].c0); feed_w(d_P1[i].c1); feed_w(d_P0[i].c0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) vm.v[j] = V[j];
        d_Vmid[i] = vm;
    }
}

__global__ void k_sm9_ka_resp_g3_post(uint8_t* __restrict__ SK_out,
                                      const U256* __restrict__ d_Vmid,
                                      const Fp12* __restrict__ d_g3_norm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 vm = d_Vmid[i];
    uint32_t V[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) V[j] = vm.v[j];
    const Fp12 w = d_g3_norm[i];
    sm3_compress_u256_pair_reg(V, w.c1.c2.c1, w.c1.c2.c0);
    sm3_compress_u256_pair_reg(V, w.c0.c1.c1, w.c0.c1.c0);
    sm3_compress_u256_pair_reg(V, w.c0.c2.c1, w.c0.c2.c0);
    sm3_compress_u256_pair_reg(V, w.c1.c0.c1, w.c1.c0.c0);
    sm3_compress_u256_pair_reg(V, w.c1.c1.c1, w.c1.c1.c0);
    sm3_compress_u256_pair_reg(V, w.c0.c0.c1, w.c0.c0.c0);
    uint32_t W[16] = {1u, 0x80000000u, 0,0,0,0,0,0, 0,0,0,0,0,0, 0u, 1348u * 8u};
    sm3_compress_reg_sm9(V, W);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(SK_out + (size_t)i * 32);
    #pragma unroll
    for (int j = 0; j < 8; ++j) d32[j] = __byte_perm(V[j], 0u, 0x0123u);
}

// 100%-warp-active post-KDF kernel for SM9-KA SKeyGen (0-stack FAST32 + G1_NORM skips 12 fp_from_monts!)
template<bool FAST32 = true, bool G1_NORM = false>
__global__ __launch_bounds__(128, 6)
void k_sm9_ka_kdf_post(uint8_t* __restrict__ SK_out, int klen,
                       const Fp12* __restrict__ d_g1, const Fp12* __restrict__ d_g2,
                       const Fp12* __restrict__ d_g3,
                       const G1Affine* __restrict__ d_RA, const G1Affine* __restrict__ d_RB,
                       const uint8_t* __restrict__ idA, int idA_len, int idA_stride,
                       const uint8_t* __restrict__ idB, int idB_len, int idB_stride, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* pA = idA + (size_t)i * idA_stride;
    const uint8_t* pB = idB + (size_t)i * idB_stride;
    uint8_t* dst = SK_out + (size_t)i * klen;
    if constexpr (FAST32) {
        uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                         0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
        {
            const uint32_t* a32 = reinterpret_cast<const uint32_t*>(pA);
            const uint32_t* b32 = reinterpret_cast<const uint32_t*>(pB);
            uint32_t W[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                W[j]     = __byte_perm(a32[j], 0u, 0x0123u);
                W[8 + j] = __byte_perm(b32[j], 0u, 0x0123u);
            }
            sm3_compress_reg_sm9(V, W);
        }
        auto feed_g1 = [&](const G1Affine& P) {
            U256 px, py; fp_from_mont(px, P.x); fp_from_mont(py, P.y);
            sm3_compress_u256_pair_reg(V, px, py);
        };
        auto feed_fp12_mont = [&](const Fp12& w) {
            auto f2 = [&](const Fp2& a_m) {
                U256 a1, a0; fp_from_mont(a1, a_m.c1); fp_from_mont(a0, a_m.c0);
                sm3_compress_u256_pair_reg(V, a1, a0);
            };
            f2(w.c1.c2); f2(w.c0.c1); f2(w.c0.c2); f2(w.c1.c0); f2(w.c1.c1); f2(w.c0.c0);
        };
        auto feed_fp12_norm = [&](const Fp12& w) {
            sm3_compress_u256_pair_reg(V, w.c1.c2.c1, w.c1.c2.c0);
            sm3_compress_u256_pair_reg(V, w.c0.c1.c1, w.c0.c1.c0);
            sm3_compress_u256_pair_reg(V, w.c0.c2.c1, w.c0.c2.c0);
            sm3_compress_u256_pair_reg(V, w.c1.c0.c1, w.c1.c0.c0);
            sm3_compress_u256_pair_reg(V, w.c1.c1.c1, w.c1.c1.c0);
            sm3_compress_u256_pair_reg(V, w.c0.c0.c1, w.c0.c0.c0);
        };
        feed_g1(ldg_g1(&d_RA[i]));
        feed_g1(ldg_g1(&d_RB[i]));
        if constexpr (G1_NORM) feed_fp12_norm(d_g1[i]); else feed_fp12_mont(d_g1[i]);
        feed_fp12_mont(d_g2[i]);
        feed_fp12_mont(d_g3[i]);
        uint32_t W[16] = {1u, 0x80000000u, 0,0,0,0,0,0, 0,0,0,0,0,0, 0u, 1348u * 8u};
        sm3_compress_reg_sm9(V, W);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
        #pragma unroll
        for (int j = 0; j < 8; ++j) d32[j] = __byte_perm(V[j], 0u, 0x0123u);
    } else {
        Sm3StreamDev st;
        st.init();
        st.update(pA, idA_len);
        st.update(pB, idB_len);
        G1Affine RA = ldg_g1(&d_RA[i]), RB = ldg_g1(&d_RB[i]);
        st.update_u256_mont_be(RA.x); st.update_u256_mont_be(RA.y);
        st.update_u256_mont_be(RB.x); st.update_u256_mont_be(RB.y);
        if constexpr (G1_NORM) {
            const Fp12& w = d_g1[i];
            st.update_fp2_be(w.c1.c2); st.update_fp2_be(w.c0.c1); st.update_fp2_be(w.c0.c2);
            st.update_fp2_be(w.c1.c0); st.update_fp2_be(w.c1.c1); st.update_fp2_be(w.c0.c0);
        } else {
            st.update_fp12_mont_be(d_g1[i]);
        }
        st.update_fp12_mont_be(d_g2[i]);
        st.update_fp12_mont_be(d_g3[i]);
        st.finish_kdf(dst, klen);
    }
}

// ============================================================================
// Pipeline Helpers (Shared by Verification & Benchmark — 100% Unified!)
// ============================================================================
struct PairingScratch {
    int*  d_cnt;
    Fp12* d_f;
    Fp12* d_P12;
    Fp12* d_a7;
    Fp12* d_ft1;
    Fp12* d_ft2;
    Fp12* d_ft3;
    Fp2*  d_F;
    KaraComp* d_kc;
};

static PairingScratch make_pairing_scratch(uint8_t* pool, int tile_n) {
    PairingScratch S{};
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = pool + off;
        off += (bytes + 255ULL) & ~255ULL;
        return p;
    };
    S.d_cnt = reinterpret_cast<int*>(alloc(256));
    S.d_f   = reinterpret_cast<Fp12*>(alloc((size_t)tile_n * sizeof(Fp12)));
    S.d_P12 = reinterpret_cast<Fp12*>(alloc((size_t)tile_n * sizeof(Fp12)));
    S.d_a7  = reinterpret_cast<Fp12*>(alloc((size_t)tile_n * sizeof(Fp12)));
    S.d_ft1 = reinterpret_cast<Fp12*>(alloc((size_t)tile_n * sizeof(Fp12)));
    S.d_ft2 = reinterpret_cast<Fp12*>(alloc((size_t)tile_n * sizeof(Fp12)));
    S.d_ft3 = reinterpret_cast<Fp12*>(alloc((size_t)tile_n * sizeof(Fp12)));
    S.d_F   = reinterpret_cast<Fp2*>(alloc((size_t)tile_n * sizeof(Fp2)));
    S.d_kc  = reinterpret_cast<KaraComp*>(alloc((size_t)tile_n * sizeof(KaraComp)));
    return S;
}

static int get_sm9_num_sms() {
    static int s_sms = 0;
    if (s_sms <= 0) s_sms = query_gpu_hw_info(0).num_sms;
    return s_sms;
}

static void run_pairing_stages_0_to_ft3(const PairingScratch& S, const G1Affine* P, const G2Affine* Q, int n) {
    static bool s_carveout_set = false;
    if (!s_carveout_set) {
        cudaFuncSetAttribute(k_sm9_miller_v6, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_carveout_set = true;
    }
    int sms = get_sm9_num_sms();
    int s16 = n / 16;
    const int P_GRID4  = sms * 4;
    const int P_GRID8  = sms * 8;
    const int P_GRID16 = sms * 16;
    cudaMemsetAsync(S.d_cnt, 0, 16 * sizeof(int));
    k_sm9_miller_v6<<<P_GRID4, 64>>>(S.d_f, P, Q, n, S.d_cnt + 0);
    k_fe_easy_prep_coop3<<<P_GRID8, 32>>>(S.d_P12, S.d_F, S.d_f, n, S.d_cnt + 1);
    k_fe_easy_inv<16><<<(n / 16) / 32, 32>>>(S.d_F, n / 16);
    k_fe_easy_fin_coop3<<<P_GRID8, 32>>>(S.d_f, S.d_P12, S.d_a7, S.d_kc, S.d_F, n, S.d_cnt + 2);
    k_exp_t_p1_v7_coop2<<<P_GRID16, 32>>>(S.d_kc, n, S.d_cnt + 3);
    k_exp_t_p2<16><<<s16 / 32, 32>>>(S.d_ft1, S.d_kc, s16);
    k_exp_t_p3_coop3<true><<<P_GRID8, 32>>>(S.d_ft1, S.d_P12, S.d_a7, S.d_kc, n, S.d_cnt + 4);
    k_exp_t_p1_v7_coop2<<<P_GRID16, 32>>>(S.d_kc, n, S.d_cnt + 5);
    k_exp_t_p2<16><<<s16 / 32, 32>>>(S.d_ft2, S.d_kc, s16);
    k_exp_t_p3_coop3<true><<<P_GRID8, 32>>>(S.d_ft2, S.d_P12, S.d_a7, S.d_kc, n, S.d_cnt + 6);
    k_exp_t_p1_v7_coop2<<<P_GRID16, 32>>>(S.d_kc, n, S.d_cnt + 7);
    k_exp_t_p2<16><<<s16 / 32, 32>>>(S.d_ft3, S.d_kc, s16);
    k_exp_t_p3_coop3<false><<<P_GRID8, 32>>>(S.d_ft3, S.d_P12, S.d_a7, nullptr, n, S.d_cnt + 8);
}

static void run_pairing_v4_pipeline(Fp12* d_out, const G1Affine* d_P, const G2Affine* d_Q,
                                    uint8_t* scratch, int n, int tile_n) {
    PairingScratch S = make_pairing_scratch(scratch, tile_n);
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        run_pairing_stages_0_to_ft3(S, d_P + off, d_Q + off, cur);
        k_fe_combine_coop3<<<(cur + 9) / 10, 32>>>(d_out + off, S.d_f, S.d_ft1, S.d_ft2, S.d_ft3, cur);
    }
}

static void run_g1_fixed_pipeline(G1Affine* d_out, const U256* d_ks, const G1Affine* d_p1_tbl,
                                  uint8_t* scratch, int n, bool use_w22) {
    // v9.0 L2-Hot Tiled SoA XYZZ (18 MiB scratch << 32 MiB L2 + stcs s2!)
    int sms = get_sm9_num_sms();
    int tile_n = std::min(n, sms * 4096); // 147,456 on 36 SMs = 18.0 MiB L2-hot!
    if (tile_n < 512) tile_n = n;
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        G1Affine* d_xy  = reinterpret_cast<G1Affine*>(scratch);
        U256*     d_ZZ  = reinterpret_cast<U256*>(d_xy + cur);
        U256*     d_ZZZ = d_ZZ + cur;
        if (use_w22) {
            k_sm9_g1_w22_s1<<<cur / 64, 64>>>(d_xy, d_ZZ, d_ZZZ, d_ks + off, d_p1_tbl, cur);
        } else {
            k_sm9_g1_w26_s1<<<cur / 64, 64>>>(d_xy, d_ZZ, d_ZZZ, d_ks + off, d_p1_tbl, cur);
        }
        k_sm9_g1_xyzz_s2<16, 32, 16><<<(cur / 16) / 32, 32>>>(d_out + off, d_xy, d_ZZ, d_ZZZ, cur / 16);
    }
}

static void run_g2_w22_pipeline(G2Affine* d_out, const U256* d_ks, const G2Affine* d_p2_tbl,
                                uint8_t* scratch, int n, bool use_w26j = false) {
    // v9.0 Full-grid Babai Pack + OCC=12 w26j (64x6) + K=32 Divsteps!
    G2Affine* d_xy  = reinterpret_cast<G2Affine*>(scratch);
    Fp2*      d_ZZ  = reinterpret_cast<Fp2*>(d_xy + n);
    Fp2*      d_ZZZ = d_ZZ + n;
    if (use_w26j) {
        int32_t* d_s10 = reinterpret_cast<int32_t*>(d_out);
        k_g2_pack_s10<<<(n + 255) / 256, 256>>>(d_s10, d_ks, n);
        k_sm9_g2_w26j_s1<<<n / 64, 64>>>(d_xy, d_ZZ, d_ZZZ, d_s10, d_p2_tbl, n);
    } else {
        k_sm9_g2_w22_s1<<<n / 64, 64>>>(d_xy, d_ZZ, d_ZZZ, d_ks, d_p2_tbl, n);
    }
    k_sm9_g2_xyzz_s2<32, 64, 6><<<(n / 32) / 64, 64>>>(d_out, d_xy, d_ZZ, d_ZZZ, n / 32);
}

static void run_g1_pm_v8_to_jac(G1Affine* d_xy, U256* d_z, G1Affine* d_t16,
                                const G1Affine* d_Ps, const U256* d_ks, int n, int tile_n) {
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        if ((cur % (4 * 64)) == 0) {
            k_g1_pm_pre_w5_v8<4><<<(cur / 4) / 64, 64>>>(d_t16, d_Ps + off, cur, cur / 4);
        } else {
            k_g1_pm_pre_w5_v8<2><<<(cur / 2) / 64, 64>>>(d_t16, d_Ps + off, cur, cur / 2);
        }
        k_g1_pm_loop_w5_v8<<<cur / 64, 64>>>(d_xy + off, d_z + off, d_t16, d_ks + off, cur);
    }
}

static void run_g1_pm_v5_pipeline(G1Affine* d_out, const G1Affine* d_Ps, const U256* d_ks,
                                  uint8_t* scratch, int n) {
    int sms    = get_sm9_num_sms();
    int tile_n = std::min(n, sms * 64 * 96); // 221,184 on 36 SMs (3 full waves on pre<4>!)
    G1Affine* d_xy  = reinterpret_cast<G1Affine*>(scratch);
    U256*     d_z   = reinterpret_cast<U256*>(d_xy + n);
    G1Affine* d_t16 = reinterpret_cast<G1Affine*>(d_z + n);
    run_g1_pm_v8_to_jac(d_xy, d_z, d_t16, d_Ps, d_ks, n, tile_n);
    k_g1_jac_to_aff_v5<32><<<(n / 32) / 64, 64>>>(d_out, d_xy, d_z, n / 32);
}

static void run_g2_pm_v4_pipeline(G2Affine* d_out, const G2Affine* d_Qs, const U256* d_ks,
                                  uint8_t* scratch, int n, int tile_n) {
    int sms = get_sm9_num_sms();
    int*      d_cnt    = reinterpret_cast<int*>(scratch);
    G2Affine* d_xy_all = reinterpret_cast<G2Affine*>(scratch + 256);
    Fp2*      d_z_all  = reinterpret_cast<Fp2*>(d_xy_all + n);
    G2Affine* d_t15    = reinterpret_cast<G2Affine*>(d_z_all + n);
    Fp2*      d_z11    = reinterpret_cast<Fp2*>(d_t15 + (size_t)15 * tile_n);
    uint64_t* d_kabs   = reinterpret_cast<uint64_t*>(d_z11 + (size_t)11 * tile_n);
    const int P_GRID8  = sms * 8;
    const int P_GRID12 = sms * 12;
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        cudaMemsetAsync(d_cnt, 0, 4 * sizeof(int));
        k_g2_pm_pre_s1<<<P_GRID8, 32>>>(d_t15, d_z11, d_kabs, d_Qs + off, d_ks + off, cur, d_cnt + 0);
        k_g2_pm_pre_s2<4><<<P_GRID12, 32>>>(d_t15, d_z11, cur, cur / 4, d_cnt + 1);
        k_g2_pm_loop_s1<<<cur / 32, 32>>>(d_xy_all + off, d_z_all + off, d_t15, d_kabs, cur, d_cnt + 2);
    }
    k_g2_jac_to_aff<16><<<(n / 16) / 32, 32>>>(d_out, d_xy_all, d_z_all, n / 16);
}

static void launch_gt_torus_s1(Fp6* d_N, Fp6* d_D, void* d_s10_alias, const U256* d_ks, const Fp6* d_gt_tbl, int cur, int gt_tier) {
    if (gt_tier == 2) {
        int32_t* d_s10 = reinterpret_cast<int32_t*>(d_s10_alias);
        k_gt_cvp_pack_s10<<<(cur + 255) / 256, 256>>>(d_s10, d_ks, cur);
        k_gt_torus_w26j_s1_coop3<<<(cur + 9) / 10, 32>>>(d_N, d_D, d_s10, d_gt_tbl, cur);
    }
    else if (gt_tier == 1) k_gt_torus_s1_coop3<true><<<(cur + 9) / 10, 32>>>(d_N, d_D, d_ks, d_gt_tbl, cur);
    else                   k_gt_torus_s1_coop3<false><<<(cur + 9) / 10, 32>>>(d_N, d_D, d_ks, d_gt_tbl, cur);
}

static void run_gt_torus_full_pipeline(Fp12* d_out, const U256* d_ks, const Fp6* d_gt_tbl,
                                       uint8_t* scratch, int n, int tile_n, int gt_tier = 0, bool to_norm = false) {
    // v9.0: 3-tier Torus s1 (GT26J 10-lookup 17-mul on >=16GiB, GT25 on 12GiB, GT22 on 8GiB) + Coop3 prep + L2-hot scale!
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        Fp6* d_N = reinterpret_cast<Fp6*>(scratch);
        Fp6* d_D = d_N + cur;
        Fp2* d_F = reinterpret_cast<Fp2*>(d_D + cur);
        launch_gt_torus_s1(d_N, d_D, d_F, d_ks + off, d_gt_tbl, cur, gt_tier);
        k_gt_torus_prep_full_inplace_coop3<<<(cur + 9) / 10, 32>>>(d_N, d_D, d_F, cur);
        if (to_norm) {
            if ((cur % (8 * 32)) == 0 && cur <= 73728)
                k_gt_torus_scale<8, true, 32, 12><<<(cur / 8) / 32, 32>>>(d_out + off, d_N, d_D, d_F, cur / 8);
            else
                k_gt_torus_scale<16, true, 64, 6><<<(cur / 16) / 64, 64>>>(d_out + off, d_N, d_D, d_F, cur / 16);
        } else {
            if ((cur % (8 * 32)) == 0 && cur <= 73728)
                k_gt_torus_scale<8, false, 32, 12><<<(cur / 8) / 32, 32>>>(d_out + off, d_N, d_D, d_F, cur / 8);
            else
                k_gt_torus_scale<16, false, 64, 6><<<(cur / 16) / 64, 64>>>(d_out + off, d_N, d_D, d_F, cur / 16);
        }
    }
}

static void run_gt_torus_w0_pipeline(U256* d_w0, const U256* d_ks, const Fp6* d_gt_tbl,
                                     uint8_t* scratch, int n, int tile_n, int gt_tier = 0) {
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        Fp6* d_N  = reinterpret_cast<Fp6*>(scratch);
        Fp6* d_D  = d_N + cur;
        Fp2* d_M0 = reinterpret_cast<Fp2*>(d_D + cur);
        Fp2* d_F  = d_M0 + cur;
        launch_gt_torus_s1(d_N, d_D, d_M0, d_ks + off, d_gt_tbl, cur, gt_tier);
        k_gt_torus_prep_w0_coop3<<<(cur + 9) / 10, 32>>>(d_M0, d_F, d_N, d_D, cur);
        k_gt_torus_w0_fin<16><<<(cur / 16) / 64, 64>>>(d_w0 + off, d_M0, d_F, cur / 16);
    }
}

static void run_gt_exp_l2_pipeline(Fp12* d_out, const Fp12* d_g, const U256* d_ks,
                                   uint8_t* scratch, int n, int /*tile_n*/, bool to_norm = false) {
    // v8.0 Persistent Zero-Spill L2-Hot Frobenius-Shared Booth w=5 (0 wave barriers, 99.9% L2 hit!)
    int sms = get_sm9_num_sms();
    int blocks = sms * 8;
    int*      d_cnt    = reinterpret_cast<int*>(scratch);
    Fp12*     d_tbl16  = reinterpret_cast<Fp12*>(scratch + 256);
    size_t    tbl_b    = ((size_t)blocks * 170 * sizeof(Fp12) + 255ULL) & ~255ULL;
    uint32_t* d_digits = reinterpret_cast<uint32_t*>(scratch + 256 + tbl_b);
    cudaMemsetAsync(d_cnt, 0, sizeof(int));
    k_gt_gls_w5_decompose<<<(n + 255) / 256, 256>>>(d_digits, d_ks, n);
    if (to_norm) k_gt_exp_w5_pers_coop3<true><<<blocks, 32>>>(d_out, d_tbl16, d_g, d_digits, n, d_cnt);
    else         k_gt_exp_w5_pers_coop3<false><<<blocks, 32>>>(d_out, d_tbl16, d_g, d_digits, n, d_cnt);
}

// ============================================================================
// Verification Kernels (Exact GM/T 0044-2016 + Bit-for-Bit 8,192-Point Checks)
// ============================================================================
__global__ void k_init_generators(G1Affine* out_p1, G2Affine* out_p2, Fp12* out_g) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);
    // GM/T 0044-2016 Appendix A master key ks -> g = e(P1, [ks]P2) = e([ks]P1, P2)
    U256 ks = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};
    G2Jac jpub; g2_scalar_mul_gls_jac(jpub, P2, ks);
    G2Affine Ppub; g2_to_affine(Ppub, jpub);
    Fp12 g; sm9_pairing_dev(g, P1, Ppub);
    *out_p1 = P1; *out_p2 = P2; *out_g = g;
}

__global__ void k_verify_sm9_h1(int* flag) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int eq_h = 1;
    // 1. Exact GM/T 0044-2016 Appendix A / GmSSL H1("Alice", hid=0x01)
    const uint8_t alice[5] = {'A','l','i','c','e'};
    U256 h_alice;
    sm9_h1_generic(h_alice, alice, 5, 0x01u);
    // 2acc468c 3926b0bd b2767e99 ff26e084 de9ced8d bc7d5fbf 418027b6 67862fab (big-endian)
    const uint32_t exp_alice[8] = {
        0x67862fabu, 0x418027b6u, 0xbc7d5fbfu, 0xde9ced8du,
        0xff26e084u, 0xb2767e99u, 0x3926b0bdu, 0x2acc468cu
    };
    for (int i = 0; i < 8; ++i) if (h_alice.v[i] != exp_alice[i]) eq_h = 0;

    // 2. Verify fast register-only sm9_h1_32 == sm9_h1_generic across hid = 0x01, 0x02, 0x03
    alignas(4) uint8_t test_id[32];
    uint32_t test_id_u32[8];
    for (int i = 0; i < 32; ++i) test_id[i] = (uint8_t)(i * 13 + 7);
    for (int i = 0; i < 8; ++i) {
        test_id_u32[i] = (uint32_t)test_id[4*i] | ((uint32_t)test_id[4*i+1] << 8)
                       | ((uint32_t)test_id[4*i+2] << 16) | ((uint32_t)test_id[4*i+3] << 24);
    }
    const uint8_t hids[3] = {0x01u, 0x02u, 0x03u};
    for (int hi = 0; hi < 3; ++hi) {
        U256 h_ref, h_fast;
        sm9_h1_generic(h_ref, test_id, 32, hids[hi]);
        sm9_h1_32(h_fast, test_id_u32, hids[hi]);
        for (int i = 0; i < 8; ++i) if (h_ref.v[i] != h_fast.v[i]) eq_h = 0;
    }
    *flag = eq_h;
}

__global__ void k_verify_sm9_core(int* pass_flags, uint8_t* out_e1_384, uint8_t* out_g_384) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);

    // 1. Pairing bilinearity e(2*P1, P2) == e(P1, P2)^2
    Fp12 e1, e2, e1sq;
    sm9_pairing_dev(e1, P1, P2);
    G1Jac j1, j2; g1_from_affine(j1, P1); g1_dbl(j2, j1);
    G1Affine P1_2; g1_to_affine(P1_2, j2);
    sm9_pairing_dev(e2, P1_2, P2);
    fp12_sqr_cyc(e1sq, e1);
    int eq_pair = 1;
    const uint32_t* pA = reinterpret_cast<const uint32_t*>(&e2);
    const uint32_t* pB = reinterpret_cast<const uint32_t*>(&e1sq);
    for (int i = 0; i < 96; ++i) if (pA[i] != pB[i]) eq_pair = 0;
    pass_flags[0] = eq_pair;

    // 2. Full 384-byte canonical GB/T 38635.2 serialization of e(P1, P2)
    sm9_fp12_mont_to_bytes_be(out_e1_384, e1);

    // 3. Full 384-byte canonical GB/T 38635.2 serialization of g = e(P1, [ks]P2) vs GM/T 0044 Appendix A.1
    U256 ks_test = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                     0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};
    G2Jac jpub; g2_scalar_mul_gls_jac(jpub, P2, ks_test);
    G2Affine Ppub; g2_to_affine(Ppub, jpub);
    Fp12 g_app; sm9_pairing_dev(g_app, P1, Ppub);
    sm9_fp12_mont_to_bytes_be(out_g_384, g_app);

    // 4. Verify Bernstein-Yang divsteps-30 fp_inv & fn_inv == Fermat on edge cases + random
    int eq_inv = 1;
    U256 q_m1, n_m1, one_u = {{1u,0,0,0,0,0,0,0}}, zero_u = {{0,0,0,0,0,0,0,0}};
    U256 q_r, n_r; u256_load_const(q_r, DC_Q_R); u256_load_const(n_r, DC_N_R);
    fp_sub(q_m1, zero_u, one_u); // Q - 1
    fn_sub(n_m1, zero_u, one_u); // N - 1
    U256 q_cases[5] = { zero_u, one_u, q_r, q_m1, P1.x };
    U256 n_cases[5] = { zero_u, one_u, n_r, n_m1, ks_test };
    for (int c = 0; c < 5; ++c) {
        U256 a_div, a_fer;
        fp_inv(a_div, q_cases[c]); fp_inv_fermat(a_fer, q_cases[c]);
        if (c == 0) {
            if (!u256_is_zero(a_div)) eq_inv = 0;
        } else {
            for (int j = 0; j < 8; ++j) if (a_div.v[j] != a_fer.v[j]) eq_inv = 0;
        }
        fn_inv(a_div, n_cases[c]); fn_inv_fermat(a_fer, n_cases[c]);
        if (c == 0) {
            if (!u256_is_zero(a_div)) eq_inv = 0;
        } else {
            for (int j = 0; j < 8; ++j) if (a_div.v[j] != a_fer.v[j]) eq_inv = 0;
        }
    }
    pass_flags[2] = eq_inv;
}

__global__ void k_ref_g1_pm(G1Affine* out, const G1Affine* Ps, const U256* ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g1_scalar_mul_glv(out[i], Ps[i], ks[i]);
}
__global__ void k_ref_g2_pm(G2Affine* out, const G2Affine* Qs, const U256* ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g2_scalar_mul_gls(out[i], Qs[i], ks[i]);
}
__global__ void k_ref_pairing(Fp12* out, const G1Affine* Ps, const G2Affine* Qs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sm9_pairing_dev(out[i], Ps[i], Qs[i]);
}
__global__ void k_extract_w0(U256* w0, const Fp12* gs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w0[i] = gs[i].c0.c0.c0;
}

__global__ void k_fill_scalars(U256* ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t seed = (uint32_t)i * 2654435761u + 0x9E3779B9u;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        ks[i].v[k] = seed;
    }
    ks[i].v[7] = (seed & 0x7FFFFFFFu);
}

__global__ void k_fill_ids(uint8_t* ids, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t* p = reinterpret_cast<uint32_t*>(ids + (size_t)i * 32);
    uint32_t s = (uint32_t)i * 2654435761u + 0x12345678u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; p[k] = s; }
}

__global__ void k_fill_ids_party_b(uint8_t* ids, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t* p = reinterpret_cast<uint32_t*>(ids + (size_t)i * 32);
    uint32_t s = (uint32_t)i * 2246822519u + 0x9E3779B9u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; p[k] = s ^ 0xA5A55A5Au; }
}

__global__ void k_fill_const_p1(G1Affine* dst, G1Affine p1, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = p1;
}
__global__ void k_fill_const_p2(G2Affine* dst, G2Affine p2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = p2;
}
__global__ void k_fill_const_gt(Fp12* dst, Fp12 g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = g;
}
__global__ void k_compare_u32(int* ok, const uint32_t* a, const uint32_t* b, size_t nwords) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nwords && a[i] != b[i]) atomicExch(ok, 0);
}

struct Sm9Tables {
    G1Affine* d_p1_tbl = nullptr;
    G2Affine* d_p2_tbl = nullptr;
    Fp6*      d_gt_tbl = nullptr;
    bool      use_g1_w22 = false;
    bool      use_g2_26j = false;
    int       gt_tier = 0; // 0=GT22 (1.13 GiB), 1=GT25 (4.51 GiB), 2=GT26J (13.90 GiB, 10 lookups / 17 fp6_muls!)
    size_t    p1_bytes = (size_t)G1_26_TOTAL * sizeof(G1Affine);
    size_t    p2_bytes = (size_t)G2_22_TOTAL * sizeof(G2Affine);
    size_t    gt_bytes = (size_t)GT22_TOTAL  * sizeof(Fp6);
    G1Affine  h_P1{};
    G2Affine  h_P2{};
    Fp12      h_g{};
};

static void init_sm9_generators(Sm9Tables& T) {
    G1Affine *d_p1; G2Affine *d_p2; Fp12 *d_g;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p1, sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p2, sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g,  sizeof(Fp12)));
    k_init_generators<<<1, 1>>>(d_p1, d_p2, d_g);
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_P1, d_p1, sizeof(G1Affine), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_P2, d_p2, sizeof(G2Affine), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_g,  d_g,  sizeof(Fp12),     cudaMemcpyDeviceToHost));
    cudaFree(d_p1); cudaFree(d_p2); cudaFree(d_g);
}

static void init_sm9_p1_table(Sm9Tables& T, bool use_w22) {
    T.use_g1_w22 = use_w22;
    if (use_w22) {
        T.p1_bytes = (size_t)G1_22_TOTAL * sizeof(G1Affine);
        G1Affine* d_g1s;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_g1s, 6 * sizeof(G1Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&T.d_p1_tbl, T.p1_bytes));
        k_init_g1_steps_w22<<<1, 1>>>(d_g1s);
        G1Affine h_g1s[6];
        GUOMI_CUDA_CHECK(cudaMemcpy(h_g1s, d_g1s, sizeof(h_g1s), cudaMemcpyDeviceToHost));
        constexpr int G1_PER_T = 256;
        for (int w = 0; w < 5; ++w) {
            k_build_g1_win_w26<<<(int)((G1_22_H / G1_PER_T) / 64), 64>>>(
                T.d_p1_tbl + (uint64_t)w * G1_22_H, h_g1s[w], G1_22_H, G1_PER_T);
        }
        k_build_g1_win_w26<<<(int)(((G1_22_T + G1_PER_T - 1) / G1_PER_T + 63) / 64), 64>>>(
            T.d_p1_tbl + G1_22_OT, h_g1s[5], G1_22_T, G1_PER_T);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(d_g1s);
        return;
    }
    T.p1_bytes = (size_t)G1_26_TOTAL * sizeof(G1Affine);
    G1Affine* d_g1s;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g1s, 5 * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_p1_tbl, T.p1_bytes));
    k_init_g1_steps_w26<<<1, 1>>>(d_g1s);
    G1Affine h_g1s[5];
    GUOMI_CUDA_CHECK(cudaMemcpy(h_g1s, d_g1s, sizeof(h_g1s), cudaMemcpyDeviceToHost));
    constexpr int G1_PER_T = 512;
    for (int w = 0; w < 4; ++w) {
        k_build_g1_win_w26<<<(int)((G1_26_H / G1_PER_T) / 64), 64>>>(
            T.d_p1_tbl + (uint64_t)w * G1_26_H, h_g1s[w], G1_26_H, G1_PER_T);
    }
    k_build_g1_win_w26<<<(int)((G1_26_T / 256) / 64), 64>>>(
        T.d_p1_tbl + G1_26_OT, h_g1s[4], G1_26_T, 256);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_g1s);
}

static void init_sm9_p2_table(Sm9Tables& T) {
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    // Use 10-lookup zero-branch G2 w26+26+Joint12 (11.52 GiB) when >= 13.2 GiB free; auto-fallback to w22 (768 MiB) on <=12 GiB GPUs!
    T.use_g2_26j = (!T.use_g1_w22 && free_vram >= (13200ULL << 20));
    T.p2_bytes = (size_t)(T.use_g2_26j ? G2_26J_TOTAL : G2_22_TOTAL) * sizeof(G2Affine);
    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_p2_tbl, T.p2_bytes));
    if (T.use_g2_26j) {
        G2Affine* d_g2s;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_g2s, 4 * sizeof(G2Affine)));
        k_init_g2_steps_w26j<<<1, 1>>>(d_g2s);
        G2Affine h_g2s[4];
        GUOMI_CUDA_CHECK(cudaMemcpy(h_g2s, d_g2s, sizeof(h_g2s), cudaMemcpyDeviceToHost));
        cudaFree(d_g2s);
        // Compute -Q52 on host via simple 1-thread helper? No, negate y on device or reuse kernel:
        // Actually compute negQ52 directly on GPU via tiny negation? Even simpler: pass h_g2s[3] and compute negQ52 inside kernel!
        //Wait: we pass negQ52 to k_build_g2_joint12 — let's compute negQ52 on host mod Q!
        G2Affine negQ52 = h_g2s[3];
        const uint32_t q_limbs[8] = {
            0xE351457Du, 0xE56F9B27u, 0x1A7AEEDBu, 0x21F2934Bu,
            0xF58EC745u, 0xD603AB4Fu, 0x02A3A6F1u, 0xB6400000u
        };
        auto neg_u256 = [&](U256& a) {
            uint32_t nz = 0; for (int k = 0; k < 8; ++k) nz |= a.v[k];
            if (!nz) return;
            uint64_t bw = 0;
            for (int k = 0; k < 8; ++k) {
                uint64_t d = (uint64_t)q_limbs[k] - (uint64_t)a.v[k] - bw;
                a.v[k] = (uint32_t)d;
                bw = (d >> 63) & 1ULL;
            }
        };
        neg_u256(negQ52.y.c0); neg_u256(negQ52.y.c1);
        constexpr int G2_PER_T = 512;
        k_build_g2_win_w26<<<(int)((G2_26J_H / G2_PER_T) / 64), 64>>>(T.d_p2_tbl,             h_g2s[0], G2_26J_H, G2_PER_T);
        k_build_g2_win_w26<<<(int)((G2_26J_H / G2_PER_T) / 64), 64>>>(T.d_p2_tbl + G2_26J_O1, h_g2s[1], G2_26J_H, G2_PER_T);
        constexpr int J_PER_T = 256;
        int chunks_per_row = (int)((G2_26J_COLS + J_PER_T - 1) / J_PER_T);
        uint64_t total_t = G2_26J_ROWS * (uint64_t)chunks_per_row;
        k_build_g2_joint12<<<(int)((total_t + 63) / 64), 64>>>(
            T.d_p2_tbl + G2_26J_O2, h_g2s[2], h_g2s[3], negQ52,
            (int)G2_26J_MAXA, (int)G2_26J_COLS, chunks_per_row, J_PER_T);
    } else {
        G2Affine* d_g2s;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_g2s, 3 * sizeof(G2Affine)));
        k_init_g2_steps_w22<<<1, 1>>>(d_g2s);
        G2Affine h_g2s[3];
        GUOMI_CUDA_CHECK(cudaMemcpy(h_g2s, d_g2s, sizeof(h_g2s), cudaMemcpyDeviceToHost));
        cudaFree(d_g2s);
        constexpr int G2_PER_T = 256;
        k_build_g2_win_w22<<<(int)((G2_22_H / G2_PER_T) / 64), 64>>>(T.d_p2_tbl,            h_g2s[0], G2_22_H, G2_PER_T);
        k_build_g2_win_w22<<<(int)((G2_22_H / G2_PER_T) / 64), 64>>>(T.d_p2_tbl + G2_22_O1, h_g2s[1], G2_22_H, G2_PER_T);
        k_build_g2_win_w22<<<(int)((G2_22_T / G2_PER_T) / 64), 64>>>(T.d_p2_tbl + G2_22_O2, h_g2s[2], G2_22_T, G2_PER_T);
    }
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
}

static void init_sm9_gt_table(Sm9Tables& T, size_t min_free_gt26j = (14400ULL << 20)) {
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    // v9.0 3-tier auto-selection:
    //   tier 2: GT26J (13.903 GiB, 10 lookups / 17 fp6_muls) when >= min_free_gt26j (16 GiB+ GPUs)
    //   tier 1: GT25  ( 4.512 GiB, 12 lookups / 21 fp6_muls) when >=  6.50 GiB free (12 GiB GPUs)
    //   tier 0: GT22  ( 1.125 GiB, 12 lookups / 21 fp6_muls) on 8 GiB GPUs
    if (!T.use_g1_w22 && free_vram >= min_free_gt26j)        T.gt_tier = 2;
    else if (!T.use_g1_w22 && free_vram >= (6500ULL << 20))  T.gt_tier = 1;
    else                                                     T.gt_tier = 0;
    uint64_t n_ent = (T.gt_tier == 2) ? GT26J_TOTAL : ((T.gt_tier == 1) ? GT25_TOTAL : GT22_TOTAL);
    T.gt_bytes = (size_t)n_ent * sizeof(Fp6);
    Fp12* d_gts;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gts, 5 * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_gt_tbl, T.gt_bytes));
    Fp12 h_gts[5];
    if (T.gt_tier == 2) {
        k_init_gt_steps_w26j<<<1, 1>>>(d_gts, T.h_g);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_gts, d_gts, 5 * sizeof(Fp12), cudaMemcpyDeviceToHost));
        constexpr int GT_PER_T = 512;
        k_build_torus_win_w22<<<(int)((GT26J_H / GT_PER_T) / 64), 64>>>(T.d_gt_tbl,            h_gts[0], GT26J_H, GT_PER_T);
        k_build_torus_win_w22<<<(int)((GT26J_H / GT_PER_T) / 64), 64>>>(T.d_gt_tbl + GT26J_O1, h_gts[1], GT26J_H, GT_PER_T);
        constexpr int J_PER_T = 256;
        int chunks_per_row = (int)((GT26J_COLS + J_PER_T - 1) / J_PER_T);
        uint64_t total_t = GT26J_ROWS * (uint64_t)chunks_per_row;
        k_build_torus_joint11<<<(int)((total_t + 63) / 64), 64>>>(
            T.d_gt_tbl + GT26J_O2, h_gts[2], h_gts[3], h_gts[4],
            (int)GT26J_MAXA, (int)GT26J_COLS, chunks_per_row, J_PER_T);
    } else if (T.gt_tier == 1) {
        k_init_gt_steps_w25<<<1, 1>>>(d_gts, T.h_g);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_gts, d_gts, 3 * sizeof(Fp12), cudaMemcpyDeviceToHost));
        constexpr int GT_PER_T = 256;
        k_build_torus_win_w22<<<(int)((GT25_W0 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl,             h_gts[0], GT25_W0, GT_PER_T);
        k_build_torus_win_w22<<<(int)((GT25_W1 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl + GT25_OFF1, h_gts[1], GT25_W1, GT_PER_T);
        k_build_torus_win_w22<<<(int)((GT25_W2 / 64) / 64), 64>>>(T.d_gt_tbl + GT25_OFF2,       h_gts[2], GT25_W2, 64);
    } else {
        k_init_gt_steps_w22<<<1, 1>>>(d_gts, T.h_g);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_gts, d_gts, 3 * sizeof(Fp12), cudaMemcpyDeviceToHost));
        constexpr int GT_PER_T = 256;
        k_build_torus_win_w22<<<(int)((GT22_W0 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl,             h_gts[0], GT22_W0, GT_PER_T);
        k_build_torus_win_w22<<<(int)((GT22_W1 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl + GT22_OFF1, h_gts[1], GT22_W1, GT_PER_T);
        k_build_torus_win_w22<<<(int)((GT22_W2 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl + GT22_OFF2, h_gts[2], GT22_W2, GT_PER_T);
    }
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_gts);
}

static void free_sm9_tables(Sm9Tables& T) {
    if (T.d_p1_tbl) { cudaFree(T.d_p1_tbl); T.d_p1_tbl = nullptr; }
    if (T.d_p2_tbl) { cudaFree(T.d_p2_tbl); T.d_p2_tbl = nullptr; }
    if (T.d_gt_tbl) { cudaFree(T.d_gt_tbl); T.d_gt_tbl = nullptr; }
}

bool verify_sm9_standard_vectors(bool verbose) {
    GpuHwInfo hw = query_gpu_hw_info(0);
    int sms = hw.num_sms;
    bool use_w22 = (hw.vram_bytes < (11ULL << 30));
    Sm9Tables T;
    init_sm9_generators(T);

    int* d_flags; uint8_t *d_e1_384, *d_g_384;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 3 * sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e1_384, 384));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g_384,  384));
    k_verify_sm9_core<<<1, 1>>>(d_flags, d_e1_384, d_g_384);
    k_verify_sm9_h1<<<1, 1>>>(d_flags + 1);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    int flags[3] = {0};
    uint8_t h_e1_384[384] = {0}, h_g_384[384] = {0};
    GUOMI_CUDA_CHECK(cudaMemcpy(flags, d_flags, 3 * sizeof(int), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_e1_384, d_e1_384, 384, cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_g_384,  d_g_384,  384, cudaMemcpyDeviceToHost));
    cudaFree(d_flags); cudaFree(d_e1_384); cudaFree(d_g_384);

    // Bit-for-bit 8,192-point verification of EVERY v7.0 pipeline (staged for 12 GiB+ VRAM safety!)
    const int NV = 8192;
    U256 *d_ks, *d_w0_a, *d_w0_b;
    G1Affine *d_p1_in, *d_g1_ref, *d_g1_w26, *d_g1_sp;
    G2Affine *d_p2_in, *d_g2_ref, *d_g2_w22, *d_g2_sp;
    Fp12 *d_gt_in, *d_gt_tor, *d_gt_15, *d_pr_ref, *d_pr_v4;
    uint8_t* d_scratch;
    int* d_ok;

    size_t scratch_v = std::max(160ULL << 20, (size_t)sms * 12 * 10 * 17 * sizeof(Fp12) + (64ULL << 20));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ks, NV * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_w0_a, NV * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_w0_b, NV * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p1_in, NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g1_ref, NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g1_w26, NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g1_sp, NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p2_in, NV * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g2_ref, NV * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g2_w22, NV * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g2_sp, NV * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_in, NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_tor, NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_15, NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pr_ref, NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pr_v4, NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_scratch, scratch_v));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok, sizeof(int)));

    k_fill_scalars<<<NV / 256, 256>>>(d_ks, NV);
    k_fill_const_p1<<<NV / 256, 256>>>(d_p1_in, T.h_P1, NV);
    k_fill_const_p2<<<NV / 256, 256>>>(d_p2_in, T.h_P2, NV);
    k_fill_const_gt<<<NV / 256, 256>>>(d_gt_in, T.h_g,  NV);

    // Stage 1: G1 fixed table (w=26 9.025 GiB on >=11 GiB, w=22 705 MiB on 8 GiB GPUs) -> verify then free!
    init_sm9_p1_table(T, use_w22);
    k_ref_g1_pm<<<NV / 64, 64>>>(d_g1_ref, d_p1_in, d_ks, NV);
    run_g1_fixed_pipeline(d_g1_w26, d_ks, T.d_p1_tbl, d_scratch, NV, use_w22);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(T.d_p1_tbl); T.d_p1_tbl = nullptr;

    // Stage 2: G2 fixed table (w26+Joint12 11.52 GiB on >=14 GiB, w22 fallback) -> verify then free!
    init_sm9_p2_table(T);
    k_ref_g2_pm<<<NV / 64, 64>>>(d_g2_ref, d_p2_in, d_ks, NV);
    run_g2_w22_pipeline(d_g2_w22, d_ks, T.d_p2_tbl, d_scratch, NV, T.use_g2_26j);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(T.d_p2_tbl); T.d_p2_tbl = nullptr;

    // Stage 3: GT fixed table + remaining pipelines!
    init_sm9_gt_table(T);
    run_g1_pm_v5_pipeline(d_g1_sp, d_p1_in, d_ks, d_scratch, NV);
    run_g2_pm_v4_pipeline(d_g2_sp, d_p2_in, d_ks, d_scratch, NV, NV);

    run_gt_torus_full_pipeline(d_gt_tor, d_ks, T.d_gt_tbl, d_scratch, NV, NV, T.gt_tier);
    run_gt_torus_w0_pipeline(d_w0_a, d_ks, T.d_gt_tbl, d_scratch, NV, NV, T.gt_tier);
    k_extract_w0<<<NV / 64, 64>>>(d_w0_b, d_gt_tor, NV);
    run_gt_exp_l2_pipeline(d_gt_15, d_gt_in, d_ks, d_scratch, NV, NV);

    // Distinct random points for Pairing verification!
    k_ref_pairing<<<NV / 64, 64>>>(d_pr_ref, d_g1_w26, d_g2_w22, NV);
    run_pairing_v4_pipeline(d_pr_v4, d_g1_w26, d_g2_w22, d_scratch, NV, NV);

    auto cmp = [&](const void* a, const void* b, size_t nwords) -> bool {
        int one = 1, res = 0;
        GUOMI_CUDA_CHECK(cudaMemcpy(d_ok, &one, sizeof(int), cudaMemcpyHostToDevice));
        k_compare_u32<<<(nwords + 255) / 256, 256>>>(d_ok, (const uint32_t*)a, (const uint32_t*)b, nwords);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
        GUOMI_CUDA_CHECK(cudaMemcpy(&res, d_ok, sizeof(int), cudaMemcpyDeviceToHost));
        return res != 0;
    };

    bool ok_g1f = cmp(d_g1_ref, d_g1_w26, (size_t)NV * 16);
    bool ok_g1p = cmp(d_g1_ref, d_g1_sp,  (size_t)NV * 16);
    bool ok_g2f = cmp(d_g2_ref, d_g2_w22, (size_t)NV * 32);
    bool ok_g2p = cmp(d_g2_ref, d_g2_sp,  (size_t)NV * 32);
    bool ok_gt  = cmp(d_gt_tor, d_gt_15,  (size_t)NV * 96);
    bool ok_w0  = cmp(d_w0_a,   d_w0_b,   (size_t)NV * 8);
    bool ok_pr  = cmp(d_pr_ref, d_pr_v4,  (size_t)NV * 96);

    cudaFree(d_ks); cudaFree(d_w0_a); cudaFree(d_w0_b);
    cudaFree(d_p1_in); cudaFree(d_g1_ref); cudaFree(d_g1_w26); cudaFree(d_g1_sp);
    cudaFree(d_p2_in); cudaFree(d_g2_ref); cudaFree(d_g2_w22); cudaFree(d_g2_sp);
    cudaFree(d_gt_in); cudaFree(d_gt_tor); cudaFree(d_gt_15); cudaFree(d_pr_ref); cudaFree(d_pr_v4);
    cudaFree(d_scratch); cudaFree(d_ok);
    free_sm9_tables(T);

    auto hex_match_384 = [](const uint8_t got[384], const char* hex768) -> bool {
        auto h2n = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        for (int i = 0; i < 384; ++i) {
            int hi = h2n(hex768[2*i]), lo = h2n(hex768[2*i + 1]);
            if (hi < 0 || lo < 0 || got[i] != (uint8_t)((hi << 4) | lo)) return false;
        }
        return true;
    };
    // Exact full 384-byte GB/T 38635.2 / GM/T 0044-2016 / GmSSL canonical encodings!
    const char* exp_e1_hex =
        "256943fbdb2bf87ab91ae7fbeaff14e146cf7e2279b9d155d13461e09b22f523"
        "0167b0280051495c6af1ec23ba2cd2ff1cdcdeca461a5ab0b5449e9091308310"
        "5e7addaddf7fbfe16291b4e89af50b8217ddc47ba3cba833c6e77c3fb027685e"
        "79d0c8337072c93fef482bb055f44d6247ccac8e8e12525854b3566236337ebe"
        "082cde173022da8cd09b28a2d80a8cee53894436a52007f978dc37f36116d39b"
        "3fa7ed741eaed99a58f53e3df82df7ccd3407bcc7b1d44a9441920ced5fb824f"
        "7fc6eb2aa771d99c9234fddd31752edfd60723e05a4ebfdeb5c33fbd47e0cf06"
        "6fa6b6fa6dd6b6d3b19a959a110e748154eef796dc0fc2dd766ea414de786968"
        "8ffe1c0e9de45fd0fed790ac26be91f6b3f0a49c084fe29a3fb6ed288ad7994d"
        "1664a1366beb3196f0443e15f5f9042a947354a5678430d45ba031cff06db927"
        "7f7c6d52b475e6aaa827fdc5b4175ac6929320f782d998f86b6b57cda42a0426"
        "36a699de7c136f78eee2dbac4ca9727bff0cee02ee920f5822e65ea170aa9669";
    const char* exp_g_hex =
        "4e378fb5561cd0668f906b731ac58fee25738edf09cadc7a29c0abc0177aea6d"
        "28b3404a61908f5d6198815c99af1990c8af38655930058c28c21bb539ce0000"
        "38bffe40a22d529a0c66124b2c308dac9229912656f62b4facfced408e02380f"
        "a01f2c8bee81769609462c69c96aa923fd863e209d3ce26dd889b55e2e3873db"
        "67e0e0c2eed7a6993dce28fe9aa2ef56834307860839677f96685f2b44d0911f"
        "5a1ae172102efd95df7338dbc577c66d8d6c15e0a0158c7507228efb078f42a6"
        "1604a3fcfa9783e667ce9fcb1062c2a5c6685c316dda62de0548baa6ba30038b"
        "93634f44fa13af76169f3cc8fbea880adaff8475d5fd28a75deb83c44362b439"
        "b3129a75d31d17194675a1bc56947920898fbf390a5bf5d931ce6cbb3340f66d"
        "4c744e69c4a2e1c8ed72f796d151a17ce2325b943260fc460b9f73cb57c9014b"
        "84b87422330d7936eaba1109fa5a7a7181ee16f2438b0aeb2f38fd5f7554e57a"
        "aab9f06a4eeba4323a7833db202e4e35639d93fa3305af73f0f071d7d284fcfb";
    bool ok_e1 = hex_match_384(h_e1_384, exp_e1_hex);
    bool ok_g  = hex_match_384(h_g_384,  exp_g_hex);

    if (verbose) {
        printf("[SM9 Verify] Pairing bilinearity e(2P1,P2)==e(P1,P2)^2 : %s\n", flags[0] ? "PASS" : "FAIL");
        printf("[SM9 Verify] Exact e(P1,P2) FULL 384B GM/T 0044-2016   : %s\n", ok_e1    ? "PASS" : "FAIL");
        printf("[SM9 Verify] GB/T H1(\"Alice\",0x01) + H1_32==Ref (3 hid): %s\n", flags[1] ? "PASS" : "FAIL");
        printf("[SM9 Verify] Divsteps-30 fp_inv/fn_inv == Fermat       : %s\n", flags[2] ? "PASS" : "FAIL");
        printf("[SM9 Verify] G1 GLV Ref == G1 w=26 XYZZ (8192 pts)     : %s\n", ok_g1f   ? "PASS" : "FAIL");
        printf("[SM9 Verify] G1 GLV Ref == G1 L2-w5 v5 (8192 pts)      : %s\n", ok_g1p   ? "PASS" : "FAIL");
        const char* gt_lbl = (T.gt_tier == 2) ? "w26J" : ((T.gt_tier == 1) ? "w=25" : "w=22");
        printf("[SM9 Verify] G2 GLS Ref == G2 %-10s (8192 pts)   : %s\n", T.use_g2_26j ? "w26+J12" : "w=22 XYZZ", ok_g2f ? "PASS" : "FAIL");
        printf("[SM9 Verify] G2 GLS Ref == G2 Split-v5 (8192 pts)      : %s\n", ok_g2p   ? "PASS" : "FAIL");
        printf("[SM9 Verify] GT Torus %s == GT Booth-w5 (8192 pts)  : %s\n", gt_lbl, ok_gt ? "PASS" : "FAIL");
        printf("[SM9 Verify] GT Torus w0-only == Full w0 (8192 pts)    : %s\n", ok_w0    ? "PASS" : "FAIL");
        printf("[SM9 Verify] Split Batched Pairing == Ref (8192 pts)   : %s\n", ok_pr    ? "PASS" : "FAIL");
        printf("[SM9 Verify] Exact g=e(P1,P_pub_s) FULL 384B GM/T AppA : %s\n", ok_g     ? "PASS" : "FAIL");
    }
    return flags[0] && flags[1] && flags[2] && ok_e1 && ok_g && ok_g1f && ok_g1p && ok_g2f && ok_g2p && ok_gt && ok_w0 && ok_pr;
}

// ============================================================================
// Full SM9 Benchmark Suite vs GAPS (Table 1 & Table 2) — Wave-Aligned v4.0!
// ============================================================================
void run_sm9_full_benchmark(int runs) {
    GpuHwInfo hw = query_gpu_hw_info(0);
    const int sms = hw.num_sms;
    Sm9Tables T;
    init_sm9_generators(T);

    // Dynamic wave-aligned batch sizes for ANY GPU (8 GiB..192 GiB VRAM, 28..188 SMs)!
    // Exact v7.0 batch sizes preserved on RTX 5060 Ti (36 SMs, 16 GiB).
    const bool use_w22 = (hw.vram_bytes < (11ULL << 30));
    auto align_n = [&](int target_n, int mult) -> int {
        int step = sms * mult;
        int k = std::max(1, (target_n + step / 2) / step);
        return k * step;
    };
    const int N_PAIR = (sms == 36 && !use_w22) ? (36 * 64 * 192)
                     : use_w22 ? align_n(221184, 64 * 8)
                     : align_n(std::max(442368, sms * 64 * 96),  64 * 8);
    const int T_PAIR = N_PAIR;
    const int T_GT   = N_PAIR;
    const int N_PM   = (sms == 36 && !use_w22) ? (36 * 64 * 384)
                     : use_w22 ? align_n(442368, 64 * 32)
                     : align_n(std::max(884736, sms * 64 * 192), 64 * 32);
    const int T_G2PM = N_PM / 2;
    const int N_GTF  = (sms == 36 && !use_w22) ? (36 * 64 * 768)
                     : use_w22 ? align_n(884736, 64 * 16)
                     : align_n(std::max(1769472, sms * 64 * 384), 64 * 16);
    const int T_GTF  = N_GTF;
    const int N_G2F  = (sms == 36 && !use_w22) ? (36 * 64 * 1536)
                     : use_w22 ? align_n(1769472, 64 * 32)
                     : align_n(std::max(3538944, sms * 64 * 512), 64 * 32);
    // Cap N_G1F on 8/12 GiB GPUs so G1 fixed table + G1 pool stays well below VRAM!
    const int N_G1F  = (sms == 36 && !use_w22) ? (36 * 64 * 2048)
                     : use_w22 ? align_n(2359296, 64 * 32)
                     : (hw.vram_bytes < (15ULL << 30))
                       ? align_n(3538944, 64 * 32)
                       : align_n(std::max(4718592, sms * 64 * 1024), 64 * 32);

    auto align256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
    auto print_row = [](const BenchResult& r, double gaps_ops) {
        double ratio = r.throughput_ops / gaps_ops;
        printf("  %-18s | %11.1f op/s | %7.2f ms | CV=%5.3f%% | GAPS=%10.1f | vs GAPS: %6.2fx (%+6.1f%%)\n",
               r.name.c_str(), r.throughput_ops, r.mean_ms, r.cv_pct, gaps_ops, ratio, (ratio - 1.0) * 100.0);
        fflush(stdout);
    };

    U256 *d_ks, *d_t2;
    G1Affine *d_P;
    uint8_t *d_ids;
    int max_n_ks = std::max(N_G1F, std::max(N_G2F, N_GTF));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ks,  (size_t)max_n_ks * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t2,  (size_t)max_n_ks * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, (size_t)max_n_ks * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_P,   (size_t)N_PM * sizeof(G1Affine)));
    k_fill_scalars<<<max_n_ks / 256, 256>>>(d_ks, max_n_ks);
    k_fill_ids<<<max_n_ks / 256, 256>>>(d_ids, max_n_ks);

    U256 ks_norm = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                     0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};

    // ------------------------------------------------------------------------
    // Stage A (8 GiB+ VRAM safe!): Build G1 fixed table (w=26 9.025 GiB on >=11 GiB,
    // w=22 705 MiB on 8 GiB), bench G1 fixed PM & SM9-IBS KeyGen, save REAL dsA -> d_P
    // and REAL QB = [H1(ID, 0x03) + ke]P1 -> host vector (0 VRAM in Stage C1!), then free!
    // ------------------------------------------------------------------------
    init_sm9_p1_table(T, use_w22);
    size_t g1_pool_bytes = align256((size_t)N_G1F * sizeof(G1Affine)) + align256((size_t)N_G1F * (sizeof(G1Affine) + 2 * sizeof(U256)));
    uint8_t* d_pool_g1 = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pool_g1, g1_pool_bytes));
    G1Affine* d_Pout_g1 = reinterpret_cast<G1Affine*>(d_pool_g1);
    uint8_t*  d_sc_g1f  = d_pool_g1 + align256((size_t)N_G1F * sizeof(G1Affine));

    BenchResult res_g1_fixed = run_cuda_benchmark("G1 fixed PM", N_G1F, 0, [&]() {
        run_g1_fixed_pipeline(d_Pout_g1, d_ks, T.d_p1_tbl, d_sc_g1f, N_G1F, use_w22);
    }, 3, runs);
    BenchResult res_ibs_keygen = run_cuda_benchmark("SM9-IBS KeyGen", N_G1F, 0, [&]() {
        k_sm9_keygen_scalars<64><<<((N_G1F + 63) / 64 + 63) / 64, 64>>>(d_t2, d_ids, 32, 32, 0x01u, ks_norm, N_G1F);
        run_g1_fixed_pipeline(d_Pout_g1, d_t2, T.d_p1_tbl, d_sc_g1f, N_G1F, use_w22);
    }, 3, runs);
    // Save N_PM REAL user signing private keys dsA_i = [ks/(H1(ID_i,0x01)+ks)]P1 into d_P!
    GUOMI_CUDA_CHECK(cudaMemcpy(d_P, d_Pout_g1, (size_t)N_PM * sizeof(G1Affine), cudaMemcpyDeviceToDevice));
    // Compute N_PM REAL IBE recipient encryption points QB_i = [H1(ID_i,0x03)+ke]P1 and stash in host RAM!
    std::vector<G1Affine> h_QB(N_PM);
    k_sm9_h1_plus_k<<<(N_PM + 255) / 256, 256>>>(d_t2, d_ids, 32, 32, 0x03u, ks_norm, N_PM);
    run_g1_fixed_pipeline(d_Pout_g1, d_t2, T.d_p1_tbl, d_sc_g1f, N_PM, use_w22);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_QB.data(), d_Pout_g1, (size_t)N_PM * sizeof(G1Affine), cudaMemcpyDeviceToHost));
    // Generate REAL bilateral SM9-KA inputs (Party A vs distinct Party B, hid=0x02):
    //   ID_A != ID_B, r_A != r_B,
    //   Q_B_ka[0..N_PM-1] = [H1(ID_B, 0x02) + ke]P1 (dedicated SM9-KA peer points for MsgExch!),
    //   R_A = [r_A]Q_B_ka = [r_A*(H1(ID_B,0x02)+ke)]P1, R_B = [r_B]Q_A_ka = [r_B*(H1(ID_A,0x02)+ke)]P1!
    std::vector<uint8_t>  h_idsB((size_t)N_PAIR * 32);
    std::vector<U256>     h_rA(N_PAIR), h_rB(N_PAIR), h_rA_ka(N_PM);
    std::vector<G1Affine> h_QB_ka(N_PM), h_RA(N_PAIR), h_RB(N_PAIR);
    {
        uint8_t* d_idsB_tmp = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_idsB_tmp, (size_t)N_PM * 32));
        k_fill_ids_party_b<<<(N_PM + 255) / 256, 256>>>(d_idsB_tmp, N_PM);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_idsB.data(),  d_idsB_tmp,    (size_t)N_PAIR * 32,       cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_rA.data(),    d_ks,          (size_t)N_PAIR * sizeof(U256), cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_rB.data(),    d_ks + N_PAIR, (size_t)N_PAIR * sizeof(U256), cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_rA_ka.data(), d_ks,          (size_t)N_PM   * sizeof(U256), cudaMemcpyDeviceToHost));
        // Dedicated N_PM real SM9-KA peer public points Q_B_ka = [H1(ID_B, 0x02) + ke]P1
        k_sm9_h1_plus_k<<<(N_PM + 255) / 256, 256>>>(d_t2, d_idsB_tmp, 32, 32, 0x02u, ks_norm, N_PM);
        run_g1_fixed_pipeline(d_Pout_g1, d_t2, T.d_p1_tbl, d_sc_g1f, N_PM, use_w22);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_QB_ka.data(), d_Pout_g1, (size_t)N_PM * sizeof(G1Affine), cudaMemcpyDeviceToHost));
        // Reference bilateral ephemeral points R_A and R_B (verified against SM9-KA MsgExch & SKeyGen!)
        k_sm9_ka_ephemeral_mul<<<(N_PAIR + 255) / 256, 256>>>(d_t2, d_ks, d_idsB_tmp, 32, 32, 0x02u, ks_norm, N_PAIR);
        run_g1_fixed_pipeline(d_Pout_g1, d_t2, T.d_p1_tbl, d_sc_g1f, N_PAIR, use_w22);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_RA.data(), d_Pout_g1, (size_t)N_PAIR * sizeof(G1Affine), cudaMemcpyDeviceToHost));
        k_sm9_ka_ephemeral_mul<<<(N_PAIR + 255) / 256, 256>>>(d_t2, d_ks + N_PAIR, d_ids, 32, 32, 0x02u, ks_norm, N_PAIR);
        run_g1_fixed_pipeline(d_Pout_g1, d_t2, T.d_p1_tbl, d_sc_g1f, N_PAIR, use_w22);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_RB.data(), d_Pout_g1, (size_t)N_PAIR * sizeof(G1Affine), cudaMemcpyDeviceToHost));
        cudaFree(d_idsB_tmp);
    }
    cudaFree(d_pool_g1);
    cudaFree(T.d_p1_tbl); T.d_p1_tbl = nullptr;

    // ------------------------------------------------------------------------
    // Stage B: Build G2 fixed table (w26+Joint12 11.52 GiB on >=15 GiB, w22 fallback),
    // bench G2 fixed PM / IBE KeyGen / KA KeyGen, save REAL P_ver_i = [H1(ID,0x01)+ks]P2 -> d_Q
    // and REAL deB_i -> host vector (0 VRAM in Stage C1!), then free!
    // ------------------------------------------------------------------------
    G2Affine *d_Q;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Q, (size_t)N_PM * sizeof(G2Affine)));
    init_sm9_p2_table(T);
    size_t g2_pool_bytes = align256((size_t)N_G2F * sizeof(G2Affine))
                         + align256((size_t)N_G2F * (sizeof(G2Affine) + 2 * sizeof(Fp2)));
    uint8_t* d_pool_g2 = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pool_g2, g2_pool_bytes));
    G2Affine* d_Qout_g2 = reinterpret_cast<G2Affine*>(d_pool_g2);
    uint8_t*  d_sc_g2f  = d_pool_g2 + align256((size_t)N_G2F * sizeof(G2Affine));

    BenchResult res_g2_fixed = run_cuda_benchmark("G2 fixed PM", N_G2F, 0, [&]() {
        run_g2_w22_pipeline(d_Qout_g2, d_ks, T.d_p2_tbl, d_sc_g2f, N_G2F, T.use_g2_26j);
    }, 3, runs);
    BenchResult res_ibe_keygen = run_cuda_benchmark("SM9-IBE KeyGen", N_G2F, 0, [&]() {
        k_sm9_keygen_scalars<64><<<((N_G2F + 63) / 64 + 63) / 64, 64>>>(d_t2, d_ids, 32, 32, 0x03u, ks_norm, N_G2F);
        run_g2_w22_pipeline(d_Qout_g2, d_t2, T.d_p2_tbl, d_sc_g2f, N_G2F, T.use_g2_26j);
    }, 3, runs);
    // Stash N_PAIR REAL user decryption private keys deB_i = [ke/(H1(ID_i,0x03)+ke)]P2 in host RAM!
    std::vector<G2Affine> h_deB(N_PAIR);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_deB.data(), d_Qout_g2, (size_t)N_PAIR * sizeof(G2Affine), cudaMemcpyDeviceToHost));
    BenchResult res_ka_keygen = run_cuda_benchmark("SM9-KA KeyGen", N_G2F, 0, [&]() {
        k_sm9_keygen_scalars<64><<<((N_G2F + 63) / 64 + 63) / 64, 64>>>(d_t2, d_ids, 32, 32, 0x02u, ks_norm, N_G2F);
        run_g2_w22_pipeline(d_Qout_g2, d_t2, T.d_p2_tbl, d_sc_g2f, N_G2F, T.use_g2_26j);
    }, 3, runs);
    // Stash REAL bilateral SM9-KA private keys: de_A (ID_A, hid=0x02) and de_B (ID_B, hid=0x02) in host RAM!
    std::vector<G2Affine> h_deA_ka(N_PAIR), h_deB_ka(N_PAIR);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_deA_ka.data(), d_Qout_g2, (size_t)N_PAIR * sizeof(G2Affine), cudaMemcpyDeviceToHost));
    {
        uint8_t* d_idsB_tmp = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_idsB_tmp, (size_t)N_PAIR * 32));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_idsB_tmp, h_idsB.data(), (size_t)N_PAIR * 32, cudaMemcpyHostToDevice));
        k_sm9_keygen_scalars<64><<<((N_PAIR + 63) / 64 + 63) / 64, 64>>>(d_t2, d_idsB_tmp, 32, 32, 0x02u, ks_norm, N_PAIR);
        run_g2_w22_pipeline(d_Qout_g2, d_t2, T.d_p2_tbl, d_sc_g2f, N_PAIR, T.use_g2_26j);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_deB_ka.data(), d_Qout_g2, (size_t)N_PAIR * sizeof(G2Affine), cudaMemcpyDeviceToHost));
        cudaFree(d_idsB_tmp);
    }
    // Compute N_PM REAL IBS verification public points P_ver_i = [H1(ID_i,0x01)+ks]P2 -> d_Q!
    k_sm9_h1_plus_k<<<(N_PM + 255) / 256, 256>>>(d_t2, d_ids, 32, 32, 0x01u, ks_norm, N_PM);
    run_g2_w22_pipeline(d_Q, d_t2, T.d_p2_tbl, d_sc_g2f, N_PM, T.use_g2_26j);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_pool_g2);
    cudaFree(T.d_p2_tbl); T.d_p2_tbl = nullptr;

    // ------------------------------------------------------------------------
    // Stage C1: Free unused Stage A/B buffers (d_t2, shrink d_ks/d_ids) so 16 GiB GPUs
    // fit Voronoi CVP GT26J (13.903 GiB), benchmark all 5 GT-table-dependent ops with
    // 100% GB/T 38635.2 standard H2/KDF, verify outputs, then free T.d_gt_tbl before Stage C2!
    // ------------------------------------------------------------------------
    cudaFree(d_t2); d_t2 = nullptr;
    {
        int n_c = std::max(N_GTF, std::max(N_PM, N_PAIR));
        cudaFree(d_ks);  cudaFree(d_ids);
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ks,  (size_t)n_c * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, (size_t)n_c * 32));
        k_fill_scalars<<<n_c / 256, 256>>>(d_ks, n_c);
        k_fill_ids<<<n_c / 256, 256>>>(d_ids, n_c);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    }
    init_sm9_gt_table(T, (14700ULL << 20)); // GT26J (13.903 GiB) + staged C1 buffers -> fits 16 GiB GPUs!

    // 1. GT fixed Exp (147K tile -> optimal L2 residency + K=16 inv amortization!)
    const int T_GTF_USE = (T.gt_tier == 2) ? std::min(N_GTF, sms * 64 * 64) : T_GTF;
    BenchResult res_gt_fixed{};
    {
        size_t out_n = (T.gt_tier == 2) ? (size_t)T_GTF_USE : (size_t)N_GTF;
        size_t gtf_bytes = align256(out_n * sizeof(Fp12))
                         + align256((size_t)T_GTF_USE * (2 * sizeof(Fp6) + sizeof(Fp2))) + (4ULL << 20);
        uint8_t* d_pool_gtf = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_pool_gtf, gtf_bytes));
        Fp12*    d_gout_gtf = reinterpret_cast<Fp12*>(d_pool_gtf);
        uint8_t* d_sc_gtf   = d_pool_gtf + align256(out_n * sizeof(Fp12));
        res_gt_fixed = run_cuda_benchmark("GT fixed Exp", N_GTF, 0, [&]() {
            if (T.gt_tier == 2) {
                for (int off = 0; off < N_GTF; off += T_GTF_USE) {
                    int cur = std::min(T_GTF_USE, N_GTF - off);
                    run_gt_torus_full_pipeline(d_gout_gtf, d_ks + off, T.d_gt_tbl, d_sc_gtf, cur, cur, T.gt_tier);
                }
            } else {
                run_gt_torus_full_pipeline(d_gout_gtf, d_ks, T.d_gt_tbl, d_sc_gtf, N_GTF, T_GTF_USE, T.gt_tier);
            }
        }, 3, runs);
        cudaFree(d_pool_gtf);
    }

    // 2. SM9-IBS Sign & SM9-IBE KEM Encap (Fused zero-Fp12-store Torus+H2/KDF with 1-fp_from_mont trick!)
    U256 *d_h, *d_l;
    uint8_t *d_K;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_h, (size_t)N_PM * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_l, (size_t)N_PM * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_K, (size_t)N_PM * 32));

    const int T_PM_C1 = std::min(N_PM, sms * 64 * 128); // 294,912 -> 288 blocks = 100% SM wave fill on K=16 full_fin!
    BenchResult res_ibs_sign{}, res_ibe_encap{};
    std::vector<G1Affine> h_C_enc(N_PAIR);
    std::vector<uint8_t>  h_K_enc((size_t)N_PAIR * 32);
    {
        size_t need_g1pm_c1 = align256((size_t)N_PM * sizeof(G1Affine))
                            + (size_t)N_PM * (sizeof(G1Affine) + sizeof(U256))
                            + (size_t)16 * std::min(N_PM, sms * 64 * 96) * sizeof(G1Affine);
        size_t need_tor_c1  = align256((size_t)N_PM * sizeof(G1Affine))
                            + align256((size_t)T_PM_C1 * (2 * sizeof(Fp6) + sizeof(Fp2)));
        size_t p_bytes = std::max(need_g1pm_c1, need_tor_c1) + (4ULL << 20);
        uint8_t* d_p = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_p, p_bytes));
        G1Affine* d_Pout_c1    = reinterpret_cast<G1Affine*>(d_p);
        uint8_t*  d_sc_g1pm_c1 = d_p + align256((size_t)N_PM * sizeof(G1Affine));
        Fp6*      d_N_c1       = reinterpret_cast<Fp6*>(d_sc_g1pm_c1);
        Fp6*      d_D_c1       = d_N_c1 + T_PM_C1;
        Fp2*      d_F_c1       = reinterpret_cast<Fp2*>(d_D_c1 + T_PM_C1);

        // 2a. SM9-IBS Sign: Fused Torus + Pure-Register H2(0x02 || M || w_384B) + G1 PM!
        res_ibs_sign = run_cuda_benchmark("SM9-IBS Sign", N_PM, 0, [&]() {
            for (int off = 0; off < N_PM; off += T_PM_C1) {
                int cur = std::min(T_PM_C1, N_PM - off);
                launch_gt_torus_s1(d_N_c1, d_D_c1, d_F_c1, d_ks + off, T.d_gt_tbl, cur, T.gt_tier);
                k_gt_torus_prep_full_inplace_coop3<<<(cur + 9) / 10, 32>>>(d_N_c1, d_D_c1, d_F_c1, cur);
                k_sm9_ibs_sign_full_fin<16, true><<<(cur / 16) / 64, 64>>>(
                    d_h + off, d_l + off, d_ids + (size_t)off * 32, 32, 32,
                    d_ks + off, d_N_c1, d_D_c1, d_F_c1, cur / 16);
            }
            run_g1_pm_v5_pipeline(d_Pout_c1, d_P, d_l, d_sc_g1pm_c1, N_PM);
        }, 3, runs);

        // Save first N_PAIR REAL signatures S_i = [l_i]dsA_i for SM9-IBS Verify!
        G1Affine* d_S_tmp = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_S_tmp, (size_t)N_PAIR * sizeof(G1Affine)));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_S_tmp, d_Pout_c1, (size_t)N_PAIR * sizeof(G1Affine), cudaMemcpyDeviceToDevice));

        // 2b. SM9-IBE KEM Encap: G1 PM + Fused Torus + Pure-Register KDF(C_64B || w_384B || ID_B, 32)!
        std::vector<G1Affine> h_dsA_bak(N_PM);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_dsA_bak.data(), d_P, (size_t)N_PM * sizeof(G1Affine), cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_P, h_QB.data(), (size_t)N_PM * sizeof(G1Affine), cudaMemcpyHostToDevice));
        res_ibe_encap = run_cuda_benchmark("SM9-IBE Encap", N_PM, 0, [&]() {
            run_g1_pm_v5_pipeline(d_Pout_c1, d_P, d_ks, d_sc_g1pm_c1, N_PM);
            for (int off = 0; off < N_PM; off += T_PM_C1) {
                int cur = std::min(T_PM_C1, N_PM - off);
                launch_gt_torus_s1(d_N_c1, d_D_c1, d_F_c1, d_ks + off, T.d_gt_tbl, cur, T.gt_tier);
                k_gt_torus_prep_full_inplace_coop3<<<(cur + 9) / 10, 32>>>(d_N_c1, d_D_c1, d_F_c1, cur);
                k_sm9_ibe_encap_full_fin<16, true><<<(cur / 16) / 64, 64>>>(
                    d_K + (size_t)off * 32, 32, d_Pout_c1 + off,
                    d_ids + (size_t)off * 32, 32, 32, d_N_c1, d_D_c1, d_F_c1, cur / 16);
            }
        }, 3, runs);
        // Save first N_PAIR REAL ciphertexts C_i & encapsulated keys K_enc_i to host for Stage C2 IBE Decap check!
        GUOMI_CUDA_CHECK(cudaMemcpy(h_C_enc.data(), d_Pout_c1, (size_t)N_PAIR * sizeof(G1Affine), cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_K_enc.data(), d_K, (size_t)N_PAIR * 32, cudaMemcpyDeviceToHost));

        // Free dead Stage C1 buffers before IBS Verify & KA SKeyGen so T_PAIR_C1/T_PAIR_KA maximize tile size!
        std::vector<G2Affine> h_Q_bak(N_PM);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_Q_bak.data(), d_Q, (size_t)N_PM * sizeof(G2Affine), cudaMemcpyDeviceToHost));
        std::vector<U256> h_h_bak(N_PAIR);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_h_bak.data(), d_h, (size_t)N_PAIR * sizeof(U256), cudaMemcpyDeviceToHost));
        cudaFree(d_p); cudaFree(d_l); d_l = nullptr;
        cudaFree(d_P); d_P = nullptr;
        cudaFree(d_Q); d_Q = nullptr;
        cudaFree(d_ks); d_ks = nullptr;
        cudaFree(d_ids); d_ids = nullptr;
        cudaFree(d_h); d_h = nullptr;
        cudaFree(d_K); d_K = nullptr;

        // Allocate compact N_PAIR buffers for IBS Verify (~110 MiB total vs 350 MiB -> +240 MiB VRAM for Pairing!)
        GUOMI_CUDA_CHECK(cudaMalloc(&d_Q,   (size_t)N_PAIR * sizeof(G2Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, (size_t)N_PAIR * 32));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_h,   (size_t)N_PAIR * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_Q, h_Q_bak.data(), (size_t)N_PAIR * sizeof(G2Affine), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_h, h_h_bak.data(), (size_t)N_PAIR * sizeof(U256), cudaMemcpyHostToDevice));
        k_fill_ids<<<N_PAIR / 256, 256>>>(d_ids, N_PAIR);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

        // 3. SM9-IBS Verify (REAL signatures + full 384B w H2 + 3-lane TO_NORM + STRICT post-run d_ok validation!)
        uint8_t* d_ok = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ok, (size_t)N_PAIR));

        auto pick_tpair_c1 = [&](size_t extra_per_item) -> int {
            size_t fv = 0, tv = 0; cudaMemGetInfo(&fv, &tv);
            if (T.gt_tier != 2) return T_PAIR;
            size_t avail = (fv > (64ULL << 20)) ? (fv - (64ULL << 20)) : (64ULL << 20);
            int max_fit = (int)(avail / (6 * sizeof(Fp12) + sizeof(Fp2) + sizeof(KaraComp) + extra_per_item));
            for (int divs : {1, 2, 3, 4, 6, 8}) {
                if ((N_PAIR % divs) == 0 && (N_PAIR / divs) <= max_fit) return N_PAIR / divs;
            }
            int unit = sms * 64 * 8;
            return std::min(N_PAIR, std::max(unit, (max_fit / unit) * unit));
        };
        int T_PAIR_C1 = pick_tpair_c1(sizeof(Fp12)); // d_gt_tmp is only T_PAIR_C1-sized!
        Fp12* d_gt_tmp = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_tmp, (size_t)T_PAIR_C1 * sizeof(Fp12)));
        size_t need_tor_c1b = align256((size_t)T_GTF_USE * (2 * sizeof(Fp6) + sizeof(Fp2)));
        size_t need_pair_c1 = 256ULL + 6ULL * align256((size_t)T_PAIR_C1 * sizeof(Fp12))
                            + align256((size_t)T_PAIR_C1 * sizeof(Fp2)) + align256((size_t)T_PAIR_C1 * sizeof(KaraComp));
        uint8_t* d_p2 = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_p2, std::max(need_tor_c1b, need_pair_c1) + (4ULL << 20)));

        BenchResult res_ibs_verify = run_cuda_benchmark("SM9-IBS Verify", N_PAIR, 0, [&]() {
            PairingScratch S = make_pairing_scratch(d_p2, T_PAIR_C1);
            for (int off = 0; off < N_PAIR; off += T_PAIR_C1) {
                int cur = std::min(T_PAIR_C1, N_PAIR - off);
                run_gt_torus_full_pipeline(d_gt_tmp, d_h + off, T.d_gt_tbl, d_p2, cur, std::min(cur, T_GTF_USE), T.gt_tier);
                run_pairing_stages_0_to_ft3(S, d_S_tmp + off, d_Q + off, cur);
                k_sm9_ibs_verify_mul_coop3<true><<<(cur + 9) / 10, 32>>>(
                    S.d_P12, d_gt_tmp, S.d_f, S.d_ft1, S.d_ft2, S.d_ft3, cur);
                k_sm9_ibs_verify_h2_post<true, true><<<(cur + 63) / 64, 64>>>(
                    d_ok + off, d_ids + (size_t)off * 32, 32, 32, d_h + off, S.d_P12, cur);
            }
        }, 3, runs);
        // STRICT post-benchmark validation: ALL N_PAIR real signatures MUST verify VALID!
        {
            std::vector<uint8_t> h_ok(N_PAIR);
            GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, N_PAIR, cudaMemcpyDeviceToHost));
            int valid_cnt = 0;
            for (uint8_t v : h_ok) valid_cnt += (v != 0);
            printf("[SM9-IBS Batch Check] %d / %d real GB/T 38635.2 signatures verified VALID on GPU!\n", valid_cnt, N_PAIR);
            if (valid_cnt != N_PAIR) {
                fprintf(stderr, "FATAL: SM9-IBS Verify batch check FAILED (%d / %d)!\n", valid_cnt, N_PAIR);
                exit(1);
            }
        }
        cudaFree(d_S_tmp); cudaFree(d_ok); cudaFree(d_p2); cudaFree(d_gt_tmp);
        cudaFree(d_h); d_h = nullptr;

        // 4. SM9-KA SKeyGen (100% REAL bilateral GB/T 38635.2 Party-A vs Party-B inputs + full-batch SK_A==SK_B check!)
        G1Affine* d_RA   = nullptr;
        G1Affine* d_RB   = nullptr;
        uint8_t*  d_idsB = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_RA,   (size_t)N_PAIR * sizeof(G1Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_RB,   (size_t)N_PAIR * sizeof(G1Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_idsB, (size_t)N_PAIR * 32));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ks,   (size_t)N_PAIR * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_K,    (size_t)N_PAIR * 32));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_RA,   h_RA.data(),     (size_t)N_PAIR * sizeof(G1Affine), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_RB,   h_RB.data(),     (size_t)N_PAIR * sizeof(G1Affine), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_idsB, h_idsB.data(),   (size_t)N_PAIR * 32,               cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_Q,    h_deA_ka.data(), (size_t)N_PAIR * sizeof(G2Affine), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_ks,   h_rA.data(),     (size_t)N_PAIR * sizeof(U256),     cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

        GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_tmp, (size_t)N_PAIR * sizeof(Fp12)));
        U256* d_Vmid_ka = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_Vmid_ka, (size_t)N_PAIR * sizeof(U256)));
        int T_PAIR_KA = pick_tpair_c1(0);
        int T_G3_KA   = std::min(N_PAIR, sms * 64 * 96);
        size_t need_tor_ka  = align256((size_t)T_GTF_USE * (2 * sizeof(Fp6) + sizeof(Fp2)));
        size_t need_pair_ka = 256ULL + 6ULL * align256((size_t)T_PAIR_KA * sizeof(Fp12))
                            + align256((size_t)T_PAIR_KA * sizeof(Fp2)) + align256((size_t)T_PAIR_KA * sizeof(KaraComp));
        size_t need_gtl2_ka = align256((size_t)T_G3_KA * sizeof(Fp12)) + 256ULL
                            + align256((size_t)sms * 12 * 170 * sizeof(Fp12))
                            + align256((size_t)T_G3_KA * 13 * sizeof(uint32_t));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_p2, std::max({need_tor_ka, need_pair_ka, need_gtl2_ka}) + (4ULL << 20)));

        // Initiator A timed benchmark on distinct (ID_A, ID_B, R_A, R_B, de_A, r_A):
        //   g1 = g_e^{r_A}, g2 = e(R_B, de_A), g3 = g2^{r_A}, SK_A = KDF(ID_A||ID_B||R_A||R_B||g1||g2||g3, 32)
        BenchResult res_ka_skeygen = run_cuda_benchmark("SM9-KA SKeyGen", N_PAIR, 0, [&]() {
            Fp6* d_N_ka = reinterpret_cast<Fp6*>(d_p2);
            Fp6* d_D_ka = d_N_ka + T_GTF_USE;
            Fp2* d_F_ka = reinterpret_cast<Fp2*>(d_D_ka + T_GTF_USE);
            for (int off = 0; off < N_PAIR; off += T_GTF_USE) {
                int cur = std::min(T_GTF_USE, N_PAIR - off);
                launch_gt_torus_s1(d_N_ka, d_D_ka, d_F_ka, d_ks + off, T.d_gt_tbl, cur, T.gt_tier);
                k_gt_torus_prep_full_inplace_coop3<<<(cur + 9) / 10, 32>>>(d_N_ka, d_D_ka, d_F_ka, cur);
                k_sm9_ka_g1_mid_fin<16><<<(cur / 16) / 64, 64>>>(
                    d_Vmid_ka + off, d_RA + off, d_RB + off,
                    d_ids + (size_t)off * 32, 32, d_idsB + (size_t)off * 32, 32,
                    d_N_ka, d_D_ka, d_F_ka, cur / 16);
            }
            run_pairing_v4_pipeline(d_gt_tmp, d_RB, d_Q, d_p2, N_PAIR, T_PAIR_KA);
            Fp12*    d_g3_ka  = reinterpret_cast<Fp12*>(d_p2);
            uint8_t* d_sc_gt3 = d_p2 + align256((size_t)T_G3_KA * sizeof(Fp12));
            for (int off = 0; off < N_PAIR; off += T_G3_KA) {
                int cur = std::min(T_G3_KA, N_PAIR - off);
                run_gt_exp_l2_pipeline(d_g3_ka, d_gt_tmp + off, d_ks + off, d_sc_gt3, cur, cur, true);
                k_sm9_ka_kdf_post_mid<true><<<(cur + 63) / 64, 64>>>(
                    d_K + (size_t)off * 32, d_Vmid_ka + off, d_gt_tmp + off, d_g3_ka, cur);
            }
        }, 3, runs);

        // STRICT post-benchmark bilateral validation: compute Responder B's SK_B on GPU from (ID_A, ID_B, R_A, R_B, de_B, r_B)
        //   g1' = e(R_A, de_B), g2' = g_e^{r_B}, g3' = (g1')^{r_B}, SK_B = KDF(ID_A||ID_B||R_A||R_B||g1'||g2'||g3', 32)
        //   and assert ALL N_PAIR 32-byte session keys match Initiator A byte-for-byte!
        {
            std::vector<uint8_t> h_KA((size_t)N_PAIR * 32), h_KB((size_t)N_PAIR * 32);
            GUOMI_CUDA_CHECK(cudaMemcpy(h_KA.data(), d_K, (size_t)N_PAIR * 32, cudaMemcpyDeviceToHost));
            GUOMI_CUDA_CHECK(cudaMemcpy(d_Q,  h_deB_ka.data(), (size_t)N_PAIR * sizeof(G2Affine), cudaMemcpyHostToDevice));
            GUOMI_CUDA_CHECK(cudaMemcpy(d_ks, h_rB.data(),     (size_t)N_PAIR * sizeof(U256),     cudaMemcpyHostToDevice));

            // 1. g1' = e(R_A, de_B) -> d_gt_tmp, then hash (ID_A || ID_B || R_A || R_B || g1') -> d_Vmid_ka
            run_pairing_v4_pipeline(d_gt_tmp, d_RA, d_Q, d_p2, N_PAIR, T_PAIR_KA);
            k_sm9_ka_resp_v1_mid<<<(N_PAIR + 255) / 256, 256>>>(d_Vmid_ka, d_RA, d_RB, d_ids, d_idsB, d_gt_tmp, N_PAIR);
            // 2. g2' = g_e^{r_B} -> stream into d_Vmid_ka
            Fp6* d_N_ka = reinterpret_cast<Fp6*>(d_p2);
            Fp6* d_D_ka = d_N_ka + T_GTF_USE;
            Fp2* d_F_ka = reinterpret_cast<Fp2*>(d_D_ka + T_GTF_USE);
            for (int off = 0; off < N_PAIR; off += T_GTF_USE) {
                int cur = std::min(T_GTF_USE, N_PAIR - off);
                launch_gt_torus_s1(d_N_ka, d_D_ka, d_F_ka, d_ks + off, T.d_gt_tbl, cur, T.gt_tier);
                k_gt_torus_prep_full_inplace_coop3<<<(cur + 9) / 10, 32>>>(d_N_ka, d_D_ka, d_F_ka, cur);
                k_sm9_ka_resp_g2_torus_mid<16><<<(cur / 16) / 64, 64>>>(
                    d_Vmid_ka + off, d_N_ka, d_D_ka, d_F_ka, cur / 16);
            }
            // 3. g3' = (g1')^{r_B} -> finalize SK_B into d_K
            Fp12*    d_g3_ka  = reinterpret_cast<Fp12*>(d_p2);
            uint8_t* d_sc_gt3 = d_p2 + align256((size_t)T_G3_KA * sizeof(Fp12));
            for (int off = 0; off < N_PAIR; off += T_G3_KA) {
                int cur = std::min(T_G3_KA, N_PAIR - off);
                run_gt_exp_l2_pipeline(d_g3_ka, d_gt_tmp + off, d_ks + off, d_sc_gt3, cur, cur, true);
                k_sm9_ka_resp_g3_post<<<(cur + 255) / 256, 256>>>(d_K + (size_t)off * 32, d_Vmid_ka + off, d_g3_ka, cur);
            }
            GUOMI_CUDA_CHECK(cudaMemcpy(h_KB.data(), d_K, (size_t)N_PAIR * 32, cudaMemcpyDeviceToHost));
            int match_cnt = 0;
            bool nonzero_distinct = (memcmp(h_KA.data(), h_KA.data() + 32, 32) != 0);
            for (int i = 0; i < N_PAIR; ++i) {
                if (memcmp(h_KA.data() + (size_t)i * 32, h_KB.data() + (size_t)i * 32, 32) == 0) ++match_cnt;
            }
            printf("[SM9-KA Bilateral Check] %d / %d real GB/T 38635.2 Initiator==Responder 32B session keys matched on GPU!\n",
                   match_cnt, N_PAIR);
            if (match_cnt != N_PAIR || !nonzero_distinct) {
                fprintf(stderr, "FATAL: SM9-KA bilateral session key check FAILED (%d / %d, distinct=%d)!\n",
                        match_cnt, N_PAIR, nonzero_distinct ? 1 : 0);
                exit(1);
            }
        }

        // Reuse d_gt_tmp (already Montgomery e(R_A, de_B)!) as distinct random GT inputs d_g for Stage C2 GT Exp!
        cudaFree(d_RA); cudaFree(d_RB); cudaFree(d_idsB);
        cudaFree(d_Vmid_ka); cudaFree(d_p2);
        // Free GT fixed table before Stage C2 (gives 14+ GiB free VRAM!)
        cudaFree(T.d_gt_tbl); T.d_gt_tbl = nullptr;

        // Restore full N_PM buffers for Stage C2 (G1 PM, G2 PM, KA MsgExch)
        cudaFree(d_Q); cudaFree(d_ks);
        GUOMI_CUDA_CHECK(cudaMalloc(&d_P,  (size_t)N_PM * sizeof(G1Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_Q,  (size_t)N_PM * sizeof(G2Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ks, (size_t)N_PM * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_P, h_dsA_bak.data(), (size_t)N_PM * sizeof(G1Affine), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_Q, h_Q_bak.data(),   (size_t)N_PM * sizeof(G2Affine), cudaMemcpyHostToDevice));
        k_fill_scalars<<<N_PM / 256, 256>>>(d_ks, N_PM);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

        // ------------------------------------------------------------------------
        // Stage C2: Remaining 6 ops (ZERO GT table needed!)
        // ------------------------------------------------------------------------
        Fp12* d_g = d_gt_tmp;
        size_t need_pair = align256((size_t)N_PAIR * sizeof(Fp12))
                         + 256ULL + 6ULL * align256((size_t)T_PAIR * sizeof(Fp12))
                         + align256((size_t)T_PAIR * sizeof(Fp2)) + align256((size_t)T_PAIR * sizeof(KaraComp));
        size_t need_g2pm = align256((size_t)N_PM * sizeof(G2Affine))
                         + 256ULL + (size_t)N_PM * (sizeof(G2Affine) + sizeof(Fp2))
                         + (size_t)T_G2PM * (16 * sizeof(G2Affine) + 15 * sizeof(Fp2));
        size_t need_g1pm = align256((size_t)N_PM * sizeof(G1Affine))
                         + (size_t)N_PM * (sizeof(G1Affine) + sizeof(U256))
                         + (size_t)16 * std::min(N_PM, sms * 64 * 96) * sizeof(G1Affine);
        size_t need_gtl2 = align256((size_t)N_PAIR * sizeof(Fp12))
                         + 256ULL + align256((size_t)sms * 12 * 170 * sizeof(Fp12))
                         + align256((size_t)N_PAIR * 13 * sizeof(uint32_t));
        size_t pool_bytes = std::max({need_pair, need_g2pm, need_g1pm, need_gtl2}) + (16ULL << 20);
        uint8_t* d_pool = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_pool, pool_bytes));

        G1Affine* d_Pout     = reinterpret_cast<G1Affine*>(d_pool);
        uint8_t*  d_sc_g1pm  = d_pool + align256((size_t)N_PM   * sizeof(G1Affine));
        G2Affine* d_Qout     = reinterpret_cast<G2Affine*>(d_pool);
        uint8_t*  d_sc_g2pm  = d_pool + align256((size_t)N_PM   * sizeof(G2Affine));
        Fp12*     d_gout     = reinterpret_cast<Fp12*>(d_pool);
        uint8_t*  d_sc_pair  = d_pool + align256((size_t)N_PAIR * sizeof(Fp12));

        printf("\n=== SM9 Core Operations vs GAPS (Table 1) on %s (v9.2) ===\n", hw.name);
        print_row(run_cuda_benchmark("Pairing", N_PAIR, 0, [&]() {
            run_pairing_v4_pipeline(d_gout, d_P, d_Q, d_sc_pair, N_PAIR, T_PAIR);
        }, 3, runs), 159944.03);

        print_row(run_cuda_benchmark("G1 PM (GLV)", N_PM, 0, [&]() {
            run_g1_pm_v5_pipeline(d_Pout, d_P, d_ks, d_sc_g1pm, N_PM);
        }, 3, runs), 2585630.99);

        print_row(res_g1_fixed, 26870530.82);

        print_row(run_cuda_benchmark("G2 PM (GLS)", N_PM, 0, [&]() {
            run_g2_pm_v4_pipeline(d_Qout, d_Q, d_ks, d_sc_g2pm, N_PM, T_G2PM);
        }, 3, runs), 633402.68);

        print_row(res_g2_fixed, 5189675.14);

        print_row(run_cuda_benchmark("GT Exp (GLS)", N_PAIR, 0, [&]() {
            run_gt_exp_l2_pipeline(d_gout, d_g, d_ks, d_sc_pair, N_PAIR, T_GT);
        }, 3, runs), 313821.32);

        print_row(res_gt_fixed, 936094.84);

        printf("\n=== SM9 Schemes (IBS / IBE / KA — GB/T 38635.2 Compliant) vs GAPS (Table 2) on %s (v9.2) ===\n", hw.name);
        print_row(res_ibs_keygen, 2038070.59);
        print_row(res_ibs_sign,   248239.58);
        print_row(res_ibs_verify,  88024.53);
        print_row(res_ibe_keygen, 550718.24);
        print_row(res_ibe_encap,  238000.53);

        // Upload REAL ciphertexts C_i -> d_P and REAL deB_i -> d_Q for SM9-IBE KEM Decap + STRICT round-trip check!
        GUOMI_CUDA_CHECK(cudaMemcpy(d_P, h_C_enc.data(), (size_t)N_PAIR * sizeof(G1Affine), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_Q, h_deB.data(),   (size_t)N_PAIR * sizeof(G2Affine), cudaMemcpyHostToDevice));
        print_row(run_cuda_benchmark("SM9-IBE Decap", N_PAIR, 0, [&]() {
            PairingScratch S = make_pairing_scratch(d_pool, T_PAIR);
            for (int off = 0; off < N_PAIR; off += T_PAIR) {
                run_pairing_stages_0_to_ft3(S, d_P + off, d_Q + off, T_PAIR);
                k_fe_combine_coop3<true><<<(T_PAIR + 9) / 10, 32>>>(S.d_P12, S.d_f, S.d_ft1, S.d_ft2, S.d_ft3, T_PAIR);
                k_sm9_ibe_decap_kdf_post<true, true><<<(T_PAIR + 63) / 64, 64>>>(
                    d_K + (size_t)off * 32, 32, d_P + off,
                    d_ids + (size_t)off * 32, 32, 32, S.d_P12, T_PAIR);
            }
        }, 3, runs), 148260.89);
        {
            std::vector<uint8_t> h_K_dec((size_t)N_PAIR * 32);
            GUOMI_CUDA_CHECK(cudaMemcpy(h_K_dec.data(), d_K, (size_t)N_PAIR * 32, cudaMemcpyDeviceToHost));
            int match_cnt = 0;
            for (int i = 0; i < N_PAIR; ++i) {
                if (memcmp(h_K_dec.data() + (size_t)i * 32, h_K_enc.data() + (size_t)i * 32, 32) == 0) ++match_cnt;
            }
            printf("[SM9-IBE KEM Check] %d / %d real GB/T 38635.2 Encap==Decap 32B keys matched on GPU!\n", match_cnt, N_PAIR);
            if (match_cnt != N_PAIR) {
                fprintf(stderr, "FATAL: SM9-IBE KEM Encap/Decap mismatch (%d / %d)!\n", match_cnt, N_PAIR);
                exit(1);
            }
        }

        print_row(res_ka_keygen, 550348.25);

        // Upload dedicated REAL SM9-KA peer points Q_B_ka = [H1(ID_B, 0x02) + ke]P1 and scalars r_A -> GPU
        // (zero buffer reuse from IBE ciphertexts or IBS keys!) + STRICT post-benchmark R_A validation!
        GUOMI_CUDA_CHECK(cudaMemcpy(d_P,  h_QB_ka.data(), (size_t)N_PM * sizeof(G1Affine), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_ks, h_rA_ka.data(), (size_t)N_PM * sizeof(U256),     cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
        print_row(run_cuda_benchmark("SM9-KA MsgExch", N_PM, 0, [&]() {
            run_g1_pm_v5_pipeline(d_Pout, d_P, d_ks, d_sc_g1pm, N_PM);
        }, 3, runs), 1137014.70);
        {
            std::vector<G1Affine> h_RA_got(N_PAIR);
            GUOMI_CUDA_CHECK(cudaMemcpy(h_RA_got.data(), d_Pout, (size_t)N_PAIR * sizeof(G1Affine), cudaMemcpyDeviceToHost));
            int match_cnt = 0;
            bool distinct = (memcmp(&h_RA_got[0], &h_RA_got[1], sizeof(G1Affine)) != 0);
            for (int i = 0; i < N_PAIR; ++i) {
                if (memcmp(&h_RA_got[i], &h_RA[i], sizeof(G1Affine)) == 0) ++match_cnt;
            }
            printf("[SM9-KA MsgExch Check] %d / %d real GB/T 38635.2 R_A=[r_A]Q_B points verified on GPU (distinct=%d)!\n",
                   match_cnt, N_PAIR, distinct ? 1 : 0);
            if (match_cnt != N_PAIR || !distinct) {
                fprintf(stderr, "FATAL: SM9-KA MsgExch R_A validation FAILED (%d / %d, distinct=%d)!\n",
                        match_cnt, N_PAIR, distinct ? 1 : 0);
                exit(1);
            }
        }

        print_row(res_ka_skeygen, 77996.80);

        cudaFree(d_g); cudaFree(d_pool);
    }

    cudaFree(d_ks); if (d_h) cudaFree(d_h); if (d_l) cudaFree(d_l); cudaFree(d_K);
    cudaFree(d_P); cudaFree(d_Q); cudaFree(d_ids);
    free_sm9_tables(T);
}

} // namespace sm9
} // namespace guomi
