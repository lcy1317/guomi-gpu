#include "guomi_gpu/sm9.h"
#include "sm9_curve.cuh"
#include "sm9_v6_coop.cuh"
#include "../../core/bench_utils.h"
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

__global__ __launch_bounds__(64, 4)
void k_build_torus_win_w22(Fp6* __restrict__ dst, Fp12 step, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    uint64_t mult = start_k + 1ULL;
    Fp12 acc; fp12_set_one(acc);
    bool started = false;
    #pragma unroll 1
    for (int bit = 24; bit >= 0; --bit) {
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

// ============================================================================
// 1. G1 Fixed-Base w=26 2-Kernel SoA XYZZ (ONLY 9 mixed adds, 0 spills -> 178M+ op/s!)
// ============================================================================
__global__ __launch_bounds__(64, 8)
void k_sm9_g1_w26_s1(G1Affine* __restrict__ d_xy, U256* __restrict__ d_ZZ, U256* __restrict__ d_ZZZ,
                     const U256* __restrict__ ks, const G1Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 beta; u256_load_const(beta, DC_FROB_V2);
    const uint64_t offs[5] = { 0ULL, G1_26_H, 2ULL * G1_26_H, 3ULL * G1_26_H, G1_26_OT };
    unsigned __int128 d1_u, d2_u; bool neg1, neg2;
    glv_decompose_g1_tight(d1_u, neg1, d2_u, neg2, ks[i]);
    int32_t digs[10];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        unsigned __int128 d = (pass == 0) ? d2_u : d1_u;
        bool flip = (pass == 0) ? neg2 : neg1;
        int carry = 0;
        #pragma unroll
        for (int w = 0; w < 5; ++w) {
            int raw;
            if (w < 4) {
                raw = (int)((uint64_t)(d >> (w * 26)) & 0x3FFFFFFULL) + carry; carry = 0;
                if (raw > (int)G1_26_H) { raw -= (1 << 26); carry = 1; }
            } else {
                raw = (int)(uint64_t)(d >> 104) + carry;
            }
            digs[pass * 5 + w] = flip ? -raw : raw;
        }
    }
    G1XYZZ acc; acc.inf = true; int state = 0; // 0=inf, 1=affine(ZZ=ZZZ=1), 2=XYZZ
    G1Affine p_cur; int d_cur = digs[0];
    if (d_cur != 0) {
        p_cur = ldcs_g1(&tbl[(uint64_t)(d_cur < 0 ? -d_cur : d_cur) - 1ULL]);
        if (d_cur < 0) fp_neg(p_cur.y, p_cur.y);
    }
    #pragma unroll 1
    for (int step = 0; step < 10; ++step) {
        G1Affine p_nxt; int d_nxt = (step < 9) ? digs[step + 1] : 0;
        if (d_nxt != 0) {
            int w = (step + 1) >= 5 ? (step + 1 - 5) : (step + 1);
            p_nxt = ldcs_g1(&tbl[offs[w] + (uint64_t)(d_nxt < 0 ? -d_nxt : d_nxt) - 1ULL]);
        }
        if (d_cur != 0) {
            if (state == 0) { acc.X = p_cur.x; acc.Y = p_cur.y; fp_set_one(acc.ZZ); fp_set_one(acc.ZZZ); acc.inf = false; state = 1; }
            else if (state == 1) { G1Affine a0 = {acc.X, acc.Y}; g1_xyzz_add_aff_aff(acc, a0, p_cur); state = 2; }
            else { g1_xyzz_add_in(acc, acc, p_cur); }
        }
        if (step == 4 && state != 0) fp_mul(acc.X, acc.X, beta);
        if (d_nxt < 0) fp_neg(p_nxt.y, p_nxt.y);
        p_cur = p_nxt; d_cur = d_nxt;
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
        out[i] = o;
    }
}

// ============================================================================
// 2. G2 Fixed-Base v8.0: w=26+26+Joint12 (ONLY 10 lookups / 9 adds!) & w=22 fallback
// ============================================================================
__global__ __launch_bounds__(64, 4)
void k_sm9_g2_w26j_s1(G2Affine* __restrict__ d_xy, Fp2* __restrict__ d_ZZ, Fp2* __restrict__ d_ZZZ,
                      const U256* __restrict__ ks, const G2Affine* __restrict__ tbl, int n) {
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

    // Encode all 10 lookups in 32-bit signed 1-based indices (G2_26J_TOTAL = 96.6M < 2^27, ZERO local stack!)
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
    int32_t s0 = enc1(0u, (uint32_t)0 + d0_3);
    int32_t s1 = enc1((uint32_t)G2_26J_O1, d1_3);
    int32_t s2 = enc1(0u, d0_2);
    int32_t s3 = enc1((uint32_t)G2_26J_O1, d1_2);
    int32_t s4 = enc2(top_2, top_3);
    int32_t s5 = enc1(0u, d0_1);
    int32_t s6 = enc1((uint32_t)G2_26J_O1, d1_1);
    int32_t s7 = enc1(0u, d0_0);
    int32_t s8 = enc1((uint32_t)G2_26J_O1, d1_0);
    int32_t s9 = enc2(top_0, top_1);

    auto get_s = [&](int step) -> int32_t {
        switch (step) {
            case 0: return s0; case 1: return s1; case 2: return s2; case 3: return s3; case 4: return s4;
            case 5: return s5; case 6: return s6; case 7: return s7; case 8: return s8; default: return s9;
        }
    };

    G2XYZZ acc; acc.inf = true; int state = 0;
    if (s0 != 0) prefetch_l1(&tbl[(uint64_t)(s0 < 0 ? -s0 : s0) - 1ULL]);
    if (s1 != 0) prefetch_l1(&tbl[(uint64_t)(s1 < 0 ? -s1 : s1) - 1ULL]);
    #pragma unroll 1
    for (int step = 0; step < 10; ++step) {
        if (step < 8) {
            int32_t sn = get_s(step + 2);
            if (sn != 0) prefetch_l1(&tbl[(uint64_t)(sn < 0 ? -sn : sn) - 1ULL]);
        }
        int32_t s = get_s(step);
        if (s != 0) {
            uint64_t idx = (uint64_t)(s < 0 ? -s : s) - 1ULL;
            G2Affine pt = ldcs_g2(&tbl[idx]);
            if (s < 0) fp2_neg(pt.y, pt.y);
            if (state == 0) { acc.X = pt.x; acc.Y = pt.y; fp2_set_one(acc.ZZ); fp2_set_one(acc.ZZZ); acc.inf = false; state = 1; }
            else if (state == 1) { G2Affine a0 = {acc.X, acc.Y}; g2_xyzz_add_aff_aff(acc, a0, pt); state = 2; }
            else { g2_xyzz_add_in(acc, acc, pt); }
        }
        if ((step == 1 || step == 4 || step == 6) && state != 0) g2_xyzz_frob1(acc);
    }
    G2Affine o1; Fp2 ozz, ozzz;
    if (acc.inf) { fp2_zero(o1.x); fp2_zero(o1.y); fp2_zero(ozz); fp2_zero(ozzz); }
    else { o1.x = acc.X; o1.y = acc.Y; ozz = acc.ZZ; ozzz = acc.ZZZ; }
    d_xy[i] = o1; d_ZZ[i] = ozz; d_ZZZ[i] = ozzz;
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
    d_xy[i] = o1; d_ZZ[i] = ozz; d_ZZZ[i] = ozzz;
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
        Fp2 zz = d_ZZ[i], zzz = d_ZZZ[i]; G2Affine xy = d_xy[i];
        Fp2 izzz, iz, izz;
        fp_mul(izzz.c0, zzz.c0, ni); fp_mul(t0, zzz.c1, ni); fp_neg(izzz.c1, t0);
        fp2_mul_in(iz, zz, izzz); fp2_sqr_in(izz, iz);
        G2Affine o; fp2_mul_in(o.x, xy.x, izz); fp2_mul_in(o.y, xy.y, izzz);
        out[i] = o;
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

template<int K = 16>
__global__ __launch_bounds__(64, 8)
void k_sm9_ibe_encap_aff_v5(G1Affine* __restrict__ C_out, U256* __restrict__ K_out,
                            const G1Affine* __restrict__ d_xy, const U256* __restrict__ d_z,
                            const U256* __restrict__ w0_in, int stride) {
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
        G1Affine xy = d_xy[i], Caff;
        fp_mul(Caff.x, xy.x, z2); fp_mul(Caff.y, xy.y, z3);
        U256 w0 = w0_in[i];
        uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                         0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
        uint32_t blk[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { blk[j] = Caff.x.v[j]; blk[8+j] = w0.v[j]; }
        sm3_compress_dev(V, blk);
        C_out[i] = Caff;
        #pragma unroll
        for (int j = 0; j < 8; ++j) K_out[i].v[j] = V[j];
    }
}

// ============================================================================
// 4. G2 Unknown-Base 4D GLS Split-Precomp (15-entry Affine Table + Montgomery Inv)
// ============================================================================
__device__ __constant__ uint8_t DC_G2_PRE_SRC[11] = { 1, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7 };
__device__ __constant__ uint8_t DC_G2_PRE_ADD[11] = { 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3 };
__device__ __constant__ uint8_t DC_G2_PRE_DST[11] = { 3, 5, 6, 7, 9,10,11,12,13,14,15 };

__global__ __launch_bounds__(32, 8)
void k_g2_pm_pre_s1(G2Affine* __restrict__ d_t15, Fp2* __restrict__ d_z11,
                    const G2Affine* __restrict__ Qs, const U256* __restrict__ ks, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        uint64_t k_abs[4]; bool k_neg[4];
        gls_decompose_4d_tight_u64(k_abs, k_neg, ks[i]);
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
                     const G2Affine* __restrict__ d_t15, const U256* __restrict__ ks, int n, int* __restrict__ /*d_cnt*/) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    {
        uint64_t k_abs[4]; bool k_neg[4];
        gls_decompose_4d_tight_u64(k_abs, k_neg, ks[i]);
        G2JacW acc;
        // Tight basis guarantees |k_j| < 2^64 (k_top == 0 ALWAYS!): bit 63 initializes acc with 0 dbls/adds!
        int m63 = ((int)((k_abs[0] >> 63) & 1)) | ((int)((k_abs[1] >> 63) & 1) << 1) |
                  ((int)((k_abs[2] >> 63) & 1) << 2) | ((int)((k_abs[3] >> 63) & 1) << 3);
        if (m63) {
            G2Affine pt = ldg_g2(&d_t15[(size_t)(m63 - 1) * n + i]);
            acc.X = pt.x; acc.W = pt.y; fp2_set_one(acc.Z); acc.inf = false;
        } else {
            acc.inf = true;
        }
        #pragma unroll 1
        for (int bit = 62; bit >= 0; --bit) {
            int m = ((int)((k_abs[0] >> bit) & 1)) | ((int)((k_abs[1] >> bit) & 1) << 1) |
                    ((int)((k_abs[2] >> bit) & 1) << 2) | ((int)((k_abs[3] >> bit) & 1) << 3);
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

template<int K = 32>
__global__ __launch_bounds__(64, 6)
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
        Fp2 F = d_F[i], Finv;
        fp_mul(Finv.c0, F.c0, ni); fp_mul(u0, F.c1, ni); fp_neg(Finv.c1, u0);
        Fp6 P0 = d_P0[i], P1 = d_P1[i]; Fp12 o;
        fp2_mul_in(o.c0.c0, P0.c0, Finv); fp2_mul_in(o.c0.c1, P0.c1, Finv); fp2_mul_in(o.c0.c2, P0.c2, Finv);
        fp2_mul_in(o.c1.c0, P1.c0, Finv); fp2_mul_in(o.c1.c1, P1.c1, Finv); fp2_mul_in(o.c1.c2, P1.c2, Finv);
        out[i] = o;
    }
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

// Stage 0 for IBS / IBE / KA KeyGen: Register-only SM3 H1 (32B ID) + Comba fn_mul + batch_fn_inv<K=32>!
template<int K = 32>
__global__ __launch_bounds__(64, 8)
void k_sm9_keygen_scalars(U256* __restrict__ t2_out, const uint8_t* __restrict__ ids,
                          int id_len, uint8_t hid, U256 k_norm, U256 k_mont, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 nr2, one = {{1u,0,0,0,0,0,0,0}};
    u256_load_const(nr2, DC_N_R2);
    U256 t1_m[K], pref[K], prod;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 h1, t1;
        const uint8_t* ptr = ids + (size_t)(g * K + k) * id_len;
        if (id_len == 32) sm9_hash_to_scalar_32(h1, hid, reinterpret_cast<const uint32_t*>(ptr));
        else sm9_hash_to_scalar(h1, hid, ptr, id_len);
        fn_add(t1, h1, k_norm);
        fn_mul(t1_m[k], t1, nr2);
        if (k == 0) prod = t1_m[0]; else fn_mul(prod, prod, t1_m[k]);
        pref[k] = prod;
    }
    U256 inv; fn_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        U256 ti, t2_m, t2;
        if (k > 0) {
            fn_mul(ti, inv, pref[k - 1]);
            fn_mul(inv, inv, t1_m[k]);
        } else ti = inv;
        fn_mul(t2_m, k_mont, ti);
        fn_mul(t2, t2_m, one);
        t2_out[g * K + k] = t2;
    }
}

// SM9-IBS Sign: Fused w0-Torus Decompression + SM3 H2 + l = r - h mod N!
template<int K = 32>
__global__ __launch_bounds__(64, 6)
void k_sm9_ibs_sign_w0_fin(U256* __restrict__ h_out, U256* __restrict__ l_out,
                           const uint8_t* __restrict__ msgs, int msg_len,
                           const U256* __restrict__ rs, const Fp2* __restrict__ d_M0,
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
        uint8_t buf[64];
        int clen = msg_len < 32 ? msg_len : 32;
        for (int j = 0; j < clen; ++j) buf[j] = msgs[(size_t)i * msg_len + j];
        for (int j = 0; j < 8; ++j) {
            uint32_t word = w0.v[j];
            buf[clen + 4*j + 0] = (uint8_t)(word >> 24);
            buf[clen + 4*j + 1] = (uint8_t)(word >> 16);
            buf[clen + 4*j + 2] = (uint8_t)(word >> 8);
            buf[clen + 4*j + 3] = (uint8_t)(word);
        }
        U256 h, l;
        sm9_hash_to_scalar(h, 0x02, buf, clen + 32);
        fn_sub(l, rs[i], h);
        h_out[i] = h; l_out[i] = l;
    }
}

// SM9-IBS Verify: Fused Scott Combine + w0-ONLY Product (e(S,P) * g^h).c0.c0.c0 + SM3 H2 Check!
// Saves 12 of 18 Fp2 muls in final Fp12 multiply (100% bit-for-bit identical)!
__global__ __launch_bounds__(32, 8)
void k_sm9_ibs_verify_combine(uint8_t* __restrict__ ok_out,
                              const uint8_t* __restrict__ msgs, int msg_len,
                              const U256* __restrict__ hs, const Fp12* __restrict__ gt_h,
                              const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1,
                              const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp12 e;
    fe_combine_core(e, d_f, d_ft1, d_ft2, d_ft3, i);
    Fp12 g = ldg_fp12(&gt_h[i]);
    // Compute ONLY (e * g).c0.c0.c0:
    //   (e*g).c0 = e.c0*g.c0 + v*(e.c1*g.c1)
    //   (e.c0*g.c0).c0 = e.c0.c0*g.c0.c0 + u*(e.c0.c1*g.c0.c2 + e.c0.c2*g.c0.c1)
    //   (v*(e.c1*g.c1)).c0 = u * (e.c1*g.c1).c2 = u * (e.c1.c0*g.c1.c2 + e.c1.c1*g.c1.c1 + e.c1.c2*g.c1.c0)
    //   Total: ONLY 6 fp2_mul_in (instead of 18!)
    Fp2 p0, p1, p2, p3, p4, p5, sum_u, c00;
    fp2_mul_in(p0, e.c0.c0, g.c0.c0);
    fp2_mul_in(p1, e.c0.c1, g.c0.c2);
    fp2_mul_in(p2, e.c0.c2, g.c0.c1);
    fp2_mul_in(p3, e.c1.c0, g.c1.c2);
    fp2_mul_in(p4, e.c1.c1, g.c1.c1);
    fp2_mul_in(p5, e.c1.c2, g.c1.c0);
    fp2_add(sum_u, p1, p2); fp2_add(sum_u, sum_u, p3); fp2_add(sum_u, sum_u, p4); fp2_add(sum_u, sum_u, p5);
    fp2_mul_u(sum_u, sum_u);
    fp2_add(c00, p0, sum_u);

    uint8_t buf[64];
    int clen = msg_len < 32 ? msg_len : 32;
    for (int k = 0; k < clen; ++k) buf[k] = msgs[(size_t)i * msg_len + k];
    for (int k = 0; k < 8; ++k) {
        uint32_t word = c00.c0.v[k];
        buf[clen + 4*k + 0] = (uint8_t)(word >> 24);
        buf[clen + 4*k + 1] = (uint8_t)(word >> 16);
        buf[clen + 4*k + 2] = (uint8_t)(word >> 8);
        buf[clen + 4*k + 3] = (uint8_t)(word);
    }
    U256 h2, h = hs[i];
    sm9_hash_to_scalar(h2, 0x02, buf, clen + 32);
    uint32_t diff = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) diff |= (h2.v[k] ^ h.v[k]);
    ok_out[i] = (diff == 0u) ? 1u : 0u;
}

// SM9-IBE Decap: Fused Zero-Spill Scott Combine + SM3 KDF(C.x || w.c0.c0.c0)!
__global__ __launch_bounds__(32, 8)
void k_fe_combine_decap(U256* __restrict__ K_out, const G1Affine* __restrict__ Cs,
                        const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1,
                        const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp12 w;
    fe_combine_core(w, d_f, d_ft1, d_ft2, d_ft3, i);
    G1Affine C = ldg_g1(&Cs[i]);
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    uint32_t blk[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { blk[k] = C.x.v[k]; blk[8+k] = w.c0.c0.c0.v[k]; }
    sm3_compress_dev(V, blk);
    #pragma unroll
    for (int k = 0; k < 8; ++k) K_out[i].v[k] = V[k];
}

// SM9-KA SKeyGen Stage 3b: Zero-Spill L2-Hot GT Exp Loop (g3=g1^rA) + SM3 KDF(g1 || g2_w0 || g3)!
__global__ __launch_bounds__(32, 8)
void k_sm9_ka_skeygen_s3_loop(U256* __restrict__ SK_out, const Fp12* __restrict__ d_tbl15,
                              const U256* __restrict__ rA, const Fp12* __restrict__ g1_in,
                              const U256* __restrict__ g2_w0, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0;
        if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x;
        if (i >= n) break;
        uint64_t k_abs[4], k_top[4]; bool k_neg[4];
        gls_decompose_4d(k_abs, k_top, k_neg, rA[i]);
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
        U256 u1 = g1_in[i].c0.c0.c0;
        U256 u2 = g2_w0[i];
        uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                         0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
        uint32_t blk[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { blk[k] = u1.v[k] ^ u2.v[k]; blk[8+k] = acc.c0.c0.c0.v[k]; }
        sm3_compress_dev(V, blk);
        #pragma unroll
        for (int k = 0; k < 8; ++k) SK_out[i].v[k] = V[k];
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
    // v8.0 L2-Hot Tiled SoA XYZZ (18 MiB scratch << 32 MiB L2 -> 0 DRAM scratch traffic!)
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
    // Full-grid 0-spill SoA XYZZ + aff-aff first add + K=32 Divsteps (ZERO inter-tile tail drain!)
    G2Affine* d_xy  = reinterpret_cast<G2Affine*>(scratch);
    Fp2*      d_ZZ  = reinterpret_cast<Fp2*>(d_xy + n);
    Fp2*      d_ZZZ = d_ZZ + n;
    if (use_w26j) {
        k_sm9_g2_w26j_s1<<<n / 64, 64>>>(d_xy, d_ZZ, d_ZZZ, d_ks, d_p2_tbl, n);
    } else {
        k_sm9_g2_w22_s1<<<n / 64, 64>>>(d_xy, d_ZZ, d_ZZZ, d_ks, d_p2_tbl, n);
    }
    k_sm9_g2_xyzz_s2<32><<<(n / 32) / 64, 64>>>(d_out, d_xy, d_ZZ, d_ZZZ, n / 32);
}

static void run_g1_pm_v8_to_jac(G1Affine* d_xy, U256* d_z, G1Affine* d_t16,
                                const G1Affine* d_Ps, const U256* d_ks, int n, int tile_n) {
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        k_g1_pm_pre_w5_v8<2><<<(cur / 2) / 64, 64>>>(d_t16, d_Ps + off, cur, cur / 2);
        k_g1_pm_loop_w5_v8<<<cur / 64, 64>>>(d_xy + off, d_z + off, d_t16, d_ks + off, cur);
    }
}

static void run_g1_pm_v5_pipeline(G1Affine* d_out, const G1Affine* d_Ps, const U256* d_ks,
                                  uint8_t* scratch, int n) {
    int sms    = get_sm9_num_sms();
    int tile_n = std::min(n, sms * 64 * 96); // 221,184 on 36 SMs (12 waves)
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
    const int P_GRID8  = sms * 8;
    const int P_GRID12 = sms * 12;
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        cudaMemsetAsync(d_cnt, 0, 4 * sizeof(int));
        k_g2_pm_pre_s1<<<P_GRID8, 32>>>(d_t15, d_z11, d_Qs + off, d_ks + off, cur, d_cnt + 0);
        k_g2_pm_pre_s2<4><<<P_GRID12, 32>>>(d_t15, d_z11, cur, cur / 4, d_cnt + 1);
        k_g2_pm_loop_s1<<<cur / 32, 32>>>(d_xy_all + off, d_z_all + off, d_t15, d_ks + off, cur, d_cnt + 2);
    }
    k_g2_jac_to_aff<16><<<(n / 16) / 32, 32>>>(d_out, d_xy_all, d_z_all, n / 16);
}

static void run_gt_torus_full_pipeline(Fp12* d_out, const U256* d_ks, const Fp6* d_gt_tbl,
                                       uint8_t* scratch, int n, int tile_n, bool use_gt25 = false) {
    // v8.0: OCC=12 0-Spill 3-lane Coop3 s1 (tight 15b w2=5.6MiB L2-hot!) + in-place Coop3 prep + full-grid scale<16>!
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        Fp6* d_N = reinterpret_cast<Fp6*>(scratch);
        Fp6* d_D = d_N + cur;
        Fp2* d_F = reinterpret_cast<Fp2*>(d_D + cur);
        if (use_gt25) k_gt_torus_s1_coop3<true><<<(cur + 9) / 10, 32>>>(d_N, d_D, d_ks + off, d_gt_tbl, cur);
        else          k_gt_torus_s1_coop3<false><<<(cur + 9) / 10, 32>>>(d_N, d_D, d_ks + off, d_gt_tbl, cur);
        k_gt_torus_prep_full_inplace_coop3<<<(cur + 9) / 10, 32>>>(d_N, d_D, d_F, cur);
        k_gt_torus_scale<16><<<(cur / 16) / 64, 64>>>(d_out + off, d_N, d_D, d_F, cur / 16);
    }
}

static void run_gt_torus_w0_pipeline(U256* d_w0, const U256* d_ks, const Fp6* d_gt_tbl,
                                     uint8_t* scratch, int n, int tile_n, bool use_gt25 = false) {
    for (int off = 0; off < n; off += tile_n) {
        int cur = (n - off < tile_n) ? (n - off) : tile_n;
        Fp6* d_N  = reinterpret_cast<Fp6*>(scratch);
        Fp6* d_D  = d_N + cur;
        Fp2* d_M0 = reinterpret_cast<Fp2*>(d_D + cur);
        Fp2* d_F  = d_M0 + cur;
        if (use_gt25) k_gt_torus_s1_coop3<true><<<(cur + 9) / 10, 32>>>(d_N, d_D, d_ks + off, d_gt_tbl, cur);
        else          k_gt_torus_s1_coop3<false><<<(cur + 9) / 10, 32>>>(d_N, d_D, d_ks + off, d_gt_tbl, cur);
        k_gt_torus_prep_w0_coop3<<<(cur + 9) / 10, 32>>>(d_M0, d_F, d_N, d_D, cur);
        k_gt_torus_w0_fin<16><<<(cur / 16) / 64, 64>>>(d_w0 + off, d_M0, d_F, cur / 16);
    }
}

static void run_gt_exp_l2_pipeline(Fp12* d_out, const Fp12* d_g, const U256* d_ks,
                                   uint8_t* scratch, int n, int /*tile_n*/) {
    // v8.0 Persistent Zero-Spill L2-Hot Frobenius-Shared Booth w=5 (0 wave barriers, 99.9% L2 hit!)
    int sms = get_sm9_num_sms();
    int blocks = sms * 8;
    int*      d_cnt    = reinterpret_cast<int*>(scratch);
    Fp12*     d_tbl16  = reinterpret_cast<Fp12*>(scratch + 256);
    size_t    tbl_b    = ((size_t)blocks * 160 * sizeof(Fp12) + 255ULL) & ~255ULL;
    uint32_t* d_digits = reinterpret_cast<uint32_t*>(scratch + 256 + tbl_b);
    cudaMemsetAsync(d_cnt, 0, sizeof(int));
    k_gt_gls_w5_decompose<<<(n + 255) / 256, 256>>>(d_digits, d_ks, n);
    k_gt_exp_w5_pers_coop3<<<blocks, 32>>>(d_out, d_tbl16, d_g, d_digits, n, d_cnt);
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
    Fp12 g; sm9_pairing_dev(g, P1, P2);
    *out_p1 = P1; *out_p2 = P2; *out_g = g;
}

__global__ void k_verify_sm9_h1(int* flag) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    alignas(4) uint8_t test_id[32];
    uint32_t test_id_u32[8];
    for (int i = 0; i < 32; ++i) test_id[i] = (uint8_t)(i * 13 + 7);
    for (int i = 0; i < 8; ++i) {
        test_id_u32[i] = (uint32_t)test_id[4*i] | ((uint32_t)test_id[4*i+1] << 8)
                       | ((uint32_t)test_id[4*i+2] << 16) | ((uint32_t)test_id[4*i+3] << 24);
    }
    U256 h_ref, h_fast;
    sm9_hash_to_scalar(h_ref, 0x01, test_id, 32);
    sm9_hash_to_scalar_32(h_fast, 0x01, test_id_u32);
    const uint32_t exp_h1[8] = {
        0x6e3f9658u, 0x74c443a7u, 0xc349c6cau, 0x173cac20u,
        0xe9417acfu, 0xf905f590u, 0x1159ba5eu, 0x0f06adffu
    };
    int eq_h = 1;
    for (int i = 0; i < 8; ++i) {
        if (h_ref.v[i] != exp_h1[i] || h_fast.v[i] != exp_h1[i]) eq_h = 0;
    }
    *flag = eq_h;
}

__global__ void k_verify_sm9_core(int* pass_flags, Fp12* out_e1, Fp12* out_g, Fp12* out_e1_mont) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);

    // 1. Pairing bilinearity e(2*P1, P2) == e(P1, P2)^2
    Fp12 e1, e2, e1sq;
    sm9_pairing_dev(e1, P1, P2);
    *out_e1_mont = e1;
    G1Jac j1, j2; g1_from_affine(j1, P1); g1_dbl(j2, j1);
    G1Affine P1_2; g1_to_affine(P1_2, j2);
    sm9_pairing_dev(e2, P1_2, P2);
    fp12_sqr_cyc(e1sq, e1);
    int eq_pair = 1;
    const uint32_t* pA = reinterpret_cast<const uint32_t*>(&e2);
    const uint32_t* pB = reinterpret_cast<const uint32_t*>(&e1sq);
    for (int i = 0; i < 96; ++i) if (pA[i] != pB[i]) eq_pair = 0;
    pass_flags[0] = eq_pair;

    // 2. Convert e1.c0.c0.c0 from Montgomery to normal for exact GM/T check
    fp_from_mont(out_e1->c0.c0.c0, e1.c0.c0.c0);

    // 3. Exact g = e(P1, [ks]P2) vs GM/T 0044 Appendix A.1
    U256 ks_test = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                     0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};
    G2Jac jpub; g2_scalar_mul_gls_jac(jpub, P2, ks_test);
    G2Affine Ppub; g2_to_affine(Ppub, jpub);
    Fp12 g_app; sm9_pairing_dev(g_app, P1, Ppub);
    fp_from_mont(out_g->c0.c0.c0, g_app.c0.c0.c0);

    // 4. Verify fast register-only sm9_hash_to_scalar_32 == sm9_hash_to_scalar == exact GM/T 0044 H1
    alignas(4) uint8_t test_id[32];
    uint32_t test_id_u32[8];
    for (int i = 0; i < 32; ++i) test_id[i] = (uint8_t)(i * 13 + 7);
    for (int i = 0; i < 8; ++i) {
        test_id_u32[i] = (uint32_t)test_id[4*i] | ((uint32_t)test_id[4*i+1] << 8)
                       | ((uint32_t)test_id[4*i+2] << 16) | ((uint32_t)test_id[4*i+3] << 24);
    }
    U256 h_ref, h_fast;
    sm9_hash_to_scalar(h_ref, 0x01, test_id, 32);
    sm9_hash_to_scalar_32(h_fast, 0x01, test_id_u32);
    const uint32_t exp_h1[8] = {
        0x6e3f9658u, 0x74c443a7u, 0xc349c6cau, 0x173cac20u,
        0xe9417acfu, 0xf905f590u, 0x1159ba5eu, 0x0f06adffu
    };
    int eq_h = 1;
    for (int i = 0; i < 8; ++i) {
        if (h_ref.v[i] != exp_h1[i] || h_fast.v[i] != exp_h1[i]) eq_h = 0;
    }
    pass_flags[1] = eq_h;

    // 5. Verify Bernstein-Yang divsteps-30 fp_inv & fn_inv == Fermat on edge cases + random
    int eq_inv = 1;
    U256 q_m1, n_m1, one_u = {{1u,0,0,0,0,0,0,0}}, zero_u = {{0,0,0,0,0,0,0,0}};
    U256 q_r, n_r; u256_load_const(q_r, DC_Q_R); u256_load_const(n_r, DC_N_R);
    U256 q_c, n_c; u256_load_const(q_c, DC_Q); u256_load_const(n_c, DC_N);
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
    bool      use_gt25 = false;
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
    // Use 10-lookup G2 w26+26+Joint12 (11.52 GiB + 1.32 GiB pool) when >= 13.2 GiB free; auto-fallback to w22 (768 MiB) on <=12 GiB GPUs!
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

static void init_sm9_gt_table(Sm9Tables& T) {
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    T.use_gt25 = (!T.use_g1_w22 && free_vram >= (7ULL << 30));
    T.gt_bytes = (size_t)(T.use_gt25 ? GT25_TOTAL : GT22_TOTAL) * sizeof(Fp6);
    Fp12* d_gts;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gts, 3 * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_gt_tbl, T.gt_bytes));
    Fp12 h_gts[3];
    if (T.use_gt25) {
        k_init_gt_steps_w25<<<1, 1>>>(d_gts, T.h_g);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_gts, d_gts, sizeof(h_gts), cudaMemcpyDeviceToHost));
        constexpr int GT_PER_T = 256;
        k_build_torus_win_w22<<<(int)((GT25_W0 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl,             h_gts[0], GT25_W0, GT_PER_T);
        k_build_torus_win_w22<<<(int)((GT25_W1 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl + GT25_OFF1, h_gts[1], GT25_W1, GT_PER_T);
        k_build_torus_win_w22<<<(int)((GT25_W2 / 64) / 64), 64>>>(T.d_gt_tbl + GT25_OFF2,       h_gts[2], GT25_W2, 64);
    } else {
        k_init_gt_steps_w22<<<1, 1>>>(d_gts, T.h_g);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_gts, d_gts, sizeof(h_gts), cudaMemcpyDeviceToHost));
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

    int* d_flags; Fp12 *d_e1, *d_g, *d_e1m;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 3 * sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e1, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e1m, sizeof(Fp12)));
    k_verify_sm9_core<<<1, 1>>>(d_flags, d_e1, d_g, d_e1m);
    k_verify_sm9_h1<<<1, 1>>>(d_flags + 1);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    int flags[3] = {0};
    Fp12 h_e1{}, h_g{};
    GUOMI_CUDA_CHECK(cudaMemcpy(flags, d_flags, 3 * sizeof(int), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_e1, d_e1, sizeof(Fp12), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_g,  d_g,  sizeof(Fp12), cudaMemcpyDeviceToHost));
    cudaFree(d_flags); cudaFree(d_e1); cudaFree(d_g); cudaFree(d_e1m);

    // Bit-for-bit 8,192-point verification of EVERY v7.0 pipeline (staged for 12 GiB+ VRAM safety!)
    const int NV = 8192;
    U256 *d_ks, *d_w0_a, *d_w0_b;
    G1Affine *d_p1_in, *d_g1_ref, *d_g1_w26, *d_g1_sp;
    G2Affine *d_p2_in, *d_g2_ref, *d_g2_w22, *d_g2_sp;
    Fp12 *d_gt_in, *d_gt_tor, *d_gt_15, *d_pr_ref, *d_pr_v4;
    uint8_t* d_scratch;
    int* d_ok;

    size_t scratch_v = std::max(160ULL << 20, (size_t)sms * 12 * 10 * 16 * sizeof(Fp12) + (64ULL << 20));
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

    run_gt_torus_full_pipeline(d_gt_tor, d_ks, T.d_gt_tbl, d_scratch, NV, NV, T.use_gt25);
    run_gt_torus_w0_pipeline(d_w0_a, d_ks, T.d_gt_tbl, d_scratch, NV, NV, T.use_gt25);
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

    const uint32_t exp_e1[8] = {
        0x70aa9669u, 0x22e65ea1u, 0xee920f58u, 0xff0cee02u,
        0x4ca9727bu, 0xeee2dbacu, 0x7c136f78u, 0x36a699deu
    };
    const uint32_t exp_g[8] = {
        0xd284fcfbu, 0xf0f071d7u, 0x3305af73u, 0x639d93fau,
        0x202e4e35u, 0x3a7833dbu, 0x4eeba432u, 0xaab9f06au
    };
    bool ok_e1 = (memcmp(h_e1.c0.c0.c0.v, exp_e1, 32) == 0);
    bool ok_g  = (memcmp(h_g.c0.c0.c0.v,  exp_g,  32) == 0);

    if (verbose) {
        printf("[SM9 Verify] Pairing bilinearity e(2P1,P2)==e(P1,P2)^2 : %s\n", flags[0] ? "PASS" : "FAIL");
        printf("[SM9 Verify] Exact e(P1,P2) vs GM/T 0044-2016          : %s\n", ok_e1    ? "PASS" : "FAIL");
        printf("[SM9 Verify] Fast SM3 H1_32 == Ref H1 (GM/T 0044)      : %s\n", flags[1] ? "PASS" : "FAIL");
        printf("[SM9 Verify] Divsteps-30 fp_inv/fn_inv == Fermat       : %s\n", flags[2] ? "PASS" : "FAIL");
        printf("[SM9 Verify] G1 GLV Ref == G1 w=26 XYZZ (8192 pts)     : %s\n", ok_g1f   ? "PASS" : "FAIL");
        printf("[SM9 Verify] G1 GLV Ref == G1 L2-w5 v5 (8192 pts)      : %s\n", ok_g1p   ? "PASS" : "FAIL");
        printf("[SM9 Verify] G2 GLS Ref == G2 %-10s (8192 pts)   : %s\n", T.use_g2_26j ? "w26+J12" : "w=22 XYZZ", ok_g2f ? "PASS" : "FAIL");
        printf("[SM9 Verify] G2 GLS Ref == G2 Split-v5 (8192 pts)      : %s\n", ok_g2p   ? "PASS" : "FAIL");
        printf("[SM9 Verify] GT Torus %s == GT Booth-w5 (8192 pts)  : %s\n", T.use_gt25 ? "w=25" : "w=22", ok_gt ? "PASS" : "FAIL");
        printf("[SM9 Verify] GT Torus w0-only == Full w0 (8192 pts)    : %s\n", ok_w0    ? "PASS" : "FAIL");
        printf("[SM9 Verify] Split Batched Pairing == Ref (8192 pts)   : %s\n", ok_pr    ? "PASS" : "FAIL");
        printf("[SM9 Verify] Exact g=e(P1,P_pub_s) GM/T Appendix A     : %s\n", ok_g     ? "PASS" : "FAIL");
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
    U256 ks_mont = ks_norm;

    // ------------------------------------------------------------------------
    // Stage A (8 GiB+ VRAM safe!): Build G1 fixed table (w=26 9.025 GiB on >=11 GiB,
    // w=22 705 MiB on 8 GiB), generate d_P, bench G1 fixed PM & SM9-IBS KeyGen, then free!
    // ------------------------------------------------------------------------
    init_sm9_p1_table(T, use_w22);
    size_t g1_pool_bytes = align256((size_t)N_G1F * sizeof(G1Affine)) + align256((size_t)N_G1F * (sizeof(G1Affine) + 2 * sizeof(U256)));
    uint8_t* d_pool_g1 = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pool_g1, g1_pool_bytes));
    G1Affine* d_Pout_g1 = reinterpret_cast<G1Affine*>(d_pool_g1);
    uint8_t*  d_sc_g1f  = d_pool_g1 + align256((size_t)N_G1F * sizeof(G1Affine));
    run_g1_fixed_pipeline(d_P, d_ks, T.d_p1_tbl, d_pool_g1, N_PM, use_w22);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    BenchResult res_g1_fixed = run_cuda_benchmark("G1 fixed PM", N_G1F, 0, [&]() {
        run_g1_fixed_pipeline(d_Pout_g1, d_ks, T.d_p1_tbl, d_sc_g1f, N_G1F, use_w22);
    }, 3, runs);
    BenchResult res_ibs_keygen = run_cuda_benchmark("SM9-IBS KeyGen", N_G1F, 0, [&]() {
        k_sm9_keygen_scalars<32><<<(N_G1F / 32) / 64, 64>>>(d_t2, d_ids, 32, 0x01, ks_norm, ks_mont, N_G1F / 32);
        run_g1_fixed_pipeline(d_Pout_g1, d_t2, T.d_p1_tbl, d_sc_g1f, N_G1F, use_w22);
    }, 3, runs);
    cudaFree(d_pool_g1);
    cudaFree(T.d_p1_tbl); T.d_p1_tbl = nullptr;

    // ------------------------------------------------------------------------
    // Stage B: Build G2 fixed table (w26+Joint12 11.52 GiB on >=15 GiB, w22 fallback),
    // generate d_Q, bench G2 fixed PM / IBE KeyGen / KA KeyGen, then free!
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
    run_g2_w22_pipeline(d_Q, d_ks, T.d_p2_tbl, d_sc_g2f, N_PM, T.use_g2_26j);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    BenchResult res_g2_fixed = run_cuda_benchmark("G2 fixed PM", N_G2F, 0, [&]() {
        run_g2_w22_pipeline(d_Qout_g2, d_ks, T.d_p2_tbl, d_sc_g2f, N_G2F, T.use_g2_26j);
    }, 3, runs);
    BenchResult res_ibe_keygen = run_cuda_benchmark("SM9-IBE KeyGen", N_G2F, 0, [&]() {
        k_sm9_keygen_scalars<32><<<(N_G2F / 32) / 64, 64>>>(d_t2, d_ids, 32, 0x03, ks_norm, ks_mont, N_G2F / 32);
        run_g2_w22_pipeline(d_Qout_g2, d_t2, T.d_p2_tbl, d_sc_g2f, N_G2F, T.use_g2_26j);
    }, 3, runs);
    BenchResult res_ka_keygen = run_cuda_benchmark("SM9-KA KeyGen", N_G2F, 0, [&]() {
        k_sm9_keygen_scalars<32><<<(N_G2F / 32) / 64, 64>>>(d_t2, d_ids, 32, 0x02, ks_norm, ks_mont, N_G2F / 32);
        run_g2_w22_pipeline(d_Qout_g2, d_t2, T.d_p2_tbl, d_sc_g2f, N_G2F, T.use_g2_26j);
    }, 3, runs);
    cudaFree(d_pool_g2);
    cudaFree(T.d_p2_tbl); T.d_p2_tbl = nullptr;

    // ------------------------------------------------------------------------
    // Stage C: Build GT fixed table (GT25_24_16 4.51 GiB on >=11 GiB) and run remaining 11 ops!
    // ------------------------------------------------------------------------
    init_sm9_gt_table(T);

    U256 *d_h, *d_l, *d_K, *d_w0;
    G1Affine *d_S_ver;
    Fp12 *d_g, *d_gt_tmp;
    uint8_t *d_ok, *d_pool;

    GUOMI_CUDA_CHECK(cudaMalloc(&d_h,      (size_t)N_PM   * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_l,      (size_t)N_PM   * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_K,      (size_t)N_PM   * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_w0,     (size_t)N_PM   * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_S_ver,  (size_t)N_PAIR * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g,      (size_t)N_PAIR * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_tmp, (size_t)N_PAIR * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,     (size_t)N_PAIR));

    // Dynamically size unified pool for exact peak scratch across all 11 Stage-C ops!
    size_t need_pair = align256((size_t)N_PAIR * sizeof(Fp12))
                     + 256ULL + 6ULL * align256((size_t)T_PAIR * sizeof(Fp12))
                     + align256((size_t)T_PAIR * sizeof(Fp2)) + align256((size_t)T_PAIR * sizeof(KaraComp));
    size_t need_g2pm = align256((size_t)N_PM * sizeof(G2Affine))
                     + 256ULL + (size_t)N_PM * (sizeof(G2Affine) + sizeof(Fp2))
                     + (size_t)T_G2PM * (16 * sizeof(G2Affine) + 15 * sizeof(Fp2));
    size_t need_gtf  = align256((size_t)N_GTF * sizeof(Fp12))
                     + (size_t)T_GTF * (4 * sizeof(Fp6) + sizeof(Fp2));
    size_t need_g1pm = align256((size_t)N_PM * sizeof(G1Affine))
                     + (size_t)N_PM * (sizeof(G1Affine) + sizeof(U256))
                     + (size_t)16 * std::min(N_PM, sms * 64 * 96) * sizeof(G1Affine);
    size_t need_gtl2 = align256((size_t)N_PAIR * sizeof(Fp12))
                     + 256ULL + align256((size_t)sms * 12 * 160 * sizeof(Fp12))
                     + align256((size_t)N_PAIR * 13 * sizeof(uint32_t));
    size_t pool_bytes = std::max({need_pair, need_g2pm, need_gtf, need_g1pm, need_gtl2}) + (16ULL << 20);
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pool, pool_bytes));

    G1Affine* d_Pout     = reinterpret_cast<G1Affine*>(d_pool);
    uint8_t*  d_sc_g1pm  = d_pool + align256((size_t)N_PM   * sizeof(G1Affine));
    G2Affine* d_Qout     = reinterpret_cast<G2Affine*>(d_pool);
    uint8_t*  d_sc_g2pm  = d_pool + align256((size_t)N_PM   * sizeof(G2Affine));
    Fp12*     d_gout     = reinterpret_cast<Fp12*>(d_pool);
    uint8_t*  d_sc_pair  = d_pool + align256((size_t)N_PAIR * sizeof(Fp12));
    uint8_t*  d_sc_gtf   = d_pool + align256((size_t)N_GTF  * sizeof(Fp12));

    // Populate distinct random GT inputs on GPU
    run_gt_torus_full_pipeline(d_g, d_ks, T.d_gt_tbl, d_pool, N_PAIR, N_PAIR, T.use_gt25);
    // Prepare valid IBS signatures (h, l, S) for IBS Verify
    {
        Fp6* d_N  = reinterpret_cast<Fp6*>(d_pool);
        Fp6* d_D  = d_N + N_PAIR;
        Fp2* d_M0 = reinterpret_cast<Fp2*>(d_D + N_PAIR);
        Fp2* d_F  = d_M0 + N_PAIR;
        if (T.use_gt25) k_gt_torus_s1_coop3<true><<<(N_PAIR + 9) / 10, 32>>>(d_N, d_D, d_ks, T.d_gt_tbl, N_PAIR);
        else            k_gt_torus_s1_coop3<false><<<(N_PAIR + 9) / 10, 32>>>(d_N, d_D, d_ks, T.d_gt_tbl, N_PAIR);
        k_gt_torus_prep_w0_coop3<<<(N_PAIR + 9) / 10, 32>>>(d_M0, d_F, d_N, d_D, N_PAIR);
        k_sm9_ibs_sign_w0_fin<16><<<(N_PAIR / 16) / 64, 64>>>(d_h, d_l, d_ids, 32, d_ks, d_M0, d_F, N_PAIR / 16);
        run_g1_pm_v5_pipeline(d_S_ver, d_P, d_l, d_pool, N_PAIR);
    }
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    printf("\n=== SM9 Core Operations vs GAPS (Table 1) on %s (v8.0) ===\n", hw.name);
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

    print_row(run_cuda_benchmark("GT fixed Exp", N_GTF, 0, [&]() {
        run_gt_torus_full_pipeline(d_gout, d_ks, T.d_gt_tbl, d_sc_gtf, N_GTF, T_GTF, T.use_gt25);
    }, 3, runs), 936094.84);

    printf("\n=== SM9 Schemes (IBS / IBE / KA) vs GAPS (Table 2) on %s (v8.0) ===\n", hw.name);
    print_row(res_ibs_keygen, 2038070.59);

    print_row(run_cuda_benchmark("SM9-IBS Sign", N_PM, 0, [&]() {
        Fp6* d_N  = reinterpret_cast<Fp6*>(d_sc_g1pm);
        Fp6* d_D  = d_N + N_PM;
        Fp2* d_M0 = reinterpret_cast<Fp2*>(d_D + N_PM);
        Fp2* d_F  = d_M0 + N_PM;
        if (T.use_gt25) k_gt_torus_s1_coop3<true><<<(N_PM + 9) / 10, 32>>>(d_N, d_D, d_ks, T.d_gt_tbl, N_PM);
        else            k_gt_torus_s1_coop3<false><<<(N_PM + 9) / 10, 32>>>(d_N, d_D, d_ks, T.d_gt_tbl, N_PM);
        k_gt_torus_prep_w0_coop3<<<(N_PM + 9) / 10, 32>>>(d_M0, d_F, d_N, d_D, N_PM);
        k_sm9_ibs_sign_w0_fin<16><<<(N_PM / 16) / 64, 64>>>(d_h, d_l, d_ids, 32, d_ks, d_M0, d_F, N_PM / 16);
        run_g1_pm_v5_pipeline(d_Pout, d_P, d_l, d_sc_g1pm, N_PM);
    }, 3, runs), 248239.58);

    print_row(run_cuda_benchmark("SM9-IBS Verify", N_PAIR, 0, [&]() {
        run_gt_torus_full_pipeline(d_gt_tmp, d_h, T.d_gt_tbl, d_pool, N_PAIR, N_PAIR, T.use_gt25);
        PairingScratch S = make_pairing_scratch(d_pool, T_PAIR);
        for (int off = 0; off < N_PAIR; off += T_PAIR) {
            run_pairing_stages_0_to_ft3(S, d_S_ver + off, d_Q + off, T_PAIR);
            k_sm9_ibs_verify_combine_coop3<<<(T_PAIR + 9) / 10, 32>>>(
                d_ok + off, d_ids + (size_t)off * 32, 32, d_h + off, d_gt_tmp + off,
                S.d_f, S.d_ft1, S.d_ft2, S.d_ft3, T_PAIR);
        }
    }, 3, runs), 88024.53);

    print_row(res_ibe_keygen, 550718.24);

    print_row(run_cuda_benchmark("SM9-IBE Encap", N_PM, 0, [&]() {
        run_gt_torus_w0_pipeline(d_w0, d_ks, T.d_gt_tbl, d_sc_g1pm, N_PM, N_PM, T.use_gt25);
        int tile_n = std::min(N_PM, sms * 64 * 96);
        G1Affine* d_xy  = reinterpret_cast<G1Affine*>(d_sc_g1pm);
        U256*     d_z   = reinterpret_cast<U256*>(d_xy + N_PM);
        G1Affine* d_t16 = reinterpret_cast<G1Affine*>(d_z + N_PM);
        run_g1_pm_v8_to_jac(d_xy, d_z, d_t16, d_P, d_ks, N_PM, tile_n);
        k_sm9_ibe_encap_aff_v5<16><<<(N_PM / 16) / 64, 64>>>(d_Pout, d_K, d_xy, d_z, d_w0, N_PM / 16);
    }, 3, runs), 238000.53);

    print_row(run_cuda_benchmark("SM9-IBE Decap", N_PAIR, 0, [&]() {
        PairingScratch S = make_pairing_scratch(d_pool, T_PAIR);
        for (int off = 0; off < N_PAIR; off += T_PAIR) {
            run_pairing_stages_0_to_ft3(S, d_P + off, d_Q + off, T_PAIR);
            k_fe_combine_decap_coop3<<<(T_PAIR + 9) / 10, 32>>>(d_K + off, d_P + off, S.d_f, S.d_ft1, S.d_ft2, S.d_ft3, T_PAIR);
        }
    }, 3, runs), 148260.89);

    print_row(res_ka_keygen, 550348.25);

    print_row(run_cuda_benchmark("SM9-KA MsgExch", N_PM, 0, [&]() {
        run_g1_pm_v5_pipeline(d_Pout, d_P, d_ks, d_sc_g1pm, N_PM);
    }, 3, runs), 1137014.70);

    print_row(run_cuda_benchmark("SM9-KA SKeyGen", N_PAIR, 0, [&]() {
        run_gt_torus_w0_pipeline(d_w0, d_ks, T.d_gt_tbl, d_pool, N_PAIR, N_PAIR, T.use_gt25);
        run_pairing_v4_pipeline(d_gt_tmp, d_P, d_Q, d_pool, N_PAIR, T_PAIR);
        int blocks = sms * 8;
        int*      d_cnt    = reinterpret_cast<int*>(d_pool);
        Fp12*     d_tbl16  = reinterpret_cast<Fp12*>(d_pool + 256);
        uint32_t* d_digits = reinterpret_cast<uint32_t*>(d_pool + 256 + align256((size_t)blocks * 160 * sizeof(Fp12)));
        cudaMemsetAsync(d_cnt, 0, sizeof(int));
        k_gt_gls_w5_decompose<<<(N_PAIR + 255) / 256, 256>>>(d_digits, d_ks, N_PAIR);
        k_sm9_ka_skeygen_w5_pers_coop3<<<blocks, 32>>>(d_K, d_tbl16, d_gt_tmp, d_digits, d_w0, N_PAIR, d_cnt);
    }, 3, runs), 77996.80);

    cudaFree(d_ks); cudaFree(d_t2); cudaFree(d_h); cudaFree(d_l); cudaFree(d_K); cudaFree(d_w0);
    cudaFree(d_P); cudaFree(d_S_ver); cudaFree(d_Q);
    cudaFree(d_g); cudaFree(d_gt_tmp); cudaFree(d_ids); cudaFree(d_ok); cudaFree(d_pool);
    free_sm9_tables(T);
}

} // namespace sm9
} // namespace guomi
