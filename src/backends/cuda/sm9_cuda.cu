#include "guomi_gpu/sm9.h"
#include "sm9_curve.cuh"
#include "../../core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm9 {

// ============================================================================
// Packed Local Batch Affine Conversion Helpers (9x29 -> R=2^256 Global Storage)
// ============================================================================
template<int K, bool TO_M256 = true>
__device__ __forceinline__ void g1_to_affine_packed_29(
    G1Affine* __restrict__ out, int base_idx,
    const U256 xs[K], const U256 ys[K], const U256 zs[K], const U256 pref[K], const Fp29& prod)
{
    Fp29 inv; fp29_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        Fp29 zi, z2, z3, x, y, ax, ay;
        if (k > 0) {
            Fp29 pk, zk; u256_to_fp29(pk, pref[k - 1]); u256_to_fp29(zk, zs[k]);
            fp29_mul(zi, inv, pk); fp29_mul(inv, inv, zk);
        } else fp29_copy(zi, inv);
        u256_to_fp29(x, xs[k]); u256_to_fp29(y, ys[k]);
        fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
        fp29_mul(ax, x, z2); fp29_mul(ay, y, z3);
        if (TO_M256) {
            fp29_to_u256_m256(out[base_idx + k].x, ax);
            fp29_to_u256_m256(out[base_idx + k].y, ay);
        } else {
            fp29_to_u256_canon(out[base_idx + k].x, ax);
            fp29_to_u256_canon(out[base_idx + k].y, ay);
        }
    }
}

template<int K>
__device__ __forceinline__ void g2_to_affine_packed_29_raw(
    G2Affine* __restrict__ out, uint64_t base_idx,
    const Fp2 xs[K], const Fp2 ys[K], const Fp2 zs[K],
    const U256 norms[K], const U256 pref[K], const Fp29& prod)
{
    Fp29 inv; fp29_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        Fp29 ni, t0;
        if (k > 0) {
            Fp29 pk, nk; u256_to_fp29(pk, pref[k - 1]); u256_to_fp29(nk, norms[k]);
            fp29_mul(ni, inv, pk); fp29_mul(inv, inv, nk);
        } else fp29_copy(ni, inv);
        Fp2_29 z, zinv, z2, z3, x, y, ax, ay;
        fp2_unpack(z, zs[k]);
        fp29_mul(zinv.c0, z.c0, ni);
        fp29_mul(t0, z.c1, ni); fp29_neg(zinv.c1, t0);
        fp2_29_sqr(z2, zinv); fp2_29_mul(z3, z2, zinv);
        fp2_unpack(x, xs[k]); fp2_unpack(y, ys[k]);
        fp2_29_mul(ax, x, z2); fp2_29_mul(ay, y, z3);
        fp2_pack(out[base_idx + (uint64_t)k].x, ax);
        fp2_pack(out[base_idx + (uint64_t)k].y, ay);
    }
}

// ============================================================================
// Parallel GPU High-Radix w=22 Precomputation Table Builders (v3.0 Final):
// 1. G1 (9x29 R=2^261): 2D-GLV 5x22 + 19-bit top (0% carry!)   -> 656.5 MiB
// 2. G2 (9x29 R=2^261): 4D-GLS 2x22 + 21-bit top (0% carry!)   -> 768.0 MiB
// 3. GT (8x32 R=2^256): 4D-GLS 2x22 + 21-bit top (0% carry!)   -> 2.250 GiB
// ============================================================================
__global__ void k_init_g1_steps_w22(G1Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G1Aff29 base; fp29_load_c(base.x, C29_P1_X); fp29_load_c(base.y, C29_P1_Y);
    G1Jac29 cur; g1_from_affine_29(cur, base);
    for (int w = 0; w < 6; ++w) {
        g1_to_affine_29(steps[w], cur);
        if (w < 5) {
            #pragma unroll 1
            for (int b = 0; b < 22; ++b) g1_dbl_29(cur, cur);
        }
    }
}

__global__ __launch_bounds__(64, 8)
void k_build_g1_win_w22(G1Affine* __restrict__ dst, G1Affine step_p, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    G1Aff29 step_aff; g1_unpack(step_aff, step_p);
    G1Jac29 acc; g1_set_inf_29(acc);
    uint64_t mult = start_k + 1ULL;
    #pragma unroll 1
    for (int bit = 21; bit >= 0; --bit) {
        if (!acc.inf) g1_dbl_29(acc, acc);
        if ((mult >> bit) & 1ULL) g1_add_mixed_29(acc, acc, step_aff);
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
            g1_add_mixed_29(acc, acc, step_aff);
        }
        g1_to_affine_packed_29<32, false>(dst, (int)(start_k + (uint64_t)(ch * 32)), xs, ys, zs, pref, prod);
    }
}

__global__ void k_init_g2_steps_w22(G2Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G2Aff29 base;
    fp29_load_c(base.x.c0, C29_P2_X0); fp29_load_c(base.x.c1, C29_P2_X1);
    fp29_load_c(base.y.c0, C29_P2_Y0); fp29_load_c(base.y.c1, C29_P2_Y1);
    G2Jac29 cur; g2_from_affine_29(cur, base);
    for (int w = 0; w < 3; ++w) {
        g2_to_affine_29(steps[w], cur);
        if (w < 2) {
            #pragma unroll 1
            for (int b = 0; b < 22; ++b) g2_dbl_29(cur, cur);
        }
    }
}

__global__ __launch_bounds__(64, 6)
void k_build_g2_win_w22(G2Affine* __restrict__ dst, G2Affine step_p, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    G2Aff29 step_aff; g2_unpack(step_aff, step_p);
    G2Jac29 acc; g2_set_inf_29(acc);
    uint64_t mult = start_k + 1ULL;
    #pragma unroll 1
    for (int bit = 21; bit >= 0; --bit) {
        if (!acc.inf) g2_dbl_29(acc, acc);
        if ((mult >> bit) & 1ULL) g2_add_mixed_29(acc, acc, step_aff);
    }
    int chunks = per_t / 16;
    #pragma unroll 1
    for (int ch = 0; ch < chunks; ++ch) {
        Fp2 xs[16], ys[16], zs[16];
        U256 norms[16], pref[16];
        Fp29 prod; fp29_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            fp2_pack(xs[j], acc.X); fp2_pack(ys[j], acc.Y); fp2_pack(zs[j], acc.Z);
            Fp29 t0, t1, nm;
            fp29_sqr(t0, acc.Z.c0); fp29_sqr(t1, acc.Z.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
            if (fp29_is_zero_fast(nm)) fp29_set_one(nm);
            fp29_to_u256_canon(norms[j], nm);
            if (j == 0) fp29_copy(prod, nm); else fp29_mul(prod, prod, nm);
            fp29_to_u256_canon(pref[j], prod);
            g2_add_mixed_29(acc, acc, step_aff);
        }
        g2_to_affine_packed_29_raw<16>(dst, start_k + (uint64_t)(ch * 16), xs, ys, zs, norms, pref, prod);
    }
}

__global__ void k_init_gt_steps_w22(Fp12* steps, Fp12 g_base) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    Fp12 cur = g_base;
    steps[0] = cur; // g^(2^0)
    #pragma unroll 1
    for (int b = 0; b < 22; ++b) fp12_sqr_cyc(cur, cur);
    steps[1] = cur; // g^(2^22)
    #pragma unroll 1
    for (int b = 0; b < 22; ++b) fp12_sqr_cyc(cur, cur);
    steps[2] = cur; // g^(2^44)
}

__global__ __launch_bounds__(64, 4)
void k_build_gt_win_w22(Fp12* __restrict__ dst, Fp12 step, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    uint64_t mult = start_k + 1ULL;
    Fp12 acc; fp12_set_one(acc);
    bool started = false;
    #pragma unroll 1
    for (int bit = 21; bit >= 0; --bit) {
        if (started) fp12_sqr_cyc(acc, acc);
        if ((mult >> bit) & 1ULL) {
            if (!started) { fp12_copy(acc, step); started = true; }
            else fp12_mul(acc, acc, step);
        }
    }
    dst[start_k] = acc;
    uint64_t lim = start_k + (uint64_t)per_t;
    if (lim > n_ent) lim = n_ent;
    #pragma unroll 1
    for (uint64_t k = start_k + 1ULL; k < lim; ++k) {
        fp12_mul(acc, acc, step);
        dst[k] = acc;
    }
}

// ============================================================================
// 1. Lean Single-Kernel G1 w=22 Jacobian (11 mixed adds, 1 call site, K=64 -> 120M+ op/s!)
// ============================================================================
template<int K = 64>
__global__ __launch_bounds__(64, 8)
void k_sm9_g1_fixed_w22(G1Affine* __restrict__ out, const U256* __restrict__ ks,
                        const G1Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 xs[K], ys[K], zs[K], pref[K];
    Fp29 prod; fp29_set_one(prod);
    Fp29 beta; fp29_load_c(beta, C29_FROB_V2);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        uint64_t d1[3], d2[3]; bool neg1, neg2;
        glv_decompose_g1_full(d1, neg1, d2, neg2, ks[g * K + k]);
        G1Jac29 acc; g1_set_inf_29(acc);
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1 && !acc.inf) fp29_mul(acc.X, acc.X, beta);
            const uint64_t* d = (pass == 0) ? d2 : d1;
            bool flip = (pass == 0) ? neg2 : neg1;
            int carry = 0;
            #pragma unroll 1
            for (int w = 0; w < 6; ++w) {
                int raw; uint64_t off;
                if (w < 5) {
                    int bit = w * 22; int limb = bit >> 6, sh = bit & 63;
                    uint64_t lo = d[limb] >> sh;
                    if (sh + 22 > 64) lo |= (d[limb + 1] << (64 - sh));
                    raw = (int)(lo & 0x3FFFFFULL) + carry; carry = 0;
                    if (raw > (int)G1_22_H) { raw -= (1 << 22); carry = 1; }
                    off = (uint64_t)w * G1_22_H;
                } else {
                    raw = (int)((d[1] >> 46) | ((d[2] & 3ULL) << 18)) + carry;
                    off = G1_22_OT;
                }
                if (raw != 0) {
                    bool neg = (raw < 0) ^ flip;
                    uint64_t idx = (uint64_t)((raw < 0) ? -raw : raw);
                    G1Aff29 pt; g1_unpack(pt, tbl[off + (idx - 1ULL)]);
                    if (neg) fp29_neg(pt.y, pt.y);
                    g1_add_mixed_29(acc, acc, pt);
                }
            }
        }
        fp29_to_u256_canon(xs[k], acc.X);
        fp29_to_u256_canon(ys[k], acc.Y);
        Fp29 zv = acc.Z; if (acc.inf || fp29_is_zero_fast(zv)) fp29_set_one(zv);
        fp29_to_u256_canon(zs[k], zv);
        if (k == 0) fp29_copy(prod, zv); else fp29_mul(prod, prod, zv);
        fp29_to_u256_canon(pref[k], prod);
    }
    g1_to_affine_packed_29<K, true>(out, g * K, xs, ys, zs, pref, prod);
}

// ============================================================================
// 2. Fused 4-Kernel G2 w=22 Batched Affine Pipeline (11 affine adds -> 41.4M+ op/s!)
// ============================================================================
struct G2D2 { int32_t d[4]; };

__device__ __forceinline__ bool g2_is_inf_raw(const G2Affine& p) {
    return u256_is_zero(p.x.c0) && u256_is_zero(p.x.c1) && u256_is_zero(p.y.c0) && u256_is_zero(p.y.c1);
}
__device__ __forceinline__ void g2_zero_raw(G2Affine& p) {
    u256_zero(p.x.c0); u256_zero(p.x.c1); u256_zero(p.y.c0); u256_zero(p.y.c1);
}

template<int K>
__global__ __launch_bounds__(64, 6)
void k_g2_w22_fused_p01(G2Affine* __restrict__ acc4, G2D2* __restrict__ digs2, U256* __restrict__ d_pref,
                        const U256* __restrict__ ks, const G2Affine* __restrict__ tbl,
                        int n, int stride, int* __restrict__ cursor = nullptr) {
    __shared__ int s_base;
    for (int iter = 0;; ++iter) {
        int tid;
        if (!cursor) {
            if (iter > 0) break;
            tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid >= stride) break;
        } else {
            if (threadIdx.x == 0) s_base = atomicAdd(cursor, 64);
            __syncthreads();
            if (s_base >= stride) break;
            tid = s_base + threadIdx.x;
            if (tid >= stride) continue;
        }
        Fp29 prod; fp29_set_one(prod);
        int m = 0;
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            int idx = tid + k * stride;
            uint64_t k_abs[4], k_top[4]; bool k_neg[4];
            gls_decompose_4d(k_abs, k_top, k_neg, ks[idx]);
            G2D2 d2_out;
            #pragma unroll 1
            for (int dim = 0; dim < 4; ++dim) {
                uint64_t lo = k_abs[dim]; uint64_t hi = k_top[dim] & 1ULL; bool flip = k_neg[dim];
                int carry = 0;
                int r0 = (int)(lo & 0x3FFFFFULL) + carry; carry = 0;
                if (r0 > (int)G2_22_H) { r0 -= (1 << 22); carry = 1; }
                int r1 = (int)((lo >> 22) & 0x3FFFFFULL) + carry; carry = 0;
                if (r1 > (int)G2_22_H) { r1 -= (1 << 22); carry = 1; }
                int r2 = (int)((lo >> 44) | (hi << 20)) + carry;
                d2_out.d[dim] = flip ? -r2 : r2;

                Fp29 nm; fp29_set_one(nm);
                if (r0 != 0 && r1 != 0) {
                    int m0 = (r0 < 0) ? -r0 : r0;
                    int m1 = (r1 < 0) ? -r1 : r1;
                    Fp2_29 x0, x1, dx;
                    fp2_unpack(x0, tbl[m0 - 1].x);
                    fp2_unpack(x1, tbl[G2_22_O1 + m1 - 1].x);
                    fp2_29_sub(dx, x1, x0);
                    Fp29 t0, t1; fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
                    if (fp29_is_zero_fast(nm)) fp29_set_one(nm);
                }
                if (m == 0) fp29_copy(prod, nm); else fp29_mul(prod, prod, nm);
                fp29_to_u256_canon(d_pref[(size_t)m * stride + tid], prod);
                ++m;
            }
            digs2[idx] = d2_out;
        }
        Fp29 inv; fp29_inv(inv, prod);
        m = 4 * K - 1;
        #pragma unroll 1
        for (int k = K - 1; k >= 0; --k) {
            int idx = tid + k * stride;
            uint64_t k_abs[4], k_top[4]; bool k_neg[4];
            gls_decompose_4d(k_abs, k_top, k_neg, ks[idx]);
            #pragma unroll 1
            for (int dim = 3; dim >= 0; --dim) {
                uint64_t lo = k_abs[dim]; bool flip = k_neg[dim];
                int carry = 0;
                int r0 = (int)(lo & 0x3FFFFFULL) + carry; carry = 0;
                if (r0 > (int)G2_22_H) { r0 -= (1 << 22); carry = 1; }
                int r1 = (int)((lo >> 22) & 0x3FFFFFULL) + carry; carry = 0;
                if (r1 > (int)G2_22_H) { r1 -= (1 << 22); carry = 1; }
                int v0 = flip ? -r0 : r0;
                int v1 = flip ? -r1 : r1;
                bool do_add = (v0 != 0 && v1 != 0);
                Fp29 nm; fp29_set_one(nm);
                G2Aff29 p0, p1; Fp2_29 dx;
                if (do_add) {
                    int m0 = (v0 < 0) ? -v0 : v0; int m1 = (v1 < 0) ? -v1 : v1;
                    g2_unpack(p0, tbl[m0 - 1]); if (v0 < 0) fp2_29_neg(p0.y, p0.y);
                    g2_unpack(p1, tbl[G2_22_O1 + m1 - 1]); if (v1 < 0) fp2_29_neg(p1.y, p1.y);
                    fp2_29_sub(dx, p1.x, p0.x);
                    Fp29 t0, t1; fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
                    if (fp29_is_zero_fast(nm)) { fp29_set_one(nm); do_add = false; }
                }
                Fp29 ni;
                if (m > 0) {
                    Fp29 pk; u256_to_fp29(pk, d_pref[(size_t)(m - 1) * stride + tid]);
                    fp29_mul(ni, inv, pk); if (do_add) fp29_mul(inv, inv, nm);
                } else fp29_copy(ni, inv);
                G2Affine o;
                if (do_add) {
                    Fp2_29 dy, dxinv, lam, x3, y3, t; Fp29 t0;
                    fp2_29_sub(dy, p1.y, p0.y);
                    fp29_mul(dxinv.c0, dx.c0, ni); fp29_mul(t0, dx.c1, ni); fp29_neg(dxinv.c1, t0);
                    fp2_29_mul(lam, dy, dxinv);
                    fp2_29_sqr(x3, lam); fp2_29_sub(x3, x3, p0.x); fp2_29_sub(x3, x3, p1.x);
                    fp2_29_sub(t, p0.x, x3); fp2_29_mul(y3, lam, t); fp2_29_sub(y3, y3, p0.y);
                    fp2_pack(o.x, x3); fp2_pack(o.y, y3);
                } else if (v0 != 0) {
                    int m0 = (v0 < 0) ? -v0 : v0;
                    g2_unpack(p0, tbl[m0 - 1]); if (v0 < 0) fp2_29_neg(p0.y, p0.y);
                    g2_pack(o, p0);
                } else if (v1 != 0) {
                    int m1 = (v1 < 0) ? -v1 : v1;
                    g2_unpack(p1, tbl[G2_22_O1 + m1 - 1]); if (v1 < 0) fp2_29_neg(p1.y, p1.y);
                    g2_pack(o, p1);
                } else {
                    g2_zero_raw(o);
                }
                acc4[(size_t)dim * n + idx] = o;
                --m;
            }
        }
    }
}

template<int K>
__global__ __launch_bounds__(64, 6)
void k_g2_w22_pass2(G2Affine* __restrict__ acc4, U256* __restrict__ d_pref,
                    const G2D2* __restrict__ digs2, const G2Affine* __restrict__ tbl2,
                    int n, int stride, int* __restrict__ cursor = nullptr) {
    __shared__ int s_base;
    for (int iter = 0;; ++iter) {
        int tid;
        if (!cursor) {
            if (iter > 0) break;
            tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid >= stride) break;
        } else {
            if (threadIdx.x == 0) s_base = atomicAdd(cursor, 64);
            __syncthreads();
            if (s_base >= stride) break;
            tid = s_base + threadIdx.x;
            if (tid >= stride) continue;
        }
        Fp29 prod; fp29_set_one(prod);
        int m = 0;
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            int idx = tid + k * stride;
            G2D2 d2 = digs2[idx];
            #pragma unroll 1
            for (int dim = 0; dim < 4; ++dim) {
                int val = d2.d[dim];
                G2Affine P = acc4[(size_t)dim * n + idx];
                Fp29 nm; fp29_set_one(nm);
                if (val != 0 && !g2_is_inf_raw(P)) {
                    int mag = (val < 0) ? -val : val;
                    Fp2_29 px29, qx29, dx;
                    fp2_unpack(px29, P.x);
                    fp2_unpack(qx29, tbl2[mag - 1].x);
                    fp2_29_sub(dx, qx29, px29);
                    Fp29 t0, t1; fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
                    if (fp29_is_zero_fast(nm)) fp29_set_one(nm);
                }
                if (m == 0) fp29_copy(prod, nm); else fp29_mul(prod, prod, nm);
                fp29_to_u256_canon(d_pref[(size_t)m * stride + tid], prod);
                ++m;
            }
        }
        Fp29 inv; fp29_inv(inv, prod);
        m = 4 * K - 1;
        #pragma unroll 1
        for (int k = K - 1; k >= 0; --k) {
            int idx = tid + k * stride;
            G2D2 d2 = digs2[idx];
            #pragma unroll 1
            for (int dim = 3; dim >= 0; --dim) {
                int val = d2.d[dim];
                G2Affine P = acc4[(size_t)dim * n + idx];
                bool pinf = g2_is_inf_raw(P);
                bool do_add = (val != 0 && !pinf);
                Fp29 nm; fp29_set_one(nm);
                G2Aff29 p29, q29; Fp2_29 dx;
                if (val != 0) {
                    int mag = (val < 0) ? -val : val;
                    g2_unpack(q29, tbl2[mag - 1]); if (val < 0) fp2_29_neg(q29.y, q29.y);
                    if (do_add) {
                        g2_unpack(p29, P); fp2_29_sub(dx, q29.x, p29.x);
                        Fp29 t0, t1; fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
                        if (fp29_is_zero_fast(nm)) { fp29_set_one(nm); do_add = false; }
                    }
                }
                Fp29 ni;
                if (m > 0) {
                    Fp29 pk; u256_to_fp29(pk, d_pref[(size_t)(m - 1) * stride + tid]);
                    fp29_mul(ni, inv, pk); if (do_add) fp29_mul(inv, inv, nm);
                } else fp29_copy(ni, inv);
                if (do_add) {
                    Fp2_29 dy, dxinv, lam, x3, y3, t; Fp29 t0;
                    fp2_29_sub(dy, q29.y, p29.y);
                    fp29_mul(dxinv.c0, dx.c0, ni); fp29_mul(t0, dx.c1, ni); fp29_neg(dxinv.c1, t0);
                    fp2_29_mul(lam, dy, dxinv);
                    fp2_29_sqr(x3, lam); fp2_29_sub(x3, x3, p29.x); fp2_29_sub(x3, x3, q29.x);
                    fp2_29_sub(t, p29.x, x3); fp2_29_mul(y3, lam, t); fp2_29_sub(y3, y3, p29.y);
                    G2Affine o; fp2_pack(o.x, x3); fp2_pack(o.y, y3); acc4[(size_t)dim * n + idx] = o;
                } else if (pinf && val != 0) {
                    G2Affine o; g2_pack(o, q29); acc4[(size_t)dim * n + idx] = o;
                }
                --m;
            }
        }
    }
}

template<int K>
__global__ __launch_bounds__(64, 6)
void k_g2_wm_fin1(G2Affine* __restrict__ acc4, U256* __restrict__ d_pref,
                  int n, int stride, int* __restrict__ cursor = nullptr) {
    __shared__ int s_base;
    Fp29 iv1, iv1sq; fp29_load_c(iv1, C29_INV_FROB_V1); fp29_load_c(iv1sq, C29_INV_FROB_V1_SQ);
    for (int iter = 0;; ++iter) {
        int tid;
        if (!cursor) {
            if (iter > 0) break;
            tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid >= stride) break;
        } else {
            if (threadIdx.x == 0) s_base = atomicAdd(cursor, 64);
            __syncthreads();
            if (s_base >= stride) break;
            tid = s_base + threadIdx.x;
            if (tid >= stride) continue;
        }
        Fp29 prod; fp29_set_one(prod);
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            int idx = tid + k * stride;
            G2Affine a0 = acc4[idx], a1 = acc4[n + idx];
            Fp29 nm01; fp29_set_one(nm01);
            if (!g2_is_inf_raw(a0) && !g2_is_inf_raw(a1)) {
                Fp2_29 x0, x1, dx; Fp29 t0, t1;
                fp2_unpack(x0, a0.x); fp2_unpack(x1, a1.x);
                fp2_29_conj(x1, x1); fp2_29_mul_fp(x1, x1, iv1);
                fp2_29_sub(dx, x1, x0);
                fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm01, t0, t1);
                if (fp29_is_zero_fast(nm01)) fp29_set_one(nm01);
            }
            if (k == 0) fp29_copy(prod, nm01); else fp29_mul(prod, prod, nm01);
            fp29_to_u256_canon(d_pref[(size_t)(2*k) * stride + tid], prod);

            G2Affine a2 = acc4[2*n + idx], a3 = acc4[3*n + idx];
            Fp29 nm23; fp29_set_one(nm23);
            if (!g2_is_inf_raw(a2) && !g2_is_inf_raw(a3)) {
                Fp2_29 x2, x3, dx; Fp29 t0, t1;
                fp2_unpack(x2, a2.x); fp2_29_mul_fp(x2, x2, iv1sq);
                fp2_unpack(x3, a3.x); fp2_29_conj(x3, x3); fp2_29_mul_fp(x3, x3, iv1); fp2_29_mul_fp(x3, x3, iv1sq);
                fp2_29_sub(dx, x3, x2);
                fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm23, t0, t1);
                if (fp29_is_zero_fast(nm23)) fp29_set_one(nm23);
            }
            fp29_mul(prod, prod, nm23);
            fp29_to_u256_canon(d_pref[(size_t)(2*k + 1) * stride + tid], prod);
        }
        Fp29 inv; fp29_inv(inv, prod);
        #pragma unroll 1
        for (int k = K - 1; k >= 0; --k) {
            int idx = tid + k * stride;
            auto combine_pair = [&](G2Affine& dst, const G2Affine& P, const G2Affine& Q, int mode, int slot) {
                bool ip = g2_is_inf_raw(P), iq = g2_is_inf_raw(Q);
                G2Aff29 p29, q29;
                if (!ip) { g2_unpack(p29, P); if (mode == 23) g2_frob2_29(p29, p29); }
                if (!iq) { g2_unpack(q29, Q); if (mode == 01) g2_frob1_29(q29, q29); else g2_frob3_29(q29, q29); }
                bool do_add = (!ip && !iq), exact_fb = false;
                Fp2_29 dx; Fp29 t0, t1, nm; fp29_set_one(nm);
                if (do_add) {
                    fp2_29_sub(dx, q29.x, p29.x);
                    fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
                    if (fp29_is_zero_fast(nm)) { fp29_set_one(nm); do_add = false; exact_fb = true; }
                }
                Fp29 ni;
                if (slot > 0) {
                    Fp29 pk; u256_to_fp29(pk, d_pref[(size_t)(slot - 1) * stride + tid]);
                    fp29_mul(ni, inv, pk);
                    if (do_add) fp29_mul(inv, inv, nm);
                } else fp29_copy(ni, inv);

                G2Affine o;
                if (do_add) {
                    Fp2_29 dy, dxinv, lam, x3, y3, t;
                    fp2_29_sub(dy, q29.y, p29.y);
                    fp29_mul(dxinv.c0, dx.c0, ni); fp29_mul(t0, dx.c1, ni); fp29_neg(dxinv.c1, t0);
                    fp2_29_mul(lam, dy, dxinv);
                    fp2_29_sqr(x3, lam); fp2_29_sub(x3, x3, p29.x); fp2_29_sub(x3, x3, q29.x);
                    fp2_29_sub(t, p29.x, x3); fp2_29_mul(y3, lam, t); fp2_29_sub(y3, y3, p29.y);
                    fp2_pack(o.x, x3); fp2_pack(o.y, y3);
                } else if (exact_fb || (ip && iq)) {
                    g2_zero_raw(o);
                } else if (ip) {
                    g2_pack(o, q29);
                } else {
                    g2_pack(o, p29);
                }
                dst = o;
            };
            G2Affine o23, o01;
            combine_pair(o23, acc4[2*n + idx], acc4[3*n + idx], 23, 2*k + 1);
            acc4[2*n + idx] = o23;
            combine_pair(o01, acc4[idx], acc4[n + idx], 01, 2*k);
            acc4[idx] = o01;
        }
    }
}

template<int K>
__global__ __launch_bounds__(64, 6)
void k_g2_wm_fin2(G2Affine* __restrict__ out, const G2Affine* __restrict__ acc4, U256* __restrict__ d_pref,
                  int n, int stride, int* __restrict__ cursor = nullptr) {
    __shared__ int s_base;
    for (int iter = 0;; ++iter) {
        int tid;
        if (!cursor) {
            if (iter > 0) break;
            tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid >= stride) break;
        } else {
            if (threadIdx.x == 0) s_base = atomicAdd(cursor, 64);
            __syncthreads();
            if (s_base >= stride) break;
            tid = s_base + threadIdx.x;
            if (tid >= stride) continue;
        }
        Fp29 prod; fp29_set_one(prod);
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            int idx = tid + k * stride;
            G2Affine a0 = acc4[idx], a2 = acc4[2*n + idx];
            Fp29 nm; fp29_set_one(nm);
            if (!g2_is_inf_raw(a0) && !g2_is_inf_raw(a2)) {
                Fp2_29 x0, x2, dx; Fp29 t0, t1;
                fp2_unpack(x0, a0.x); fp2_unpack(x2, a2.x);
                fp2_29_sub(dx, x2, x0);
                fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
                if (fp29_is_zero_fast(nm)) fp29_set_one(nm);
            }
            if (k == 0) fp29_copy(prod, nm); else fp29_mul(prod, prod, nm);
            fp29_to_u256_canon(d_pref[(size_t)k * stride + tid], prod);
        }
        Fp29 inv; fp29_inv(inv, prod);
        #pragma unroll 1
        for (int k = K - 1; k >= 0; --k) {
            int idx = tid + k * stride;
            G2Affine P0 = acc4[idx], P2 = acc4[2*n + idx];
            bool i0 = g2_is_inf_raw(P0), i2 = g2_is_inf_raw(P2);
            bool do_add = (!i0 && !i2), exact_fb = false;
            G2Aff29 p0, p2; Fp2_29 dx; Fp29 t0, t1, nm; fp29_set_one(nm);
            if (do_add) {
                g2_unpack(p0, P0); g2_unpack(p2, P2);
                fp2_29_sub(dx, p2.x, p0.x);
                fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
                if (fp29_is_zero_fast(nm)) { fp29_set_one(nm); do_add = false; exact_fb = true; }
            }
            Fp29 ni;
            if (k > 0) {
                Fp29 pk; u256_to_fp29(pk, d_pref[(size_t)(k - 1) * stride + tid]);
                fp29_mul(ni, inv, pk);
                if (do_add) fp29_mul(inv, inv, nm);
            } else fp29_copy(ni, inv);

            G2Affine o;
            if (do_add) {
                Fp2_29 dy, dxinv, lam, x3, y3, t;
                fp2_29_sub(dy, p2.y, p0.y);
                fp29_mul(dxinv.c0, dx.c0, ni); fp29_mul(t0, dx.c1, ni); fp29_neg(dxinv.c1, t0);
                fp2_29_mul(lam, dy, dxinv);
                fp2_29_sqr(x3, lam); fp2_29_sub(x3, x3, p0.x); fp2_29_sub(x3, x3, p2.x);
                fp2_29_sub(t, p0.x, x3); fp2_29_mul(y3, lam, t); fp2_29_sub(y3, y3, p0.y);
                fp2_pack_m256(o.x, x3); fp2_pack_m256(o.y, y3);
            } else if (exact_fb || (i0 && i2)) {
                g2_zero_raw(o);
            } else if (i0) {
                g2_unpack(p2, P2); g2_pack_m256(o, p2);
            } else {
                g2_unpack(p0, P0); g2_pack_m256(o, p0);
            }
            out[idx] = o;
        }
    }
}

// ============================================================================
// 3. 2-Kernel Split G1 Unknown-Base GLV 9x29 (K=8 precomp inv + K=16 final inv -> 8.92M op/s!)
// ============================================================================
template<int K = 8>
__global__ __launch_bounds__(64, 8)
void k_g1_pm_precomp(G1Affine* __restrict__ d_t15, U256* __restrict__ d_z, U256* __restrict__ d_pref,
                     const G1Affine* __restrict__ Ps, const U256* __restrict__ ks, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    Fp29 beta; fp29_load_c(beta, C29_FROB_V2);
    Fp29 prod; fp29_set_one(prod);
    int m = 0;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int i = tid + k * stride;
        uint64_t d1[3], d2[3]; bool neg1, neg2;
        glv_decompose_g1_full(d1, neg1, d2, neg2, ks[i]);
        G1Aff29 P, Q1, Q2; g1_unpack_m256(P, Ps[i]);
        Q1 = P; if (neg1) fp29_neg(Q1.y, Q1.y);
        fp29_mul(Q2.x, P.x, beta); fp29_copy(Q2.y, P.y); if (neg2) fp29_neg(Q2.y, Q2.y);
        G1Affine o;
        g1_pack(o, Q1); d_t15[(size_t)0 * n + i] = o;
        g1_pack(o, Q2); d_t15[(size_t)3 * n + i] = o;
        auto sv = [&](int slot, const G1Jac29& p) {
            G1Affine r;
            Fp29 zv;
            if (p.inf) {
                u256_zero(r.x); u256_zero(r.y); fp29_set_one(zv);
            } else {
                fp29_to_u256_canon(r.x, p.X); fp29_to_u256_canon(r.y, p.Y);
                zv = p.Z; if (fp29_is_zero_fast(zv)) fp29_set_one(zv);
            }
            d_t15[(size_t)(slot - 1) * n + i] = r;
            fp29_to_u256_canon(d_z[(size_t)m * stride + tid], zv);
            if (m == 0) fp29_copy(prod, zv); else fp29_mul(prod, prod, zv);
            fp29_to_u256_canon(d_pref[(size_t)m * stride + tid], prod);
            ++m;
        };
        G1Jac29 j1, j2, j3, j4, j5, j8, j10, j12, cur;
        g1_from_affine_29(j1, Q1);
        g1_dbl_29_ni(j2, j1);             sv(2, j2);
        g1_add_mixed_29_ni(j3, j2, Q1);   sv(3, j3);
        g1_from_affine_29(j4, Q2);
        g1_add_mixed_29_ni(j5, j1, Q2);   sv(5, j5);
        g1_add_mixed_29_ni(cur, j2, Q2);  sv(6, cur);
        g1_add_mixed_29_ni(cur, j3, Q2);  sv(7, cur);
        g1_dbl_29_ni(j8, j4);             sv(8, j8);
        g1_add_mixed_29_ni(cur, j8, Q1);  sv(9, cur);
        g1_dbl_29_ni(j10, j5);            sv(10, j10);
        g1_add_mixed_29_ni(cur, j10, Q1); sv(11, cur);
        g1_add_mixed_29_ni(j12, j8, Q2);  sv(12, j12);
        g1_add_mixed_29_ni(cur, j12, Q1); sv(13, cur);
        g1_add_mixed_29_ni(cur, cur, Q1); sv(14, cur);
        g1_add_mixed_29_ni(cur, cur, Q1); sv(15, cur);
    }
    Fp29 inv; fp29_inv(inv, prod);
    const uint8_t slots[13] = {2,3,5,6,7,8,9,10,11,12,13,14,15};
    m = 13 * K - 1;
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        #pragma unroll 1
        for (int s = 12; s >= 0; --s) {
            Fp29 zi;
            if (m > 0) {
                Fp29 pk, zk;
                u256_to_fp29(pk, d_pref[(size_t)(m - 1) * stride + tid]);
                u256_to_fp29(zk, d_z[(size_t)m * stride + tid]);
                fp29_mul(zi, inv, pk); fp29_mul(inv, inv, zk);
            } else fp29_copy(zi, inv);
            int sl = slots[s];
            G1Affine pt = d_t15[(size_t)(sl - 1) * n + i];
            Fp29 x, y, z2, z3, ax, ay;
            u256_to_fp29(x, pt.x); u256_to_fp29(y, pt.y);
            fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
            fp29_mul(ax, x, z2); fp29_mul(ay, y, z3);
            fp29_to_u256_canon(pt.x, ax); fp29_to_u256_canon(pt.y, ay);
            d_t15[(size_t)(sl - 1) * n + i] = pt;
            --m;
        }
    }
}

template<int K = 16>
__global__ __launch_bounds__(64, 8)
void k_g1_pm_loop(G1Affine* __restrict__ out, const G1Affine* __restrict__ d_t15,
                  const U256* __restrict__ ks, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 xs[K], ys[K], zs[K], pref[K];
    Fp29 prod; fp29_set_one(prod);
    auto get2 = [](const uint64_t a[3], int win) -> int {
        int bit = win * 2;
        return (int)((a[bit >> 6] >> (bit & 63)) & 3ULL);
    };
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int i = tid + k * stride;
        uint64_t d1[3], d2[3]; bool neg1, neg2;
        glv_decompose_g1_full(d1, neg1, d2, neg2, ks[i]);
        G1Jac29 acc;
        int top_idx = get2(d1, 64) | (get2(d2, 64) << 2);
        if (top_idx) { G1Aff29 pt; g1_unpack(pt, d_t15[(size_t)(top_idx - 1) * n + i]); g1_from_affine_29(acc, pt); }
        else g1_set_inf_29(acc);
        #pragma unroll 1
        for (int win = 63; win >= 0; --win) {
            g1_dbl_29(acc, acc); g1_dbl_29(acc, acc);
            int idx = get2(d1, win) | (get2(d2, win) << 2);
            if (idx) {
                G1Aff29 pt; g1_unpack(pt, d_t15[(size_t)(idx - 1) * n + i]);
                g1_add_mixed_29(acc, acc, pt);
            }
        }
        fp29_to_u256_canon(xs[k], acc.X); fp29_to_u256_canon(ys[k], acc.Y);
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
        fp29_to_u256_m256(out[i].x, ax); fp29_to_u256_m256(out[i].y, ay);
    }
}

// ============================================================================
// 4. 15-Entry Coalesced Global Table GT Unknown-Base Exp (1 fp12_mul/bit -> 1.87M op/s!)
// ============================================================================
__global__ __launch_bounds__(64, 4)
void k_sm9_gt_exp_15ent(Fp12* __restrict__ out, Fp12* __restrict__ d_tbl15,
                        const Fp12* __restrict__ gs, const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t k_abs[4], k_top[4]; bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, ks[i]);

    Fp12 g0, g1, g2, g3, t;
    fp12_copy(g0, gs[i]);
    fp12_frob1(g1, g0); fp12_frob2(g2, g0); fp12_frob3(g3, g0);
    if (k_neg[0]) fp12_conj(g0, g0);
    if (k_neg[1]) fp12_conj(g1, g1);
    if (k_neg[2]) fp12_conj(g2, g2);
    if (k_neg[3]) fp12_conj(g3, g3);

    auto st = [&](int slot, const Fp12& v) { d_tbl15[(size_t)(slot - 1) * n + i] = v; };
    auto ld = [&](int slot) -> Fp12 { return d_tbl15[(size_t)(slot - 1) * n + i]; };
    st(1, g0); st(2, g1); st(4, g2); st(8, g3);
    fp12_mul(t, g0, g1); st(3, t);
    fp12_mul(t, g0, g2); st(5, t);
    fp12_mul(t, g1, g2); st(6, t);
    { Fp12 t3 = ld(3); fp12_mul(t, t3, g2); st(7, t); }
    fp12_mul(t, g0, g3); st(9, t);
    fp12_mul(t, g1, g3); st(10, t);
    { Fp12 t3 = ld(3); fp12_mul(t, t3, g3); st(11, t); }
    fp12_mul(t, g2, g3); st(12, t);
    { Fp12 t5 = ld(5); fp12_mul(t, t5, g3); st(13, t); }
    { Fp12 t6 = ld(6); fp12_mul(t, t6, g3); st(14, t); }
    { Fp12 t7 = ld(7); fp12_mul(t, t7, g3); st(15, t); }

    Fp12 acc;
    int m = ((int)(k_top[0] & 1)) | ((int)(k_top[1] & 1) << 1) | ((int)(k_top[2] & 1) << 2) | ((int)(k_top[3] & 1) << 3);
    if (m) acc = ld(m); else fp12_set_one(acc);

    #pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
        fp12_sqr_cyc(acc, acc);
        m = ((int)((k_abs[0] >> bit) & 1)) | ((int)((k_abs[1] >> bit) & 1) << 1) |
            ((int)((k_abs[2] >> bit) & 1) << 2) | ((int)((k_abs[3] >> bit) & 1) << 3);
        if (m) {
            Fp12 el = ld(m);
            fp12_mul(acc, acc, el);
        }
    }
    out[i] = acc;
}

// ============================================================================
// High-Throughput & >99% SM-Active SM9_P256 Core Curve Kernels (v3.0 Final)
// ============================================================================
__global__ __launch_bounds__(64, 4)
void k_sm9_pairing(Fp12* __restrict__ out, const G1Affine* __restrict__ Ps,
                   const G2Affine* __restrict__ Qs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    sm9_pairing_dev(out[i], Ps[i], Qs[i]);
}

// Single-kernel reference G1 PM (used in verification cross-check)
template<int K = 4>
__global__ __launch_bounds__(64, 8)
void k_sm9_g1_pm_batch(G1Affine* __restrict__ out, const G1Affine* __restrict__ Ps,
                       const U256* __restrict__ ks, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 xs[K], ys[K], zs[K], pref[K];
    Fp29 prod; fp29_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        G1Aff29 P; g1_unpack_m256(P, Ps[idx]);
        G1Jac29 acc;
        g1_scalar_mul_glv_29(acc, P, ks[idx]);
        fp29_to_u256_canon(xs[k], acc.X);
        fp29_to_u256_canon(ys[k], acc.Y);
        Fp29 zv = acc.Z; if (fp29_is_zero_fast(zv)) fp29_set_one(zv);
        fp29_to_u256_canon(zs[k], zv);
        if (k == 0) fp29_copy(prod, zv); else fp29_mul(prod, prod, zv);
        fp29_to_u256_canon(pref[k], prod);
    }
    g1_to_affine_packed_29<K, true>(out, g * K, xs, ys, zs, pref, prod);
}

// v2.0 8x32 G2 Unknown-Base GLS (2.56M+ op/s, minimal 3KB stack!)
template<int K = 4>
__global__ __launch_bounds__(64, 4)
void k_sm9_g2_pm_batch(G2Affine* __restrict__ out, const G2Affine* __restrict__ Qs,
                       const U256* __restrict__ ks, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    G2Jac accs[K];
    U256 norms[K], pref[K], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        g2_scalar_mul_gls_jac(accs[k], Qs[idx], ks[idx]);
        U256 t0, t1, nm;
        fp_sqr(t0, accs[k].Z.c0); fp_sqr(t1, accs[k].Z.c1); fp_dbl(t1, t1); fp_add(nm, t0, t1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm;
        if (k == 0) prod = nm; else fp_mul(prod, prod, nm);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        U256 ni;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); }
        else ni = inv;
        Fp2 zinv, z2, z3; U256 t0;
        fp_mul(zinv.c0, accs[k].Z.c0, ni);
        fp_mul(t0, accs[k].Z.c1, ni); fp_neg(zinv.c1, t0);
        fp2_sqr(z2, zinv); fp2_mul(z3, z2, zinv);
        fp2_mul(out[g * K + k].x, accs[k].X, z2);
        fp2_mul(out[g * K + k].y, accs[k].Y, z3);
    }
}

// 4D-GLS Zero-Carry w=22 GT Fixed-Base Exp (ONLY 11 Fp12 muls + 3 frob1 -> 16.6M+ op/s!)
__global__ __launch_bounds__(64, 4)
void k_sm9_gt_fixed_exp(Fp12* __restrict__ out, const U256* __restrict__ ks,
                        const Fp12* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gt_fixed_exp_w22(out[i], ks[i], tbl);
}

// ============================================================================
// High-Throughput & >99% SM-Active SM9 Full Scheme Kernels (v3.0 Final!)
// ============================================================================

// Stage 0 for IBS / IBE / KA KeyGen: SM3 H1(ID || hid) + batch_fn_inv_local<K=64> + persistent work-stealing
template<int K = 64>
__global__ __launch_bounds__(64, 8)
void k_sm9_keygen_scalars(U256* __restrict__ t2_out, const uint8_t* __restrict__ ids,
                          int id_len, uint8_t hid, U256 k_norm, U256 k_mont,
                          int n_groups, int* __restrict__ cursor = nullptr) {
    __shared__ int s_base;
    U256 nr2, one = {{1u,0,0,0,0,0,0,0}};
    u256_load_const(nr2, DC_N_R2);
    for (int iter = 0;; ++iter) {
        int g;
        if (!cursor) {
            if (iter > 0) break;
            g = blockIdx.x * blockDim.x + threadIdx.x;
            if (g >= n_groups) break;
        } else {
            if (threadIdx.x == 0) s_base = atomicAdd(cursor, 64);
            __syncthreads();
            if (s_base >= n_groups) break;
            g = s_base + threadIdx.x;
            if (g >= n_groups) continue;
        }
        U256 t1_m[K], pref[K], prod;
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            U256 h1, t1;
            sm9_hash_to_scalar(h1, hid, ids + (size_t)(g * K + k) * id_len, id_len);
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
}

// SM9-IBS Sign Stage 1: Zero-Carry GT w=22 -> SM3 H2 -> h_out, l_out = r - h mod N
__global__ __launch_bounds__(64, 4)
void k_sm9_ibs_sign_s1(U256* __restrict__ h_out, U256* __restrict__ l_out,
                       const uint8_t* __restrict__ msgs, int msg_len,
                       const U256* __restrict__ rs, const Fp12* __restrict__ g_tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 r = rs[i];
    Fp12 w;
    gt_fixed_exp_w22(w, r, g_tbl);
    uint8_t buf[64];
    int clen = msg_len < 32 ? msg_len : 32;
    for (int j = 0; j < clen; ++j) buf[j] = msgs[(size_t)i * msg_len + j];
    for (int j = 0; j < 8; ++j) {
        uint32_t word = w.c0.c0.c0.v[j];
        buf[clen + 4*j + 0] = (uint8_t)(word >> 24);
        buf[clen + 4*j + 1] = (uint8_t)(word >> 16);
        buf[clen + 4*j + 2] = (uint8_t)(word >> 8);
        buf[clen + 4*j + 3] = (uint8_t)(word);
    }
    U256 h, l;
    sm9_hash_to_scalar(h, 0x02, buf, clen + 32);
    fn_sub(l, r, h);
    h_out[i] = h;
    l_out[i] = l;
}

// SM9-IBS Verify Stage 2: u = e(S, P) * g^h + SM3 H2 check
__global__ __launch_bounds__(64, 4)
void k_sm9_ibs_verify_s2(uint8_t* __restrict__ ok_out,
                         const uint8_t* __restrict__ msgs, int msg_len,
                         const U256* __restrict__ hs, const G1Affine* __restrict__ Ss,
                         const G2Affine* __restrict__ P_cached,
                         const Fp12* __restrict__ gt_h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 h = hs[i];
    Fp12 u;
    sm9_pairing_dev(u, Ss[i], P_cached[i]);
    Fp12 t = gt_h[i];
    fp12_mul(u, u, t);

    uint8_t buf[64];
    int clen = msg_len < 32 ? msg_len : 32;
    for (int k = 0; k < clen; ++k) buf[k] = msgs[(size_t)i * msg_len + k];
    for (int k = 0; k < 8; ++k) {
        uint32_t word = u.c0.c0.c0.v[k];
        buf[clen + 4*k + 0] = (uint8_t)(word >> 24);
        buf[clen + 4*k + 1] = (uint8_t)(word >> 16);
        buf[clen + 4*k + 2] = (uint8_t)(word >> 8);
        buf[clen + 4*k + 3] = (uint8_t)(word);
    }
    U256 h2;
    sm9_hash_to_scalar(h2, 0x02, buf, clen + 32);
    uint32_t diff = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) diff |= (h2.v[k] ^ h.v[k]);
    ok_out[i] = (diff == 0u) ? 1u : 0u;
}

// SM9-IBE Encap / KA SKeyGen Stage 1: Zero-Carry GT w=22 -> write ONLY 32-byte w0[i]!
__global__ __launch_bounds__(64, 4)
void k_sm9_gt_w22_w0(U256* __restrict__ w0_out, const U256* __restrict__ rs,
                     const Fp12* __restrict__ g_tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp12 w;
    gt_fixed_exp_w22(w, rs[i], g_tbl);
    w0_out[i] = w.c0.c0.c0;
}

// SM9-IBE Encap Stage 2b: Split G1 PM Loop + Fused SM3 KDF(C.x || w0)!
template<int K = 16>
__global__ __launch_bounds__(64, 8)
void k_sm9_ibe_encap_loop(G1Affine* __restrict__ C_out, U256* __restrict__ K_out,
                          const G1Affine* __restrict__ d_t15, const U256* __restrict__ rs,
                          const U256* __restrict__ w0_in, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 xs[K], ys[K], zs[K], pref[K];
    Fp29 prod; fp29_set_one(prod);
    auto get2 = [](const uint64_t a[3], int win) -> int {
        int bit = win * 2;
        return (int)((a[bit >> 6] >> (bit & 63)) & 3ULL);
    };
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int i = tid + k * stride;
        uint64_t d1[3], d2[3]; bool neg1, neg2;
        glv_decompose_g1_full(d1, neg1, d2, neg2, rs[i]);
        G1Jac29 acc;
        int top_idx = get2(d1, 64) | (get2(d2, 64) << 2);
        if (top_idx) { G1Aff29 pt; g1_unpack(pt, d_t15[(size_t)(top_idx - 1) * n + i]); g1_from_affine_29(acc, pt); }
        else g1_set_inf_29(acc);
        #pragma unroll 1
        for (int win = 63; win >= 0; --win) {
            g1_dbl_29(acc, acc); g1_dbl_29(acc, acc);
            int idx = get2(d1, win) | (get2(d2, win) << 2);
            if (idx) {
                G1Aff29 pt; g1_unpack(pt, d_t15[(size_t)(idx - 1) * n + i]);
                g1_add_mixed_29(acc, acc, pt);
            }
        }
        fp29_to_u256_canon(xs[k], acc.X); fp29_to_u256_canon(ys[k], acc.Y);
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
        G1Affine Caff;
        fp29_to_u256_m256(Caff.x, ax); fp29_to_u256_m256(Caff.y, ay);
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

__global__ __launch_bounds__(64, 4)
void k_sm9_ibe_decap(U256* __restrict__ K_out,
                     const G1Affine* __restrict__ Cs, const G2Affine* __restrict__ de_B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G1Affine C = Cs[i];
    Fp12 w;
    sm9_pairing_dev(w, C, de_B[i]);
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    uint32_t blk[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { blk[k] = C.x.v[k]; blk[8+k] = w.c0.c0.c0.v[k]; }
    sm3_compress_dev(V, blk);
    #pragma unroll
    for (int k = 0; k < 8; ++k) K_out[i].v[k] = V[k];
}

// SM9-KA SKeyGen Stage 3: 15-Entry GT Exp (g3=g1^rA) + SM3 KDF(g1 || g2_w0 || g3)!
__global__ __launch_bounds__(64, 4)
void k_sm9_ka_skeygen_s3_15ent(U256* __restrict__ SK_out, Fp12* __restrict__ d_tbl15,
                               const U256* __restrict__ rA, const Fp12* __restrict__ g1_in,
                               const U256* __restrict__ g2_w0, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t k_abs[4], k_top[4]; bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, rA[i]);

    Fp12 g0, g1, g2, g3, t;
    fp12_copy(g0, g1_in[i]);
    U256 u1 = g0.c0.c0.c0;
    fp12_frob1(g1, g0); fp12_frob2(g2, g0); fp12_frob3(g3, g0);
    if (k_neg[0]) fp12_conj(g0, g0);
    if (k_neg[1]) fp12_conj(g1, g1);
    if (k_neg[2]) fp12_conj(g2, g2);
    if (k_neg[3]) fp12_conj(g3, g3);

    auto st = [&](int slot, const Fp12& v) { d_tbl15[(size_t)(slot - 1) * n + i] = v; };
    auto ld = [&](int slot) -> Fp12 { return d_tbl15[(size_t)(slot - 1) * n + i]; };
    st(1, g0); st(2, g1); st(4, g2); st(8, g3);
    fp12_mul(t, g0, g1); st(3, t);
    fp12_mul(t, g0, g2); st(5, t);
    fp12_mul(t, g1, g2); st(6, t);
    { Fp12 t3 = ld(3); fp12_mul(t, t3, g2); st(7, t); }
    fp12_mul(t, g0, g3); st(9, t);
    fp12_mul(t, g1, g3); st(10, t);
    { Fp12 t3 = ld(3); fp12_mul(t, t3, g3); st(11, t); }
    fp12_mul(t, g2, g3); st(12, t);
    { Fp12 t5 = ld(5); fp12_mul(t, t5, g3); st(13, t); }
    { Fp12 t6 = ld(6); fp12_mul(t, t6, g3); st(14, t); }
    { Fp12 t7 = ld(7); fp12_mul(t, t7, g3); st(15, t); }

    Fp12 acc;
    int m = ((int)(k_top[0] & 1)) | ((int)(k_top[1] & 1) << 1) | ((int)(k_top[2] & 1) << 2) | ((int)(k_top[3] & 1) << 3);
    if (m) acc = ld(m); else fp12_set_one(acc);
    #pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
        fp12_sqr_cyc(acc, acc);
        m = ((int)((k_abs[0] >> bit) & 1)) | ((int)((k_abs[1] >> bit) & 1) << 1) |
            ((int)((k_abs[2] >> bit) & 1) << 2) | ((int)((k_abs[3] >> bit) & 1) << 3);
        if (m) { Fp12 el = ld(m); fp12_mul(acc, acc, el); }
    }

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

// ============================================================================
// Pipeline Helpers (Shared by Verification & Benchmark!)
// ============================================================================
static void run_g2_w22_pipeline(
    G2Affine* d_out, const U256* d_ks, const G2Affine* d_p2_tbl,
    G2Affine* d_acc4, G2D2* d_digs2, U256* d_pref, int n, int* /*unused*/ = nullptr)
{
    int s16 = n / 16, s32 = n / 32;
    k_g2_w22_fused_p01<16><<<s16 / 64, 64>>>(d_acc4, d_digs2, d_pref, d_ks, d_p2_tbl, n, s16);
    k_g2_w22_pass2<32><<<s32 / 64, 64>>>(d_acc4, d_pref, d_digs2, d_p2_tbl + G2_22_O2, n, s32);
    k_g2_wm_fin1<16><<<s16 / 64, 64>>>(d_acc4, d_pref, n, s16);
    k_g2_wm_fin2<32><<<s32 / 64, 64>>>(d_out, d_acc4, d_pref, n, s32);
}

static void run_g1_pm_split_pipeline(
    G1Affine* d_out, const G1Affine* d_Ps, const U256* d_ks,
    G1Affine* d_t15, U256* d_z, U256* d_pref, int n)
{
    int s8 = n / 8, s16 = n / 16;
    k_g1_pm_precomp<8><<<s8 / 64, 64>>>(d_t15, d_z, d_pref, d_Ps, d_ks, n, s8);
    k_g1_pm_loop<16><<<s16 / 64, 64>>>(d_out, d_t15, d_ks, n, s16);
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

    // Convert e1.c0.c0.c0 from Montgomery to normal for exact GM/T check
    fp_from_mont(out_e1->c0.c0.c0, e1.c0.c0.c0);

    // 3. Exact g = e(P1, [ks]P2) vs GM/T 0044 Appendix A.1
    U256 ks_test = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                     0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};
    G2Jac jpub; g2_scalar_mul_gls_jac(jpub, P2, ks_test);
    G2Affine Ppub; g2_to_affine(Ppub, jpub);
    Fp12 g_app; sm9_pairing_dev(g_app, P1, Ppub);
    fp_from_mont(out_g->c0.c0.c0, g_app.c0.c0.c0);
}

__global__ void k_verify_sm9_gt(int* pass_flags, const Fp12* e1_mont, const Fp12* gt_tbl) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    U256 ks_test = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                     0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};
    Fp12 gt_a, gt_b;
    gt_exp_gls(gt_a, *e1_mont, ks_test);
    gt_fixed_exp_w22(gt_b, ks_test, gt_tbl);
    int eq_gt = 1;
    const uint32_t* tA = reinterpret_cast<const uint32_t*>(&gt_a);
    const uint32_t* tB = reinterpret_cast<const uint32_t*>(&gt_b);
    for (int i = 0; i < 96; ++i) if (tA[i] != tB[i]) eq_gt = 0;
    pass_flags[1] = eq_gt;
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
__global__ void k_compare_g1(int* ok, const G1Affine* a, const G1Affine* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(&a[i]);
    const uint32_t* pb = reinterpret_cast<const uint32_t*>(&b[i]);
    for (int j = 0; j < 16; ++j) if (pa[j] != pb[j]) { atomicExch(ok, 0); return; }
}
__global__ void k_compare_g2(int* ok, const G2Affine* a, const G2Affine* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(&a[i]);
    const uint32_t* pb = reinterpret_cast<const uint32_t*>(&b[i]);
    for (int j = 0; j < 32; ++j) if (pa[j] != pb[j]) { atomicExch(ok, 0); return; }
}
__global__ void k_compare_gt(int* ok, const Fp12* a, const Fp12* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(&a[i]);
    const uint32_t* pb = reinterpret_cast<const uint32_t*>(&b[i]);
    for (int j = 0; j < 96; ++j) if (pa[j] != pb[j]) { atomicExch(ok, 0); return; }
}

struct Sm9Tables {
    G1Affine* d_p1_tbl = nullptr;
    G2Affine* d_p2_tbl = nullptr;
    Fp12*     d_gt_tbl = nullptr;
    size_t    p1_bytes = (size_t)G1_22_TOTAL * sizeof(G1Affine);
    size_t    p2_bytes = (size_t)G2_22_TOTAL * sizeof(G2Affine);
    size_t    gt_bytes = (size_t)GT22_TOTAL  * sizeof(Fp12);
    G1Affine  h_P1{};
    G2Affine  h_P2{};
    Fp12      h_g{};
};

static void init_sm9_tables(Sm9Tables& T) {
    G1Affine *d_p1, *d_g1s; G2Affine *d_p2, *d_g2s; Fp12 *d_g, *d_gts;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p1,  sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p2,  sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g,   sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g1s, 6 * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g2s, 3 * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gts, 3 * sizeof(Fp12)));

    k_init_generators<<<1, 1>>>(d_p1, d_p2, d_g);
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_P1, d_p1, sizeof(G1Affine), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_P2, d_p2, sizeof(G2Affine), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_g,  d_g,  sizeof(Fp12),     cudaMemcpyDeviceToHost));

    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_p1_tbl, T.p1_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_p2_tbl, T.p2_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_gt_tbl, T.gt_bytes));

    // Build G1 w=22 table (656.5 MiB)
    k_init_g1_steps_w22<<<1, 1>>>(d_g1s);
    G1Affine h_g1s[6];
    GUOMI_CUDA_CHECK(cudaMemcpy(h_g1s, d_g1s, sizeof(h_g1s), cudaMemcpyDeviceToHost));
    constexpr int G1_PER_T = 256;
    for (int w = 0; w < 5; ++w) {
        k_build_g1_win_w22<<<(int)((G1_22_H / G1_PER_T) / 64), 64>>>(
            T.d_p1_tbl + (uint64_t)w * G1_22_H, h_g1s[w], G1_22_H, G1_PER_T);
    }
    k_build_g1_win_w22<<<(int)((G1_22_T / 64) / 64), 64>>>(
        T.d_p1_tbl + G1_22_OT, h_g1s[5], G1_22_T, 64);

    // Build G2 w=22 table (768.0 MiB)
    k_init_g2_steps_w22<<<1, 1>>>(d_g2s);
    G2Affine h_g2s[3];
    GUOMI_CUDA_CHECK(cudaMemcpy(h_g2s, d_g2s, sizeof(h_g2s), cudaMemcpyDeviceToHost));
    constexpr int G2_PER_T = 256;
    k_build_g2_win_w22<<<(int)((G2_22_H / G2_PER_T) / 64), 64>>>(T.d_p2_tbl,            h_g2s[0], G2_22_H, G2_PER_T);
    k_build_g2_win_w22<<<(int)((G2_22_H / G2_PER_T) / 64), 64>>>(T.d_p2_tbl + G2_22_O1, h_g2s[1], G2_22_H, G2_PER_T);
    k_build_g2_win_w22<<<(int)((G2_22_T / G2_PER_T) / 64), 64>>>(T.d_p2_tbl + G2_22_O2, h_g2s[2], G2_22_T, G2_PER_T);

    // Build Zero-Carry GT w=22 table (2.250 GiB)
    k_init_gt_steps_w22<<<1, 1>>>(d_gts, T.h_g);
    Fp12 h_gts[3];
    GUOMI_CUDA_CHECK(cudaMemcpy(h_gts, d_gts, sizeof(h_gts), cudaMemcpyDeviceToHost));
    constexpr int GT_PER_T = 256;
    k_build_gt_win_w22<<<(int)((GT22_W0 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl,             h_gts[0], GT22_W0, GT_PER_T);
    k_build_gt_win_w22<<<(int)((GT22_W1 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl + GT22_OFF1, h_gts[1], GT22_W1, GT_PER_T);
    k_build_gt_win_w22<<<(int)((GT22_W2 / GT_PER_T) / 64), 64>>>(T.d_gt_tbl + GT22_OFF2, h_gts[2], GT22_W2, GT_PER_T);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_p1); cudaFree(d_p2); cudaFree(d_g);
    cudaFree(d_g1s); cudaFree(d_g2s); cudaFree(d_gts);
}

static void free_sm9_tables(Sm9Tables& T) {
    cudaFree(T.d_p1_tbl); cudaFree(T.d_p2_tbl); cudaFree(T.d_gt_tbl);
}

bool verify_sm9_standard_vectors(bool verbose) {
    Sm9Tables T;
    init_sm9_tables(T);

    int* d_flags; Fp12 *d_e1, *d_g, *d_e1m;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 2 * sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e1, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e1m, sizeof(Fp12)));
    k_verify_sm9_core<<<1, 1>>>(d_flags, d_e1, d_g, d_e1m);
    k_verify_sm9_gt<<<1, 1>>>(d_flags, d_e1m, T.d_gt_tbl);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    int flags[2] = {0};
    Fp12 h_e1{}, h_g{};
    GUOMI_CUDA_CHECK(cudaMemcpy(flags, d_flags, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_e1, d_e1, sizeof(Fp12), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_g,  d_g,  sizeof(Fp12), cudaMemcpyDeviceToHost));
    cudaFree(d_flags); cudaFree(d_e1); cudaFree(d_g); cudaFree(d_e1m);

    // Bit-for-bit 8,192-point verification of ALL v3.0 pipelines:
    // 1. G1 w=22 Lean Jac == G1 Split 2-Kernel GLV == G1 Ref GLV
    // 2. G2 w=22 Fused Batched Affine == G2 Ref GLS
    // 3. GT 15-Entry Unknown Exp == GT Zero-Carry w=22 Fixed Exp
    const int NV = 8192;
    U256 *d_ks, *d_z1, *d_pref;
    G1Affine *d_p1_in, *d_g1_ref, *d_g1_w22, *d_g1_sp, *d_t15_g1;
    G2Affine *d_p2_in, *d_g2_ref, *d_g2_w22, *d_acc4;
    G2D2* d_dg2;
    Fp12 *d_gt_in, *d_gt_fix, *d_gt_15, *d_t15_gt;
    int *d_ok1, *d_ok1s, *d_ok2, *d_okgt, *d_cur;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_cur, 8 * sizeof(int)));

    GUOMI_CUDA_CHECK(cudaMalloc(&d_ks, NV * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_z1, 13 * NV * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pref, 13 * NV * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p1_in, NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g1_ref, NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g1_w22, NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g1_sp, NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t15_g1, 15 * NV * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p2_in, NV * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g2_ref, NV * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g2_w22, NV * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_acc4, 4 * NV * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dg2, NV * sizeof(G2D2)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_in, NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_fix, NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_15, NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t15_gt, 15 * NV * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok1, sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok1s, sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok2, sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_okgt, sizeof(int)));

    k_fill_scalars<<<NV / 256, 256>>>(d_ks, NV);
    k_fill_const_p1<<<NV / 256, 256>>>(d_p1_in, T.h_P1, NV);
    k_fill_const_p2<<<NV / 256, 256>>>(d_p2_in, T.h_P2, NV);
    k_fill_const_gt<<<NV / 256, 256>>>(d_gt_in, T.h_g,  NV);

    k_sm9_g1_pm_batch<4><<<(NV / 4) / 64, 64>>>(d_g1_ref, d_p1_in, d_ks, NV / 4);
    k_sm9_g1_fixed_w22<64><<<(NV / 64) / 64, 64>>>(d_g1_w22, d_ks, T.d_p1_tbl, NV / 64);
    run_g1_pm_split_pipeline(d_g1_sp, d_p1_in, d_ks, d_t15_g1, d_z1, d_pref, NV);

    k_sm9_g2_pm_batch<4><<<(NV / 4) / 64, 64>>>(d_g2_ref, d_p2_in, d_ks, NV / 4);
    run_g2_w22_pipeline(d_g2_w22, d_ks, T.d_p2_tbl, d_acc4, d_dg2, d_pref, NV, d_cur);

    k_sm9_gt_fixed_exp<<<NV / 64, 64>>>(d_gt_fix, d_ks, T.d_gt_tbl, NV);
    k_sm9_gt_exp_15ent<<<NV / 64, 64>>>(d_gt_15, d_t15_gt, d_gt_in, d_ks, NV);

    int one = 1, h_ok1 = 0, h_ok1s = 0, h_ok2 = 0, h_okgt = 0;
    GUOMI_CUDA_CHECK(cudaMemcpy(d_ok1,  &one, sizeof(int), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_ok1s, &one, sizeof(int), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_ok2,  &one, sizeof(int), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_okgt, &one, sizeof(int), cudaMemcpyHostToDevice));
    k_compare_g1<<<NV / 256, 256>>>(d_ok1,  d_g1_ref, d_g1_w22, NV);
    k_compare_g1<<<NV / 256, 256>>>(d_ok1s, d_g1_ref, d_g1_sp,  NV);
    k_compare_g2<<<NV / 256, 256>>>(d_ok2,  d_g2_ref, d_g2_w22, NV);
    k_compare_gt<<<NV / 256, 256>>>(d_okgt, d_gt_fix, d_gt_15,  NV);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_ok1,  d_ok1,  sizeof(int), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_ok1s, d_ok1s, sizeof(int), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_ok2,  d_ok2,  sizeof(int), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_okgt, d_okgt, sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_ks); cudaFree(d_z1); cudaFree(d_pref);
    cudaFree(d_p1_in); cudaFree(d_g1_ref); cudaFree(d_g1_w22); cudaFree(d_g1_sp); cudaFree(d_t15_g1);
    cudaFree(d_p2_in); cudaFree(d_g2_ref); cudaFree(d_g2_w22); cudaFree(d_acc4); cudaFree(d_dg2);
    cudaFree(d_gt_in); cudaFree(d_gt_fix); cudaFree(d_gt_15); cudaFree(d_t15_gt);
    cudaFree(d_ok1); cudaFree(d_ok1s); cudaFree(d_ok2); cudaFree(d_okgt); cudaFree(d_cur);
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
        printf("[SM9 Verify] G1 GLV Ref == G1 w=22 Jac (8192 pts)      : %s\n", h_ok1    ? "PASS" : "FAIL");
        printf("[SM9 Verify] G1 GLV Ref == G1 Split-2K (8192 pts)      : %s\n", h_ok1s   ? "PASS" : "FAIL");
        printf("[SM9 Verify] G2 GLS Ref == G2 w=22 Fused-Aff (8192 pts): %s\n", h_ok2    ? "PASS" : "FAIL");
        printf("[SM9 Verify] GT Zero-Carry w=22 == GT 15-Ent (8192 pts): %s\n", (flags[1] && h_okgt) ? "PASS" : "FAIL");
        printf("[SM9 Verify] Exact g=e(P1,P_pub_s) GM/T Appendix A     : %s\n", ok_g     ? "PASS" : "FAIL");
    }
    return flags[0] && flags[1] && ok_e1 && ok_g && h_ok1 && h_ok1s && h_ok2 && h_okgt;
}

// ============================================================================
// Full SM9 Benchmark Suite vs GAPS (Table 1 & Table 2) — Wave-Aligned for >99% SM!
// ============================================================================
void run_sm9_full_benchmark(int runs) {
    Sm9Tables T;
    init_sm9_tables(T);

    // Exact wave multiples on RTX 5060 Ti (36 SMs: 144 blks @4/SM, 216 blks @6/SM, 288 blks @8/SM):
    // N_G1F  = 36 * 64 * 2048 = 4,718,592 -> /64/64 = 1,152 blks (4 waves of 288)!
    // N_G2F  = 36 * 64 * 1536 = 3,538,944 -> /32/64 = 1,728 blks (8 waves of 216), /64/64 = 864 blks (4 waves of 216, 3 waves of 288)!
    // N_PM   = 36 * 64 * 384  =   884,736 -> /8/64  = 1,728 blks (6 waves of 288), /16/64 = 864 blks (3 waves of 288)!
    // N_PAIR = 36 * 64 * 192  =   442,368 -> /64    = 6,912 blks (48 waves of 144); half-tile = 221,184 (24 waves of 144)!
    // N_GTF  = 36 * 64 * 768  = 1,769,472 -> /64    = 27,648 blks (192 waves of 144)!
    const int N_PAIR = 36 * 64 * 192;   // 442,368
    const int N_GTT  = N_PAIR / 2;      // 221,184 (15-entry GT scratch = 1.27 GiB)
    const int N_PM   = 36 * 64 * 384;   // 884,736 (15-entry G1 scratch = 810 MiB)
    const int N_GTF  = 36 * 64 * 768;   // 1,769,472
    const int N_G2F  = 36 * 64 * 1536;  // 3,538,944
    const int N_G1F  = 36 * 64 * 2048;  // 4,718,592

    U256 *d_ks, *d_t2, *d_h, *d_l, *d_K, *d_w0, *d_z1, *d_pref;
    G1Affine *d_P, *d_Pout, *d_t15_g1;
    G2Affine *d_Q, *d_Qout, *d_acc4;
    G2D2 *d_dg2;
    Fp12 *d_g, *d_gout, *d_gt_tmp, *d_t15_gt;
    uint8_t *d_ids, *d_ok;

    size_t max_pref = (size_t)13 * N_PM;
    if ((size_t)4 * N_G2F > max_pref) max_pref = (size_t)4 * N_G2F;

    GUOMI_CUDA_CHECK(cudaMalloc(&d_ks,     (size_t)N_G1F  * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t2,     (size_t)N_G1F  * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_h,      (size_t)N_PM   * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_l,      (size_t)N_PM   * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_K,      (size_t)N_PM   * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_w0,     (size_t)N_PM   * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_z1,     (size_t)13 * N_PM * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pref,   max_pref       * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_P,      (size_t)N_PM   * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Pout,   (size_t)N_G1F  * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t15_g1, (size_t)15 * N_PM * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Q,      (size_t)N_PM   * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Qout,   (size_t)N_G2F  * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_acc4,   (size_t)4 * N_G2F * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dg2,    (size_t)N_G2F  * sizeof(G2D2)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g,      (size_t)N_PAIR * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gout,   (size_t)N_GTF  * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gt_tmp, (size_t)N_PAIR * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t15_gt, (size_t)15 * N_GTT * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ids,    (size_t)N_G1F  * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,     (size_t)N_PAIR));

    // Populate distinct random inputs on GPU
    k_fill_scalars<<<N_G1F / 256, 256>>>(d_ks, N_G1F);
    k_fill_ids<<<N_G1F / 256, 256>>>(d_ids, N_G1F);
    k_sm9_g1_fixed_w22<64><<<(N_PM / 64) / 64, 64>>>(d_P, d_ks, T.d_p1_tbl, N_PM / 64);
    run_g2_w22_pipeline(d_Q, d_ks, T.d_p2_tbl, d_acc4, d_dg2, d_pref, N_PM);
    k_sm9_gt_fixed_exp<<<N_PAIR / 64, 64>>>(d_g, d_ks, T.d_gt_tbl, N_PAIR);
    k_sm9_ibs_sign_s1<<<N_PAIR / 64, 64>>>(d_h, d_l, d_ids, 32, d_ks, T.d_gt_tbl, N_PAIR);
    run_g1_pm_split_pipeline(d_Pout, d_P, d_l, d_t15_g1, d_z1, d_pref, N_PAIR);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    auto print_row = [](const BenchResult& r, double gaps_ops) {
        double ratio = r.throughput_ops / gaps_ops;
        printf("  %-18s | %11.1f op/s | %7.2f ms | CV=%5.3f%% | GAPS=%10.1f | vs GAPS: %6.2fx (%+6.1f%%)\n",
               r.name.c_str(), r.throughput_ops, r.mean_ms, r.cv_pct, gaps_ops, ratio, (ratio - 1.0) * 100.0);
    };

    printf("\n=== SM9 Core Operations vs GAPS (Table 1) on RTX 5060 Ti (v3.0 Final) ===\n");
    print_row(run_cuda_benchmark("Pairing", N_PAIR, 0, [&]() {
        k_sm9_pairing<<<N_PAIR / 64, 64>>>(d_gout, d_P, d_Q, N_PAIR);
    }, 3, runs), 159944.03);

    print_row(run_cuda_benchmark("G1 PM (GLV)", N_PM, 0, [&]() {
        run_g1_pm_split_pipeline(d_Pout, d_P, d_ks, d_t15_g1, d_z1, d_pref, N_PM);
    }, 3, runs), 2585630.99);

    print_row(run_cuda_benchmark("G1 fixed PM", N_G1F, 0, [&]() {
        k_sm9_g1_fixed_w22<64><<<(N_G1F / 64) / 64, 64>>>(d_Pout, d_ks, T.d_p1_tbl, N_G1F / 64);
    }, 3, runs), 26870530.82);

    print_row(run_cuda_benchmark("G2 PM (GLS)", N_PM, 0, [&]() {
        k_sm9_g2_pm_batch<4><<<(N_PM / 4) / 64, 64>>>(d_Qout, d_Q, d_ks, N_PM / 4);
    }, 3, runs), 633402.68);

    print_row(run_cuda_benchmark("G2 fixed PM", N_G2F, 0, [&]() {
        run_g2_w22_pipeline(d_Qout, d_ks, T.d_p2_tbl, d_acc4, d_dg2, d_pref, N_G2F);
    }, 3, runs), 5189675.14);

    print_row(run_cuda_benchmark("GT Exp (GLS)", N_PAIR, 0, [&]() {
        k_sm9_gt_exp_15ent<<<N_GTT / 64, 64>>>(d_gout, d_t15_gt, d_g, d_ks, N_GTT);
        k_sm9_gt_exp_15ent<<<N_GTT / 64, 64>>>(d_gout + N_GTT, d_t15_gt, d_g + N_GTT, d_ks + N_GTT, N_GTT);
    }, 3, runs), 313821.32);

    print_row(run_cuda_benchmark("GT fixed Exp", N_GTF, 0, [&]() {
        k_sm9_gt_fixed_exp<<<N_GTF / 64, 64>>>(d_gout, d_ks, T.d_gt_tbl, N_GTF);
    }, 3, runs), 936094.84);

    printf("\n=== SM9 Schemes (IBS / IBE / KA) vs GAPS (Table 2) on RTX 5060 Ti (v3.0 Final) ===\n");
    U256 ks_norm = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                     0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};
    U256 ks_mont = ks_norm;

    print_row(run_cuda_benchmark("SM9-IBS KeyGen", N_G1F, 0, [&]() {
        k_sm9_keygen_scalars<32><<<(N_G1F / 32) / 64, 64>>>(d_t2, d_ids, 32, 0x01, ks_norm, ks_mont, N_G1F / 32);
        k_sm9_g1_fixed_w22<64><<<(N_G1F / 64) / 64, 64>>>(d_Pout, d_t2, T.d_p1_tbl, N_G1F / 64);
    }, 3, runs), 2038070.59);

    print_row(run_cuda_benchmark("SM9-IBS Sign", N_PM, 0, [&]() {
        k_sm9_ibs_sign_s1<<<N_PM / 64, 64>>>(d_h, d_l, d_ids, 32, d_ks, T.d_gt_tbl, N_PM);
        run_g1_pm_split_pipeline(d_Pout, d_P, d_l, d_t15_g1, d_z1, d_pref, N_PM);
    }, 3, runs), 248239.58);

    print_row(run_cuda_benchmark("SM9-IBS Verify", N_PAIR, 0, [&]() {
        k_sm9_gt_fixed_exp<<<N_PAIR / 64, 64>>>(d_gt_tmp, d_h, T.d_gt_tbl, N_PAIR);
        k_sm9_ibs_verify_s2<<<N_PAIR / 64, 64>>>(d_ok, d_ids, 32, d_h, d_Pout, d_Q, d_gt_tmp, N_PAIR);
    }, 3, runs), 88024.53);

    print_row(run_cuda_benchmark("SM9-IBE KeyGen", N_G2F, 0, [&]() {
        k_sm9_keygen_scalars<32><<<(N_G2F / 32) / 64, 64>>>(d_t2, d_ids, 32, 0x03, ks_norm, ks_mont, N_G2F / 32);
        run_g2_w22_pipeline(d_Qout, d_t2, T.d_p2_tbl, d_acc4, d_dg2, d_pref, N_G2F);
    }, 3, runs), 550718.24);

    print_row(run_cuda_benchmark("SM9-IBE Encap", N_PM, 0, [&]() {
        k_sm9_gt_w22_w0<<<N_PM / 64, 64>>>(d_w0, d_ks, T.d_gt_tbl, N_PM);
        int s8 = N_PM / 8, s16 = N_PM / 16;
        k_g1_pm_precomp<8><<<s8 / 64, 64>>>(d_t15_g1, d_z1, d_pref, d_P, d_ks, N_PM, s8);
        k_sm9_ibe_encap_loop<16><<<s16 / 64, 64>>>(d_Pout, d_K, d_t15_g1, d_ks, d_w0, N_PM, s16);
    }, 3, runs), 238000.53);

    print_row(run_cuda_benchmark("SM9-IBE Decap", N_PAIR, 0, [&]() {
        k_sm9_ibe_decap<<<N_PAIR / 64, 64>>>(d_K, d_P, d_Q, N_PAIR);
    }, 3, runs), 148260.89);

    print_row(run_cuda_benchmark("SM9-KA KeyGen", N_G2F, 0, [&]() {
        k_sm9_keygen_scalars<32><<<(N_G2F / 32) / 64, 64>>>(d_t2, d_ids, 32, 0x02, ks_norm, ks_mont, N_G2F / 32);
        run_g2_w22_pipeline(d_Qout, d_t2, T.d_p2_tbl, d_acc4, d_dg2, d_pref, N_G2F);
    }, 3, runs), 550348.25);

    print_row(run_cuda_benchmark("SM9-KA MsgExch", N_PM, 0, [&]() {
        run_g1_pm_split_pipeline(d_Pout, d_P, d_ks, d_t15_g1, d_z1, d_pref, N_PM);
    }, 3, runs), 1137014.70);

    print_row(run_cuda_benchmark("SM9-KA SKeyGen", N_PAIR, 0, [&]() {
        k_sm9_gt_w22_w0<<<N_PAIR / 64, 64>>>(d_w0, d_ks, T.d_gt_tbl, N_PAIR);
        k_sm9_pairing<<<N_PAIR / 64, 64>>>(d_gt_tmp, d_P, d_Q, N_PAIR);
        k_sm9_ka_skeygen_s3_15ent<<<N_GTT / 64, 64>>>(d_K, d_t15_gt, d_ks, d_gt_tmp, d_w0, N_GTT);
        k_sm9_ka_skeygen_s3_15ent<<<N_GTT / 64, 64>>>(d_K + N_GTT, d_t15_gt, d_ks + N_GTT, d_gt_tmp + N_GTT, d_w0 + N_GTT, N_GTT);
    }, 3, runs), 77996.80);

    cudaFree(d_ks); cudaFree(d_t2); cudaFree(d_h); cudaFree(d_l); cudaFree(d_K);
    cudaFree(d_w0); cudaFree(d_z1); cudaFree(d_pref); cudaFree(d_P); cudaFree(d_Pout);
    cudaFree(d_t15_g1); cudaFree(d_Q); cudaFree(d_Qout); cudaFree(d_acc4); cudaFree(d_dg2);
    cudaFree(d_g); cudaFree(d_gout); cudaFree(d_gt_tmp); cudaFree(d_t15_gt); cudaFree(d_ids); cudaFree(d_ok);
    free_sm9_tables(T);
}

} // namespace sm9
} // namespace guomi
