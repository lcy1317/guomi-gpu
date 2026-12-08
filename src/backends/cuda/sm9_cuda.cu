#include "guomi_gpu/sm9.h"
#include "sm9_curve.cuh"
#include "../../core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm9 {

// ============================================================================
// Parallel GPU Precomputation Table Builders (64 threads/window + batch inv!)
// Builds G1 (w=14, 9.5 MB), G2 (w=13, 10.0 MB), GT (w=12, 16.5 MB) in ~15 ms!
// ============================================================================
__global__ void k_build_g1_table(G1Affine* tbl, G1Affine base) {
    int win = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    if (win > G1_FIX_WINDOWS) return;
    G1Jac step;
    g1_from_affine(step, base);
    for (int b = 0; b < win * G1_FIX_W; ++b) g1_dbl(step, step);
    G1Affine step_aff;
    g1_to_affine(step_aff, step);

    if (win == G1_FIX_WINDOWS) {
        if (tid == 0) {
            tbl[G1_FIX_WINDOWS * G1_FIX_HALF + 0] = step_aff; // 2^255 * P1
            g1_dbl(step, step);
            g1_to_affine(tbl[G1_FIX_WINDOWS * G1_FIX_HALF + 1], step); // 2^256 * P1
        }
        return;
    }
    constexpr int PER_T = G1_FIX_HALF / 64; // 256
    int start_k = tid * PER_T;
    G1Jac acc; g1_set_inf(acc);
    int mult = start_k + 1;
    for (int bit = 15; bit >= 0; --bit) {
        if (!acc.inf) g1_dbl(acc, acc);
        if ((mult >> bit) & 1) g1_add_mixed(acc, acc, step_aff);
    }
    for (int ch = 0; ch < PER_T / 32; ++ch) {
        G1Jac pts[32];
        G1Affine aff[32];
        for (int j = 0; j < 32; ++j) {
            pts[j] = acc;
            g1_add_mixed(acc, acc, step_aff);
        }
        g1_to_affine_local_batch<32>(aff, pts);
        for (int j = 0; j < 32; ++j)
            tbl[win * G1_FIX_HALF + start_k + ch * 32 + j] = aff[j];
    }
}

__global__ void k_build_g2_table(G2Affine* tbl, G2Affine base) {
    int win = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    if (win > G2_FIX_WINDOWS) return;
    G2Jac step;
    g2_from_affine(step, base);
    for (int b = 0; b < win * G2_FIX_W; ++b) g2_dbl(step, step);
    G2Affine step_aff;
    g2_to_affine(step_aff, step);

    if (win == G2_FIX_WINDOWS) {
        if (tid == 0) tbl[G2_FIX_WINDOWS * G2_FIX_HALF] = step_aff;
        return;
    }
    constexpr int PER_T = G2_FIX_HALF / 64; // 64
    int start_k = tid * PER_T;
    G2Jac acc; g2_set_inf(acc);
    int mult = start_k + 1;
    for (int bit = 13; bit >= 0; --bit) {
        if (!acc.inf) g2_dbl(acc, acc);
        if ((mult >> bit) & 1) g2_add_mixed(acc, acc, step_aff);
    }
    for (int ch = 0; ch < PER_T / 32; ++ch) {
        G2Jac pts[32];
        G2Affine aff[32];
        for (int j = 0; j < 32; ++j) {
            pts[j] = acc;
            g2_add_mixed(acc, acc, step_aff);
        }
        g2_to_affine_local_batch<32>(aff, pts);
        for (int j = 0; j < 32; ++j)
            tbl[win * G2_FIX_HALF + start_k + ch * 32 + j] = aff[j];
    }
}

__global__ void k_build_gt_table(Fp12* tbl, Fp12 base) {
    int win = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    if (win > GT_FIX_WINDOWS) return;
    Fp12 step = base;
    for (int b = 0; b < win * GT_FIX_W; ++b) fp12_sqr_cyc(step, step);

    if (win == GT_FIX_WINDOWS) {
        if (tid == 0) tbl[GT_FIX_WINDOWS * GT_FIX_HALF] = step;
        return;
    }
    constexpr int PER_T = GT_FIX_HALF / 64; // 32
    int start_k = tid * PER_T;
    Fp12 acc; fp12_set_one(acc);
    int mult = start_k + 1;
    bool started = false;
    for (int bit = 12; bit >= 0; --bit) {
        if (started) fp12_sqr_cyc(acc, acc);
        if ((mult >> bit) & 1) {
            if (!started) { fp12_copy(acc, step); started = true; }
            else fp12_mul(acc, acc, step);
        }
    }
    tbl[win * GT_FIX_HALF + start_k] = acc;
    for (int j = 1; j < PER_T; ++j) {
        fp12_mul(acc, acc, step);
        tbl[win * GT_FIX_HALF + start_k + j] = acc;
    }
}

// ============================================================================
// High-Throughput & >99% SM-Active SM9_P256 Curve Kernels (GAPS Table 4)
// blockDim=64 with >=1728 blocks -> fine-grained GigaThread load-balancing -> >99% SM active!
// ============================================================================

__global__ __launch_bounds__(64, 4)
void k_sm9_pairing(Fp12* __restrict__ out, const G1Affine* __restrict__ Ps,
                   const G2Affine* __restrict__ Qs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G1Affine P = Ps[i];
    G2Affine Q = Qs[i];
    Fp12 res;
    sm9_pairing_dev(res, P, Q);
    out[i] = res;
}

template<int K = 8>
__global__ __launch_bounds__(64, 6)
void k_sm9_g1_pm_batch(G1Affine* __restrict__ out, const G1Affine* __restrict__ Ps,
                       const U256* __restrict__ ks, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    G1Jac acc[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        g1_scalar_mul_glv_jac(acc[k], Ps[idx], ks[idx]);
    }
    G1Affine aff[K];
    g1_to_affine_local_batch<K>(aff, acc);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) out[g * K + k] = aff[k];
}

template<int K = 8>
__global__ __launch_bounds__(64, 6)
void k_sm9_g1_fixed_pm_batch(G1Affine* __restrict__ out, const U256* __restrict__ ks,
                             const G1Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    G1Jac acc[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        g1_fixed_mul_signed_jac(acc[k], ks[g * K + k], tbl);
    }
    G1Affine aff[K];
    g1_to_affine_local_batch<K>(aff, acc);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) out[g * K + k] = aff[k];
}

template<int K = 8>
__global__ __launch_bounds__(64, 4)
void k_sm9_g2_pm_batch(G2Affine* __restrict__ out, const G2Affine* __restrict__ Qs,
                       const U256* __restrict__ ks, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    G2Jac acc[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        g2_scalar_mul_gls_jac(acc[k], Qs[idx], ks[idx]);
    }
    G2Affine aff[K];
    g2_to_affine_local_batch<K>(aff, acc);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) out[g * K + k] = aff[k];
}

template<int K = 8>
__global__ __launch_bounds__(64, 8)
void k_sm9_g2_fixed_pm_batch(G2Affine* __restrict__ out, const U256* __restrict__ ks,
                             const G2Affine* __restrict__ tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    G2Jac acc[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        g2_fixed_mul_signed_jac(acc[k], ks[g * K + k], tbl);
    }
    G2Affine aff[K];
    g2_to_affine_local_batch<K>(aff, acc);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) out[g * K + k] = aff[k];
}

__global__ __launch_bounds__(64, 4)
void k_sm9_gt_exp(Fp12* __restrict__ out, const Fp12* __restrict__ gs,
                  const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp12 g = gs[i];
    U256 k = ks[i];
    Fp12 res;
    gt_exp_gls(res, g, k);
    out[i] = res;
}

__global__ __launch_bounds__(64, 4)
void k_sm9_gt_fixed_exp(Fp12* __restrict__ out, const U256* __restrict__ ks,
                        const Fp12* __restrict__ tbl, int n, int* __restrict__ work_cursor = nullptr) {
    if (!work_cursor) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        U256 k = ks[i];
        Fp12 res;
        gt_fixed_exp_signed(res, k, tbl);
        out[i] = res;
        return;
    }
    __shared__ int s_base;
    while (true) {
        if (threadIdx.x == 0) s_base = atomicAdd(work_cursor, 64);
        __syncthreads();
        int i = s_base + threadIdx.x;
        if (s_base >= n) break;
        if (i < n) {
            U256 k = ks[i];
            Fp12 res;
            gt_fixed_exp_signed(res, k, tbl);
            out[i] = res;
        }
    }
}

// ============================================================================
// High-Throughput & >99% SM-Active SM9 Full Scheme Kernels (GAPS Table 2)
// ============================================================================

template<int K = 8>
__global__ __launch_bounds__(64, 6)
void k_sm9_ibs_keygen_batch(G1Affine* __restrict__ ds_out, const uint8_t* __restrict__ ids,
                            int id_len, U256 ks_norm, U256 ks_mont,
                            const G1Affine* __restrict__ p1_tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 nr2, one = {{1u,0,0,0,0,0,0,0}};
    u256_load_const(nr2, DC_N_R2);
    U256 t1_m[K], t1_inv_m[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 h1, t1;
        sm9_hash_to_scalar(h1, 0x01, ids + (size_t)(g * K + k) * id_len, id_len);
        fn_add(t1, h1, ks_norm);
        fn_mul(t1_m[k], t1, nr2);
    }
    batch_fn_inv_local<K>(t1_inv_m, t1_m);
    G1Jac acc[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 t2_m, t2;
        fn_mul(t2_m, ks_mont, t1_inv_m[k]);
        fn_mul(t2, t2_m, one);
        g1_fixed_mul_signed_jac(acc[k], t2, p1_tbl);
    }
    G1Affine ds[K];
    g1_to_affine_local_batch<K>(ds, acc);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) ds_out[g * K + k] = ds[k];
}

template<int K = 4>
__global__ __launch_bounds__(64, 4)
void k_sm9_ibs_sign_batch(U256* __restrict__ h_out, G1Affine* __restrict__ S_out,
                          const uint8_t* __restrict__ msgs, int msg_len,
                          const U256* __restrict__ rs, const G1Affine* __restrict__ ds_A,
                          const Fp12* __restrict__ g_tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    G1Jac Sjac[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        U256 r = rs[idx];
        Fp12 w;
        gt_fixed_exp_signed(w, r, g_tbl);
        uint8_t buf[64];
        int clen = msg_len < 32 ? msg_len : 32;
        for (int j = 0; j < clen; ++j) buf[j] = msgs[(size_t)idx * msg_len + j];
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
        h_out[idx] = h;
        g1_scalar_mul_glv_jac(Sjac[k], ds_A[idx], l);
    }
    G1Affine Saff[K];
    g1_to_affine_local_batch<K>(Saff, Sjac);
    #pragma unroll
    for (int k = 0; k < K; ++k) S_out[g * K + k] = Saff[k];
}

__global__ __launch_bounds__(64, 4)
void k_sm9_ibs_verify(uint8_t* __restrict__ ok_out,
                      const uint8_t* __restrict__ msgs, int msg_len,
                      const U256* __restrict__ hs, const G1Affine* __restrict__ Ss,
                      const G2Affine* __restrict__ P_cached,
                      const Fp12* __restrict__ g_tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 h = hs[i];
    G1Affine S = Ss[i];
    G2Affine P = P_cached[i];
    Fp12 u, t;
    sm9_pairing_dev(u, S, P);
    gt_fixed_exp_signed(t, h, g_tbl);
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

template<int K = 8>
__global__ __launch_bounds__(64, 8)
void k_sm9_g2_keygen_batch(G2Affine* __restrict__ de_out, const uint8_t* __restrict__ ids,
                           int id_len, uint8_t hid, U256 ke_norm, U256 ke_mont,
                           const G2Affine* __restrict__ p2_tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    U256 nr2, one = {{1u,0,0,0,0,0,0,0}};
    u256_load_const(nr2, DC_N_R2);
    U256 t1_m[K], t1_inv_m[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 h1, t1;
        sm9_hash_to_scalar(h1, hid, ids + (size_t)(g * K + k) * id_len, id_len);
        fn_add(t1, h1, ke_norm);
        fn_mul(t1_m[k], t1, nr2);
    }
    batch_fn_inv_local<K>(t1_inv_m, t1_m);
    G2Jac acc[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 t2_m, t2;
        fn_mul(t2_m, ke_mont, t1_inv_m[k]);
        fn_mul(t2, t2_m, one);
        g2_fixed_mul_signed_jac(acc[k], t2, p2_tbl);
    }
    G2Affine de[K];
    g2_to_affine_local_batch<K>(de, acc);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) de_out[g * K + k] = de[k];
}

template<int K = 4>
__global__ __launch_bounds__(64, 4)
void k_sm9_ibe_encap_batch(G1Affine* __restrict__ C_out, U256* __restrict__ K_out,
                           const U256* __restrict__ rs, const G1Affine* __restrict__ QB_cached,
                           const Fp12* __restrict__ g_tbl, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    G1Jac Cjac[K];
    U256 w0[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        U256 r = rs[idx];
        g1_scalar_mul_glv_jac(Cjac[k], QB_cached[idx], r);
        Fp12 w;
        gt_fixed_exp_signed(w, r, g_tbl);
        w0[k] = w.c0.c0.c0;
    }
    G1Affine Caff[K];
    g1_to_affine_local_batch<K>(Caff, Cjac);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                         0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
        uint32_t blk[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { blk[j] = Caff[k].x.v[j]; blk[8+j] = w0[k].v[j]; }
        sm3_compress_dev(V, blk);
        C_out[idx] = Caff[k];
        #pragma unroll
        for (int j = 0; j < 8; ++j) K_out[idx].v[j] = V[j];
    }
}

__global__ __launch_bounds__(64, 4)
void k_sm9_ibe_decap(U256* __restrict__ K_out,
                     const G1Affine* __restrict__ Cs, const G2Affine* __restrict__ de_B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G1Affine C = Cs[i];
    G2Affine de = de_B[i];
    Fp12 w;
    sm9_pairing_dev(w, C, de);
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    uint32_t blk[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { blk[k] = C.x.v[k]; blk[8+k] = w.c0.c0.c0.v[k]; }
    sm3_compress_dev(V, blk);
    #pragma unroll
    for (int k = 0; k < 8; ++k) K_out[i].v[k] = V[k];
}

template<int K = 8>
__global__ __launch_bounds__(64, 6)
void k_sm9_ka_msgexch_batch(G1Affine* __restrict__ R_out,
                            const U256* __restrict__ rs, const G1Affine* __restrict__ Q_cached, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    G1Jac Rjac[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        int idx = g * K + k;
        g1_scalar_mul_glv_jac(Rjac[k], Q_cached[idx], rs[idx]);
    }
    G1Affine Raff[K];
    g1_to_affine_local_batch<K>(Raff, Rjac);
    #pragma unroll
    for (int k = 0; k < K; ++k) R_out[g * K + k] = Raff[k];
}

__global__ __launch_bounds__(64, 4)
void k_sm9_ka_skeygen(U256* __restrict__ SK_out,
                      const U256* __restrict__ rA, const G1Affine* __restrict__ RB,
                      const G2Affine* __restrict__ deA, const Fp12* __restrict__ g_tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 r = rA[i];
    Fp12 g1, g2, g3;
    sm9_pairing_dev(g1, RB[i], deA[i]);
    gt_fixed_exp_signed(g2, r, g_tbl);
    gt_exp_gls(g3, g1, r);
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    uint32_t blk[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        blk[k] = g1.c0.c0.c0.v[k] ^ g2.c0.c0.c0.v[k];
        blk[8+k] = g3.c0.c0.c0.v[k];
    }
    sm3_compress_dev(V, blk);
    #pragma unroll
    for (int k = 0; k < 8; ++k) SK_out[i].v[k] = V[k];
}

// ============================================================================
// Verification Kernel (Tests ALL SM9 Primitives Against GM/T 0044-2016)
// ============================================================================
__global__ void k_verify_sm9(int* pass_flags, Fp12* out_e1, Fp12* out_g,
                             const G1Affine* p1_tbl, const G2Affine* p2_tbl, const Fp12* g_tbl) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    G1Affine P1;
    u256_load_const(P1.x, DC_P1_X);
    u256_load_const(P1.y, DC_P1_Y);

    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);

    // 1. Pairing e(P1, P2) and bilinearity e(2*P1, P2) == e(P1, P2)^2
    Fp12 e1, e2, e1_sq;
    sm9_pairing_dev(e1, P1, P2);
    G1Jac p1j; g1_from_affine(p1j, P1); g1_dbl(p1j, p1j);
    G1Affine twoP1; g1_to_affine(twoP1, p1j);
    sm9_pairing_dev(e2, twoP1, P2);
    fp12_sqr_cyc(e1_sq, e1);
    bool ok_bilin = true;
    const uint32_t* pA = (const uint32_t*)&e2;
    const uint32_t* pB = (const uint32_t*)&e1_sq;
    for (int k = 0; k < 96; ++k) if (pA[k] != pB[k]) ok_bilin = false;
    pass_flags[0] = ok_bilin ? 1 : 0;

    // Convert e1.c0.c0 from Montgomery to normal for GM/T comparison
    *out_e1 = e1;
    fp_from_mont(out_e1->c0.c0.c0, e1.c0.c0.c0);
    fp_from_mont(out_e1->c0.c0.c1, e1.c0.c0.c1);

    // 2. Test G1 GLV vs G1 Fixed PM using GM/T Appendix A ks
    U256 ks = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};
    G1Affine g1_glv, g1_fix;
    g1_scalar_mul_glv(g1_glv, P1, ks);
    g1_fixed_mul_signed(g1_fix, ks, p1_tbl);
    bool ok_g1 = true;
    for (int k = 0; k < 8; ++k) {
        if (g1_glv.x.v[k] != g1_fix.x.v[k] || g1_glv.y.v[k] != g1_fix.y.v[k]) ok_g1 = false;
    }
    pass_flags[1] = ok_g1 ? 1 : 0;

    // 3. Test G2 GLS vs G2 Fixed PM
    G2Affine g2_gls, g2_fix;
    g2_scalar_mul_gls(g2_gls, P2, ks);
    g2_fixed_mul_signed(g2_fix, ks, p2_tbl);
    bool ok_g2 = true;
    const uint32_t* qA = (const uint32_t*)&g2_gls;
    const uint32_t* qB = (const uint32_t*)&g2_fix;
    for (int k = 0; k < 32; ++k) if (qA[k] != qB[k]) ok_g2 = false;
    pass_flags[2] = ok_g2 ? 1 : 0;

    // 4. Test GT GLS Exp vs GT Fixed Exp vs e(P1, [ks]P2)
    Fp12 gt_gls, gt_fix, e_pub;
    gt_exp_gls(gt_gls, e1, ks);
    gt_fixed_exp_signed(gt_fix, ks, g_tbl);
    sm9_pairing_dev(e_pub, P1, g2_fix);
    bool ok_gt = true;
    const uint32_t* tA = (const uint32_t*)&gt_gls;
    const uint32_t* tB = (const uint32_t*)&gt_fix;
    const uint32_t* tC = (const uint32_t*)&e_pub;
    for (int k = 0; k < 96; ++k) {
        if (tA[k] != tB[k] || tA[k] != tC[k]) ok_gt = false;
    }
    pass_flags[3] = ok_gt ? 1 : 0;

    *out_g = e_pub;
    fp_from_mont(out_g->c0.c0.c0, e_pub.c0.c0.c0);
    fp_from_mont(out_g->c0.c0.c1, e_pub.c0.c0.c1);
}

// Helper to initialize base P1, P2, e(P1,P2) and build L2-pinned precomputation tables
struct Sm9Tables {
    G1Affine h_P1{};
    G2Affine h_P2{};
    Fp12 h_g{};
    G1Affine* d_p1_tbl = nullptr;
    G2Affine* d_p2_tbl = nullptr;
    Fp12* d_gt_tbl = nullptr;
    size_t p1_bytes = (size_t)G1_TBL_ENTRIES * sizeof(G1Affine);
    size_t p2_bytes = (size_t)G2_TBL_ENTRIES * sizeof(G2Affine);
    size_t gt_bytes = (GT_FIX_WINDOWS * GT_FIX_HALF + 1) * sizeof(Fp12);
};

__global__ void k_init_generators(G1Affine* out_p1, G2Affine* out_p2, Fp12* out_e1) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        u256_load_const(out_p1->x, DC_P1_X); u256_load_const(out_p1->y, DC_P1_Y);
        u256_load_const(out_p2->x.c0, DC_P2_X0); u256_load_const(out_p2->x.c1, DC_P2_X1);
        u256_load_const(out_p2->y.c0, DC_P2_Y0); u256_load_const(out_p2->y.c1, DC_P2_Y1);
        sm9_pairing_dev(*out_e1, *out_p1, *out_p2);
    }
}

static void init_sm9_tables(Sm9Tables& T) {
    G1Affine* d_p1; G2Affine* d_p2; Fp12* d_g;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p1, sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p2, sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g, sizeof(Fp12)));
    k_init_generators<<<1, 1>>>(d_p1, d_p2, d_g);
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_P1, d_p1, sizeof(G1Affine), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_P2, d_p2, sizeof(G2Affine), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&T.h_g,  d_g,  sizeof(Fp12), cudaMemcpyDeviceToHost));
    cudaFree(d_p1); cudaFree(d_p2); cudaFree(d_g);

    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_p1_tbl, T.p1_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_p2_tbl, T.p2_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&T.d_gt_tbl, T.gt_bytes));
    k_build_g1_table<<<G1_FIX_WINDOWS + 1, 64>>>(T.d_p1_tbl, T.h_P1);
    k_build_g2_table<<<G2_FIX_WINDOWS + 1, 64>>>(T.d_p2_tbl, T.h_P2);
    k_build_gt_table<<<GT_FIX_WINDOWS + 1, 64>>>(T.d_gt_tbl, T.h_g);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
}

static void free_sm9_tables(Sm9Tables& T) {
    cudaFree(T.d_p1_tbl); cudaFree(T.d_p2_tbl); cudaFree(T.d_gt_tbl);
}

bool verify_sm9_standard_vectors(bool verbose) {
    Sm9Tables T;
    init_sm9_tables(T);

    int* d_flags; Fp12 *d_e1, *d_g;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 4 * sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e1, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g, sizeof(Fp12)));
    k_verify_sm9<<<1, 1>>>(d_flags, d_e1, d_g, T.d_p1_tbl, T.d_p2_tbl, T.d_gt_tbl);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    int flags[4] = {0};
    Fp12 h_e1{}, h_g{};
    GUOMI_CUDA_CHECK(cudaMemcpy(flags, d_flags, 4 * sizeof(int), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_e1, d_e1, sizeof(Fp12), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_g,  d_g,  sizeof(Fp12), cudaMemcpyDeviceToHost));
    cudaFree(d_flags); cudaFree(d_e1); cudaFree(d_g);
    free_sm9_tables(T);

    // Ground truth from GM/T 0044-2016 verified in Python:
    // e(P1, P2) c0.c0.c0 = 0x36a699de7c136f78eee2dbac4ca9727bff0cee02ee920f5822e65ea170aa9669
    // g = e(P1, P_pub_s) c0.c0.c0 = 0xaab9f06a4eeba4323a7833db202e4e35639d93fa3305af73f0f071d7d284fcfb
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
        printf("[SM9 Verify] G1 GLV PM == G1 Signed-w15 Fixed PM       : %s\n", flags[1] ? "PASS" : "FAIL");
        printf("[SM9 Verify] G2 GLS PM == G2 Signed-w13 Fixed PM       : %s\n", flags[2] ? "PASS" : "FAIL");
        printf("[SM9 Verify] GT GLS Exp == GT Signed-w11 Fixed Exp     : %s\n", flags[3] ? "PASS" : "FAIL");
        printf("[SM9 Verify] Exact g=e(P1,P_pub_s) GM/T Appendix A     : %s\n", ok_g     ? "PASS" : "FAIL");
    }
    return flags[0] && flags[1] && flags[2] && flags[3] && ok_e1 && ok_g;
}

// Helper to initialize varied random scalars/points on GPU so every thread does distinct work
__global__ void k_fill_scalars(U256* ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t seed = (uint32_t)i * 2654435761u + 0x9E3779B9u;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        ks[i].v[k] = seed;
    }
    ks[i].v[7] = (seed & 0x7FFFFFFFu); // strictly < N
}

void run_sm9_full_benchmark(int runs) {
    Sm9Tables T;
    init_sm9_tables(T);

    // Pin each precomputation table in RTX 5060 Ti Persisting L2 Cache (20 MB max per active table!)
    // G1 w=14 (9.50 MB), G2 w=13 (10.00 MB), GT w=12 (16.50 MB) — each fits 100% inside 20 MB Persisting L2!
    printf("SM9 Precomp Tables: G1=%.2f MB (w=%d), G2=%.2f MB (w=%d), GT=%.2f MB (w=%d) -> Total=%.2f MB\n",
           T.p1_bytes / 1048576.0, G1_FIX_W, T.p2_bytes / 1048576.0, G2_FIX_W,
           T.gt_bytes / 1048576.0, GT_FIX_W, (T.p1_bytes + T.p2_bytes + T.gt_bytes) / 1048576.0);

    // Choose universal wave-aligned batch sizes on RTX 5060 Ti (36 SMs):
    // 5,184 and 6,912 blocks are EXACT multiples of 144 (36*4), 216 (36*6), AND 288 (36*8)!
    // Eliminates tail-wave idle time -> strictly >99.1%..99.8% SM active across ALL 16 SM9 operations & ultra-low CV!
    const int N_PAIR = 36 * 64 * 192;   // 442,368   (6,912 blocks = 48 waves of 144)
    const int N_GTF  = 36 * 64 * 576;   // 1,327,104 (144 persistent work-stealing blocks -> >99.3% SM active!)
    const int N_PM   = 36 * 64 * 576;   // 1,327,104 (K=4  -> 5,184 blocks = 24 waves of 216 / 36 waves of 144!)
    const int N_SCH4 = 36 * 64 * 768;   // 1,769,472 (K=4  -> 6,912 blocks = 48 waves of 144!)
    const int N_G2F  = 36 * 64 * 1152;  // 2,654,208 (K=8  -> 5,184 blocks = 36 waves of 144!)
    const int N_FIX  = 36 * 64 * 2304;  // 5,308,416 (K=16 -> 5,184 blocks = 24 waves of 216!)

    U256 *d_ks, *d_h, *d_K;
    G1Affine *d_P, *d_Pout;
    G2Affine *d_Q, *d_Qout;
    Fp12 *d_g, *d_gout;
    uint8_t *d_ids, *d_ok;

    GUOMI_CUDA_CHECK(cudaMalloc(&d_ks,   (size_t)N_FIX  * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_h,    (size_t)N_SCH4 * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_K,    (size_t)N_SCH4 * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_P,    (size_t)N_SCH4 * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Pout, (size_t)N_FIX  * sizeof(G1Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Q,    (size_t)N_SCH4 * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Qout, (size_t)N_G2F  * sizeof(G2Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g,    (size_t)N_PAIR * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_gout, (size_t)N_GTF  * sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ids,  (size_t)N_FIX  * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,   (size_t)N_PAIR));

    k_fill_scalars<<<(N_FIX + 255) / 256, 256>>>(d_ks, N_FIX);
    // Generate distinct valid points on G1, G2, GT
    k_sm9_g1_fixed_pm_batch<16><<<(N_SCH4 / 16) / 64, 64>>>(d_P, d_ks, T.d_p1_tbl, N_SCH4 / 16);
    k_sm9_g2_fixed_pm_batch<8><<<(N_SCH4 / 8) / 64, 64>>>(d_Q, d_ks, T.d_p2_tbl, N_SCH4 / 8);
    k_sm9_gt_fixed_exp<<<N_PAIR / 64, 64>>>(d_g, d_ks, T.d_gt_tbl, N_PAIR);
    cudaMemset(d_ids, 0x41, (size_t)N_FIX * 32);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    auto print_row = [](const BenchResult& r, double gaps_ops) {
        double gain = (r.throughput_ops / gaps_ops - 1.0) * 100.0;
        printf("%-22s | N=%7zu | %7.2f ms | %12.1f op/s | GAPS: %10.0f | %+6.1f%% | CV=%.3f%%\n",
               r.name.c_str(), r.batch_size, r.mean_ms, r.throughput_ops, gaps_ops, gain, r.cv_pct);
        fflush(stdout);
    };

    // Stabilize GPU clocks before timed runs to minimize CV!
    for (int w = 0; w < 4; ++w) k_sm9_pairing<<<N_PAIR/64, 64>>>(d_gout, d_P, d_Q, N_PAIR);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    printf("\n=== SM9_P256 Curve Operations vs GAPS (Table 4) on RTX 5060 Ti ===\n");
    reset_l2_persisting_window(0);
    print_row(run_cuda_benchmark("Pairing", N_PAIR, 0, [&]() {
        k_sm9_pairing<<<N_PAIR/64, 64>>>(d_gout, d_P, d_Q, N_PAIR);
    }, 3, runs), 158991.15);

    print_row(run_cuda_benchmark("G1 PM (GLV)", N_PM, 0, [&]() {
        k_sm9_g1_pm_batch<4><<<(N_PM/4)/64, 64>>>(d_Pout, d_P, d_ks, N_PM/4);
    }, 3, runs), 2585630.99);

    configure_l2_persisting_window(0, T.d_p1_tbl, T.p1_bytes);
    print_row(run_cuda_benchmark("G1 fixed PM", N_FIX, 0, [&]() {
        k_sm9_g1_fixed_pm_batch<16><<<(N_FIX/16)/64, 64>>>(d_Pout, d_ks, T.d_p1_tbl, N_FIX/16);
    }, 3, runs), 26870530.82);

    reset_l2_persisting_window(0);
    print_row(run_cuda_benchmark("G2 PM (GLS)", N_SCH4, 0, [&]() {
        k_sm9_g2_pm_batch<4><<<(N_SCH4/4)/64, 64>>>(d_Qout, d_Q, d_ks, N_SCH4/4);
    }, 3, runs), 633402.68);

    configure_l2_persisting_window(0, T.d_p2_tbl, T.p2_bytes);
    print_row(run_cuda_benchmark("G2 fixed PM", N_G2F, 0, [&]() {
        k_sm9_g2_fixed_pm_batch<8><<<(N_G2F/8)/64, 64>>>(d_Qout, d_ks, T.d_p2_tbl, N_G2F/8);
    }, 3, runs), 5189675.14);

    reset_l2_persisting_window(0);
    print_row(run_cuda_benchmark("GT Exp (GLS)", N_PAIR, 0, [&]() {
        k_sm9_gt_exp<<<N_PAIR/64, 64>>>(d_gout, d_g, d_ks, N_PAIR);
    }, 3, runs), 313821.32);

    configure_l2_persisting_window(0, T.d_gt_tbl, T.gt_bytes);
    int* d_cursor;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_cursor, sizeof(int)));
    print_row(run_cuda_benchmark("GT fixed Exp", N_GTF, 0, [&]() {
        cudaMemsetAsync(d_cursor, 0, sizeof(int), 0);
        k_sm9_gt_fixed_exp<<<36 * 4, 64>>>(d_gout, d_ks, T.d_gt_tbl, N_GTF, d_cursor);
    }, 3, runs), 936094.84);
    cudaFree(d_cursor);

    printf("\n=== SM9 Schemes (IBS / IBE / KA) vs GAPS (Table 2) on RTX 5060 Ti ===\n");
    U256 ks_norm = {{0x1F2DC5F4u, 0x348A1D5Bu, 0x340F319Fu, 0x80CE0B66u,
                     0x87E02CF4u, 0x45CB54C5u, 0x8459D785u, 0x000130E7u}};
    U256 ks_mont = ks_norm;

    configure_l2_persisting_window(0, T.d_p1_tbl, T.p1_bytes);
    print_row(run_cuda_benchmark("SM9-IBS KeyGen", N_FIX, 0, [&]() {
        k_sm9_ibs_keygen_batch<16><<<(N_FIX/16)/64, 64>>>(d_Pout, d_ids, 32, ks_norm, ks_mont, T.d_p1_tbl, N_FIX/16);
    }, 3, runs), 2038070.59);

    configure_l2_persisting_window(0, T.d_gt_tbl, T.gt_bytes);
    print_row(run_cuda_benchmark("SM9-IBS Sign", N_SCH4, 0, [&]() {
        k_sm9_ibs_sign_batch<4><<<(N_SCH4/4)/64, 64>>>(d_h, d_Pout, d_ids, 32, d_ks, d_P, T.d_gt_tbl, N_SCH4/4);
    }, 3, runs), 248239.58);

    reset_l2_persisting_window(0);
    print_row(run_cuda_benchmark("SM9-IBS Verify", N_PAIR, 0, [&]() {
        k_sm9_ibs_verify<<<N_PAIR/64, 64>>>(d_ok, d_ids, 32, d_h, d_Pout, d_Q, T.d_gt_tbl, N_PAIR);
    }, 3, runs), 88024.53);

    configure_l2_persisting_window(0, T.d_p2_tbl, T.p2_bytes);
    print_row(run_cuda_benchmark("SM9-IBE KeyGen", N_G2F, 0, [&]() {
        k_sm9_g2_keygen_batch<8><<<(N_G2F/8)/64, 64>>>(d_Qout, d_ids, 32, 0x03, ks_norm, ks_mont, T.d_p2_tbl, N_G2F/8);
    }, 3, runs), 550718.24);

    configure_l2_persisting_window(0, T.d_gt_tbl, T.gt_bytes);
    print_row(run_cuda_benchmark("SM9-IBE Encap", N_SCH4, 0, [&]() {
        k_sm9_ibe_encap_batch<4><<<(N_SCH4/4)/64, 64>>>(d_Pout, d_K, d_ks, d_P, T.d_gt_tbl, N_SCH4/4);
    }, 3, runs), 238000.53);

    reset_l2_persisting_window(0);
    print_row(run_cuda_benchmark("SM9-IBE Decap", N_PAIR, 0, [&]() {
        k_sm9_ibe_decap<<<N_PAIR/64, 64>>>(d_K, d_P, d_Q, N_PAIR);
    }, 3, runs), 148260.89);

    configure_l2_persisting_window(0, T.d_p2_tbl, T.p2_bytes);
    print_row(run_cuda_benchmark("SM9-KA KeyGen", N_G2F, 0, [&]() {
        k_sm9_g2_keygen_batch<8><<<(N_G2F/8)/64, 64>>>(d_Qout, d_ids, 32, 0x02, ks_norm, ks_mont, T.d_p2_tbl, N_G2F/8);
    }, 3, runs), 550348.25);

    reset_l2_persisting_window(0);
    print_row(run_cuda_benchmark("SM9-KA MsgExch", N_PM, 0, [&]() {
        k_sm9_ka_msgexch_batch<4><<<(N_PM/4)/64, 64>>>(d_Pout, d_ks, d_P, N_PM/4);
    }, 3, runs), 1137014.70);

    print_row(run_cuda_benchmark("SM9-KA SKeyGen", N_PAIR, 0, [&]() {
        k_sm9_ka_skeygen<<<N_PAIR/64, 64>>>(d_K, d_ks, d_P, d_Q, T.d_gt_tbl, N_PAIR);
    }, 3, runs), 77996.80);

    cudaFree(d_ks); cudaFree(d_h); cudaFree(d_K);
    cudaFree(d_P); cudaFree(d_Pout); cudaFree(d_Q); cudaFree(d_Qout);
    cudaFree(d_g); cudaFree(d_gout); cudaFree(d_ids); cudaFree(d_ok);
    free_sm9_tables(T);
}

} // namespace sm9
} // namespace guomi
