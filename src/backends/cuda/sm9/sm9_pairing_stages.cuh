#pragma once
#include "sm9_v6_coop.cuh"

namespace guomi::sm9 {

// v8.0 Zero-Spill In-Place Fp2 Batch Inversion for Final-Exp Easy Stage (arbitrary n safe)
template<int K = 16>
__global__ __launch_bounds__(32, 16)
void k_fe_easy_inv(Fp2* __restrict__ d_F, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    int cnt = 0;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int i = tid + k * stride;
        if (i >= n) break;
        Fp2 F = d_F[i];
        U256 u0, u1, nm; fp_sqr(u0, F.c0); fp_sqr(u1, F.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
        cnt = k + 1;
    }
    if (cnt == 0) return;
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = cnt - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni, u0;
        if (k > 0) { fp_mul(ni, inv, pref[k - 1]); fp_mul(inv, inv, norms[k]); } else ni = inv;
        Fp2 F = d_F[i], Finv;
        fp_mul(Finv.c0, F.c0, ni); fp_mul(u0, F.c1, ni); fp_neg(Finv.c1, u0);
        d_F[i] = Finv;
    }
}


// Cold out-of-line degenerate root-of-unity fallback so k_exp_t_p2 runs at OCC=16 (REG<=128, 0 spills!)
static __device__ __noinline__ void kara_det0_fallback(Fp12* __restrict__ dst, const Fp12* __restrict__ src) {
    Fp12 r = *src;
    #pragma unroll 1
    for (int s = 0; s < 40; ++s) fp12_sqr_cyc(r, r);
    *dst = r;
}

template<int K = 32>
__global__ __launch_bounds__(32, 8)
void k_exp_t_p2(Fp12* __restrict__ d_out, const KaraComp* __restrict__ d_kc,
                const Fp12* __restrict__ d_a3, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 norms[K], pref[K], prod; fp_set_one(prod);
    int cnt = 0;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        int i = tid + k * stride;
        if (i >= n) break;
        KaraComp kc = d_kc[i];
        Fp2 t0, t1, det;
        fp2_mul_pair_in(t0, kc.g4, kc.g5, t1, kc.g1, kc.g2);
        fp2_mul_u(t0, t0);
        fp2_sub(det, t0, t1); fp2_dbl(det, det);
        U256 u0, u1, nm; fp_sqr_x2(u0, det.c0, u1, det.c1); fp_dbl(u1, u1); fp_add(nm, u0, u1);
        if (u256_is_zero(nm)) fp_set_one(nm);
        norms[k] = nm; if (k == 0) prod = nm; else fp_mul(prod, prod, nm); pref[k] = prod;
        cnt = k + 1;
    }
    if (cnt == 0) return;
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = cnt - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 ni, u0;
        if (k > 0) { fp_mul_x2(ni, inv, pref[k - 1], inv, inv, norms[k]); } else ni = inv;
        KaraComp kc = d_kc[i];
        Fp2 rhs1, rhs2, det, inv_d, t0, t1, s0, s1;
        fp2_mul_pair_in(t0, kc.g4, kc.g5, t1, kc.g1, kc.g2);
        fp2_mul_u(t0, t0);
        fp2_sub(det, t0, t1); fp2_dbl(det, det);
        if (fp2_is_zero(det)) {
            kara_det0_fallback(&d_out[i], &d_a3[i]);
            continue;
        }
        fp2_sqr_in(t0, kc.g1); fp2_sqr_in(t1, kc.g4); fp2_mul_u(t1, t1); fp2_sub(rhs1, t0, t1);
        fp2_sqr_in(t0, kc.g5); fp2_mul_u(t0, t0); fp2_sqr_in(t1, kc.g2); fp2_sub(rhs2, t0, t1);
        fp_mul_x2(inv_d.c0, det.c0, ni, u0, det.c1, ni); fp_neg(inv_d.c1, u0);
        Fp12 r;
        fp2_mul_pair_in(t0, kc.g5, rhs2, t1, kc.g1, rhs1); fp2_mul_u(t0, t0); fp2_sub(s0, t0, t1);
        fp2_mul_pair_in(t0, kc.g2, rhs2, t1, kc.g4, rhs1); fp2_sub(s1, t0, t1);
        fp2_mul_pair_in(r.c0.c0, s0, inv_d, r.c1.c1, s1, inv_d);
        r.c1.c0 = kc.g1; r.c0.c1 = kc.g2; r.c0.c2 = kc.g4; r.c1.c2 = kc.g5;
        d_out[i] = r;
    }
}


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

// The throughput path amortizes inversion across 16 inputs. For small
// batches use one input per thread to minimize serial work per warp.
template<int K>
static void run_pairing_final_stages(const PairingScratch& S, int n, int P_GRID8, int P_GRID16) {
    const int stride = (n + K - 1) / K;
    k_fe_easy_prep_coop3<<<P_GRID8, 32>>>(S.d_P12, S.d_F, S.d_f, n, S.d_cnt + 1);
    k_fe_easy_inv<K><<<(stride + 31) / 32, 32>>>(S.d_F, n, stride);
    k_fe_easy_fin_coop3<<<P_GRID8, 32>>>(S.d_f, S.d_P12, S.d_a7, S.d_kc, S.d_F, n, S.d_cnt + 2);
    k_exp_t_p1_v7_coop2<<<P_GRID16, 32>>>(S.d_kc, n, S.d_cnt + 3);
    k_exp_t_p2<K><<<(stride + 31) / 32, 32>>>(S.d_ft1, S.d_kc, S.d_P12, n, stride);
    k_exp_t_p3_coop3<true><<<P_GRID8, 32>>>(S.d_ft1, S.d_P12, S.d_a7, S.d_kc, n, S.d_cnt + 4);
    k_exp_t_p1_v7_coop2<<<P_GRID16, 32>>>(S.d_kc, n, S.d_cnt + 5);
    k_exp_t_p2<K><<<(stride + 31) / 32, 32>>>(S.d_ft2, S.d_kc, S.d_P12, n, stride);
    k_exp_t_p3_coop3<true><<<P_GRID8, 32>>>(S.d_ft2, S.d_P12, S.d_a7, S.d_kc, n, S.d_cnt + 6);
    k_exp_t_p1_v7_coop2<<<P_GRID16, 32>>>(S.d_kc, n, S.d_cnt + 7);
    k_exp_t_p2<K><<<(stride + 31) / 32, 32>>>(S.d_ft3, S.d_kc, S.d_P12, n, stride);
    k_exp_t_p3_coop3<false><<<P_GRID8, 32>>>(S.d_ft3, S.d_P12, S.d_a7, nullptr, n, S.d_cnt + 8);
}

} // namespace guomi::sm9
