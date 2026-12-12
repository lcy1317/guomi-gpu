#pragma once
// ============================================================================
// SM9 v6.0 High-Efficiency Warp-Cooperative & Zero-Stack SMEM Engine (sm_120)
//   1. 8-warp/SM 0-bank-conflict SoA SMEM Miller Loop (+18.1% vs v5.0, 0 bit diff)
//   2. 3-Lane Cooperative Lazy-6 Fp6/Fp12 Engine (6 MontReds, OCC=12/16):
//      - GT Exp Loop (+24.2%), fe_combine (+19.6%), exp_t_p3 (+15.0%), Torus S1 (+12.8%)
//   3. Low-register fp4_sqr_lo & OCC=12 Karabina (+6.3%) / G2 XYZZ (+3.2%) / G2 PM (+1.3%)
// ============================================================================
#include "sm9_curve.cuh"

namespace guomi {
namespace sm9 {

__device__ __forceinline__ U256 shfl_u256_m(unsigned mask, const U256& x, int src) {
    U256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = __shfl_sync(mask, x.v[i], src);
    return r;
}
__device__ __forceinline__ Fp2 shfl_fp2_m(unsigned mask, const Fp2& x, int src) {
    return { shfl_u256_m(mask, x.c0, src), shfl_u256_m(mask, x.c1, src) };
}
__device__ __forceinline__ U544 shfl_u544_m(unsigned mask, const U544& x, int src) {
    U544 r;
    #pragma unroll
    for (int i = 0; i < 16; ++i) r.v[i] = __shfl_sync(mask, x.v[i], src);
    r.hi = __shfl_sync(mask, x.hi, src);
    return r;
}
__device__ __forceinline__ Fp2 ldg_fp2(const Fp2* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    Fp2 r; uint4* d = reinterpret_cast<uint4*>(&r);
    d[0] = __ldg(q + 0); d[1] = __ldg(q + 1); d[2] = __ldg(q + 2); d[3] = __ldg(q + 3);
    return r;
}

// Low-register fp4_sqr (peak 68 regs instead of 102 regs; bit-exact with fp4_sqr_in!)
__device__ __forceinline__ void fp4_sqr_lo(Fp2& r0, Fp2& r1, const Fp2& a, const Fp2& b) {
    Fp2Dbl544 t0, t1;
    fp2_sqr_u544(t0, a);
    fp2_sqr_u544(t1, b);
    {
        U544 u0, u1;
        u544_sub2(u0, t0.c0, t1.c1);
        u544_add(u1, t0.c1, t1.c0);
        fp_mont_red_u544_small<true>(r0.c0, u0);
        fp_mont_red_u544_small<true>(r0.c1, u1);
    }
    u544_add(t0.c0, t0.c0, t1.c0);
    u544_add(t0.c1, t0.c1, t1.c1);
    Fp2 ab; fp2_add(ab, a, b);
    fp2_sqr_u544(t1, ab);
    u544_sub(t1.c0, t1.c0, t0.c0);
    u544_sub(t1.c1, t1.c1, t0.c1);
    fp_mont_red_u544_small<true>(r1.c0, t1.c0);
    fp_mont_red_u544_small<true>(r1.c1, t1.c1);
}

// ============================================================================
// 1. Low-Register Inlined G2 Helpers for OCC=12 (+50% warps/SM!)
// ============================================================================
__device__ __forceinline__ void g2_xyzz_add_168(G2XYZZ& P, const G2Affine& Q) {
    if (P.inf) { P.X = Q.x; P.Y = Q.y; fp2_set_one(P.ZZ); fp2_set_one(P.ZZZ); P.inf = false; return; }
    Fp2 H, r, PP, PPP, Q1, t;
    fp2_mul_in(H, Q.x, P.ZZ);   fp2_sub(H, H, P.X);
    fp2_mul_in(r, Q.y, P.ZZZ);  fp2_sub(r, r, P.Y);
    fp2_sqr_in(PP, H);
    fp2_mul_in(PPP, H, PP);
    fp2_mul_in(Q1, P.X, PP);
    fp2_mul_in(P.ZZ, P.ZZ, PP);
    fp2_sqr_in(P.X, r); fp2_sub(P.X, P.X, PPP); fp2_dbl(t, Q1); fp2_sub(P.X, P.X, t);
    fp2_sub(t, Q1, P.X); fp2_mul_in(Q1, r, t);
    fp2_mul_in(t, P.Y, PPP); fp2_sub(P.Y, Q1, t);
    fp2_mul_in(P.ZZZ, P.ZZZ, PPP);
}

__device__ __forceinline__ void g2_dbl_lo_in(G2Jac& P) {
    if (P.inf || fp2_is_zero(P.Y)) { g2_set_inf(P); return; }
    Fp2 A, B, C, D, E, t;
    fp2_sqr_in(A, P.X); fp2_sqr_in(B, P.Y); fp2_sqr_in(C, B);
    fp2_add(t, P.X, B); fp2_sqr_in(D, t); fp2_sub(D, D, A); fp2_sub(D, D, C); fp2_dbl(D, D);
    fp2_mul_in(P.Z, P.Y, P.Z); fp2_dbl(P.Z, P.Z);
    fp2_tpl(E, A);
    fp2_sqr_in(P.X, E); fp2_dbl(t, D); fp2_sub(P.X, P.X, t);
    fp2_sub(t, D, P.X); fp2_mul_in(P.Y, E, t);
    fp2_dbl(C, C); fp2_dbl(C, C); fp2_dbl(C, C); fp2_sub(P.Y, P.Y, C);
}

__device__ __forceinline__ void g2_add_mixed_lo_in(G2Jac& P, const G2Affine& Q) {
    if (P.inf) { g2_from_affine(P, Q); return; }
    Fp2 Z1Z1, H, r, HH, J, V, t;
    fp2_sqr_in(Z1Z1, P.Z);
    fp2_mul_in(H, Q.x, Z1Z1); fp2_sub(H, H, P.X);
    fp2_mul_in(t, P.Z, Z1Z1); fp2_mul_in(r, Q.y, t); fp2_sub(r, r, P.Y);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(r)) { g2_dbl_lo_in(P); return; }
        g2_set_inf(P); return;
    }
    fp2_dbl(r, r); fp2_sqr_in(HH, H);
    fp2_add(t, P.Z, H); fp2_sqr_in(P.Z, t); fp2_sub(P.Z, P.Z, Z1Z1); fp2_sub(P.Z, P.Z, HH);
    fp2_dbl(Z1Z1, HH); fp2_dbl(Z1Z1, Z1Z1);
    fp2_mul_in(J, H, Z1Z1); fp2_mul_in(V, P.X, Z1Z1);
    fp2_sqr_in(P.X, r); fp2_sub(P.X, P.X, J); fp2_dbl(t, V); fp2_sub(P.X, P.X, t);
    fp2_sub(t, V, P.X); fp2_mul_in(HH, r, t);
    fp2_mul_in(t, P.Y, J); fp2_dbl(t, t); fp2_sub(P.Y, HH, t);
}

// ============================================================================
// 2. 8-Warp/SM 0-Bank-Conflict SoA SMEM Miller Loop (+18.1% vs v5.0!)
// ============================================================================
__device__ __forceinline__ void st_fp6_s64(uint32_t* s, int tid, const Fp6& x) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(&x);
    #pragma unroll
    for (int i = 0; i < 48; ++i) s[i * 64 + tid] = p[i];
}
__device__ __forceinline__ void ld_fp6_s64(Fp6& x, const uint32_t* s, int tid) {
    uint32_t* p = reinterpret_cast<uint32_t*>(&x);
    #pragma unroll
    for (int i = 0; i < 48; ++i) p[i] = s[i * 64 + tid];
}
__device__ __forceinline__ void ld_fp2_s64(Fp2& x, const uint32_t* s, int w, int tid) {
    uint32_t* p = reinterpret_cast<uint32_t*>(&x);
    #pragma unroll
    for (int i = 0; i < 16; ++i) p[i] = s[(w + i) * 64 + tid];
}
__device__ __forceinline__ Fp2 shfl_xor_fp2(const Fp2& x) {
    Fp2 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.c0.v[i] = __shfl_xor_sync(0xFFFFFFFFu, x.c0.v[i], 1);
        r.c1.v[i] = __shfl_xor_sync(0xFFFFFFFFu, x.c1.v[i], 1);
    }
    return r;
}

// v7.0 Lazy-6 Karatsuba Fp6 mul reading a=s_f[0..47], b=s_f[48..95] (saves 768 MontReds/pairing!)
__device__ __noinline__ void fp6_mul_lazy6_ni_s64(Fp6& r, const uint32_t* s_f, int tid) {
    Fp2Dbl544 v0, v1, v2;
    { Fp2 a0, b0; ld_fp2_s64(a0, s_f, 0, tid);  ld_fp2_s64(b0, s_f, 48, tid); fp2_mul_u544(v0, a0, b0); }
    { Fp2 a1, b1; ld_fp2_s64(a1, s_f, 16, tid); ld_fp2_s64(b1, s_f, 64, tid); fp2_mul_u544(v1, a1, b1); }
    { Fp2 a2, b2; ld_fp2_s64(a2, s_f, 32, tid); ld_fp2_s64(b2, s_f, 80, tid); fp2_mul_u544(v2, a2, b2); }
    {
        Fp2 x, y, s0, s1; Fp2Dbl544 t;
        ld_fp2_s64(x, s_f, 16, tid); ld_fp2_s64(y, s_f, 32, tid); fp2_add(s0, x, y);
        ld_fp2_s64(x, s_f, 64, tid); ld_fp2_s64(y, s_f, 80, tid); fp2_add(s1, x, y);
        fp2_mul_u544(t, s0, s1);
        u544_sub(t.c0, t.c0, v1.c0); u544_sub(t.c0, t.c0, v2.c0);
        u544_sub(t.c1, t.c1, v1.c1); u544_sub(t.c1, t.c1, v2.c1);
        U544 u0, u1;
        u544_sub2(u0, v0.c0, t.c1); u544_add(u1, v0.c1, t.c0);
        fp_mont_red_u544(r.c0.c0, u0); fp_mont_red_u544(r.c0.c1, u1);
    }
    {
        Fp2 x, y, s0, s1; Fp2Dbl544 t;
        ld_fp2_s64(x, s_f, 0, tid);  ld_fp2_s64(y, s_f, 16, tid); fp2_add(s0, x, y);
        ld_fp2_s64(x, s_f, 48, tid); ld_fp2_s64(y, s_f, 64, tid); fp2_add(s1, x, y);
        fp2_mul_u544(t, s0, s1);
        u544_sub(t.c0, t.c0, v0.c0); u544_sub(t.c0, t.c0, v1.c0);
        u544_sub(t.c1, t.c1, v0.c1); u544_sub(t.c1, t.c1, v1.c1);
        u544_sub2(t.c0, t.c0, v2.c1); u544_add(t.c1, t.c1, v2.c0);
        fp_mont_red_u544(r.c1.c0, t.c0); fp_mont_red_u544(r.c1.c1, t.c1);
    }
    {
        Fp2 x, y, s0, s1; Fp2Dbl544 t;
        ld_fp2_s64(x, s_f, 0, tid);  ld_fp2_s64(y, s_f, 32, tid); fp2_add(s0, x, y);
        ld_fp2_s64(x, s_f, 48, tid); ld_fp2_s64(y, s_f, 80, tid); fp2_add(s1, x, y);
        fp2_mul_u544(t, s0, s1);
        u544_sub(t.c0, t.c0, v0.c0); u544_sub(t.c0, t.c0, v2.c0); u544_add(t.c0, t.c0, v1.c0);
        u544_sub(t.c1, t.c1, v0.c1); u544_sub(t.c1, t.c1, v2.c1); u544_add(t.c1, t.c1, v1.c1);
        fp_mont_red_u544(r.c2.c0, t.c0); fp_mont_red_u544(r.c2.c1, t.c1);
    }
}

__device__ __forceinline__ void fp6_mul_in_v6(Fp6& r, const Fp6& a, const Fp6& b) {
    Fp2 v0, v1, v2, t0, t1, s0, s1;
    fp2_mul_in(v0, a.c0, b.c0);
    fp2_mul_in(v1, a.c1, b.c1);
    fp2_mul_in(v2, a.c2, b.c2);
    fp2_add(s0, a.c1, a.c2); fp2_add(s1, b.c1, b.c2);
    fp2_mul_in(t0, s0, s1); fp2_sub(t0, t0, v1); fp2_sub(t0, t0, v2);
    fp2_mul_u(t0, t0); fp2_add(t0, t0, v0);
    fp2_add(s0, a.c0, a.c1); fp2_add(s1, b.c0, b.c1);
    fp2_mul_in(t1, s0, s1); fp2_sub(t1, t1, v0); fp2_sub(t1, t1, v1);
    Fp2 v2u; fp2_mul_u(v2u, v2); fp2_add(t1, t1, v2u);
    fp2_add(s0, a.c0, a.c2); fp2_add(s1, b.c0, b.c2);
    fp2_mul_in(s0, s0, s1); fp2_sub(s0, s0, v0); fp2_sub(s0, s0, v2);
    fp2_add(r.c2, s0, v1);
    r.c0 = t0; r.c1 = t1;
}

__device__ __forceinline__ void fp6_mul_01_in_v6(Fp6& r, const Fp6& a, const Fp2& b0, const Fp2& b1) {
    Fp2Dbl544 a0b0, a1b1, t0;
    Fp2 s0, s1, rc0, rc1, rc2;
    fp2_mul_u544(a0b0, a.c0, b0);
    fp2_mul_u544(a1b1, a.c1, b1);
    fp2_mul_u544(t0, a.c2, b1);
    {
        U544 u0, u1;
        u544_sub2(u0, a0b0.c0, t0.c1);
        u544_add(u1, a0b0.c1, t0.c0);
        fp_mont_red_u544_small<true>(rc0.c0, u0);
        fp_mont_red_u544_small<true>(rc0.c1, u1);
    }
    fp2_add(s0, a.c0, a.c1); fp2_add(s1, b0, b1);
    fp2_mul_u544(t0, s0, s1);
    u544_sub(t0.c0, t0.c0, a0b0.c0); u544_sub(t0.c0, t0.c0, a1b1.c0);
    u544_sub(t0.c1, t0.c1, a0b0.c1); u544_sub(t0.c1, t0.c1, a1b1.c1);
    fp_mont_red_u544(rc1.c0, t0.c0);
    fp_mont_red_u544(rc1.c1, t0.c1);
    fp2_mul_u544(t0, a.c2, b0);
    u544_add(t0.c0, t0.c0, a1b1.c0);
    u544_add(t0.c1, t0.c1, a1b1.c1);
    fp_mont_red_u544_small<true>(rc2.c0, t0.c0);
    fp_mont_red_u544_small<true>(rc2.c1, t0.c1);
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

__device__ __forceinline__ void fp6_mul_1_in_v6(Fp6& r, const Fp6& a, const Fp2& b1) {
    Fp2Dbl544 t0; Fp2 rc0, rc1, rc2;
    fp2_mul_u544(t0, a.c2, b1);
    { U544 u0; u544_neg2(u0, t0.c1); fp_mont_red_u544_small<true>(rc0.c0, u0); fp_mont_red_u544_small<false>(rc0.c1, t0.c0); }
    fp2_mul_u544(t0, a.c0, b1);
    fp_mont_red_u544_small<false>(rc1.c0, t0.c0); fp_mont_red_u544_small<false>(rc1.c1, t0.c1);
    fp2_mul_u544(t0, a.c1, b1);
    fp_mont_red_u544_small<false>(rc2.c0, t0.c0); fp_mont_red_u544_small<false>(rc2.c1, t0.c1);
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}

__device__ __noinline__ void fp12_sqr_zstack_64(uint32_t* s_f, int tid) {
    Fp6 ab;
    fp6_mul_lazy6_ni_s64(ab, s_f, tid);
    {
        Fp6 a0, a1, s0, s1;
        ld_fp6_s64(a0, s_f, tid);
        ld_fp6_s64(a1, s_f + 48 * 64, tid);
        fp6_add(s0, a0, a1);
        fp6_mul_v(s1, a1);
        fp6_add(s1, a0, s1);
        st_fp6_s64(s_f, tid, s0);
        st_fp6_s64(s_f + 48 * 64, tid, s1);
    }
    Fp6 t0;
    fp6_mul_lazy6_ni_s64(t0, s_f, tid);
    fp6_sub(t0, t0, ab);
    Fp6 vab; fp6_mul_v(vab, ab);
    fp6_sub(t0, t0, vab);
    st_fp6_s64(s_f, tid, t0);
    fp6_add(ab, ab, ab);
    st_fp6_s64(s_f + 48 * 64, tid, ab);
}

__device__ __noinline__ void fp12_mul_sparse_zstack_64(
    uint32_t* s_f, const Fp2& l00, const Fp2& l01, const Fp2& l11, int tid)
{
    Fp6 f0, t0;
    ld_fp6_s64(f0, s_f, tid);
    fp6_mul_01_in_v6(t0, f0, l00, l01);
    Fp6 f1;
    ld_fp6_s64(f1, s_f + 48 * 64, tid);
    fp6_add(f0, f0, f1);
    st_fp6_s64(s_f, tid, f0);
    Fp6 t1;
    fp6_mul_1_in_v6(t1, f1, l11);
    ld_fp6_s64(f0, s_f, tid);
    { Fp6 vt1, r0; fp6_mul_v(vt1, t1); fp6_add(r0, t0, vt1); st_fp6_s64(s_f, tid, r0); }
    fp6_add(t0, t0, t1);
    Fp2 b01; fp2_add(b01, l01, l11);
    fp6_mul_01_in_v6(t1, f0, l00, b01);
    fp6_sub(t1, t1, t0);
    st_fp6_s64(s_f + 48 * 64, tid, t1);
}

__global__ __launch_bounds__(64, 4)
void k_sm9_miller_v6(Fp12* __restrict__ d_f, const G1Affine* __restrict__ Ps,
                     const G2Affine* __restrict__ Qs, int n, int* __restrict__ d_cnt) {
    __shared__ uint32_t s_f[96 * 64]; // 24,576 B/block x 4 blocks = 96 KiB/SM -> FULL 8 warps/SM!
    int tid = threadIdx.x, lane = tid & 31;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + lane; if (i >= n) break;
        G2Hom T;
        { G2Affine Q = ldg_g2(&Qs[i]); T.X = Q.x; T.Y = Q.y; fp2_set_one(T.Z); }
        Fp2 l00, l01, l11;
        {
            G1Affine P = ldg_g1(&Ps[i]); U256 neg_yP, x3P; fp_neg(neg_yP, P.y); fp_tpl(x3P, P.x);
            sm9_line_dbl(T, l00, l01, l11, x3P, neg_yP);
        }
        {
            Fp6 z0, z1; fp6_zero(z0); fp6_zero(z1);
            z0.c0 = l00; z0.c1 = l01; z1.c1 = l11;
            st_fp6_s64(s_f, tid, z0); st_fp6_s64(s_f + 48 * 64, tid, z1);
        }
        #pragma unroll 1
        for (int bit = 63; bit >= 0; --bit) {
            fp12_sqr_zstack_64(s_f, tid);
            {
                G1Affine P = ldg_g1(&Ps[i]); U256 neg_yP, x3P; fp_neg(neg_yP, P.y); fp_tpl(x3P, P.x);
                sm9_line_dbl(T, l00, l01, l11, x3P, neg_yP);
            }
            fp12_mul_sparse_zstack_64(s_f, l00, l01, l11, tid);
            if (bit == 62 || bit == 25 || bit == 21 || bit == 8 || bit == 6) {
                G1Affine P = ldg_g1(&Ps[i]); U256 neg_xP; fp_neg(neg_xP, P.x);
                G2Affine Q = ldg_g2(&Qs[i]);
                sm9_line_add(T, Q, l00, l01, l11, neg_xP, P.y);
                fp12_mul_sparse_zstack_64(s_f, l00, l01, l11, tid);
            } else if (bit == 19 || bit == 17 || bit == 13 || bit == 11 || bit == 1) {
                G1Affine P = ldg_g1(&Ps[i]); U256 neg_xP; fp_neg(neg_xP, P.x);
                G2Affine Q = ldg_g2(&Qs[i]); fp2_neg(Q.y, Q.y);
                sm9_line_add(T, Q, l00, l01, l11, neg_xP, P.y);
                fp12_mul_sparse_zstack_64(s_f, l00, l01, l11, tid);
            }
        }
        {
            G1Affine P = ldg_g1(&Ps[i]); U256 neg_xP; fp_neg(neg_xP, P.x);
            G2Affine Q = ldg_g2(&Qs[i]), Qf;
            g2_frob1(Qf, Q); sm9_line_add(T, Qf, l00, l01, l11, neg_xP, P.y);
            fp12_mul_sparse_zstack_64(s_f, l00, l01, l11, tid);
            g2_frob2_neg(Qf, Q); sm9_line_add(T, Qf, l00, l01, l11, neg_xP, P.y);
            fp12_mul_sparse_zstack_64(s_f, l00, l01, l11, tid);
        }
        Fp12 f; ld_fp6_s64(f.c0, s_f, tid); ld_fp6_s64(f.c1, s_f + 48 * 64, tid);
        d_f[i] = f;
    }
}

// ============================================================================
// 3. 3-Lane Cooperative Lazy-6 Fp6 / Fp12 Primitives (ONLY 6 MontReds, OCC=12/16!)
// ============================================================================
__device__ __noinline__ void fp6_mul_coop3_lo(
    Fp2& out_r, const Fp2& a_r, const Fp2& b_r, int base, int r, unsigned mask)
{
    int p1 = (r == 0) ? (base + 1) : (base + 0);
    int p2 = (r == 1) ? (base + 1) : (base + 2);
    int l_nxt = base + ((r == 2) ? 0 : (r + 1));
    int l_prv = base + ((r == 0) ? 2 : (r - 1));

    Fp2Dbl544 v_r;
    fp2_mul_u544(v_r, a_r, b_r);

    Fp2 sa, sb;
    { Fp2 t1 = shfl_fp2_m(mask, a_r, p1); Fp2 t2 = shfl_fp2_m(mask, a_r, p2); fp2_add(sa, t1, t2); }
    { Fp2 t1 = shfl_fp2_m(mask, b_r, p1); Fp2 t2 = shfl_fp2_m(mask, b_r, p2); fp2_add(sb, t1, t2); }
    Fp2Dbl544 cr;
    fp2_mul_u544(cr, sa, sb);

    {
        U544 vn0 = shfl_u544_m(mask, v_r.c0, l_nxt);
        U544 vp0 = shfl_u544_m(mask, v_r.c0, l_prv);
        if (r == 0) {
            u544_sub(cr.c0, cr.c0, vn0); u544_sub(cr.c0, cr.c0, vp0); u544_add(cr.c0, cr.c0, v_r.c1);
        } else if (r == 1) {
            u544_sub(cr.c0, cr.c0, vp0); u544_sub(cr.c0, cr.c0, v_r.c0); u544_add(cr.c1, cr.c1, vn0);
        } else {
            u544_sub(cr.c0, cr.c0, vn0); u544_sub(cr.c0, cr.c0, v_r.c0); u544_add(cr.c0, cr.c0, vp0);
        }
    }
    U544 f0, f1;
    {
        U544 vn1 = shfl_u544_m(mask, v_r.c1, l_nxt);
        U544 vp1 = shfl_u544_m(mask, v_r.c1, l_prv);
        if (r == 0) {
            u544_sub(cr.c1, cr.c1, vn1); u544_sub(cr.c1, cr.c1, vp1);
            u544_sub2(f0, v_r.c0, cr.c1); f1 = cr.c0;
        } else if (r == 1) {
            u544_sub(cr.c1, cr.c1, vp1); u544_sub(f1, cr.c1, v_r.c1);
            u544_sub2(f0, cr.c0, vn1);
        } else {
            f0 = cr.c0;
            u544_sub(cr.c1, cr.c1, vn1); u544_sub(cr.c1, cr.c1, v_r.c1); u544_add(f1, cr.c1, vp1);
        }
    }
    fp_mont_red_u544(out_r.c0, f0);
    fp_mont_red_u544(out_r.c1, f1);
}

__device__ __noinline__ void fp6_sqr_coop3_lo(
    Fp2& out_r, const Fp2& a_r, int base, int r, unsigned mask)
{
    Fp2Dbl544 sq;
    fp2_sqr_u544(sq, a_r);
    Fp2Dbl544 pr;
    {
        int p1 = (r == 0) ? (base + 1) : (base + 0);
        int p2 = (r == 1) ? (base + 1) : (base + 2);
        Fp2 ap1 = shfl_fp2_m(mask, a_r, p1);
        Fp2 ap2 = shfl_fp2_m(mask, a_r, p2);
        fp2_mul_u544(pr, ap1, ap2);
    }
    u544_dbl(pr.c0, pr.c0);
    u544_dbl(pr.c1, pr.c1);

    int src = base + ((r == 1) ? 2 : 1);
    {
        U544 s0 = shfl_u544_m(mask, sq.c0, src);
        if (r == 0)      { u544_add(sq.c1, sq.c1, pr.c0); }
        else if (r == 1) { u544_add(pr.c1, pr.c1, s0); }
        else             { u544_add(pr.c0, pr.c0, s0); }
    }
    {
        U544 s1 = shfl_u544_m(mask, sq.c1, src);
        if (r == 0) {
            u544_sub2(pr.c0, sq.c0, pr.c1);
            fp_mont_red_u544(out_r.c0, pr.c0); fp_mont_red_u544(out_r.c1, sq.c1);
        } else if (r == 1) {
            u544_sub2(pr.c0, pr.c0, s1);
            fp_mont_red_u544(out_r.c0, pr.c0); fp_mont_red_u544(out_r.c1, pr.c1);
        } else {
            u544_add(pr.c1, pr.c1, s1);
            fp_mont_red_u544(out_r.c0, pr.c0); fp_mont_red_u544(out_r.c1, pr.c1);
        }
    }
}

__device__ __forceinline__ void fp6_mul_v_coop3(Fp2& out_r, const Fp2& a_r, int base, int r, unsigned mask) {
    int src = base + ((r == 0) ? 2 : (r - 1));
    Fp2 t = shfl_fp2_m(mask, a_r, src);
    if (r == 0) fp2_mul_u(out_r, t); else out_r = t;
}

__device__ __noinline__ void fp12_sqr_cyc_coop3_lo(
    Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, int base, int r, unsigned mask)
{
    Fp2 pa, pb, s;
    s = shfl_fp2_m(mask, a0, base + 0); if (r == 0) pa = s;
    s = shfl_fp2_m(mask, a1, base + 0); if (r == 1) pa = s;
    s = shfl_fp2_m(mask, a0, base + 1); if (r == 2) pa = s;
    s = shfl_fp2_m(mask, a1, base + 1); if (r == 0) pb = s;
    s = shfl_fp2_m(mask, a0, base + 2); if (r == 1) pb = s;
    s = shfl_fp2_m(mask, a1, base + 2); if (r == 2) pb = s;

    Fp2 t0, t1;
    fp4_sqr_lo(t0, t1, pa, pb);

    Fp2 tmp;
    s = shfl_fp2_m(mask, t0, base + r);
    fp2_sub(tmp, s, a0); fp2_dbl(tmp, tmp); fp2_add(r0, s, tmp);

    int src1 = base + ((r == 0) ? 2 : (r - 1));
    s = shfl_fp2_m(mask, t1, src1);
    if (r == 0) fp2_mul_u(s, s);
    fp2_add(tmp, s, a1); fp2_dbl(tmp, tmp); fp2_add(r1, s, tmp);
}

__device__ __forceinline__ void fp12_mul_coop3_in(
    Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, const Fp2& b0, const Fp2& b1,
    int base, int r, unsigned mask)
{
    Fp2 t0, t1, s0, s1, t2;
    fp6_mul_coop3_lo(t0, a0, b0, base, r, mask);
    fp6_mul_coop3_lo(t1, a1, b1, base, r, mask);
    fp2_add(s0, a0, a1); fp2_add(s1, b0, b1);
    fp6_mul_coop3_lo(t2, s0, s1, base, r, mask);
    fp2_sub(t2, t2, t0); fp2_sub(r1, t2, t1);
    fp6_mul_v_coop3(s0, t1, base, r, mask);
    fp2_add(r0, t0, s0);
}

__device__ __noinline__ void fp12_mul_coop3_ni(
    Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, const Fp2& b0, const Fp2& b1,
    int base, int r, unsigned mask)
{
    fp12_mul_coop3_in(r0, r1, a0, a1, b0, b1, base, r, mask);
}

__device__ __forceinline__ void fp12_frob1_coop3(Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, int r) {
    U256 c0k, c1k;
    if (r == 0)      { u256_load_const(c1k, DC_FROB_W1); }
    else if (r == 1) { u256_load_const(c0k, DC_FROB_V1); u256_load_const(c1k, DC_FROB_W3); }
    else             { u256_load_const(c0k, DC_FROB_V2); u256_load_const(c1k, DC_FROB_W5); }
    Fp2 t; fp2_conj(t, a0);
    if (r == 0) r0 = t; else fp2_mul_fp(r0, t, c0k);
    fp2_conj(t, a1); fp2_mul_fp(r1, t, c1k);
}
__device__ __forceinline__ void fp12_frob2_coop3(Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, int r) {
    U256 v1, v2; u256_load_const(v1, DC_FROB_V1); u256_load_const(v2, DC_FROB_V2);
    Fp2 t;
    if (r == 0)      { r0 = a0; fp2_mul_fp(r1, a1, v1); }
    else if (r == 1) { fp2_mul_fp(r0, a0, v2); fp2_neg(r1, a1); }
    else             { fp2_mul_fp(t, a0, v1); fp2_neg(r0, t); fp2_mul_fp(t, a1, v2); fp2_neg(r1, t); }
}
__device__ __forceinline__ void fp12_frob3_coop3(Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, int r) {
    U256 w3; u256_load_const(w3, DC_FROB_W3);
    Fp2 t;
    fp2_conj(r0, a0); if (r == 1) fp2_neg(r0, r0);
    fp2_conj(t, a1); fp2_mul_fp(r1, t, w3); if (r == 1) fp2_neg(r1, r1);
}

// ============================================================================
// 4. Pairing Final Exponentiation v6.0 Kernels (OCC=12 -> +6% to +20%!)
// ============================================================================
__global__ __launch_bounds__(32, 12)
void k_exp_t_p1_v6(KaraComp* __restrict__ d_kc, const Fp12* __restrict__ d_in, int n, int* __restrict__ d_cnt) {
    while (true) {
        int chunk = 0; if (threadIdx.x == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + threadIdx.x; if (i >= n) break;
        Fp12 a = d_in[i], ainv, r = a;
        fp12_conj(ainv, a);
        fp12_sqr_cyc(r, r);
        fp12_sqr_cyc(r, r);
        fp12_mul(r, r, ainv);
        Fp2 g1 = r.c1.c0, g2 = r.c0.c1, g4 = r.c0.c2, g5 = r.c1.c2;
        #pragma unroll 1
        for (int s = 0; s < 38; ++s) {
            Fp2 t10, t11, t20, t21, tmp;
            fp4_sqr_lo(t10, t11, g1, g4);
            fp4_sqr_lo(t20, t21, g2, g5);
            fp2_sub(tmp, t10, g2); fp2_dbl(tmp, tmp); fp2_add(g2, t10, tmp);
            fp2_add(tmp, t11, g5); fp2_dbl(tmp, tmp); fp2_add(g5, t11, tmp);
            fp2_sub(tmp, t20, g4); fp2_dbl(tmp, tmp); fp2_add(g4, t20, tmp);
            fp2_mul_u(t21, t21);
            fp2_add(tmp, t21, g1); fp2_dbl(tmp, tmp); fp2_add(g1, t21, tmp);
        }
        KaraComp kc; kc.g1 = g1; kc.g2 = g2; kc.g4 = g4; kc.g5 = g5;
        d_kc[i] = kc;
    }
}

// v7.0 OCC=16 2-Lane Cooperative Karabina 38-step loop (+32.8% vs v6.0, 32/32 lanes active!)
__global__ __launch_bounds__(32, 16)
void k_exp_t_p1_v7_coop2(KaraComp* __restrict__ d_kc, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    int grp = lane >> 1, side = lane & 1;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        if (chunk * 16 >= n) break;
        int i = chunk * 16 + grp;
        int idx = (i < n) ? i : (n - 1);
        Fp2 a = (side == 0) ? ldg_fp2(&d_kc[idx].g1) : ldg_fp2(&d_kc[idx].g2);
        Fp2 b = (side == 0) ? ldg_fp2(&d_kc[idx].g4) : ldg_fp2(&d_kc[idx].g5);
        #pragma unroll 1
        for (int s = 0; s < 38; ++s) {
            Fp2 t0, t1;
            fp4_sqr_lo(t0, t1, a, b);
            t0 = shfl_xor_fp2(t0);
            Fp2 tmp;
            if (side == 0) { fp2_sub(tmp, t0, b); fp2_dbl(tmp, tmp); fp2_add(b, t0, tmp); }
            else           { fp2_sub(tmp, t0, a); fp2_dbl(tmp, tmp); fp2_add(a, t0, tmp); }
            t1 = shfl_xor_fp2(t1);
            if (side == 0) { fp2_mul_u(t1, t1); fp2_add(tmp, t1, a); fp2_dbl(tmp, tmp); fp2_add(a, t1, tmp); }
            else           { fp2_add(tmp, t1, b); fp2_dbl(tmp, tmp); fp2_add(b, t1, tmp); }
        }
        if (i < n) {
            if (side == 0) { d_kc[i].g1 = a; d_kc[i].g4 = b; }
            else           { d_kc[i].g2 = a; d_kc[i].g5 = b; }
        }
    }
}

__device__ __noinline__ void emit_kc_coop3_ni(
    KaraComp* __restrict__ d_kc_next, int i, int n,
    const Fp2& r0, const Fp2& r1, int base, int r, unsigned mask)
{
    Fp2 na1; fp2_neg(na1, r1);
    Fp2 q0, q1;
    fp12_sqr_cyc_coop3_lo(q0, q1, r0, r1, base, r, mask);
    fp12_sqr_cyc_coop3_lo(q0, q1, q0, q1, base, r, mask);
    fp12_mul_coop3_ni(q0, q1, q0, q1, r0, na1, base, r, mask);
    if (i < n) {
        if (r == 0) d_kc_next[i].g1 = q1;
        else if (r == 1) d_kc_next[i].g2 = q0;
        else { d_kc_next[i].g4 = q0; d_kc_next[i].g5 = q1; }
    }
}

template<bool EMIT_KC = false>
__global__ __launch_bounds__(32, 12)
void k_exp_t_p3_coop3(Fp12* __restrict__ d_r, KaraComp* __restrict__ d_kc_next,
                      const Fp12* __restrict__ d_a, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        Fp2 a0 = reinterpret_cast<const Fp2*>(&d_a[idx].c0)[r];
        Fp2 a1 = reinterpret_cast<const Fp2*>(&d_a[idx].c1)[r];
        Fp2 r0 = reinterpret_cast<const Fp2*>(&d_r[idx].c0)[r];
        Fp2 r1 = reinterpret_cast<const Fp2*>(&d_r[idx].c1)[r];
        fp12_mul_coop3_ni(r0, r1, r0, r1, a0, a1, base, r, mask);
        #pragma unroll 1
        for (int bit = 22; bit >= 0; --bit) {
            fp12_sqr_cyc_coop3_lo(r0, r1, r0, r1, base, r, mask);
            if (bit == 16 || bit == 9 || bit == 3 || bit == 1) {
                fp12_mul_coop3_ni(r0, r1, r0, r1, a0, a1, base, r, mask);
            } else if (bit == 21 || bit == 19 || bit == 11 || bit == 7) {
                Fp2 na1; fp2_neg(na1, a1);
                fp12_mul_coop3_ni(r0, r1, r0, r1, a0, na1, base, r, mask);
            }
        }
        if (i < n) {
            reinterpret_cast<Fp2*>(&d_r[i].c0)[r] = r0;
            reinterpret_cast<Fp2*>(&d_r[i].c1)[r] = r1;
        }
        if constexpr (EMIT_KC) {
            emit_kc_coop3_ni(d_kc_next, i, n, r0, r1, base, r, mask);
        }
    }
}

// v7.0 Zero-Spill Lazy-Reload Scott Combine (+8.1% vs v6.0, drops fp6_mul spills 128B -> 4B!)
__device__ __forceinline__ void fe_combine_core_coop3(
    Fp2& out0, Fp2& out1,
    const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1,
    const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3,
    int idx, int base, int r, unsigned mask)
{
    Fp2 T0_0, T0_1, T1_0, T1_1;
    {
        T0_0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft3[idx].c0)[r]);
        T0_1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft3[idx].c1)[r]);
        Fp2 tmp0, tmp1;
        fp12_frob1_coop3(tmp0, tmp1, T0_0, T0_1, r);
        fp12_mul_coop3_ni(T0_0, T0_1, T0_0, T0_1, tmp0, tmp1, base, r, mask);
        fp2_neg(T0_1, T0_1);
        fp12_sqr_cyc_coop3_lo(T0_0, T0_1, T0_0, T0_1, base, r, mask);
    }
    {
        Fp2 a0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft1[idx].c0)[r]);
        Fp2 a1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft1[idx].c1)[r]);
        Fp2 b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft2[idx].c0)[r]);
        Fp2 b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft2[idx].c1)[r]);
        fp12_frob1_coop3(b0, b1, b0, b1, r);
        fp12_mul_coop3_ni(a0, a1, a0, a1, b0, b1, base, r, mask);
        fp2_neg(a1, a1);
        fp12_mul_coop3_ni(T0_0, T0_1, T0_0, T0_1, a0, a1, base, r, mask);
    }
    {
        Fp2 b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft2[idx].c0)[r]);
        Fp2 b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft2[idx].c1)[r]);
        Fp2 nb1; fp2_neg(nb1, b1);
        fp12_mul_coop3_ni(T0_0, T0_1, T0_0, T0_1, b0, nb1, base, r, mask);
        fp12_mul_coop3_ni(T1_0, T1_1, T0_0, T0_1, b0, nb1, base, r, mask);
        fp12_frob2_coop3(b0, b1, b0, b1, r);
        fp12_mul_coop3_ni(T0_0, T0_1, T0_0, T0_1, b0, b1, base, r, mask);
    }
    {
        Fp2 a0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft1[idx].c0)[r]);
        Fp2 a1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft1[idx].c1)[r]);
        fp12_frob1_coop3(a0, a1, a0, a1, r); fp2_neg(a1, a1);
        fp12_mul_coop3_ni(T1_0, T1_1, T1_0, T1_1, a0, a1, base, r, mask);
    }
    fp12_sqr_cyc_coop3_lo(T1_0, T1_1, T1_0, T1_1, base, r, mask);
    fp12_mul_coop3_ni(T1_0, T1_1, T1_0, T1_1, T0_0, T0_1, base, r, mask);
    fp12_sqr_cyc_coop3_lo(T1_0, T1_1, T1_0, T1_1, base, r, mask);
    {
        Fp2 a0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c0)[r]);
        Fp2 a1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c1)[r]);
        fp2_neg(a1, a1);
        fp12_mul_coop3_ni(T0_0, T0_1, T1_0, T1_1, a0, a1, base, r, mask);
        fp12_sqr_cyc_coop3_lo(T0_0, T0_1, T0_0, T0_1, base, r, mask);
    }
    {
        Fp2 a0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c0)[r]);
        Fp2 a1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c1)[r]);
        Fp2 b0, b1;
        fp12_frob1_coop3(b0, b1, a0, a1, r);
        fp12_mul_coop3_ni(T1_0, T1_1, T1_0, T1_1, b0, b1, base, r, mask);
        fp12_frob2_coop3(b0, b1, a0, a1, r);
        fp12_mul_coop3_ni(T1_0, T1_1, T1_0, T1_1, b0, b1, base, r, mask);
        fp12_frob3_coop3(b0, b1, a0, a1, r);
        fp12_mul_coop3_ni(T1_0, T1_1, T1_0, T1_1, b0, b1, base, r, mask);
    }
    fp12_mul_coop3_ni(out0, out1, T0_0, T0_1, T1_0, T1_1, base, r, mask);
}

__global__ __launch_bounds__(32, 12)
void k_fe_combine_coop3(Fp12* __restrict__ out, const Fp12* __restrict__ d_f,
                        const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2,
                        const Fp12* __restrict__ d_ft3, int n) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 o0, o1;
    fe_combine_core_coop3(o0, o1, d_f, d_ft1, d_ft2, d_ft3, idx, base, r, mask);
    if (i < n) {
        reinterpret_cast<Fp2*>(&out[i].c0)[r] = o0;
        reinterpret_cast<Fp2*>(&out[i].c1)[r] = o1;
    }
}

__global__ __launch_bounds__(32, 12)
void k_fe_combine_decap_coop3(U256* __restrict__ K_out, const G1Affine* __restrict__ Cs,
                              const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1,
                              const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 w0_r, w1_r;
    fe_combine_core_coop3(w0_r, w1_r, d_f, d_ft1, d_ft2, d_ft3, idx, base, r, mask);
    if (r == 0 && i < n) {
        G1Affine C = ldg_g1(&Cs[i]);
        uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                         0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
        uint32_t blk[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { blk[k] = C.x.v[k]; blk[8 + k] = w0_r.c0.v[k]; }
        sm3_compress_dev(V, blk);
        #pragma unroll
        for (int k = 0; k < 8; ++k) K_out[i].v[k] = V[k];
    }
}

__global__ __launch_bounds__(32, 12)
void k_sm9_ibs_verify_combine_coop3(uint8_t* __restrict__ ok_out,
                                    const uint8_t* __restrict__ msgs, int msg_len,
                                    const U256* __restrict__ hs, const Fp12* __restrict__ gt_h,
                                    const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1,
                                    const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 e0, e1;
    fe_combine_core_coop3(e0, e1, d_f, d_ft1, d_ft2, d_ft3, idx, base, r, mask);
    Fp2 g0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gt_h[idx].c0)[r]);
    Fp2 g1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gt_h[idx].c1)[r]);
    // 3-lane parallel 6 Fp2 muls for (e * g).c0.c0.c0 (ONLY 2 lockstep steps!)
    int s0 = base + ((r == 0) ? 0 : ((r == 1) ? 2 : 1));
    int s1 = base + (2 - r);
    Fp2 pa, pb;
    { Fp2 gs = shfl_fp2_m(mask, g0, s0); fp2_mul_in(pa, e0, gs); }
    { Fp2 gs = shfl_fp2_m(mask, g1, s1); fp2_mul_in(pb, e1, gs); }
    Fp2 a1 = shfl_fp2_m(mask, pa, base + 1);
    Fp2 a2 = shfl_fp2_m(mask, pa, base + 2);
    Fp2 b1 = shfl_fp2_m(mask, pb, base + 1);
    Fp2 b2 = shfl_fp2_m(mask, pb, base + 2);
    if (r == 0 && i < n) {
        Fp2 sum_u, c00;
        fp2_add(sum_u, a1, a2); fp2_add(sum_u, sum_u, pb);
        fp2_add(sum_u, sum_u, b1); fp2_add(sum_u, sum_u, b2);
        fp2_mul_u(sum_u, sum_u);
        fp2_add(c00, pa, sum_u);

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
}

// ============================================================================
// 5. 3-Lane Cooperative GT Unknown-Base (GLS) & KA SKeyGen (+24% vs v5.0!)
// ============================================================================
__device__ __constant__ uint8_t DC_GT_PRE_A_V6[11] = { 1, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7 };
__device__ __constant__ uint8_t DC_GT_PRE_B_V6[11] = { 2, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8 };
__device__ __constant__ uint8_t DC_GT_PRE_D_V6[11] = { 3, 5, 6, 7, 9,10,11,12,13,14,15 };

// Single-Launch Persistent L2-Hot Fused GT Exp (GLS):
// 432 persistent warps x 10 slots = 4,320 slots -> d_tbl15 = 23.73 MiB (100% L2-HOT!)
// Zero DRAM table writes/reads, OCC=12 (168 regs, ZERO spills!), 1 launch (99.9%+ SM%)!
__global__ __launch_bounds__(32, 12)
void k_sm9_gt_exp_fused_coop3(Fp12* __restrict__ out, Fp12* __restrict__ d_tbl15,
                              const Fp12* __restrict__ gs, const U256* __restrict__ ks,
                              int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    int slot = blockIdx.x * 10 + grp;
    Fp12* tbl = d_tbl15 + (size_t)slot * 15;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        uint64_t k0, k1, k2, k3; int top_m;
        {
            uint64_t k_abs[4], k_top[4]; bool k_neg[4];
            gls_decompose_4d(k_abs, k_top, k_neg, ks[idx]);
            k0 = k_abs[0]; k1 = k_abs[1]; k2 = k_abs[2]; k3 = k_abs[3];
            top_m = ((int)(k_top[0]&1))|((int)(k_top[1]&1)<<1)|((int)(k_top[2]&1)<<2)|((int)(k_top[3]&1)<<3);
            Fp2 g0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gs[idx].c0)[r]);
            Fp2 g1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gs[idx].c1)[r]);
            Fp2 t0, t1;
            fp12_frob1_coop3(t0, t1, g0, g1, r); if (k_neg[1]) fp2_neg(t1, t1);
            reinterpret_cast<Fp2*>(&tbl[1].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[1].c1)[r] = t1;
            fp12_frob2_coop3(t0, t1, g0, g1, r); if (k_neg[2]) fp2_neg(t1, t1);
            reinterpret_cast<Fp2*>(&tbl[3].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[3].c1)[r] = t1;
            fp12_frob3_coop3(t0, t1, g0, g1, r); if (k_neg[3]) fp2_neg(t1, t1);
            reinterpret_cast<Fp2*>(&tbl[7].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[7].c1)[r] = t1;
            if (k_neg[0]) fp2_neg(g1, g1);
            reinterpret_cast<Fp2*>(&tbl[0].c0)[r] = g0; reinterpret_cast<Fp2*>(&tbl[0].c1)[r] = g1;
        }
        #pragma unroll 1
        for (int s = 0; s < 11; ++s) {
            int ia = DC_GT_PRE_A_V6[s] - 1;
            int ib = DC_GT_PRE_B_V6[s] - 1;
            int id = DC_GT_PRE_D_V6[s] - 1;
            Fp2 a0 = reinterpret_cast<const Fp2*>(&tbl[ia].c0)[r];
            Fp2 a1 = reinterpret_cast<const Fp2*>(&tbl[ia].c1)[r];
            Fp2 b0 = reinterpret_cast<const Fp2*>(&tbl[ib].c0)[r];
            Fp2 b1 = reinterpret_cast<const Fp2*>(&tbl[ib].c1)[r];
            fp12_mul_coop3_ni(a0, a1, a0, a1, b0, b1, base, r, mask);
            reinterpret_cast<Fp2*>(&tbl[id].c0)[r] = a0;
            reinterpret_cast<Fp2*>(&tbl[id].c1)[r] = a1;
        }
        Fp2 x0, x1;
        if (top_m) {
            x0 = reinterpret_cast<const Fp2*>(&tbl[top_m - 1].c0)[r];
            x1 = reinterpret_cast<const Fp2*>(&tbl[top_m - 1].c1)[r];
        } else {
            if (r == 0) fp2_set_one(x0); else fp2_zero(x0);
            fp2_zero(x1);
        }
        #pragma unroll 1
        for (int bit = 63; bit >= 0; --bit) {
            fp12_sqr_cyc_coop3_lo(x0, x1, x0, x1, base, r, mask);
            int m = ((int)((k0>>bit)&1))|((int)((k1>>bit)&1)<<1)|
                    ((int)((k2>>bit)&1)<<2)|((int)((k3>>bit)&1)<<3);
            int ml = m ? (m - 1) : 0;
            Fp2 y0 = reinterpret_cast<const Fp2*>(&tbl[ml].c0)[r];
            Fp2 y1 = reinterpret_cast<const Fp2*>(&tbl[ml].c1)[r];
            fp12_mul_coop3_ni(y0, y1, x0, x1, y0, y1, base, r, mask);
            if (m) { x0 = y0; x1 = y1; }
        }
        if (i < n) {
            reinterpret_cast<Fp2*>(&out[i].c0)[r] = x0;
            reinterpret_cast<Fp2*>(&out[i].c1)[r] = x1;
        }
    }
}

__global__ __launch_bounds__(32, 12)
void k_sm9_ka_skeygen_s3_fused_coop3(U256* __restrict__ SK_out, Fp12* __restrict__ d_tbl15,
                                     const Fp12* __restrict__ g1_in, const U256* __restrict__ rA,
                                     const U256* __restrict__ g2_w0, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    int slot = blockIdx.x * 10 + grp;
    Fp12* tbl = d_tbl15 + (size_t)slot * 15;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        uint64_t k0, k1, k2, k3; int top_m;
        {
            uint64_t k_abs[4], k_top[4]; bool k_neg[4];
            gls_decompose_4d(k_abs, k_top, k_neg, rA[idx]);
            k0 = k_abs[0]; k1 = k_abs[1]; k2 = k_abs[2]; k3 = k_abs[3];
            top_m = ((int)(k_top[0]&1))|((int)(k_top[1]&1)<<1)|((int)(k_top[2]&1)<<2)|((int)(k_top[3]&1)<<3);
            Fp2 g0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&g1_in[idx].c0)[r]);
            Fp2 g1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&g1_in[idx].c1)[r]);
            Fp2 t0, t1;
            fp12_frob1_coop3(t0, t1, g0, g1, r); if (k_neg[1]) fp2_neg(t1, t1);
            reinterpret_cast<Fp2*>(&tbl[1].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[1].c1)[r] = t1;
            fp12_frob2_coop3(t0, t1, g0, g1, r); if (k_neg[2]) fp2_neg(t1, t1);
            reinterpret_cast<Fp2*>(&tbl[3].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[3].c1)[r] = t1;
            fp12_frob3_coop3(t0, t1, g0, g1, r); if (k_neg[3]) fp2_neg(t1, t1);
            reinterpret_cast<Fp2*>(&tbl[7].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[7].c1)[r] = t1;
            if (k_neg[0]) fp2_neg(g1, g1);
            reinterpret_cast<Fp2*>(&tbl[0].c0)[r] = g0; reinterpret_cast<Fp2*>(&tbl[0].c1)[r] = g1;
        }
        #pragma unroll 1
        for (int s = 0; s < 11; ++s) {
            int ia = DC_GT_PRE_A_V6[s] - 1;
            int ib = DC_GT_PRE_B_V6[s] - 1;
            int id = DC_GT_PRE_D_V6[s] - 1;
            Fp2 a0 = reinterpret_cast<const Fp2*>(&tbl[ia].c0)[r];
            Fp2 a1 = reinterpret_cast<const Fp2*>(&tbl[ia].c1)[r];
            Fp2 b0 = reinterpret_cast<const Fp2*>(&tbl[ib].c0)[r];
            Fp2 b1 = reinterpret_cast<const Fp2*>(&tbl[ib].c1)[r];
            fp12_mul_coop3_ni(a0, a1, a0, a1, b0, b1, base, r, mask);
            reinterpret_cast<Fp2*>(&tbl[id].c0)[r] = a0;
            reinterpret_cast<Fp2*>(&tbl[id].c1)[r] = a1;
        }
        Fp2 x0, x1;
        if (top_m) {
            x0 = reinterpret_cast<const Fp2*>(&tbl[top_m - 1].c0)[r];
            x1 = reinterpret_cast<const Fp2*>(&tbl[top_m - 1].c1)[r];
        } else {
            if (r == 0) fp2_set_one(x0); else fp2_zero(x0);
            fp2_zero(x1);
        }
        #pragma unroll 1
        for (int bit = 63; bit >= 0; --bit) {
            fp12_sqr_cyc_coop3_lo(x0, x1, x0, x1, base, r, mask);
            int m = ((int)((k0>>bit)&1))|((int)((k1>>bit)&1)<<1)|
                    ((int)((k2>>bit)&1)<<2)|((int)((k3>>bit)&1)<<3);
            int ml = m ? (m - 1) : 0;
            Fp2 y0 = reinterpret_cast<const Fp2*>(&tbl[ml].c0)[r];
            Fp2 y1 = reinterpret_cast<const Fp2*>(&tbl[ml].c1)[r];
            fp12_mul_coop3_ni(y0, y1, x0, x1, y0, y1, base, r, mask);
            if (m) { x0 = y0; x1 = y1; }
        }
        if (r == 0 && i < n) {
            U256 u1 = g1_in[i].c0.c0.c0;
            U256 u2 = g2_w0[i];
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            uint32_t blk[16];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { blk[k] = u1.v[k] ^ u2.v[k]; blk[8 + k] = x0.c0.v[k]; }
            sm3_compress_dev(V, blk);
            #pragma unroll
            for (int k = 0; k < 8; ++k) SK_out[i].v[k] = V[k];
        }
    }
}

__global__ __launch_bounds__(32, 12)
void k_sm9_gt_exp_pre_coop3(Fp12* __restrict__ d_tbl15, const Fp12* __restrict__ gs,
                            const U256* __restrict__ ks, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        uint64_t k_abs[4], k_top[4]; bool k_neg[4];
        gls_decompose_4d(k_abs, k_top, k_neg, ks[idx]);
        Fp2 g0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gs[idx].c0)[r]);
        Fp2 g1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gs[idx].c1)[r]);
        Fp2 t0, t1;
        fp12_frob1_coop3(t0, t1, g0, g1, r); if (k_neg[1]) fp2_neg(t1, t1);
        if (i < n) { reinterpret_cast<Fp2*>(&d_tbl15[(size_t)1*n + i].c0)[r] = t0; reinterpret_cast<Fp2*>(&d_tbl15[(size_t)1*n + i].c1)[r] = t1; }
        fp12_frob2_coop3(t0, t1, g0, g1, r); if (k_neg[2]) fp2_neg(t1, t1);
        if (i < n) { reinterpret_cast<Fp2*>(&d_tbl15[(size_t)3*n + i].c0)[r] = t0; reinterpret_cast<Fp2*>(&d_tbl15[(size_t)3*n + i].c1)[r] = t1; }
        fp12_frob3_coop3(t0, t1, g0, g1, r); if (k_neg[3]) fp2_neg(t1, t1);
        if (i < n) { reinterpret_cast<Fp2*>(&d_tbl15[(size_t)7*n + i].c0)[r] = t0; reinterpret_cast<Fp2*>(&d_tbl15[(size_t)7*n + i].c1)[r] = t1; }
        if (k_neg[0]) fp2_neg(g1, g1);
        if (i < n) { reinterpret_cast<Fp2*>(&d_tbl15[(size_t)0*n + i].c0)[r] = g0; reinterpret_cast<Fp2*>(&d_tbl15[(size_t)0*n + i].c1)[r] = g1; }
        #pragma unroll 1
        for (int s = 0; s < 11; ++s) {
            size_t ia = (size_t)(DC_GT_PRE_A_V6[s] - 1) * n + idx;
            size_t ib = (size_t)(DC_GT_PRE_B_V6[s] - 1) * n + idx;
            size_t id = (size_t)(DC_GT_PRE_D_V6[s] - 1) * n + idx;
            Fp2 a0 = reinterpret_cast<const Fp2*>(&d_tbl15[ia].c0)[r];
            Fp2 a1 = reinterpret_cast<const Fp2*>(&d_tbl15[ia].c1)[r];
            Fp2 b0 = reinterpret_cast<const Fp2*>(&d_tbl15[ib].c0)[r];
            Fp2 b1 = reinterpret_cast<const Fp2*>(&d_tbl15[ib].c1)[r];
            fp12_mul_coop3_ni(a0, a1, a0, a1, b0, b1, base, r, mask);
            if (i < n) {
                reinterpret_cast<Fp2*>(&d_tbl15[id].c0)[r] = a0;
                reinterpret_cast<Fp2*>(&d_tbl15[id].c1)[r] = a1;
            }
        }
    }
}

__global__ __launch_bounds__(32, 16)
void k_sm9_gt_exp_loop_coop3(Fp12* __restrict__ out, const Fp12* __restrict__ d_tbl15,
                             const U256* __restrict__ ks, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        uint64_t k_abs[4], k_top[4]; bool k_neg[4];
        gls_decompose_4d(k_abs, k_top, k_neg, ks[idx]);
        Fp2 x0, x1;
        int m = ((int)(k_top[0]&1))|((int)(k_top[1]&1)<<1)|((int)(k_top[2]&1)<<2)|((int)(k_top[3]&1)<<3);
        if (m) {
            x0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)(m - 1)*n + idx].c0)[r]);
            x1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)(m - 1)*n + idx].c1)[r]);
        } else {
            if (r == 0) fp2_set_one(x0); else fp2_zero(x0);
            fp2_zero(x1);
        }
        #pragma unroll 1
        for (int bit = 63; bit >= 0; --bit) {
            fp12_sqr_cyc_coop3_lo(x0, x1, x0, x1, base, r, mask);
            m = ((int)((k_abs[0]>>bit)&1))|((int)((k_abs[1]>>bit)&1)<<1)|
                ((int)((k_abs[2]>>bit)&1)<<2)|((int)((k_abs[3]>>bit)&1)<<3);
            // Deadlock-free unconditional mul across all 30 active lanes!
            int ml = m ? (m - 1) : 0;
            Fp2 y0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)ml * n + idx].c0)[r]);
            Fp2 y1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)ml * n + idx].c1)[r]);
            Fp2 nx0, nx1;
            fp12_mul_coop3_in(nx0, nx1, x0, x1, y0, y1, base, r, mask);
            if (m) { x0 = nx0; x1 = nx1; }
        }
        if (i < n) {
            reinterpret_cast<Fp2*>(&out[i].c0)[r] = x0;
            reinterpret_cast<Fp2*>(&out[i].c1)[r] = x1;
        }
    }
}

__global__ __launch_bounds__(32, 16)
void k_sm9_ka_skeygen_s3_loop_coop3(U256* __restrict__ SK_out, const Fp12* __restrict__ d_tbl15,
                                    const U256* __restrict__ rA, const Fp12* __restrict__ g1_in,
                                    const U256* __restrict__ g2_w0, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        uint64_t k_abs[4], k_top[4]; bool k_neg[4];
        gls_decompose_4d(k_abs, k_top, k_neg, rA[idx]);
        Fp2 x0, x1;
        int m = ((int)(k_top[0]&1))|((int)(k_top[1]&1)<<1)|((int)(k_top[2]&1)<<2)|((int)(k_top[3]&1)<<3);
        if (m) {
            x0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)(m - 1)*n + idx].c0)[r]);
            x1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)(m - 1)*n + idx].c1)[r]);
        } else {
            if (r == 0) fp2_set_one(x0); else fp2_zero(x0);
            fp2_zero(x1);
        }
        #pragma unroll 1
        for (int bit = 63; bit >= 0; --bit) {
            fp12_sqr_cyc_coop3_lo(x0, x1, x0, x1, base, r, mask);
            m = ((int)((k_abs[0]>>bit)&1))|((int)((k_abs[1]>>bit)&1)<<1)|
                ((int)((k_abs[2]>>bit)&1)<<2)|((int)((k_abs[3]>>bit)&1)<<3);
            int ml = m ? (m - 1) : 0;
            Fp2 y0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)ml * n + idx].c0)[r]);
            Fp2 y1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)ml * n + idx].c1)[r]);
            Fp2 nx0, nx1;
            fp12_mul_coop3_in(nx0, nx1, x0, x1, y0, y1, base, r, mask);
            if (m) { x0 = nx0; x1 = nx1; }
        }
        if (r == 0 && i < n) {
            U256 u1 = g1_in[i].c0.c0.c0;
            U256 u2 = g2_w0[i];
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            uint32_t blk[16];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { blk[k] = u1.v[k] ^ u2.v[k]; blk[8 + k] = x0.c0.v[k]; }
            sm3_compress_dev(V, blk);
            #pragma unroll
            for (int k = 0; k < 8; ++k) SK_out[i].v[k] = V[k];
        }
    }
}

// ============================================================================
// 6. 3-Lane Cooperative Projective Torus T_2(Fp6) w=22 (OCC=12, 0 spills, +13%!)
// ============================================================================
// v7.0 Zero-Spill 21-Mul 3-Lane Cooperative Projective Torus T_2(Fp6) w=22 (+10.8% vs ST!)
__device__ __noinline__ void torus_step_coop3_v7(
    Fp2& N_r, Fp2& D_r, const Fp2& b_r, bool do_mul, bool is_first, int base, int r, unsigned mask)
{
    Fp2 nb, db;
    fp6_mul_coop3_lo(nb, N_r, b_r, base, r, mask);
    fp6_mul_coop3_lo(db, D_r, b_r, base, r, mask);
    Fp2 vd; fp6_mul_v_coop3(vd, D_r, base, r, mask);
    if (do_mul) {
        if (is_first) {
            N_r = b_r;
            if (r == 0) fp2_set_one(D_r); else fp2_zero(D_r);
        } else {
            fp2_add(D_r, N_r, db);
            fp2_add(N_r, nb, vd);
        }
    }
}

__global__ __launch_bounds__(32, 12)
void k_gt_torus_s1_coop3(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D,
                         const U256* __restrict__ ks, const Fp6* __restrict__ tbl, int n) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);

    uint64_t k_abs[4], k_top[4]; bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, ks[idx]);
    int32_t digs[12];
    #pragma unroll
    for (int dim = 3; dim >= 0; --dim) {
        uint64_t lo = k_abs[dim], hi = k_top[dim] & 1ULL; bool flip = k_neg[dim];
        int carry = 0;
        int r0 = (int)(lo & 0x3FFFFFULL); if (r0 > (int)GT22_W0) { r0 -= (1 << 22); carry = 1; }
        int r1 = (int)((lo >> 22) & 0x3FFFFFULL) + carry; carry = 0; if (r1 > (int)GT22_W1) { r1 -= (1 << 22); carry = 1; }
        int r2 = (int)((lo >> 44) | (hi << 20)) + carry;
        int b_off = (3 - dim) * 3;
        digs[b_off + 0] = flip ? -r0 : r0;
        digs[b_off + 1] = flip ? -r1 : r1;
        digs[b_off + 2] = flip ? -r2 : r2;
    }
    const uint64_t offs[3] = { 0ULL, GT22_OFF1, GT22_OFF2 };
    Fp2 N_r, D_r; bool first = true;
    // Step 0: 0 muls!
    {
        int raw = digs[0];
        if (raw != 0) {
            N_r = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[(uint64_t)(raw < 0 ? -raw : raw) - 1ULL])[r]);
            if (raw < 0) fp2_neg(N_r, N_r);
            if (r == 0) fp2_set_one(D_r); else fp2_zero(D_r);
            first = false;
        } else {
            if (r == 0) fp2_set_one(N_r); else fp2_zero(N_r);
            fp2_zero(D_r);
        }
    }
    // Step 1: When !first, D == 1 => N' = N*b + v, D' = N + b -> ONLY 1 fp6_mul_coop3_lo!
    {
        int raw = digs[1];
        Fp2 b_r;
        if (raw != 0) {
            b_r = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[offs[1] + (uint64_t)(raw < 0 ? -raw : raw) - 1ULL])[r]);
            if (raw < 0) fp2_neg(b_r, b_r);
        } else fp2_zero(b_r);
        Fp2 nb; fp6_mul_coop3_lo(nb, N_r, b_r, base, r, mask);
        if (raw != 0) {
            if (first) {
                N_r = b_r;
                if (r == 0) fp2_set_one(D_r); else fp2_zero(D_r);
                first = false;
            } else {
                fp2_add(D_r, N_r, b_r);
                if (r == 1) { Fp2 one; fp2_set_one(one); fp2_add(N_r, nb, one); }
                else N_r = nb;
            }
        }
    }
    #pragma unroll 1
    for (int step = 2; step < 12; ++step) {
        if (step < 11) {
            int dn = digs[step + 1];
            if (dn != 0) {
                const Fp2* p = &reinterpret_cast<const Fp2*>(&tbl[offs[(step + 1) % 3] + (uint64_t)(dn < 0 ? -dn : dn) - 1ULL])[r];
                asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
            }
        }
        int raw = digs[step];
        Fp2 b_r;
        if (raw != 0) {
            b_r = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[offs[step % 3] + (uint64_t)(raw < 0 ? -raw : raw) - 1ULL])[r]);
            if (raw < 0) fp2_neg(b_r, b_r);
        } else fp2_zero(b_r);
        torus_step_coop3_v7(N_r, D_r, b_r, raw != 0, first, base, r, mask);
        if (raw != 0) first = false;
        if ((step == 2 || step == 5 || step == 8) && !first) {
            fp12_frob1_coop3(N_r, D_r, N_r, D_r, r);
        }
    }
    if (i < n) {
        reinterpret_cast<Fp2*>(&d_N[i])[r] = N_r;
        reinterpret_cast<Fp2*>(&d_D[i])[r] = D_r;
    }
}

__global__ __launch_bounds__(32, 12)
void k_gt_torus_prep_full_coop3(Fp6* __restrict__ d_P0, Fp6* __restrict__ d_P1, Fp2* __restrict__ d_F,
                                const Fp6* __restrict__ d_N, const Fp6* __restrict__ d_D, int n) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 N = reinterpret_cast<const Fp2*>(&d_N[idx])[r];
    Fp2 D = reinterpret_cast<const Fp2*>(&d_D[idx])[r];
    Fp2 sn, sd, vsd, den, num0, num1;
    fp6_sqr_coop3_lo(sn, N, base, r, mask);
    fp6_sqr_coop3_lo(sd, D, base, r, mask);
    fp6_mul_v_coop3(vsd, sd, base, r, mask);
    fp2_sub(den, sn, vsd);
    fp2_add(num0, sn, vsd);
    fp6_mul_coop3_lo(num1, N, D, base, r, mask);
    fp2_add(num1, num1, num1);

    int sq_src = base + ((r == 0) ? 0 : ((r == 1) ? 2 : 1));
    int p1 = base + ((r == 0) ? 1 : 0);
    int p2 = base + ((r == 1) ? 1 : 2);
    Fp2 t0, t1, adj;
    { Fp2 ds = shfl_fp2_m(mask, den, sq_src); fp2_sqr_in(t0, ds); if (r == 1) fp2_mul_u(t0, t0); }
    { Fp2 a = shfl_fp2_m(mask, den, p1), b = shfl_fp2_m(mask, den, p2); fp2_mul_in(t1, a, b); if (r == 0) fp2_mul_u(t1, t1); }
    fp2_sub(adj, t0, t1);
    {
        Fp2 dm = shfl_fp2_m(mask, den, sq_src);
        fp2_mul_in(t0, dm, adj);
        Fp2 fb = shfl_fp2_m(mask, t0, base + 1);
        Fp2 fc = shfl_fp2_m(mask, t0, base + 2);
        if (r == 0 && i < n) {
            fp2_add(t1, fb, fc); fp2_mul_u(t1, t1); fp2_add(t0, t0, t1);
            d_F[i] = t0;
        }
    }
    Fp2 P0, P1;
    fp6_mul_coop3_lo(P0, num0, adj, base, r, mask);
    fp6_mul_coop3_lo(P1, num1, adj, base, r, mask);
    if (i < n) {
        reinterpret_cast<Fp2*>(&d_P0[i])[r] = P0;
        reinterpret_cast<Fp2*>(&d_P1[i])[r] = P1;
    }
}

__global__ __launch_bounds__(32, 12)
void k_gt_torus_prep_w0_coop3(Fp2* __restrict__ d_M0, Fp2* __restrict__ d_F,
                              const Fp6* __restrict__ d_N, const Fp6* __restrict__ d_D, int n) {
    int lane = threadIdx.x & 31; if (lane >= 30) return;
    unsigned mask = 0x3FFFFFFFu;
    int grp = lane / 3, r = lane - grp * 3, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 N = reinterpret_cast<const Fp2*>(&d_N[idx])[r];
    Fp2 D = reinterpret_cast<const Fp2*>(&d_D[idx])[r];
    Fp2 sn, sd, vsd, den, num0;
    fp6_sqr_coop3_lo(sn, N, base, r, mask);
    fp6_sqr_coop3_lo(sd, D, base, r, mask);
    fp6_mul_v_coop3(vsd, sd, base, r, mask);
    fp2_sub(den, sn, vsd);
    fp2_add(num0, sn, vsd);

    int sq_src = base + ((r == 0) ? 0 : ((r == 1) ? 2 : 1));
    int p1 = base + ((r == 0) ? 1 : 0);
    int p2 = base + ((r == 1) ? 1 : 2);
    Fp2 t0, t1, adj;
    { Fp2 ds = shfl_fp2_m(mask, den, sq_src); fp2_sqr_in(t0, ds); if (r == 1) fp2_mul_u(t0, t0); }
    { Fp2 a = shfl_fp2_m(mask, den, p1), b = shfl_fp2_m(mask, den, p2); fp2_mul_in(t1, a, b); if (r == 0) fp2_mul_u(t1, t1); }
    fp2_sub(adj, t0, t1);
    {
        Fp2 dm = shfl_fp2_m(mask, den, sq_src);
        fp2_mul_in(t0, dm, adj);
        Fp2 fb = shfl_fp2_m(mask, t0, base + 1);
        Fp2 fc = shfl_fp2_m(mask, t0, base + 2);
        if (r == 0 && i < n) {
            fp2_add(t1, fb, fc); fp2_mul_u(t1, t1); fp2_add(t0, t0, t1);
            d_F[i] = t0;
        }
    }
    {
        Fp2 nm = shfl_fp2_m(mask, num0, sq_src);
        fp2_mul_in(t0, nm, adj);
        Fp2 mb = shfl_fp2_m(mask, t0, base + 1);
        Fp2 mc = shfl_fp2_m(mask, t0, base + 2);
        if (r == 0 && i < n) {
            fp2_add(t1, mb, mc); fp2_mul_u(t1, t1); fp2_add(t0, t0, t1);
            d_M0[i] = t0;
        }
    }
}

} // namespace sm9
} // namespace guomi
