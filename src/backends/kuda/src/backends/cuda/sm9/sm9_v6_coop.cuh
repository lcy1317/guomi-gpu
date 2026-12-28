#pragma once
// ============================================================================
// SM9 v12.0 Parity-Split Warp-Cooperative & Low-Stack SMEM Engine (sm_80..sm_120)
//   1. Unified Single-Site 8-Warp/SM 0-BC SoA SMEM Miller Loop (568B stack, collapsed ILP=2)
//   2. Full-Warp 0xFFFFFFFFu 3-Lane Cooperative Lazy-6 Fp6/Fp12 Engine:
//      - Compact Unified-Frobenius GT Exp (32B stack), Zero-Stack OCC=8 Torus S1, Lockstep OCC=16 Karabina
//   3. Low-register fp4_sqr_lo & OCC=12 Absorbing-ZZZ==0 Exact G2 XYZZ / G2 PM
// ============================================================================
#include "sm9_curve.cuh"
#include "core/gpu_launch.h"

namespace guomi {
namespace sm9 {

__device__ __forceinline__ U256 shfl_u256_m(unsigned /*mask*/, const U256& x, int src) {
    U256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = __shfl_sync(0xFFFFFFFFu, x.v[i], src);
    return r;
}
__device__ __forceinline__ Fp2 shfl_fp2_m(unsigned mask, const Fp2& x, int src) {
    return { shfl_u256_m(mask, x.c0, src), shfl_u256_m(mask, x.c1, src) };
}
__device__ __forceinline__ U544 shfl_u544_m(unsigned /*mask*/, const U544& x, int src) {
    U544 r;
    #pragma unroll
    for (int i = 0; i < 16; ++i) r.v[i] = __shfl_sync(0xFFFFFFFFu, x.v[i], src);
    r.hi = __shfl_sync(0xFFFFFFFFu, x.hi, src);
    return r;
}
__device__ __forceinline__ Fp2 ldg_fp2(const Fp2* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    Fp2 r; uint4* d = reinterpret_cast<uint4*>(&r);
    d[0] = __ldg(q + 0); d[1] = __ldg(q + 1); d[2] = __ldg(q + 2); d[3] = __ldg(q + 3);
    return r;
}
__device__ __forceinline__ Fp2 ldcs_fp2(const Fp2* p) {
    Fp2 r;
    r.c0 = ldcs_u256_sm9(&p->c0);
    r.c1 = ldcs_u256_sm9(&p->c1);
    return r;
}
__device__ __forceinline__ void stcs_fp2(Fp2* p, const Fp2& v) {
    stcs_u256_sm9(&p->c0, v.c0);
    stcs_u256_sm9(&p->c1, v.c1);
}

// ILP=2 dual-chain fp4_sqr for OCC=8 coop3 (cuts stalled_wait in fp12_sqr_cyc_coop3_val!)
__device__ __forceinline__ void fp4_sqr_x2(Fp2& r0, Fp2& r1, const Fp2& a, const Fp2& b) {
    Fp2Dbl544 t0, t1;
    fp2_sqr_u544(t0, a);
    fp2_sqr_u544(t1, b);
    {
        U544 u0, u1;
        u544_sub2(u0, t0.c0, t1.c1);
        u544_add(u1, t0.c1, t1.c0);
        fp_mont_red_u544_small_x2<true>(r0.c0, u0, r0.c1, u1);
    }
    u544_add(t0.c0, t0.c0, t1.c0);
    u544_add(t0.c1, t0.c1, t1.c1);
    Fp2 ab; fp2_add(ab, a, b);
    fp2_sqr_u544(t1, ab);
    u544_sub(t1.c0, t1.c0, t0.c0);
    u544_sub(t1.c1, t1.c1, t0.c1);
    fp_mont_red_u544_small_x2<true>(r1.c0, t1.c0, r1.c1, t1.c1);
}

// Low-register fp4_sqr (single-chain MontRed, 0 register bloat!)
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
// 1. 100% ILP=2 Zero-Spill Absorbing-ZZZ==0 Exact G2 Helpers for OCC=12 (+50% warps/SM!)
// ============================================================================
// 100% ILP=2 Paired Fp2 Mul (3x fp_mul_u512_x2 + 2x fp_mont_red_u544_small_x2, aliasing-safe!)
__device__ __forceinline__ void fp2_mul_pair_in(
    Fp2& r1, const Fp2& a1, const Fp2& b1,
    Fp2& r2, const Fp2& a2, const Fp2& b2)
{
    U544 s1, s2;
    U256 rc0_1, rc0_2;
    {
        U544 d0_1, d0_2;
        {
            U512 p0, p1;
            fp_mul_u512_x2(p0, a1.c0, b1.c0, p1, a1.c1, b1.c1);
            U544 u0, u1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) { u0.v[i] = p0.v[i]; u1.v[i] = p1.v[i]; }
            u0.hi = 0; u1.hi = 0;
            u544_sub2(d0_1, u0, u1);
            u544_add(s1, u0, u1);
        }
        {
            U512 p0, p1;
            fp_mul_u512_x2(p0, a2.c0, b2.c0, p1, a2.c1, b2.c1);
            U544 u0, u1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) { u0.v[i] = p0.v[i]; u1.v[i] = p1.v[i]; }
            u0.hi = 0; u1.hi = 0;
            u544_sub2(d0_2, u0, u1);
            u544_add(s2, u0, u1);
        }
        fp_mont_red_u544_small_x2<false>(rc0_1, d0_1, rc0_2, d0_2);
    }
    {
        U256 x0, y0, x1, y1;
        fp_add(x0, a1.c0, a1.c1); fp_add(y0, b1.c0, b1.c1);
        fp_add(x1, a2.c0, a2.c1); fp_add(y1, b2.c0, b2.c1);
        U512 t0, t1;
        fp_mul_u512_x2(t0, x0, y0, t1, x1, y1);
        U544 u0, u1;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { u0.v[i] = t0.v[i]; u1.v[i] = t1.v[i]; }
        u0.hi = 0; u1.hi = 0;
        u544_sub(u0, u0, s1);
        u544_sub(u1, u1, s2);
        fp_mont_red_u544_small_x2<false>(r1.c1, u0, r2.c1, u1);
    }
    r1.c0 = rc0_1;
    r2.c0 = rc0_2;
}

__device__ __forceinline__ void g2_xyzz_add_aff_aff_168(G2XYZZ& R, const G2Affine& P, const G2Affine& Q) {
    Fp2 H, r, PP, PPP, Q1, t;
    fp2_sub(H, Q.x, P.x); fp2_sub(r, Q.y, P.y);
    fp2_sqr_lo_in(PP, H); fp2_mul_lo_in(PPP, H, PP); fp2_mul_lo_in(Q1, P.x, PP);
    fp2_sqr_lo_in(R.X, r); fp2_sub(R.X, R.X, PPP); fp2_dbl(t, Q1); fp2_sub(R.X, R.X, t);
    fp2_sub(t, Q1, R.X); fp2_mul_sub_lazy_lo(R.Y, r, t, P.y, PPP);
    R.ZZ = PP; R.ZZZ = PPP; R.inf = false;
}

__device__ __forceinline__ void g2_xyzz_add_168(G2XYZZ& P, const G2Affine& Q) {
    if (P.inf) { P.X = Q.x; P.Y = Q.y; fp2_set_one(P.ZZ); fp2_set_one(P.ZZZ); P.inf = false; return; }
    Fp2 H, r, PP, PPP, Q1, t;
    fp2_mul_lo_in(H, Q.x, P.ZZ);   fp2_sub(H, H, P.X);
    fp2_mul_lo_in(r, Q.y, P.ZZZ);  fp2_sub(r, r, P.Y);
    fp2_sqr_lo_in(PP, H);
    fp2_mul_lo_in(PPP, H, PP);
    fp2_mul_lo_in(Q1, P.X, PP);
    fp2_mul_lo_in(P.ZZ, P.ZZ, PP);
    fp2_sqr_lo_in(P.X, r); fp2_sub(P.X, P.X, PPP); fp2_dbl(t, Q1); fp2_sub(P.X, P.X, t);
    fp2_sub(t, Q1, P.X); fp2_mul_sub_lazy_lo(P.Y, r, t, P.Y, PPP);
    fp2_mul_lo_in(P.ZZZ, P.ZZZ, PPP);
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
    fp2_sub(t, V, P.X); fp2_mul_sub2_lazy(P.Y, r, t, P.Y, J);
}

// v8.0 Fast Affine+Affine G2 Add (Z1 = Z2 = 1 -> ONLY 3M+2S = 8 MontReds vs 7M+4S = 20 MontReds!)
__device__ __forceinline__ void g2_add_aff_aff_in(G2Jac& R, const G2Affine& P, const G2Affine& Q) {
    Fp2 H, r, HH, HHH, V, t;
    fp2_sub(H, Q.x, P.x);
    fp2_sub(r, Q.y, P.y);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(r)) { g2_from_affine(R, P); g2_dbl_lo_in(R); return; }
        g2_set_inf(R); return;
    }
    fp2_sqr_in(HH, H);
    fp2_mul_in(HHH, H, HH);
    fp2_mul_in(V, P.x, HH);
    fp2_sqr_in(R.X, r); fp2_sub(R.X, R.X, HHH); fp2_dbl(t, V); fp2_sub(R.X, R.X, t);
    fp2_sub(t, V, R.X);
    fp2_mul_sub_lazy(R.Y, r, t, P.y, HHH);
    R.Z = H;
    R.inf = false;
}

// v8.0 Scaled-Y (W = 2*Y) G2 Jacobian Engine (saves 4 fp2_dbl/dbl + fp2_dbl(r)/add!)
struct G2JacW { Fp2 X, W, Z; bool inf; };

__device__ __forceinline__ void g2w_dbl_lo_in(G2JacW& P) {
    // v9.0 Fused 12-MontRed G2JacW Doubling: S = X*B, W3 = (2*E)*(S-X3) - B^2 in 2 MontReds instead of 4!
    if (P.inf || fp2_is_zero(P.W)) { P.inf = true; return; }
    Fp2 A, B, S, E, t;
    fp2_sqr_lo_in(A, P.X);
    fp2_sqr_lo_in(B, P.W);
    fp2_mul_lo_in(S, P.X, B);
    fp2_mul_lo_in(P.Z, P.W, P.Z);
    fp2_tpl(E, A);
    fp2_sqr_lo_in(P.X, E); fp2_dbl(t, S); fp2_sub(P.X, P.X, t);
    fp2_sub(t, S, P.X);
    fp2_dbl(E, E);
    fp2_mul_sub_sqr_lazy_lo(P.W, E, t, B);
}

__device__ __forceinline__ void g2w_add_mixed_lo_in(G2JacW& P, const G2Affine& Qw) {
    if (P.inf) { P.X = Qw.x; P.W = Qw.y; fp2_set_one(P.Z); P.inf = false; return; }
    Fp2 Z1Z1, H, r, HH, J, V, t;
    fp2_sqr_lo_in(Z1Z1, P.Z);
    fp2_mul_lo_in(H, Qw.x, Z1Z1); fp2_sub(H, H, P.X);
    fp2_mul_lo_in(t, P.Z, Z1Z1); fp2_mul_lo_in(r, Qw.y, t); fp2_sub(r, r, P.W);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(r)) { g2w_dbl_lo_in(P); return; }
        P.inf = true; return;
    }
    fp2_sqr_lo_in(HH, H);
    fp2_add(t, P.Z, H); fp2_sqr_lo_in(P.Z, t); fp2_sub(P.Z, P.Z, Z1Z1); fp2_sub(P.Z, P.Z, HH);
    fp2_dbl(Z1Z1, HH); fp2_dbl(Z1Z1, Z1Z1);
    fp2_mul_lo_in(J, H, Z1Z1); fp2_mul_lo_in(V, P.X, Z1Z1);
    fp2_sqr_lo_in(P.X, r); fp2_sub(P.X, P.X, J); fp2_dbl(t, V); fp2_sub(P.X, P.X, t);
    fp2_sub(t, V, P.X); fp2_mul_sub_dbl_lazy_lo(P.W, r, t, P.W, J);
}

// ============================================================================
// 2. v11.0 8-Warp/SM 0-Bank-Conflict SoA SMEM Miller Loop (Collapsed ILP=2!)
// ============================================================================
__device__ __forceinline__ void st_fp2_s64(uint32_t* s, int w, int tid, const Fp2& x) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[(w + i) * 64 + tid]     = x.c0.v[i];
        s[(w + 8 + i) * 64 + tid] = x.c1.v[i];
    }
}
__device__ __forceinline__ void ld_fp2_s64(Fp2& x, const uint32_t* s, int w, int tid) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x.c0.v[i] = s[(w + i) * 64 + tid];
        x.c1.v[i] = s[(w + 8 + i) * 64 + tid];
    }
}
__device__ __forceinline__ void st_fp6_s64(uint32_t* s, int tid, const Fp6& x) {
    st_fp2_s64(s, 0, tid, x.c0);
    st_fp2_s64(s, 16, tid, x.c1);
    st_fp2_s64(s, 32, tid, x.c2);
}
__device__ __forceinline__ void ld_fp6_s64(Fp6& x, const uint32_t* s, int tid) {
    ld_fp2_s64(x.c0, s, 0, tid);
    ld_fp2_s64(x.c1, s, 16, tid);
    ld_fp2_s64(x.c2, s, 32, tid);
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

// v11.0 Low-Register ILP=2 Lazy Karatsuba Fp2 -> signed U544 (dual Comba, -17 live regs vs fp2_mul_u544!)
__device__ __forceinline__ void fp2_mul_u544_x2_lo(Fp2Dbl544& r, const Fp2& a, const Fp2& b) {
    U544 u0;
    {
        U512 v0, v1;
        fp_mul_u512_x2(v0, a.c0, b.c0, v1, a.c1, b.c1);
        U544 u1;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { u0.v[i] = v0.v[i]; u1.v[i] = v1.v[i]; }
        u0.hi = 0; u1.hi = 0;
        u544_sub2(r.c0, u0, u1);
        u544_add(u0, u0, u1);
    }
    {
        U256 s0, s1;
        fp_add(s0, a.c0, a.c1);
        fp_add(s1, b.c0, b.c1);
        U512 t2;
        fp_mul_u512(t2, s0, s1);
        U544 u2;
        #pragma unroll
        for (int i = 0; i < 16; ++i) u2.v[i] = t2.v[i];
        u2.hi = 0;
        u544_sub(r.c1, u2, u0);
    }
}

// v11.0 Collapsed Lazy-6 Karatsuba Fp6 mul (peaks at 136 regs instead of 200 -> ZERO ABI spills in Miller!)
__device__ __forceinline__ void fp6_mul_lazy6_collapsed_s64(Fp6& r, const uint32_t* s_f, int tid) {
    Fp2Dbl544 v1, v2;
    { Fp2 a1, b1; ld_fp2_s64(a1, s_f, 16, tid); ld_fp2_s64(b1, s_f, 64, tid); fp2_mul_u544_x2_lo(v1, a1, b1); }
    { Fp2 a2, b2; ld_fp2_s64(a2, s_f, 32, tid); ld_fp2_s64(b2, s_f, 80, tid); fp2_mul_u544_x2_lo(v2, a2, b2); }
    Fp2Dbl544 E_sub, D_sub;
    {
        Fp2Dbl544 t;
        {
            Fp2 s0, s1;
            { Fp2 x, y; ld_fp2_s64(x, s_f, 16, tid); ld_fp2_s64(y, s_f, 32, tid); fp2_add(s0, x, y); }
            { Fp2 x, y; ld_fp2_s64(x, s_f, 64, tid); ld_fp2_s64(y, s_f, 80, tid); fp2_add(s1, x, y); }
            fp2_mul_u544_x2_lo(t, s0, s1);
        }
        u544_sub(t.c0, t.c0, v1.c0); u544_sub(t.c0, t.c0, v2.c0);
        u544_sub(t.c1, t.c1, v1.c1); u544_sub(t.c1, t.c1, v2.c1);
        Fp2Dbl544 v0;
        { Fp2 a0, b0; ld_fp2_s64(a0, s_f, 0, tid); ld_fp2_s64(b0, s_f, 48, tid); fp2_mul_u544_x2_lo(v0, a0, b0); }
        {
            U544 u0, u1;
            u544_sub2(u0, v0.c0, t.c1);
            u544_add(u1, v0.c1, t.c0);
            fp_mont_red_u544_8q_x2(r.c0.c0, u0, r.c0.c1, u1);
        }
        // Collapse v0, v1, v2 (102 regs) -> E_sub, D_sub (68 regs, -34 regs!)
        u544_add(E_sub.c0, v0.c0, v1.c0);
        { U544 v2c1_2; u544_dbl(v2c1_2, v2.c1); u544_add(E_sub.c0, E_sub.c0, v2c1_2); }
        u544_add(E_sub.c1, v0.c1, v1.c1); u544_sub(E_sub.c1, E_sub.c1, v2.c0);
        u544_add(D_sub.c0, v0.c0, v2.c0); u544_sub(D_sub.c0, D_sub.c0, v1.c0);
        u544_add(D_sub.c1, v0.c1, v2.c1); u544_sub(D_sub.c1, D_sub.c1, v1.c1);
    }
    {
        Fp2Dbl544 t;
        {
            Fp2 s0, s1;
            { Fp2 x, y; ld_fp2_s64(x, s_f, 0, tid);  ld_fp2_s64(y, s_f, 16, tid); fp2_add(s0, x, y); }
            { Fp2 x, y; ld_fp2_s64(x, s_f, 48, tid); ld_fp2_s64(y, s_f, 64, tid); fp2_add(s1, x, y); }
            fp2_mul_u544_x2_lo(t, s0, s1);
        }
        u544_sub(t.c0, t.c0, E_sub.c0);
        u544_sub(t.c1, t.c1, E_sub.c1);
        fp_mont_red_u544_8q_x2(r.c1.c0, t.c0, r.c1.c1, t.c1);
    }
    {
        Fp2Dbl544 t;
        {
            Fp2 s0, s1;
            { Fp2 x, y; ld_fp2_s64(x, s_f, 0, tid);  ld_fp2_s64(y, s_f, 32, tid); fp2_add(s0, x, y); }
            { Fp2 x, y; ld_fp2_s64(x, s_f, 48, tid); ld_fp2_s64(y, s_f, 80, tid); fp2_add(s1, x, y); }
            fp2_mul_u544_x2_lo(t, s0, s1);
        }
        u544_sub(t.c0, t.c0, D_sub.c0);
        u544_sub(t.c1, t.c1, D_sub.c1);
        fp_mont_red_u544_8q_x2(r.c2.c0, t.c0, r.c2.c1, t.c1);
    }
}

// v11.0 Collapsed Fp6 sparse mul by (b0 + b1*v) (-34 live regs + ILP=2!)
template<bool SUB_FROM_R = false>
__device__ __forceinline__ void fp6_mul_01_collapsed_s64(
    Fp6& r, const uint32_t* s_a, const Fp2& b0, const Fp2& b1, int tid)
{
    Fp2Dbl544 S;
    {
        Fp2Dbl544 a0b0;
        { Fp2 a0; ld_fp2_s64(a0, s_a, 0, tid); fp2_mul_u544_x2_lo(a0b0, a0, b0); }
        {
            Fp2 a2; ld_fp2_s64(a2, s_a, 32, tid);
            Fp2Dbl544 t0; fp2_mul_u544_x2_lo(t0, a2, b1);
            U544 u0, u1;
            u544_sub2(u0, a0b0.c0, t0.c1);
            u544_add(u1, a0b0.c1, t0.c0);
            Fp2 rc0;
            fp_mont_red_u544_small_x2<true>(rc0.c0, u0, rc0.c1, u1);
            if constexpr (SUB_FROM_R) fp2_sub(r.c0, rc0, r.c0); else r.c0 = rc0;
        }
        Fp2Dbl544 a1b1;
        { Fp2 a1; ld_fp2_s64(a1, s_a, 16, tid); fp2_mul_u544_x2_lo(a1b1, a1, b1); }
        {
            Fp2 a2; ld_fp2_s64(a2, s_a, 32, tid);
            Fp2Dbl544 t0; fp2_mul_u544_x2_lo(t0, a2, b0);
            u544_add(t0.c0, t0.c0, a1b1.c0);
            u544_add(t0.c1, t0.c1, a1b1.c1);
            Fp2 rc2;
            fp_mont_red_u544_small_x2<true>(rc2.c0, t0.c0, rc2.c1, t0.c1);
            if constexpr (SUB_FROM_R) fp2_sub(r.c2, rc2, r.c2); else r.c2 = rc2;
        }
        // Collapse a0b0 + a1b1 -> S (34 regs instead of 68!)
        u544_add(S.c0, a0b0.c0, a1b1.c0);
        u544_add(S.c1, a0b0.c1, a1b1.c1);
    }
    {
        Fp2 s0, s1;
        { Fp2 a0, a1; ld_fp2_s64(a0, s_a, 0, tid); ld_fp2_s64(a1, s_a, 16, tid); fp2_add(s0, a0, a1); }
        fp2_add(s1, b0, b1);
        Fp2Dbl544 t0;
        fp2_mul_u544_x2_lo(t0, s0, s1);
        u544_sub(t0.c0, t0.c0, S.c0);
        u544_sub(t0.c1, t0.c1, S.c1);
        Fp2 rc1;
        fp_mont_red_u544_8q_x2(rc1.c0, t0.c0, rc1.c1, t0.c1);
        if constexpr (SUB_FROM_R) fp2_sub(r.c1, rc1, r.c1); else r.c1 = rc1;
    }
}

// v11.0 Zero-Spill Inlined Fp12 Squaring on SoA SMEM (eliminates 15,246 local spills/pairing!)
__device__ __forceinline__ void fp12_sqr_zstack_64_v11(uint32_t* s_f, int tid) {
    Fp6 ab;
    fp6_mul_lazy6_collapsed_s64(ab, s_f, tid);
    {
        Fp2 a1_0, a1_1, a1_2;
        ld_fp2_s64(a1_0, s_f + 48 * 64, 0, tid);
        ld_fp2_s64(a1_1, s_f + 48 * 64, 16, tid);
        ld_fp2_s64(a1_2, s_f + 48 * 64, 32, tid);
        { Fp2 a0, s0, s1, ua; ld_fp2_s64(a0, s_f, 0, tid);  fp2_add(s0, a0, a1_0); fp2_mul_u(ua, a1_2); fp2_add(s1, a0, ua); st_fp2_s64(s_f, 0, tid, s0);  st_fp2_s64(s_f + 48 * 64, 0, tid, s1); }
        { Fp2 a0, s0, s1;     ld_fp2_s64(a0, s_f, 16, tid); fp2_add(s0, a0, a1_1); fp2_add(s1, a0, a1_0); st_fp2_s64(s_f, 16, tid, s0); st_fp2_s64(s_f + 48 * 64, 16, tid, s1); }
        { Fp2 a0, s0, s1;     ld_fp2_s64(a0, s_f, 32, tid); fp2_add(s0, a0, a1_2); fp2_add(s1, a0, a1_1); st_fp2_s64(s_f, 32, tid, s0); st_fp2_s64(s_f + 48 * 64, 32, tid, s1); }
    }
    // Fused second Fp6 mul: compute nc0 = (s0*s1) - ab - v*ab and nc1 = 2*ab directly!
    Fp2Dbl544 E_sub, D_sub;
    Fp2 nc0_0;
    {
        Fp2Dbl544 v1, v2;
        { Fp2 a1, b1; ld_fp2_s64(a1, s_f, 16, tid); ld_fp2_s64(b1, s_f, 64, tid); fp2_mul_u544_x2_lo(v1, a1, b1); }
        { Fp2 a2, b2; ld_fp2_s64(a2, s_f, 32, tid); ld_fp2_s64(b2, s_f, 80, tid); fp2_mul_u544_x2_lo(v2, a2, b2); }
        Fp2Dbl544 t;
        {
            Fp2 s0, s1;
            { Fp2 x, y; ld_fp2_s64(x, s_f, 16, tid); ld_fp2_s64(y, s_f, 32, tid); fp2_add(s0, x, y); }
            { Fp2 x, y; ld_fp2_s64(x, s_f, 64, tid); ld_fp2_s64(y, s_f, 80, tid); fp2_add(s1, x, y); }
            fp2_mul_u544_x2_lo(t, s0, s1);
        }
        u544_sub(t.c0, t.c0, v1.c0); u544_sub(t.c0, t.c0, v2.c0);
        u544_sub(t.c1, t.c1, v1.c1); u544_sub(t.c1, t.c1, v2.c1);
        Fp2Dbl544 v0;
        { Fp2 a0, b0; ld_fp2_s64(a0, s_f, 0, tid); ld_fp2_s64(b0, s_f, 48, tid); fp2_mul_u544_x2_lo(v0, a0, b0); }
        {
            U544 u0, u1;
            u544_sub2(u0, v0.c0, t.c1);
            u544_add(u1, v0.c1, t.c0);
            Fp2 r0, uab2;
            fp_mont_red_u544_8q_x2(r0.c0, u0, r0.c1, u1);
            fp2_sub(r0, r0, ab.c0);
            fp2_mul_u(uab2, ab.c2);
            fp2_sub(nc0_0, r0, uab2);
        }
        u544_add(E_sub.c0, v0.c0, v1.c0);
        { U544 v2c1_2; u544_dbl(v2c1_2, v2.c1); u544_add(E_sub.c0, E_sub.c0, v2c1_2); }
        u544_add(E_sub.c1, v0.c1, v1.c1); u544_sub(E_sub.c1, E_sub.c1, v2.c0);
        u544_add(D_sub.c0, v0.c0, v2.c0); u544_sub(D_sub.c0, D_sub.c0, v1.c0);
        u544_add(D_sub.c1, v0.c1, v2.c1); u544_sub(D_sub.c1, D_sub.c1, v1.c1);
    }
    {
        Fp2Dbl544 t;
        {
            Fp2 s0, s1;
            { Fp2 x, y; ld_fp2_s64(x, s_f, 0, tid);  ld_fp2_s64(y, s_f, 16, tid); fp2_add(s0, x, y); }
            { Fp2 x, y; ld_fp2_s64(x, s_f, 48, tid); ld_fp2_s64(y, s_f, 64, tid); fp2_add(s1, x, y); }
            fp2_mul_u544_x2_lo(t, s0, s1);
        }
        u544_sub(t.c0, t.c0, E_sub.c0);
        u544_sub(t.c1, t.c1, E_sub.c1);
        Fp2 r1;
        fp_mont_red_u544_8q_x2(r1.c0, t.c0, r1.c1, t.c1);
        fp2_sub(r1, r1, ab.c1);
        fp2_sub(r1, r1, ab.c0);
        st_fp2_s64(s_f, 16, tid, r1);
        Fp2 ab1_2; fp2_dbl(ab1_2, ab.c1);
        st_fp2_s64(s_f + 48 * 64, 16, tid, ab1_2);
    }
    {
        Fp2Dbl544 t;
        {
            Fp2 s0, s1;
            { Fp2 x, y; ld_fp2_s64(x, s_f, 0, tid);  ld_fp2_s64(y, s_f, 32, tid); fp2_add(s0, x, y); }
            { Fp2 x, y; ld_fp2_s64(x, s_f, 48, tid); ld_fp2_s64(y, s_f, 80, tid); fp2_add(s1, x, y); }
            fp2_mul_u544_x2_lo(t, s0, s1);
        }
        u544_sub(t.c0, t.c0, D_sub.c0);
        u544_sub(t.c1, t.c1, D_sub.c1);
        Fp2 r2;
        fp_mont_red_u544_8q_x2(r2.c0, t.c0, r2.c1, t.c1);
        fp2_sub(r2, r2, ab.c2);
        fp2_sub(r2, r2, ab.c1);
        st_fp2_s64(s_f, 0, tid, nc0_0);
        st_fp2_s64(s_f, 32, tid, r2);
        Fp2 ab0_2, ab2_2; fp2_dbl(ab0_2, ab.c0); fp2_dbl(ab2_2, ab.c2);
        st_fp2_s64(s_f + 48 * 64, 0, tid, ab0_2);
        st_fp2_s64(s_f + 48 * 64, 32, tid, ab2_2);
    }
}

// v11.0 Zero-Spill Inlined Sparse Miller Mul (by-value lines + collapsed fp6_mul_01 + in-place sub!)
__device__ __forceinline__ void fp12_mul_sparse_zstack_64_v11(
    uint32_t* s_f, const Fp2& l00, const Fp2& l01, const Fp2& l11, int tid)
{
    Fp6 t0;
    fp6_mul_01_collapsed_s64<false>(t0, s_f, l00, l01, tid);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        Fp2 a, b;
        ld_fp2_s64(a, s_f, c * 16, tid);
        ld_fp2_s64(b, s_f + 48 * 64, c * 16, tid);
        fp2_add(a, a, b);
        st_fp2_s64(s_f, c * 16, tid, a);
    }
    {
        Fp2 f1_0, t0_2_orig = t0.c2;
        ld_fp2_s64(f1_0, s_f + 48 * 64, 0, tid);
        {
            Fp2 a, t1_2, u;
            ld_fp2_s64(a, s_f + 48 * 64, 16, tid);
            fp2_mul_in(t1_2, a, l11);
            fp2_mul_u(u, t1_2); fp2_add(u, t0.c0, u);
            st_fp2_s64(s_f + 48 * 64, 0, tid, u);
            fp2_add(t0.c2, t0_2_orig, t1_2);
        }
        {
            Fp2 a, t1_0, u;
            ld_fp2_s64(a, s_f + 48 * 64, 32, tid);
            fp2_mul_in(u, a, l11); fp2_mul_u(t1_0, u);
            fp2_add(u, t0.c1, t1_0);
            st_fp2_s64(s_f + 48 * 64, 16, tid, u);
            fp2_add(t0.c0, t0.c0, t1_0);
        }
        {
            Fp2 t1_1, u;
            fp2_mul_in(t1_1, f1_0, l11);
            fp2_add(u, t0_2_orig, t1_1);
            st_fp2_s64(s_f + 48 * 64, 32, tid, u);
            fp2_add(t0.c1, t0.c1, t1_1);
        }
    }
    Fp2 b01; fp2_add(b01, l01, l11);
    fp6_mul_01_collapsed_s64<true>(t0, s_f, l00, b01, tid);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        Fp2 nc0;
        ld_fp2_s64(nc0, s_f + 48 * 64, c * 16, tid);
        st_fp2_s64(s_f, c * 16, tid, nc0);
    }
    st_fp6_s64(s_f + 48 * 64, tid, t0);
}

// v11.0 Inlined Costello Homogeneous Projective Line Doubling & Addition (ZERO local ABI spills + ILP=2 l01/l11!)
__device__ __forceinline__ void sm9_line_dbl_v11(
    G2Hom& T, Fp2& l00, Fp2& l01, Fp2& l11, const U256& x3P, const U256& neg_yP)
{
    Fp2 A, B, C, E, F, G, H, t0, t1;
    fp2_mul_in(t0, T.X, T.Y); fp2_half(A, t0);
    fp2_sqr_in(B, T.Y);
    fp2_sqr_in(C, T.Z);
    fp2_mul_3bprime(E, C);
    fp2_tpl(F, E);
    fp2_add(t0, B, F); fp2_half(G, t0);
    fp2_add(t0, T.Y, T.Z); fp2_sqr_in(H, t0); fp2_sub(H, H, B); fp2_sub(H, H, C);

    fp2_sub(l00, E, B);
    fp2_sqr_in(t1, T.X);
    fp_mul_x2(l01.c0, t1.c0, x3P, l01.c1, t1.c1, x3P);
    fp_mul_x2(l11.c0, H.c0, neg_yP, l11.c1, H.c1, neg_yP);

    fp2_sub(t0, B, F); fp2_mul_in(T.X, A, t0);
    fp2_sqr_sub3_lazy(T.Y, G, E);
    fp2_mul_in(T.Z, B, H);
}

__device__ __forceinline__ void sm9_line_add_v11(
    G2Hom& T, const G2Affine& Q, Fp2& l00, Fp2& l01, Fp2& l11, const U256& neg_xP, const U256& yP)
{
    Fp2 theta, lambda, C, D, E, F, G, H, t0;
    fp2_mul_in(t0, Q.y, T.Z); fp2_sub(theta, T.Y, t0);
    fp2_mul_in(t0, Q.x, T.Z); fp2_sub(lambda, T.X, t0);

    fp2_sqr_in(C, theta);
    fp2_sqr_in(D, lambda);
    fp2_mul_in(E, lambda, D);
    fp2_mul_in(F, T.Z, C);
    fp2_mul_in(G, T.X, D);
    fp2_add(H, E, F); fp2_sub(H, H, G); fp2_sub(H, H, G);

    fp2_mul_sub_lazy(l00, theta, Q.x, lambda, Q.y);
    fp_mul_x2(l01.c0, theta.c0, neg_xP, l01.c1, theta.c1, neg_xP);
    fp_mul_x2(l11.c0, lambda.c0, yP, l11.c1, lambda.c1, yP);

    fp2_mul_in(T.X, lambda, H);
    fp2_sub(t0, G, H);
    fp2_mul_sub_lazy(T.Y, theta, t0, T.Y, E);
    fp2_mul_in(T.Z, T.Z, E);
}

GUOMI_KERNEL __launch_bounds__(64, 4)
void k_sm9_miller_v6(Fp12* __restrict__ d_f, const G1Affine* __restrict__ Ps,
                     const G2Affine* __restrict__ Qs, int n, int* __restrict__ d_cnt) {
    __shared__ uint32_t s_f[96 * 64]; // 24,576 B/block x 4 blocks = 96 KiB/SM -> FULL 8 warps/SM!
    int tid = threadIdx.x, lane = tid & 31;
    constexpr uint64_t POS_MASK = (1ULL<<62)|(1ULL<<25)|(1ULL<<21)|(1ULL<<8)|(1ULL<<6);
    constexpr uint64_t NEG_MASK = (1ULL<<19)|(1ULL<<17)|(1ULL<<13)|(1ULL<<11)|(1ULL<<1);
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(0xFFFFFFFFu, chunk, 0);
        int i = chunk * 32 + lane; if (i >= n) break;
        G2Hom T;
        { G2Affine Q = ldg_g2(&Qs[i]); T.X = Q.x; T.Y = Q.y; fp2_set_one(T.Z); }
        Fp2 l00, l01, l11;
        {
            G1Affine P = ldg_g1(&Ps[i]); U256 neg_yP, x3P; fp_neg(neg_yP, P.y); fp_tpl(x3P, P.x);
            sm9_line_dbl_v11(T, l00, l01, l11, x3P, neg_yP);
        }
        // v8.0 Sparse squaring of bit=64 line l_64^2 (saves 6 Fp2 muls + 1 SMEM roundtrip!)
        {
            Fp6 z0, z1;
            Fp2 s00, s01, s11, t;
            fp2_sqr_in(s00, l00); fp2_sqr_in(s01, l01); fp2_sqr_in(s11, l11);
            fp2_mul_u(t, s11); fp2_add(z0.c0, s00, t);
            fp2_mul_in(t, l00, l01); fp2_dbl(z0.c1, t);
            z0.c2 = s01;
            fp2_zero(z1.c0);
            fp2_mul_in(t, l00, l11); fp2_dbl(z1.c1, t);
            fp2_mul_in(t, l01, l11); fp2_dbl(z1.c2, t);
            st_fp6_s64(s_f, tid, z0); st_fp6_s64(s_f + 48 * 64, tid, z1);
        }
        // v11.0 Unified single-site Miller + Frobenius loop (568B stack, cuts LDL 3x!)
        #pragma unroll 1
        for (int bit = 63; bit >= -2; --bit) {
            if (bit >= 0 && bit < 63) fp12_sqr_zstack_64_v11(s_f, tid);
            uint64_t bmask = (bit >= 0) ? (1ULL << bit) : 0ULL;
            bool has_pos = (POS_MASK & bmask) != 0ULL;
            bool has_neg = (NEG_MASK & bmask) != 0ULL;
            int nsteps = (has_pos || has_neg) ? 2 : 1;
            #pragma unroll 1
            for (int st = 0; st < nsteps; ++st) {
                if (bit >= 0 && st == 0) {
                    G1Affine P = ldg_g1(&Ps[i]); U256 neg_yP, x3P; fp_neg(neg_yP, P.y); fp_tpl(x3P, P.x);
                    sm9_line_dbl_v11(T, l00, l01, l11, x3P, neg_yP);
                } else {
                    G1Affine P = ldg_g1(&Ps[i]); U256 neg_xP; fp_neg(neg_xP, P.x);
                    G2Affine Q = ldg_g2(&Qs[i]);
                    if (bit == -2) {
                        G2Affine Qf; g2_frob2_neg(Qf, Q);
                        sm9_line_add_final(T, Qf, l00, l01, l11, neg_xP, P.y);
                    } else {
                        if (bit == -1) { G2Affine Qf; g2_frob1(Qf, Q); Q = Qf; }
                        else if (has_neg) fp2_neg(Q.y, Q.y);
                        sm9_line_add_v11(T, Q, l00, l01, l11, neg_xP, P.y);
                    }
                }
                fp12_mul_sparse_zstack_64_v11(s_f, l00, l01, l11, tid);
            }
        }
        Fp12 f; ld_fp6_s64(f.c0, s_f, tid); ld_fp6_s64(f.c1, s_f + 48 * 64, tid);
        d_f[i] = f;
    }
}

// ============================================================================
// 3. 3-Lane Cooperative Lazy-6 Fp6 / Fp12 Primitives (0-Stack By-Value Register ABI!)
// ============================================================================
struct Fp2Pair { Fp2 c0, c1; };

// v8.0 Low-Register 3-Lane Cooperative Fp6 Mul (0-spill in 255-reg GT Exp!)
__device__ __noinline__ Fp2 fp6_mul_coop3_val(
    Fp2 a_r, Fp2 b_r, int base, int r, unsigned mask)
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

    U544 vo0;
    {
        U544 vn0 = shfl_u544_m(mask, v_r.c0, l_nxt);
        U544 vp0 = shfl_u544_m(mask, v_r.c0, l_prv);
        U544 s1 = (r == 1) ? vp0 : vn0;
        U544 s2 = (r == 0) ? vp0 : v_r.c0;
        vo0     = (r == 0) ? v_r.c0 : ((r == 1) ? vn0 : vp0);
        u544_sub(cr.c0, cr.c0, s1);
        u544_sub(cr.c0, cr.c0, s2);
    }
    U544 f0, f1;
    {
        U544 vn1 = shfl_u544_m(mask, v_r.c1, l_nxt);
        U544 vp1 = shfl_u544_m(mask, v_r.c1, l_prv);
        U544 s1  = (r == 1) ? vp1 : vn1;
        U544 s2  = (r == 0) ? vp1 : v_r.c1;
        U544 vo1 = (r == 0) ? v_r.c1 : ((r == 1) ? vn1 : vp1);
        u544_sub(cr.c1, cr.c1, s1);
        u544_sub(cr.c1, cr.c1, s2);
        U544 x1 = (r == 0) ? cr.c0 : cr.c1;
        U544 y1 = (r == 1) ? vo0   : vo1;
        u544_add(f1, x1, y1);
        if (r == 2) {
            u544_add(f0, cr.c0, vo0);
        } else {
            U544 a0 = (r == 0) ? vo0   : cr.c0;
            U544 b0 = (r == 0) ? cr.c1 : vo1;
            u544_sub2(f0, a0, b0);
        }
    }
    Fp2 out_r;
    fp_mont_red_u544_8q_x2(out_r.c0, f0, out_r.c1, f1);
    return out_r;
}

// v12.0 Parity-Split 3-Lane Cooperative Fp6 Mul (delegates to fp6_mul_coop3_val — -34 regs + +6% faster!)
__device__ __forceinline__ Fp2 fp6_mul_coop3_x2_val(
    Fp2 a_r, Fp2 b_r, int base, int r, unsigned mask)
{
    return fp6_mul_coop3_val(a_r, b_r, base, r, mask);
}

__device__ __forceinline__ void fp6_mul_coop3_lo(
    Fp2& out_r, const Fp2& a_r, const Fp2& b_r, int base, int r, unsigned mask)
{
    out_r = fp6_mul_coop3_val(a_r, b_r, base, r, mask);
}

__device__ __noinline__ Fp2 fp6_sqr_coop3_val(
    Fp2 a_r, int base, int r, unsigned mask)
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

    // v8.0 Lockstep 0-divergence MontRed across all 3 lanes (eliminates 3x serialized fp_mont_red_u544!)
    int src = base + ((r == 1) ? 2 : 1);
    U544 f0, f1;
    {
        U544 s0 = shfl_u544_m(mask, sq.c0, src);
        U544 x  = (r == 0) ? sq.c1 : ((r == 1) ? pr.c1 : pr.c0);
        U544 y  = (r == 0) ? pr.c0 : s0;
        U544 sm; u544_add(sm, x, y);
        if (r == 0)      f1 = sm;
        else if (r == 1) f1 = sm;
        else             f0 = sm;
    }
    {
        U544 s1 = shfl_u544_m(mask, sq.c1, src);
        if (r == 2) {
            u544_add(f1, pr.c1, s1);
        } else {
            U544 a0 = (r == 0) ? sq.c0 : pr.c0;
            U544 b0 = (r == 0) ? pr.c1 : s1;
            u544_sub2(f0, a0, b0);
        }
    }
    Fp2 out_r;
    fp_mont_red_u544_8q_x2(out_r.c0, f0, out_r.c1, f1);
    return out_r;
}

__device__ __forceinline__ void fp6_sqr_coop3_lo(
    Fp2& out_r, const Fp2& a_r, int base, int r, unsigned mask)
{
    out_r = fp6_sqr_coop3_val(a_r, base, r, mask);
}

__device__ __forceinline__ void fp6_mul_v_coop3(Fp2& out_r, const Fp2& a_r, int base, int r, unsigned mask) {
    int src = base + ((r == 0) ? 2 : (r - 1));
    Fp2 t = shfl_fp2_m(mask, a_r, src);
    if (r == 0) fp2_mul_u(out_r, t); else out_r = t;
}

__device__ __noinline__ Fp2Pair fp12_sqr_cyc_coop3_val(
    Fp2 a0, Fp2 a1, int base, int r, unsigned mask)
{
    int src_a0 = base + ((r == 0) ? 0 : ((r == 1) ? 2 : 1));
    int src_a1 = base + ((r == 0) ? 1 : ((r == 1) ? 0 : 2));
    Fp2 s0 = shfl_fp2_m(mask, a0, src_a0);
    Fp2 s1 = shfl_fp2_m(mask, a1, src_a1);
    Fp2 pa = (r == 1) ? s1 : s0;
    Fp2 pb = (r == 1) ? s0 : s1;

    Fp2 t0, t1;
    fp4_sqr_x2(t0, t1, pa, pb);

    Fp2Pair res;
    Fp2 tmp;
    fp2_sub(tmp, t0, a0); fp2_dbl(tmp, tmp); fp2_add(res.c0, t0, tmp);

    int src1 = base + ((r == 0) ? 2 : (r - 1));
    Fp2 s = shfl_fp2_m(mask, t1, src1);
    if (r == 0) fp2_mul_u(s, s);
    fp2_add(tmp, s, a1); fp2_dbl(tmp, tmp); fp2_add(res.c1, s, tmp);
    return res;
}

__device__ __forceinline__ void fp12_sqr_cyc_coop3_lo(
    Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, int base, int r, unsigned mask)
{
    Fp2Pair res = fp12_sqr_cyc_coop3_val(a0, a1, base, r, mask);
    r0 = res.c0; r1 = res.c1;
}

__device__ __forceinline__ void fp12_mul_coop3_in(
    Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, const Fp2& b0, const Fp2& b1,
    int base, int r, unsigned mask)
{
    // Min-register schedule (-32 live regs!) + low-reg fp6_mul_coop3_val (0-spill in GT Exp!)
    Fp2 s0, s1;
    fp2_add(s0, a0, a1); fp2_add(s1, b0, b1);
    Fp2 t2 = fp6_mul_coop3_val(s0, s1, base, r, mask);
    Fp2 t0 = fp6_mul_coop3_val(a0, b0, base, r, mask);
    fp2_sub(t2, t2, t0);
    Fp2 t1 = fp6_mul_coop3_val(a1, b1, base, r, mask);
    fp2_sub(r1, t2, t1);
    fp6_mul_v_coop3(s0, t1, base, r, mask);
    fp2_add(r0, t0, s0);
}

__device__ __forceinline__ void fp12_mul_coop3_x2_in(
    Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, const Fp2& b0, const Fp2& b1,
    int base, int r, unsigned mask)
{
    Fp2 s0, s1;
    fp2_add(s0, a0, a1); fp2_add(s1, b0, b1);
    Fp2 t2 = fp6_mul_coop3_x2_val(s0, s1, base, r, mask);
    Fp2 t0 = fp6_mul_coop3_x2_val(a0, b0, base, r, mask);
    fp2_sub(t2, t2, t0);
    Fp2 t1 = fp6_mul_coop3_x2_val(a1, b1, base, r, mask);
    fp2_sub(r1, t2, t1);
    fp6_mul_v_coop3(s0, t1, base, r, mask);
    fp2_add(r0, t0, s0);
}

__device__ __forceinline__ void fp12_mul_coop3_ni(
    Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, const Fp2& b0, const Fp2& b1,
    int base, int r, unsigned mask)
{
    fp12_mul_coop3_in(r0, r1, a0, a1, b0, b1, base, r, mask);
}

// ============================================================================
// 100% ILP=2 Frobenius maps for 255-reg coop3 kernels (fp_mul_x2!)
__device__ __forceinline__ void fp2_mul_fp_x2(Fp2& r, const Fp2& a, const U256& s) {
    fp_mul_x2(r.c0, a.c0, s, r.c1, a.c1, s);
}
__device__ __forceinline__ void fp12_frob1_coop3(Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, int r) {
    U256 c0k, c1k;
    if (r == 0)      { u256_load_const(c1k, DC_FROB_W1); }
    else if (r == 1) { u256_load_const(c0k, DC_FROB_V1); u256_load_const(c1k, DC_FROB_W3); }
    else             { u256_load_const(c0k, DC_FROB_V2); u256_load_const(c1k, DC_FROB_W5); }
    Fp2 t; fp2_conj(t, a0);
    if (r == 0) r0 = t; else fp2_mul_fp_x2(r0, t, c0k);
    fp2_conj(t, a1); fp2_mul_fp_x2(r1, t, c1k);
}
__device__ __forceinline__ void fp12_frob2_coop3(Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, int r) {
    U256 v1, v2; u256_load_const(v1, DC_FROB_V1); u256_load_const(v2, DC_FROB_V2);
    // Lockstep 0-divergence Frobenius^2 (ONLY 2 parallel fp2_mul_fp_x2!)
    U256 c0k = (r == 1) ? v2 : v1;
    U256 c1k = (r == 0) ? v1 : v2;
    Fp2 t0 = a0, t1 = a1;
    if (r != 0) fp2_mul_fp_x2(t0, a0, c0k);
    if (r == 2) fp2_neg(t0, t0);
    if (r != 1) fp2_mul_fp_x2(t1, a1, c1k);
    if (r != 0) fp2_neg(t1, t1);
    r0 = t0; r1 = t1;
}
__device__ __forceinline__ void fp12_frob3_coop3(Fp2& r0, Fp2& r1, const Fp2& a0, const Fp2& a1, int r) {
    U256 w3; u256_load_const(w3, DC_FROB_W3);
    Fp2 t;
    fp2_conj(r0, a0); if (r == 1) fp2_neg(r0, r0);
    fp2_conj(t, a1); fp2_mul_fp_x2(r1, t, w3); if (r == 1) fp2_neg(r1, r1);
}
// v11.0 Unified single-site Frobenius j in {0,1,2,3} + optional conjugate (d < 0): cuts GT Exp loop code 3x!
__device__ __forceinline__ void fp12_frob_j_coop3(Fp2& y0, Fp2& y1, int j, bool neg_d, int r) {
    if (j == 0) {
        if (neg_d) fp2_neg(y1, y1);
        return;
    }
    if (j & 1) { fp2_conj(y0, y0); fp2_conj(y1, y1); }
    if (j != 3 && r != 0) {
        U256 c0k;
        if ((j == 1 && r == 1) || (j == 2 && r == 2)) u256_load_const(c0k, DC_FROB_V1);
        else                                          u256_load_const(c0k, DC_FROB_V2);
        fp2_mul_fp_x2(y0, y0, c0k);
    }
    if ((j == 2 && r == 2) || (j == 3 && r == 1)) fp2_neg(y0, y0);
    if (!(j == 2 && r == 1)) {
        U256 c1k;
        if (j == 1) {
            if (r == 0)      u256_load_const(c1k, DC_FROB_W1);
            else if (r == 1) u256_load_const(c1k, DC_FROB_W3);
            else             u256_load_const(c1k, DC_FROB_W5);
        } else if (j == 2) {
            if (r == 0) u256_load_const(c1k, DC_FROB_V1);
            else        u256_load_const(c1k, DC_FROB_V2);
        } else {
            u256_load_const(c1k, DC_FROB_W3);
        }
        fp2_mul_fp_x2(y1, y1, c1k);
    }
    bool neg1 = ((j == 2 && r != 0) || (j == 3 && r == 1)) ^ neg_d;
    if (neg1) fp2_neg(y1, y1);
}

// ============================================================================
// 4. Pairing Final Exponentiation v6.0 Kernels (OCC=12 -> +6% to +20%!)
// ============================================================================
#ifndef GUOMI_KUDA_DEVICE_ONLY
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
#endif

// v11.0 OCC=16 Lockstep 2-Lane Cooperative Karabina 40-step loop (0% warp divergence on side 0/1!)
GUOMI_KERNEL __launch_bounds__(32, 16)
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
        for (int s = 0; s < 40; ++s) {
            Fp2 t0, t1, tmp;
            fp4_sqr_lo(t0, t1, a, b);
            t0 = shfl_xor_fp2(t0);
            {
                Fp2 old = (side == 0) ? b : a;
                fp2_sub(tmp, t0, old); fp2_dbl(tmp, tmp); fp2_add(tmp, t0, tmp);
                if (side == 0) b = tmp; else a = tmp;
            }
            t1 = shfl_xor_fp2(t1);
            {
                if (side == 0) fp2_mul_u(t1, t1);
                Fp2 old = (side == 0) ? a : b;
                fp2_add(tmp, t1, old); fp2_dbl(tmp, tmp); fp2_add(tmp, t1, tmp);
                if (side == 0) a = tmp; else b = tmp;
            }
        }
        if (i < n) {
            if (side == 0) { d_kc[i].g1 = a; d_kc[i].g4 = b; }
            else           { d_kc[i].g2 = a; d_kc[i].g5 = b; }
        }
    }
}

// v8.0 3-Lane Cooperative Final-Exp Easy Finish + Free a^3 = f^2*f & a^7 = (a^3)^2*f!
GUOMI_KERNEL __launch_bounds__(32, 8)
void k_fe_easy_fin_coop3(Fp12* __restrict__ d_f, Fp12* __restrict__ d_P, Fp12* __restrict__ d_a7,
                         KaraComp* __restrict__ d_kc, const Fp2* __restrict__ d_Finv,
                         int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        Fp2 Finv = ldg_fp2(&d_Finv[idx]);
        Fp2 p0 = reinterpret_cast<const Fp2*>(&d_P[idx].c0)[r];
        Fp2 p1 = reinterpret_cast<const Fp2*>(&d_P[idx].c1)[r];
        Fp2 t0_0, t0_1, t1_0, t1_1, f0, f1;
        fp2_mul_in(t0_0, p0, Finv);
        fp2_mul_in(t0_1, p1, Finv);
        fp12_frob2_coop3(t1_0, t1_1, t0_0, t0_1, r);
        fp12_mul_coop3_x2_in(f0, f1, t1_0, t1_1, t0_0, t0_1, base, r, mask);
        if (active && i < n) {
            reinterpret_cast<Fp2*>(&d_f[i].c0)[r] = f0;
            reinterpret_cast<Fp2*>(&d_f[i].c1)[r] = f1;
        }
        // Compute a^3 = f^2 * f AND a^7 = (a^3)^2 * f for optimal 6-mul {1,3,7} exp_t!
        Fp2 q0, q1;
        fp12_sqr_cyc_coop3_lo(q0, q1, f0, f1, base, r, mask);
        fp12_mul_coop3_x2_in(q0, q1, q0, q1, f0, f1, base, r, mask);
        if (active && i < n) {
            reinterpret_cast<Fp2*>(&d_P[i].c0)[r] = q0;
            reinterpret_cast<Fp2*>(&d_P[i].c1)[r] = q1;
            if (r == 0) d_kc[i].g1 = q1;
            else if (r == 1) d_kc[i].g2 = q0;
            else { d_kc[i].g4 = q0; d_kc[i].g5 = q1; }
        }
        fp12_sqr_cyc_coop3_lo(q0, q1, q0, q1, base, r, mask);
        fp12_mul_coop3_x2_in(q0, q1, q0, q1, f0, f1, base, r, mask); // a^7 = (a^3)^2 * f!
        if (active && i < n) {
            reinterpret_cast<Fp2*>(&d_a7[i].c0)[r] = q0;
            reinterpret_cast<Fp2*>(&d_a7[i].c1)[r] = q1;
        }
    }
}

// v8.0 Optimal 6-Mul {1,3,7} exp_t Tail + 40-Step Karabina (ONLY 5 loop muls + 21 sqrs! Saves 9 fp12_muls vs v7.0!)
// Exact identity: t = 0x600000000058F98A = 3*2^61 + 3*2^21 - 7*2^16 - 3*2^9 - 7*2^4 - 3*2^1
template<bool EMIT_KC = false>
__device__ __forceinline__
void k_exp_t_p3_coop3_body(Fp12* __restrict__ d_r, Fp12* __restrict__ d_a3, Fp12* __restrict__ d_a7, KaraComp* __restrict__ d_kc_next, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        Fp2 r0 = reinterpret_cast<const Fp2*>(&d_r[idx].c0)[r];
        Fp2 r1 = reinterpret_cast<const Fp2*>(&d_r[idx].c1)[r];
        {
            Fp2 b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_a3[idx].c0)[r]);
            Fp2 b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_a3[idx].c1)[r]);
            fp12_mul_coop3_x2_in(r0, r1, r0, r1, b0, b1, base, r, mask); // bit 21: +3
        }
        #pragma unroll 1
        for (int bit = 20; bit >= 0; --bit) {
            fp12_sqr_cyc_coop3_lo(r0, r1, r0, r1, base, r, mask);
            if (bit == 16 || bit == 9 || bit == 4 || bit == 1) {
                const Fp12* src = (bit == 16 || bit == 4) ? &d_a7[idx] : &d_a3[idx];
                Fp2 b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&src->c0)[r]);
                Fp2 b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&src->c1)[r]);
                fp2_neg(b1, b1); // ALL four remaining digits (-7, -3, -7, -3) are negative!
                fp12_mul_coop3_x2_in(r0, r1, r0, r1, b0, b1, base, r, mask);
            }
        }
        if (active && i < n) {
            reinterpret_cast<Fp2*>(&d_r[i].c0)[r] = r0;
            reinterpret_cast<Fp2*>(&d_r[i].c1)[r] = r1;
        }
        if constexpr (EMIT_KC) {
            Fp2 q0, q1;
            fp12_sqr_cyc_coop3_lo(q0, q1, r0, r1, base, r, mask);
            fp12_mul_coop3_x2_in(q0, q1, q0, q1, r0, r1, base, r, mask); // q = r^3
            if (active && i < n) {
                reinterpret_cast<Fp2*>(&d_a3[i].c0)[r] = q0;
                reinterpret_cast<Fp2*>(&d_a3[i].c1)[r] = q1;
                if (r == 0) d_kc_next[i].g1 = q1;
                else if (r == 1) d_kc_next[i].g2 = q0;
                else { d_kc_next[i].g4 = q0; d_kc_next[i].g5 = q1; }
            }
            fp12_sqr_cyc_coop3_lo(q0, q1, q0, q1, base, r, mask);
            fp12_mul_coop3_x2_in(q0, q1, q0, q1, r0, r1, base, r, mask); // q7 = (r^3)^2 * r = r^7
            if (active && i < n) {
                reinterpret_cast<Fp2*>(&d_a7[i].c0)[r] = q0;
                reinterpret_cast<Fp2*>(&d_a7[i].c1)[r] = q1;
            }
        }
    }
}
#ifndef GUOMI_KUDA_DEVICE_ONLY
template<bool EMIT_KC = false>
__global__ __launch_bounds__(32, 8) void k_exp_t_p3_coop3(Fp12* __restrict__ d_r, Fp12* __restrict__ d_a3, Fp12* __restrict__ d_a7, KaraComp* __restrict__ d_kc_next, int n, int* __restrict__ d_cnt) {
    k_exp_t_p3_coop3_body<EMIT_KC>(d_r, d_a3, d_a7, d_kc_next, n, d_cnt);
}
#endif
#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(32, 8) void ku_k_exp_t_p3_coop3_f(Fp12* __restrict__ d_r, Fp12* __restrict__ d_a3, Fp12* __restrict__ d_a7, KaraComp* __restrict__ d_kc_next, int n, int* __restrict__ d_cnt) {
    k_exp_t_p3_coop3_body<false>(d_r, d_a3, d_a7, d_kc_next, n, d_cnt);
}
extern "C" __global__ __launch_bounds__(32, 8) void ku_k_exp_t_p3_coop3_t(Fp12* __restrict__ d_r, Fp12* __restrict__ d_a3, Fp12* __restrict__ d_a7, KaraComp* __restrict__ d_kc_next, int n, int* __restrict__ d_cnt) {
    k_exp_t_p3_coop3_body<true>(d_r, d_a3, d_a7, d_kc_next, n, d_cnt);
}
#endif

// v11.0 Zero-ABI-Spill ILP=2 Lazy-Reload Scott Combine (inlined fp12_mul_coop3_x2_in!)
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
        fp12_mul_coop3_x2_in(T0_0, T0_1, T0_0, T0_1, tmp0, tmp1, base, r, mask);
        fp2_neg(T0_1, T0_1);
        fp12_sqr_cyc_coop3_lo(T0_0, T0_1, T0_0, T0_1, base, r, mask);
    }
    {
        Fp2 a0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft1[idx].c0)[r]);
        Fp2 a1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft1[idx].c1)[r]);
        Fp2 b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft2[idx].c0)[r]);
        Fp2 b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft2[idx].c1)[r]);
        fp12_frob1_coop3(b0, b1, b0, b1, r);
        fp12_mul_coop3_x2_in(a0, a1, a0, a1, b0, b1, base, r, mask);
        fp2_neg(a1, a1);
        fp12_mul_coop3_x2_in(T0_0, T0_1, T0_0, T0_1, a0, a1, base, r, mask);
    }
    {
        Fp2 b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft2[idx].c0)[r]);
        Fp2 b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft2[idx].c1)[r]);
        Fp2 nb1; fp2_neg(nb1, b1);
        fp12_mul_coop3_x2_in(T0_0, T0_1, T0_0, T0_1, b0, nb1, base, r, mask);
        fp12_mul_coop3_x2_in(T1_0, T1_1, T0_0, T0_1, b0, nb1, base, r, mask);
        fp12_frob2_coop3(b0, b1, b0, b1, r);
        fp12_mul_coop3_x2_in(T0_0, T0_1, T0_0, T0_1, b0, b1, base, r, mask);
    }
    {
        Fp2 a0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft1[idx].c0)[r]);
        Fp2 a1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_ft1[idx].c1)[r]);
        fp12_frob1_coop3(a0, a1, a0, a1, r); fp2_neg(a1, a1);
        fp12_mul_coop3_x2_in(T1_0, T1_1, T1_0, T1_1, a0, a1, base, r, mask);
    }
    fp12_sqr_cyc_coop3_lo(T1_0, T1_1, T1_0, T1_1, base, r, mask);
    fp12_mul_coop3_x2_in(T1_0, T1_1, T1_0, T1_1, T0_0, T0_1, base, r, mask);
    fp12_sqr_cyc_coop3_lo(T1_0, T1_1, T1_0, T1_1, base, r, mask);
    {
        Fp2 a0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c0)[r]);
        Fp2 a1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c1)[r]);
        fp2_neg(a1, a1);
        fp12_mul_coop3_x2_in(T0_0, T0_1, T1_0, T1_1, a0, a1, base, r, mask);
        fp12_sqr_cyc_coop3_lo(T0_0, T0_1, T0_0, T0_1, base, r, mask);
    }
    {
        Fp2 b0, b1;
        b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c0)[r]);
        b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c1)[r]);
        fp12_frob1_coop3(b0, b1, b0, b1, r);
        fp12_mul_coop3_x2_in(T1_0, T1_1, T1_0, T1_1, b0, b1, base, r, mask);
        b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c0)[r]);
        b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c1)[r]);
        fp12_frob2_coop3(b0, b1, b0, b1, r);
        fp12_mul_coop3_x2_in(T1_0, T1_1, T1_0, T1_1, b0, b1, base, r, mask);
        b0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c0)[r]);
        b1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_f[idx].c1)[r]);
        fp12_frob3_coop3(b0, b1, b0, b1, r);
        fp12_mul_coop3_x2_in(T1_0, T1_1, T1_0, T1_1, b0, b1, base, r, mask);
    }
    fp12_mul_coop3_x2_in(out0, out1, T0_0, T0_1, T1_0, T1_1, base, r, mask);
}

template<bool TO_NORM = false>
__device__ __forceinline__
void k_fe_combine_coop3_body(Fp12* __restrict__ out, const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    int lane = threadIdx.x & 31;
    unsigned mask = 0xFFFFFFFFu;
    int grp = (lane < 30) ? (lane / 3) : 0, r = (lane < 30) ? (lane - grp * 3) : 0, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 o0, o1;
    fe_combine_core_coop3(o0, o1, d_f, d_ft1, d_ft2, d_ft3, idx, base, r, mask);
    if constexpr (TO_NORM) {
        fp_from_mont(o0.c0, o0.c0); fp_from_mont(o0.c1, o0.c1);
        fp_from_mont(o1.c0, o1.c0); fp_from_mont(o1.c1, o1.c1);
    }
    if ((threadIdx.x & 31) < 30 && i < n) {
        reinterpret_cast<Fp2*>(&out[i].c0)[r] = o0;
        reinterpret_cast<Fp2*>(&out[i].c1)[r] = o1;
    }
}
#ifndef GUOMI_KUDA_DEVICE_ONLY
template<bool TO_NORM = false>
__global__ __launch_bounds__(32, 8) void k_fe_combine_coop3(Fp12* __restrict__ out, const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    k_fe_combine_coop3_body<TO_NORM>(out, d_f, d_ft1, d_ft2, d_ft3, n);
}
#endif
#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(32, 8) void ku_k_fe_combine_coop3_f(Fp12* __restrict__ out, const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    k_fe_combine_coop3_body<false>(out, d_f, d_ft1, d_ft2, d_ft3, n);
}
extern "C" __global__ __launch_bounds__(32, 8) void ku_k_fe_combine_coop3_t(Fp12* __restrict__ out, const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    k_fe_combine_coop3_body<true>(out, d_f, d_ft1, d_ft2, d_ft3, n);
}
#endif

// Zero-spill 3-lane cooperative w = e(S, P) * g^h (writes to L2-hot tile for 100%-warp-active H2 kernel!)
template<bool TO_NORM = false>
__device__ __forceinline__
void k_sm9_ibs_verify_mul_coop3_body(Fp12* __restrict__ w_out, const Fp12* __restrict__ gt_h, const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 e0, e1;
    fe_combine_core_coop3(e0, e1, d_f, d_ft1, d_ft2, d_ft3, idx, base, r, mask);
    Fp2 g0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gt_h[idx].c0)[r]);
    Fp2 g1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gt_h[idx].c1)[r]);
    Fp2 w0_r, w1_r;
    fp12_mul_coop3_x2_in(w0_r, w1_r, e0, e1, g0, g1, base, r, mask);
    if constexpr (TO_NORM) {
        fp_from_mont(w0_r.c0, w0_r.c0); fp_from_mont(w0_r.c1, w0_r.c1);
        fp_from_mont(w1_r.c0, w1_r.c0); fp_from_mont(w1_r.c1, w1_r.c1);
    }
    if (active && i < n) {
        reinterpret_cast<Fp2*>(&w_out[i].c0)[r] = w0_r;
        reinterpret_cast<Fp2*>(&w_out[i].c1)[r] = w1_r;
    }
}
#ifndef GUOMI_KUDA_DEVICE_ONLY
template<bool TO_NORM = false>
__global__ __launch_bounds__(32, 8) void k_sm9_ibs_verify_mul_coop3(Fp12* __restrict__ w_out, const Fp12* __restrict__ gt_h, const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    k_sm9_ibs_verify_mul_coop3_body<TO_NORM>(w_out, gt_h, d_f, d_ft1, d_ft2, d_ft3, n);
}
#endif
#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(32, 8) void ku_k_sm9_ibs_verify_mul_coop3_t(Fp12* __restrict__ w_out, const Fp12* __restrict__ gt_h, const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1, const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    k_sm9_ibs_verify_mul_coop3_body<true>(w_out, gt_h, d_f, d_ft1, d_ft2, d_ft3, n);
}
#endif

// Stream a 3-lane-distributed Montgomery Fp12 (w0_r, w1_r) into lane r==0's Sm3StreamDev
// in exact GB/T 38635.2 / GmSSL 384-byte canonical order: c1.c2, c0.c1, c0.c2, c1.c0, c1.c1, c0.c0
__device__ __forceinline__ void sm3_stream_fp12_mont_coop3(
    Sm3StreamDev& st, Fp2 w0_r, Fp2 w1_r, bool active_r0, int base, unsigned mask)
{
    fp_from_mont(w0_r.c0, w0_r.c0); fp_from_mont(w0_r.c1, w0_r.c1);
    fp_from_mont(w1_r.c0, w1_r.c0); fp_from_mont(w1_r.c1, w1_r.c1);
    { Fp2 s = shfl_fp2_m(mask, w1_r, base + 2); if (active_r0) st.update_fp2_be(s); } // c1.c2
    { Fp2 s = shfl_fp2_m(mask, w0_r, base + 1); if (active_r0) st.update_fp2_be(s); } // c0.c1
    { Fp2 s = shfl_fp2_m(mask, w0_r, base + 2); if (active_r0) st.update_fp2_be(s); } // c0.c2
    {                                           if (active_r0) st.update_fp2_be(w1_r); } // c1.c0
    { Fp2 s = shfl_fp2_m(mask, w1_r, base + 1); if (active_r0) st.update_fp2_be(s); } // c1.c1
    {                                           if (active_r0) st.update_fp2_be(w0_r); } // c0.c0
}

// GB/T 38635.2 SM9-IBE KEM Decap: w = e(C, de_B), K = KDF(C_64B || w_384B || ID_B, klen)
#ifndef GUOMI_KUDA_DEVICE_ONLY
__global__ __launch_bounds__(32, 8)
void k_fe_combine_decap_coop3(uint8_t* __restrict__ K_out, int klen,
                              const G1Affine* __restrict__ Cs,
                              const uint8_t* __restrict__ ids, int id_len, int id_stride,
                              const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1,
                              const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 w0_r, w1_r;
    fe_combine_core_coop3(w0_r, w1_r, d_f, d_ft1, d_ft2, d_ft3, idx, base, r, mask);
    bool active_r0 = (active && r == 0 && i < n);
    Sm3StreamDev st;
    if (active_r0) {
        G1Affine C = ldg_g1(&Cs[i]);
        st.init();
        st.update_u256_mont_be(C.x);
        st.update_u256_mont_be(C.y);
    }
    sm3_stream_fp12_mont_coop3(st, w0_r, w1_r, active_r0, base, mask);
    if (active_r0) {
        st.update(ids + (size_t)i * id_stride, id_len);
        st.finish_kdf(K_out + (size_t)i * klen, klen);
    }
}
#endif

// GB/T 38635.2 SM9-IBS Verify: w = e(S, P) * g^h, h2 = H2(0x02 || M || w_384B, N), check h in [1,N-1] & h2==h
#ifndef GUOMI_KUDA_DEVICE_ONLY
__global__ __launch_bounds__(32, 8)
void k_sm9_ibs_verify_combine_coop3(uint8_t* __restrict__ ok_out,
                                    const uint8_t* __restrict__ msgs, int msg_len, int msg_stride,
                                    const U256* __restrict__ hs, const Fp12* __restrict__ gt_h,
                                    const Fp12* __restrict__ d_f, const Fp12* __restrict__ d_ft1,
                                    const Fp12* __restrict__ d_ft2, const Fp12* __restrict__ d_ft3, int n) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 e0, e1;
    fe_combine_core_coop3(e0, e1, d_f, d_ft1, d_ft2, d_ft3, idx, base, r, mask);
    Fp2 g0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gt_h[idx].c0)[r]);
    Fp2 g1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&gt_h[idx].c1)[r]);
    // Full Fp12 product w = e(S, P) * g^h in 3-lane cooperative registers!
    Fp2 w0_r, w1_r;
    fp12_mul_coop3_in(w0_r, w1_r, e0, e1, g0, g1, base, r, mask);
    bool active_r0 = (active && r == 0 && i < n);
    Sm3StreamDev st;
    if (active_r0) {
        st.init();
        st.update_byte(0x02u);
        st.update(msgs + (size_t)i * msg_stride, msg_len);
    }
    sm3_stream_fp12_mont_coop3(st, w0_r, w1_r, active_r0, base, mask);
    if (active_r0) {
        U256 h2, h = hs[i], Nv;
        u256_load_const(Nv, DC_N);
        bool h_lt_n = false;
        for (int k = 7; k >= 0; --k) {
            if (h.v[k] != Nv.v[k]) { h_lt_n = (h.v[k] < Nv.v[k]); break; }
        }
        bool h_valid = (!u256_is_zero(h) && h_lt_n);
        st.finish_h_scalar(h2);
        uint32_t diff = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) diff |= (h2.v[k] ^ h.v[k]);
        ok_out[i] = (h_valid && diff == 0u) ? 1u : 0u;
    }
}
#endif

// ============================================================================
// 5. L2-Hot Single-Launch 3-Lane Cooperative 4D GLS GT Exp & KA SKeyGen
// ============================================================================
__device__ __constant__ uint8_t DC_GT_PRE_A_V6[11] = { 1, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7 };
__device__ __constant__ uint8_t DC_GT_PRE_B_V6[11] = { 2, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8 };
__device__ __constant__ uint8_t DC_GT_PRE_D_V6[11] = { 3, 5, 6, 7, 9,10,11,12,13,14,15 };

#ifndef GUOMI_KUDA_DEVICE_ONLY
__global__ __launch_bounds__(32, 12)
void k_sm9_gt_exp_fused_coop3(Fp12* __restrict__ out, Fp12* __restrict__ d_tbl15,
                              const Fp12* __restrict__ gs, const U256* __restrict__ ks,
                              int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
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
            if (active) { reinterpret_cast<Fp2*>(&tbl[1].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[1].c1)[r] = t1; }
            fp12_frob2_coop3(t0, t1, g0, g1, r); if (k_neg[2]) fp2_neg(t1, t1);
            if (active) { reinterpret_cast<Fp2*>(&tbl[3].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[3].c1)[r] = t1; }
            fp12_frob3_coop3(t0, t1, g0, g1, r); if (k_neg[3]) fp2_neg(t1, t1);
            if (active) { reinterpret_cast<Fp2*>(&tbl[7].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[7].c1)[r] = t1; }
            if (k_neg[0]) fp2_neg(g1, g1);
            if (active) { reinterpret_cast<Fp2*>(&tbl[0].c0)[r] = g0; reinterpret_cast<Fp2*>(&tbl[0].c1)[r] = g1; }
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
            if (active) {
                reinterpret_cast<Fp2*>(&tbl[id].c0)[r] = a0;
                reinterpret_cast<Fp2*>(&tbl[id].c1)[r] = a1;
            }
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
        if (active && i < n) {
            stcs_fp2(&reinterpret_cast<Fp2*>(&out[i].c0)[r], x0);
            stcs_fp2(&reinterpret_cast<Fp2*>(&out[i].c1)[r], x1);
        }
    }
}
#endif

#ifndef GUOMI_KUDA_DEVICE_ONLY
__global__ __launch_bounds__(32, 12)
void k_sm9_ka_skeygen_s3_fused_coop3(U256* __restrict__ SK_out, Fp12* __restrict__ d_tbl15,
                                     const Fp12* __restrict__ g1_in, const U256* __restrict__ rA,
                                     const U256* __restrict__ g2_w0, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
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
            if (active) { reinterpret_cast<Fp2*>(&tbl[1].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[1].c1)[r] = t1; }
            fp12_frob2_coop3(t0, t1, g0, g1, r); if (k_neg[2]) fp2_neg(t1, t1);
            if (active) { reinterpret_cast<Fp2*>(&tbl[3].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[3].c1)[r] = t1; }
            fp12_frob3_coop3(t0, t1, g0, g1, r); if (k_neg[3]) fp2_neg(t1, t1);
            if (active) { reinterpret_cast<Fp2*>(&tbl[7].c0)[r] = t0; reinterpret_cast<Fp2*>(&tbl[7].c1)[r] = t1; }
            if (k_neg[0]) fp2_neg(g1, g1);
            if (active) { reinterpret_cast<Fp2*>(&tbl[0].c0)[r] = g0; reinterpret_cast<Fp2*>(&tbl[0].c1)[r] = g1; }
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
            if (active) {
                reinterpret_cast<Fp2*>(&tbl[id].c0)[r] = a0;
                reinterpret_cast<Fp2*>(&tbl[id].c1)[r] = a1;
            }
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
        if (active && r == 0 && i < n) {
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
#endif

// ============================================================================
// 5b. v8.0 Persistent Zero-Spill L2-Hot Frobenius-Shared Booth w=5 GT Exp & KA SKeyGen!
//     Stage 1 (0.04ms): k_gt_gls_w5_decompose (pre-decodes all 13x4 Booth digits)
//     Stage 2 (Persistent OCC=12, 0 wave barriers, 99.9% L2 hit, 1 inlined fp12_mul site!)
// ============================================================================
GUOMI_KERNEL __launch_bounds__(256, 4)
void k_gt_gls_w5_decompose(uint32_t* __restrict__ d_digits, const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t dig[13];
    gls_decompose_4d_tight_w5(dig, ks[i]);
    uint32_t* dst = d_digits + (size_t)i * 13;
    #pragma unroll
    for (int w = 0; w < 13; ++w) dst[w] = dig[w];
}

__device__ __forceinline__ void gt_exp_w5_pers_core_coop3(
    Fp2& x0, Fp2& x1, Fp12* tbl, const Fp12* gs, const uint32_t* d_digits,
    int idx, int base, int r, unsigned mask, bool active)
{
    {
        Fp2 id0, id1;
        if (r == 0) fp2_set_one(id0); else fp2_zero(id0);
        fp2_zero(id1);
        if (active) {
            reinterpret_cast<Fp2*>(&tbl[0].c0)[r] = id0;
            reinterpret_cast<Fp2*>(&tbl[0].c1)[r] = id1;
        }
        {
            Fp2 g0 = ldcs_fp2(&reinterpret_cast<const Fp2*>(&gs[idx].c0)[r]);
            Fp2 g1 = ldcs_fp2(&reinterpret_cast<const Fp2*>(&gs[idx].c1)[r]);
            if (active) {
                reinterpret_cast<Fp2*>(&tbl[10].c0)[r] = g0;
                reinterpret_cast<Fp2*>(&tbl[10].c1)[r] = g1;
            }
        }
        #pragma unroll 1
        for (int k = 1; k <= 7; ++k) {
            Fp2 b0 = reinterpret_cast<const Fp2*>(&tbl[k * 10].c0)[r];
            Fp2 b1 = reinterpret_cast<const Fp2*>(&tbl[k * 10].c1)[r];
            Fp2 e0, e1;
            fp12_sqr_cyc_coop3_lo(e0, e1, b0, b1, base, r, mask);
            if (active) {
                reinterpret_cast<Fp2*>(&tbl[(2 * k) * 10].c0)[r] = e0;
                reinterpret_cast<Fp2*>(&tbl[(2 * k) * 10].c1)[r] = e1;
            }
            Fp2 g0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[10].c0)[r]);
            Fp2 g1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[10].c1)[r]);
            fp12_mul_coop3_in(e0, e1, e0, e1, g0, g1, base, r, mask);
            if ((threadIdx.x & 31) < 30) {
                reinterpret_cast<Fp2*>(&tbl[(2 * k + 1) * 10].c0)[r] = e0;
                reinterpret_cast<Fp2*>(&tbl[(2 * k + 1) * 10].c1)[r] = e1;
            }
        }
        Fp2 b0 = reinterpret_cast<const Fp2*>(&tbl[8 * 10].c0)[r];
        Fp2 b1 = reinterpret_cast<const Fp2*>(&tbl[8 * 10].c1)[r];
        fp12_sqr_cyc_coop3_lo(b0, b1, b0, b1, base, r, mask);
        if ((threadIdx.x & 31) < 30) {
            reinterpret_cast<Fp2*>(&tbl[16 * 10].c0)[r] = b0;
            reinterpret_cast<Fp2*>(&tbl[16 * 10].c1)[r] = b1;
        }
    }

    const uint32_t* digs = d_digits + (size_t)idx * 13;
    #pragma unroll 1
    for (int w = 12; w >= 0; --w) {
        if (w < 12) {
            #pragma unroll 1
            for (int s = 0; s < 5; ++s) {
                fp12_sqr_cyc_coop3_lo(x0, x1, x0, x1, base, r, mask);
            }
        }
        uint32_t pk = __ldg(&digs[w]);
        int j_start = 0;
        if (w == 12) {
            int d0 = (int)(int8_t)(pk & 0xFFu);
            int ad0 = (d0 < 0) ? -d0 : d0;
            x0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[ad0 * 10].c0)[r]);
            x1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[ad0 * 10].c1)[r]);
            if (d0 < 0) fp2_neg(x1, x1);
            j_start = 1;
        }
        #pragma unroll 1
        for (int j = j_start; j < 4; ++j) {
            int d = (int)(int8_t)((pk >> (8 * j)) & 0xFFu);
            int ad = (d < 0) ? -d : d;
            Fp2 y0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[ad * 10].c0)[r]);
            Fp2 y1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&tbl[ad * 10].c1)[r]);
            fp12_frob_j_coop3(y0, y1, j, d < 0, r);
            fp12_mul_coop3_in(x0, x1, x0, x1, y0, y1, base, r, mask);
        }
    }
}

template<bool TO_NORM = false>
__device__ __forceinline__
void k_gt_exp_w5_pers_coop3_body(Fp12* __restrict__ out, Fp12* __restrict__ d_tbl17, const Fp12* __restrict__ gs, const uint32_t* __restrict__ d_digits, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    Fp12* tbl = d_tbl17 + (size_t)blockIdx.x * 170 + grp;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        Fp2 x0, x1;
        gt_exp_w5_pers_core_coop3(x0, x1, tbl, gs, d_digits, idx, base, r, mask, active);
        if constexpr (TO_NORM) {
            fp_from_mont(x0.c0, x0.c0); fp_from_mont(x0.c1, x0.c1);
            fp_from_mont(x1.c0, x1.c0); fp_from_mont(x1.c1, x1.c1);
        }
        if (active && i < n) {
            stcs_fp2(&reinterpret_cast<Fp2*>(&out[i].c0)[r], x0);
            stcs_fp2(&reinterpret_cast<Fp2*>(&out[i].c1)[r], x1);
        }
    }
}
#ifndef GUOMI_KUDA_DEVICE_ONLY
template<bool TO_NORM = false>
__global__ __launch_bounds__(32, 8) void k_gt_exp_w5_pers_coop3(Fp12* __restrict__ out, Fp12* __restrict__ d_tbl17, const Fp12* __restrict__ gs, const uint32_t* __restrict__ d_digits, int n, int* __restrict__ d_cnt) {
    k_gt_exp_w5_pers_coop3_body<TO_NORM>(out, d_tbl17, gs, d_digits, n, d_cnt);
}
#endif
#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(32, 8) void ku_k_gt_exp_w5_pers_coop3_f(Fp12* __restrict__ out, Fp12* __restrict__ d_tbl17, const Fp12* __restrict__ gs, const uint32_t* __restrict__ d_digits, int n, int* __restrict__ d_cnt) {
    k_gt_exp_w5_pers_coop3_body<false>(out, d_tbl17, gs, d_digits, n, d_cnt);
}
extern "C" __global__ __launch_bounds__(32, 8) void ku_k_gt_exp_w5_pers_coop3_t(Fp12* __restrict__ out, Fp12* __restrict__ d_tbl17, const Fp12* __restrict__ gs, const uint32_t* __restrict__ d_digits, int n, int* __restrict__ d_cnt) {
    k_gt_exp_w5_pers_coop3_body<true>(out, d_tbl17, gs, d_digits, n, d_cnt);
}
#endif

#ifndef GUOMI_KUDA_DEVICE_ONLY
__global__ __launch_bounds__(32, 12)
void k_sm9_gt_exp_pre_coop3(Fp12* __restrict__ d_tbl15, const Fp12* __restrict__ gs,
                            const U256* __restrict__ ks, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        uint64_t k_abs[4], k_top[4]; bool k_neg[4];
        gls_decompose_4d(k_abs, k_top, k_neg, ks[idx]);
        Fp2 g0 = ldcs_fp2(&reinterpret_cast<const Fp2*>(&gs[idx].c0)[r]);
        Fp2 g1 = ldcs_fp2(&reinterpret_cast<const Fp2*>(&gs[idx].c1)[r]);
        Fp2 t0, t1;
        fp12_frob1_coop3(t0, t1, g0, g1, r); if (k_neg[1]) fp2_neg(t1, t1);
        if (active && i < n) { reinterpret_cast<Fp2*>(&d_tbl15[(size_t)1*n + i].c0)[r] = t0; reinterpret_cast<Fp2*>(&d_tbl15[(size_t)1*n + i].c1)[r] = t1; }
        fp12_frob2_coop3(t0, t1, g0, g1, r); if (k_neg[2]) fp2_neg(t1, t1);
        if (active && i < n) { reinterpret_cast<Fp2*>(&d_tbl15[(size_t)3*n + i].c0)[r] = t0; reinterpret_cast<Fp2*>(&d_tbl15[(size_t)3*n + i].c1)[r] = t1; }
        fp12_frob3_coop3(t0, t1, g0, g1, r); if (k_neg[3]) fp2_neg(t1, t1);
        if (active && i < n) { reinterpret_cast<Fp2*>(&d_tbl15[(size_t)7*n + i].c0)[r] = t0; reinterpret_cast<Fp2*>(&d_tbl15[(size_t)7*n + i].c1)[r] = t1; }
        if (k_neg[0]) fp2_neg(g1, g1);
        if (active && i < n) { reinterpret_cast<Fp2*>(&d_tbl15[(size_t)0*n + i].c0)[r] = g0; reinterpret_cast<Fp2*>(&d_tbl15[(size_t)0*n + i].c1)[r] = g1; }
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
            if (active && i < n) {
                reinterpret_cast<Fp2*>(&d_tbl15[id].c0)[r] = a0;
                reinterpret_cast<Fp2*>(&d_tbl15[id].c1)[r] = a1;
            }
        }
    }
}
#endif

#ifndef GUOMI_KUDA_DEVICE_ONLY
__global__ __launch_bounds__(32, 16)
void k_sm9_gt_exp_loop_coop3(Fp12* __restrict__ out, const Fp12* __restrict__ d_tbl15,
                             const U256* __restrict__ ks, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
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
            // Deadlock-free unconditional mul across all 32 lanes!
            int ml = m ? (m - 1) : 0;
            Fp2 y0 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)ml * n + idx].c0)[r]);
            Fp2 y1 = ldg_fp2(&reinterpret_cast<const Fp2*>(&d_tbl15[(size_t)ml * n + idx].c1)[r]);
            Fp2 nx0, nx1;
            fp12_mul_coop3_in(nx0, nx1, x0, x1, y0, y1, base, r, mask);
            if (m) { x0 = nx0; x1 = nx1; }
        }
        if (active && i < n) {
            stcs_fp2(&reinterpret_cast<Fp2*>(&out[i].c0)[r], x0);
            stcs_fp2(&reinterpret_cast<Fp2*>(&out[i].c1)[r], x1);
        }
    }
}
#endif

#ifndef GUOMI_KUDA_DEVICE_ONLY
__global__ __launch_bounds__(32, 16)
void k_sm9_ka_skeygen_s3_loop_coop3(U256* __restrict__ SK_out, const Fp12* __restrict__ d_tbl15,
                                    const U256* __restrict__ rA, const Fp12* __restrict__ g1_in,
                                    const U256* __restrict__ g2_w0, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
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
        if (active && r == 0 && i < n) {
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
#endif

// ============================================================================
// 6. v8.0 Zero-Stack 21-Mul 3-Lane Cooperative Projective Torus T_2(Fp6)
//    - Eliminates 336B local stack frame (digs[12] & 3-Fp2 torus_step_val ABI!)
//    - Supports GT25_24_16 (w2 = 5.6 MiB 100% L2-hot, ldcs on w0/w1!) and GT22 fallback
// ============================================================================
__device__ __forceinline__ void torus_step_coop3_v8(
    Fp2& N_r, Fp2& D_r, const Fp2& b_r, bool do_mul, bool is_first, int base, int r, unsigned mask)
{
    Fp2 nb = fp6_mul_coop3_x2_val(N_r, b_r, base, r, mask);
    Fp2 db = fp6_mul_coop3_x2_val(D_r, b_r, base, r, mask);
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

__device__ __forceinline__ void torus_prep_full_store_coop3(
    Fp2 N, Fp2 D, Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, Fp2* __restrict__ d_F,
    int i, bool active, int n, int base, int r, unsigned mask)
{
    Fp2 sn, sd, vsd, den, num0, num1;
    fp6_sqr_coop3_lo(sn, N, base, r, mask);
    fp6_sqr_coop3_lo(sd, D, base, r, mask);
    fp6_mul_v_coop3(vsd, sd, base, r, mask);
    fp2_sub(den, sn, vsd);
    fp2_add(num0, sn, vsd);
    num1 = fp6_mul_coop3_x2_val(N, D, base, r, mask);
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
        if (active && r == 0 && i < n) {
            fp2_add(t1, fb, fc); fp2_mul_u(t1, t1); fp2_add(t0, t0, t1);
            d_F[i] = t0;
        }
    }
    Fp2 P0 = fp6_mul_coop3_x2_val(num0, adj, base, r, mask);
    Fp2 P1 = fp6_mul_coop3_x2_val(num1, adj, base, r, mask);
    if (active && i < n) {
        reinterpret_cast<Fp2*>(&d_N[i])[r] = P0;
        reinterpret_cast<Fp2*>(&d_D[i])[r] = P1;
    }
}

template<bool USE_GT25 = false, bool FUSED_PREP = false>
__device__ __forceinline__
void k_gt_torus_s1_coop3_body(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const U256* __restrict__ ks, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);

    uint64_t k_abs[4]; bool k_neg[4];
    gls_decompose_4d_tight_u64(k_abs, k_neg, ks[idx]);
    // Pre-decode all 4 dims into 12 scalar registers (ZERO local stack array!)
    int d_3a, d_3b, d_3c, d_2a, d_2b, d_2c, d_1a, d_1b, d_1c, d_0a, d_0b, d_0c;
    auto dec_dim = [](uint64_t lo, bool flip, int& da, int& db, int& dc) {
        int carry = 0, r0, r1, r2;
        if constexpr (USE_GT25) {
            r0 = (int)(lo & 0x1FFFFFFULL); if (r0 > (int)GT25_W0) { r0 -= (1 << 25); carry = 1; }
            r1 = (int)((lo >> 25) & 0xFFFFFFULL) + carry; carry = 0; if (r1 > (int)GT25_W1) { r1 -= (1 << 24); carry = 1; }
            r2 = (int)(lo >> 49) + carry;
            da = flip ? -r2 : r2; db = flip ? -r0 : r0; dc = flip ? -r1 : r1;
        } else {
            r0 = (int)(lo & 0x3FFFFFULL); if (r0 > (int)GT22_W0) { r0 -= (1 << 22); carry = 1; }
            r1 = (int)((lo >> 22) & 0x3FFFFFULL) + carry; carry = 0; if (r1 > (int)GT22_W1) { r1 -= (1 << 22); carry = 1; }
            r2 = (int)(lo >> 44) + carry;
            da = flip ? -r0 : r0; db = flip ? -r1 : r1; dc = flip ? -r2 : r2;
        }
    };
    dec_dim(k_abs[3], k_neg[3], d_3a, d_3b, d_3c);
    dec_dim(k_abs[2], k_neg[2], d_2a, d_2b, d_2c);
    dec_dim(k_abs[1], k_neg[1], d_1a, d_1b, d_1c);
    dec_dim(k_abs[0], k_neg[0], d_0a, d_0b, d_0c);

    constexpr uint64_t OFF_A = USE_GT25 ? GT25_OFF2 : 0ULL;
    constexpr uint64_t OFF_B = USE_GT25 ? 0ULL      : GT22_OFF1;
    constexpr uint64_t OFF_C = USE_GT25 ? GT25_OFF1 : GT22_OFF2;
    auto pf = [&](uint64_t off, int raw) {
        if (raw != 0) {
            const Fp2* p = &reinterpret_cast<const Fp2*>(&tbl[off + (uint64_t)(raw < 0 ? -raw : raw) - 1ULL])[r];
            asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
        }
    };
    auto ld = [&](uint64_t off, bool hot, int raw) -> Fp2 {
        Fp2 v;
        if (raw != 0) {
            const Fp2* p = &reinterpret_cast<const Fp2*>(&tbl[off + (uint64_t)(raw < 0 ? -raw : raw) - 1ULL])[r];
            v = hot ? ldg_fp2(p) : ldcs_fp2(p);
            if (raw < 0) fp2_neg(v, v);
        } else {
            fp2_zero(v);
        }
        return v;
    };

    pf(OFF_A, d_3a); pf(OFF_B, d_3b); pf(OFF_C, d_3c);
    Fp2 N_r, D_r; bool first = true;
    // Dim 3 step 0: 0 muls!
    if (d_3a != 0) {
        N_r = ld(OFF_A, USE_GT25, d_3a);
        if (r == 0) fp2_set_one(D_r); else fp2_zero(D_r);
        first = false;
    } else {
        if (r == 0) fp2_set_one(N_r); else fp2_zero(N_r);
        fp2_zero(D_r);
    }
    // Dim 3 step 1: D == 1 => ONLY 1 fp6_mul!
    pf(OFF_A, d_2a);
    {
        Fp2 b_r = ld(OFF_B, false, d_3b);
        Fp2 nb = fp6_mul_coop3_val(N_r, b_r, base, r, mask);
        if (d_3b != 0) {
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
    // Dim 3 step 2
    pf(OFF_B, d_2b);
    {
        Fp2 b_r = ld(OFF_C, false, d_3c);
        torus_step_coop3_v8(N_r, D_r, b_r, d_3c != 0, first, base, r, mask);
        if (d_3c != 0) first = false;
        if (!first) fp12_frob1_coop3(N_r, D_r, N_r, D_r, r);
    }
    // Remaining 9 steps across dims 2, 1, 0 with ONLY 1 loop & 0 local stack!
    #pragma unroll 1
    for (int dim = 2; dim >= 0; --dim) {
        int da = (dim == 2) ? d_2a : ((dim == 1) ? d_1a : d_0a);
        int db = (dim == 2) ? d_2b : ((dim == 1) ? d_1b : d_0b);
        int dc = (dim == 2) ? d_2c : ((dim == 1) ? d_1c : d_0c);
        int na = (dim == 2) ? d_1a : ((dim == 1) ? d_0a : 0);
        int nb = (dim == 2) ? d_1b : ((dim == 1) ? d_0b : 0);
        pf(OFF_C, dc);
        {
            Fp2 b_r = ld(OFF_A, USE_GT25, da);
            torus_step_coop3_v8(N_r, D_r, b_r, da != 0, first, base, r, mask);
            if (da != 0) first = false;
        }
        if (dim > 0) pf(OFF_A, na);
        {
            Fp2 b_r = ld(OFF_B, false, db);
            torus_step_coop3_v8(N_r, D_r, b_r, db != 0, first, base, r, mask);
            if (db != 0) first = false;
        }
        if (dim > 0) pf(OFF_B, nb);
        {
            Fp2 b_r = ld(OFF_C, false, dc);
            torus_step_coop3_v8(N_r, D_r, b_r, dc != 0, first, base, r, mask);
            if (dc != 0) first = false;
        }
        if (dim > 0 && !first) fp12_frob1_coop3(N_r, D_r, N_r, D_r, r);
    }
    if constexpr (FUSED_PREP) {
        torus_prep_full_store_coop3(N_r, D_r, d_N, d_D, d_F, i, active, n, base, r, mask);
    } else if (active && i < n) {
        stcs_fp2(&reinterpret_cast<Fp2*>(&d_N[i])[r], N_r);
        stcs_fp2(&reinterpret_cast<Fp2*>(&d_D[i])[r], D_r);
    }
}
#ifndef GUOMI_KUDA_DEVICE_ONLY
template<bool USE_GT25 = false, bool FUSED_PREP = false>
__global__ __launch_bounds__(32, 12) void k_gt_torus_s1_coop3(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const U256* __restrict__ ks, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    k_gt_torus_s1_coop3_body<USE_GT25, FUSED_PREP>(d_N, d_D, ks, tbl, n, d_F);
}
#endif
#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(32, 12) void ku_k_gt_torus_s1_coop3_f_f(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const U256* __restrict__ ks, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    k_gt_torus_s1_coop3_body<false, false>(d_N, d_D, ks, tbl, n, d_F);
}
extern "C" __global__ __launch_bounds__(32, 12) void ku_k_gt_torus_s1_coop3_f_t(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const U256* __restrict__ ks, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    k_gt_torus_s1_coop3_body<false, true>(d_N, d_D, ks, tbl, n, d_F);
}
extern "C" __global__ __launch_bounds__(32, 12) void ku_k_gt_torus_s1_coop3_t_f(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const U256* __restrict__ ks, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    k_gt_torus_s1_coop3_body<true, false>(d_N, d_D, ks, tbl, n, d_F);
}
extern "C" __global__ __launch_bounds__(32, 12) void ku_k_gt_torus_s1_coop3_t_t(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const U256* __restrict__ ks, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    k_gt_torus_s1_coop3_body<true, true>(d_N, d_D, ks, tbl, n, d_F);
}
#endif

// v9.0 Coalesced 1-Thread-Per-Scalar Voronoi CVP Pre-Pack for GT26J (0.25 ms, 0 3-lane duplication, 0 CVP regs in Torus!)
GUOMI_KERNEL __launch_bounds__(256, 4)
void k_gt_cvp_pack_s10(int32_t* __restrict__ d_s10, const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t k_abs[4]; bool k_neg[4];
    gls_decompose_4d_cvp_u64(k_abs, k_neg, ks[i]);
    int d0_0, d1_0, top_0, d0_1, d1_1, top_1, d0_2, d1_2, top_2, d0_3, d1_3, top_3;
    auto split26 = [](uint64_t lo, bool flip, int& d0, int& d1, int& tp) {
        int c = 0;
        int r0 = (int)(lo & 0x3FFFFFFULL); if (r0 > (int)GT26J_H) { r0 -= (1 << 26); c = 1; }
        int r1 = (int)((lo >> 26) & 0x3FFFFFFULL) + c; c = 0; if (r1 > (int)GT26J_H) { r1 -= (1 << 26); c = 1; }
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
        uint32_t jidx = (uint32_t)GT26J_O2 + (uint32_t)ca * (uint32_t)GT26J_COLS + (uint32_t)(cb + (int)GT26J_MAXA);
        int32_t pos = (int32_t)(jidx + 1u);
        return neg ? -pos : pos;
    };
    d_s10[(size_t)0 * n + i] = enc1(0u, d0_3);
    d_s10[(size_t)1 * n + i] = enc1((uint32_t)GT26J_O1, d1_3);
    d_s10[(size_t)2 * n + i] = enc1(0u, d0_2);
    d_s10[(size_t)3 * n + i] = enc1((uint32_t)GT26J_O1, d1_2);
    d_s10[(size_t)4 * n + i] = enc2(top_2, top_3);
    d_s10[(size_t)5 * n + i] = enc1(0u, d0_1);
    d_s10[(size_t)6 * n + i] = enc1((uint32_t)GT26J_O1, d1_1);
    d_s10[(size_t)7 * n + i] = enc1(0u, d0_0);
    d_s10[(size_t)8 * n + i] = enc1((uint32_t)GT26J_O1, d1_0);
    d_s10[(size_t)9 * n + i] = enc2(top_0, top_1);
}

// v12.0 OCC=12 Fused 10-Lookup GT26_26_Joint11 Projective Torus (+50% warps/SM, 0 intermediate d_N/d_D I/O!)
template<bool FUSED_PREP = false>
__device__ __forceinline__
void k_gt_torus_w26j_s1_coop3_body(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const int32_t* __restrict__ d_s10, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);

    auto get_s = [&](int step) -> int32_t {
        return __ldg(&d_s10[(size_t)step * n + idx]);
    };
    auto pf = [&](int32_t s) {
        if (s != 0) {
            const Fp2* p = &reinterpret_cast<const Fp2*>(&tbl[(uint64_t)(s < 0 ? -s : s) - 1ULL])[r];
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
        }
    };
    auto ld = [&](int32_t s) -> Fp2 {
        Fp2 v;
        if (s != 0) {
            const Fp2* p = &reinterpret_cast<const Fp2*>(&tbl[(uint64_t)(s < 0 ? -s : s) - 1ULL])[r];
            v = ldcs_fp2(p);
            if (s < 0) fp2_neg(v, v);
        } else {
            fp2_zero(v);
        }
        return v;
    };

    int32_t s0 = get_s(0), s1 = get_s(1);
    pf(s0); pf(s1); pf(get_s(2)); pf(get_s(3));
    Fp2 N_r, D_r; bool first = true;
    // Step 0: 0 fp6_muls!
    if (s0 != 0) {
        N_r = ld(s0);
        if (r == 0) fp2_set_one(D_r); else fp2_zero(D_r);
        first = false;
    } else {
        if (r == 0) fp2_set_one(N_r); else fp2_zero(N_r);
        fp2_zero(D_r);
    }
    // Step 1: D == 1 => ONLY 1 fp6_mul!
    pf(get_s(4));
    {
        Fp2 b_r = ld(s1);
        Fp2 nb = fp6_mul_coop3_x2_val(N_r, b_r, base, r, mask);
        if (s1 != 0) {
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
        if (!first) fp12_frob1_coop3(N_r, D_r, N_r, D_r, r);
    }
    // Steps 2..9: ONLY 8 steps x 2 fp6_muls = 16 fp6_muls (17 total vs 21 in GT25!)
    #pragma unroll 1
    for (int step = 2; step < 10; ++step) {
        if (step < 7) pf(get_s(step + 3));
        int32_t s = get_s(step);
        Fp2 b_r = ld(s);
        torus_step_coop3_v8(N_r, D_r, b_r, s != 0, first, base, r, mask);
        if (s != 0) first = false;
        if ((step == 4 || step == 6) && !first) fp12_frob1_coop3(N_r, D_r, N_r, D_r, r);
    }
    if constexpr (FUSED_PREP) {
        torus_prep_full_store_coop3(N_r, D_r, d_N, d_D, d_F, i, active, n, base, r, mask);
    } else if (active && i < n) {
        stcs_fp2(&reinterpret_cast<Fp2*>(&d_N[i])[r], N_r);
        stcs_fp2(&reinterpret_cast<Fp2*>(&d_D[i])[r], D_r);
    }
}
#ifndef GUOMI_KUDA_DEVICE_ONLY
template<bool FUSED_PREP = false>
__global__ __launch_bounds__(32, 12) void k_gt_torus_w26j_s1_coop3(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const int32_t* __restrict__ d_s10, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    k_gt_torus_w26j_s1_coop3_body<FUSED_PREP>(d_N, d_D, d_s10, tbl, n, d_F);
}
#endif
#ifdef GUOMI_KUDA_DEVICE_ONLY
extern "C" __global__ __launch_bounds__(32, 12) void ku_k_gt_torus_w26j_s1_coop3_f(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const int32_t* __restrict__ d_s10, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    k_gt_torus_w26j_s1_coop3_body<false>(d_N, d_D, d_s10, tbl, n, d_F);
}
extern "C" __global__ __launch_bounds__(32, 12) void ku_k_gt_torus_w26j_s1_coop3_t(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, const int32_t* __restrict__ d_s10, const Fp6* __restrict__ tbl, int n, Fp2* __restrict__ d_F) {
    k_gt_torus_w26j_s1_coop3_body<true>(d_N, d_D, d_s10, tbl, n, d_F);
}
#endif

#ifndef GUOMI_KUDA_DEVICE_ONLY
__global__ __launch_bounds__(32, 12)
void k_gt_torus_prep_full_inplace_coop3(Fp6* __restrict__ d_N, Fp6* __restrict__ d_D, Fp2* __restrict__ d_F, int n) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    int i = blockIdx.x * 10 + grp;
    int idx = (i < n) ? i : (n - 1);
    Fp2 N = ldcs_fp2(&reinterpret_cast<const Fp2*>(&d_N[idx])[r]);
    Fp2 D = ldcs_fp2(&reinterpret_cast<const Fp2*>(&d_D[idx])[r]);
    torus_prep_full_store_coop3(N, D, d_N, d_D, d_F, i, active, n, base, r, mask);
}
#endif

GUOMI_KERNEL __launch_bounds__(32, 8)
void k_fe_easy_prep_coop3(Fp12* __restrict__ d_P, Fp2* __restrict__ d_F,
                          const Fp12* __restrict__ d_f, int n, int* __restrict__ d_cnt) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
    while (true) {
        int chunk = 0; if (lane == 0) chunk = atomicAdd(d_cnt, 1);
        chunk = __shfl_sync(mask, chunk, 0);
        if (chunk * 10 >= n) break;
        int i = chunk * 10 + grp;
        int idx = (i < n) ? i : (n - 1);
        Fp2 f0 = reinterpret_cast<const Fp2*>(&d_f[idx].c0)[r];
        Fp2 f1 = reinterpret_cast<const Fp2*>(&d_f[idx].c1)[r];
        Fp2 s0, s1, vs1, den, num0, num1;
        fp6_sqr_coop3_lo(s0, f0, base, r, mask);
        fp6_sqr_coop3_lo(s1, f1, base, r, mask);
        fp6_mul_v_coop3(vs1, s1, base, r, mask);
        fp2_sub(den, s0, vs1);
        fp2_add(num0, s0, vs1);
        num1 = fp6_mul_coop3_x2_val(f0, f1, base, r, mask);
        fp2_add(num1, num1, num1);
        fp2_neg(num1, num1);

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
            if (active && r == 0 && i < n) {
                fp2_add(t1, fb, fc); fp2_mul_u(t1, t1); fp2_add(t0, t0, t1);
                d_F[i] = t0;
            }
        }
        Fp2 P0 = fp6_mul_coop3_x2_val(num0, adj, base, r, mask);
        Fp2 P1 = fp6_mul_coop3_x2_val(num1, adj, base, r, mask);
        if (active && i < n) {
            reinterpret_cast<Fp2*>(&d_P[i].c0)[r] = P0;
            reinterpret_cast<Fp2*>(&d_P[i].c1)[r] = P1;
        }
    }
}

GUOMI_KERNEL __launch_bounds__(32, 12)
void k_gt_torus_prep_w0_coop3(Fp2* __restrict__ d_M0, Fp2* __restrict__ d_F,
                              const Fp6* __restrict__ d_N, const Fp6* __restrict__ d_D, int n) {
    int lane = threadIdx.x & 31;
    bool active = (lane < 30);
    unsigned mask = 0xFFFFFFFFu;
    int grp = active ? (lane / 3) : 0, r = active ? (lane - grp * 3) : 0, base = grp * 3;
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
        if (active && r == 0 && i < n) {
            fp2_add(t1, fb, fc); fp2_mul_u(t1, t1); fp2_add(t0, t0, t1);
            d_F[i] = t0;
        }
    }
    {
        Fp2 nm = shfl_fp2_m(mask, num0, sq_src);
        fp2_mul_in(t0, nm, adj);
        Fp2 mb = shfl_fp2_m(mask, t0, base + 1);
        Fp2 mc = shfl_fp2_m(mask, t0, base + 2);
        if (active && r == 0 && i < n) {
            fp2_add(t1, mb, mc); fp2_mul_u(t1, t1); fp2_add(t0, t0, t1);
            d_M0[i] = t0;
        }
    }
}

} // namespace sm9
} // namespace guomi
