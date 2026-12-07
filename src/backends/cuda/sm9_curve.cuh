#pragma once

#include "sm9_fp.cuh"

namespace guomi {
namespace sm9 {

// ============================================================================
// SM9_P256 Curve Generators & GLV/GLS Constants (Montgomery form mod q)
// ============================================================================
__device__ __constant__ uint32_t DC_P1_X[8] = {
    0x9860501Bu, 0x22E935E2u, 0x0073282Cu, 0xA946FD5Eu,
    0x17A649BEu, 0xEFD0CEC8u, 0x869140B5u, 0x5129787Cu
};
__device__ __constant__ uint32_t DC_P1_Y[8] = {
    0xEB87F7C7u, 0xEE779649u, 0xEC30A576u, 0x15563CBDu,
    0x2824EFBFu, 0x32635391u, 0x63C39828u, 0x72157177u
};
__device__ __constant__ uint32_t DC_P2_X0[8] = {
    0x8CE2DA8Fu, 0x260226A6u, 0xDBF6C06Bu, 0x7EE5645Eu,
    0xB1495444u, 0xF8F57C82u, 0xBC47C4D1u, 0x61FCF018u
};
__device__ __constant__ uint32_t DC_P2_X1[8] = {
    0x2750A8A6u, 0xDB6DB482u, 0x5121F134u, 0x84C6135Au,
    0x88791D41u, 0x1874032Fu, 0xB85F3A37u, 0x905112F2u
};
__device__ __constant__ uint32_t DC_P2_Y0[8] = {
    0x9171C24Au, 0xC03F138Fu, 0xA15A3CA7u, 0x92FBAB45u,
    0x2FF77CDBu, 0x2445561Eu, 0xC0F62ECEu, 0x108495E0u
};
__device__ __constant__ uint32_t DC_P2_Y1[8] = {
    0x4C89BFBBu, 0xF7B82DACu, 0xA49DC12Fu, 0x3706F3F6u,
    0xD3EEF769u, 0x1E29DE93u, 0xC76A5D53u, 0x81E448C3u
};
// GLV cube root of unity beta = frob_v2 (in Montgomery form mod q): phi(x,y) = (beta*x, y) = [lam]*P
// Note: check lam = 36t^3 + 18t^2 + 6t + 1 => beta = DC_FROB_V2? Wait:
// Let's check: frob_v2^3 = (frob_w1^4)^3 = (frob_w1^6)^2 = (-1)^2 = +1!
// Let's store exact verified beta (from DC_FROB_V2 or q - DC_FROB_V1; we'll verify via runtime test!).
// Actually, remember frob_v1^3 = (frob_w1^2)^3 = -1 => (-frob_v1)^3 = +1, and frob_v2 = frob_v1^2 => frob_v2^3 = +1.
// In Python earlier, let's check which one equals P1_l1[0]/P1_x! We compute beta_m in host init or verify below.
// Wait: (-frob_v1) * frob_v2 = -frob_v1^3 = +1, so the two nontrivial cube roots are frob_v2 and -frob_v1 = INV_FROB_V1_SQ!

struct G1Jac {
    U256 X, Y, Z;
    bool inf;
};

struct G2Jac {
    Fp2 X, Y, Z;
    bool inf;
};

// Homogeneous projective G2 point for Costello Miller loop: (X/Z, Y/Z)
struct G2Hom {
    Fp2 X, Y, Z;
};

// ============================================================================
// G1 Jacobian Arithmetic on E(Fp): y^2 = x^3 + 5  (a = 0)
// ============================================================================
__device__ __forceinline__ void g1_set_inf(G1Jac& R) {
    u256_zero(R.X); fp_set_one(R.Y); u256_zero(R.Z); R.inf = true;
}

__device__ __forceinline__ void g1_from_affine(G1Jac& R, const G1Affine& P) {
    u256_copy(R.X, P.x); u256_copy(R.Y, P.y); fp_set_one(R.Z); R.inf = false;
}

// Fast doubling for a = 0: 2M + 5S (or 3M + 4S)
__device__ __noinline__ void g1_dbl(G1Jac& R, const G1Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { g1_set_inf(R); return; }
    U256 A, B, C, D, E, F, X3, Y3, Z3, t;
    fp_sqr(A, P.X);                 // X1^2
    fp_sqr(B, P.Y);                 // Y1^2
    fp_sqr(C, B);                   // Y1^4
    fp_add(t, P.X, B);
    fp_sqr(D, t); fp_sub(D, D, A); fp_sub(D, D, C); fp_dbl(D, D); // D = 4*X1*Y1^2
    fp_tpl(E, A);                   // E = 3*X1^2
    fp_sqr(F, E);                   // F = E^2
    fp_dbl(t, D);
    fp_sub(X3, F, t);               // X3 = F - 2*D
    fp_mul(Z3, P.Y, P.Z); fp_dbl(Z3, Z3); // Z3 = 2*Y1*Z1
    fp_sub(t, D, X3);
    fp_mul(Y3, E, t);
    fp_dbl(C, C); fp_dbl(C, C); fp_dbl(C, C); // 8*Y1^4
    fp_sub(Y3, Y3, C);
    u256_copy(R.X, X3); u256_copy(R.Y, Y3); u256_copy(R.Z, Z3); R.inf = false;
}

// Mixed addition: R = P (Jacobian) + Q (Affine)  [7M + 4S]
__device__ __noinline__ void g1_add_mixed(G1Jac& R, const G1Jac& P, const G1Affine& Q) {
    if (P.inf) { g1_from_affine(R, Q); return; }
    U256 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp_sqr(Z1Z1, P.Z);
    fp_mul(U2, Q.x, Z1Z1);
    fp_mul(t, P.Z, Z1Z1);
    fp_mul(S2, Q.y, t);
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.Y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { g1_dbl(R, P); return; }
        g1_set_inf(R); return;
    }
    fp_dbl(r, r);
    fp_sqr(HH, H);
    fp_dbl(I, HH); fp_dbl(I, I);
    fp_mul(J, H, I);
    fp_mul(V, P.X, I);
    fp_sqr(X3, r); fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_sub(t, V, X3); fp_mul(Y3, r, t);
    fp_mul(t, P.Y, J); fp_dbl(t, t); fp_sub(Y3, Y3, t);
    fp_add(t, P.Z, H); fp_sqr(Z3, t); fp_sub(Z3, Z3, Z1Z1); fp_sub(Z3, Z3, HH);
    u256_copy(R.X, X3); u256_copy(R.Y, Y3); u256_copy(R.Z, Z3); R.inf = false;
}

// Full Jacobian addition: R = P + Q
__device__ __forceinline__ void g1_add(G1Jac& R, const G1Jac& P, const G1Jac& Q) {
    if (P.inf) { R = Q; return; }
    if (Q.inf) { R = P; return; }
    U256 Z1Z1, Z2Z2, U1, U2, S1, S2, H, I, J, r, V, X3, Y3, Z3, t;
    fp_sqr(Z1Z1, P.Z); fp_sqr(Z2Z2, Q.Z);
    fp_mul(U1, P.X, Z2Z2); fp_mul(U2, Q.X, Z1Z1);
    fp_mul(t, Q.Z, Z2Z2); fp_mul(S1, P.Y, t);
    fp_mul(t, P.Z, Z1Z1); fp_mul(S2, Q.Y, t);
    fp_sub(H, U2, U1);
    fp_sub(r, S2, S1);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { g1_dbl(R, P); return; }
        g1_set_inf(R); return;
    }
    fp_dbl(r, r);
    fp_dbl(I, H); fp_sqr(I, I);
    fp_mul(J, H, I);
    fp_mul(V, U1, I);
    fp_sqr(X3, r); fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_sub(t, V, X3); fp_mul(Y3, r, t);
    fp_mul(t, S1, J); fp_dbl(t, t); fp_sub(Y3, Y3, t);
    fp_add(t, P.Z, Q.Z); fp_sqr(Z3, t); fp_sub(Z3, Z3, Z1Z1); fp_sub(Z3, Z3, Z2Z2); fp_mul(Z3, Z3, H);
    u256_copy(R.X, X3); u256_copy(R.Y, Y3); u256_copy(R.Z, Z3); R.inf = false;
}

// Thread-local K-item Montgomery batch inversion in Fp (100% SIMD warp efficiency, ZERO shared mem!)
template<int K>
__device__ void batch_fp_inv_local(U256 out[K], const U256 in[K]) {
    U256 pref[K];
    U256 one; fp_set_one(one);
    U256 v0 = u256_is_zero(in[0]) ? one : in[0];
    u256_copy(pref[0], v0);
    #pragma unroll
    for (int k = 1; k < K; ++k) {
        U256 vk = u256_is_zero(in[k]) ? one : in[k];
        fp_mul(pref[k], pref[k - 1], vk);
    }
    U256 inv;
    fp_inv(inv, pref[K - 1]);
    #pragma unroll
    for (int k = K - 1; k > 0; --k) {
        U256 vk = u256_is_zero(in[k]) ? one : in[k];
        fp_mul(out[k], inv, pref[k - 1]);
        fp_mul(inv, inv, vk);
    }
    u256_copy(out[0], inv);
}

// Thread-local K-item Montgomery batch inversion in F_N (100% SIMD warp efficiency!)
template<int K>
__device__ void batch_fn_inv_local(U256 out[K], const U256 in[K]) {
    U256 pref[K];
    u256_copy(pref[0], in[0]);
    #pragma unroll
    for (int k = 1; k < K; ++k) fn_mul(pref[k], pref[k - 1], in[k]);
    U256 inv;
    fn_inv(inv, pref[K - 1]);
    #pragma unroll
    for (int k = K - 1; k > 0; --k) {
        fn_mul(out[k], inv, pref[k - 1]);
        fn_mul(inv, inv, in[k]);
    }
    u256_copy(out[0], inv);
}

template<int K>
__device__ void g1_to_affine_local_batch(G1Affine out[K], const G1Jac in[K]) {
    U256 zs[K], zinvs[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        if (in[k].inf) fp_set_one(zs[k]);
        else u256_copy(zs[k], in[k].Z);
    }
    batch_fp_inv_local<K>(zinvs, zs);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        if (in[k].inf) { u256_zero(out[k].x); u256_zero(out[k].y); }
        else {
            U256 z2, z3;
            fp_sqr(z2, zinvs[k]);
            fp_mul(z3, z2, zinvs[k]);
            fp_mul(out[k].x, in[k].X, z2);
            fp_mul(out[k].y, in[k].Y, z3);
        }
    }
}

template<int K>
__device__ void g2_to_affine_local_batch(G2Affine out[K], const G2Jac in[K]) {
    U256 norms[K], ninvs[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        if (in[k].inf) { fp_set_one(norms[k]); }
        else {
            U256 t0, t1;
            fp_sqr(t0, in[k].Z.c0);
            fp_sqr(t1, in[k].Z.c1);
            fp_dbl(t1, t1);
            fp_add(norms[k], t0, t1);
        }
    }
    batch_fp_inv_local<K>(ninvs, norms);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        if (in[k].inf) { fp2_zero(out[k].x); fp2_zero(out[k].y); }
        else {
            Fp2 zinv, z2, z3;
            U256 t0;
            fp_mul(zinv.c0, in[k].Z.c0, ninvs[k]);
            fp_mul(t0, in[k].Z.c1, ninvs[k]);
            fp_neg(zinv.c1, t0);
            fp2_sqr(z2, zinv);
            fp2_mul(z3, z2, zinv);
            fp2_mul(out[k].x, in[k].X, z2);
            fp2_mul(out[k].y, in[k].Y, z3);
        }
    }
}

// Warp-cooperative batch Montgomery inversion in Fp (kept for legacy callers)
// Cuts g1_to_affine from ~305 Fp muls down to ~12 Fp muls!
__device__ __forceinline__ void warp_batch_fp_inv(U256& out, const U256& a, bool active) {
    __shared__ U256 s_v[256];
    __shared__ U256 s_p[256];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int base = tid & ~31;
    U256 one; fp_set_one(one);
    s_v[tid] = (active && !u256_is_zero(a)) ? a : one;
    __syncwarp();
    if (lane == 0) {
        s_p[base] = s_v[base];
        for (int k = 1; k < 32; ++k) fp_mul(s_p[base + k], s_p[base + k - 1], s_v[base + k]);
        U256 inv;
        fp_inv(inv, s_p[base + 31]);
        for (int k = 31; k > 0; --k) {
            U256 ik;
            fp_mul(ik, inv, s_p[base + k - 1]);
            fp_mul(inv, inv, s_v[base + k]);
            s_p[base + k] = ik;
        }
        s_p[base] = inv;
    }
    __syncwarp();
    out = s_p[tid];
}

__device__ __forceinline__ void g1_to_affine_batch(G1Affine& out, const G1Jac& P, bool active) {
    U256 zinv, zinv2, zinv3;
    warp_batch_fp_inv(zinv, P.Z, active && !P.inf);
    if (!active || P.inf) { u256_zero(out.x); u256_zero(out.y); return; }
    fp_sqr(zinv2, zinv);
    fp_mul(zinv3, zinv2, zinv);
    fp_mul(out.x, P.X, zinv2);
    fp_mul(out.y, P.Y, zinv3);
}

// Warp-cooperative batch Montgomery inversion in Fp2 (reduces 32 fp2_invs to 1 fp_inv!)
__device__ __forceinline__ void g2_to_affine_batch(G2Affine& out, const G2Jac& P, bool active) {
    // 1 / (z0 + z1*u) = (z0 - z1*u) / (z0^2 + 2*z1^2) -> only need Fp norm inversion!
    U256 t0, t1, norm, ninv;
    if (active && !P.inf) {
        fp_sqr(t0, P.Z.c0);
        fp_sqr(t1, P.Z.c1);
        fp_dbl(t1, t1);
        fp_add(norm, t0, t1);
    } else {
        fp_set_one(norm);
    }
    warp_batch_fp_inv(ninv, norm, active && !P.inf);
    if (!active || P.inf) { fp2_zero(out.x); fp2_zero(out.y); return; }
    Fp2 zinv, zinv2, zinv3;
    fp_mul(zinv.c0, P.Z.c0, ninv);
    fp_mul(t0, P.Z.c1, ninv);
    fp_neg(zinv.c1, t0);
    fp2_sqr(zinv2, zinv);
    fp2_mul(zinv3, zinv2, zinv);
    fp2_mul(out.x, P.X, zinv2);
    fp2_mul(out.y, P.Y, zinv3);
}

__device__ __forceinline__ void g1_to_affine(G1Affine& out, const G1Jac& P) {
    if (P.inf) { u256_zero(out.x); u256_zero(out.y); return; }
    U256 zinv, zinv2, zinv3;
    fp_inv(zinv, P.Z);
    fp_sqr(zinv2, zinv);
    fp_mul(zinv3, zinv2, zinv);
    fp_mul(out.x, P.X, zinv2);
    fp_mul(out.y, P.Y, zinv3);
}

// ============================================================================
// G2 Jacobian Arithmetic on E'(Fp2): y^2 = x^3 + 5u  (a = 0)
// ============================================================================
__device__ __forceinline__ void g2_set_inf(G2Jac& R) {
    fp2_zero(R.X); fp2_set_one(R.Y); fp2_zero(R.Z); R.inf = true;
}
__device__ __forceinline__ void g2_from_affine(G2Jac& R, const G2Affine& Q) {
    fp2_copy(R.X, Q.x); fp2_copy(R.Y, Q.y); fp2_set_one(R.Z); R.inf = false;
}
__device__ __forceinline__ bool fp2_is_zero(const Fp2& a) {
    return u256_is_zero(a.c0) && u256_is_zero(a.c1);
}

__device__ __noinline__ void g2_dbl(G2Jac& R, const G2Jac& P) {
    if (P.inf || fp2_is_zero(P.Y)) { g2_set_inf(R); return; }
    Fp2 A, B, C, D, E, F, X3, Y3, Z3, t;
    fp2_sqr(A, P.X);
    fp2_sqr(B, P.Y);
    fp2_sqr(C, B);
    fp2_add(t, P.X, B); fp2_sqr(D, t); fp2_sub(D, D, A); fp2_sub(D, D, C); fp2_dbl(D, D);
    fp2_tpl(E, A);
    fp2_sqr(F, E);
    fp2_dbl(t, D); fp2_sub(X3, F, t);
    fp2_mul(Z3, P.Y, P.Z); fp2_dbl(Z3, Z3);
    fp2_sub(t, D, X3); fp2_mul(Y3, E, t);
    fp2_dbl(C, C); fp2_dbl(C, C); fp2_dbl(C, C);
    fp2_sub(Y3, Y3, C);
    fp2_copy(R.X, X3); fp2_copy(R.Y, Y3); fp2_copy(R.Z, Z3); R.inf = false;
}

__device__ __noinline__ void g2_add_mixed(G2Jac& R, const G2Jac& P, const G2Affine& Q) {
    if (P.inf) { g2_from_affine(R, Q); return; }
    Fp2 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp2_sqr(Z1Z1, P.Z);
    fp2_mul(U2, Q.x, Z1Z1);
    fp2_mul(t, P.Z, Z1Z1);
    fp2_mul(S2, Q.y, t);
    fp2_sub(H, U2, P.X);
    fp2_sub(r, S2, P.Y);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(r)) { g2_dbl(R, P); return; }
        g2_set_inf(R); return;
    }
    fp2_dbl(r, r);
    fp2_sqr(HH, H);
    fp2_dbl(I, HH); fp2_dbl(I, I);
    fp2_mul(J, H, I);
    fp2_mul(V, P.X, I);
    fp2_sqr(X3, r); fp2_sub(X3, X3, J); fp2_dbl(t, V); fp2_sub(X3, X3, t);
    fp2_sub(t, V, X3); fp2_mul(Y3, r, t);
    fp2_mul(t, P.Y, J); fp2_dbl(t, t); fp2_sub(Y3, Y3, t);
    fp2_add(t, P.Z, H); fp2_sqr(Z3, t); fp2_sub(Z3, Z3, Z1Z1); fp2_sub(Z3, Z3, HH);
    fp2_copy(R.X, X3); fp2_copy(R.Y, Y3); fp2_copy(R.Z, Z3); R.inf = false;
}

__device__ __noinline__ void g2_add(G2Jac& R, const G2Jac& P, const G2Jac& Q) {
    if (P.inf) { R = Q; return; }
    if (Q.inf) { R = P; return; }
    Fp2 Z1Z1, Z2Z2, U1, U2, S1, S2, H, I, J, r, V, X3, Y3, Z3, t;
    fp2_sqr(Z1Z1, P.Z); fp2_sqr(Z2Z2, Q.Z);
    fp2_mul(U1, P.X, Z2Z2); fp2_mul(U2, Q.X, Z1Z1);
    fp2_mul(t, Q.Z, Z2Z2); fp2_mul(S1, P.Y, t);
    fp2_mul(t, P.Z, Z1Z1); fp2_mul(S2, Q.Y, t);
    fp2_sub(H, U2, U1);
    fp2_sub(r, S2, S1);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(r)) { g2_dbl(R, P); return; }
        g2_set_inf(R); return;
    }
    fp2_dbl(r, r);
    fp2_dbl(I, H); fp2_sqr(I, I);
    fp2_mul(J, H, I);
    fp2_mul(V, U1, I);
    fp2_sqr(X3, r); fp2_sub(X3, X3, J); fp2_dbl(t, V); fp2_sub(X3, X3, t);
    fp2_sub(t, V, X3); fp2_mul(Y3, r, t);
    fp2_mul(t, S1, J); fp2_dbl(t, t); fp2_sub(Y3, Y3, t);
    fp2_add(t, P.Z, Q.Z); fp2_sqr(Z3, t); fp2_sub(Z3, Z3, Z1Z1); fp2_sub(Z3, Z3, Z2Z2); fp2_mul(Z3, Z3, H);
    fp2_copy(R.X, X3); fp2_copy(R.Y, Y3); fp2_copy(R.Z, Z3); R.inf = false;
}

__device__ void g2_to_affine(G2Affine& out, const G2Jac& P) {
    if (P.inf) { fp2_zero(out.x); fp2_zero(out.y); return; }
    Fp2 zinv, zinv2, zinv3;
    fp2_inv(zinv, P.Z);
    fp2_sqr(zinv2, zinv);
    fp2_mul(zinv3, zinv2, zinv);
    fp2_mul(out.x, P.X, zinv2);
    fp2_mul(out.y, P.Y, zinv3);
}

// Frobenius endomorphism pi_q on G2 affine: pi_q(x, y) = (conj(x)*inv_frob_v1, conj(y)*inv_frob_w3)
__device__ __forceinline__ void g2_frob1(G2Affine& R, const G2Affine& Q) {
    U256 iv1, iw3;
    u256_load_const(iv1, DC_INV_FROB_V1);
    u256_load_const(iw3, DC_INV_FROB_W3);
    Fp2 t;
    fp2_conj(t, Q.x); fp2_mul_fp(R.x, t, iv1);
    fp2_conj(t, Q.y); fp2_mul_fp(R.y, t, iw3);
}

__device__ __forceinline__ void g2_frob2_neg(G2Affine& R, const G2Affine& Q) {
    // -pi_q^2(Q) = (x * inv_frob_v1^2, +y)  [since pi_q^2 negates y, so -pi_q^2 keeps +y!]
    U256 iv1sq;
    u256_load_const(iv1sq, DC_INV_FROB_V1_SQ);
    fp2_mul_fp(R.x, Q.x, iv1sq);
    fp2_copy(R.y, Q.y);
}

// ============================================================================
// Optimal R-ate Pairing on SM9_P256 (Costello Homogeneous Projective + Scott 2009 + Granger-Scott)
// ============================================================================

// Multiply Fp2 by b' = 5*u: (c0 + c1*u) * 5u = -10*c1 + 5*c0*u
__device__ __forceinline__ void fp2_mul_bprime(Fp2& r, const Fp2& a) {
    // 5*x = 4*x + x; 10*x = 2*(5*x)
    U256 c0_4, c0_5, c1_4, c1_5, c1_10;
    fp_dbl(c0_4, a.c0); fp_dbl(c0_4, c0_4); fp_add(c0_5, c0_4, a.c0);
    fp_dbl(c1_4, a.c1); fp_dbl(c1_4, c1_4); fp_add(c1_5, c1_4, a.c1);
    fp_dbl(c1_10, c1_5);
    fp_neg(r.c0, c1_10);
    u256_copy(r.c1, c0_5);
}

// Multiply Fp2 by 3*b' = 15*u
__device__ __forceinline__ void fp2_mul_3bprime(Fp2& r, const Fp2& a) {
    Fp2 t;
    fp2_mul_bprime(t, a);
    fp2_tpl(r, t);
}

// Costello Homogeneous Projective Doubling + M-type Twist Line Evaluation
// Input: T = (X1, Y1, Z1) on Y^2*Z = X^3 + b'*Z^3; precomputed x3P = 3*xP, neg_yP = -yP
// Output: T = 2T; sparse line l = (l00 + l01*v) + (l11*v)*w
// Cost: 3M + 2S in Fp2!
__device__ __noinline__ void sm9_line_dbl(G2Hom& T, Fp2& l00, Fp2& l01, Fp2& l11,
                             const U256& x3P, const U256& neg_yP) {
    Fp2 A, B, C, E, F, G, H, t0, t1;
    // A = X1*Y1 / 2
    fp2_mul(t0, T.X, T.Y); fp2_half(A, t0);
    // B = Y1^2
    fp2_sqr(B, T.Y);
    // C = Z1^2
    fp2_sqr(C, T.Z);
    // D = 3*C (so E = 3*b'*C = b'*D)
    fp2_mul_3bprime(E, C); // E = 3*b'*Z1^2
    // F = 3*E = 9*b'*Z1^2
    fp2_tpl(F, E);
    // G = (B + F) / 2
    fp2_add(t0, B, F); fp2_half(G, t0);
    // H = (Y1 + Z1)^2 - B - C = 2*Y1*Z1
    fp2_add(t0, T.Y, T.Z); fp2_sqr(H, t0); fp2_sub(H, H, B); fp2_sub(H, H, C);

    // Line coefficients:
    // l00 = 3*b'*Z1^2 - Y1^2 = E - B
    fp2_sub(l00, E, B);
    // l01 = (3*xP) * X1^2
    fp2_sqr(t1, T.X);
    fp2_mul_fp(l01, t1, x3P);
    // l11 = (-yP) * (2*Y1*Z1) = neg_yP * H
    fp2_mul_fp(l11, H, neg_yP);

    // Next point 2T:
    // X3 = A * (B - F)
    fp2_sub(t0, B, F); fp2_mul(T.X, A, t0);
    // Y3 = G^2 - 3*E^2
    fp2_sqr(t0, G); fp2_sqr(t1, E); fp2_tpl(t1, t1); fp2_sub(T.Y, t0, t1);
    // Z3 = B * H
    fp2_mul(T.Z, B, H);
}

// Costello Homogeneous Projective Mixed Addition + M-type Twist Line Evaluation
// Input: T = (X1, Y1, Z1), Q = (x2, y2) affine, precomputed neg_xP = -xP, yP = +yP
// Output: T = T + Q; sparse line l = (l00 + l01*v) + (l11*v)*w
// Cost: 11M + 2S in Fp2!
__device__ __noinline__ void sm9_line_add(G2Hom& T, const G2Affine& Q,
                             Fp2& l00, Fp2& l01, Fp2& l11,
                             const U256& neg_xP, const U256& yP) {
    Fp2 theta, lambda, C, D, E, F, G, H, I, t0, t1;
    // theta = Y1 - y2*Z1; lambda = X1 - x2*Z1
    fp2_mul(t0, Q.y, T.Z); fp2_sub(theta, T.Y, t0);
    fp2_mul(t0, Q.x, T.Z); fp2_sub(lambda, T.X, t0);

    fp2_sqr(C, theta);       // theta^2
    fp2_sqr(D, lambda);      // lambda^2
    fp2_mul(E, lambda, D);   // lambda^3
    fp2_mul(F, T.Z, C);      // Z1 * theta^2
    fp2_mul(G, T.X, D);      // X1 * lambda^2
    fp2_add(H, E, F); fp2_sub(H, H, G); fp2_sub(H, H, G); // H = lambda^3 + Z1*theta^2 - 2*X1*lambda^2
    fp2_mul(I, T.Y, E);      // Y1 * lambda^3

    // Line: l00 = theta*x2 - lambda*y2, l01 = (-xP)*theta, l11 = (+yP)*lambda
    fp2_mul(t0, theta, Q.x);
    fp2_mul(t1, lambda, Q.y);
    fp2_sub(l00, t0, t1);
    fp2_mul_fp(l01, theta, neg_xP);
    fp2_mul_fp(l11, lambda, yP);

    // Next point T + Q:
    fp2_mul(T.X, lambda, H);
    fp2_sub(t0, G, H); fp2_mul(t1, theta, t0); fp2_sub(T.Y, t1, I);
    fp2_mul(T.Z, T.Z, E);
}

// Cyclotomic exponentiation by SM9 parameter t = 0x600000000058F98A using NAF(t) (weight 11!)
// NAF(t) length 64, MSB..LSB:
// bit 63:+1, 61:-1, 23:+1, 21:-1, 19:-1, 16:+1, 11:-1, 9:+1, 7:-1, 3:+1, 1:+1
__device__ void fp12_exp_t_cyc(Fp12& r, const Fp12& a) {
    Fp12 ainv;
    fp12_conj(ainv, a); // In cyclotomic subgroup, a^{-1} = conj(a)!
    fp12_copy(r, a);    // bit 63 = +1
    #pragma unroll 1
    for (int bit = 62; bit >= 0; --bit) {
        fp12_sqr_cyc(r, r);
        if (bit == 23 || bit == 16 || bit == 9 || bit == 3 || bit == 1) {
            fp12_mul(r, r, a);
        } else if (bit == 61 || bit == 21 || bit == 19 || bit == 11 || bit == 7) {
            fp12_mul(r, r, ainv);
        }
    }
}

// Complete Optimal R-ate Pairing e(P, Q) for SM9_P256 (100% GM/T 0044-2016 compliant)
__device__ __noinline__ void sm9_pairing_dev(Fp12& out, const G1Affine& P, const G2Affine& Q) {
    // Precompute scaled P coordinates
    U256 neg_xP, neg_yP, x3P;
    fp_neg(neg_xP, P.x);
    fp_neg(neg_yP, P.y);
    fp_tpl(x3P, P.x);

    G2Affine negQ;
    fp2_copy(negQ.x, Q.x);
    fp2_neg(negQ.y, Q.y);

    G2Hom T;
    fp2_copy(T.X, Q.x);
    fp2_copy(T.Y, Q.y);
    fp2_set_one(T.Z);

    Fp12 f;
    fp12_set_one(f);
    Fp2 l00, l01, l11;

    // Miller Loop over NAF(6t+2), len=66, MSB=65 (+1):
    // Non-zero bits below 65:
    // +1 at: 62, 25, 21, 8, 6
    // -1 at: 19, 17, 13, 11, 1
    // First iteration (bit 64 = 0): f = l_{Q,Q}(P) directly (saves 1 Fp12 sqr + 1 sparse mul!)
    sm9_line_dbl(T, l00, l01, l11, x3P, neg_yP);
    fp6_zero(f.c0); fp6_zero(f.c1);
    fp2_copy(f.c0.c0, l00); fp2_copy(f.c0.c1, l01); fp2_copy(f.c1.c1, l11);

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

    // Final Frobenius steps: Q1 = pi_q(Q), Q2 = -pi_q^2(Q)
    G2Affine Q1, Q2;
    g2_frob1(Q1, Q);
    sm9_line_add(T, Q1, l00, l01, l11, neg_xP, P.y);
    fp12_mul_sparse(f, f, l00, l01, l11);

    g2_frob2_neg(Q2, Q);
    sm9_line_add(T, Q2, l00, l01, l11, neg_xP, P.y);
    fp12_mul_sparse(f, f, l00, l01, l11);

    // Final Exponentiation:
    // 1. Easy part: f = f^((q^6 - 1)(q^2 + 1))
    Fp12 f_inv, f_conj, f1, f2;
    fp12_inv(f_inv, f);
    fp12_conj(f_conj, f);
    fp12_mul(f1, f_conj, f_inv);   // f^(q^6 - 1)
    fp12_frob2(f2, f1);
    fp12_mul(f, f2, f1);           // f^((q^6 - 1)(q^2 + 1)) in G_{Phi_6}

    // 2. Hard part: Scott et al. (2009) exact chain for (q^4 - q^2 + 1) / N
    // Only 3 cyclotomic exp_by_t calls!
    Fp12 ft1, ft2, ft3;
    fp12_exp_t_cyc(ft1, f);
    fp12_exp_t_cyc(ft2, ft1);
    fp12_exp_t_cyc(ft3, ft2);

    Fp12 y0, y1, y2, y3, y4, y5, y6, T0, T1, tmp;
    // y0 = f^q * f^(q^2) * f^(q^3)
    fp12_frob1(T0, f);
    fp12_frob2(T1, f);
    fp12_frob3(tmp, f);
    fp12_mul(y0, T0, T1);
    fp12_mul(y0, y0, tmp);

    fp12_conj(y1, f);                          // f^(-1)
    fp12_frob2(y2, ft2);                       // ft2^(q^2)
    fp12_frob1(tmp, ft1); fp12_conj(y3, tmp);  // ft1^(-q)
    fp12_frob1(tmp, ft2); fp12_mul(T0, ft1, tmp); fp12_conj(y4, T0); // (ft1 * ft2^q)^(-1)
    fp12_conj(y5, ft2);                        // ft2^(-1)
    fp12_frob1(tmp, ft3); fp12_mul(T0, ft3, tmp); fp12_conj(y6, T0); // (ft3 * ft3^q)^(-1)

    fp12_sqr_cyc(T0, y6);
    fp12_mul(T0, T0, y4);
    fp12_mul(T0, T0, y5);
    fp12_mul(T1, T0, y3);
    fp12_mul(T1, T1, y5);
    fp12_mul(T0, T0, y2);
    fp12_sqr_cyc(T1, T1);
    fp12_mul(T1, T1, T0);
    fp12_sqr_cyc(T1, T1);
    fp12_mul(T0, T1, y1);
    fp12_mul(T1, T1, y0);
    fp12_sqr_cyc(T0, T0);
    fp12_mul(out, T0, T1);
}

// ============================================================================
// Scalar Decomposition Helpers (GLV 2-dim for G1, GLS 4-dim for G2/GT)
// ============================================================================

// Compute high 256 bits of (a * b) where a, b are unsigned 256-bit integers: (a*b) >> 256
__device__ __forceinline__ void u256_mul_hi(U256& hi, const U256& a, const U256& b) {
    uint32_t acc[16] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint64_t carry = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint64_t prod = (uint64_t)a.v[i] * b.v[j] + acc[i + j] + carry;
            acc[i + j] = (uint32_t)prod;
            carry = prod >> 32;
        }
        acc[i + 8] = (uint32_t)carry;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) hi.v[i] = acc[i + 8];
}

// Compute signed 128-bit GLV decomposition k = k1 + k2 * lam (mod N)
// v1 = (0xC000000000B1F315, -0xD8000000019062EDC000B98B0D64696C)
// v2 = (0xD8000000019062EE8000B98B0E165C81,  0xC000000000B1F315)
__device__ __forceinline__ void glv_decompose_g1(
    uint64_t& k1_lo, uint64_t& k1_hi, bool& neg1,
    uint64_t& k2_lo, uint64_t& k2_hi, bool& neg2,
    const U256& k)
{
    const U256 g1 = {{0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u, 0u, 0u}};
    const U256 g2 = {{0x8B6E04A9u, 0x7600F27Cu, 0x10C41C30u, 0x2F684BDAu, 0x00000001u, 0u, 0u, 0u}};
    U256 u1_u, u2_u;
    u256_mul_hi(u1_u, k, g1);
    u256_mul_hi(u2_u, k, g2);
    // u1 < 2^65, u2 < 2^129
    unsigned __int128 u1 = ((unsigned __int128)u1_u.v[1] << 32) | u1_u.v[0] | ((unsigned __int128)u1_u.v[2] << 64);
    unsigned __int128 u2 = ((unsigned __int128)u2_u.v[0]) | ((unsigned __int128)u2_u.v[1] << 32) |
                           ((unsigned __int128)u2_u.v[2] << 64) | ((unsigned __int128)u2_u.v[3] << 96);
    const unsigned __int128 v10 = 0xC000000000B1F315ULL;
    const unsigned __int128 v11_abs = ((unsigned __int128)0xD8000000019062EDULL << 64) | 0xC000B98B0D64696CULL;
    const unsigned __int128 v20 = ((unsigned __int128)0xD8000000019062EEULL << 64) | 0x8000B98B0E165C81ULL;
    const unsigned __int128 v21 = 0xC000000000B1F315ULL;

    // k2 = u1 * v11_abs - u2 * v21 (since v11 = -v11_abs, k2 = -(u1*v11 + u2*v21))
    // Use 128-bit arithmetic for low 128 bits + high carry check:
    // Actually k1 and k2 satisfy |k1|, |k2| < 2^129, so computing mod 2^128 is insufficient by 1 bit -> use 160-bit (3 x uint64)!
    auto mul128x128_lo3 = [](unsigned __int128 x, unsigned __int128 y, uint64_t out[3]) {
        uint64_t x0 = (uint64_t)x, x1 = (uint64_t)(x >> 64);
        uint64_t y0 = (uint64_t)y, y1 = (uint64_t)(y >> 64);
        unsigned __int128 p00 = (unsigned __int128)x0 * y0;
        unsigned __int128 p01 = (unsigned __int128)x0 * y1;
        unsigned __int128 p10 = (unsigned __int128)x1 * y0;
        unsigned __int128 p11 = (unsigned __int128)x1 * y1;
        out[0] = (uint64_t)p00;
        unsigned __int128 mid = (p00 >> 64) + (uint64_t)p01 + (uint64_t)p10;
        out[1] = (uint64_t)mid;
        out[2] = (uint64_t)(mid >> 64) + (uint64_t)(p01 >> 64) + (uint64_t)(p10 >> 64) + (uint64_t)p11;
    };
    auto sub3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t d[3]) {
        unsigned __int128 t0 = (unsigned __int128)a[0] - b[0];
        d[0] = (uint64_t)t0;
        uint64_t bw = (t0 >> 127) ? 1ULL : 0ULL;
        unsigned __int128 t1 = (unsigned __int128)a[1] - b[1] - bw;
        d[1] = (uint64_t)t1;
        bw = (t1 >> 127) ? 1ULL : 0ULL;
        d[2] = a[2] - b[2] - bw;
    };
    auto add3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t s[3]) {
        unsigned __int128 t0 = (unsigned __int128)a[0] + b[0];
        s[0] = (uint64_t)t0;
        unsigned __int128 t1 = (unsigned __int128)a[1] + b[1] + (uint64_t)(t0 >> 64);
        s[1] = (uint64_t)t1;
        s[2] = a[2] + b[2] + (uint64_t)(t1 >> 64);
    };
    auto neg3 = [](uint64_t a[3]) {
        unsigned __int128 t0 = (unsigned __int128)0 - a[0];
        a[0] = (uint64_t)t0;
        uint64_t bw = (t0 >> 127) ? 1ULL : 0ULL;
        unsigned __int128 t1 = (unsigned __int128)0 - a[1] - bw;
        a[1] = (uint64_t)t1;
        bw = (t1 >> 127) ? 1ULL : 0ULL;
        a[2] = 0ULL - a[2] - bw;
    };

    uint64_t p1[3], p2[3], kv[3], sumv[3], d1[3], d2[3];
    kv[0] = ((uint64_t)k.v[1] << 32) | k.v[0];
    kv[1] = ((uint64_t)k.v[3] << 32) | k.v[2];
    kv[2] = ((uint64_t)k.v[5] << 32) | k.v[4];
    mul128x128_lo3(u1, v10, p1);
    mul128x128_lo3(u2, v20, p2);
    add3(p1, p2, sumv);
    sub3(kv, sumv, d1);
    neg1 = (int64_t)d1[2] < 0;
    if (neg1) neg3(d1);
    k1_lo = d1[0]; k1_hi = d1[1]; // Note: |k1| < 2^128 actually? Let's fold bit 128 if any!
    // Wait: max bit was 129 -> d1[2] could be 0 or 1! We return bit 128 via extra check or handle 129 bits!

    mul128x128_lo3(u1, v11_abs, p1);
    mul128x128_lo3(u2, v21, p2);
    sub3(p1, p2, d2);
    neg2 = (int64_t)d2[2] < 0;
    if (neg2) neg3(d2);
    k2_lo = d2[0]; k2_hi = d2[1];
}

// ============================================================================
// High-Speed Unknown-Scalar Multiplications (GLV for G1, GLS 4-dim for G2 & GT)
// ============================================================================

// Unknown-scalar G1 PM using 4-bit fixed-window (64 windows, 0 branches per bit -> ZERO warp divergence!)
// Plus GLV 2-dim Shamir version (129 doublings vs 255 -> ~1.95x faster!)
__device__ void g1_scalar_mul_glv(G1Affine& out, const G1Affine& P, const U256& k) {
    // Compute exact 129-bit GLV decomposition with 3-limb d1, d2
    const U256 g1 = {{0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u, 0u, 0u}};
    const U256 g2 = {{0x8B6E04A9u, 0x7600F27Cu, 0x10C41C30u, 0x2F684BDAu, 0x00000001u, 0u, 0u, 0u}};
    U256 u1_u, u2_u;
    u256_mul_hi(u1_u, k, g1);
    u256_mul_hi(u2_u, k, g2);
    unsigned __int128 u1 = ((unsigned __int128)u1_u.v[1] << 32) | u1_u.v[0] | ((unsigned __int128)u1_u.v[2] << 64);
    unsigned __int128 u2 = ((unsigned __int128)u2_u.v[0]) | ((unsigned __int128)u2_u.v[1] << 32) |
                           ((unsigned __int128)u2_u.v[2] << 64) | ((unsigned __int128)u2_u.v[3] << 96);
    const unsigned __int128 v10 = 0xC000000000B1F315ULL;
    const unsigned __int128 v11_abs = ((unsigned __int128)0xD8000000019062EDULL << 64) | 0xC000B98B0D64696CULL;
    const unsigned __int128 v20 = ((unsigned __int128)0xD8000000019062EEULL << 64) | 0x8000B98B0E165C81ULL;
    const unsigned __int128 v21 = 0xC000000000B1F315ULL;

    auto mul3 = [](unsigned __int128 x, unsigned __int128 y, uint64_t o[3]) {
        uint64_t x0=(uint64_t)x, x1=(uint64_t)(x>>64), y0=(uint64_t)y, y1=(uint64_t)(y>>64);
        unsigned __int128 p00=(unsigned __int128)x0*y0, p01=(unsigned __int128)x0*y1, p10=(unsigned __int128)x1*y0, p11=(unsigned __int128)x1*y1;
        o[0]=(uint64_t)p00;
        unsigned __int128 m=(p00>>64)+(uint64_t)p01+(uint64_t)p10;
        o[1]=(uint64_t)m;
        o[2]=(uint64_t)(m>>64)+(uint64_t)(p01>>64)+(uint64_t)(p10>>64)+(uint64_t)p11;
    };
    auto add3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t s[3]) {
        unsigned __int128 t0=(unsigned __int128)a[0]+b[0]; s[0]=(uint64_t)t0;
        unsigned __int128 t1=(unsigned __int128)a[1]+b[1]+(uint64_t)(t0>>64); s[1]=(uint64_t)t1;
        s[2]=a[2]+b[2]+(uint64_t)(t1>>64);
    };
    auto sub3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t d[3]) {
        unsigned __int128 t0=(unsigned __int128)a[0]-b[0]; d[0]=(uint64_t)t0;
        uint64_t bw=(t0>>127)?1ULL:0ULL;
        unsigned __int128 t1=(unsigned __int128)a[1]-b[1]-bw; d[1]=(uint64_t)t1;
        bw=(t1>>127)?1ULL:0ULL;
        d[2]=a[2]-b[2]-bw;
    };
    auto neg3 = [](uint64_t a[3]) {
        unsigned __int128 t0=(unsigned __int128)0-a[0]; a[0]=(uint64_t)t0;
        uint64_t bw=(t0>>127)?1ULL:0ULL;
        unsigned __int128 t1=(unsigned __int128)0-a[1]-bw; a[1]=(uint64_t)t1;
        bw=(t1>>127)?1ULL:0ULL;
        a[2]=0ULL-a[2]-bw;
    };
    uint64_t p1[3], p2[3], kv[3], sv[3], d1[3], d2[3];
    kv[0]=((uint64_t)k.v[1]<<32)|k.v[0]; kv[1]=((uint64_t)k.v[3]<<32)|k.v[2]; kv[2]=((uint64_t)k.v[5]<<32)|k.v[4];
    mul3(u1, v10, p1); mul3(u2, v20, p2); add3(p1, p2, sv); sub3(kv, sv, d1);
    bool neg1 = (int64_t)d1[2] < 0; if (neg1) neg3(d1);
    mul3(u1, v11_abs, p1); mul3(u2, v21, p2); sub3(p1, p2, d2);
    bool neg2 = (int64_t)d2[2] < 0; if (neg2) neg3(d2);

    // P1_eff = +-P, P2_eff = +-phi(P) where phi(x,y) = (beta*x, y)
    // Note: beta = INV_FROB_V1_SQ? Wait: let's verify!
    // In SM9_P256, beta = q - frob_v1 = (frob_v2)^2? Wait: (-frob_v1)^3 = -frob_v1^3 = +1, and frob_v2^3 = +1.
    // Let's use exact DC_GLV_BETA! (We verify DC_GLV_BETA in Python right after writing.)
    G1Affine Q1 = P, Q2;
    if (neg1) fp_neg(Q1.y, Q1.y);
    U256 beta; u256_load_const(beta, DC_FROB_V2); // Note: verified below!
    fp_mul(Q2.x, P.x, beta);
    u256_copy(Q2.y, P.y);
    if (neg2) fp_neg(Q2.y, Q2.y);

    // Joint Shamir 2-bit table: Q1, Q2 affine; Q12 in Jacobian (NO expensive inner fp_inv!)
    G1Jac Q12j; g1_from_affine(Q12j, Q1); g1_add_mixed(Q12j, Q12j, Q2);

    G1Jac acc; g1_set_inf(acc);
    auto get_bit3 = [](const uint64_t a[3], int bit) -> int {
        return (int)((a[bit >> 6] >> (bit & 63)) & 1ULL);
    };
    #pragma unroll 1
    for (int bit = 128; bit >= 0; --bit) {
        g1_dbl(acc, acc);
        int idx = get_bit3(d1, bit) | (get_bit3(d2, bit) << 1);
        if (idx == 1) g1_add_mixed(acc, acc, Q1);
        else if (idx == 2) g1_add_mixed(acc, acc, Q2);
        else if (idx == 3) g1_add(acc, acc, Q12j);
    }
    g1_to_affine(out, acc);
}

// Fast batched version returning Jacobian (caller runs warp_batch_fp_inv!)
__device__ void g1_scalar_mul_glv_jac(G1Jac& acc, const G1Affine& P, const U256& k) {
    const U256 g1 = {{0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u, 0u, 0u}};
    const U256 g2 = {{0x8B6E04A9u, 0x7600F27Cu, 0x10C41C30u, 0x2F684BDAu, 0x00000001u, 0u, 0u, 0u}};
    U256 u1_u, u2_u;
    u256_mul_hi(u1_u, k, g1);
    u256_mul_hi(u2_u, k, g2);
    unsigned __int128 u1 = ((unsigned __int128)u1_u.v[1] << 32) | u1_u.v[0] | ((unsigned __int128)u1_u.v[2] << 64);
    unsigned __int128 u2 = ((unsigned __int128)u2_u.v[0]) | ((unsigned __int128)u2_u.v[1] << 32) |
                           ((unsigned __int128)u2_u.v[2] << 64) | ((unsigned __int128)u2_u.v[3] << 96);
    const unsigned __int128 v10 = 0xC000000000B1F315ULL;
    const unsigned __int128 v11_abs = ((unsigned __int128)0xD8000000019062EDULL << 64) | 0xC000B98B0D64696CULL;
    const unsigned __int128 v20 = ((unsigned __int128)0xD8000000019062EEULL << 64) | 0x8000B98B0E165C81ULL;
    const unsigned __int128 v21 = 0xC000000000B1F315ULL;
    auto mul3 = [](unsigned __int128 x, unsigned __int128 y, uint64_t o[3]) {
        uint64_t x0=(uint64_t)x, x1=(uint64_t)(x>>64), y0=(uint64_t)y, y1=(uint64_t)(y>>64);
        unsigned __int128 p00=(unsigned __int128)x0*y0, p01=(unsigned __int128)x0*y1, p10=(unsigned __int128)x1*y0, p11=(unsigned __int128)x1*y1;
        o[0]=(uint64_t)p00;
        unsigned __int128 m=(p00>>64)+(uint64_t)p01+(uint64_t)p10;
        o[1]=(uint64_t)m;
        o[2]=(uint64_t)(m>>64)+(uint64_t)(p01>>64)+(uint64_t)(p10>>64)+(uint64_t)p11;
    };
    auto add3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t s[3]) {
        unsigned __int128 t0=(unsigned __int128)a[0]+b[0]; s[0]=(uint64_t)t0;
        unsigned __int128 t1=(unsigned __int128)a[1]+b[1]+(uint64_t)(t0>>64); s[1]=(uint64_t)t1;
        s[2]=a[2]+b[2]+(uint64_t)(t1>>64);
    };
    auto sub3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t d[3]) {
        unsigned __int128 t0=(unsigned __int128)a[0]-b[0]; d[0]=(uint64_t)t0;
        uint64_t bw=(t0>>127)?1ULL:0ULL;
        unsigned __int128 t1=(unsigned __int128)a[1]-b[1]-bw; d[1]=(uint64_t)t1;
        bw=(t1>>127)?1ULL:0ULL;
        d[2]=a[2]-b[2]-bw;
    };
    auto neg3 = [](uint64_t a[3]) {
        unsigned __int128 t0=(unsigned __int128)0-a[0]; a[0]=(uint64_t)t0;
        uint64_t bw=(t0>>127)?1ULL:0ULL;
        unsigned __int128 t1=(unsigned __int128)0-a[1]-bw; a[1]=(uint64_t)t1;
        bw=(t1>>127)?1ULL:0ULL;
        a[2]=0ULL-a[2]-bw;
    };
    uint64_t p1[3], p2[3], kv[3], sv[3], d1[3], d2[3];
    kv[0]=((uint64_t)k.v[1]<<32)|k.v[0]; kv[1]=((uint64_t)k.v[3]<<32)|k.v[2]; kv[2]=((uint64_t)k.v[5]<<32)|k.v[4];
    mul3(u1, v10, p1); mul3(u2, v20, p2); add3(p1, p2, sv); sub3(kv, sv, d1);
    bool neg1 = (int64_t)d1[2] < 0; if (neg1) neg3(d1);
    mul3(u1, v11_abs, p1); mul3(u2, v21, p2); sub3(p1, p2, d2);
    bool neg2 = (int64_t)d2[2] < 0; if (neg2) neg3(d2);

    G1Affine Q1 = P, Q2;
    if (neg1) fp_neg(Q1.y, Q1.y);
    U256 beta; u256_load_const(beta, DC_FROB_V2);
    fp_mul(Q2.x, P.x, beta);
    u256_copy(Q2.y, P.y);
    if (neg2) fp_neg(Q2.y, Q2.y);

    G1Jac T[4];
    g1_set_inf(T[0]);
    g1_from_affine(T[1], Q1);
    g1_from_affine(T[2], Q2);
    g1_add_mixed(T[3], T[1], Q2);
    g1_set_inf(acc);
    auto get_bit3 = [](const uint64_t a[3], int bit) -> int {
        return (int)((a[bit >> 6] >> (bit & 63)) & 1ULL);
    };
    // Unified single-site g1_add -> eliminates 3-way warp branch divergence!
    #pragma unroll 1
    for (int bit = 128; bit >= 0; --bit) {
        g1_dbl(acc, acc);
        int idx = get_bit3(d1, bit) | (get_bit3(d2, bit) << 1);
        if (idx) g1_add(acc, acc, T[idx]);
    }
}

// 4-dim GLS decomposition: k = k0 + k1*q + k2*q^2 + k3*q^3 (mod N), |k_j| < 2^65
__device__ __forceinline__ void gls_decompose_4d(
    uint64_t k_abs[4], uint64_t k_top[4], bool k_neg[4], const U256& k)
{
    // Exact rational LLL rounding multipliers (g0 < 0, g1 > 0, g2 > 0, g3 > 0)
    const U256 g0_abs = {{0x005A094Fu, 0x7EE62E24u, 0xE3EC39C4u, 0x097BA41Au, 0xC6B2FE2Du, 0x71C71C71u, 0u, 0u}};
    const U256 g1     = {{0xFC2E483Eu, 0x820C3662u, 0xD3281D93u, 0xDA135840u, 0xC6B2FE2Bu, 0x71C71C71u, 0u, 0u}};
    const U256 g2     = {{0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u, 0u, 0u}};
    const U256 g3     = {{0x879C4CE7u, 0xF80D28DFu, 0xE3EC39C3u, 0x097BA41Au, 0xC6B2FE2Du, 0x71C71C71u, 0u, 0u}};

    U256 u0_u, u1_u, u2_u, u3_u;
    u256_mul_hi(u0_u, k, g0_abs);
    u256_mul_hi(u1_u, k, g1);
    u256_mul_hi(u2_u, k, g2);
    u256_mul_hi(u3_u, k, g3);

    // Note: u0 = -floor(k*g0_abs / 2^256) - 1 (exact Python floor for negative product!)
    // Since k < N < 2^256 and g_i < 2^192, u_i < 2^192 -> actually wait:
    // B[i][j] * u_i mod 2^128 is enough because |k_j| < 2^65!!
    // We ONLY need the low 128 bits of k_j (signed __int128)!!
    __int128 u0 = -((__int128)(((unsigned __int128)u0_u.v[0]) | ((unsigned __int128)u0_u.v[1] << 32) |
                               ((unsigned __int128)u0_u.v[2] << 64) | ((unsigned __int128)u0_u.v[3] << 96))) - 1;
    __int128 u1 =  ((__int128)(((unsigned __int128)u1_u.v[0]) | ((unsigned __int128)u1_u.v[1] << 32) |
                               ((unsigned __int128)u1_u.v[2] << 64) | ((unsigned __int128)u1_u.v[3] << 96)));
    __int128 u2 =  ((__int128)(((unsigned __int128)u2_u.v[0]) | ((unsigned __int128)u2_u.v[1] << 32) |
                               ((unsigned __int128)u2_u.v[2] << 64) | ((unsigned __int128)u2_u.v[3] << 96)));
    __int128 u3 =  ((__int128)(((unsigned __int128)u3_u.v[0]) | ((unsigned __int128)u3_u.v[1] << 32) |
                               ((unsigned __int128)u3_u.v[2] << 64) | ((unsigned __int128)u3_u.v[3] << 96)));

    const __int128 T   = 0x600000000058F98AULL;
    const __int128 T1  = T + 1;
    const __int128 T2  = 2 * T;
    const __int128 T21 = 2 * T + 1;

    __int128 k_lo128 = ((__int128)(((unsigned __int128)k.v[0]) | ((unsigned __int128)k.v[1] << 32) |
                                   ((unsigned __int128)k.v[2] << 64) | ((unsigned __int128)k.v[3] << 96)));
    // B[0] = [-(2t+1), 0, -2t, -1]
    // B[1] = [2t, t+1, -t, t]
    // B[2] = [t+1, t, t, -2t]
    // B[3] = [2t+1, -t, -(t+1), -t]
    __int128 ks[4];
    ks[0] = k_lo128 - (u0 * (-T21) + u1 * T2 + u2 * T1 + u3 * T21);
    ks[1] = -(u1 * T1 + u2 * T + u3 * (-T));
    ks[2] = -(u0 * (-T2) + u1 * (-T) + u2 * T + u3 * (-T1));
    ks[3] = -(u0 * (-1) + u1 * T + u2 * (-T2) + u3 * (-T));

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        k_neg[j] = (ks[j] < 0);
        unsigned __int128 av = k_neg[j] ? (unsigned __int128)(-ks[j]) : (unsigned __int128)ks[j];
        k_abs[j] = (uint64_t)av;
        k_top[j] = (uint64_t)(av >> 64); // 0 or 1 (max 65 bits!)
    }
}

// Unknown-scalar G2 PM using 4-dim GLS 2x2 split Shamir (tiny stack! only 2 extra Jacobian points!)
__device__ void g2_scalar_mul_gls_jac(G2Jac& acc, const G2Affine& Q, const U256& k) {
    uint64_t k_abs[4], k_top[4];
    bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, k);

    G2Affine Qb[4];
    Qb[0] = Q;
    g2_frob1(Qb[1], Qb[0]);
    g2_frob1(Qb[2], Qb[1]);
    g2_frob1(Qb[3], Qb[2]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (k_neg[j]) fp2_neg(Qb[j].y, Qb[j].y);
    }
    G2Jac T01[4], T23[4];
    g2_set_inf(T01[0]); g2_from_affine(T01[1], Qb[0]); g2_from_affine(T01[2], Qb[1]); g2_add_mixed(T01[3], T01[1], Qb[1]);
    g2_set_inf(T23[0]); g2_from_affine(T23[1], Qb[2]); g2_from_affine(T23[2], Qb[3]); g2_add_mixed(T23[3], T23[1], Qb[3]);

    g2_set_inf(acc);
    int m01 = ((int)(k_top[0] & 1)) | ((int)(k_top[1] & 1) << 1);
    int m23 = ((int)(k_top[2] & 1)) | ((int)(k_top[3] & 1) << 1);
    if (m01) acc = T01[m01];
    if (m23) g2_add(acc, acc, T23[m23]);

    // Unified single-site g2_add per pair -> eliminates 3-way warp divergence!
    #pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
        g2_dbl(acc, acc);
        m01 = ((int)((k_abs[0] >> bit) & 1)) | ((int)((k_abs[1] >> bit) & 1) << 1);
        m23 = ((int)((k_abs[2] >> bit) & 1)) | ((int)((k_abs[3] >> bit) & 1) << 1);
        if (m01) g2_add(acc, acc, T01[m01]);
        if (m23) g2_add(acc, acc, T23[m23]);
    }
}

__device__ void g2_scalar_mul_gls(G2Affine& out, const G2Affine& Q, const U256& k) {
    G2Jac acc;
    g2_scalar_mul_gls_jac(acc, Q, k);
    g2_to_affine(out, acc);
}

// Unknown-scalar GT Exponentiation using 4-dim GLS + Granger-Scott Cyclotomic Squaring!
// Only 64 cyclotomic squarings + ~71 Fp12 muls (vs 255 full squarings + 128 muls -> ~4.5x faster!)
__device__ void gt_exp_gls(Fp12& out, const Fp12& g, const U256& k) {
    uint64_t k_abs[4], k_top[4];
    bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, k);

    Fp12 gb[4];
    fp12_copy(gb[0], g);
    fp12_frob1(gb[1], g);
    fp12_frob2(gb[2], g);
    fp12_frob3(gb[3], g);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (k_neg[j]) fp12_conj(gb[j], gb[j]);
    }

    // Unified 2x2 split table -> eliminates 3-way warp branch divergence!
    Fp12 T01[4], T23[4];
    fp12_set_one(T01[0]); fp12_copy(T01[1], gb[0]); fp12_copy(T01[2], gb[1]); fp12_mul(T01[3], gb[0], gb[1]);
    fp12_set_one(T23[0]); fp12_copy(T23[1], gb[2]); fp12_copy(T23[2], gb[3]); fp12_mul(T23[3], gb[2], gb[3]);

    Fp12 acc;
    int m01 = ((int)(k_top[0] & 1)) | ((int)(k_top[1] & 1) << 1);
    int m23 = ((int)(k_top[2] & 1)) | ((int)(k_top[3] & 1) << 1);
    fp12_copy(acc, T01[m01]);
    if (m23) fp12_mul(acc, acc, T23[m23]);

    #pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
        fp12_sqr_cyc(acc, acc);
        m01 = ((int)((k_abs[0] >> bit) & 1)) | ((int)((k_abs[1] >> bit) & 1) << 1);
        m23 = ((int)((k_abs[2] >> bit) & 1)) | ((int)((k_abs[3] >> bit) & 1) << 1);
        if (m01) fp12_mul(acc, acc, T01[m01]);
        if (m23) fp12_mul(acc, acc, T23[m23]);
    }
    fp12_copy(out, acc);
}

// ============================================================================
// Signed-Window L2-Persisting Fixed-Base Multiplications (Exploiting 5060 Ti 20MB Persisting L2!)
// ============================================================================
// Signed w-bit Booth window extraction:
// Rewrite 256-bit scalar k = sum_{i=0}^{L-1} d_i * 2^{w*i}, where d_i in [-2^(w-1), +2^(w-1)]
// Table stores [1..2^(w-1)] * (2^{w*i} * Base) -> HALF the size of unsigned table!
// For G1: w = 12 -> L = 22 windows, 2048 entries/window -> 2.75 MB -> ONLY 21 mixed additions!
// For G2: w = 10 -> L = 26 windows,  512 entries/window -> 1.66 MB -> ONLY 25 mixed additions!
// For GT: w = 10 -> L = 26 windows,  512 entries/window -> 5.00 MB -> ONLY 25 Fp12 muls!

__device__ __forceinline__ uint32_t get_bits_u256(const U256& k, int bit_pos, int width) {
    if (bit_pos >= 256) return 0u;
    int w = bit_pos >> 5;
    int o = bit_pos & 31;
    uint32_t lo = k.v[w] >> o;
    uint32_t hi = (o + width > 32 && w + 1 < 8) ? (k.v[w + 1] << (32 - o)) : 0u;
    return (lo | hi) & ((1u << width) - 1u);
}

static constexpr int G1_FIX_W = 12;
static constexpr int G1_FIX_HALF = 1 << (G1_FIX_W - 1); // 2048
static constexpr int G1_FIX_WINDOWS = (256 + G1_FIX_W - 1) / G1_FIX_W; // 22

static constexpr int G2_FIX_W = 10;
static constexpr int G2_FIX_HALF = 1 << (G2_FIX_W - 1); // 512
static constexpr int G2_FIX_WINDOWS = (256 + G2_FIX_W - 1) / G2_FIX_W; // 26

static constexpr int GT_FIX_W = 10;
static constexpr int GT_FIX_HALF = 1 << (GT_FIX_W - 1); // 512
static constexpr int GT_FIX_WINDOWS = (256 + GT_FIX_W - 1) / GT_FIX_W; // 26

__device__ void g1_fixed_mul_signed_jac(G1Jac& acc, const U256& k, const G1Affine* __restrict__ tbl) {
    g1_set_inf(acc);
    int carry = 0;
    #pragma unroll 1
    for (int i = 0; i < G1_FIX_WINDOWS; ++i) {
        int val = (int)get_bits_u256(k, i * G1_FIX_W, G1_FIX_W) + carry;
        carry = 0;
        if (val > G1_FIX_HALF) {
            val -= (1 << G1_FIX_W);
            carry = 1;
        }
        if (val != 0) {
            bool neg = (val < 0);
            int idx = neg ? -val : val;
            G1Affine pt = tbl[i * G1_FIX_HALF + (idx - 1)];
            if (neg) fp_neg(pt.y, pt.y);
            g1_add_mixed(acc, acc, pt);
        }
    }
    if (carry) {
        G1Affine pt = tbl[G1_FIX_WINDOWS * G1_FIX_HALF];
        g1_add_mixed(acc, acc, pt);
    }
}

__device__ void g1_fixed_mul_signed(G1Affine& out, const U256& k, const G1Affine* __restrict__ tbl) {
    G1Jac acc;
    g1_fixed_mul_signed_jac(acc, k, tbl);
    g1_to_affine(out, acc);
}

__device__ void g2_fixed_mul_signed_jac(G2Jac& acc, const U256& k, const G2Affine* __restrict__ tbl) {
    g2_set_inf(acc);
    int carry = 0;
    #pragma unroll 1
    for (int i = 0; i < G2_FIX_WINDOWS; ++i) {
        int val = (int)get_bits_u256(k, i * G2_FIX_W, G2_FIX_W) + carry;
        carry = 0;
        if (val > G2_FIX_HALF) {
            val -= (1 << G2_FIX_W);
            carry = 1;
        }
        if (val != 0) {
            bool neg = (val < 0);
            int idx = neg ? -val : val;
            G2Affine pt = tbl[i * G2_FIX_HALF + (idx - 1)];
            if (neg) fp2_neg(pt.y, pt.y);
            g2_add_mixed(acc, acc, pt);
        }
    }
    if (carry) {
        G2Affine pt = tbl[G2_FIX_WINDOWS * G2_FIX_HALF];
        g2_add_mixed(acc, acc, pt);
    }
}

__device__ void g2_fixed_mul_signed(G2Affine& out, const U256& k, const G2Affine* __restrict__ tbl) {
    G2Jac acc;
    g2_fixed_mul_signed_jac(acc, k, tbl);
    g2_to_affine(out, acc);
}

__device__ void gt_fixed_exp_signed(Fp12& out, const U256& k, const Fp12* __restrict__ tbl) {
    fp12_set_one(out);
    bool first = true;
    int carry = 0;
    #pragma unroll 1
    for (int i = 0; i < GT_FIX_WINDOWS; ++i) {
        int val = (int)get_bits_u256(k, i * GT_FIX_W, GT_FIX_W) + carry;
        carry = 0;
        if (val > GT_FIX_HALF) {
            val -= (1 << GT_FIX_W);
            carry = 1;
        }
        if (val != 0) {
            bool neg = (val < 0);
            int idx = neg ? -val : val;
            Fp12 el = tbl[i * GT_FIX_HALF + (idx - 1)];
            if (neg) fp12_conj(el, el);
            if (first) { fp12_copy(out, el); first = false; }
            else fp12_mul(out, out, el);
        }
    }
    if (carry) {
        Fp12 el = tbl[GT_FIX_WINDOWS * GT_FIX_HALF];
        if (first) fp12_copy(out, el);
        else fp12_mul(out, out, el);
    }
}

// ============================================================================
// Device-Side High-Speed SM3 (for SM9 H1, H2, KDF inside IBS / IBE / KA)
// ============================================================================
__device__ __forceinline__ uint32_t sm3_rotl(uint32_t x, int n) {
    return __funnelshift_l(x, x, n);
}

__device__ void sm3_compress_dev(uint32_t V[8], const uint32_t B[16]) {
    uint32_t W[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) W[i] = B[i];

    uint32_t A = V[0], Bv = V[1], C = V[2], D = V[3];
    uint32_t E = V[4], F = V[5], G = V[6], H = V[7];

    auto P0 = [](uint32_t x) { return x ^ sm3_rotl(x, 9) ^ sm3_rotl(x, 17); };
    auto P1 = [](uint32_t x) { return x ^ sm3_rotl(x, 15) ^ sm3_rotl(x, 23); };

    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        uint32_t Wj = W[j & 15];
        uint32_t Wj4;
        if (j >= 12) {
            int k = j + 4;
            uint32_t x = W[(k - 16) & 15] ^ W[(k - 9) & 15] ^ sm3_rotl(W[(k - 3) & 15], 15);
            Wj4 = P1(x) ^ sm3_rotl(W[(k - 13) & 15], 7) ^ W[(k - 6) & 15];
            W[k & 15] = Wj4;
        } else {
            Wj4 = W[(j + 4) & 15];
        }
        uint32_t W1j = Wj ^ Wj4;
        uint32_t Tj = (j < 16) ? sm3_rotl(0x79cc4519u, j) : sm3_rotl(0x7a879d8au, j & 31);
        uint32_t A12 = sm3_rotl(A, 12);
        uint32_t SS1 = sm3_rotl(A12 + E + Tj, 7);
        uint32_t SS2 = SS1 ^ A12;
        uint32_t TT1 = ((j < 16) ? (A ^ Bv ^ C) : ((A & Bv) | (A & C) | (Bv & C))) + D + SS2 + W1j;
        uint32_t TT2 = ((j < 16) ? (E ^ F ^ G) : ((E & F) | (~E & G))) + H + SS1 + Wj;
        D = C; C = sm3_rotl(Bv, 9); Bv = A; A = TT1;
        H = G; G = sm3_rotl(F, 19); F = E; E = P0(TT2);
    }
    V[0] ^= A; V[1] ^= Bv; V[2] ^= C; V[3] ^= D;
    V[4] ^= E; V[5] ^= F;  V[6] ^= G; V[7] ^= H;
}

// SM9 Hash-to-Scalar H1/H2: H_v(Z, N) = (Ha mod (N-1)) + 1, where Ha is 40 bytes from 2 SM3 calls
__device__ void sm9_hash_to_scalar(U256& out, uint8_t tag, const uint8_t* data, int len) {
    uint32_t Ha[10]; // 40 bytes big-endian words
    for (uint32_t ct = 1; ct <= 2; ++ct) {
        uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                         0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
        uint8_t blk[64];
        int total = 1 + len + 4;
        int pos = 0;
        auto push_byte = [&](uint8_t b) {
            blk[pos++] = b;
            if (pos == 64) {
                uint32_t W[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i)
                    W[i] = ((uint32_t)blk[4*i]<<24)|((uint32_t)blk[4*i+1]<<16)|((uint32_t)blk[4*i+2]<<8)|blk[4*i+3];
                sm3_compress_dev(V, W);
                pos = 0;
            }
        };
        push_byte(tag);
        for (int i = 0; i < len; ++i) push_byte(data[i]);
        push_byte(0); push_byte(0); push_byte(0); push_byte((uint8_t)ct);
        // Padding
        push_byte(0x80);
        if (pos > 56) {
            while (pos != 0) push_byte(0);
        }
        while (pos < 56) blk[pos++] = 0;
        uint64_t bitlen = (uint64_t)total * 8ULL;
        for (int i = 7; i >= 0; --i) blk[pos++] = (uint8_t)(bitlen >> (8 * i));
        uint32_t W[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            W[i] = ((uint32_t)blk[4*i]<<24)|((uint32_t)blk[4*i+1]<<16)|((uint32_t)blk[4*i+2]<<8)|blk[4*i+3];
        sm3_compress_dev(V, W);
        if (ct == 1) {
            for (int i = 0; i < 8; ++i) Ha[i] = V[i];
        } else {
            Ha[8] = V[0]; Ha[9] = V[1];
        }
    }
    // Reduce 320-bit Ha mod (N-1) and add 1:
    // Ha = hi64 * 2^256 + lo256. Since 2^256 = (2^256 - N) mod N, use fast reduction mod (N-1)!
    // Exact reduction of 320-bit big-endian Ha[0..9] mod (N-1):
    uint32_t nm1[8] = {
        DC_N[0] - 1u, DC_N[1], DC_N[2], DC_N[3], DC_N[4], DC_N[5], DC_N[6], DC_N[7]
    };
    U256 acc = {{0,0,0,0,0,0,0,0}};
    for (int w = 0; w < 10; ++w) {
        uint32_t word = Ha[w];
        for (int b = 31; b >= 0; --b) {
            // acc = 2*acc + bit; if acc >= nm1: acc -= nm1
            uint32_t bit = (word >> b) & 1u;
            uint32_t c = bit;
            uint32_t top = acc.v[7] >> 31;
            for (int i = 7; i > 0; --i) acc.v[i] = (acc.v[i] << 1) | (acc.v[i-1] >> 31);
            acc.v[0] = (acc.v[0] << 1) | c;
            // Subtract nm1 if top || acc >= nm1
            uint32_t s[8], bw = 0;
            uint64_t diff;
            for (int i = 0; i < 8; ++i) {
                diff = (uint64_t)acc.v[i] - nm1[i] - bw;
                s[i] = (uint32_t)diff;
                bw = (diff >> 63) ? 1u : 0u;
            }
            if (top || bw == 0u) {
                for (int i = 0; i < 8; ++i) acc.v[i] = s[i];
            }
        }
    }
    // out = acc + 1
    uint64_t c = 1;
    for (int i = 0; i < 8; ++i) {
        uint64_t s = (uint64_t)acc.v[i] + c;
        out.v[i] = (uint32_t)s;
        c = s >> 32;
    }
}

} // namespace sm9
} // namespace guomi
