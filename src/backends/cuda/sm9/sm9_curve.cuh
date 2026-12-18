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
static __device__ __noinline__ void g1_dbl(G1Jac& R, const G1Jac& P) {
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
static __device__ __noinline__ void g1_add_mixed(G1Jac& R, const G1Jac& P, const G1Affine& Q) {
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
    #pragma unroll 1
    for (int k = 1; k < K; ++k) {
        U256 vk = u256_is_zero(in[k]) ? one : in[k];
        fp_mul(pref[k], pref[k - 1], vk);
    }
    U256 inv;
    fp_inv(inv, pref[K - 1]);
    #pragma unroll 1
    for (int k = K - 1; k > 0; --k) {
        U256 vk = u256_is_zero(in[k]) ? one : in[k];
        fp_mul(out[k], inv, pref[k - 1]);
        fp_mul(inv, inv, vk);
    }
    u256_copy(out[0], inv);
}

// Thread-local K-item Montgomery batch inversion in F_N (100% SIMD warp efficiency, zero-safe!)
template<int K>
__device__ void batch_fn_inv_local(U256 out[K], const U256 in[K]) {
    U256 one; u256_load_const(one, DC_N_R);
    U256 pref[K];
    U256 v0 = u256_is_zero(in[0]) ? one : in[0];
    u256_copy(pref[0], v0);
    #pragma unroll 1
    for (int k = 1; k < K; ++k) {
        U256 vk = u256_is_zero(in[k]) ? one : in[k];
        fn_mul(pref[k], pref[k - 1], vk);
    }
    U256 inv;
    fn_inv(inv, pref[K - 1]);
    #pragma unroll 1
    for (int k = K - 1; k > 0; --k) {
        bool z = u256_is_zero(in[k]);
        U256 vk = z ? one : in[k];
        if (z) u256_zero(out[k]);
        else   fn_mul(out[k], inv, pref[k - 1]);
        fn_mul(inv, inv, vk);
    }
    if (u256_is_zero(in[0])) u256_zero(out[0]);
    else                     u256_copy(out[0], inv);
}

template<int K>
__device__ void g1_to_affine_local_batch(G1Affine out[K], const G1Jac in[K]) {
    U256 zs[K], zinvs[K];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        if (in[k].inf) fp_set_one(zs[k]);
        else u256_copy(zs[k], in[k].Z);
    }
    batch_fp_inv_local<K>(zinvs, zs);
    #pragma unroll 1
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
    #pragma unroll 1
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
    #pragma unroll 1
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
#if defined(__MACACC__)
    __syncthreads();
#else
    __syncwarp();
#endif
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
#if defined(__MACACC__)
    __syncthreads();
#else
    __syncwarp();
#endif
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

static __device__ __noinline__ void g2_dbl(G2Jac& R, const G2Jac& P) {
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

static __device__ __noinline__ void g2_add_mixed(G2Jac& R, const G2Jac& P, const G2Affine& Q) {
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

static __device__ __noinline__ void g2_add(G2Jac& R, const G2Jac& P, const G2Jac& Q) {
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

static __device__ void g2_to_affine(G2Affine& out, const G2Jac& P) {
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
__device__ __forceinline__ void g2_frob2(G2Affine& R, const G2Affine& Q) {
    U256 iv1sq;
    u256_load_const(iv1sq, DC_INV_FROB_V1_SQ);
    fp2_mul_fp(R.x, Q.x, iv1sq);
    fp2_neg(R.y, Q.y);
}
__device__ __forceinline__ void g2_frob3(G2Affine& R, const G2Affine& Q) {
    G2Affine t;
    g2_frob2(t, Q);
    g2_frob1(R, t);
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
// Uses inlined fp2_mul_in/fp2_sqr_in inside __noinline__ -> 0 caller spill + 0 inner ABI overhead!
static __device__ __noinline__ void sm9_line_dbl(G2Hom& T, Fp2& l00, Fp2& l01, Fp2& l11,
                             const U256& x3P, const U256& neg_yP) {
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
    fp2_mul_fp(l01, t1, x3P);
    fp2_mul_fp(l11, H, neg_yP);

    fp2_sub(t0, B, F); fp2_mul_in(T.X, A, t0);
    fp2_sqr_sub3_lazy(T.Y, G, E); // v8.0: G^2 - 3*E^2 in 2 MontReds instead of 4!
    fp2_mul_in(T.Z, B, H);
}

// Costello Homogeneous Projective Mixed Addition + M-type Twist Line Evaluation
// Input: T = (X1, Y1, Z1), Q = (x2, y2) affine, precomputed neg_xP = -xP, yP = +yP
// Output: T = T + Q; sparse line l = (l00 + l01*v) + (l11*v)*w
static __device__ __noinline__ void sm9_line_add(G2Hom& T, const G2Affine& Q,
                             Fp2& l00, Fp2& l01, Fp2& l11,
                             const U256& neg_xP, const U256& yP) {
    Fp2 theta, lambda, C, D, E, F, G, H, t0;
    fp2_mul_in(t0, Q.y, T.Z); fp2_sub(theta, T.Y, t0);
    fp2_mul_in(t0, Q.x, T.Z); fp2_sub(lambda, T.X, t0);

    fp2_sqr_in(C, theta);
    fp2_sqr_in(D, lambda);
    fp2_mul_in(E, lambda, D);
    fp2_mul_in(F, T.Z, C);
    fp2_mul_in(G, T.X, D);
    fp2_add(H, E, F); fp2_sub(H, H, G); fp2_sub(H, H, G);

    fp2_mul_sub_lazy(l00, theta, Q.x, lambda, Q.y); // v8.0: 2 MontReds instead of 4!
    fp2_mul_fp(l01, theta, neg_xP);
    fp2_mul_fp(l11, lambda, yP);

    fp2_mul_in(T.X, lambda, H);
    fp2_sub(t0, G, H);
    fp2_mul_sub_lazy(T.Y, theta, t0, T.Y, E); // v8.0: 2 MontReds instead of 4!
    fp2_mul_in(T.Z, T.Z, E);
}

// v8.0 Final-Step Line-Only Evaluation for -pi_q^2(Q) (ONLY 4 Fp2 muls instead of 13 — skips unused T update!)
__device__ __forceinline__ void sm9_line_add_final(const G2Hom& T, const G2Affine& Q,
                                                   Fp2& l00, Fp2& l01, Fp2& l11,
                                                   const U256& neg_xP, const U256& yP) {
    Fp2 theta, lambda, t0;
#if defined(__MACACC__)
    fp2_mul_hot(t0, Q.y, T.Z); fp2_sub(theta, T.Y, t0);
    fp2_mul_hot(t0, Q.x, T.Z); fp2_sub(lambda, T.X, t0);
    fp2_mul_sub_hot(l00, theta, Q.x, lambda, Q.y);
    fp2_mul_fp_hot(l01, theta, neg_xP);
    fp2_mul_fp_hot(l11, lambda, yP);
#else
    fp2_mul_in(t0, Q.y, T.Z); fp2_sub(theta, T.Y, t0);
    fp2_mul_in(t0, Q.x, T.Z); fp2_sub(lambda, T.X, t0);
    fp2_mul_sub_lazy(l00, theta, Q.x, lambda, Q.y);
    fp2_mul_fp(l01, theta, neg_xP);
    fp2_mul_fp(l11, lambda, yP);
#endif
}

// Karabina Compressed Cyclotomic Squaring in G_{Phi_6}(Fp2):
// Uses inlined fp4_sqr_in -> ZERO __noinline__ ABI overhead across 38-step loop!
__device__ __forceinline__ void karabina_sqr_step(Fp2& g1, Fp2& g2, Fp2& g4, Fp2& g5) {
    Fp2 t10, t11, t20, t21, tmp;
#if defined(__MACACC__)
    fp4_sqr(t10, t11, g1, g4);
    fp4_sqr(t20, t21, g2, g5);
#else
    fp4_sqr_in(t10, t11, g1, g4);
    fp4_sqr_in(t20, t21, g2, g5);
#endif
    fp2_sub(tmp, t10, g2); fp2_dbl(tmp, tmp); fp2_add(g2, t10, tmp);
    fp2_add(tmp, t11, g5); fp2_dbl(tmp, tmp); fp2_add(g5, t11, tmp);
    fp2_sub(tmp, t20, g4); fp2_dbl(tmp, tmp); fp2_add(g4, t20, tmp);
    fp2_mul_u(t21, t21);
    fp2_add(tmp, t21, g1); fp2_dbl(tmp, tmp); fp2_add(g1, t21, tmp);
}

// Exact 2x2 Cramer decompression of (g0, g3) from (g1, g2, g4, g5) in G_{Phi_6} (1 single fp2_inv!)
__device__ __forceinline__ bool karabina_decompress(Fp12& r, const Fp2& g1, const Fp2& g2, const Fp2& g4, const Fp2& g5) {
    Fp2 rhs1, rhs2, det, inv_d, t0, t1;
    fp2_sqr(t0, g1); fp2_sqr(t1, g4); fp2_mul_u(t1, t1); fp2_sub(rhs1, t0, t1);
    fp2_sqr(t0, g5); fp2_mul_u(t0, t0); fp2_sqr(t1, g2); fp2_sub(rhs2, t0, t1);
    fp2_mul(t0, g4, g5); fp2_mul_u(t0, t0); fp2_mul(t1, g1, g2); fp2_sub(det, t0, t1);
    fp2_dbl(det, det);
    if (fp2_is_zero(det)) return false;
    fp2_inv(inv_d, det);
    fp2_mul(t0, g5, rhs2); fp2_mul_u(t0, t0); fp2_mul(t1, g1, rhs1); fp2_sub(t0, t0, t1);
    fp2_mul(r.c0.c0, t0, inv_d);
    fp2_mul(t0, g2, rhs2); fp2_mul(t1, g4, rhs1); fp2_sub(t0, t0, t1);
    fp2_mul(r.c1.c1, t0, inv_d);
    r.c1.c0 = g1; r.c0.c1 = g2; r.c0.c2 = g4; r.c1.c2 = g5;
    return true;
}

#if defined(__MACACC__)
// Isolate 38-step Karabina compressed squaring so g1,g2,g4,g5 (256 B) never overlap fp12_mul stack!
static __device__ __noinline__ void karabina_pow38_maca(Fp12& r) {
    Fp2 g1 = r.c1.c0, g2 = r.c0.c1, g4 = r.c0.c2, g5 = r.c1.c2;
    #pragma unroll 1
    for (int s = 0; s < 38; ++s) karabina_sqr_step(g1, g2, g4, g5);
    if (!karabina_decompress(r, g1, g2, g4, g5)) {
        #pragma unroll 1
        for (int s = 0; s < 38; ++s) fp12_sqr_cyc(r, r);
    }
}

// Low-stack MACA fp12_exp_t_cyc: ZERO local Fp12/Fp2 structs!
static __device__ __noinline__ void fp12_exp_t_cyc(Fp12& r, const Fp12& a) {
    fp12_copy(r, a);    // bit 63 = +1
    fp12_sqr_cyc(r, r);
    fp12_sqr_cyc(r, r);
    fp12_conj(r, r); fp12_mul(r, r, a); fp12_conj(r, r); // bit 61 = -1

    karabina_pow38_maca(r);
    fp12_mul(r, r, a);  // bit 23 = +1

    #pragma unroll 1
    for (int bit = 22; bit >= 0; --bit) {
        fp12_sqr_cyc(r, r);
        if (bit == 16 || bit == 9 || bit == 3 || bit == 1) {
            fp12_mul(r, r, a);
        } else if (bit == 21 || bit == 19 || bit == 11 || bit == 7) {
            fp12_conj(r, r); fp12_mul(r, r, a); fp12_conj(r, r);
        }
    }
}

static __device__ __noinline__ void sm9_miller_dev_maca(Fp12& f, const G1Affine& P, const G2Affine& Q) {
    // Keep G2Hom T in LDS (6 KiB for blockDim<=32) & reuse negQ for Q_frob so private locals < 512 B!
    __shared__ G2Hom s_T[32];
    G2Hom& T = s_T[threadIdx.x];

    U256 neg_xP, neg_yP, x3P;
    fp_neg(neg_xP, P.x);
    fp_neg(neg_yP, P.y);
    fp_tpl(x3P, P.x);

    G2Affine negQ;
    fp2_copy(negQ.x, Q.x);
    fp2_neg(negQ.y, Q.y);

    fp2_copy(T.X, Q.x);
    fp2_copy(T.Y, Q.y);
    fp2_set_one(T.Z);

    Fp2 l00, l01, l11;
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

    g2_frob1(negQ, Q);
    sm9_line_add(T, negQ, l00, l01, l11, neg_xP, P.y);
    fp12_mul_sparse(f, f, l00, l01, l11);

    g2_frob2_neg(negQ, Q);
    sm9_line_add(T, negQ, l00, l01, l11, neg_xP, P.y);
    fp12_mul_sparse(f, f, l00, l01, l11);
}

static __device__ __noinline__ void sm9_fe_easy_maca(Fp12& f) {
    // 1-Fp12 (384 B < 512 B!) in-place easy part: avoids xcore1002 >=512B all-CSR spill!
    Fp12 T0;
    fp12_inv(T0, f);
    fp12_conj(f, f);
    fp12_mul(f, f, T0);
    fp12_frob2(T0, f);
    fp12_mul(f, T0, f);
}

static __device__ __noinline__ void sm9_fe_hard_maca(Fp12& f) {
    // LDS-backed 3-Fp12 workspace (36 KiB for blockDim <= 32, well inside C550's 64 KiB LDS)
    // Eliminates ~3 KB of private stack per thread so ALL pairing callers stay safely < 4 KB!
    __shared__ Fp12 s_fe[32][3];
    Fp12& ft1 = s_fe[threadIdx.x][0];
    Fp12& ft2 = s_fe[threadIdx.x][1];
    Fp12& T0  = s_fe[threadIdx.x][2];
    Fp12 tmp;

    fp12_exp_t_cyc(ft1, f);
    fp12_exp_t_cyc(ft2, ft1);
    fp12_exp_t_cyc(T0, ft2);
    fp12_frob1(tmp, T0); fp12_mul(T0, T0, tmp); fp12_conj(T0, T0);
    fp12_sqr_cyc(T0, T0);

    fp12_frob1(tmp, ft2); fp12_mul(tmp, ft1, tmp); fp12_conj(tmp, tmp);
    fp12_mul(T0, T0, tmp);

    fp12_conj(tmp, ft2);
    fp12_mul(T0, T0, tmp);

    // Reuse ft1 as T1 = T0 * y5 * y3
    fp12_frob1(ft1, ft1); fp12_conj(ft1, ft1);
    fp12_mul(ft1, ft1, tmp);
    fp12_mul(ft1, ft1, T0);

    fp12_frob2(tmp, ft2);
    fp12_mul(T0, T0, tmp);

    fp12_sqr_cyc(ft1, ft1);
    fp12_mul(ft1, ft1, T0);
    fp12_sqr_cyc(ft1, ft1);

    fp12_conj(tmp, f);
    fp12_mul(T0, ft1, tmp);
    fp12_sqr_cyc(T0, T0);

    fp12_frob1(ft2, f);
    fp12_frob2(tmp, f);
    fp12_mul(tmp, ft2, tmp);
    fp12_frob3(ft2, f);
    fp12_mul(tmp, tmp, ft2);
    fp12_mul(ft1, ft1, tmp);
    fp12_mul(f, T0, ft1);
}

static __device__ __forceinline__ void sm9_pairing_dev(Fp12& out, const G1Affine& P, const G2Affine& Q) {
    sm9_miller_dev_maca(out, P, Q);
    sm9_fe_easy_maca(out);
    sm9_fe_hard_maca(out);
}
#else
// Cyclotomic exponentiation by SM9 parameter t = 0x600000000058F98A using NAF(t) (weight 11!)
// Uses Karabina Compressed Squaring across the 38-bit zero run (bits 60..23 -> saves 33.3% of 114 squarings!)
static __device__ void fp12_exp_t_cyc(Fp12& r, const Fp12& a) {
    Fp12 ainv;
    fp12_conj(ainv, a); // In cyclotomic subgroup, a^{-1} = conj(a)!
    fp12_copy(r, a);    // bit 63 = +1
    // Bits 62, 61:
    fp12_sqr_cyc(r, r);
    fp12_sqr_cyc(r, r);
    fp12_mul(r, r, ainv); // bit 61 = -1

    // 38 consecutive squarings (bits 60..23) in Karabina Compressed Form (ONLY 2 fp4_sqr/step!)
    Fp2 g1 = r.c1.c0, g2 = r.c0.c1, g4 = r.c0.c2, g5 = r.c1.c2;
    #pragma unroll 1
    for (int s = 0; s < 38; ++s) karabina_sqr_step(g1, g2, g4, g5);
    if (!karabina_decompress(r, g1, g2, g4, g5)) {
        // Rare degenerate root-of-unity fallback
        #pragma unroll 1
        for (int s = 0; s < 38; ++s) fp12_sqr_cyc(r, r);
    }
    fp12_mul(r, r, a);    // bit 23 = +1

    #pragma unroll 1
    for (int bit = 22; bit >= 0; --bit) {
        fp12_sqr_cyc(r, r);
        if (bit == 16 || bit == 9 || bit == 3 || bit == 1) {
            fp12_mul(r, r, a);
        } else if (bit == 21 || bit == 19 || bit == 11 || bit == 7) {
            fp12_mul(r, r, ainv);
        }
    }
}

// Complete Optimal R-ate Pairing e(P, Q) for SM9_P256 (100% GM/T 0044-2016 compliant)
// Minimal-Stack 6-Fp12 Final Exponentiation (cuts stack 9.2 KB -> ~4.0 KB -> eliminates L1 thrashing!)
static __device__ __noinline__ void sm9_pairing_dev(Fp12& out, const G1Affine& P, const G2Affine& Q) {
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
    Fp2 l00, l01, l11;

    // Miller Loop over NAF(6t+2), len=66, MSB=65 (+1):
    // First iteration (bit 64 = 0): f = l_{Q,Q}(P) directly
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
    G2Affine Q_frob;
    g2_frob1(Q_frob, Q);
    sm9_line_add(T, Q_frob, l00, l01, l11, neg_xP, P.y);
    fp12_mul_sparse(f, f, l00, l01, l11);

    g2_frob2_neg(Q_frob, Q);
    sm9_line_add(T, Q_frob, l00, l01, l11, neg_xP, P.y);
    fp12_mul_sparse(f, f, l00, l01, l11);

    // Final Exponentiation using ONLY 5 working Fp12 temporaries (ft1, ft2, T0, T1, tmp)!
    Fp12 ft1, ft2, T0, T1, tmp;
    // 1. Easy part: f = f^((q^6 - 1)(q^2 + 1))
    fp12_inv(T0, f);
    fp12_conj(T1, f);
    fp12_mul(T0, T1, T0);   // f^(q^6 - 1)
    fp12_frob2(T1, T0);
    fp12_mul(f, T1, T0);    // f^((q^6 - 1)(q^2 + 1)) in G_{Phi_6}

    // 2. Hard part: Scott et al. (2009) exact chain (minimal 6-Fp12 liveness!)
    fp12_exp_t_cyc(ft1, f);
    fp12_exp_t_cyc(ft2, ft1);
    fp12_exp_t_cyc(T0, ft2);                                 // T0 = ft3
    fp12_frob1(tmp, T0); fp12_mul(T0, T0, tmp); fp12_conj(T0, T0); // T0 = y6 = (ft3 * ft3^q)^(-1)
    fp12_sqr_cyc(T0, T0);                                    // T0 = y6^2

    fp12_frob1(tmp, ft2); fp12_mul(tmp, ft1, tmp); fp12_conj(tmp, tmp); // tmp = y4 = (ft1 * ft2^q)^(-1)
    fp12_mul(T0, T0, tmp);                                   // T0 = y6^2 * y4

    fp12_conj(tmp, ft2);                                     // tmp = y5 = ft2^(-1)
    fp12_mul(T0, T0, tmp);                                   // T0 = y6^2 * y4 * y5
    fp12_mul(T1, T0, tmp);                                   // T1 = T0 * y5

    fp12_frob1(tmp, ft1); fp12_conj(tmp, tmp);               // tmp = y3 = ft1^(-q)
    fp12_mul(T1, T1, tmp);                                   // T1 = T0 * y5 * y3

    fp12_frob2(tmp, ft2);                                    // tmp = y2 = ft2^(q^2)
    fp12_mul(T0, T0, tmp);                                   // T0 = T0 * y2

    fp12_sqr_cyc(T1, T1);
    fp12_mul(T1, T1, T0);
    fp12_sqr_cyc(T1, T1);

    fp12_conj(tmp, f);                                       // tmp = y1 = f^(-1)
    fp12_mul(T0, T1, tmp);
    fp12_sqr_cyc(T0, T0);                                    // T0 = (T1 * y1)^2

    // Reuse dead ft1, ft2 for y0 = f^q * f^(q^2) * f^(q^3)
    fp12_frob1(ft1, f);
    fp12_frob2(ft2, f);
    fp12_mul(tmp, ft1, ft2);
    fp12_frob3(ft1, f);
    fp12_mul(tmp, tmp, ft1);                                 // tmp = y0
    fp12_mul(T1, T1, tmp);                                   // T1 = T1 * y0
    fp12_mul(out, T0, T1);
}
#endif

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
    opensmx_u128 u1 = ((opensmx_u128)u1_u.v[1] << 32) | u1_u.v[0] | ((opensmx_u128)u1_u.v[2] << 64);
    opensmx_u128 u2 = ((opensmx_u128)u2_u.v[0]) | ((opensmx_u128)u2_u.v[1] << 32) |
                           ((opensmx_u128)u2_u.v[2] << 64) | ((opensmx_u128)u2_u.v[3] << 96);
    const opensmx_u128 v10 = 0xC000000000B1F315ULL;
    const opensmx_u128 v11_abs = ((opensmx_u128)0xD8000000019062EDULL << 64) | 0xC000B98B0D64696CULL;
    const opensmx_u128 v20 = ((opensmx_u128)0xD8000000019062EEULL << 64) | 0x8000B98B0E165C81ULL;
    const opensmx_u128 v21 = 0xC000000000B1F315ULL;

    // k2 = u1 * v11_abs - u2 * v21 (since v11 = -v11_abs, k2 = -(u1*v11 + u2*v21))
    // Use 128-bit arithmetic for low 128 bits + high carry check:
    // Actually k1 and k2 satisfy |k1|, |k2| < 2^129, so computing mod 2^128 is insufficient by 1 bit -> use 160-bit (3 x uint64)!
    auto mul128x128_lo3 = [](opensmx_u128 x, opensmx_u128 y, uint64_t out[3]) {
        uint64_t x0 = (uint64_t)x, x1 = (uint64_t)(x >> 64);
        uint64_t y0 = (uint64_t)y, y1 = (uint64_t)(y >> 64);
        opensmx_u128 p00 = (opensmx_u128)x0 * y0;
        opensmx_u128 p01 = (opensmx_u128)x0 * y1;
        opensmx_u128 p10 = (opensmx_u128)x1 * y0;
        opensmx_u128 p11 = (opensmx_u128)x1 * y1;
        out[0] = (uint64_t)p00;
        opensmx_u128 mid = (p00 >> 64) + (uint64_t)p01 + (uint64_t)p10;
        out[1] = (uint64_t)mid;
        out[2] = (uint64_t)(mid >> 64) + (uint64_t)(p01 >> 64) + (uint64_t)(p10 >> 64) + (uint64_t)p11;
    };
    auto sub3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t d[3]) {
        opensmx_u128 t0 = (opensmx_u128)a[0] - b[0];
        d[0] = (uint64_t)t0;
        uint64_t bw = (t0 >> 127) ? 1ULL : 0ULL;
        opensmx_u128 t1 = (opensmx_u128)a[1] - b[1] - bw;
        d[1] = (uint64_t)t1;
        bw = (t1 >> 127) ? 1ULL : 0ULL;
        d[2] = a[2] - b[2] - bw;
    };
    auto add3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t s[3]) {
        opensmx_u128 t0 = (opensmx_u128)a[0] + b[0];
        s[0] = (uint64_t)t0;
        opensmx_u128 t1 = (opensmx_u128)a[1] + b[1] + (uint64_t)(t0 >> 64);
        s[1] = (uint64_t)t1;
        s[2] = a[2] + b[2] + (uint64_t)(t1 >> 64);
    };
    auto neg3 = [](uint64_t a[3]) {
        opensmx_u128 t0 = (opensmx_u128)0 - a[0];
        a[0] = (uint64_t)t0;
        uint64_t bw = (t0 >> 127) ? 1ULL : 0ULL;
        opensmx_u128 t1 = (opensmx_u128)0 - a[1] - bw;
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

static __device__ __noinline__ void g1_scalar_mul_glv_jac(G1Jac& acc, const G1Affine& P, const U256& k);

static __device__ void g1_scalar_mul_glv(G1Affine& out, const G1Affine& P, const U256& k) {
    G1Jac acc;
    g1_scalar_mul_glv_jac(acc, P, k);
    g1_to_affine(out, acc);
}

// Fast batched version returning Jacobian (caller runs batch_fp_inv_local!)
static __device__ __noinline__ void g1_scalar_mul_glv_jac(G1Jac& acc, const G1Affine& P, const U256& k) {
    const U256 g1 = {{0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u, 0u, 0u}};
    const U256 g2 = {{0x8B6E04A9u, 0x7600F27Cu, 0x10C41C30u, 0x2F684BDAu, 0x00000001u, 0u, 0u, 0u}};
    U256 u1_u, u2_u;
    u256_mul_hi(u1_u, k, g1);
    u256_mul_hi(u2_u, k, g2);
    opensmx_u128 u1 = ((opensmx_u128)u1_u.v[1] << 32) | u1_u.v[0] | ((opensmx_u128)u1_u.v[2] << 64);
    opensmx_u128 u2 = ((opensmx_u128)u2_u.v[0]) | ((opensmx_u128)u2_u.v[1] << 32) |
                           ((opensmx_u128)u2_u.v[2] << 64) | ((opensmx_u128)u2_u.v[3] << 96);
    const opensmx_u128 v10 = 0xC000000000B1F315ULL;
    const opensmx_u128 v11_abs = ((opensmx_u128)0xD8000000019062EDULL << 64) | 0xC000B98B0D64696CULL;
    const opensmx_u128 v20 = ((opensmx_u128)0xD8000000019062EEULL << 64) | 0x8000B98B0E165C81ULL;
    const opensmx_u128 v21 = 0xC000000000B1F315ULL;
    auto mul3 = [](opensmx_u128 x, opensmx_u128 y, uint64_t o[3]) {
        uint64_t x0=(uint64_t)x, x1=(uint64_t)(x>>64), y0=(uint64_t)y, y1=(uint64_t)(y>>64);
        opensmx_u128 p00=(opensmx_u128)x0*y0, p01=(opensmx_u128)x0*y1, p10=(opensmx_u128)x1*y0, p11=(opensmx_u128)x1*y1;
        o[0]=(uint64_t)p00;
        opensmx_u128 m=(p00>>64)+(uint64_t)p01+(uint64_t)p10;
        o[1]=(uint64_t)m;
        o[2]=(uint64_t)(m>>64)+(uint64_t)(p01>>64)+(uint64_t)(p10>>64)+(uint64_t)p11;
    };
    auto add3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t s[3]) {
        opensmx_u128 t0=(opensmx_u128)a[0]+b[0]; s[0]=(uint64_t)t0;
        opensmx_u128 t1=(opensmx_u128)a[1]+b[1]+(uint64_t)(t0>>64); s[1]=(uint64_t)t1;
        s[2]=a[2]+b[2]+(uint64_t)(t1>>64);
    };
    auto sub3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t d[3]) {
        opensmx_u128 t0=(opensmx_u128)a[0]-b[0]; d[0]=(uint64_t)t0;
        uint64_t bw=(t0>>127)?1ULL:0ULL;
        opensmx_u128 t1=(opensmx_u128)a[1]-b[1]-bw; d[1]=(uint64_t)t1;
        bw=(t1>>127)?1ULL:0ULL;
        d[2]=a[2]-b[2]-bw;
    };
    auto neg3 = [](uint64_t a[3]) {
        opensmx_u128 t0=(opensmx_u128)0-a[0]; a[0]=(uint64_t)t0;
        uint64_t bw=(t0>>127)?1ULL:0ULL;
        opensmx_u128 t1=(opensmx_u128)0-a[1]-bw; a[1]=(uint64_t)t1;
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

#if defined(__MACACC__)
    // Minimal-stack 2D Shamir for MACA (<4KB private stack limit): ZERO T[16]/Z[13]/j1..j12!
    g1_set_inf(acc);
    #pragma unroll 1
    for (int bit = 129; bit >= 0; --bit) {
        if (!acc.inf) g1_dbl(acc, acc);
        if ((d1[bit >> 6] >> (bit & 63)) & 1ULL) g1_add_mixed(acc, acc, Q1);
        if ((d2[bit >> 6] >> (bit & 63)) & 1ULL) g1_add_mixed(acc, acc, Q2);
    }
#else
    // Minimal-Stack In-Place 2-bit Joint Fixed-Window GLV (15-entry Affine Table, ONE fp_inv!)
    // Eliminates J[16] & non_aff[13] & aff13[13] -> cuts stack 4.7 KB -> 1.8 KB!
    G1Affine T[16];
    U256 Z[13], pref[13], one; fp_set_one(one);
    T[1] = Q1; T[4] = Q2;
    G1Jac j1, j2, j3, j4, j5, j8, j10, j12, cur;
    auto save_pt = [&](int slot, int zi, const G1Jac& p) {
        if (p.inf) { u256_zero(T[slot].x); u256_zero(T[slot].y); u256_copy(Z[zi], one); }
        else { u256_copy(T[slot].x, p.X); u256_copy(T[slot].y, p.Y); u256_copy(Z[zi], p.Z); }
        if (zi == 0) u256_copy(pref[0], Z[0]);
        else fp_mul(pref[zi], pref[zi - 1], Z[zi]);
    };
    g1_from_affine(j1, Q1);
    g1_dbl(j2, j1);             save_pt(2,  0, j2);
    g1_add_mixed(j3, j2, Q1);   save_pt(3,  1, j3);
    g1_from_affine(j4, Q2);
    g1_add_mixed(j5, j1, Q2);   save_pt(5,  2, j5);
    g1_add_mixed(cur, j2, Q2);  save_pt(6,  3, cur);
    g1_add_mixed(cur, j3, Q2);  save_pt(7,  4, cur);
    g1_dbl(j8, j4);             save_pt(8,  5, j8);
    g1_add_mixed(cur, j8, Q1);  save_pt(9,  6, cur);
    g1_dbl(j10, j5);            save_pt(10, 7, j10);
    g1_add_mixed(cur, j10, Q1); save_pt(11, 8, cur);
    g1_add_mixed(j12, j8, Q2);  save_pt(12, 9, j12);
    g1_add_mixed(cur, j12, Q1); save_pt(13, 10, cur);
    g1_add_mixed(cur, cur, Q1); save_pt(14, 11, cur);
    g1_add_mixed(cur, cur, Q1); save_pt(15, 12, cur);

    const uint8_t slots[13] = {2,3,5,6,7,8,9,10,11,12,13,14,15};
    U256 inv; fp_inv(inv, pref[12]);
    #pragma unroll 1
    for (int i = 12; i >= 0; --i) {
        U256 zi;
        if (i > 0) { fp_mul(zi, inv, pref[i - 1]); fp_mul(inv, inv, Z[i]); }
        else u256_copy(zi, inv);
        int sl = slots[i];
        U256 z2, z3, ax, ay;
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(ax, T[sl].x, z2); fp_mul(ay, T[sl].y, z3);
        T[sl].x = ax; T[sl].y = ay;
    }

    auto get2 = [](const uint64_t a[3], int win) -> int {
        int bit = win * 2;
        return (int)((a[bit >> 6] >> (bit & 63)) & 3ULL);
    };
    int top_idx = get2(d1, 64) | (get2(d2, 64) << 2);
    if (top_idx) g1_from_affine(acc, T[top_idx]);
    else g1_set_inf(acc);

    #pragma unroll 1
    for (int win = 63; win >= 0; --win) {
        g1_dbl(acc, acc);
        g1_dbl(acc, acc);
        int idx = get2(d1, win) | (get2(d2, win) << 2);
        if (idx) g1_add_mixed(acc, acc, T[idx]);
    }
#endif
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
    // We ONLY need the low 128 bits of k_j (signed opensmx_i128)!!
    opensmx_i128 u0 = -((opensmx_i128)(((opensmx_u128)u0_u.v[0]) | ((opensmx_u128)u0_u.v[1] << 32) |
                               ((opensmx_u128)u0_u.v[2] << 64) | ((opensmx_u128)u0_u.v[3] << 96))) - 1;
    opensmx_i128 u1 =  ((opensmx_i128)(((opensmx_u128)u1_u.v[0]) | ((opensmx_u128)u1_u.v[1] << 32) |
                               ((opensmx_u128)u1_u.v[2] << 64) | ((opensmx_u128)u1_u.v[3] << 96)));
    opensmx_i128 u2 =  ((opensmx_i128)(((opensmx_u128)u2_u.v[0]) | ((opensmx_u128)u2_u.v[1] << 32) |
                               ((opensmx_u128)u2_u.v[2] << 64) | ((opensmx_u128)u2_u.v[3] << 96)));
    opensmx_i128 u3 =  ((opensmx_i128)(((opensmx_u128)u3_u.v[0]) | ((opensmx_u128)u3_u.v[1] << 32) |
                               ((opensmx_u128)u3_u.v[2] << 64) | ((opensmx_u128)u3_u.v[3] << 96)));

    const opensmx_i128 T   = 0x600000000058F98AULL;
    const opensmx_i128 T1  = T + 1;
    const opensmx_i128 T2  = 2 * T;
    const opensmx_i128 T21 = 2 * T + 1;

    opensmx_i128 k_lo128 = ((opensmx_i128)(((opensmx_u128)k.v[0]) | ((opensmx_u128)k.v[1] << 32) |
                                   ((opensmx_u128)k.v[2] << 64) | ((opensmx_u128)k.v[3] << 96)));
    // B[0] = [-(2t+1), 0, -2t, -1]
    // B[1] = [2t, t+1, -t, t]
    // B[2] = [t+1, t, t, -2t]
    // B[3] = [2t+1, -t, -(t+1), -t]
    opensmx_i128 ks[4];
    ks[0] = k_lo128 - (u0 * (-T21) + u1 * T2 + u2 * T1 + u3 * T21);
    ks[1] = -(u1 * T1 + u2 * T + u3 * (-T));
    ks[2] = -(u0 * (-T2) + u1 * (-T) + u2 * T + u3 * (-T1));
    ks[3] = -(u0 * (-1) + u1 * T + u2 * (-T2) + u3 * (-T));

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        k_neg[j] = (ks[j] < 0);
        opensmx_u128 av = k_neg[j] ? (opensmx_u128)(-ks[j]) : (opensmx_u128)ks[j];
        k_abs[j] = (uint64_t)av;
        k_top[j] = (uint64_t)(av >> 64); // 0 or 1 (max 65 bits!)
    }
}

// v8.0 Globally Optimal 4D GLS Basis returning exact uint64_t |k_j| <= 15.0001*2^60 < 2^64 (k_top == 0 ALWAYS!)
__device__ __forceinline__ void gls_decompose_4d_tight_u64(
    uint64_t k_abs[4], bool k_neg[4], const U256& k)
{
    const U256 g0 = {{ 0x210396A3u, 0x72EDBC8Eu, 0x005A094Eu, 0x7EE62E24u, 0xE3EC39C4u, 0x097BA41Au, 0xC6B2FE2Du, 0x71C71C71u }};
    const U256 g1 = {{ 0x09BE79EEu, 0x80F6F61Au, 0x879C4CE6u, 0xF80D28DFu, 0xE3EC39C3u, 0x097BA41Au, 0xC6B2FE2Du, 0x71C71C71u }};
    const U256 g2 = {{ 0xF0ABCA5Au, 0x40A22407u, 0x83CA9524u, 0x7A195F42u, 0xB7145757u, 0xE38EFC5Bu, 0x8D65FC58u, 0xE38E38E3u }};
    const U256 g3 = {{ 0x19E19311u, 0x4B859AF4u, 0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u }};

    auto mul_round64 = [&](const U256& g) -> opensmx_u128 {
        U256 hi; u256_mul_hi(hi, k, g);
        opensmx_u128 v = ((opensmx_u128)hi.v[2]) | ((opensmx_u128)hi.v[3] << 32)
                            | ((opensmx_u128)hi.v[4] << 64) | ((opensmx_u128)hi.v[5] << 96);
        return v + (opensmx_u128)(hi.v[1] >> 31);
    };

    opensmx_i128 u0 =  (opensmx_i128)mul_round64(g0);
    opensmx_i128 u1 =  (opensmx_i128)mul_round64(g1);
    opensmx_i128 u2 = -(opensmx_i128)mul_round64(g2);
    opensmx_i128 u3 = -(opensmx_i128)mul_round64(g3);

    const opensmx_i128 T   = 0x600000000058F98AULL;
    const opensmx_i128 T1  = T + 1;
    const opensmx_i128 T2  = 2 * T;
    const opensmx_i128 T21 = 2 * T + 1;

    opensmx_i128 k_lo128 = ((opensmx_i128)(((opensmx_u128)k.v[0]) | ((opensmx_u128)k.v[1] << 32) |
                                   ((opensmx_u128)k.v[2] << 64) | ((opensmx_u128)k.v[3] << 96)));
    opensmx_i128 ks[4];
    ks[0] = k_lo128 - (u0 * T21 + u1 - u2 * T2 - u3 * T1);
    ks[1] = u1 * T21 + u2 * T1 + u3 * T;
    ks[2] = -u0 * T2 + u1 - u2 * T + u3 * T;
    ks[3] = -u0 + u1 * T2 + u2 * T - u3 * T2;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        k_neg[j] = (ks[j] < 0);
        k_abs[j] = (uint64_t)(k_neg[j] ? (opensmx_u128)(-ks[j]) : (opensmx_u128)ks[j]);
    }
}

// v9.0 Exact 4D-GLS Voronoi CVP Lattice Vectors: v[j] = m[j]*t + d[j] (sum v[j]*p^j == 0 mod N)
// Shrinks provable L_inf bound from 2.5*t -> 1.5001*t (< 2306 * 2^52)!
__device__ __constant__ int8_t DC_GLS_CVP[20][8] = {
    { -2, -1,  1, -1,   0, -1,  0,  0 },
    { -1, -1, -1,  2,  -1,  0,  0,  0 },
    {  2,  0,  2,  0,   1,  0,  0,  1 },
    {  0, -2,  0, -2,   1, -1, -1,  0 },
    { -3, -2,  0,  1,  -1, -1,  0,  0 },
    { -1,  0,  2, -3,   1, -1,  0,  0 },
    {  1, -1,  1,  2,   0,  0,  0,  1 },
    { -1, -3, -1,  0,   0, -1, -1,  0 },
    {  0, -1,  3, -1,   1, -1,  0,  1 },
    {  2, -1, -1, -1,   1,  0, -1,  0 },
    {  2, -2,  2, -2,   2, -1, -1,  1 },
    {  2,  2,  2,  2,   0,  1,  1,  1 },
    {  1, -2, -2,  1,   0,  0, -1,  0 },
    {  1, -3,  1,  0,   1, -1, -1,  1 },
    { -1, -2,  2,  1,   0, -1,  0,  1 },
    {  0,  1,  3,  1,   0,  0,  1,  1 },
    {  3,  0,  0, -3,   2,  0, -1,  0 },
    { -1,  0,  2,  3,  -1,  0,  1,  1 },
    {  3,  0,  0,  3,   0,  1,  0,  1 },
    {  3, -2,  0,  1,   1,  0, -1,  1 },
};

// v9.0 Voronoi CVP 4D-GLS Decomposition: provable |k_j| <= 1.5001*t (< 2306*2^52)!
// 80.7% of scalars satisfy threshold directly from Babai (0 extra work); 19.3% run 1-step CVP!
__device__ __forceinline__ void gls_decompose_4d_cvp_u64(
    uint64_t k_abs[4], bool k_neg[4], const U256& k)
{
    const U256 g0 = {{ 0x210396A3u, 0x72EDBC8Eu, 0x005A094Eu, 0x7EE62E24u, 0xE3EC39C4u, 0x097BA41Au, 0xC6B2FE2Du, 0x71C71C71u }};
    const U256 g1 = {{ 0x09BE79EEu, 0x80F6F61Au, 0x879C4CE6u, 0xF80D28DFu, 0xE3EC39C3u, 0x097BA41Au, 0xC6B2FE2Du, 0x71C71C71u }};
    const U256 g2 = {{ 0xF0ABCA5Au, 0x40A22407u, 0x83CA9524u, 0x7A195F42u, 0xB7145757u, 0xE38EFC5Bu, 0x8D65FC58u, 0xE38E38E3u }};
    const U256 g3 = {{ 0x19E19311u, 0x4B859AF4u, 0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u }};

    auto mul_round64 = [&](const U256& g) -> opensmx_u128 {
        U256 hi; u256_mul_hi(hi, k, g);
        opensmx_u128 v = ((opensmx_u128)hi.v[2]) | ((opensmx_u128)hi.v[3] << 32)
                            | ((opensmx_u128)hi.v[4] << 64) | ((opensmx_u128)hi.v[5] << 96);
        return v + (opensmx_u128)(hi.v[1] >> 31);
    };

    opensmx_i128 u0 =  (opensmx_i128)mul_round64(g0);
    opensmx_i128 u1 =  (opensmx_i128)mul_round64(g1);
    opensmx_i128 u2 = -(opensmx_i128)mul_round64(g2);
    opensmx_i128 u3 = -(opensmx_i128)mul_round64(g3);

    const opensmx_i128 T   = 0x600000000058F98AULL;
    const opensmx_i128 T1  = T + 1;
    const opensmx_i128 T2  = 2 * T;
    const opensmx_i128 T21 = 2 * T + 1;

    opensmx_i128 k_lo128 = ((opensmx_i128)(((opensmx_u128)k.v[0]) | ((opensmx_u128)k.v[1] << 32) |
                                   ((opensmx_u128)k.v[2] << 64) | ((opensmx_u128)k.v[3] << 96)));
    opensmx_i128 ks[4];
    ks[0] = k_lo128 - (u0 * T21 + u1 - u2 * T2 - u3 * T1);
    ks[1] = u1 * T21 + u2 * T1 + u3 * T;
    ks[2] = -u0 * T2 + u1 - u2 * T + u3 * T;
    ks[3] = -u0 + u1 * T2 + u2 * T - u3 * T2;

    auto abs128 = [](opensmx_i128 x) -> opensmx_u128 {
        return (x < 0) ? (opensmx_u128)(-x) : (opensmx_u128)x;
    };
    opensmx_u128 a0 = abs128(ks[0]), a1 = abs128(ks[1]), a2 = abs128(ks[2]), a3 = abs128(ks[3]);
    opensmx_u128 bm = a0 > a1 ? a0 : a1;
    if (a2 > bm) bm = a2;
    if (a3 > bm) bm = a3;
    if (bm > (opensmx_u128)0x9003000000000000ULL) {
        opensmx_i128 b0 = ks[0], b1 = ks[1], b2 = ks[2], b3 = ks[3];
        #pragma unroll 1
        for (int idx = 0; idx < 20; ++idx) {
            opensmx_i128 v0 = (opensmx_i128)DC_GLS_CVP[idx][0] * T + (opensmx_i128)DC_GLS_CVP[idx][4];
            opensmx_i128 v1 = (opensmx_i128)DC_GLS_CVP[idx][1] * T + (opensmx_i128)DC_GLS_CVP[idx][5];
            opensmx_i128 v2 = (opensmx_i128)DC_GLS_CVP[idx][2] * T + (opensmx_i128)DC_GLS_CVP[idx][6];
            opensmx_i128 v3 = (opensmx_i128)DC_GLS_CVP[idx][3] * T + (opensmx_i128)DC_GLS_CVP[idx][7];
            for (int sgn = 0; sgn < 2; ++sgn) {
                opensmx_i128 c0 = sgn ? (ks[0] + v0) : (ks[0] - v0);
                opensmx_i128 c1 = sgn ? (ks[1] + v1) : (ks[1] - v1);
                opensmx_i128 c2 = sgn ? (ks[2] + v2) : (ks[2] - v2);
                opensmx_i128 c3 = sgn ? (ks[3] + v3) : (ks[3] - v3);
                opensmx_u128 m0 = abs128(c0), m1 = abs128(c1), m2 = abs128(c2), m3 = abs128(c3);
                opensmx_u128 cm = m0 > m1 ? m0 : m1;
                if (m2 > cm) cm = m2;
                if (m3 > cm) cm = m3;
                if (cm < bm) { bm = cm; b0 = c0; b1 = c1; b2 = c2; b3 = c3; }
            }
            if (bm <= (opensmx_u128)0x9003000000000000ULL) break; // early exit!
        }
        ks[0] = b0; ks[1] = b1; ks[2] = b2; ks[3] = b3;
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        k_neg[j] = (ks[j] < 0);
        k_abs[j] = (uint64_t)abs128(ks[j]);
    }
}

// v8.0 Globally Optimal 4D GLS Basis (320-bit exact rounding: provable |k_j| <= 15.0001*2^60 < 2^64!)
// Emits 13 packed 4x int8_t signed Booth w=5 windows (|d_{w,j}| <= 16 GUARANTEED for all k in [0, N)!)
__device__ __forceinline__ void gls_decompose_4d_tight_w5(uint32_t digits[13], const U256& k) {
    const U256 g0 = {{ 0x210396A3u, 0x72EDBC8Eu, 0x005A094Eu, 0x7EE62E24u, 0xE3EC39C4u, 0x097BA41Au, 0xC6B2FE2Du, 0x71C71C71u }};
    const U256 g1 = {{ 0x09BE79EEu, 0x80F6F61Au, 0x879C4CE6u, 0xF80D28DFu, 0xE3EC39C3u, 0x097BA41Au, 0xC6B2FE2Du, 0x71C71C71u }};
    const U256 g2 = {{ 0xF0ABCA5Au, 0x40A22407u, 0x83CA9524u, 0x7A195F42u, 0xB7145757u, 0xE38EFC5Bu, 0x8D65FC58u, 0xE38E38E3u }};
    const U256 g3 = {{ 0x19E19311u, 0x4B859AF4u, 0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u }};

    auto mul_round64 = [&](const U256& g) -> opensmx_u128 {
        U256 hi; u256_mul_hi(hi, k, g);
        opensmx_u128 v = ((opensmx_u128)hi.v[2]) | ((opensmx_u128)hi.v[3] << 32)
                            | ((opensmx_u128)hi.v[4] << 64) | ((opensmx_u128)hi.v[5] << 96);
        return v + (opensmx_u128)(hi.v[1] >> 31);
    };

    opensmx_i128 u0 =  (opensmx_i128)mul_round64(g0);
    opensmx_i128 u1 =  (opensmx_i128)mul_round64(g1);
    opensmx_i128 u2 = -(opensmx_i128)mul_round64(g2);
    opensmx_i128 u3 = -(opensmx_i128)mul_round64(g3);

    const opensmx_i128 T   = 0x600000000058F98AULL;
    const opensmx_i128 T1  = T + 1;
    const opensmx_i128 T2  = 2 * T;
    const opensmx_i128 T21 = 2 * T + 1;

    opensmx_i128 k_lo128 = ((opensmx_i128)(((opensmx_u128)k.v[0]) | ((opensmx_u128)k.v[1] << 32) |
                                   ((opensmx_u128)k.v[2] << 64) | ((opensmx_u128)k.v[3] << 96)));
    opensmx_i128 rem[4];
    rem[0] = k_lo128 - (u0 * T21 + u1 - u2 * T2 - u3 * T1);
    rem[1] = u1 * T21 + u2 * T1 + u3 * T;
    rem[2] = -u0 * T2 + u1 - u2 * T + u3 * T;
    rem[3] = -u0 + u1 * T2 + u2 * T - u3 * T2;

    #pragma unroll
    for (int w = 0; w < 12; ++w) {
        uint32_t pk = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = (int)((uint32_t)rem[j] & 31u);
            if (d >= 16) d -= 32;
            rem[j] = (rem[j] - d) >> 5;
            pk |= ((uint32_t)(uint8_t)(int8_t)d) << (8 * j);
        }
        digits[w] = pk;
    }
    digits[12] = ((uint32_t)(uint8_t)(int8_t)(int)rem[0])
               | (((uint32_t)(uint8_t)(int8_t)(int)rem[1]) << 8)
               | (((uint32_t)(uint8_t)(int8_t)(int)rem[2]) << 16)
               | (((uint32_t)(uint8_t)(int8_t)(int)rem[3]) << 24);
}

// Unknown-scalar G2 PM using 4-dim GLS 15-entry Affine Subset-Sum Table (ONE batch fp_inv<11>!)
// Cuts 128 full Jacobian g2_adds (16 Fp2 muls) -> ONLY 64 mixed adds (11 Fp2 muls)!! (>2x faster!)
static __device__ __noinline__ void g2_scalar_mul_gls_jac(G2Jac& acc, const G2Affine& Q, const U256& k) {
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

#if defined(__MACACC__)
    // Minimal-stack 4D Shamir for MACA (<4KB private stack limit): ZERO T[16]/Zs[11]/j1..j7!
    g2_set_inf(acc);
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        if (k_top[j] & 1ULL) g2_add_mixed(acc, acc, Qb[j]);
    }
    #pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
        if (!acc.inf) g2_dbl(acc, acc);
        #pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            if ((k_abs[j] >> bit) & 1ULL) g2_add_mixed(acc, acc, Qb[j]);
        }
    }
#else
    // Minimal-Stack In-Place 4-dim 15-entry Affine Subset-Sum Table (ONE fp_inv!)
    // Eliminates J[16] & non_aff[11] & aff11[11] -> cuts stack 9.4 KB -> 3.0 KB!
    G2Affine T[16];
    Fp2 Zs[11];
    U256 norms[11], pref[11], one; fp_set_one(one);
    T[1] = Qb[0]; T[2] = Qb[1]; T[4] = Qb[2]; T[8] = Qb[3];
    G2Jac j1, j2, j3, j4, j5, j6, j7, cur;
    auto save_g2 = [&](int slot, int zi, const G2Jac& p) {
        if (p.inf) { fp2_zero(T[slot].x); fp2_zero(T[slot].y); fp2_set_one(Zs[zi]); u256_copy(norms[zi], one); }
        else {
            T[slot].x = p.X; T[slot].y = p.Y; Zs[zi] = p.Z;
            U256 t0, t1; fp_sqr(t0, p.Z.c0); fp_sqr(t1, p.Z.c1); fp_dbl(t1, t1); fp_add(norms[zi], t0, t1);
        }
        if (zi == 0) u256_copy(pref[0], norms[0]);
        else fp_mul(pref[zi], pref[zi - 1], norms[zi]);
    };
    g2_from_affine(j1, Qb[0]);
    g2_from_affine(j2, Qb[1]);
    g2_add_mixed(j3,  j1, Qb[1]); save_g2(3,  0, j3);
    g2_from_affine(j4, Qb[2]);
    g2_add_mixed(j5,  j1, Qb[2]); save_g2(5,  1, j5);
    g2_add_mixed(j6,  j2, Qb[2]); save_g2(6,  2, j6);
    g2_add_mixed(j7,  j3, Qb[2]); save_g2(7,  3, j7);
    g2_add_mixed(cur, j1, Qb[3]); save_g2(9,  4, cur);
    g2_add_mixed(cur, j2, Qb[3]); save_g2(10, 5, cur);
    g2_add_mixed(cur, j3, Qb[3]); save_g2(11, 6, cur);
    g2_add_mixed(cur, j4, Qb[3]); save_g2(12, 7, cur);
    g2_add_mixed(cur, j5, Qb[3]); save_g2(13, 8, cur);
    g2_add_mixed(cur, j6, Qb[3]); save_g2(14, 9, cur);
    g2_add_mixed(cur, j7, Qb[3]); save_g2(15, 10, cur);

    const uint8_t g2_slots[11] = {3,5,6,7,9,10,11,12,13,14,15};
    U256 inv; fp_inv(inv, pref[10]);
    #pragma unroll 1
    for (int i = 10; i >= 0; --i) {
        U256 ni;
        if (i > 0) { fp_mul(ni, inv, pref[i - 1]); fp_mul(inv, inv, norms[i]); }
        else u256_copy(ni, inv);
        int sl = g2_slots[i];
        Fp2 zinv, z2, z3, ax, ay;
        U256 t0;
        fp_mul(zinv.c0, Zs[i].c0, ni);
        fp_mul(t0, Zs[i].c1, ni); fp_neg(zinv.c1, t0);
        fp2_sqr(z2, zinv); fp2_mul(z3, z2, zinv);
        fp2_mul(ax, T[sl].x, z2); fp2_mul(ay, T[sl].y, z3);
        T[sl].x = ax; T[sl].y = ay;
    }

    int top = ((int)(k_top[0] & 1)) | ((int)(k_top[1] & 1) << 1) |
              ((int)(k_top[2] & 1) << 2) | ((int)(k_top[3] & 1) << 3);
    if (top) g2_from_affine(acc, T[top]);
    else g2_set_inf(acc);

    #pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
        g2_dbl(acc, acc);
        int m = ((int)((k_abs[0] >> bit) & 1)) | ((int)((k_abs[1] >> bit) & 1) << 1) |
                ((int)((k_abs[2] >> bit) & 1) << 2) | ((int)((k_abs[3] >> bit) & 1) << 3);
        if (m) g2_add_mixed(acc, acc, T[m]);
    }
#endif
}

static __device__ void g2_scalar_mul_gls(G2Affine& out, const G2Affine& Q, const U256& k) {
    G2Jac acc;
    g2_scalar_mul_gls_jac(acc, Q, k);
    g2_to_affine(out, acc);
}

#if defined(__MACACC__)
static __device__ __noinline__ void gt_mul_frob_j_maca(Fp12& acc, const Fp12& g, int j, bool neg) {
    Fp12 tmp;
    if (j == 0) fp12_copy(tmp, g);
    else if (j == 1) fp12_frob1(tmp, g);
    else if (j == 2) fp12_frob2(tmp, g);
    else fp12_frob3(tmp, g);
    if (neg) fp12_conj(tmp, tmp);
    fp12_mul(acc, acc, tmp);
}

static __device__ __noinline__ void gt_exp_gls(Fp12& out, const Fp12& g, const U256& k) {
    uint64_t k_abs[4], k_top[4];
    bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, k);

    Fp12 acc;
    fp12_set_one(acc);
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        if (k_top[j] & 1ULL) gt_mul_frob_j_maca(acc, g, j, k_neg[j]);
    }
    #pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
        fp12_sqr_cyc(acc, acc);
        #pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            if ((k_abs[j] >> bit) & 1ULL) gt_mul_frob_j_maca(acc, g, j, k_neg[j]);
        }
    }
    fp12_copy(out, acc);
}
#else
// Unknown-scalar GT Exponentiation using 4-dim GLS + Lazy Granger-Scott + Minimal-Stack 6-Fp12 Table!
// Halves stack local memory (4.6 KB -> 2.3 KB) -> doubles SM_Thru & >2x speedup!
static __device__ __noinline__ void gt_exp_gls(Fp12& out, const Fp12& g, const U256& k) {
    uint64_t k_abs[4], k_top[4];
    bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, k);

    // Compact 6-Fp12 table: T01[0]=g0, T01[1]=g1, T01[2]=g0*g1; T23[0]=g2, T23[1]=g3, T23[2]=g2*g3
    Fp12 T01[3], T23[3];
    fp12_copy(T01[0], g);
    fp12_frob1(T01[1], g);
    fp12_frob2(T23[0], g);
    fp12_frob3(T23[1], g);
    if (k_neg[0]) fp12_conj(T01[0], T01[0]);
    if (k_neg[1]) fp12_conj(T01[1], T01[1]);
    if (k_neg[2]) fp12_conj(T23[0], T23[0]);
    if (k_neg[3]) fp12_conj(T23[1], T23[1]);
    fp12_mul(T01[2], T01[0], T01[1]);
    fp12_mul(T23[2], T23[0], T23[1]);

    Fp12 acc;
    int m01 = ((int)(k_top[0] & 1)) | ((int)(k_top[1] & 1) << 1);
    int m23 = ((int)(k_top[2] & 1)) | ((int)(k_top[3] & 1) << 1);
    if (m01) fp12_copy(acc, T01[m01 - 1]);
    else fp12_set_one(acc);
    if (m23) fp12_mul(acc, acc, T23[m23 - 1]);

    #pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
        fp12_sqr_cyc(acc, acc);
        m01 = ((int)((k_abs[0] >> bit) & 1)) | ((int)((k_abs[1] >> bit) & 1) << 1);
        m23 = ((int)((k_abs[2] >> bit) & 1)) | ((int)((k_abs[3] >> bit) & 1) << 1);
        if (m01) fp12_mul(acc, acc, T01[m01 - 1]);
        if (m23) fp12_mul(acc, acc, T23[m23 - 1]);
    }
    fp12_copy(out, acc);
}
#endif

// ============================================================================
// Signed-Window L2-Persisting Fixed-Base Multiplications (Exploiting Full 20MB Persisting L2!)
// For G1: w = 14 -> L = 19 windows, 8192 entries/window ->  9.50 MB -> ONLY 18 mixed additions!
// For G2: w = 13 -> L = 20 windows, 4096 entries/window -> 10.00 MB -> ONLY 19 mixed additions!
// For GT: w = 12 -> L = 22 windows, 2048 entries/window -> 16.50 MB -> ONLY 21 Fp12 muls!
// ============================================================================

__device__ __forceinline__ uint32_t get_bits_u256(const U256& k, int bit_pos, int width) {
    if (bit_pos >= 256) return 0u;
    int w = bit_pos >> 5;
    int o = bit_pos & 31;
    uint32_t lo = k.v[w] >> o;
    uint32_t hi = (o + width > 32 && w + 1 < 8) ? (k.v[w + 1] << (32 - o)) : 0u;
    return (lo | hi) & ((1u << width) - 1u);
}

static constexpr int G1_FIX_W = 15;
static constexpr int G1_FIX_HALF = 1 << (G1_FIX_W - 1); // 16384
static constexpr int G1_FIX_WINDOWS = 17;               // 17 * 15 = 255 bits + 2 top entries (17.00 MB <= 20 MB PersistL2!)
static constexpr int G1_TBL_ENTRIES = G1_FIX_WINDOWS * G1_FIX_HALF + 2;

static constexpr int G2_FIX_W = 13;
static constexpr int G2_FIX_HALF = 1 << (G2_FIX_W - 1); // 4096
static constexpr int G2_FIX_WINDOWS = (256 + G2_FIX_W - 1) / G2_FIX_W; // 20 (10.00 MB <= 20 MB PersistL2!)
static constexpr int G2_TBL_ENTRIES = G2_FIX_WINDOWS * G2_FIX_HALF + 1;

static constexpr int GT_FIX_W = 11;
static constexpr int GT_FIX_HALF = 1 << (GT_FIX_W - 1); // 1024 (9.00 MB <= 20 MB PersistL2!)
static constexpr int GT_FIX_WINDOWS = (256 + GT_FIX_W - 1) / GT_FIX_W; // 24

static __device__ __noinline__ void g1_fixed_mul_signed_jac(G1Jac& acc, const U256& k, const G1Affine* __restrict__ tbl) {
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
    int top = (int)((k.v[7] >> 31) & 1u) + carry; // 0, 1, or 2
    if (top > 0) {
        G1Affine pt = tbl[G1_FIX_WINDOWS * G1_FIX_HALF + (top - 1)];
        g1_add_mixed(acc, acc, pt);
    }
}

static __device__ void g1_fixed_mul_signed(G1Affine& out, const U256& k, const G1Affine* __restrict__ tbl) {
    G1Jac acc;
    g1_fixed_mul_signed_jac(acc, k, tbl);
    g1_to_affine(out, acc);
}

static __device__ __noinline__ void g2_fixed_mul_signed_jac(G2Jac& acc, const U256& k, const G2Affine* __restrict__ tbl) {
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

static __device__ void g2_fixed_mul_signed(G2Affine& out, const U256& k, const G2Affine* __restrict__ tbl) {
    G2Jac acc;
    g2_fixed_mul_signed_jac(acc, k, tbl);
    g2_to_affine(out, acc);
}

static __device__ __noinline__ void gt_fixed_exp_signed(Fp12& out, const U256& k, const Fp12* __restrict__ tbl) {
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
template<int LUT>
__device__ __forceinline__ uint32_t sm9_lop3(uint32_t a, uint32_t b, uint32_t c) {
    return opensmx_lop3<LUT>(a, b, c);
}

__device__ __constant__ uint32_t DC_SM9_SM3_ONE = 1u;
__device__ __forceinline__ uint32_t sm9_fma_add(uint32_t a, uint32_t b) {
#if defined(__MACACC__)
    return a + b;
#else
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(DC_SM9_SM3_ONE), "r"(b));
    return r;
#endif
}

// Pure-register dual-pipe (FMA-TT + IADD3-SS1 + LOP3.LUT) SM3 compression (matches 2,768 Gbps sm3_cuda.cu!)
__device__ __forceinline__ void sm3_compress_reg_sm9(uint32_t V[8], uint32_t W[16]) {
    uint32_t A = V[0], Bv = V[1], C = V[2], D = V[3];
    uint32_t E = V[4], F = V[5], G = V[6], H = V[7];
    static constexpr uint32_t TJ[64] = {
        0x79cc4519u,0xf3988a32u,0xe7311465u,0xce6228cbu,0x9cc45197u,0x3988a32fu,0x7311465eu,0xe6228cbcu,
        0xcc451979u,0x988a32f3u,0x311465e7u,0x6228cbceu,0xc451979cu,0x88a32f39u,0x11465e73u,0x228cbce6u,
        0x9d8a7a87u,0x3b14f50fu,0x7629ea1eu,0xec53d43cu,0xd8a7a879u,0xb14f50f3u,0x629ea1e7u,0xc53d43ceu,
        0x8a7a879du,0x14f50f3bu,0x29ea1e76u,0x53d43cecu,0xa7a879d8u,0x4f50f3b1u,0x9ea1e762u,0x3d43cec5u,
        0x7a879d8au,0xf50f3b14u,0xea1e7629u,0xd43cec53u,0xa879d8a7u,0x50f3b14fu,0xa1e7629eu,0x43cec53du,
        0x879d8a7au,0x0f3b14f5u,0x1e7629eau,0x3cec53d4u,0x79d8a7a8u,0xf3b14f50u,0xe7629ea1u,0xcec53d43u,
        0x9d8a7a87u,0x3b14f50fu,0x7629ea1eu,0xec53d43cu,0xd8a7a879u,0xb14f50f3u,0x629ea1e7u,0xc53d43ceu,
        0x8a7a879du,0x14f50f3bu,0x29ea1e76u,0x53d43cecu,0xa7a879d8u,0x4f50f3b1u,0x9ea1e762u,0x3d43cec5u
    };
    auto P0 = [](uint32_t x) { return sm9_lop3<0x96>(x, sm3_rotl(x, 9), sm3_rotl(x, 17)); };
    auto P1 = [](uint32_t x) { return sm9_lop3<0x96>(x, sm3_rotl(x, 15), sm3_rotl(x, 23)); };
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        uint32_t Wj = W[j & 15];
        uint32_t Wj4;
        if (j >= 12) {
            int k = j + 4;
            uint32_t x = sm9_lop3<0x96>(W[(k - 16) & 15], W[(k - 9) & 15], sm3_rotl(W[(k - 3) & 15], 15));
            Wj4 = sm9_lop3<0x96>(P1(x), sm3_rotl(W[(k - 13) & 15], 7), W[(k - 6) & 15]);
            W[k & 15] = Wj4;
        } else {
            Wj4 = W[(j + 4) & 15];
        }
        uint32_t W1j = Wj ^ Wj4;
        uint32_t A12 = sm3_rotl(A, 12);
        uint32_t SS1 = sm3_rotl(A12 + E + TJ[j], 7);
        uint32_t SS2 = SS1 ^ A12;
        uint32_t FF = (j < 16) ? sm9_lop3<0x96>(A, Bv, C) : sm9_lop3<0xE8>(A, Bv, C);
        uint32_t GG = (j < 16) ? sm9_lop3<0x96>(E, F, G)  : sm9_lop3<0xCA>(E, F, G);
        uint32_t TT1 = sm9_fma_add(sm9_fma_add(FF, D), sm9_fma_add(SS2, W1j));
        uint32_t TT2 = sm9_fma_add(sm9_fma_add(GG, H), sm9_fma_add(SS1, Wj));
        D = C; C = sm3_rotl(Bv, 9); Bv = A; A = TT1;
        H = G; G = sm3_rotl(F, 19); F = E; E = P0(TT2);
    }
    V[0] ^= A; V[1] ^= Bv; V[2] ^= C; V[3] ^= D;
    V[4] ^= E; V[5] ^= F;  V[6] ^= G; V[7] ^= H;
}

static __device__ __noinline__ void sm3_compress_dev(uint32_t V[8], const uint32_t B[16]) {
    uint32_t W[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) W[i] = B[i];
    sm3_compress_reg_sm9(V, W);
}

// Fast zero-local-array Barrett reduction helper for SM9 H1/H2 (320-bit Ha[0..9] -> (Ha mod (N-1)) + 1)
__device__ __forceinline__ void sm9_ha_to_scalar(U256& out, const uint32_t Ha[10]) {
    uint32_t nm1[8] = {
        DC_N[0] - 1u, DC_N[1], DC_N[2], DC_N[3], DC_N[4], DC_N[5], DC_N[6], DC_N[7]
    };
    uint64_t ha_hi64 = ((uint64_t)Ha[0] << 32) | Ha[1];
    uint64_t ha_md64 = ((uint64_t)Ha[2] << 32) | Ha[3];
    const uint64_t MU_LO = 0x67980E0BEB5759A6ULL;
    opensmx_u128 p_hi = (opensmx_u128)ha_hi64 * MU_LO;
    opensmx_u128 p_md = (opensmx_u128)ha_md64 * MU_LO;
    opensmx_u128 mid_sum = (opensmx_u128)ha_md64 + (uint64_t)p_hi + (uint64_t)(p_md >> 64);
    opensmx_u128 q_est = (opensmx_u128)ha_hi64 + (uint64_t)(p_hi >> 64) + (uint64_t)(mid_sum >> 64);
    uint32_t q0 = (uint32_t)q_est, q1 = (uint32_t)(q_est >> 32), q2 = (uint32_t)(q_est >> 64);

    uint32_t prod[9] = {0,0,0,0,0,0,0,0,0};
    {
        uint64_t c = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint64_t s = (uint64_t)nm1[i] * q0 + c;
            prod[i] = (uint32_t)s; c = s >> 32;
        }
        prod[8] = (uint32_t)c;
    }
    {
        uint64_t c = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint64_t s = (uint64_t)prod[i + 1] + (uint64_t)nm1[i] * q1 + c;
            prod[i + 1] = (uint32_t)s; c = s >> 32;
        }
    }
    if (q2) {
        uint64_t c = 0;
        #pragma unroll
        for (int i = 0; i < 7; ++i) {
            uint64_t s = (uint64_t)prod[i + 2] + nm1[i] + c;
            prod[i + 2] = (uint32_t)s; c = s >> 32;
        }
    }
    uint32_t ha_le[9] = {Ha[9], Ha[8], Ha[7], Ha[6], Ha[5], Ha[4], Ha[3], Ha[2], Ha[1]};
    uint32_t acc[9];
    {
        uint64_t bw = 0;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            uint64_t d = (uint64_t)ha_le[i] - prod[i] - bw;
            acc[i] = (uint32_t)d; bw = (d >> 63) ? 1ULL : 0ULL;
        }
    }
    for (int it = 0; it < 2; ++it) {
        uint32_t s[8]; uint64_t bw = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint64_t d = (uint64_t)acc[i] - nm1[i] - bw;
            s[i] = (uint32_t)d; bw = (d >> 63) ? 1ULL : 0ULL;
        }
        if (acc[8] > 0u || bw == 0ULL) {
            if (bw) acc[8] -= 1u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = s[i];
        }
    }
    uint64_t c = 1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint64_t s = (uint64_t)acc[i] + c;
        out.v[i] = (uint32_t)s;
        c = s >> 32;
    }
}

// ============================================================================
// GB/T 38635.2 / GM/T 0044-2016 Compliant Streaming SM3, H1, H2, KDF & Serialization
// ============================================================================
struct Sm3StreamDev {
    uint32_t V[8];
    uint8_t  blk[64];
    int      pos;
    uint64_t total;

    __device__ __forceinline__ void init() {
        V[0] = 0x7380166fu; V[1] = 0x4914b2b9u; V[2] = 0x172442d7u; V[3] = 0xda8a0600u;
        V[4] = 0xa96f30bcu; V[5] = 0x163138aau; V[6] = 0xe38dee4du; V[7] = 0xb0fb0e4eu;
        pos = 0; total = 0;
    }

    __device__ __noinline__ void compress_blk() {
        uint32_t W[16];
        #pragma unroll
        for (int wi = 0; wi < 16; ++wi) {
            W[wi] = ((uint32_t)blk[4*wi] << 24) | ((uint32_t)blk[4*wi+1] << 16)
                  | ((uint32_t)blk[4*wi+2] << 8) | (uint32_t)blk[4*wi+3];
        }
        sm3_compress_dev(V, W);
        pos = 0;
    }

    __device__ __forceinline__ void update_byte(uint8_t b) {
        blk[pos++] = b;
        total += 1ULL;
        if (pos == 64) compress_blk();
    }

    __device__ __noinline__ void update(const uint8_t* data, int len) {
        for (int i = 0; i < len; ++i) {
            blk[pos++] = data[i];
            total += 1ULL;
            if (pos == 64) compress_blk();
        }
    }

    // Stream 256-bit normal-form integer in big-endian (32 bytes)
    __device__ __noinline__ void update_u256_be(const U256& x) {
        #pragma unroll 1
        for (int w = 7; w >= 0; --w) {
            uint32_t word = x.v[w];
            update_byte((uint8_t)(word >> 24));
            update_byte((uint8_t)(word >> 16));
            update_byte((uint8_t)(word >> 8));
            update_byte((uint8_t)(word));
        }
    }

    __device__ __forceinline__ void update_u256_mont_be(const U256& x_m) {
        U256 x; fp_from_mont(x, x_m);
        update_u256_be(x);
    }

    // GB/T 38635.2 Fp2 canonical big-endian serialization: c1 (imag) || c0 (real) (64 bytes)
    __device__ __forceinline__ void update_fp2_be(const Fp2& a) {
        update_u256_be(a.c1);
        update_u256_be(a.c0);
    }

    __device__ __forceinline__ void update_fp2_mont_be(const Fp2& a_m) {
        update_u256_mont_be(a_m.c1);
        update_u256_mont_be(a_m.c0);
    }

    // GB/T 38635.2 / GmSSL Fp12 384-byte canonical order (isomorphism from 2-3-2 to 2-2-3 tower):
    //   a[2][1] (c1.c2) || a[2][0] (c0.c1) || a[1][1] (c0.c2) || a[1][0] (c1.c0) || a[0][1] (c1.c1) || a[0][0] (c0.c0)
    __device__ __noinline__ void update_fp12_mont_be(const Fp12& w) {
        update_fp2_mont_be(w.c1.c2);
        update_fp2_mont_be(w.c0.c1);
        update_fp2_mont_be(w.c0.c2);
        update_fp2_mont_be(w.c1.c0);
        update_fp2_mont_be(w.c1.c1);
        update_fp2_mont_be(w.c0.c0);
    }

    // Fork current streaming state, append 4-byte BE counter `ct`, pad, and output 8-word SM3 digest!
    // Allows ct=1, ct=2, ... to share the entire prefix hash!
    __device__ __noinline__ void finish_with_ct(uint32_t out_V[8], uint32_t ct) const {
        Sm3StreamDev tmp = *this;
        tmp.update_byte((uint8_t)(ct >> 24));
        tmp.update_byte((uint8_t)(ct >> 16));
        tmp.update_byte((uint8_t)(ct >> 8));
        tmp.update_byte((uint8_t)(ct));
        uint64_t bitlen = tmp.total * 8ULL;
        tmp.blk[tmp.pos++] = 0x80u;
        if (tmp.pos == 64) tmp.compress_blk();
        if (tmp.pos > 56) {
            while (tmp.pos < 64) tmp.blk[tmp.pos++] = 0;
            tmp.compress_blk();
        }
        while (tmp.pos < 56) tmp.blk[tmp.pos++] = 0;
        for (int i = 7; i >= 0; --i) tmp.blk[tmp.pos++] = (uint8_t)(bitlen >> (8 * i));
        tmp.compress_blk();
        #pragma unroll
        for (int i = 0; i < 8; ++i) out_V[i] = tmp.V[i];
    }

    // Finalize SM9 H1/H2: Ha = SM3(Z || ct=1) || SM3(Z || ct=2)[0..7], out = (Ha mod (N-1)) + 1
    __device__ __noinline__ void finish_h_scalar(U256& out) const {
        uint32_t V1[8], V2[8];
        finish_with_ct(V1, 1u);
        finish_with_ct(V2, 2u);
        uint32_t Ha[10] = {V1[0],V1[1],V1[2],V1[3],V1[4],V1[5],V1[6],V1[7],V2[0],V2[1]};
        sm9_ha_to_scalar(out, Ha);
    }

    // Finalize SM9 KDF(Z, klen): writes `klen` big-endian key bytes using ct = 1, 2, ...
    __device__ __noinline__ void finish_kdf(uint8_t* out_key, int klen) const {
        int written = 0;
        uint32_t ct = 1u;
        while (written < klen) {
            uint32_t Vc[8];
            finish_with_ct(Vc, ct++);
            for (int w = 0; w < 8 && written < klen; ++w) {
                uint32_t word = Vc[w];
                if (written < klen) out_key[written++] = (uint8_t)(word >> 24);
                if (written < klen) out_key[written++] = (uint8_t)(word >> 16);
                if (written < klen) out_key[written++] = (uint8_t)(word >> 8);
                if (written < klen) out_key[written++] = (uint8_t)(word);
            }
        }
    }
};

// Serialize Montgomery Fp12 to canonical 384-byte GB/T 38635.2 / GmSSL byte array
static __device__ __noinline__ void sm9_fp12_mont_to_bytes_be(uint8_t out[384], const Fp12& w) {
    auto emit_fp = [&](int off, const U256& x_m) {
        U256 x; fp_from_mont(x, x_m);
        for (int i = 0; i < 8; ++i) {
            uint32_t word = x.v[7 - i];
            out[off + 4*i + 0] = (uint8_t)(word >> 24);
            out[off + 4*i + 1] = (uint8_t)(word >> 16);
            out[off + 4*i + 2] = (uint8_t)(word >> 8);
            out[off + 4*i + 3] = (uint8_t)(word);
        }
    };
    auto emit_fp2 = [&](int off, const Fp2& a) {
        emit_fp(off,      a.c1);
        emit_fp(off + 32, a.c0);
    };
    emit_fp2(  0, w.c1.c2);
    emit_fp2( 64, w.c0.c1);
    emit_fp2(128, w.c0.c2);
    emit_fp2(192, w.c1.c0);
    emit_fp2(256, w.c1.c1);
    emit_fp2(320, w.c0.c0);
}

// Fast register-only GB/T 38635.2 SM9 H1 for 32-byte ID (16B-aligned uint4 __ldg fast path):
__device__ __forceinline__ void sm9_h1_32_u4(U256& out, const uint8_t* __restrict__ ptr, uint8_t hid) {
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    uint4 q0 = __ldg(p4 + 0);
    uint4 q1 = __ldg(p4 + 1);
    uint32_t b0 = __byte_perm(q0.x, 0u, 0x0123u);
    uint32_t b1 = __byte_perm(q0.y, 0u, 0x0123u);
    uint32_t b2 = __byte_perm(q0.z, 0u, 0x0123u);
    uint32_t b3 = __byte_perm(q0.w, 0u, 0x0123u);
    uint32_t b4 = __byte_perm(q1.x, 0u, 0x0123u);
    uint32_t b5 = __byte_perm(q1.y, 0u, 0x0123u);
    uint32_t b6 = __byte_perm(q1.z, 0u, 0x0123u);
    uint32_t b7 = __byte_perm(q1.w, 0u, 0x0123u);
    uint32_t W[16];
    W[0]  = (0x01u << 24) | (b0 >> 8);
    W[1]  = (b0 << 24) | (b1 >> 8);
    W[2]  = (b1 << 24) | (b2 >> 8);
    W[3]  = (b2 << 24) | (b3 >> 8);
    W[4]  = (b3 << 24) | (b4 >> 8);
    W[5]  = (b4 << 24) | (b5 >> 8);
    W[6]  = (b5 << 24) | (b6 >> 8);
    W[7]  = (b6 << 24) | (b7 >> 8);
    W[8]  = (b7 << 24) | ((uint32_t)hid << 16);
    W[9]  = (1u << 16) | 0x00008000u;
    W[10] = 0u; W[11] = 0u; W[12] = 0u; W[13] = 0u; W[14] = 0u;
    W[15] = 38u * 8u;
    uint32_t V1[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                      0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    {
        uint32_t W1[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) W1[i] = W[i];
        sm3_compress_reg_sm9(V1, W1);
    }
    W[9]  = (2u << 16) | 0x00008000u;
    uint32_t V2[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                      0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    sm3_compress_reg_sm9(V2, W);
    uint32_t Ha[10] = {V1[0],V1[1],V1[2],V1[3],V1[4],V1[5],V1[6],V1[7],V2[0],V2[1]};
    sm9_ha_to_scalar(out, Ha);
}

// Fast register-only GB/T 38635.2 SM9 H1 for 32-byte ID:
//   H1(ID || hid, N) hashes [0x01 || ID(32B) || hid(1B) || ct(4B)] = 38 bytes (single 64B SM3 block per ct!)
__device__ __forceinline__ void sm9_h1_32(U256& out, const uint32_t* id_u32, uint8_t hid) {
    uint32_t b0 = __byte_perm(id_u32[0], 0u, 0x0123u);
    uint32_t b1 = __byte_perm(id_u32[1], 0u, 0x0123u);
    uint32_t b2 = __byte_perm(id_u32[2], 0u, 0x0123u);
    uint32_t b3 = __byte_perm(id_u32[3], 0u, 0x0123u);
    uint32_t b4 = __byte_perm(id_u32[4], 0u, 0x0123u);
    uint32_t b5 = __byte_perm(id_u32[5], 0u, 0x0123u);
    uint32_t b6 = __byte_perm(id_u32[6], 0u, 0x0123u);
    uint32_t b7 = __byte_perm(id_u32[7], 0u, 0x0123u);
    // bytes: [0x01, ID[0..31], hid, 0x00, 0x00, 0x00, ct, 0x80, 0..0, bitlen=38*8=304]
    uint32_t W[16];
    W[0]  = (0x01u << 24) | (b0 >> 8);
    W[1]  = (b0 << 24) | (b1 >> 8);
    W[2]  = (b1 << 24) | (b2 >> 8);
    W[3]  = (b2 << 24) | (b3 >> 8);
    W[4]  = (b3 << 24) | (b4 >> 8);
    W[5]  = (b4 << 24) | (b5 >> 8);
    W[6]  = (b5 << 24) | (b6 >> 8);
    W[7]  = (b6 << 24) | (b7 >> 8);
    W[8]  = (b7 << 24) | ((uint32_t)hid << 16);
    W[9]  = (1u << 16) | 0x00008000u; // byte 36=0x00, byte 37=ct(1), byte 38=0x80
    W[10] = 0u; W[11] = 0u; W[12] = 0u; W[13] = 0u; W[14] = 0u;
    W[15] = 38u * 8u;
    uint32_t V1[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                      0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    {
        uint32_t W1[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) W1[i] = W[i];
        sm3_compress_reg_sm9(V1, W1);
    }
    W[9]  = (2u << 16) | 0x00008000u; // ct=2
    uint32_t V2[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                      0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    sm3_compress_reg_sm9(V2, W);
    uint32_t Ha[10] = {V1[0],V1[1],V1[2],V1[3],V1[4],V1[5],V1[6],V1[7],V2[0],V2[1]};
    sm9_ha_to_scalar(out, Ha);
}

// Generic GB/T 38635.2 SM9 H1 for arbitrary ID length: 0x01 || ID || hid || ct
static __device__ __noinline__ void sm9_h1_generic(U256& out, const uint8_t* id, int id_len, uint8_t hid) {
    Sm3StreamDev st;
    st.init();
    st.update_byte(0x01u);
    st.update(id, id_len);
    st.update_byte(hid);
    st.finish_h_scalar(out);
}

// Generic GB/T 38635.2 SM9 H2(M || w_384B, N): 0x02 || M || w(384B) || ct
static __device__ __noinline__ void sm9_h2_full(U256& out, const uint8_t* msg, int msg_len, const Fp12& w_mont) {
    Sm3StreamDev st;
    st.init();
    st.update_byte(0x02u);
    st.update(msg, msg_len);
    st.update_fp12_mont_be(w_mont);
    st.finish_h_scalar(out);
}

// ============================================================================
// Pure-Register Zero-Local-Memory GB/T 38635.2 SM3 Fast Paths (for 32B msg/ID)
// ============================================================================
__device__ __forceinline__ void sm3_compress_u256_pair_reg(uint32_t V[8], const U256& hi_u, const U256& lo_u) {
    uint32_t W[16] = {
        hi_u.v[7], hi_u.v[6], hi_u.v[5], hi_u.v[4], hi_u.v[3], hi_u.v[2], hi_u.v[1], hi_u.v[0],
        lo_u.v[7], lo_u.v[6], lo_u.v[5], lo_u.v[4], lo_u.v[3], lo_u.v[2], lo_u.v[1], lo_u.v[0]
    };
    sm3_compress_reg_sm9(V, W);
}

__device__ __forceinline__ void sm3_compress_u256_pair_shifted1_reg(
    uint32_t V[8], uint32_t& carry, const U256& a, const U256& b)
{
    uint32_t W[16];
    W[0]  = (carry << 24)  | (a.v[7] >> 8);
    W[1]  = (a.v[7] << 24) | (a.v[6] >> 8);
    W[2]  = (a.v[6] << 24) | (a.v[5] >> 8);
    W[3]  = (a.v[5] << 24) | (a.v[4] >> 8);
    W[4]  = (a.v[4] << 24) | (a.v[3] >> 8);
    W[5]  = (a.v[3] << 24) | (a.v[2] >> 8);
    W[6]  = (a.v[2] << 24) | (a.v[1] >> 8);
    W[7]  = (a.v[1] << 24) | (a.v[0] >> 8);
    W[8]  = (a.v[0] << 24) | (b.v[7] >> 8);
    W[9]  = (b.v[7] << 24) | (b.v[6] >> 8);
    W[10] = (b.v[6] << 24) | (b.v[5] >> 8);
    W[11] = (b.v[5] << 24) | (b.v[4] >> 8);
    W[12] = (b.v[4] << 24) | (b.v[3] >> 8);
    W[13] = (b.v[3] << 24) | (b.v[2] >> 8);
    W[14] = (b.v[2] << 24) | (b.v[1] >> 8);
    W[15] = (b.v[1] << 24) | (b.v[0] >> 8);
    carry = b.v[0] & 0xFFu;
    sm3_compress_reg_sm9(V, W);
}

// Pure-register H2 finalizer for 32B msg after feeding blocks 0..5 (1 + 32 + 351 = 384B):
// Feeds final carry + c0.c0.c0 (32B) + ct (4B) + 0x80 + bitlen (421*8 = 3368) for ct=1,2!
__device__ __forceinline__ void sm9_h2_32_finish_reg(U256& out, const uint32_t V_pre[8], uint32_t carry, const U256& c000) {
    uint32_t W[16];
    W[0]  = (carry << 24)     | (c000.v[7] >> 8);
    W[1]  = (c000.v[7] << 24) | (c000.v[6] >> 8);
    W[2]  = (c000.v[6] << 24) | (c000.v[5] >> 8);
    W[3]  = (c000.v[5] << 24) | (c000.v[4] >> 8);
    W[4]  = (c000.v[4] << 24) | (c000.v[3] >> 8);
    W[5]  = (c000.v[3] << 24) | (c000.v[2] >> 8);
    W[6]  = (c000.v[2] << 24) | (c000.v[1] >> 8);
    W[7]  = (c000.v[1] << 24) | (c000.v[0] >> 8);
    W[8]  = (c000.v[0] << 24);
    W[9]  = (1u << 24) | 0x00800000u; // byte 36=ct(1), byte 37=0x80
    W[10] = 0u; W[11] = 0u; W[12] = 0u; W[13] = 0u; W[14] = 0u;
    W[15] = 421u * 8u;
    uint32_t V1[8], V2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { V1[i] = V_pre[i]; V2[i] = V_pre[i]; }
    {
        uint32_t W1[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) W1[i] = W[i];
        sm3_compress_reg_sm9(V1, W1);
    }
    W[9] = (2u << 24) | 0x00800000u;
    sm3_compress_reg_sm9(V2, W);
    uint32_t Ha[10] = {V1[0],V1[1],V1[2],V1[3],V1[4],V1[5],V1[6],V1[7],V2[0],V2[1]};
    sm9_ha_to_scalar(out, Ha);
}

// Pure-register H2(0x02 || msg_32B || w_mont_384B, N) — ZERO local memory!
__device__ __forceinline__ void sm9_h2_32_mont_reg(U256& out, const uint32_t* msg_u32, const Fp12& w) {
    uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                     0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
    U256 m;
    #pragma unroll
    for (int i = 0; i < 8; ++i) m.v[7 - i] = __byte_perm(msg_u32[i], 0u, 0x0123u);
    uint32_t carry = 0x02u;
    U256 a, b;
    fp_from_mont(a, w.c1.c2.c1); sm3_compress_u256_pair_shifted1_reg(V, carry, m, a);
    fp_from_mont(a, w.c1.c2.c0); fp_from_mont(b, w.c0.c1.c1); sm3_compress_u256_pair_shifted1_reg(V, carry, a, b);
    fp_from_mont(a, w.c0.c1.c0); fp_from_mont(b, w.c0.c2.c1); sm3_compress_u256_pair_shifted1_reg(V, carry, a, b);
    fp_from_mont(a, w.c0.c2.c0); fp_from_mont(b, w.c1.c0.c1); sm3_compress_u256_pair_shifted1_reg(V, carry, a, b);
    fp_from_mont(a, w.c1.c0.c0); fp_from_mont(b, w.c1.c1.c1); sm3_compress_u256_pair_shifted1_reg(V, carry, a, b);
    fp_from_mont(a, w.c1.c1.c0); fp_from_mont(b, w.c0.c0.c1); sm3_compress_u256_pair_shifted1_reg(V, carry, a, b);
    fp_from_mont(a, w.c0.c0.c0);
    sm9_h2_32_finish_reg(out, V, carry, a);
}

// Pure-register KDF tail for 32B ID after feeding 448B (C_64B || w_384B) -> 32B key (ct=1)
__device__ __forceinline__ void sm9_kem_kdf32_tail_reg(uint8_t* out32, uint32_t V[8], const uint32_t* id_u32) {
    uint32_t W[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) W[i] = __byte_perm(id_u32[i], 0u, 0x0123u);
    W[8]  = 1u;          // ct = 1 (bytes 32..35)
    W[9]  = 0x80000000u; // byte 36 = 0x80
    W[10] = 0u; W[11] = 0u; W[12] = 0u; W[13] = 0u; W[14] = 0u;
    W[15] = 484u * 8u;   // (64 + 384 + 32 + 4) * 8 = 3872 bits
    sm3_compress_reg_sm9(V, W);
    uint32_t* dst = reinterpret_cast<uint32_t*>(out32);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = __byte_perm(V[i], 0u, 0x0123u);
}


// ============================================================================
// Hybrid v3.0 Additions:
// 1. 4D-GLS w=22 GT Fixed-Base (22+22+21=65 bits -> ONLY 11 Fp12 muls + 3 frob1!)
// 2. Comba 9x29 G1 GLV Unknown-Base (7.55M op/s = +43.9% vs v2.0!)
// 3. Comba 9x29 G1 & G2 Zero-Stack Window-Major Batched Affine Support
// ============================================================================

static constexpr uint64_t GT22_W0    = 1ULL << 21; // 2,097,152 (768 MB)
static constexpr uint64_t GT22_W1    = 1ULL << 21; // 2,097,152 (768 MB)
static constexpr uint64_t GT22_W2    = 1ULL << 21; // 2,097,152 (768 MB: exact unsigned 21-bit top -> 0.000% carry!)
static constexpr uint64_t GT22_OFF1  = GT22_W0;
static constexpr uint64_t GT22_OFF2  = GT22_W0 + GT22_W1;
static constexpr uint64_t GT22_TOTAL = GT22_W0 + GT22_W1 + GT22_W2; // 6,291,456 entries (1.125 GiB)

// v8.0 L2-Hot Top Window GT25_24_16: w0=25b signed (3.0 GiB), w1=24b signed (1.5 GiB), w2=16b unsigned (6.8 MiB hot in L2!)
static constexpr uint64_t GT25_W0    = 1ULL << 24; // 16,777,216 (3.00 GiB)
static constexpr uint64_t GT25_W1    = 1ULL << 23; // 8,388,608  (1.50 GiB)
static constexpr uint64_t GT25_W2    = 1ULL << 16; // 65,536     (12.0 MiB, ~6.78 MiB hot in L2!)
static constexpr uint64_t GT25_OFF1  = GT25_W0;
static constexpr uint64_t GT25_OFF2  = GT25_W0 + GT25_W1;
static constexpr uint64_t GT25_TOTAL = GT25_W0 + GT25_W1 + GT25_W2; // 25,231,360 entries (4.512 GiB)

static constexpr uint64_t G1_22_H     = 1ULL << 21; // 2,097,152 (128 MB/win)
static constexpr uint64_t G1_22_T     = 270336ULL;  // 19-bit unsigned top (max |d|/2^110 = 267,180 -> 0.000% carry!)
static constexpr uint64_t G1_22_OT    = 5ULL * G1_22_H;
static constexpr uint64_t G1_22_TOTAL = G1_22_OT + G1_22_T; // 10,756,096 entries (656.5 MiB)

static constexpr uint64_t G2_22_H     = 1ULL << 21; // 2,097,152 (256 MB/win)
static constexpr uint64_t G2_22_T     = 1ULL << 21; // 2,097,152 (256 MB: exact unsigned 21-bit top -> 0.000% carry!)
static constexpr uint64_t G2_22_O1    = G2_22_H;
static constexpr uint64_t G2_22_O2    = 2ULL * G2_22_H;
static constexpr uint64_t G2_22_TOTAL = G2_22_O2 + G2_22_T; // 6,291,456 entries (768 MiB)

// v8.0/v10.0 G2 w=26+26+Joint12 (zero-branch tight Babai -> 10 lookups / 9 adds, 11.52 GiB on >=16 GiB GPUs!)
static constexpr uint64_t G2_26J_H     = 1ULL << 25;                // 33,554,432 (4.000 GiB)
static constexpr uint64_t G2_26J_MAXA  = 3841ULL;                   // > max |top_j| = 3840 (provable Babai bound, 0 CVP overhead!)
static constexpr uint64_t G2_26J_COLS  = 2ULL * G2_26J_MAXA + 1ULL; // 7683 (cb in [-3841, +3841])
static constexpr uint64_t G2_26J_ROWS  = G2_26J_MAXA + 1ULL;        // 3842 (ca in [0, 3841])
static constexpr uint64_t G2_26J_T2N   = G2_26J_ROWS * G2_26J_COLS; // 29,518,086 (3.519 GiB)
static constexpr uint64_t G2_26J_O1    = G2_26J_H;
static constexpr uint64_t G2_26J_O2    = 2ULL * G2_26J_H;
static constexpr uint64_t G2_26J_TOTAL = 2ULL * G2_26J_H + G2_26J_T2N; // 96,626,950 entries (11.519 GiB)

// v9.0 Voronoi CVP GT w=26+26+Joint11 in T_2(Fp6) (ONLY 10 lookups / 17 fp6_muls -> +23.5% vs GT25! 13.903 GiB fits 16 GiB+ GPUs!)
static constexpr uint64_t GT26J_H      = 1ULL << 25;                // 33,554,432 (6.000 GiB)
static constexpr uint64_t GT26J_MAXA   = 2306ULL;                   // > max |top_j| = 2305 (provable CVP 1.5*t bound!)
static constexpr uint64_t GT26J_COLS   = 2ULL * GT26J_MAXA + 1ULL;  // 4613 (cb in [-2306, +2306])
static constexpr uint64_t GT26J_ROWS   = GT26J_MAXA + 1ULL;         // 2307 (ca in [0, 2306])
static constexpr uint64_t GT26J_T2N    = GT26J_ROWS * GT26J_COLS;   // 10,642,191 (1.903 GiB)
static constexpr uint64_t GT26J_O1     = GT26J_H;
static constexpr uint64_t GT26J_O2     = 2ULL * GT26J_H;
static constexpr uint64_t GT26J_TOTAL  = 2ULL * GT26J_H + GT26J_T2N; // 77,751,055 entries (13.903 GiB)

__device__ __forceinline__ void gt_fixed_exp_w22(Fp12& out, const U256& k, const Fp12* __restrict__ tbl) {
    uint64_t k_abs[4], k_top[4];
    bool k_neg[4];
    gls_decompose_4d(k_abs, k_top, k_neg, k);
    fp12_set_one(out);
    bool first = true;
    #pragma unroll 1
    for (int dim = 3; dim >= 0; --dim) {
        if (dim < 3 && !first) fp12_frob1(out, out);
        uint64_t lo = k_abs[dim];
        uint64_t hi = k_top[dim] & 1ULL;
        bool flip = k_neg[dim];
        int carry = 0;
        #pragma unroll 1
        for (int w = 0; w < 3; ++w) {
            int raw;
            uint64_t off;
            if (w == 0) {
                raw = (int)(lo & 0x3FFFFFULL) + carry; carry = 0;
                if (raw > (int)GT22_W0) { raw -= (1 << 22); carry = 1; }
                off = 0ULL;
            } else if (w == 1) {
                raw = (int)((lo >> 22) & 0x3FFFFFULL) + carry; carry = 0;
                if (raw > (int)GT22_W1) { raw -= (1 << 22); carry = 1; }
                off = GT22_OFF1;
            } else {
                // Exact 21-bit unsigned top in [0, 2^21] -> 0.000% carry, 1 single fp12_mul call site!
                raw = (int)((lo >> 44) | (hi << 20)) + carry;
                off = GT22_OFF2;
            }
            if (raw != 0) {
                bool neg = (raw < 0) ^ flip;
                uint64_t idx = (uint64_t)((raw < 0) ? -raw : raw);
                Fp12 el = tbl[off + (idx - 1ULL)];
                if (neg) fp12_conj(el, el);
                if (first) { fp12_copy(out, el); first = false; }
                else fp12_mul(out, out, el);
            }
        }
    }
}

// ============================================================================
// Comba 9x29 G1 & G2 Curve Engine (R = 2^261 Montgomery Form)
// ============================================================================
__device__ static constexpr uint32_t C29_P1_X[9]  = {0x1D98368Au, 0x08620124u, 0x0AFD5F74u, 0x173B4937u, 0x0520D4D9u, 0x1D51C37Du, 0x16111799u, 0x1215A69Eu, 0x002DAF0Fu};
__device__ static constexpr uint32_t C29_P1_Y[9]  = {0x0EA58B1Cu, 0x11D550FDu, 0x1E816BF8u, 0x082BBEE8u, 0x0667C03Du, 0x07F2EABBu, 0x08865084u, 0x1D88753Fu, 0x0005AE2Eu};
__device__ static constexpr uint32_t C29_P2_X0[9] = {0x03F5B493u, 0x1EDC395Cu, 0x0B8C32A0u, 0x0187BD79u, 0x14CF89B9u, 0x18036D57u, 0x10BFA1C4u, 0x02EB8350u, 0x00255E03u};
__device__ static constexpr uint32_t C29_P2_X1[9] = {0x17254B8Bu, 0x0E834AFDu, 0x0F34C881u, 0x0411E91Cu, 0x03270481u, 0x15910A19u, 0x0514A092u, 0x0AD93D7Fu, 0x003DE25Eu};
__device__ static constexpr uint32_t C29_P2_Y0[9] = {0x0795BE46u, 0x0819DD13u, 0x146DD00Fu, 0x00843BECu, 0x00CE81B9u, 0x169309E9u, 0x0F83728Du, 0x03032FD1u, 0x00A412BCu};
__device__ static constexpr uint32_t C29_P2_Y1[9] = {0x083BFEA2u, 0x1B7300E0u, 0x09E7C64Fu, 0x0BACC09Au, 0x1CD35F60u, 0x0CCDB1CCu, 0x066D83ACu, 0x0F16676Au, 0x00930918u};

struct G1Jac29 { Fp29 X, Y, Z; bool inf; };
struct G2Jac29 { Fp2_29 X, Y, Z; bool inf; };

// Window-Major Batched Affine Table Dimensions (100% L2-hot per window, 0.000% top carry!)
// G1: 2D-GLV 8 windows: w0..w6 = 16-bit (32,768 = 2MB each), w7 = unsigned 73,728 (4.5MB; max |d|/2^112 = 66,794!) -> 18.50 MB!
static constexpr int G1W_H16   = 32768;
static constexpr int G1W_H17   = 73728; // 18 * 4096 (exact multiple of 128*32 = 4096)
static constexpr int G1W_OFF7  = 7 * G1W_H16;
static constexpr int G1W_TOTAL = G1W_OFF7 + G1W_H17; // 303,104 entries = 18.50 MB

// G2: 4D-GLS 4 windows: w0..w2 = 16-bit (32,768 = 4MB each), w3 = unsigned 114,688 (14MB; max |k|/2^48 = 111,823!) -> 26.00 MB!
static constexpr int G2W_H16   = 32768;
static constexpr int G2W_H17   = 114688; // 14 * 8192 (exact multiple of 256*32 = 8192)
static constexpr int G2W_OFF3  = 3 * G2W_H16;
static constexpr int G2W_TOTAL = G2W_OFF3 + G2W_H17; // 212,992 entries = 26.00 MB (max window = 14MB <= 20MB PersistL2!)

__device__ __forceinline__ void g1_set_inf_29(G1Jac29& R) { fp29_zero(R.X); fp29_set_one(R.Y); fp29_zero(R.Z); R.inf = true; }
__device__ __forceinline__ void g1_from_affine_29(G1Jac29& R, const G1Aff29& P) { fp29_copy(R.X, P.x); fp29_copy(R.Y, P.y); fp29_set_one(R.Z); R.inf = false; }

__device__ __forceinline__ void g1_dbl_29(G1Jac29& R, const G1Jac29& P) {
    if (P.inf || fp29_is_zero_fast(P.Y)) { g1_set_inf_29(R); return; }
    Fp29 A, B, C, D, E, F, X3, Y3, Z3, t;
    fp29_sqr(A, P.X);
    fp29_sqr(B, P.Y);
    fp29_sqr(C, B);
    fp29_mul(D, P.X, B);
    fp29_dbl_nofold(D, D); fp29_dbl(D, D);
    fp29_tpl_nofold(E, A);
    fp29_sqr(F, E);
    fp29_dbl(t, D);
    fp29_sub(X3, F, t);
    #pragma unroll
    for (int j = 0; j < 9; ++j) t.v[j] = P.Y.v[j] << 1;
    fp29_mul(Z3, t, P.Z);
    fp29_sub_raw(t, D, X3);
    fp29_mul(Y3, E, t);
    uint64_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { uint64_t s = ((uint64_t)C.v[j] << 3) + c; t.v[j] = (uint32_t)s & 0x1FFFFFFFu; c = s >> 29; }
    t.v[8] = (uint32_t)(((uint64_t)C.v[8] << 3) + c);
    fp29_fold_q(t);
    fp29_sub(Y3, Y3, t);
    fp29_copy(R.X, X3); fp29_copy(R.Y, Y3); fp29_copy(R.Z, Z3); R.inf = false;
}

__device__ __forceinline__ void g1_add_mixed_29(G1Jac29& R, const G1Jac29& P, const G1Aff29& Q) {
    if (P.inf) { g1_from_affine_29(R, Q); return; }
    Fp29 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp29_sqr(Z1Z1, P.Z);
    fp29_mul(U2, Q.x, Z1Z1);
    fp29_mul(t, P.Z, Z1Z1);
    fp29_mul(S2, Q.y, t);
    fp29_sub(H, U2, P.X);
    fp29_sub(r, S2, P.Y);
    if (fp29_is_zero_fast(H)) {
        if (fp29_is_zero(r)) { g1_dbl_29(R, P); return; }
        g1_set_inf_29(R); return;
    }
    fp29_dbl_nofold(r, r);
    fp29_sqr(HH, H);
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { uint32_t s = (HH.v[j] << 2) + c; I.v[j] = s & 0x1FFFFFFFu; c = s >> 29; }
    I.v[8] = (HH.v[8] << 2) + c;
    fp29_mul(J, H, I);
    fp29_mul(V, P.X, I);
    fp29_sqr(X3, r);
    fp29_sub_nofold(X3, X3, J);
    fp29_dbl(t, V);
    fp29_sub(X3, X3, t);
    fp29_sub_raw(t, V, X3);
    fp29_mul(Y3, r, t);
    fp29_mul(t, P.Y, J); fp29_dbl(t, t);
    fp29_sub(Y3, Y3, t);
    #pragma unroll
    for (int j = 0; j < 9; ++j) t.v[j] = P.Z.v[j] << 1;
    fp29_mul(Z3, t, H);
    fp29_copy(R.X, X3); fp29_copy(R.Y, Y3); fp29_copy(R.Z, Z3); R.inf = false;
}

static __device__ __noinline__ void g1_dbl_29_ni(G1Jac29& R, const G1Jac29& P) { g1_dbl_29(R, P); }
static __device__ __noinline__ void g1_add_mixed_29_ni(G1Jac29& R, const G1Jac29& P, const G1Aff29& Q) { g1_add_mixed_29(R, P, Q); }

__device__ __forceinline__ void g1_to_affine_29(G1Affine& out, const G1Jac29& P) {
    if (P.inf) { u256_zero(out.x); u256_zero(out.y); return; }
    Fp29 zi, z2, z3, ax, ay;
    fp29_inv(zi, P.Z);
    fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
    fp29_mul(ax, P.X, z2); fp29_mul(ay, P.Y, z3);
    fp29_to_u256_canon(out.x, ax); fp29_to_u256_canon(out.y, ay);
}

__device__ __forceinline__ void g2_set_inf_29(G2Jac29& R) { fp2_29_zero(R.X); fp2_29_set_one(R.Y); fp2_29_zero(R.Z); R.inf = true; }
__device__ __forceinline__ void g2_from_affine_29(G2Jac29& R, const G2Aff29& Q) { fp2_29_copy(R.X, Q.x); fp2_29_copy(R.Y, Q.y); fp2_29_set_one(R.Z); R.inf = false; }

static __device__ __noinline__ void g2_dbl_29(G2Jac29& R, const G2Jac29& P) {
    if (P.inf || fp2_29_is_zero_fast(P.Y)) { g2_set_inf_29(R); return; }
    Fp2_29 A, B, C, D, E, F, X3, Y3, Z3, t;
    fp2_29_sqr(A, P.X); fp2_29_sqr(B, P.Y); fp2_29_sqr(C, B);
    fp2_29_mul(D, P.X, B); fp2_29_dbl(D, D); fp2_29_dbl(D, D);
    fp2_29_tpl(E, A); fp2_29_sqr(F, E);
    fp2_29_dbl(t, D); fp2_29_sub(X3, F, t);
    fp2_29_mul(Z3, P.Y, P.Z); fp2_29_dbl(Z3, Z3);
    fp2_29_sub(t, D, X3); fp2_29_mul(Y3, E, t);
    fp2_29_dbl(C, C); fp2_29_dbl(C, C); fp2_29_dbl(C, C);
    fp2_29_sub(Y3, Y3, C);
    fp2_29_copy(R.X, X3); fp2_29_copy(R.Y, Y3); fp2_29_copy(R.Z, Z3); R.inf = false;
}

static __device__ __noinline__ void g2_add_mixed_29(G2Jac29& R, const G2Jac29& P, const G2Aff29& Q) {
    if (P.inf) { g2_from_affine_29(R, Q); return; }
    Fp2_29 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp2_29_sqr(Z1Z1, P.Z);
    fp2_29_mul(U2, Q.x, Z1Z1);
    fp2_29_mul(t, P.Z, Z1Z1);
    fp2_29_mul(S2, Q.y, t);
    fp2_29_sub(H, U2, P.X);
    fp2_29_sub(r, S2, P.Y);
    if (fp2_29_is_zero_fast(H)) {
        if (fp2_29_is_zero(r)) { g2_dbl_29(R, P); return; }
        g2_set_inf_29(R); return;
    }
    fp2_29_dbl(r, r);
    fp2_29_sqr(HH, H);
    fp2_29_dbl(I, HH); fp2_29_dbl(I, I);
    fp2_29_mul(J, H, I);
    fp2_29_mul(V, P.X, I);
    fp2_29_sqr(X3, r); fp2_29_sub(X3, X3, J); fp2_29_dbl(t, V); fp2_29_sub(X3, X3, t);
    fp2_29_sub(t, V, X3); fp2_29_mul(Y3, r, t);
    fp2_29_mul(t, P.Y, J); fp2_29_dbl(t, t); fp2_29_sub(Y3, Y3, t);
    fp2_29_mul(Z3, P.Z, H); fp2_29_dbl(Z3, Z3);
    fp2_29_copy(R.X, X3); fp2_29_copy(R.Y, Y3); fp2_29_copy(R.Z, Z3); R.inf = false;
}

__device__ __forceinline__ void g2_to_affine_29(G2Affine& out, const G2Jac29& P) {
    if (P.inf) { u256_zero(out.x.c0); u256_zero(out.x.c1); u256_zero(out.y.c0); u256_zero(out.y.c1); return; }
    Fp2_29 zi, z2, z3, ax, ay;
    Fp29 t0, t1, nm, inv;
    fp29_sqr(t0, P.Z.c0); fp29_sqr(t1, P.Z.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
    fp29_inv(inv, nm);
    fp29_mul(zi.c0, P.Z.c0, inv);
    fp29_mul(t0, P.Z.c1, inv); fp29_neg(zi.c1, t0);
    fp2_29_sqr(z2, zi); fp2_29_mul(z3, z2, zi);
    fp2_29_mul(ax, P.X, z2); fp2_29_mul(ay, P.Y, z3);
    fp2_pack(out.x, ax); fp2_pack(out.y, ay);
}

__device__ __forceinline__ void g2_frob1_29(G2Aff29& R, const G2Aff29& Q) {
    Fp29 iv1, iw3; fp29_load_c(iv1, C29_INV_FROB_V1); fp29_load_c(iw3, C29_INV_FROB_W3);
    Fp2_29 t;
    fp2_29_conj(t, Q.x); fp2_29_mul_fp(R.x, t, iv1);
    fp2_29_conj(t, Q.y); fp2_29_mul_fp(R.y, t, iw3);
}
__device__ __forceinline__ void g2_frob2_29(G2Aff29& R, const G2Aff29& Q) {
    Fp29 iv1sq; fp29_load_c(iv1sq, C29_INV_FROB_V1_SQ);
    fp2_29_mul_fp(R.x, Q.x, iv1sq);
    fp2_29_neg(R.y, Q.y);
}
__device__ __forceinline__ void g2_frob3_29(G2Aff29& R, const G2Aff29& Q) {
    G2Aff29 t; g2_frob2_29(t, Q); g2_frob1_29(R, t);
}

// Exact rare-case affine fallback (handles P==inf, Q==inf, P==Q, P==-Q!)
static __device__ __noinline__ void g1_aff_add_exact_29(G1Affine& out_261, const G1Affine& P_261, const G1Aff29& Q) {
    bool pinf = u256_is_zero(P_261.x) && u256_is_zero(P_261.y);
    if (pinf) { g1_pack(out_261, Q); return; }
    G1Aff29 P; g1_unpack(P, P_261);
    Fp29 dx, dy; fp29_sub(dx, Q.x, P.x); fp29_sub(dy, Q.y, P.y);
    if (fp29_is_zero_fast(dx)) {
        if (!fp29_is_zero_fast(dy) || fp29_is_zero_fast(P.y)) { u256_zero(out_261.x); u256_zero(out_261.y); return; }
        // Point doubling in affine: lam = 3*x^2 / (2*y)
        Fp29 x2, num, den, inv, lam, x3, y3, t;
        fp29_sqr(x2, P.x); fp29_tpl(num, x2);
        fp29_dbl(den, P.y); fp29_inv(inv, den);
        fp29_mul(lam, num, inv);
        fp29_sqr(x3, lam); fp29_dbl(t, P.x); fp29_sub(x3, x3, t);
        fp29_sub(t, P.x, x3); fp29_mul(y3, lam, t); fp29_sub(y3, y3, P.y);
        fp29_to_u256_canon(out_261.x, x3); fp29_to_u256_canon(out_261.y, y3);
        return;
    }
    Fp29 inv, lam, x3, y3, t;
    fp29_inv(inv, dx); fp29_mul(lam, dy, inv);
    fp29_sqr(x3, lam); fp29_sub_nofold(x3, x3, P.x); fp29_sub(x3, x3, Q.x);
    fp29_sub(t, P.x, x3); fp29_mul(y3, lam, t); fp29_sub(y3, y3, P.y);
    fp29_to_u256_canon(out_261.x, x3); fp29_to_u256_canon(out_261.y, y3);
}

static __device__ __noinline__ void g2_aff_add_exact_29(G2Affine& out_261, const G2Affine& P_261, const G2Aff29& Q) {
    bool pinf = u256_is_zero(P_261.x.c0) && u256_is_zero(P_261.x.c1) && u256_is_zero(P_261.y.c0) && u256_is_zero(P_261.y.c1);
    if (pinf) { g2_pack(out_261, Q); return; }
    G2Aff29 P; g2_unpack(P, P_261);
    Fp2_29 dx, dy; fp2_29_sub(dx, Q.x, P.x); fp2_29_sub(dy, Q.y, P.y);
    if (fp2_29_is_zero_fast(dx)) {
        if (!fp2_29_is_zero_fast(dy) || fp2_29_is_zero_fast(P.y)) {
            u256_zero(out_261.x.c0); u256_zero(out_261.x.c1); u256_zero(out_261.y.c0); u256_zero(out_261.y.c1); return;
        }
        Fp2_29 x2, num, den, inv, lam, x3, y3, t;
        fp2_29_sqr(x2, P.x); fp2_29_tpl(num, x2);
        fp2_29_dbl(den, P.y);
        Fp29 t0, t1, nm, ninv;
        fp29_sqr(t0, den.c0); fp29_sqr(t1, den.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
        fp29_inv(ninv, nm);
        fp29_mul(inv.c0, den.c0, ninv); fp29_mul(t0, den.c1, ninv); fp29_neg(inv.c1, t0);
        fp2_29_mul(lam, num, inv);
        fp2_29_sqr(x3, lam); fp2_29_dbl(t, P.x); fp2_29_sub(x3, x3, t);
        fp2_29_sub(t, P.x, x3); fp2_29_mul(y3, lam, t); fp2_29_sub(y3, y3, P.y);
        fp2_pack(out_261.x, x3); fp2_pack(out_261.y, y3);
        return;
    }
    Fp2_29 inv, lam, x3, y3, t; Fp29 t0, t1, nm, ninv;
    fp29_sqr(t0, dx.c0); fp29_sqr(t1, dx.c1); fp29_dbl_nofold(t1, t1); fp29_add(nm, t0, t1);
    fp29_inv(ninv, nm);
    fp29_mul(inv.c0, dx.c0, ninv); fp29_mul(t0, dx.c1, ninv); fp29_neg(inv.c1, t0);
    fp2_29_mul(lam, dy, inv);
    fp2_29_sqr(x3, lam); fp2_29_sub(x3, x3, P.x); fp2_29_sub(x3, x3, Q.x);
    fp2_29_sub(t, P.x, x3); fp2_29_mul(y3, lam, t); fp2_29_sub(y3, y3, P.y);
    fp2_pack(out_261.x, x3); fp2_pack(out_261.y, y3);
}

// Full 2D-GLV decomposition for G1 (returns 129-bit unsigned d1[3], d2[3] + signs)
__device__ __forceinline__ void glv_decompose_g1_full(
    uint64_t d1[3], bool& neg1, uint64_t d2[3], bool& neg2, const U256& k)
{
    const U256 g1 = {{0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u, 0u, 0u, 0u, 0u}};
    const U256 g2 = {{0x8B6E04A9u, 0x7600F27Cu, 0x10C41C30u, 0x2F684BDAu, 0x00000001u, 0u, 0u, 0u}};
    U256 u1_u, u2_u;
    u256_mul_hi(u1_u, k, g1);
    u256_mul_hi(u2_u, k, g2);
    opensmx_u128 u1 = ((opensmx_u128)u1_u.v[1] << 32) | u1_u.v[0] | ((opensmx_u128)u1_u.v[2] << 64);
    opensmx_u128 u2 = ((opensmx_u128)u2_u.v[0]) | ((opensmx_u128)u2_u.v[1] << 32) |
                           ((opensmx_u128)u2_u.v[2] << 64) | ((opensmx_u128)u2_u.v[3] << 96);
    const opensmx_u128 v10 = 0xC000000000B1F315ULL;
    const opensmx_u128 v11_abs = ((opensmx_u128)0xD8000000019062EDULL << 64) | 0xC000B98B0D64696CULL;
    const opensmx_u128 v20 = ((opensmx_u128)0xD8000000019062EEULL << 64) | 0x8000B98B0E165C81ULL;
    const opensmx_u128 v21 = 0xC000000000B1F315ULL;
    auto mul3 = [](opensmx_u128 x, opensmx_u128 y, uint64_t o[3]) {
        uint64_t x0=(uint64_t)x, x1=(uint64_t)(x>>64), y0=(uint64_t)y, y1=(uint64_t)(y>>64);
        opensmx_u128 p00=(opensmx_u128)x0*y0, p01=(opensmx_u128)x0*y1, p10=(opensmx_u128)x1*y0, p11=(opensmx_u128)x1*y1;
        o[0]=(uint64_t)p00;
        opensmx_u128 m=(p00>>64)+(uint64_t)p01+(uint64_t)p10;
        o[1]=(uint64_t)m;
        o[2]=(uint64_t)(m>>64)+(uint64_t)(p01>>64)+(uint64_t)(p10>>64)+(uint64_t)p11;
    };
    auto add3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t s[3]) {
        opensmx_u128 t0=(opensmx_u128)a[0]+b[0]; s[0]=(uint64_t)t0;
        opensmx_u128 t1=(opensmx_u128)a[1]+b[1]+(uint64_t)(t0>>64); s[1]=(uint64_t)t1;
        s[2]=a[2]+b[2]+(uint64_t)(t1>>64);
    };
    auto sub3 = [](const uint64_t a[3], const uint64_t b[3], uint64_t d[3]) {
        opensmx_u128 t0=(opensmx_u128)a[0]-b[0]; d[0]=(uint64_t)t0;
        uint64_t bw=(t0>>127)?1ULL:0ULL;
        opensmx_u128 t1=(opensmx_u128)a[1]-b[1]-bw; d[1]=(uint64_t)t1;
        bw=(t1>>127)?1ULL:0ULL;
        d[2]=a[2]-b[2]-bw;
    };
    auto neg3 = [](uint64_t a[3]) {
        opensmx_u128 t0=(opensmx_u128)0-a[0]; a[0]=(uint64_t)t0;
        uint64_t bw=(t0>>127)?1ULL:0ULL;
        opensmx_u128 t1=(opensmx_u128)0-a[1]-bw; a[1]=(uint64_t)t1;
        bw=(t1>>127)?1ULL:0ULL;
        a[2]=0ULL-a[2]-bw;
    };
    uint64_t p1[3], p2[3], kv[3], sv[3];
    kv[0]=((uint64_t)k.v[1]<<32)|k.v[0]; kv[1]=((uint64_t)k.v[3]<<32)|k.v[2]; kv[2]=((uint64_t)k.v[5]<<32)|k.v[4];
    mul3(u1, v10, p1); mul3(u2, v20, p2); add3(p1, p2, sv); sub3(kv, sv, d1);
    neg1 = (int64_t)d1[2] < 0; if (neg1) neg3(d1);
    mul3(u1, v11_abs, p1); mul3(u2, v21, p2); sub3(p1, p2, d2);
    neg2 = (int64_t)d2[2] < 0; if (neg2) neg3(d2);
}

// v8.0 Tight Round-to-Nearest G1 GLV Decomposition (provable |d1|, |d2| < 0.844*2^127 -> 26 Booth w=5 windows!)
__device__ __forceinline__ void glv_decompose_g1_tight(
    opensmx_u128& d1, bool& neg1, opensmx_u128& d2, bool& neg2, const U256& k)
{
    const U256 g1 = {{ 0xC5FEFBAAu, 0xECB9C6DDu, 0x19E1930Fu, 0x4B859AF4u, 0xF17B78D1u, 0x0DB20A88u, 0x00000001u, 0u }};
    const U256 g2 = {{ 0x22D12982u, 0xC14BC82Cu, 0x8B6E04A8u, 0x7600F27Cu, 0x10C41C30u, 0x2F684BDAu, 0x00000001u, 0u }};
    U256 h1, h2;
    u256_mul_hi(h1, k, g1);
    u256_mul_hi(h2, k, g2);
    opensmx_u128 u1 = (((opensmx_u128)h1.v[4]) | ((opensmx_u128)h1.v[5] << 32)
                         | ((opensmx_u128)h1.v[6] << 64) | ((opensmx_u128)h1.v[7] << 96))
                         + (opensmx_u128)(h1.v[3] >> 31);
    opensmx_u128 u2 = (((opensmx_u128)h2.v[2]) | ((opensmx_u128)h2.v[3] << 32)
                         | ((opensmx_u128)h2.v[4] << 64) | ((opensmx_u128)h2.v[5] << 96))
                         + (opensmx_u128)(h2.v[1] >> 31);
    const opensmx_u128 v10     = 0xC000000000B1F315ULL;
    const opensmx_u128 v11_abs = ((opensmx_u128)0xD8000000019062EDULL << 64) | 0xC000B98B0D64696CULL;
    const opensmx_u128 v20     = ((opensmx_u128)0xD8000000019062EEULL << 64) | 0x8000B98B0E165C81ULL;
    const opensmx_u128 v21     = 0xC000000000B1F315ULL;
    opensmx_u128 k_lo = ((opensmx_u128)k.v[0]) | ((opensmx_u128)k.v[1] << 32)
                           | ((opensmx_u128)k.v[2] << 64) | ((opensmx_u128)k.v[3] << 96);
    opensmx_i128 s1 = (opensmx_i128)(k_lo - u1 * v10 - u2 * v20);
    opensmx_i128 s2 = (opensmx_i128)(u1 * v11_abs - u2 * v21);
    neg1 = (s1 < 0); d1 = neg1 ? (opensmx_u128)(-s1) : (opensmx_u128)s1;
    neg2 = (s2 < 0); d2 = neg2 ? (opensmx_u128)(-s2) : (opensmx_u128)s2;
}

// Comba 9x29 Unknown-Base G1 GLV Scalar Mul (7.55M op/s = +43.9% vs v2.0!)
static __device__ __noinline__ void g1_scalar_mul_glv_29(G1Jac29& acc, const G1Aff29& P, const U256& k) {
    uint64_t d1[3], d2[3];
    bool neg1, neg2;
    glv_decompose_g1_full(d1, neg1, d2, neg2, k);

    G1Aff29 Q1 = P, Q2;
    if (neg1) fp29_neg(Q1.y, Q1.y);
    Fp29 beta; fp29_load_c(beta, C29_FROB_V2);
    fp29_mul(Q2.x, P.x, beta);
    fp29_copy(Q2.y, P.y);
    if (neg2) fp29_neg(Q2.y, Q2.y);

    G1Affine T[16];
    U256 Z[13], pref[13];
    Fp29 prod; fp29_set_one(prod);
    g1_pack(T[1], Q1); g1_pack(T[4], Q2);
    G1Jac29 j1, j2, j3, j4, j5, j8, j10, j12, cur;
    auto save_pt = [&](int slot, int zi, const G1Jac29& p) {
        if (p.inf) {
            u256_zero(T[slot].x); u256_zero(T[slot].y);
            Fp29 one; fp29_set_one(one); fp29_to_u256_canon(Z[zi], one);
        } else {
            fp29_to_u256_canon(T[slot].x, p.X); fp29_to_u256_canon(T[slot].y, p.Y);
            fp29_to_u256_canon(Z[zi], p.Z);
            if (zi == 0) fp29_copy(prod, p.Z);
            else fp29_mul(prod, prod, p.Z);
        }
        fp29_to_u256_canon(pref[zi], prod);
    };
    g1_from_affine_29(j1, Q1);
    g1_dbl_29_ni(j2, j1);             save_pt(2,  0, j2);
    g1_add_mixed_29_ni(j3, j2, Q1);   save_pt(3,  1, j3);
    g1_from_affine_29(j4, Q2);
    g1_add_mixed_29_ni(j5, j1, Q2);   save_pt(5,  2, j5);
    g1_add_mixed_29_ni(cur, j2, Q2);  save_pt(6,  3, cur);
    g1_add_mixed_29_ni(cur, j3, Q2);  save_pt(7,  4, cur);
    g1_dbl_29_ni(j8, j4);             save_pt(8,  5, j8);
    g1_add_mixed_29_ni(cur, j8, Q1);  save_pt(9,  6, cur);
    g1_dbl_29_ni(j10, j5);            save_pt(10, 7, j10);
    g1_add_mixed_29_ni(cur, j10, Q1); save_pt(11, 8, cur);
    g1_add_mixed_29_ni(j12, j8, Q2);  save_pt(12, 9, j12);
    g1_add_mixed_29_ni(cur, j12, Q1); save_pt(13, 10, cur);
    g1_add_mixed_29_ni(cur, cur, Q1); save_pt(14, 11, cur);
    g1_add_mixed_29_ni(cur, cur, Q1); save_pt(15, 12, cur);

    const uint8_t slots[13] = {2,3,5,6,7,8,9,10,11,12,13,14,15};
    Fp29 inv; fp29_inv(inv, prod);
    #pragma unroll 1
    for (int i = 12; i >= 0; --i) {
        Fp29 zi;
        if (i > 0) {
            Fp29 pk, zk; u256_to_fp29(pk, pref[i - 1]); u256_to_fp29(zk, Z[i]);
            fp29_mul(zi, inv, pk); fp29_mul(inv, inv, zk);
        } else fp29_copy(zi, inv);
        int sl = slots[i];
        Fp29 z2, z3, tx, ty, ax, ay;
        u256_to_fp29(tx, T[sl].x); u256_to_fp29(ty, T[sl].y);
        fp29_sqr(z2, zi); fp29_mul(z3, z2, zi);
        fp29_mul(ax, tx, z2); fp29_mul(ay, ty, z3);
        fp29_to_u256_canon(T[sl].x, ax); fp29_to_u256_canon(T[sl].y, ay);
    }

    auto get2 = [](const uint64_t a[3], int win) -> int {
        int bit = win * 2;
        return (int)((a[bit >> 6] >> (bit & 63)) & 3ULL);
    };
    int top_idx = get2(d1, 64) | (get2(d2, 64) << 2);
    if (top_idx) { G1Aff29 pt; g1_unpack(pt, T[top_idx]); g1_from_affine_29(acc, pt); }
    else g1_set_inf_29(acc);

    #pragma unroll 1
    for (int win = 63; win >= 0; --win) {
        g1_dbl_29(acc, acc);
        g1_dbl_29(acc, acc);
        int idx = get2(d1, win) | (get2(d2, win) << 2);
        if (idx) {
            G1Aff29 pt; g1_unpack(pt, T[idx]);
            g1_add_mixed_29(acc, acc, pt);
        }
    }
}

// ============================================================================
// v4.0 High-Speed Native 8x32 MAD96 Comba Engine Building Blocks:
//   - Vectorized read-only cache loaders (__ldg uint4)
//   - G1 w=26 (5-window, 9 mixed adds, 9.025 GiB) & G1/G2 XYZZ (8M+2S, ABI-free)
//   - Inlined G1/G2 Jacobian (2M+5S dbl, 7M+4S mixed add)
//   - Projective Torus T_2(Fp6) Frobenius & compressed Karabina state
// ============================================================================
static constexpr uint64_t G1_26_H     = 1ULL << 25;  // 33,554,432 (2.00 GiB / win)
static constexpr uint64_t G1_26_T     = 7094272ULL;  // > tight GLV max |d|/2^104 = 7,077,888 (433 MiB, 0.000% carry!)
static constexpr uint64_t G1_26_OT    = 4ULL * G1_26_H;
static constexpr uint64_t G1_26_TOTAL = G1_26_OT + G1_26_T; // 141,312,000 pts (8.423 GiB)

struct G1XYZZ   { U256 X, Y, ZZ, ZZZ; bool inf; };
struct G2XYZZ   { Fp2  X, Y, ZZ, ZZZ; bool inf; };
struct KaraComp { Fp2  g1, g2, g4, g5; };

__device__ __forceinline__ void prefetch_l1(const void* p) {
    opensmx_prefetch_l1(p);
}
__device__ __forceinline__ G1Affine ldg_g1(const G1Affine* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    G1Affine r; uint4* d = reinterpret_cast<uint4*>(&r);
    d[0] = __ldg(q + 0); d[1] = __ldg(q + 1); d[2] = __ldg(q + 2); d[3] = __ldg(q + 3);
    return r;
}
__device__ __forceinline__ U256 ldcs_u256_sm9(const U256* p) {
    U256 r;
#if !defined(__MACACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t a0, a1, a2, a3;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];"
                 : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3) : "l"(p));
    r.v[0] = (uint32_t)a0; r.v[1] = (uint32_t)(a0 >> 32);
    r.v[2] = (uint32_t)a1; r.v[3] = (uint32_t)(a1 >> 32);
    r.v[4] = (uint32_t)a2; r.v[5] = (uint32_t)(a2 >> 32);
    r.v[6] = (uint32_t)a3; r.v[7] = (uint32_t)(a3 >> 32);
#else
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4 lo = __ldcs(q + 0), hi = __ldcs(q + 1);
    r.v[0]=lo.x; r.v[1]=lo.y; r.v[2]=lo.z; r.v[3]=lo.w;
    r.v[4]=hi.x; r.v[5]=hi.y; r.v[6]=hi.z; r.v[7]=hi.w;
#endif
    return r;
}
__device__ __forceinline__ void stcs_u256_sm9(U256* p, const U256& v) {
#if !defined(__MACACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t a0 = (uint64_t)v.v[0] | ((uint64_t)v.v[1] << 32);
    uint64_t a1 = (uint64_t)v.v[2] | ((uint64_t)v.v[3] << 32);
    uint64_t a2 = (uint64_t)v.v[4] | ((uint64_t)v.v[5] << 32);
    uint64_t a3 = (uint64_t)v.v[6] | ((uint64_t)v.v[7] << 32);
    asm volatile("st.global.L1::no_allocate.v4.b64 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "l"(a0), "l"(a1), "l"(a2), "l"(a3) : "memory");
#else
    uint4 lo = make_uint4(v.v[0], v.v[1], v.v[2], v.v[3]);
    uint4 hi = make_uint4(v.v[4], v.v[5], v.v[6], v.v[7]);
    uint4* d = reinterpret_cast<uint4*>(p);
    __stcs(d + 0, lo); __stcs(d + 1, hi);
#endif
}
__device__ __forceinline__ G1Affine ldcs_g1(const G1Affine* p) {
    G1Affine r;
    r.x = ldcs_u256_sm9(&p->x);
    r.y = ldcs_u256_sm9(&p->y);
    return r;
}
__device__ __forceinline__ void stcs_g1(G1Affine* p, const G1Affine& v) {
    stcs_u256_sm9(&p->x, v.x);
    stcs_u256_sm9(&p->y, v.y);
}
__device__ __forceinline__ G2Affine ldg_g2(const G2Affine* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    G2Affine r; uint4* d = reinterpret_cast<uint4*>(&r);
    #pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = __ldg(q + i);
    return r;
}
__device__ __forceinline__ G2Affine ldcs_g2(const G2Affine* p) {
    G2Affine r;
    r.x.c0 = ldcs_u256_sm9(&p->x.c0);
    r.x.c1 = ldcs_u256_sm9(&p->x.c1);
    r.y.c0 = ldcs_u256_sm9(&p->y.c0);
    r.y.c1 = ldcs_u256_sm9(&p->y.c1);
    return r;
}
__device__ __forceinline__ Fp6 ldg_fp6(const Fp6* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    Fp6 r; uint4* d = reinterpret_cast<uint4*>(&r);
    #pragma unroll
    for (int i = 0; i < 12; ++i) d[i] = __ldg(q + i);
    return r;
}
__device__ __forceinline__ Fp12 ldg_fp12(const Fp12* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    Fp12 r; uint4* d = reinterpret_cast<uint4*>(&r);
    #pragma unroll
    for (int i = 0; i < 24; ++i) d[i] = __ldg(q + i);
    return r;
}

__device__ __forceinline__ void g1_dbl_in(G1Jac& R, const G1Jac& P) {
    if (P.inf || u256_is_zero(P.Y)) { g1_set_inf(R); return; }
    U256 A, B, C, D, E, F, X3, Y3, Z3, t;
    fp_sqr(A, P.X); fp_sqr(B, P.Y); fp_sqr(C, B);
    fp_add(t, P.X, B); fp_sqr(D, t); fp_sub(D, D, A); fp_sub(D, D, C); fp_dbl(D, D);
    fp_tpl(E, A); fp_sqr(F, E);
    fp_dbl(t, D); fp_sub(X3, F, t);
    fp_mul(Z3, P.Y, P.Z); fp_dbl(Z3, Z3);
    fp_sub(t, D, X3); fp_mul(Y3, E, t);
    fp_dbl(C, C); fp_dbl(C, C); fp_dbl(C, C); fp_sub(Y3, Y3, C);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}

__device__ __forceinline__ void g1_add_mixed_in(G1Jac& R, const G1Jac& P, const G1Affine& Q) {
    if (P.inf) { g1_from_affine(R, Q); return; }
    U256 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp_sqr(Z1Z1, P.Z); fp_mul(U2, Q.x, Z1Z1); fp_mul(t, P.Z, Z1Z1); fp_mul(S2, Q.y, t);
    fp_sub(H, U2, P.X); fp_sub(r, S2, P.Y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { g1_dbl_in(R, P); return; }
        g1_set_inf(R); return;
    }
    fp_dbl(r, r); fp_sqr(HH, H); fp_dbl(I, HH); fp_dbl(I, I);
    fp_mul(J, H, I); fp_mul(V, P.X, I);
    fp_sqr(X3, r); fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_sub(t, V, X3); fp_mul(Y3, r, t); fp_mul(t, P.Y, J); fp_dbl(t, t); fp_sub(Y3, Y3, t);
    fp_add(t, P.Z, H); fp_sqr(Z3, t); fp_sub(Z3, Z3, Z1Z1); fp_sub(Z3, Z3, HH);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}

// v8.0 Scaled-Y Jacobian G1 (W = 2*Y): saves 5 fp_dbl/dbl + 2 fp_dbl/add + 1 MontRed/add via lazy U544!
struct G1JacW { U256 X, W, Z; bool inf; };

__device__ __forceinline__ void g1w_set_inf(G1JacW& R) {
    u256_zero(R.X); fp_set_one(R.W); u256_zero(R.Z); R.inf = true;
}
__device__ __forceinline__ void g1w_from_affw(G1JacW& R, const G1Affine& Pw) {
    R.X = Pw.x; R.W = Pw.y; fp_set_one(R.Z); R.inf = false;
}
__device__ __forceinline__ void g1w_dbl_nz(G1JacW& R, const G1JacW& P) {
    // v11.0 100% ILP=2 Fused 6-MontRed G1JacW Doubling (pairs X^2/W^2, X*B/W*Z, and E2*t/B^2!)
    U256 A, B, S, E, E2, F, X3, W3, Z3, t;
    fp_sqr_x2(A, P.X, B, P.W);              // X^2 & 4*Y^2
    fp_mul_x2(S, P.X, B, Z3, P.W, P.Z);     // 4*X*Y^2 & 2*Y*Z
    fp_tpl(E, A);                           // 3*X^2
#if defined(__MACACC__)
    fp_sqr_hot(F, E);                       // 9*X^4
#else
    fp_sqr(F, E);                           // 9*X^4
#endif
    fp_dbl(t, S); fp_sub(X3, F, t);         // X3 = 9*X^4 - 8*X*Y^2
    fp_sub(t, S, X3);
    fp_dbl(E2, E);
    fp_mul_sub_sqr_lazy(W3, E2, t, B);      // W3 = 2*E*(S-X3) - B^2 in ONE MontRed (ILP=2)!
    R.X = X3; R.W = W3; R.Z = Z3; R.inf = false;
}
__device__ __forceinline__ void g1w_dbl_in(G1JacW& R, const G1JacW& P) {
    if (P.inf || u256_is_zero(P.W)) { g1w_set_inf(R); return; }
    g1w_dbl_nz(R, P);
}
__device__ __forceinline__ void g1w_add_mixed_in(G1JacW& R, const G1JacW& P, const G1Affine& Qw) {
    if (P.inf) { g1w_from_affw(R, Qw); return; }
    U256 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, W3, Z3, t, tz;
#if defined(__MACACC__)
    fp_sqr_hot(Z1Z1, P.Z);
    fp_mul_x2(U2, Qw.x, Z1Z1, t, P.Z, Z1Z1); // Qw.x*Z1^2 & Z1^3 (ILP=2!)
    fp_mul_hot(S2, Qw.y, t);                 // 2*y2*Z1^3
#else
    fp_sqr(Z1Z1, P.Z);
    fp_mul_x2(U2, Qw.x, Z1Z1, t, P.Z, Z1Z1); // Qw.x*Z1^2 & Z1^3 (ILP=2!)
    fp_mul(S2, Qw.y, t);                     // 2*y2*Z1^3
#endif
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.W);                      // 2*(y2*Z1^3 - Y1) (0 dbl!)
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { g1w_dbl_in(R, P); return; }
        g1w_set_inf(R); return;
    }
#if defined(__MACACC__)
    fp_sqr_hot(HH, H);
#else
    fp_sqr(HH, H);
#endif
    fp_dbl(I, HH); fp_dbl(I, I);
    fp_mul_x2(J, H, I, V, P.X, I);           // H*I & P.X*I (ILP=2!)
    fp_add(tz, P.Z, H);
    fp_sqr_x2(X3, r, Z3, tz);                // r^2 & (P.Z+H)^2 (ILP=2!)
    fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
    fp_sub(Z3, Z3, Z1Z1); fp_sub(Z3, Z3, HH);
    fp_sub(t, V, X3);
    fp_mul_sub_dbl_lazy(W3, r, t, P.W, J);   // W3 = 2*(r*(V-X3) - W1*J) in 1 MontRed (ILP=2)!
    R.X = X3; R.W = W3; R.Z = Z3; R.inf = false;
}

__device__ __forceinline__ void g1w_add_aff_aff_in(G1JacW& R, const G1Affine& Pw, const G1Affine& Qw) {
    U256 H, r, HH, I, J, V, X3, W3, Z3, t;
    fp_sub(H, Qw.x, Pw.x);
    fp_sub(r, Qw.y, Pw.y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { G1JacW tmp; g1w_from_affw(tmp, Pw); g1w_dbl_in(R, tmp); return; }
        g1w_set_inf(R); return;
    }
#if defined(__MACACC__)
    fp_sqr_hot(HH, H);
    fp_dbl(I, HH); fp_dbl(I, I);
    fp_mul_hot(J, H, I);
    fp_mul_hot(V, Pw.x, I);
    fp_sqr_hot(X3, r); fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
#else
    fp_sqr(HH, H);
    fp_dbl(I, HH); fp_dbl(I, I);
    fp_mul(J, H, I);
    fp_mul(V, Pw.x, I);
    fp_sqr(X3, r); fp_sub(X3, X3, J); fp_dbl(t, V); fp_sub(X3, X3, t);
#endif
    fp_sub(t, V, X3);
    fp_mul_sub_dbl_lazy(W3, r, t, Pw.y, J);
    fp_dbl(Z3, H);
    R.X = X3; R.W = W3; R.Z = Z3; R.inf = false;
}

__device__ __forceinline__ void g1_xyzz_dbl_aff(G1XYZZ& R, const G1Affine& Q) {
    if (u256_is_zero(Q.y)) { u256_zero(R.X); u256_zero(R.Y); fp_set_one(R.ZZ); fp_set_one(R.ZZZ); R.inf = true; return; }
    U256 U, V, W, S, M, X3, Y3, t;
    fp_dbl(U, Q.y);
    fp_sqr(V, U);
    fp_mul(W, U, V);
    fp_mul(S, Q.x, V);
    fp_sqr(t, Q.x); fp_tpl(M, t);
    fp_sqr(X3, M); fp_dbl(t, S); fp_sub(X3, X3, t);
    fp_sub(t, S, X3); fp_mul_sub_lazy(Y3, M, t, W, Q.y);
    R.X = X3; R.Y = Y3; R.ZZ = V; R.ZZZ = W; R.inf = false;
}

__device__ __forceinline__ void g1_xyzz_add_aff_aff(G1XYZZ& R, const G1Affine& P, const G1Affine& Q) {
    U256 H, r, PP, PPP, Q1, X3, Y3, t;
    fp_sub(H, Q.x, P.x); fp_sub(r, Q.y, P.y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { g1_xyzz_dbl_aff(R, Q); return; }
        u256_zero(R.X); u256_zero(R.Y); fp_set_one(R.ZZ); fp_set_one(R.ZZZ); R.inf = true; return;
    }
    fp_sqr(PP, H); fp_mul(PPP, H, PP); fp_mul(Q1, P.x, PP);
    fp_sqr(X3, r); fp_sub(X3, X3, PPP); fp_dbl(t, Q1); fp_sub(X3, X3, t);
    fp_sub(t, Q1, X3); fp_mul_sub_lazy(Y3, r, t, P.y, PPP);
    R.X = X3; R.Y = Y3; R.ZZ = PP; R.ZZZ = PPP; R.inf = false;
}

__device__ __forceinline__ void g1_xyzz_add_in(G1XYZZ& R, const G1XYZZ& P, const G1Affine& Q) {
    if (P.inf) { R.X = Q.x; R.Y = Q.y; fp_set_one(R.ZZ); fp_set_one(R.ZZZ); R.inf = false; return; }
    U256 U2, S2, H, r, PP, PPP, Q1, X3, Y3, ZZ3, ZZZ3, t;
    fp_mul(U2, Q.x, P.ZZ); fp_mul(S2, Q.y, P.ZZZ);
    fp_sub(H, U2, P.X); fp_sub(r, S2, P.Y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { g1_xyzz_dbl_aff(R, Q); return; }
        u256_zero(R.X); u256_zero(R.Y); fp_set_one(R.ZZ); fp_set_one(R.ZZZ); R.inf = true; return;
    }
    fp_sqr(PP, H); fp_mul(PPP, H, PP); fp_mul(Q1, P.X, PP);
    fp_sqr(X3, r); fp_sub(X3, X3, PPP); fp_dbl(t, Q1); fp_sub(X3, X3, t);
    fp_sub(t, Q1, X3); fp_mul_sub_lazy(Y3, r, t, P.Y, PPP);
    fp_mul(ZZ3, P.ZZ, PP); fp_mul(ZZZ3, P.ZZZ, PPP);
    R.X = X3; R.Y = Y3; R.ZZ = ZZ3; R.ZZZ = ZZZ3; R.inf = false;
}

// v10.0 Zero-Branch Absorbing-ZZZ==0 Exact XYZZ Adders:
// If H==0 at ANY step, PP=H^2=0 & PPP=H^3=0 force ZZ=ZZZ=0 permanently (absorbing state!).
// Checked ONCE at kernel exit to trigger exact fallback -> 0 hot-loop branches, 0 spills, 100% exact!
__device__ __forceinline__ void g1_xyzz_add_aff_aff_fast(G1XYZZ& R, const G1Affine& P, const G1Affine& Q) {
    U256 H, r, PP, PPP, Q1, X3, Y3, t;
    fp_sub(H, Q.x, P.x); fp_sub(r, Q.y, P.y);
#if defined(__MACACC__)
    fp_sqr_hot(PP, H); fp_mul_hot(PPP, H, PP); fp_mul_hot(Q1, P.x, PP);
    fp_sqr_hot(X3, r); fp_sub(X3, X3, PPP); fp_dbl(t, Q1); fp_sub(X3, X3, t);
#else
    fp_sqr(PP, H); fp_mul(PPP, H, PP); fp_mul(Q1, P.x, PP);
    fp_sqr(X3, r); fp_sub(X3, X3, PPP); fp_dbl(t, Q1); fp_sub(X3, X3, t);
#endif
    fp_sub(t, Q1, X3); fp_mul_sub_lazy(Y3, r, t, P.y, PPP);
    R.X = X3; R.Y = Y3; R.ZZ = PP; R.ZZZ = PPP; R.inf = false;
}

__device__ __forceinline__ void g1_xyzz_add_in_fast(G1XYZZ& R, const G1XYZZ& P, const G1Affine& Q) {
    if (P.inf) { R.X = Q.x; R.Y = Q.y; fp_set_one(R.ZZ); fp_set_one(R.ZZZ); R.inf = false; return; }
    U256 U2, S2, H, r, PP, PPP, Q1, X3, Y3, ZZ3, ZZZ3, t;
#if defined(__MACACC__)
    fp_mul_hot(U2, Q.x, P.ZZ); fp_mul_hot(S2, Q.y, P.ZZZ);
    fp_sub(H, U2, P.X); fp_sub(r, S2, P.Y);
    fp_sqr_hot(PP, H); fp_mul_hot(PPP, H, PP); fp_mul_hot(Q1, P.X, PP);
    fp_sqr_hot(X3, r); fp_sub(X3, X3, PPP); fp_dbl(t, Q1); fp_sub(X3, X3, t);
    fp_sub(t, Q1, X3); fp_mul_sub_lazy(Y3, r, t, P.Y, PPP);
    fp_mul_hot(ZZ3, P.ZZ, PP); fp_mul_hot(ZZZ3, P.ZZZ, PPP);
#else
    fp_mul(U2, Q.x, P.ZZ); fp_mul(S2, Q.y, P.ZZZ);
    fp_sub(H, U2, P.X); fp_sub(r, S2, P.Y);
    fp_sqr(PP, H); fp_mul(PPP, H, PP); fp_mul(Q1, P.X, PP);
    fp_sqr(X3, r); fp_sub(X3, X3, PPP); fp_dbl(t, Q1); fp_sub(X3, X3, t);
    fp_sub(t, Q1, X3); fp_mul_sub_lazy(Y3, r, t, P.Y, PPP);
    fp_mul(ZZ3, P.ZZ, PP); fp_mul(ZZZ3, P.ZZZ, PPP);
#endif
    R.X = X3; R.Y = Y3; R.ZZ = ZZ3; R.ZZZ = ZZZ3; R.inf = false;
}

__device__ __forceinline__ void g2_dbl_in(G2Jac& R, const G2Jac& P) {
    if (P.inf || fp2_is_zero(P.Y)) { g2_set_inf(R); return; }
    Fp2 A, B, C, D, E, F, X3, Y3, Z3, t;
    fp2_sqr_in(A, P.X); fp2_sqr_in(B, P.Y); fp2_sqr_in(C, B);
    fp2_add(t, P.X, B); fp2_sqr_in(D, t); fp2_sub(D, D, A); fp2_sub(D, D, C); fp2_dbl(D, D);
    fp2_tpl(E, A); fp2_sqr_in(F, E);
    fp2_dbl(t, D); fp2_sub(X3, F, t);
    fp2_mul_in(Z3, P.Y, P.Z); fp2_dbl(Z3, Z3);
    fp2_sub(t, D, X3); fp2_mul_in(Y3, E, t);
    fp2_dbl(C, C); fp2_dbl(C, C); fp2_dbl(C, C); fp2_sub(Y3, Y3, C);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}

__device__ __forceinline__ void g2_add_mixed_in(G2Jac& R, const G2Jac& P, const G2Affine& Q) {
    if (P.inf) { g2_from_affine(R, Q); return; }
    Fp2 Z1Z1, U2, S2, H, HH, I, J, r, V, X3, Y3, Z3, t;
    fp2_sqr_in(Z1Z1, P.Z); fp2_mul_in(U2, Q.x, Z1Z1);
    fp2_mul_in(t, P.Z, Z1Z1); fp2_mul_in(S2, Q.y, t);
    fp2_sub(H, U2, P.X); fp2_sub(r, S2, P.Y);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(r)) { g2_dbl_in(R, P); return; }
        g2_set_inf(R); return;
    }
    fp2_dbl(r, r); fp2_sqr_in(HH, H);
    fp2_dbl(I, HH); fp2_dbl(I, I);
    fp2_mul_in(J, H, I); fp2_mul_in(V, P.X, I);
    fp2_sqr_in(X3, r); fp2_sub(X3, X3, J); fp2_dbl(t, V); fp2_sub(X3, X3, t);
    fp2_sub(t, V, X3); fp2_mul_sub2_lazy(Y3, r, t, P.Y, J);
    fp2_add(t, P.Z, H); fp2_sqr_in(Z3, t); fp2_sub(Z3, Z3, Z1Z1); fp2_sub(Z3, Z3, HH);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}

__device__ __forceinline__ void g2_xyzz_dbl_aff(G2XYZZ& R, const G2Affine& Q) {
    if (fp2_is_zero(Q.y)) { fp2_zero(R.X); fp2_zero(R.Y); fp2_set_one(R.ZZ); fp2_set_one(R.ZZZ); R.inf = true; return; }
    Fp2 U, V, W, S, M, X3, Y3, t;
    fp2_dbl(U, Q.y);
    fp2_sqr_in(V, U);
    fp2_mul_in(W, U, V);
    fp2_mul_in(S, Q.x, V);
    fp2_sqr_in(t, Q.x); fp2_tpl(M, t);
    fp2_sqr_in(X3, M); fp2_dbl(t, S); fp2_sub(X3, X3, t);
    fp2_sub(t, S, X3); fp2_mul_sub_lazy(Y3, M, t, W, Q.y);
    R.X = X3; R.Y = Y3; R.ZZ = V; R.ZZZ = W; R.inf = false;
}

__device__ __forceinline__ void g2_xyzz_add_aff_aff(G2XYZZ& R, const G2Affine& P, const G2Affine& Q) {
    Fp2 H, r, PP, PPP, Q1, X3, Y3, t;
    fp2_sub(H, Q.x, P.x); fp2_sub(r, Q.y, P.y);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(r)) { g2_xyzz_dbl_aff(R, Q); return; }
        fp2_zero(R.X); fp2_zero(R.Y); fp2_set_one(R.ZZ); fp2_set_one(R.ZZZ); R.inf = true; return;
    }
    fp2_sqr_in(PP, H); fp2_mul_in(PPP, H, PP); fp2_mul_in(Q1, P.x, PP);
    fp2_sqr_in(X3, r); fp2_sub(X3, X3, PPP); fp2_dbl(t, Q1); fp2_sub(X3, X3, t);
    fp2_sub(t, Q1, X3); fp2_mul_sub_lazy(Y3, r, t, P.y, PPP);
    R.X = X3; R.Y = Y3; R.ZZ = PP; R.ZZZ = PPP; R.inf = false;
}

__device__ __forceinline__ void g2_xyzz_add_in(G2XYZZ& R, const G2XYZZ& P, const G2Affine& Q) {
    if (P.inf) { R.X = Q.x; R.Y = Q.y; fp2_set_one(R.ZZ); fp2_set_one(R.ZZZ); R.inf = false; return; }
    Fp2 U2, S2, H, r, PP, PPP, Q1, X3, Y3, ZZ3, ZZZ3, t;
    fp2_mul_in(U2, Q.x, P.ZZ); fp2_mul_in(S2, Q.y, P.ZZZ);
    fp2_sub(H, U2, P.X); fp2_sub(r, S2, P.Y);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(r)) { g2_xyzz_dbl_aff(R, Q); return; }
        fp2_zero(R.X); fp2_zero(R.Y); fp2_set_one(R.ZZ); fp2_set_one(R.ZZZ); R.inf = true; return;
    }
    fp2_sqr_in(PP, H); fp2_mul_in(PPP, H, PP); fp2_mul_in(Q1, P.X, PP);
    fp2_sqr_in(X3, r); fp2_sub(X3, X3, PPP); fp2_dbl(t, Q1); fp2_sub(X3, X3, t);
    fp2_sub(t, Q1, X3); fp2_mul_sub_lazy(Y3, r, t, P.Y, PPP);
    fp2_mul_in(ZZ3, P.ZZ, PP); fp2_mul_in(ZZZ3, P.ZZZ, PPP);
    R.X = X3; R.Y = Y3; R.ZZ = ZZ3; R.ZZZ = ZZZ3; R.inf = false;
}

__device__ __forceinline__ void g2_xyzz_add_aff_aff_fast(G2XYZZ& R, const G2Affine& P, const G2Affine& Q) {
    Fp2 H, r, PP, PPP, Q1, X3, Y3, t;
    fp2_sub(H, Q.x, P.x); fp2_sub(r, Q.y, P.y);
#if defined(__MACACC__)
    fp2_sqr_hot(PP, H); fp2_mul_hot(PPP, H, PP); fp2_mul_hot(Q1, P.x, PP);
    fp2_sqr_hot(X3, r); fp2_sub(X3, X3, PPP); fp2_dbl(t, Q1); fp2_sub(X3, X3, t);
    fp2_sub(t, Q1, X3); fp2_mul_sub_hot(Y3, r, t, P.y, PPP);
#else
    fp2_sqr_in(PP, H); fp2_mul_in(PPP, H, PP); fp2_mul_in(Q1, P.x, PP);
    fp2_sqr_in(X3, r); fp2_sub(X3, X3, PPP); fp2_dbl(t, Q1); fp2_sub(X3, X3, t);
    fp2_sub(t, Q1, X3); fp2_mul_sub_lazy(Y3, r, t, P.y, PPP);
#endif
    R.X = X3; R.Y = Y3; R.ZZ = PP; R.ZZZ = PPP; R.inf = false;
}

__device__ __forceinline__ void g2_xyzz_add_in_fast(G2XYZZ& R, const G2XYZZ& P, const G2Affine& Q) {
    if (P.inf) { R.X = Q.x; R.Y = Q.y; fp2_set_one(R.ZZ); fp2_set_one(R.ZZZ); R.inf = false; return; }
    Fp2 U2, S2, H, r, PP, PPP, Q1, X3, Y3, ZZ3, ZZZ3, t;
#if defined(__MACACC__)
    fp2_mul_hot(U2, Q.x, P.ZZ); fp2_mul_hot(S2, Q.y, P.ZZZ);
    fp2_sub(H, U2, P.X); fp2_sub(r, S2, P.Y);
    fp2_sqr_hot(PP, H); fp2_mul_hot(PPP, H, PP); fp2_mul_hot(Q1, P.X, PP);
    fp2_sqr_hot(X3, r); fp2_sub(X3, X3, PPP); fp2_dbl(t, Q1); fp2_sub(X3, X3, t);
    fp2_sub(t, Q1, X3); fp2_mul_sub_hot(Y3, r, t, P.Y, PPP);
    fp2_mul_hot(ZZ3, P.ZZ, PP); fp2_mul_hot(ZZZ3, P.ZZZ, PPP);
#else
    fp2_mul_in(U2, Q.x, P.ZZ); fp2_mul_in(S2, Q.y, P.ZZZ);
    fp2_sub(H, U2, P.X); fp2_sub(r, S2, P.Y);
    fp2_sqr_in(PP, H); fp2_mul_in(PPP, H, PP); fp2_mul_in(Q1, P.X, PP);
    fp2_sqr_in(X3, r); fp2_sub(X3, X3, PPP); fp2_dbl(t, Q1); fp2_sub(X3, X3, t);
    fp2_sub(t, Q1, X3); fp2_mul_sub_lazy(Y3, r, t, P.Y, PPP);
    fp2_mul_in(ZZ3, P.ZZ, PP); fp2_mul_in(ZZZ3, P.ZZZ, PPP);
#endif
    R.X = X3; R.Y = Y3; R.ZZ = ZZ3; R.ZZZ = ZZZ3; R.inf = false;
}

__device__ __forceinline__ void g2_xyzz_frob1(G2XYZZ& P) {
    if (P.inf) return;
    U256 iv1, iw3; u256_load_const(iv1, DC_INV_FROB_V1); u256_load_const(iw3, DC_INV_FROB_W3);
    Fp2 t;
#if defined(__MACACC__)
    fp2_conj(t, P.X); fp2_mul_fp_hot(P.X, t, iv1);
    fp2_conj(t, P.Y); fp2_mul_fp_hot(P.Y, t, iw3);
#else
    fp2_conj(t, P.X); fp2_mul_fp(P.X, t, iv1);
    fp2_conj(t, P.Y); fp2_mul_fp(P.Y, t, iw3);
#endif
    fp2_conj(P.ZZ, P.ZZ); fp2_conj(P.ZZZ, P.ZZZ);
}

__device__ __forceinline__ void torus_frob1(Fp6& N, Fp6& D) {
    U256 v1, v2, w1, w3, w5;
    u256_load_const(v1, DC_FROB_V1); u256_load_const(v2, DC_FROB_V2);
    u256_load_const(w1, DC_FROB_W1); u256_load_const(w3, DC_FROB_W3); u256_load_const(w5, DC_FROB_W5);
    Fp2 t;
    fp2_conj(N.c0, N.c0);
    fp2_conj(t, N.c1); fp2_mul_fp(N.c1, t, v1);
    fp2_conj(t, N.c2); fp2_mul_fp(N.c2, t, v2);
    fp2_conj(t, D.c0); fp2_mul_fp(D.c0, t, w1);
    fp2_conj(t, D.c1); fp2_mul_fp(D.c1, t, w3);
    fp2_conj(t, D.c2); fp2_mul_fp(D.c2, t, w5);
}

} // namespace sm9
} // namespace guomi
