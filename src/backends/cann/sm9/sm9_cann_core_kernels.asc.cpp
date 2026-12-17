#include "kernel_operator.h"
#include "backends/cann/common/fp256_vec.h"
#include "backends/cann/sm9/sm9_cann_scalar.h"
#include <cstdint>

using namespace AscendC;
using namespace guomi::cann_vec;
using namespace guomi::cann_math;
using namespace guomi::sm9;

namespace {

// ============================================================================
// Vector Slot Pack/Extract Helpers (Canonical Normal [0,Q) <-> Mont-2^260 L13)
// ============================================================================
__aicore__ __attribute__((noinline)) void v_extract_slot(Fp256Engine& E, uint32_t slot, __gm__ U256s* dst) {
    E.load_a(slot);
    for (uint32_t l = 0; l < FP_V; ++l) {
        int32_t L[20];
        for (uint32_t k = 0; k < 20; ++k) L[k] = E.A.GetValue(k * FP_V + l);
        U256s val; limbs13_to_u256_canon(val, L, SM9_Q_U32);
        gm_store_u256(&dst[l], val);
    }
}

__aicore__ __attribute__((noinline)) void v_pack_slot(Fp256Engine& E, uint32_t slot, const __gm__ U256s* src) {
    for (uint32_t l = 0; l < FP_V; ++l) {
        U256s val; gm_load_u256(val, &src[l]);
        for (uint32_t w = 0; w < 8; ++w) E.T.SetValue(w * FP_V + l, (int32_t)val.v[w]);
    }
    pipe_barrier(PIPE_ALL);
    E.unpack_w8_in_t_to_slot(slot);
}

__aicore__ inline void v_norm_to_m260(Fp256Engine& E, uint32_t slot) {
    E.sm9_mul_const(slot, slot, SM9_R260_SQ_L);
}
__aicore__ inline void v_m260_to_norm(Fp256Engine& E, uint32_t slot) {
    E.sm9_mul_const(slot, slot, SM9_ONE_L);
}

// ============================================================================
// Vectorized V = 512 SM9 Tower Primitives (Fp2, Fp6, Fp12 — ALL Mont-2^260!)
// ============================================================================
__aicore__ inline void v_fp2_copy(Fp256Engine& E, uint32_t d, uint32_t a) {
    if (d == a) return;
    E.copy_slot(d, a); E.copy_slot(d + 1, a + 1);
}
__aicore__ inline void v_fp2_zero(Fp256Engine& E, uint32_t d) { E.set_zero(d); E.set_zero(d + 1); }
__aicore__ inline void v_fp2_one(Fp256Engine& E, uint32_t d) { E.set_const(d, SM9_R260_L); E.set_zero(d + 1); }
__aicore__ inline void v_fp2_add(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) { E.sm9_add(d, a, b); E.sm9_add(d + 1, a + 1, b + 1); }
__aicore__ inline void v_fp2_sub(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) { E.sm9_sub(d, a, b); E.sm9_sub(d + 1, a + 1, b + 1); }
__aicore__ inline void v_fp2_neg(Fp256Engine& E, uint32_t d, uint32_t a) { E.sm9_neg(d, a); E.sm9_neg(d + 1, a + 1); }
__aicore__ inline void v_fp2_conj(Fp256Engine& E, uint32_t d, uint32_t a) { E.copy_slot(d, a); E.sm9_neg(d + 1, a + 1); }
__aicore__ inline void v_fp2_dbl(Fp256Engine& E, uint32_t d, uint32_t a) { E.sm9_dbl(d, a); E.sm9_dbl(d + 1, a + 1); }
__aicore__ inline void v_fp2_tpl(Fp256Engine& E, uint32_t d, uint32_t a) { E.sm9_tpl(d, a); E.sm9_tpl(d + 1, a + 1); }
__aicore__ inline void v_fp2_half(Fp256Engine& E, uint32_t d, uint32_t a) { E.sm9_half(d, a); E.sm9_half(d + 1, a + 1); }
__aicore__ inline void v_fp2_mul_fp(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t k) { E.sm9_mul(d, a, k); E.sm9_mul(d + 1, a + 1, k); }
__aicore__ inline void v_fp2_mul_const(Fp256Engine& E, uint32_t d, uint32_t a, const int32_t C[20]) {
    E.sm9_mul_const(d, a, C); E.sm9_mul_const(d + 1, a + 1, C);
}
__aicore__ inline void v_fp2_select(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b,
                                    const LocalTensor<uint32_t>& m, const LocalTensor<uint32_t>& nm) {
    E.vec_select(d, a, b, m, nm); E.vec_select(d + 1, a + 1, b + 1, m, nm);
}
// Multiply by u (u^2 = -2): (c0 + c1*u)*u = -2*c1 + c0*u (fused single reduction!)
__aicore__ inline void v_fp2_mul_u(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t tmp) {
    if (d == a) {
        E.sm9_neg_dbl(tmp, a + 1);
        E.copy_slot(d + 1, a);
        E.copy_slot(d, tmp);
    } else {
        E.sm9_neg_dbl(d, a + 1);
        E.copy_slot(d + 1, a);
    }
}
__aicore__ inline void v_fp2_3a_sub_2b(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) {
    E.sm9_3a_sub_2b(d, a, b); E.sm9_3a_sub_2b(d + 1, a + 1, b + 1);
}
__aicore__ inline void v_fp2_3a_add_2b(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) {
    E.sm9_3a_add_2b(d, a, b); E.sm9_3a_add_2b(d + 1, a + 1, b + 1);
}
// Multiply by 3*b' = 15*u: (c0 + c1*u)*15u = -30*c1 + 15*c0*u (needs 1 temp slot!)
__aicore__ inline void v_fp2_mul_3bprime(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t tmp) {
    E.sm9_mul_small(tmp, a + 1, 15);
    E.sm9_neg_dbl(d, tmp);
    E.sm9_mul_small(d + 1, a, 15);
}

// Karatsuba Fp2 mul (3 Fp muls + fused sub2 & sub_dbl! Needs 4 scratch slots w..w+3; safe when d == a or d == b!)
__aicore__ __attribute__((noinline)) void v_fp2_mul(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b, uint32_t w) {
    E.sm9_mul(w + 0, a, b);
    E.sm9_mul(w + 1, a + 1, b + 1);
    E.sm9_add(w + 2, a, a + 1);
    E.sm9_add(w + 3, b, b + 1);
    E.sm9_mul(d + 1, w + 2, w + 3);
    E.sm9_sub2(d + 1, d + 1, w + 0, w + 1);
    E.sm9_sub_dbl(d, w + 0, w + 1);
}

// 2-Mul Complex Fp2 Squaring for u^2 = -2:
//   (a0 + a1)(a0 - 2*a1) + a0*a1 = a0^2 - 2*a1^2,  2*a0*a1  -> ONLY 2 sm9_muls (33% fewer muls!!)!
//   Needs 3 scratch slots w..w+2; safe when d == a!
__aicore__ __attribute__((noinline)) void v_fp2_sqr(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    E.sm9_mul(w + 0, a, a + 1);       // ab
    E.sm9_add(w + 1, a, a + 1);       // a0 + a1
    E.sm9_sub_dbl(w + 2, a, a + 1);   // a0 - 2*a1
    E.sm9_mul(d, w + 1, w + 2);       // a0^2 - ab - 2*a1^2
    E.sm9_add(d, d, w + 0);           // a0^2 - 2*a1^2
    E.sm9_dbl(d + 1, w + 0);          // 2*ab
}

// Fp6 helpers (6 consecutive slots)
__aicore__ inline void v_fp6_copy(Fp256Engine& E, uint32_t d, uint32_t a) {
    if (d == a) return;
    for (uint32_t i = 0; i < 6; ++i) E.copy_slot(d + i, a + i);
}
__aicore__ inline void v_fp6_zero(Fp256Engine& E, uint32_t d) { for (uint32_t i = 0; i < 6; ++i) E.set_zero(d + i); }
__aicore__ inline void v_fp6_add(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) { for (uint32_t i = 0; i < 6; ++i) E.sm9_add(d + i, a + i, b + i); }
__aicore__ inline void v_fp6_sub(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) { for (uint32_t i = 0; i < 6; ++i) E.sm9_sub(d + i, a + i, b + i); }
__aicore__ inline void v_fp6_neg(Fp256Engine& E, uint32_t d, uint32_t a) { for (uint32_t i = 0; i < 6; ++i) E.sm9_neg(d + i, a + i); }
__aicore__ inline void v_fp6_mul_v(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    // (c0 + c1*v + c2*v^2)*v = c2*u + c0*v + c1*v^2 (needs 3 temp slots w..w+2!)
    v_fp2_mul_u(E, w, a + 4, w + 2);
    v_fp2_copy(E, d + 4, a + 2);
    v_fp2_copy(E, d + 2, a + 0);
    v_fp2_copy(E, d + 0, w);
}

// Karatsuba Fp6 mul (6 Fp2 muls = 18 Fp muls! Needs 20 scratch slots w..w+19; safe when d aliases a/b!)
__aicore__ __attribute__((noinline)) void v_fp6_mul(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b, uint32_t w) {
    // w+0..1=v0, w+2..3=v1, w+4..5=v2, w+6..7=s0, w+8..9=s1, w+10..11=rc0, w+12..13=rc1, w+14..15=rc2, w+16..19=w2
    uint32_t v0 = w+0, v1 = w+2, v2 = w+4, s0 = w+6, s1 = w+8, r0 = w+10, r1 = w+12, r2 = w+14, w2 = w+16;
    v_fp2_mul(E, v0, a+0, b+0, w2);
    v_fp2_mul(E, v1, a+2, b+2, w2);
    v_fp2_mul(E, v2, a+4, b+4, w2);

    v_fp2_add(E, s0, a+2, a+4); v_fp2_add(E, s1, b+2, b+4);
    v_fp2_mul(E, r0, s0, s1, w2);
    v_fp2_sub(E, r0, r0, v1); v_fp2_sub(E, r0, r0, v2);
    v_fp2_mul_u(E, r0, r0, w2); v_fp2_add(E, r0, v0, r0);

    v_fp2_add(E, s0, a+0, a+2); v_fp2_add(E, s1, b+0, b+2);
    v_fp2_mul(E, r1, s0, s1, w2);
    v_fp2_sub(E, r1, r1, v0); v_fp2_sub(E, r1, r1, v1);
    v_fp2_mul_u(E, s0, v2, w2); v_fp2_add(E, r1, r1, s0);

    v_fp2_add(E, s0, a+0, a+4); v_fp2_add(E, s1, b+0, b+4);
    v_fp2_mul(E, r2, s0, s1, w2);
    v_fp2_sub(E, r2, r2, v0); v_fp2_sub(E, r2, r2, v2); v_fp2_add(E, r2, r2, v1);

    v_fp2_copy(E, d+0, r0); v_fp2_copy(E, d+2, r1); v_fp2_copy(E, d+4, r2);
}

// Chung-Hasan Fp6 sqr (5 Fp2 ops = 15 Fp muls! Needs 20 scratch slots w..w+19!)
__aicore__ __attribute__((noinline)) void v_fp6_sqr(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    uint32_t s0=w+0, s1=w+2, s2=w+4, s3=w+6, s4=w+8, t=w+10, r0=w+12, r1=w+14, w2=w+16;
    v_fp2_sqr(E, s0, a+0, w2);
    v_fp2_mul(E, s1, a+0, a+2, w2); v_fp2_dbl(E, s1, s1);
    v_fp2_sub(E, t, a+0, a+2); v_fp2_add(E, t, t, a+4); v_fp2_sqr(E, s2, t, w2);
    v_fp2_mul(E, s3, a+2, a+4, w2); v_fp2_dbl(E, s3, s3);
    v_fp2_sqr(E, s4, a+4, w2);

    v_fp2_mul_u(E, t, s3, w2); v_fp2_add(E, r0, s0, t);
    v_fp2_mul_u(E, t, s4, w2); v_fp2_add(E, r1, s1, t);
    v_fp2_add(E, d+4, s1, s2); v_fp2_add(E, d+4, d+4, s3);
    v_fp2_sub(E, d+4, d+4, s0); v_fp2_sub(E, d+4, d+4, s4);
    v_fp2_copy(E, d+0, r0); v_fp2_copy(E, d+2, r1);
}

// Sparse Fp6 mul by (b0 + b1*v): 5 Fp2 muls = 15 Fp muls! (Needs 16 scratch slots!)
__aicore__ __attribute__((noinline)) void v_fp6_mul_01(Fp256Engine& E, uint32_t d, uint32_t a,
                                                       uint32_t b0, uint32_t b1, uint32_t w) {
    uint32_t a0b0=w+0, a1b1=w+2, s0=w+4, s1=w+6, r0=w+8, r1=w+10, w2=w+12;
    v_fp2_mul(E, a0b0, a+0, b0, w2);
    v_fp2_mul(E, a1b1, a+2, b1, w2);
    v_fp2_mul(E, r0, a+4, b1, w2); v_fp2_mul_u(E, r0, r0, w2); v_fp2_add(E, r0, a0b0, r0);
    v_fp2_add(E, s0, a+0, a+2); v_fp2_add(E, s1, b0, b1);
    v_fp2_mul(E, r1, s0, s1, w2); v_fp2_sub(E, r1, r1, a0b0); v_fp2_sub(E, r1, r1, a1b1);
    v_fp2_mul(E, s0, a+4, b0, w2); v_fp2_add(E, d+4, s0, a1b1);
    v_fp2_copy(E, d+0, r0); v_fp2_copy(E, d+2, r1);
}

// Sparse Fp6 mul by (b1*v): 3 Fp2 muls = 9 Fp muls! (Needs 10 scratch slots!)
__aicore__ __attribute__((noinline)) void v_fp6_mul_1(Fp256Engine& E, uint32_t d, uint32_t a,
                                                      uint32_t b1, uint32_t w) {
    uint32_t r0=w+0, r1=w+2, r2=w+4, w2=w+6;
    v_fp2_mul(E, r0, a+4, b1, w2); v_fp2_mul_u(E, r0, r0, w2);
    v_fp2_mul(E, r1, a+0, b1, w2);
    v_fp2_mul(E, r2, a+2, b1, w2);
    v_fp2_copy(E, d+0, r0); v_fp2_copy(E, d+2, r1); v_fp2_copy(E, d+4, r2);
}

// Fp12 helpers (12 consecutive slots)
__aicore__ inline void v_fp12_copy(Fp256Engine& E, uint32_t d, uint32_t a) {
    if (d == a) return;
    for (uint32_t i = 0; i < 12; ++i) E.copy_slot(d + i, a + i);
}
__aicore__ inline void v_fp12_one(Fp256Engine& E, uint32_t d) {
    E.set_const(d, SM9_R260_L);
    for (uint32_t i = 1; i < 12; ++i) E.set_zero(d + i);
}
__aicore__ inline void v_fp12_conj(Fp256Engine& E, uint32_t d, uint32_t a) {
    v_fp6_copy(E, d, a); v_fp6_neg(E, d + 6, a + 6);
}
__aicore__ inline void v_fp12_select(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b,
                                     const LocalTensor<uint32_t>& m, const LocalTensor<uint32_t>& nm) {
    for (uint32_t i = 0; i < 12; ++i) E.vec_select(d + i, a + i, b + i, m, nm);
}

// Fp12 mul (3 Fp6 muls = 54 Fp muls! Needs 44 scratch slots w..w+43!)
__aicore__ __attribute__((noinline)) void v_fp12_mul(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b, uint32_t w) {
    uint32_t t0=w+0, t1=w+6, t2=w+12, t3=w+18, fw=w+24;
    v_fp6_mul(E, t0, a+0, b+0, fw);
    v_fp6_mul(E, t1, a+6, b+6, fw);
    v_fp6_add(E, t2, a+0, a+6);
    v_fp6_add(E, t3, b+0, b+6);
    v_fp6_mul(E, t2, t2, t3, fw);
    v_fp6_sub(E, t2, t2, t0);
    v_fp6_sub(E, d+6, t2, t1);
    v_fp6_mul_v(E, t3, t1, fw);
    v_fp6_add(E, d+0, t0, t3);
}

// Complex Fp12 sqr (2 Fp6 muls = 36 Fp muls! Needs 38 scratch slots w..w+37!)
__aicore__ __attribute__((noinline)) void v_fp12_sqr(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    uint32_t ab=w+0, t0=w+6, t1=w+12, fw=w+18;
    v_fp6_mul(E, ab, a+0, a+6, fw);
    v_fp6_add(E, t0, a+0, a+6);
    v_fp6_mul_v(E, t1, a+6, fw);
    v_fp6_add(E, t1, a+0, t1);
    v_fp6_mul(E, t0, t0, t1, fw);
    v_fp6_sub(E, t0, t0, ab);
    v_fp6_mul_v(E, t1, ab, fw);
    v_fp6_sub(E, d+0, t0, t1);
    v_fp6_add(E, d+6, ab, ab);
}

// Sparse Fp12 mul for M-type twist line (l00 + l01*v) + (l11*v)*w: 39 Fp muls! (Needs 36 scratch slots!)
__aicore__ __attribute__((noinline)) void v_fp12_mul_sparse(Fp256Engine& E, uint32_t d, uint32_t a,
                                                            uint32_t l00, uint32_t l01, uint32_t l11, uint32_t w) {
    uint32_t t0=w+0, t1=w+6, t2=w+12, b01=w+18, fw=w+20;
    v_fp6_mul_01(E, t0, a+0, l00, l01, fw);
    v_fp6_mul_1(E, t1, a+6, l11, fw);
    v_fp6_add(E, t2, a+0, a+6);
    v_fp2_add(E, b01, l01, l11);
    v_fp6_mul_01(E, t2, t2, l00, b01, fw);
    v_fp6_sub(E, t2, t2, t0);
    v_fp6_sub(E, d+6, t2, t1);
    v_fp6_mul_v(E, t2, t1, fw);
    v_fp6_add(E, d+0, t0, t2);
}

// Granger-Scott Cyclotomic Squaring in G_{Phi_6}: ONLY 18 Fp muls (9 x 2-mul Fp2_sqr) + fused 3a+-2b!
__aicore__ inline void v_fp4_sqr(Fp256Engine& E, uint32_t r0, uint32_t r1, uint32_t a, uint32_t b, uint32_t w) {
    uint32_t t0=w+0, t1=w+2, ab=w+4, t2=w+6, w2=w+8;
    v_fp2_sqr(E, t0, a, w2);
    v_fp2_sqr(E, t1, b, w2);
    v_fp2_add(E, ab, a, b);
    v_fp2_sqr(E, t2, ab, w2);
    E.sm9_sub2(r1, t2, t0, t1);
    E.sm9_sub2(r1 + 1, t2 + 1, t0 + 1, t1 + 1);
    v_fp2_mul_u(E, t2, t1, w2); v_fp2_add(E, r0, t0, t2);
}
__aicore__ __attribute__((noinline)) void v_fp12_sqr_cyc(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    uint32_t t00=w+0, t01=w+2, t10=w+4, t11=w+6, t20=w+8, t21=w+10, fw=w+12;
    v_fp4_sqr(E, t00, t01, a+0, a+8,  fw);
    v_fp4_sqr(E, t10, t11, a+6, a+4,  fw);
    v_fp4_sqr(E, t20, t21, a+2, a+10, fw);

    v_fp2_3a_sub_2b(E, d+0,  t00, a+0);
    v_fp2_3a_add_2b(E, d+8,  t01, a+8);
    v_fp2_3a_sub_2b(E, d+2,  t10, a+2);
    v_fp2_3a_add_2b(E, d+10, t11, a+10);
    v_fp2_3a_sub_2b(E, d+4,  t20, a+4);
    v_fp2_mul_u(E, t21, t21, fw);
    v_fp2_3a_add_2b(E, d+6,  t21, a+6);
}

// Karabina Compressed Cyclotomic Power (r <- r^(2^steps)): ONLY 12 Fp_muls/step!
// Uses w..w+43 (w+32..43 saves pre-compressed backup for exact g1==0 lane fallback!)
__aicore__ __attribute__((noinline)) void v_fp12_karabina_pow2k(Fp256Engine& E, uint32_t r, int steps, uint32_t w,
                                                                __gm__ U256s* su0, __gm__ U256s* pref,
                                                                __gm__ U256s* inv, __gm__ uint8_t* zf) {
    uint32_t t10=w+0, t11=w+2, t20=w+4, t21=w+6, fw=w+8, bak=w+32;
    v_fp12_copy(E, bak, r);
    for (int s = 0; s < steps; ++s) {
        v_fp4_sqr(E, t10, t11, r+6, r+4,  fw);
        v_fp4_sqr(E, t20, t21, r+2, r+10, fw);
        v_fp2_3a_sub_2b(E, r+2,  t10, r+2);
        v_fp2_3a_add_2b(E, r+10, t11, r+10);
        v_fp2_3a_sub_2b(E, r+4,  t20, r+4);
        v_fp2_mul_u(E, t21, t21, fw);
        v_fp2_3a_add_2b(E, r+6,  t21, r+6);
    }
    // Decompress (g1=r+6, g4=r+4, g2=r+2, g5=r+10) -> (g0=r+0, g3=r+8) via 1 batched Fp2 inv of 4*g1!
    uint32_t den=w+0, nrm=w+2, iden=w+4, u0=w+6, u1=w+8, dw=w+10;
    v_fp2_dbl(E, den, r+6); v_fp2_dbl(E, den, den); // 4*g1
    E.sm9_sqr(dw+0, den); E.sm9_sqr(dw+1, den+1); E.sm9_dbl(dw+1, dw+1); E.sm9_add(nrm, dw+0, dw+1);
    v_extract_slot(E, nrm, su0);
    sm9_batch_inv_m260_gm(inv, su0, pref, zf, FP_V);
    v_pack_slot(E, nrm, inv);
    E.sm9_mul(iden, den, nrm); E.sm9_mul(dw+0, den+1, nrm); E.sm9_neg(iden+1, dw+0);
    // g3 = (u*g5^2 + 3*g2^2 - 2*g4) / (4*g1)
    v_fp2_sqr(E, u0, r+10, dw); v_fp2_mul_u(E, u0, u0, dw);
    v_fp2_sqr(E, u1, r+2,  dw); v_fp2_3a_sub_2b(E, u1, u1, r+4);
    v_fp2_add(E, u0, u0, u1);
    v_fp2_mul(E, r+8, u0, iden, dw);
    // g0 = 1 + u * (2*g3^2 + g1*g5 - 3*g4*g2)
    v_fp2_sqr(E, u0, r+8, dw); v_fp2_dbl(E, u0, u0);
    v_fp2_mul(E, u1, r+6, r+10, dw); v_fp2_add(E, u0, u0, u1);
    v_fp2_mul(E, u1, r+4, r+2,  dw); v_fp2_tpl(E, u1, u1);
    v_fp2_sub(E, u0, u0, u1);
    v_fp2_mul_u(E, u0, u0, dw);
    v_fp2_one(E, u1);
    v_fp2_add(E, r+0, u0, u1);

    // Exact fallback for any lane where 4*g1 == 0 (e.g. trivial element g == 1)!
    uint32_t any_z = 0u;
    for (uint32_t l = 0; l < FP_V; ++l) any_z |= zf[l];
    if (any_z) {
        // Compute exact scalar r^(2^steps) for zero-denominator lanes only
        for (uint32_t l = 0; l < FP_V; ++l) {
            if (!zf[l]) continue;
            Fp12s fm, f260;
            for (uint32_t c = 0; c < 12u; ++c) {
                E.load_a(bak + c);
                int32_t L[20]; for (uint32_t k = 0; k < 20; ++k) L[k] = E.A.GetValue(k * FP_V + l);
                U256s v260, vn; limbs13_to_u256_canon(v260, L, SM9_Q_U32);
                U256s* dst_c = ((U256s*)&fm) + c;
                s_m260_to_norm(vn, v260); s_fp_to_m256(*dst_c, vn);
            }
            for (int s = 0; s < steps; ++s) s_fp12_sqr_cyc(fm, fm);
            s_fp12_m256_to_m260(f260, fm);
            for (uint32_t c = 0; c < 12u; ++c) {
                E.load_a(r + c);
                int32_t L[20]; u256_to_limbs13(L, *(((const U256s*)&f260) + c));
                for (uint32_t k = 0; k < 20; ++k) E.A.SetValue(k * FP_V + l, L[k]);
                pipe_barrier(PIPE_ALL);
                E.store_a(r + c);
            }
        }
    }
}

// Frobenius maps on Fp12 (uses fast Muls sm9_mul_const -> zero extra constant slots!)
__aicore__ __attribute__((noinline)) void v_fp12_frob1(Fp256Engine& E, uint32_t d, uint32_t a) {
    v_fp2_conj(E, d+0, a+0);
    v_fp2_conj(E, d+2, a+2);   v_fp2_mul_const(E, d+2,  d+2,  SM9_FROB_V1_L);
    v_fp2_conj(E, d+4, a+4);   v_fp2_mul_const(E, d+4,  d+4,  SM9_FROB_V2_L);
    v_fp2_conj(E, d+6, a+6);   v_fp2_mul_const(E, d+6,  d+6,  SM9_FROB_W1_L);
    v_fp2_conj(E, d+8, a+8);   v_fp2_mul_const(E, d+8,  d+8,  SM9_FROB_W3_L);
    v_fp2_conj(E, d+10, a+10); v_fp2_mul_const(E, d+10, d+10, SM9_FROB_W5_L);
}
__aicore__ __attribute__((noinline)) void v_fp12_frob2(Fp256Engine& E, uint32_t d, uint32_t a) {
    v_fp2_copy(E, d+0, a+0);
    v_fp2_mul_const(E, d+2,  a+2,  SM9_FROB_V2_L);
    v_fp2_mul_const(E, d+4,  a+4,  SM9_FROB_V1_L); v_fp2_neg(E, d+4, d+4);
    v_fp2_mul_const(E, d+6,  a+6,  SM9_FROB_V1_L);
    v_fp2_neg(E, d+8, a+8);
    v_fp2_mul_const(E, d+10, a+10, SM9_FROB_V2_L); v_fp2_neg(E, d+10, d+10);
}
__aicore__ __attribute__((noinline)) void v_fp12_frob3(Fp256Engine& E, uint32_t d, uint32_t a) {
    v_fp2_conj(E, d+0, a+0);
    v_fp2_conj(E, d+2, a+2);   v_fp2_neg(E, d+2, d+2);
    v_fp2_conj(E, d+4, a+4);
    v_fp2_conj(E, d+6, a+6);   v_fp2_mul_const(E, d+6,  d+6,  SM9_FROB_W3_L);
    v_fp2_conj(E, d+8, a+8);   v_fp2_mul_const(E, d+8,  d+8,  SM9_FROB_W3_L); v_fp2_neg(E, d+8, d+8);
    v_fp2_conj(E, d+10, a+10); v_fp2_mul_const(E, d+10, d+10, SM9_FROB_W3_L);
}

// ============================================================================
// Vectorized V = 512 G1 & G2 Curve Primitives (a = 0, XYZZ & Jacobian!)
// ============================================================================
__aicore__ __attribute__((noinline)) void v_g1_xyzz_madd(Fp256Engine& E,
                                                         uint32_t sx, uint32_t sy, uint32_t szz, uint32_t szzz,
                                                         uint32_t qx, uint32_t qy,
                                                         uint32_t nx, uint32_t ny, uint32_t nzz, uint32_t nzzz,
                                                         uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    E.sm9_mul(t0, qx, szz); E.sm9_mul(t1, qy, szzz);
    E.sm9_sub(t0, t0, sx);  E.sm9_sub(t1, t1, sy);
    E.sm9_sqr(t2, t0);      E.sm9_mul(t3, t0, t2); E.sm9_mul(t4, sx, t2);
    E.sm9_sqr(nx, t1);      E.sm9_sub(nx, nx, t3); E.sm9_dbl(t0, t4); E.sm9_sub(nx, nx, t0);
    E.sm9_mul(nzz, szz, t2);
    E.sm9_sub(t0, t4, nx);  E.sm9_mul(ny, t1, t0);
    E.sm9_mul(t0, sy, t3);  E.sm9_sub(ny, ny, t0);
    E.sm9_mul(nzzz, szzz, t3);
}

__aicore__ __attribute__((noinline)) void v_g1_jac_dbl(Fp256Engine& E,
                                                       uint32_t ox, uint32_t oy, uint32_t oz,
                                                       uint32_t ix, uint32_t iy, uint32_t iz,
                                                       uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    // a = 0: A=X^2, B=Y^2, C=B^2, D=2*((X+B)^2-A-C), E=3*A, X3=E^2-2*D, Y3=E*(D-X3)-8*C, Z3=2*Y*Z
    E.sm9_sqr(t0, ix); E.sm9_sqr(t1, iy); E.sm9_sqr(t2, t1);
    E.sm9_add(t3, ix, t1); E.sm9_sqr(t3, t3); E.sm9_sub(t3, t3, t0); E.sm9_sub(t3, t3, t2); E.sm9_dbl(t3, t3);
    E.sm9_tpl(t0, t0); E.sm9_sqr(t4, t0);
    E.sm9_mul(t1, iy, iz); E.sm9_dbl(oz, t1);
    E.sm9_dbl(t1, t3); E.sm9_sub(ox, t4, t1);
    E.sm9_sub(t1, t3, ox); E.sm9_mul(t4, t0, t1);
    E.sm9_dbl(t2, t2); E.sm9_dbl(t2, t2); E.sm9_dbl(t2, t2);
    E.sm9_sub(oy, t4, t2);
}

__aicore__ __attribute__((noinline)) void v_g1_jac_madd(Fp256Engine& E,
                                                        uint32_t ox, uint32_t oy, uint32_t oz,
                                                        uint32_t ix, uint32_t iy, uint32_t iz,
                                                        uint32_t qx, uint32_t qy,
                                                        uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4, uint32_t t5) {
    E.sm9_sqr(t0, iz); E.sm9_mul(t1, qx, t0);
    E.sm9_mul(t2, iz, t0); E.sm9_mul(t2, qy, t2);
    E.sm9_sub(t1, t1, ix); E.sm9_sub(t2, t2, iy); E.sm9_dbl(t2, t2);
    E.sm9_sqr(t3, t1);
    E.sm9_add(t5, iz, t1); E.sm9_sqr(t5, t5); E.sm9_sub(t5, t5, t0); E.sm9_sub(oz, t5, t3);
    E.sm9_dbl(t4, t3); E.sm9_dbl(t4, t4);
    E.sm9_mul(t3, t1, t4); E.sm9_mul(t4, ix, t4);
    E.sm9_sqr(t5, t2); E.sm9_sub(t5, t5, t3); E.sm9_dbl(t0, t4); E.sm9_sub(ox, t5, t0);
    E.sm9_sub(t5, t4, ox); E.sm9_mul(t5, t2, t5);
    E.sm9_mul(t0, iy, t3); E.sm9_dbl(t0, t0); E.sm9_sub(oy, t5, t0);
}

__aicore__ __attribute__((noinline)) void v_g2_xyzz_madd(Fp256Engine& E,
                                                         uint32_t sx, uint32_t sy, uint32_t szz, uint32_t szzz,
                                                         uint32_t qx, uint32_t qy,
                                                         uint32_t nx, uint32_t ny, uint32_t nzz, uint32_t nzzz,
                                                         uint32_t w) {
    // Uses 14 scratch slots: t0..t4 (10 slots) + w2 (4 slots)
    uint32_t t0=w+0, t1=w+2, t2=w+4, t3=w+6, t4=w+8, w2=w+10;
    v_fp2_mul(E, t0, qx, szz, w2);  v_fp2_mul(E, t1, qy, szzz, w2);
    v_fp2_sub(E, t0, t0, sx);       v_fp2_sub(E, t1, t1, sy);
    v_fp2_sqr(E, t2, t0, w2);       v_fp2_mul(E, t3, t0, t2, w2); v_fp2_mul(E, t4, sx, t2, w2);
    v_fp2_sqr(E, nx, t1, w2);       v_fp2_sub(E, nx, nx, t3); v_fp2_dbl(E, t0, t4); v_fp2_sub(E, nx, nx, t0);
    v_fp2_mul(E, nzz, szz, t2, w2);
    v_fp2_sub(E, t0, t4, nx);       v_fp2_mul(E, ny, t1, t0, w2);
    v_fp2_mul(E, t0, sy, t3, w2);   v_fp2_sub(E, ny, ny, t0);
    v_fp2_mul(E, nzzz, szzz, t3, w2);
}

__aicore__ __attribute__((noinline)) void v_g2_xyzz_frob1(Fp256Engine& E, uint32_t x, uint32_t y, uint32_t zz, uint32_t zzz) {
    v_fp2_conj(E, x, x);     v_fp2_mul_const(E, x, x, SM9_INV_FROB_V1_L);
    v_fp2_conj(E, y, y);     v_fp2_mul_const(E, y, y, SM9_INV_FROB_W3_L);
    v_fp2_conj(E, zz, zz);
    v_fp2_conj(E, zzz, zzz);
}

__aicore__ __attribute__((noinline)) void v_g2_jac_dbl(Fp256Engine& E,
                                                       uint32_t ox, uint32_t oy, uint32_t oz,
                                                       uint32_t ix, uint32_t iy, uint32_t iz, uint32_t w) {
    uint32_t t0=w+0, t1=w+2, t2=w+4, t3=w+6, t4=w+8, w2=w+10;
    v_fp2_sqr(E, t0, ix, w2); v_fp2_sqr(E, t1, iy, w2); v_fp2_sqr(E, t2, t1, w2);
    v_fp2_add(E, t3, ix, t1); v_fp2_sqr(E, t3, t3, w2); v_fp2_sub(E, t3, t3, t0); v_fp2_sub(E, t3, t3, t2); v_fp2_dbl(E, t3, t3);
    v_fp2_tpl(E, t0, t0); v_fp2_sqr(E, t4, t0, w2);
    v_fp2_mul(E, t1, iy, iz, w2); v_fp2_dbl(E, oz, t1);
    v_fp2_dbl(E, t1, t3); v_fp2_sub(E, ox, t4, t1);
    v_fp2_sub(E, t1, t3, ox); v_fp2_mul(E, t4, t0, t1, w2);
    v_fp2_dbl(E, t2, t2); v_fp2_dbl(E, t2, t2); v_fp2_dbl(E, t2, t2);
    v_fp2_sub(E, oy, t4, t2);
}

__aicore__ __attribute__((noinline)) void v_g2_jac_madd(Fp256Engine& E,
                                                        uint32_t ox, uint32_t oy, uint32_t oz,
                                                        uint32_t ix, uint32_t iy, uint32_t iz,
                                                        uint32_t qx, uint32_t qy, uint32_t w) {
    uint32_t t0=w+0, t1=w+2, t2=w+4, t3=w+6, t4=w+8, t5=w+10, w2=w+12;
    v_fp2_sqr(E, t0, iz, w2); v_fp2_mul(E, t1, qx, t0, w2);
    v_fp2_mul(E, t2, iz, t0, w2); v_fp2_mul(E, t2, qy, t2, w2);
    v_fp2_sub(E, t1, t1, ix); v_fp2_sub(E, t2, t2, iy); v_fp2_dbl(E, t2, t2);
    v_fp2_sqr(E, t3, t1, w2);
    v_fp2_add(E, t5, iz, t1); v_fp2_sqr(E, t5, t5, w2); v_fp2_sub(E, t5, t5, t0); v_fp2_sub(E, oz, t5, t3);
    v_fp2_dbl(E, t4, t3); v_fp2_dbl(E, t4, t4);
    v_fp2_mul(E, t3, t1, t4, w2); v_fp2_mul(E, t4, ix, t4, w2);
    v_fp2_sqr(E, t5, t2, w2); v_fp2_sub(E, t5, t5, t3); v_fp2_dbl(E, t0, t4); v_fp2_sub(E, ox, t5, t0);
    v_fp2_sub(E, t5, t4, ox); v_fp2_mul(E, t5, t2, t5, w2);
    v_fp2_mul(E, t0, iy, t3, w2); v_fp2_dbl(E, t0, t0); v_fp2_sub(E, oy, t5, t0);
}

// ============================================================================
// Vectorized Costello Miller Line Eval & Final Exp Helpers (Pairing V = 512!)
// ============================================================================
__aicore__ __attribute__((noinline)) void v_line_dbl(Fp256Engine& E,
                                                     uint32_t tx, uint32_t ty, uint32_t tz,
                                                     uint32_t l00, uint32_t l01, uint32_t l11,
                                                     uint32_t x3P, uint32_t neg_yP, uint32_t w) {
    // Needs 22 scratch slots: A,B,C,eE,F,G,H,t0,t1 (18 slots) + w2 (4 slots)
    uint32_t A=w+0, B=w+2, C=w+4, eE=w+6, F=w+8, G=w+10, H=w+12, t0=w+14, t1=w+16, w2=w+18;
    v_fp2_mul(E, t0, tx, ty, w2); v_fp2_half(E, A, t0);
    v_fp2_sqr(E, B, ty, w2);
    v_fp2_sqr(E, C, tz, w2);
    v_fp2_mul_3bprime(E, eE, C, w2);
    v_fp2_tpl(E, F, eE);
    v_fp2_add(E, t0, B, F); v_fp2_half(E, G, t0);
    v_fp2_add(E, t0, ty, tz); v_fp2_sqr(E, H, t0, w2); v_fp2_sub(E, H, H, B); v_fp2_sub(E, H, H, C);

    v_fp2_sub(E, l00, eE, B);
    v_fp2_sqr(E, t1, tx, w2); v_fp2_mul_fp(E, l01, t1, x3P);
    v_fp2_mul_fp(E, l11, H, neg_yP);

    v_fp2_sub(E, t0, B, F); v_fp2_mul(E, tx, A, t0, w2);
    v_fp2_sqr(E, t0, G, w2); v_fp2_sqr(E, t1, eE, w2); v_fp2_tpl(E, t1, t1); v_fp2_sub(E, ty, t0, t1);
    v_fp2_mul(E, tz, B, H, w2);
}

__aicore__ __attribute__((noinline)) void v_line_add(Fp256Engine& E,
                                                     uint32_t tx, uint32_t ty, uint32_t tz,
                                                     uint32_t qx, uint32_t qy,
                                                     uint32_t l00, uint32_t l01, uint32_t l11,
                                                     uint32_t neg_xP, uint32_t yP, uint32_t w, bool update_T) {
    uint32_t th=w+0, la=w+2, C=w+4, D=w+6, eE=w+8, F=w+10, G=w+12, H=w+14, t0=w+16, t1=w+18, w2=w+20;
    v_fp2_mul(E, t0, qy, tz, w2); v_fp2_sub(E, th, ty, t0);
    v_fp2_mul(E, t0, qx, tz, w2); v_fp2_sub(E, la, tx, t0);

    v_fp2_mul(E, t0, th, qx, w2); v_fp2_mul(E, t1, la, qy, w2); v_fp2_sub(E, l00, t0, t1);
    v_fp2_mul_fp(E, l01, th, neg_xP);
    v_fp2_mul_fp(E, l11, la, yP);
    if (!update_T) return;

    v_fp2_sqr(E, C, th, w2); v_fp2_sqr(E, D, la, w2);
    v_fp2_mul(E, eE, la, D, w2); v_fp2_mul(E, F, tz, C, w2); v_fp2_mul(E, G, tx, D, w2);
    v_fp2_add(E, H, eE, F); v_fp2_sub(E, H, H, G); v_fp2_sub(E, H, H, G);

    v_fp2_mul(E, tx, la, H, w2);
    v_fp2_sub(E, t0, G, H); v_fp2_mul(E, t1, th, t0, w2);
    v_fp2_mul(E, t0, ty, eE, w2); v_fp2_sub(E, ty, t1, t0);
    v_fp2_mul(E, tz, tz, eE, w2);
}

__aicore__ __attribute__((noinline)) void v_fp12_exp_t_cyc(Fp256Engine& E, uint32_t r, uint32_t a,
                                                           uint32_t ainv, uint32_t w,
                                                           __gm__ U256s* su0, __gm__ U256s* pref,
                                                           __gm__ U256s* inv, __gm__ uint8_t* zf) {
    v_fp12_conj(E, ainv, a);
    v_fp12_copy(E, r, a);
    v_fp12_sqr_cyc(E, r, r, w);
    v_fp12_sqr_cyc(E, r, r, w);
    v_fp12_mul(E, r, r, ainv, w);
    // 38 consecutive cyclotomic squarings via Karabina (ONLY 12 Fp_muls/step!)
    v_fp12_karabina_pow2k(E, r, 38, w, su0, pref, inv, zf);
    v_fp12_mul(E, r, r, a, w);
    // Remaining NAF bits 22..0: 21(-), 19(-), 16(+), 11(-), 9(+), 7(-), 3(+), 1(+)
    v_fp12_sqr_cyc(E, r, r, w); // 22
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, ainv, w); // 21
    v_fp12_sqr_cyc(E, r, r, w); // 20
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, ainv, w); // 19
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, a, w); // 18,17,16
    v_fp12_karabina_pow2k(E, r, 5, w, su0, pref, inv, zf); v_fp12_mul(E, r, r, ainv, w); // 15,14,13,12,11
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, a, w); // 10,9
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, ainv, w); // 8,7
    v_fp12_karabina_pow2k(E, r, 4, w, su0, pref, inv, zf); v_fp12_mul(E, r, r, a, w); // 6,5,4,3
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, a, w); // 2,1
    v_fp12_sqr_cyc(E, r, r, w); // 0
}

// Batched Fp12 inversion across 512 lanes using ONE scalar batch_inv_m260 on the Fp2 norm!
__aicore__ __attribute__((noinline)) void v_fp12_inv_batched(Fp256Engine& E, uint32_t d, uint32_t a,
                                                             uint32_t w, __gm__ U256s* tmp_u,
                                                             __gm__ U256s* pref_u, __gm__ U256s* inv_u,
                                                             __gm__ uint8_t* zf) {
    // 1. t0 = a.c0^2 - v * a.c1^2  (w+0..5 = t0, w+6..11 = t1, w+12..17 = t2, w+18..43 = fw)
    uint32_t t0=w+0, t1=w+6, t2=w+12, fw=w+18;
    v_fp6_sqr(E, t0, a+0, fw);
    v_fp6_sqr(E, t1, a+6, fw);
    v_fp6_mul_v(E, t1, t1, fw);
    v_fp6_sub(E, t0, t0, t1);
    // 2. Fp6 inv of t0 -> t2: A=c0^2-u*c1*c2, B=u*c2^2-c0*c1, C=c1^2-c0*c2, F=c0*A + u*(c2*B + c1*C)
    uint32_t A=fw+0, B=fw+2, C=fw+4, F=fw+6, s0=fw+8, s1=fw+10, w2=fw+12;
    v_fp2_sqr(E, s0, t0+0, w2); v_fp2_mul(E, s1, t0+2, t0+4, w2); v_fp2_mul_u(E, s1, s1, w2); v_fp2_sub(E, A, s0, s1);
    v_fp2_sqr(E, s0, t0+4, w2); v_fp2_mul_u(E, s0, s0, w2); v_fp2_mul(E, s1, t0+0, t0+2, w2); v_fp2_sub(E, B, s0, s1);
    v_fp2_sqr(E, s0, t0+2, w2); v_fp2_mul(E, s1, t0+0, t0+4, w2); v_fp2_sub(E, C, s0, s1);
    v_fp2_mul(E, s0, t0+4, B, w2); v_fp2_mul(E, s1, t0+2, C, w2); v_fp2_add(E, s0, s0, s1); v_fp2_mul_u(E, s0, s0, w2);
    v_fp2_mul(E, s1, t0+0, A, w2); v_fp2_add(E, F, s1, s0);
    // 3. Batch-invert F (Fp2): norm = F.c0^2 + 2*F.c1^2
    E.sm9_sqr(s0, F); E.sm9_sqr(s1, F+1); E.sm9_dbl(s1, s1); E.sm9_add(s0, s0, s1);
    v_extract_slot(E, s0, tmp_u);
    sm9_batch_inv_m260_gm(inv_u, tmp_u, pref_u, zf, FP_V);
    v_pack_slot(E, s0, inv_u);
    // Finv = (F.c0 * ninv, -F.c1 * ninv) stored in F
    E.sm9_mul(F, F, s0);
    E.sm9_mul(s1, F+1, s0);
    E.sm9_neg(F+1, s1);
    // t2 = (A*Finv, B*Finv, C*Finv)
    v_fp2_mul(E, t2+0, A, F, w2);
    v_fp2_mul(E, t2+2, B, F, w2);
    v_fp2_mul(E, t2+4, C, F, w2);
    // 4. d.c0 = a.c0 * t2, d.c1 = -(a.c1 * t2)
    v_fp6_mul(E, d+0, a+0, t2, fw);
    v_fp6_mul(E, d+6, a+6, t2, fw);
    v_fp6_neg(E, d+6, d+6);
}

// Signed w=16 scalar fold + decomposition helpers
__aicore__ inline bool sm9_fold_half_n(U256s& kp, const U256s& k) {
    bool gt = false;
    for (int i = 7; i >= 0; --i) {
        if (k.v[i] != SM9_NHALF_U32[i]) { gt = (k.v[i] > SM9_NHALF_U32[i]); break; }
    }
    if (gt) { U256s nv; for (int i = 0; i < 8; ++i) nv.v[i] = SM9_N_U32[i]; u256_sub_raw(kp, nv, k); return true; }
    u256_copy(kp, k); return false;
}
__aicore__ inline void sm9_decomp_w16_256(int32_t d[16], const U256s& kp) {
    int32_t carry = 0;
    for (int w = 0; w < 15; ++w) {
        uint32_t raw = (kp.v[w >> 1] >> ((w & 1) ? 16 : 0)) & 0xFFFFu;
        int32_t v = (int32_t)raw + carry;
        if (v > 32768) { d[w] = v - 65536; carry = 1; } else { d[w] = v; carry = 0; }
    }
    d[15] = (int32_t)((kp.v[7] >> 16) & 0xFFFFu) + carry;
}
__aicore__ inline void sm9_decomp_w16_u64(int32_t d[4], uint64_t ka, bool neg) {
    int32_t carry = 0;
    for (int w = 0; w < 3; ++w) {
        int32_t v = (int32_t)((ka >> (16 * w)) & 0xFFFFULL) + carry;
        if (v > 32768) { d[w] = v - 65536; carry = 1; } else { d[w] = v; carry = 0; }
    }
    d[3] = (int32_t)((ka >> 48) & 0xFFFFULL) + carry;
    if (neg) { for (int w = 0; w < 4; ++w) d[w] = -d[w]; }
}

// Helpers for tile-local 16-entry affine tables (replaces C++ lambdas which default to [host] in bisheng)
__aicore__ inline void sm9_g1_store_aff_slot(Fp256Engine& E, __gm__ G1Affs* aff16, __gm__ U256s* su0, __gm__ U256s* su1,
                                             uint32_t tab_idx, uint32_t sx, uint32_t sy) {
    v_extract_slot(E, sx, su0); v_extract_slot(E, sy, su1);
    __gm__ G1Affs* row = aff16 + (uint64_t)tab_idx * FP_V;
    for (uint32_t l = 0; l < FP_V; ++l) {
        G1Affs a; gm_load_u256(a.x, &su0[l]); gm_load_u256(a.y, &su1[l]);
        gm_store_g1(&row[l], a);
    }
}
__aicore__ inline void sm9_g1_save_jac(Fp256Engine& E, __gm__ G1Affs* aff16, __gm__ U256s* su0, __gm__ U256s* su1,
                                       uint32_t ZV, uint32_t ZP, uint32_t tab_idx, uint32_t zi,
                                       uint32_t sx, uint32_t sy, uint32_t sz) {
    sm9_g1_store_aff_slot(E, aff16, su0, su1, tab_idx, sx, sy);
    E.copy_slot(ZV + zi, sz);
    if (zi == 0u) E.copy_slot(ZP + 0, sz);
    else E.sm9_mul(ZP + zi, ZP + zi - 1u, sz);
}
__aicore__ inline void sm9_g2_load_row(Fp256Engine& E, __gm__ G2Affs* aff16, __gm__ U256s* su[4],
                                       uint32_t tab_idx, uint32_t sx, uint32_t sy) {
    __gm__ G2Affs* row = aff16 + (uint64_t)tab_idx * FP_V;
    for (uint32_t l = 0; l < FP_V; ++l) {
        G2Affs a; gm_load_g2(a, &row[l]);
        gm_store_u256(&su[0][l], a.x.c0); gm_store_u256(&su[1][l], a.x.c1);
        gm_store_u256(&su[2][l], a.y.c0); gm_store_u256(&su[3][l], a.y.c1);
    }
    v_pack_slot(E, sx+0, su[0]); v_pack_slot(E, sx+1, su[1]);
    v_pack_slot(E, sy+0, su[2]); v_pack_slot(E, sy+1, su[3]);
}
__aicore__ inline void sm9_g2_store_row(Fp256Engine& E, __gm__ G2Affs* aff16, __gm__ U256s* su[4],
                                        uint32_t tab_idx, uint32_t sx, uint32_t sy) {
    v_extract_slot(E, sx+0, su[0]); v_extract_slot(E, sx+1, su[1]);
    v_extract_slot(E, sy+0, su[2]); v_extract_slot(E, sy+1, su[3]);
    __gm__ G2Affs* row = aff16 + (uint64_t)tab_idx * FP_V;
    for (uint32_t l = 0; l < FP_V; ++l) {
        G2Affs a;
        gm_load_u256(a.x.c0, &su[0][l]); gm_load_u256(a.x.c1, &su[1][l]);
        gm_load_u256(a.y.c0, &su[2][l]); gm_load_u256(a.y.c1, &su[3][l]);
        gm_store_g2(&row[l], a);
    }
}
__aicore__ inline void sm9_fp12_load_row(Fp256Engine& E, __gm__ Fp12s* tbl16, __gm__ U256s* su0,
                                         uint32_t tab_idx, uint32_t dst_slot) {
    __gm__ Fp12s* row = tbl16 + (uint64_t)tab_idx * FP_V;
    for (uint32_t c = 0; c < 12u; ++c) {
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s v; gm_load_u256(v, ((const __gm__ U256s*)&row[l]) + c);
            gm_store_u256(&su0[l], v);
        }
        v_pack_slot(E, dst_slot + c, su0);
    }
}
__aicore__ inline void sm9_fp12_store_row(Fp256Engine& E, __gm__ Fp12s* tbl16, __gm__ U256s* su0,
                                          uint32_t tab_idx, uint32_t src_slot) {
    __gm__ Fp12s* row = tbl16 + (uint64_t)tab_idx * FP_V;
    for (uint32_t c = 0; c < 12u; ++c) {
        v_extract_slot(E, src_slot + c, su0);
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s v; gm_load_u256(v, &su0[l]);
            gm_store_u256(((__gm__ U256s*)&row[l]) + c, v);
        }
    }
}

} // anonymous namespace

// ============================================================================
// Table Builder 1: G1 Signed w=16 L2 Table (32 MiB, Mont-2^260 directly!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_build_g1_w16_tbl_cann(GM_ADDR tbl_gm, GM_ADDR base_or_null_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (base_or_null_gm != nullptr) sm9_dcache_inv(base_or_null_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    TPipe pipe; TBuf<TPosition::VECCALC> outBuf; pipe.InitBuffer(outBuf, 64u * sizeof(G1Affs));
    auto ub_out = outBuf.Get<uint32_t>();
    GlobalTensor<uint32_t> gTbl; gTbl.SetGlobalBuffer((__gm__ uint32_t*)tbl_gm, (uint64_t)SM9_G1_TBL_ENTRIES * 16u);

    G1Affs B[16];
    if (base_or_null_gm != nullptr) {
        G1Affs pn; gm_load_g1(pn, (const __gm__ G1Affs*)base_or_null_gm);
        s_fp_to_m256(B[0].x, pn.x); s_fp_to_m256(B[0].y, pn.y);
    } else {
        s_fp_load(B[0].x, SM9_P1_X_M256); s_fp_load(B[0].y, SM9_P1_Y_M256);
    }
    for (uint32_t w = 1; w < 16u; ++w) {
        G1JacS cur; s_g1_from_aff(cur, B[w - 1]);
        for (int b = 0; b < 16; ++b) s_g1_dbl(cur, cur);
        s_g1_to_aff(B[w], cur);
    }

    constexpr uint32_t TILES_PER_WIN = SM9_G1_WIN_ENTRIES / 64u; // 512
    constexpr uint32_t TOTAL_TILES   = SM9_G1_WIN * TILES_PER_WIN; // 8192
    for (uint32_t t = bid; t < TOTAL_TILES; t += nblk) {
        uint32_t win = t / TILES_PER_WIN, sub = t % TILES_PER_WIN;
        uint32_t d_start = sub * 64u + 1u;
        const G1Affs& bw = B[win];
        G1JacS cur; s_g1_set_inf(cur);
        for (int bit = 15; bit >= 0; --bit) {
            if (!cur.inf) s_g1_dbl(cur, cur);
            if ((d_start >> bit) & 1u) s_g1_madd(cur, cur, bw);
        }
        U256s xs[64], ys[64], zs[64], pref[64]; // 8 KB stack!
        for (uint32_t i = 0; i < 64u; ++i) {
            xs[i] = cur.X; ys[i] = cur.Y; zs[i] = cur.Z;
            if (i == 0u) pref[0] = zs[0]; else s_fp_mul(pref[i], pref[i - 1], zs[i]);
            if (i + 1u < 64u) s_g1_madd(cur, cur, bw);
        }
        U256s cur_inv; s_fp_inv_m256(cur_inv, pref[63]);
        for (int i = 63; i >= 0; --i) {
            U256s zi;
            if (i > 0) { s_fp_mul(zi, pref[i - 1], cur_inv); s_fp_mul(cur_inv, cur_inv, zs[i]); }
            else zi = cur_inv;
            U256s z2, z3, xm, ym, x260, y260;
            s_fp_sqr(z2, zi); s_fp_mul(z3, z2, zi);
            s_fp_mul(xm, xs[i], z2); s_fp_mul(ym, ys[i], z3);
            s_m256_to_m260(x260, xm); s_m256_to_m260(y260, ym); // Store Mont-2^260 directly!
            for (int w = 0; w < 8; ++w) {
                ub_out.SetValue((uint32_t)i * 16u + w, x260.v[w]);
                ub_out.SetValue((uint32_t)i * 16u + 8u + w, y260.v[w]);
            }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gTbl[((uint64_t)win * SM9_G1_WIN_ENTRIES + (uint64_t)sub * 64u) * 16u], ub_out, 64u * 16u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Table Builder 2: G2 4D-GLS CVP w=16 L2 Table (16.52 MiB, Mont-2^260!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_build_g2_gls_tbl_cann(GM_ADDR tbl_gm, GM_ADDR base_or_null_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (base_or_null_gm != nullptr) sm9_dcache_inv(base_or_null_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    TPipe pipe; TBuf<TPosition::VECCALC> outBuf; pipe.InitBuffer(outBuf, 32u * sizeof(G2Affs));
    auto ub_out = outBuf.Get<uint32_t>();
    GlobalTensor<uint32_t> gTbl; gTbl.SetGlobalBuffer((__gm__ uint32_t*)tbl_gm, (uint64_t)SM9_GLS_TBL_ENTRIES * 32u);

    G2Affs B[4];
    if (base_or_null_gm != nullptr) {
        G2Affs qn; gm_load_g2(qn, (const __gm__ G2Affs*)base_or_null_gm);
        s_fp_to_m256(B[0].x.c0, qn.x.c0); s_fp_to_m256(B[0].x.c1, qn.x.c1);
        s_fp_to_m256(B[0].y.c0, qn.y.c0); s_fp_to_m256(B[0].y.c1, qn.y.c1);
    } else {
        s_fp_load(B[0].x.c0, SM9_P2_X0_M256); s_fp_load(B[0].x.c1, SM9_P2_X1_M256);
        s_fp_load(B[0].y.c0, SM9_P2_Y0_M256); s_fp_load(B[0].y.c1, SM9_P2_Y1_M256);
    }
    for (uint32_t w = 1; w < 4u; ++w) {
        G2JacS cur; s_g2_from_aff(cur, B[w - 1]);
        for (int b = 0; b < 16; ++b) s_g2_dbl(cur, cur);
        s_g2_to_aff(B[w], cur);
    }

    constexpr uint32_t T0 = SM9_GLS_W0_LEN / 32u;         // 1024 tiles per win 0..2
    constexpr uint32_t T3 = (SM9_GLS_W3_LEN + 31u) / 32u; // 1157 tiles for win 3 (37000 entries -> 1157*32=37024, last tile partial!)
    constexpr uint32_t TOTAL_TILES = 3u * T0 + T3;
    for (uint32_t t = bid; t < TOTAL_TILES; t += nblk) {
        uint32_t win = (t < 3u * T0) ? (t / T0) : 3u;
        uint32_t sub = (t < 3u * T0) ? (t % T0) : (t - 3u * T0);
        uint32_t win_len = (win < 3u) ? SM9_GLS_W0_LEN : SM9_GLS_W3_LEN;
        uint32_t off_in_win = sub * 32u;
        uint32_t cnt = (win_len - off_in_win < 32u) ? (win_len - off_in_win) : 32u;
        uint32_t d_start = off_in_win + 1u;
        const G2Affs& bw = B[win];

        G2JacS cur; s_g2_set_inf(cur);
        for (int bit = 16; bit >= 0; --bit) {
            if (!cur.inf) s_g2_dbl(cur, cur);
            if ((d_start >> bit) & 1u) s_g2_madd(cur, cur, bw);
        }
        Fp2s xs[32], ys[32], zs[32]; U256s norms[32], pref[32]; // 8 KB stack!
        for (uint32_t i = 0; i < cnt; ++i) {
            xs[i] = cur.X; ys[i] = cur.Y; zs[i] = cur.Z;
            U256s a0, a1; s_fp_sqr(a0, zs[i].c0); s_fp_sqr(a1, zs[i].c1); s_fp_dbl(a1, a1); s_fp_add(norms[i], a0, a1);
            if (i == 0u) pref[0] = norms[0]; else s_fp_mul(pref[i], pref[i - 1], norms[i]);
            if (i + 1u < cnt) s_g2_madd(cur, cur, bw);
        }
        U256s cur_inv; s_fp_inv_m256(cur_inv, pref[cnt - 1]);
        for (int i = (int)cnt - 1; i >= 0; --i) {
            U256s ninv, tmp;
            if (i > 0) { s_fp_mul(ninv, pref[i - 1], cur_inv); s_fp_mul(cur_inv, cur_inv, norms[i]); }
            else ninv = cur_inv;
            Fp2s zi, z2, z3, xm, ym;
            s_fp_mul(zi.c0, zs[i].c0, ninv); s_fp_mul(tmp, zs[i].c1, ninv); s_fp_neg(zi.c1, tmp);
            s_fp2_sqr(z2, zi); s_fp2_mul(z3, z2, zi);
            s_fp2_mul(xm, xs[i], z2); s_fp2_mul(ym, ys[i], z3);
            U256s x0, x1, y0, y1;
            s_m256_to_m260(x0, xm.c0); s_m256_to_m260(x1, xm.c1);
            s_m256_to_m260(y0, ym.c0); s_m256_to_m260(y1, ym.c1);
            for (int w = 0; w < 8; ++w) {
                ub_out.SetValue((uint32_t)i * 32u + 0u  + w, x0.v[w]);
                ub_out.SetValue((uint32_t)i * 32u + 8u  + w, x1.v[w]);
                ub_out.SetValue((uint32_t)i * 32u + 16u + w, y0.v[w]);
                ub_out.SetValue((uint32_t)i * 32u + 24u + w, y1.v[w]);
            }
        }
        pipe_barrier(PIPE_ALL);
        uint64_t g_idx = (uint64_t)win * SM9_GLS_W0_LEN + (uint64_t)off_in_win;
        DataCopy(gTbl[g_idx * 32u], ub_out, cnt * 32u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Table Builder 3: GT 4D-GLS CVP w=16 L2 Table (49.55 MiB, Mont-2^260!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_build_gt_gls_tbl_cann(GM_ADDR tbl_gm, GM_ADDR g_norm_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(g_norm_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    TPipe pipe; TBuf<TPosition::VECCALC> outBuf; pipe.InitBuffer(outBuf, 32u * sizeof(Fp12s)); // 12 KB UB
    auto ub_out = outBuf.Get<uint32_t>();
    GlobalTensor<uint32_t> gTbl; gTbl.SetGlobalBuffer((__gm__ uint32_t*)tbl_gm, (uint64_t)SM9_GLS_TBL_ENTRIES * 96u);

    Fp12s gn, B[4]; gm_load_fp12(gn, (const __gm__ Fp12s*)g_norm_gm);
    s_fp12_norm_to_m256(B[0], gn);
    for (uint32_t w = 1; w < 4u; ++w) {
        s_fp12_copy(B[w], B[w - 1]);
        for (int b = 0; b < 16; ++b) s_fp12_sqr_cyc(B[w], B[w]);
    }

    constexpr uint32_t T0 = SM9_GLS_W0_LEN / 32u;
    constexpr uint32_t T3 = (SM9_GLS_W3_LEN + 31u) / 32u;
    constexpr uint32_t TOTAL_TILES = 3u * T0 + T3;
    for (uint32_t t = bid; t < TOTAL_TILES; t += nblk) {
        uint32_t win = (t < 3u * T0) ? (t / T0) : 3u;
        uint32_t sub = (t < 3u * T0) ? (t % T0) : (t - 3u * T0);
        uint32_t win_len = (win < 3u) ? SM9_GLS_W0_LEN : SM9_GLS_W3_LEN;
        uint32_t off_in_win = sub * 32u;
        uint32_t cnt = (win_len - off_in_win < 32u) ? (win_len - off_in_win) : 32u;
        uint32_t d_start = off_in_win + 1u;
        const Fp12s& bw = B[win];

        Fp12s cur; s_fp12_set_one(cur);
        bool init = false;
        for (int bit = 16; bit >= 0; --bit) {
            if (init) s_fp12_sqr_cyc(cur, cur);
            if ((d_start >> bit) & 1u) {
                if (!init) { s_fp12_copy(cur, bw); init = true; }
                else s_fp12_mul(cur, cur, bw);
            }
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            Fp12s c260; s_fp12_m256_to_m260(c260, cur);
            const uint32_t* pw = (const uint32_t*)&c260;
            for (uint32_t w = 0; w < 96u; ++w) ub_out.SetValue(i * 96u + w, pw[w]);
            if (i + 1u < cnt) s_fp12_mul(cur, cur, bw);
        }
        pipe_barrier(PIPE_ALL);
        uint64_t g_idx = (uint64_t)win * SM9_GLS_W0_LEN + (uint64_t)off_in_win;
        DataCopy(gTbl[g_idx * 96u], ub_out, cnt * 96u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Core Kernel 1: G1 Fixed-Base PMul [k]P1 (V = 512, w = 16 L2 Table, XYZZ!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_g1_fixed_pmul_cann(GM_ADDR out_gm, GM_ADDR k_gm,
                                                               GM_ADDR tbl_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM9_L2_SLOTS_G1_FIX * FP_ELEMS;
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)16 * FP_ELEMS); // 320 KB L2 scratch
    __gm__ U256s*   su0  = (__gm__ U256s*)(scr + 0ULL);
    __gm__ U256s*   su1  = (__gm__ U256s*)(scr + 16384ULL);
    __gm__ U256s*   pref = (__gm__ U256s*)(scr + 32768ULL);
    __gm__ U256s*   inv  = (__gm__ U256s*)(scr + 49152ULL);
    __gm__ int32_t* digs = (__gm__ int32_t*)(scr + 65536ULL); // 32 KB (16*512)
    __gm__ uint8_t* fl   = scr + 98304ULL; // 4 KB

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 16);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_z = masks[FP_V], m_init = masks[2 * FP_V], m_ninit = masks[3 * FP_V];

    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    const __gm__ G1Affs* tbl = (const __gm__ G1Affs*)tbl_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 16u);
    U256s q_sm9; for (int i = 0; i < 8; ++i) q_sm9.v[i] = SM9_Q_U32[i];

    constexpr uint32_t SX=0, SY=1, SZZ=2, SZZZ=3, QX=4, QY=5, SONE=6, NX=7, NY=8, NZZ=9, NZZZ=10, T0=11, T1=12, T2=13, T3=14, T4=15;
    E.set_const(SONE, SM9_R260_L);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        __gm__ uint8_t* neg_y   = fl;
        __gm__ uint8_t* acc_inf = fl + 512u;
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl, kp; gm_load_u256(kl, &gk[base + l]);
            neg_y[l] = sm9_fold_half_n(kp, kl) ? 1u : 0u;
            int32_t d[16]; sm9_decomp_w16_256(d, kp);
            for (uint32_t w = 0; w < 16u; ++w) digs[w * FP_V + l] = d[w];
            acc_inf[l] = 1u;
        }
        bool all_inf = true;
        for (uint32_t win = 0; win < 16u; ++win) {
            uint32_t any_nz = 0u, any_z = 0u, any_init = 0u;
            const __gm__ G1Affs* wbase = tbl + (uint64_t)win * SM9_G1_WIN_ENTRIES;
            for (uint32_t l = 0; l < FP_V; ++l) {
                int32_t d = digs[win * FP_V + l];
                uint32_t nz = (d != 0) ? 1u : 0u;
                any_nz |= nz; any_z |= (nz ^ 1u);
                uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                any_init |= is_init;
                uint32_t idx = (d == 0) ? 0u : (uint32_t)((d > 0 ? d : -d) - 1);
                G1Affs pt; gm_load_g1(pt, &wbase[idx]);
                if (d < 0 && !u256_is_zero(pt.y)) u256_sub_raw(pt.y, q_sm9, pt.y);
                for (uint32_t w = 0; w < 8; ++w) {
                    E.T.SetValue(w * FP_V + l, (int32_t)pt.x.v[w]);
                    E.T.SetValue((8u + w) * FP_V + l, (int32_t)pt.y.v[w]);
                }
                m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);     m_z.SetValue(l, nz ? 0u : 0xFFFFFFFFu);
                m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u); m_ninit.SetValue(l, is_init ? 0u : 0xFFFFFFFFu);
                if (nz) acc_inf[l] = 0u;
            }
            pipe_barrier(PIPE_ALL);
            if (!any_nz) continue;
            E.unpack_w8_in_t_to_slot(QX);
            DataCopy(E.T[0], E.T[8 * FP_V], 8 * FP_V); pipe_barrier(PIPE_ALL);
            E.unpack_w8_in_t_to_slot(QY);
            if (all_inf) {
                E.copy_slot(SX, QX); E.copy_slot(SY, QY); E.copy_slot(SZZ, SONE); E.copy_slot(SZZZ, SONE);
                all_inf = false; continue;
            }
            v_g1_xyzz_madd(E, SX, SY, SZZ, SZZZ, QX, QY, NX, NY, NZZ, NZZZ, T0, T1, T2, T3, T4);
            if (any_init) {
                E.vec_select(NX, QX, NX, m_init, m_ninit); E.vec_select(NY, QY, NY, m_init, m_ninit);
                E.vec_select(NZZ, SONE, NZZ, m_init, m_ninit); E.vec_select(NZZZ, SONE, NZZZ, m_init, m_ninit);
            }
            if (any_z) {
                E.vec_select(SX, NX, SX, m_nz, m_z); E.vec_select(SY, NY, SY, m_nz, m_z);
                E.vec_select(SZZ, NZZ, SZZ, m_nz, m_z); E.vec_select(SZZZ, NZZZ, SZZZ, m_nz, m_z);
            } else {
                E.copy_slot(SX, NX); E.copy_slot(SY, NY); E.copy_slot(SZZ, NZZ); E.copy_slot(SZZZ, NZZZ);
            }
        }
        // Finalize XYZZ -> Normal Affine (1 zero-conversion Mont-2^260 batch inv!)
        E.sm9_mul(T0, SZZ, SZZZ);
        v_extract_slot(E, T0, su0);
        sm9_batch_inv_m260_gm(inv, su0, pref, fl + 1024u, FP_V);
        v_pack_slot(E, T0, inv);
        E.sm9_mul(T1, T0, SZZZ); E.sm9_mul(T2, T0, SZZ);
        E.sm9_mul(NX, SX, T1);   E.sm9_mul(NY, SY, T2);
        v_m260_to_norm(E, NX);   v_m260_to_norm(E, NY);
        v_extract_slot(E, NX, su0);
        v_extract_slot(E, NY, su1);

        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s xo, yo;
            if (fl[1024u + l] || fl[512u + l]) {
                // Rare H==0 counterexample or k==0 fallback -> exact scalar GLV!
                U256s kl; gm_load_u256(kl, &gk[base + l]);
                G1Affs b0_260, b0_m; gm_load_g1(b0_260, &tbl[0]);
                s_m260_to_norm(b0_m.x, b0_260.x); s_m260_to_norm(b0_m.y, b0_260.y);
                s_fp_to_m256(b0_m.x, b0_m.x); s_fp_to_m256(b0_m.y, b0_m.y);
                G1JacS j; s_g1_pmul_glv_jac(j, b0_m, kl);
                G1Affs am; s_g1_to_aff(am, j);
                s_fp_from_m256(xo, am.x); s_fp_from_m256(yo, am.y);
            } else {
                gm_load_u256(xo, &su0[l]); gm_load_u256(yo, &su1[l]);
                if (neg_y[l] && !u256_is_zero(yo)) u256_sub_raw(yo, q_sm9, yo);
            }
            for (int w = 0; w < 8; ++w) { ub32.SetValue(l * 16u + w, xo.v[w]); ub32.SetValue(l * 16u + 8u + w, yo.v[w]); }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gOut[(uint64_t)base * 16u], ub32, FP_V * 16u);
        pipe_barrier(PIPE_ALL);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        G1Affs b0_260, b0_m; gm_load_g1(b0_260, &tbl[0]);
        s_m260_to_norm(b0_m.x, b0_260.x); s_m260_to_norm(b0_m.y, b0_260.y);
        s_fp_to_m256(b0_m.x, b0_m.x); s_fp_to_m256(b0_m.y, b0_m.y);
        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t l = 0; l < rem; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            G1JacS j; s_g1_pmul_glv_jac(j, b0_m, kl);
            G1Affs am, an; s_g1_to_aff(am, j);
            s_fp_from_m256(an.x, am.x); s_fp_from_m256(an.y, am.y);
            for (int w = 0; w < 8; ++w) { ub32.SetValue(l * 16u + w, an.x.v[w]); ub32.SetValue(l * 16u + 8u + w, an.y.v[w]); }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gOut[(uint64_t)base * 16u], ub32, rem * 16u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Core Kernel 2: G1 Unknown-Base PMul [k]P (V = 512, 2D-GLV 15-Entry Affine!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_g1_unknown_pmul_cann(GM_ADDR out_gm, GM_ADDR P_gm,
                                                                 GM_ADDR k_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM9_L2_SLOTS_G1_UNK * FP_ELEMS;
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)48 * FP_ELEMS); // 960 KB L2 scratch
    __gm__ U256s*   su0   = (__gm__ U256s*)(scr + 0ULL);
    __gm__ U256s*   su1   = (__gm__ U256s*)(scr + 16384ULL);
    __gm__ U256s*   pref  = (__gm__ U256s*)(scr + 32768ULL);
    __gm__ U256s*   inv   = (__gm__ U256s*)(scr + 49152ULL);
    __gm__ uint8_t* widx  = scr + 65536ULL;                  // 65 * 512 = 33,280 B
    __gm__ uint8_t* fl    = scr + 102400ULL;                 // 4 KB
    __gm__ G1Affs*  aff16 = (__gm__ G1Affs*)(scr + 114688ULL); // 16 * 512 * 64B = 524,288 B -> ends 638 KB < 960 KB!

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 48);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_z = masks[FP_V], m_init = masks[2 * FP_V], m_ninit = masks[3 * FP_V];

    const __gm__ G1Affs* gP = (const __gm__ G1Affs*)P_gm;
    const __gm__ U256s* gk  = (const __gm__ U256s*)k_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 16u);

    // Slots: 0..2=ACC(X,Y,Z), 3..5=N(X,Y,Z), 6..7=Q1(X,Y), 8..9=Q2(X,Y), 10=ONE, 11..16=T0..T5,
    // 17..46 = 10 Jacobian intermediate slots? Even cleaner: build 13 non-affine table points in slots 17..35 (13*3 = 39? We have 48!)
    // Use 48 slots: 0..12 = Z prefix products (13), 13..18 = T0..T5, 19..24 = Q1(19,20), Q2(21,22), ONE(23), ACC(24,25,26), N(27,28,29),
    // Wait: we only need 13 Jacobian points stored in aff16 (X, Y) + Z in slots 30..42 (13 slots!)!
    // Check slot map (TOTAL 46 slots < 48!):
    //   0..12:  Z_pref[0..12] (13)
    //   13..25: Z_val[0..12]  (13)
    //   26..28: ACC (X,Y,Z)   (3)
    //   29..31: N   (X,Y,Z)   (3)
    //   32..33: Q1  (X,Y)     (2)
    //   34..35: Q2  (X,Y)     (2)
    //   36:     ONE           (1)
    //   37..42: T0..T5        (6)
    //   43..45: J_TMP (X,Y,Z) (3) -> Total = 46 slots!!
    constexpr uint32_t ZP=0, ZV=13, AX=26, AY=27, AZ=28, NX=29, NY=30, NZ=31;
    constexpr uint32_t Q1X=32, Q1Y=33, Q2X=34, Q2Y=35, SONE=36, T0=37, T1=38, T2=39, T3=40, T4=41, T5=42;
    constexpr uint32_t JX=43, JY=44, JZ=45;
    E.set_const(SONE, SM9_R260_L);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        U256s q_sm9; for (int i = 0; i < 8; ++i) q_sm9.v[i] = SM9_Q_U32[i];
        // Decompose 512 scalars via 2D-GLV and build Q1, Q2 in Mont-2^260
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            uint64_t d1[3], d2[3]; bool neg1, neg2;
            glv_decompose_g1_s(d1, neg1, d2, neg2, kl);
            for (int w = 0; w < 65; ++w) {
                int b = w * 2;
                uint8_t c1 = (uint8_t)((d1[b >> 6] >> (b & 63)) & 3ULL);
                uint8_t c2 = (uint8_t)((d2[b >> 6] >> (b & 63)) & 3ULL);
                widx[(uint32_t)w * FP_V + l] = (uint8_t)(c1 | (c2 << 2));
            }
            G1Affs pt; gm_load_g1(pt, &gP[base + l]);
            G1Affs p1 = pt, p2 = pt;
            if (neg1 && !u256_is_zero(p1.y)) u256_sub_raw(p1.y, q_sm9, p1.y);
            if (neg2 && !u256_is_zero(p2.y)) u256_sub_raw(p2.y, q_sm9, p2.y);
            // Pack p1.x, p1.y, p2.y (p2.x = beta * p1.x via vector sm9_mul_const!)
            gm_store_u256(&su0[l], p1.x);
            gm_store_u256(&su1[l], p1.y);
            gm_store_u256(&pref[l], p2.y);
        }
        v_pack_slot(E, Q1X, su0);  v_norm_to_m260(E, Q1X);
        v_pack_slot(E, Q1Y, su1);  v_norm_to_m260(E, Q1Y);
        E.sm9_mul_const(Q2X, Q1X, SM9_FROB_V2_L);
        v_pack_slot(E, Q2Y, pref); v_norm_to_m260(E, Q2Y);

        // Store T[1] = Q1, T[4] = Q2 directly in aff16 (Mont-2^260!)
        sm9_g1_store_aff_slot(E, aff16, su0, su1, 1, Q1X, Q1Y);
        sm9_g1_store_aff_slot(E, aff16, su0, su1, 4, Q2X, Q2Y);

        // Compute 13 non-affine table points {2,3,5,6,7,8,9,10,11,12,13,14,15} in Jacobian & save X,Y to aff16, Z to ZV[zi]
        const uint8_t slots[13] = {2,3,5,6,7,8,9,10,11,12,13,14,15};
        // j2 = 2*Q1 (in AX..AZ)
        v_g1_jac_dbl(E, AX, AY, AZ, Q1X, Q1Y, SONE, T0, T1, T2, T3, T4); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 2, 0, AX, AY, AZ);
        // j3 = j2 + Q1 (in NX..NZ)
        v_g1_jac_madd(E, NX, NY, NZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 3, 1, NX, NY, NZ);
        // j6 = j2 + Q2, j7 = j3 + Q2 (in JX..JZ)
        v_g1_jac_madd(E, JX, JY, JZ, AX, AY, AZ, Q2X, Q2Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 6, 3, JX, JY, JZ);
        v_g1_jac_madd(E, JX, JY, JZ, NX, NY, NZ, Q2X, Q2Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 7, 4, JX, JY, JZ);
        // j5 = Q1 + Q2 (in AX..AZ)
        v_g1_jac_madd(E, AX, AY, AZ, Q1X, Q1Y, SONE, Q2X, Q2Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 5, 2, AX, AY, AZ);
        // j10 = 2*j5 (in NX..NZ), j11 = j10 + Q1 (in JX..JZ)
        v_g1_jac_dbl(E, NX, NY, NZ, AX, AY, AZ, T0, T1, T2, T3, T4); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 10, 7, NX, NY, NZ);
        v_g1_jac_madd(E, JX, JY, JZ, NX, NY, NZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 11, 8, JX, JY, JZ);
        // j8 = 2*Q2 (in AX..AZ), j9 = j8 + Q1 (in JX..JZ)
        v_g1_jac_dbl(E, AX, AY, AZ, Q2X, Q2Y, SONE, T0, T1, T2, T3, T4); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 8, 5, AX, AY, AZ);
        v_g1_jac_madd(E, JX, JY, JZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 9, 6, JX, JY, JZ);
        // j12 = j8 + Q2 (in AX..AZ), j13 = j12+Q1, j14 = j13+Q1, j15 = j14+Q1
        v_g1_jac_madd(E, AX, AY, AZ, AX, AY, AZ, Q2X, Q2Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 12, 9, AX, AY, AZ);
        v_g1_jac_madd(E, AX, AY, AZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 13, 10, AX, AY, AZ);
        v_g1_jac_madd(E, AX, AY, AZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 14, 11, AX, AY, AZ);
        v_g1_jac_madd(E, AX, AY, AZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, su0, su1, ZV, ZP, 15, 12, AX, AY, AZ);

        // Fix prefix product order since we filled zi in order 0,1,3,4,2,7,8,5,6,9,10,11,12!
        // Recompute ZP[0..12] sequentially from ZV[0..12] cleanly!
        E.copy_slot(ZP + 0, ZV + 0);
        for (uint32_t m = 1; m < 13u; ++m) E.sm9_mul(ZP + m, ZP + m - 1u, ZV + m);

        // Single batch inversion of ZP[12] across 512 lanes!
        v_extract_slot(E, ZP + 12, su0);
        sm9_batch_inv_m260_gm(inv, su0, pref, fl + 512u, FP_V);
        v_pack_slot(E, T0, inv);
        for (int m = 12; m >= 0; --m) {
            if (m > 0) { E.sm9_mul(T1, ZP + (uint32_t)(m - 1), T0); E.sm9_mul(T0, T0, ZV + (uint32_t)m); }
            else E.copy_slot(T1, T0);
            E.sm9_sqr(T2, T1); E.sm9_mul(T3, T2, T1);
            __gm__ G1Affs* row = aff16 + (uint64_t)slots[m] * FP_V;
            for (uint32_t l = 0; l < FP_V; ++l) { G1Affs a; gm_load_g1(a, &row[l]); gm_store_u256(&su0[l], a.x); gm_store_u256(&su1[l], a.y); }
            v_pack_slot(E, T4, su0); v_pack_slot(E, T5, su1);
            E.sm9_mul(T4, T4, T2); E.sm9_mul(T5, T5, T3);
            sm9_g1_store_aff_slot(E, aff16, su0, su1, slots[m], T4, T5);
        }

        // Shamir 2-bit Joint Fixed-Window Loop: 65 windows (128 dbls + 64 madds!)
        __gm__ uint8_t* acc_inf = fl;
        for (uint32_t l = 0; l < FP_V; ++l) acc_inf[l] = 1u;
        bool all_inf = true;
        for (int win = 64; win >= 0; --win) {
            if (!all_inf) {
                v_g1_jac_dbl(E, AX, AY, AZ, AX, AY, AZ, T0, T1, T2, T3, T4);
                v_g1_jac_dbl(E, AX, AY, AZ, AX, AY, AZ, T0, T1, T2, T3, T4);
            }
            uint32_t any_nz = 0u, any_z = 0u, any_init = 0u;
            for (uint32_t l = 0; l < FP_V; ++l) {
                uint8_t idx = widx[(uint32_t)win * FP_V + l];
                uint32_t nz = (idx != 0u) ? 1u : 0u;
                any_nz |= nz; any_z |= (nz ^ 1u);
                uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                any_init |= is_init;
                G1Affs pt; gm_load_g1(pt, &aff16[(uint64_t)(nz ? idx : 1u) * FP_V + l]);
                for (uint32_t w = 0; w < 8; ++w) {
                    E.T.SetValue(w * FP_V + l, (int32_t)pt.x.v[w]);
                    E.T.SetValue((8u + w) * FP_V + l, (int32_t)pt.y.v[w]);
                }
                m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);     m_z.SetValue(l, nz ? 0u : 0xFFFFFFFFu);
                m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u); m_ninit.SetValue(l, is_init ? 0u : 0xFFFFFFFFu);
                if (nz) acc_inf[l] = 0u;
            }
            pipe_barrier(PIPE_ALL);
            if (!any_nz) continue;
            E.unpack_w8_in_t_to_slot(Q1X);
            DataCopy(E.T[0], E.T[8 * FP_V], 8 * FP_V); pipe_barrier(PIPE_ALL);
            E.unpack_w8_in_t_to_slot(Q1Y);
            if (all_inf) {
                E.copy_slot(AX, Q1X); E.copy_slot(AY, Q1Y); E.copy_slot(AZ, SONE);
                all_inf = false; continue;
            }
            v_g1_jac_madd(E, NX, NY, NZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5);
            if (any_init) {
                E.vec_select(NX, Q1X, NX, m_init, m_ninit);
                E.vec_select(NY, Q1Y, NY, m_init, m_ninit);
                E.vec_select(NZ, SONE, NZ, m_init, m_ninit);
            }
            if (any_z) {
                E.vec_select(AX, NX, AX, m_nz, m_z);
                E.vec_select(AY, NY, AY, m_nz, m_z);
                E.vec_select(AZ, NZ, AZ, m_nz, m_z);
            } else {
                E.copy_slot(AX, NX); E.copy_slot(AY, NY); E.copy_slot(AZ, NZ);
            }
        }
        v_extract_slot(E, AZ, su0);
        sm9_batch_inv_m260_gm(inv, su0, pref, fl + 1024u, FP_V);
        v_pack_slot(E, T0, inv);
        E.sm9_sqr(T1, T0); E.sm9_mul(T2, T1, T0);
        E.sm9_mul(NX, AX, T1); E.sm9_mul(NY, AY, T2);
        v_m260_to_norm(E, NX); v_m260_to_norm(E, NY);
        v_extract_slot(E, NX, su0); v_extract_slot(E, NY, su1);

        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s xo, yo;
            if (fl[1024u + l] || fl[512u + l] || fl[l]) {
                G1Affs pn, pm; gm_load_g1(pn, &gP[base + l]);
                s_fp_to_m256(pm.x, pn.x); s_fp_to_m256(pm.y, pn.y);
                U256s kl; gm_load_u256(kl, &gk[base + l]);
                G1JacS j; s_g1_pmul_glv_jac(j, pm, kl);
                G1Affs am; s_g1_to_aff(am, j);
                s_fp_from_m256(xo, am.x); s_fp_from_m256(yo, am.y);
            } else {
                gm_load_u256(xo, &su0[l]); gm_load_u256(yo, &su1[l]);
            }
            for (int w = 0; w < 8; ++w) { ub32.SetValue(l * 16u + w, xo.v[w]); ub32.SetValue(l * 16u + 8u + w, yo.v[w]); }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gOut[(uint64_t)base * 16u], ub32, FP_V * 16u);
        pipe_barrier(PIPE_ALL);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t l = 0; l < rem; ++l) {
            G1Affs pn, pm; gm_load_g1(pn, &gP[base + l]);
            s_fp_to_m256(pm.x, pn.x); s_fp_to_m256(pm.y, pn.y);
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            G1JacS j; s_g1_pmul_glv_jac(j, pm, kl);
            G1Affs am, an; s_g1_to_aff(am, j);
            s_fp_from_m256(an.x, am.x); s_fp_from_m256(an.y, am.y);
            for (int w = 0; w < 8; ++w) { ub32.SetValue(l * 16u + w, an.x.v[w]); ub32.SetValue(l * 16u + 8u + w, an.y.v[w]); }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gOut[(uint64_t)base * 16u], ub32, rem * 16u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Core Kernel 3: G2 Fixed-Base PMul [k]P2 (V = 512, 4D-GLS CVP w=16 XYZZ!)
//   ONLY 15 G2 XYZZ mixed adds + 3 Frobenius maps per point!
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_g2_fixed_pmul_cann(GM_ADDR out_gm, GM_ADDR k_gm,
                                                               GM_ADDR tbl_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM9_L2_SLOTS_G2_FIX * FP_ELEMS;
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)34 * FP_ELEMS); // 560 KB scratch
    __gm__ U256s*   su[4];
    for (int i = 0; i < 4; ++i) su[i] = (__gm__ U256s*)(scr + (uint64_t)i * 16384ULL);
    __gm__ U256s*   pref = (__gm__ U256s*)(scr + 65536ULL);
    __gm__ U256s*   inv  = (__gm__ U256s*)(scr + 81920ULL);
    __gm__ int32_t* digs = (__gm__ int32_t*)(scr + 98304ULL); // 16 * 512 int32 = 32 KB
    __gm__ uint8_t* fl   = scr + 131072ULL;

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 34);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_z = masks[FP_V], m_init = masks[2 * FP_V], m_ninit = masks[3 * FP_V];

    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    const __gm__ G2Affs* tbl = (const __gm__ G2Affs*)tbl_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 32u);
    U256s q_sm9; for (int i = 0; i < 8; ++i) q_sm9.v[i] = SM9_Q_U32[i];

    // Slots (34): 0..1=SX, 2..3=SY, 4..5=SZZ, 6..7=SZZZ, 8..9=QX, 10..11=QY, 12..13=NX, 14..15=NY, 16..17=NZZ, 18..19=NZZZ, 20..33=W(14)
    constexpr uint32_t SX=0, SY=2, SZZ=4, SZZZ=6, QX=8, QY=10, NX=12, NY=14, NZZ=16, NZZZ=18, W=20;
    // Keep Fp2(1) in W+12..13? No, set_const into a dedicated slot? Wait: W uses 14 slots (20..33)! Let's use 36 FpVec slots (out of 48 total)!
    // Wait: we set core_base + 34, so let's just materialize ONE into NZZ/NZZZ via v_fp2_one when needed (1 op)!

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        __gm__ uint8_t* acc_inf = fl;
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            uint64_t ka[4]; bool kn[4];
            gls_decompose_4d_cvp_s(ka, kn, kl);
            for (int j = 0; j < 4; ++j) {
                int32_t d4[4]; sm9_decomp_w16_u64(d4, ka[j], kn[j]);
                for (int w = 0; w < 4; ++w) digs[(uint32_t)(j * 4 + w) * FP_V + l] = d4[w];
            }
            acc_inf[l] = 1u;
        }
        bool all_inf = true;
        for (int j = 3; j >= 0; --j) {
            if (!all_inf) v_g2_xyzz_frob1(E, SX, SY, SZZ, SZZZ);
            for (uint32_t win = 0; win < 4u; ++win) {
                uint32_t any_nz = 0u, any_z = 0u, any_init = 0u;
                const __gm__ G2Affs* wbase = tbl + (uint64_t)win * SM9_GLS_W0_LEN;
                for (uint32_t l = 0; l < FP_V; ++l) {
                    int32_t d = digs[(uint32_t)(j * 4 + (int)win) * FP_V + l];
                    uint32_t nz = (d != 0) ? 1u : 0u;
                    any_nz |= nz; any_z |= (nz ^ 1u);
                    uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                    any_init |= is_init;
                    uint32_t idx = (d == 0) ? 0u : (uint32_t)((d > 0 ? d : -d) - 1);
                    G2Affs pt; gm_load_g2(pt, &wbase[idx]);
                    if (d < 0) {
                        if (!u256_is_zero(pt.y.c0)) u256_sub_raw(pt.y.c0, q_sm9, pt.y.c0);
                        if (!u256_is_zero(pt.y.c1)) u256_sub_raw(pt.y.c1, q_sm9, pt.y.c1);
                    }
                    gm_store_u256(&su[0][l], pt.x.c0); gm_store_u256(&su[1][l], pt.x.c1);
                    gm_store_u256(&su[2][l], pt.y.c0); gm_store_u256(&su[3][l], pt.y.c1);
                    m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);     m_z.SetValue(l, nz ? 0u : 0xFFFFFFFFu);
                    m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u); m_ninit.SetValue(l, is_init ? 0u : 0xFFFFFFFFu);
                    if (nz) acc_inf[l] = 0u;
                }
                pipe_barrier(PIPE_ALL);
                if (!any_nz) continue;
                v_pack_slot(E, QX+0, su[0]); v_pack_slot(E, QX+1, su[1]);
                v_pack_slot(E, QY+0, su[2]); v_pack_slot(E, QY+1, su[3]);
                if (all_inf) {
                    v_fp2_copy(E, SX, QX); v_fp2_copy(E, SY, QY);
                    v_fp2_one(E, SZZ); v_fp2_one(E, SZZZ);
                    all_inf = false; continue;
                }
                v_g2_xyzz_madd(E, SX, SY, SZZ, SZZZ, QX, QY, NX, NY, NZZ, NZZZ, W);
                if (any_init) {
                    v_fp2_one(E, W);
                    v_fp2_select(E, NX, QX, NX, m_init, m_ninit);
                    v_fp2_select(E, NY, QY, NY, m_init, m_ninit);
                    v_fp2_select(E, NZZ, W, NZZ, m_init, m_ninit);
                    v_fp2_select(E, NZZZ, W, NZZZ, m_init, m_ninit);
                }
                if (any_z) {
                    v_fp2_select(E, SX, NX, SX, m_nz, m_z);
                    v_fp2_select(E, SY, NY, SY, m_nz, m_z);
                    v_fp2_select(E, SZZ, NZZ, SZZ, m_nz, m_z);
                    v_fp2_select(E, SZZZ, NZZZ, SZZZ, m_nz, m_z);
                } else {
                    v_fp2_copy(E, SX, NX); v_fp2_copy(E, SY, NY);
                    v_fp2_copy(E, SZZ, NZZ); v_fp2_copy(E, SZZZ, NZZZ);
                }
            }
        }
        // Finalize G2 XYZZ -> Normal Affine via ONE Fp2 norm batch inversion!
        // prod = SZZ * SZZZ -> inv_p = prod^(-1) -> izz = inv_p * SZZZ, izzz = inv_p * SZZ
        v_fp2_mul(E, W+0, SZZ, SZZZ, W+6);
        E.sm9_sqr(W+2, W+0); E.sm9_sqr(W+3, W+1); E.sm9_dbl(W+3, W+3); E.sm9_add(W+2, W+2, W+3);
        v_extract_slot(E, W+2, su[0]);
        sm9_batch_inv_m260_gm(inv, su[0], pref, fl + 512u, FP_V);
        v_pack_slot(E, W+2, inv);
        E.sm9_mul(W+4, W+0, W+2); E.sm9_mul(W+3, W+1, W+2); E.sm9_neg(W+5, W+3); // W+4..5 = (SZZ*SZZZ)^(-1)
        v_fp2_mul(E, QX, W+4, SZZZ, W+6); // SZZ^(-1)
        v_fp2_mul(E, QY, W+4, SZZ,  W+6); // SZZZ^(-1)
        v_fp2_mul(E, NX, SX, QX, W+6);
        v_fp2_mul(E, NY, SY, QY, W+6);
        v_m260_to_norm(E, NX+0); v_m260_to_norm(E, NX+1);
        v_m260_to_norm(E, NY+0); v_m260_to_norm(E, NY+1);
        v_extract_slot(E, NX+0, su[0]); v_extract_slot(E, NX+1, su[1]);
        v_extract_slot(E, NY+0, su[2]); v_extract_slot(E, NY+1, su[3]);

        // Write 512 G2Affs (64 KB = 2 chunks of 256 pts via 32 KB UB DataCopy!)
        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t half = 0; half < 2u; ++half) {
            for (uint32_t i = 0; i < 256u; ++i) {
                uint32_t l = half * 256u + i;
                G2Affs outn;
                if (fl[512u + l] || fl[l]) {
                    U256s kl; gm_load_u256(kl, &gk[base + l]);
                    G2Affs b0_260, b0_m; gm_load_g2(b0_260, &tbl[0]);
                    s_m260_to_norm(b0_m.x.c0, b0_260.x.c0); s_m260_to_norm(b0_m.x.c1, b0_260.x.c1);
                    s_m260_to_norm(b0_m.y.c0, b0_260.y.c0); s_m260_to_norm(b0_m.y.c1, b0_260.y.c1);
                    s_fp_to_m256(b0_m.x.c0, b0_m.x.c0); s_fp_to_m256(b0_m.x.c1, b0_m.x.c1);
                    s_fp_to_m256(b0_m.y.c0, b0_m.y.c0); s_fp_to_m256(b0_m.y.c1, b0_m.y.c1);
                    G2JacS j; s_g2_pmul_gls_jac(j, b0_m, kl);
                    G2Affs am; s_g2_to_aff(am, j);
                    s_fp_from_m256(outn.x.c0, am.x.c0); s_fp_from_m256(outn.x.c1, am.x.c1);
                    s_fp_from_m256(outn.y.c0, am.y.c0); s_fp_from_m256(outn.y.c1, am.y.c1);
                } else {
                    gm_load_u256(outn.x.c0, &su[0][l]); gm_load_u256(outn.x.c1, &su[1][l]);
                    gm_load_u256(outn.y.c0, &su[2][l]); gm_load_u256(outn.y.c1, &su[3][l]);
                }
                for (int w = 0; w < 8; ++w) {
                    ub32.SetValue(i * 32u + 0u  + w, outn.x.c0.v[w]);
                    ub32.SetValue(i * 32u + 8u  + w, outn.x.c1.v[w]);
                    ub32.SetValue(i * 32u + 16u + w, outn.y.c0.v[w]);
                    ub32.SetValue(i * 32u + 24u + w, outn.y.c1.v[w]);
                }
            }
            pipe_barrier(PIPE_ALL);
            DataCopy(gOut[((uint64_t)base + half * 256u) * 32u], ub32, 256u * 32u);
            pipe_barrier(PIPE_ALL);
        }
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        G2Affs b0_260, b0_m; gm_load_g2(b0_260, &tbl[0]);
        s_m260_to_norm(b0_m.x.c0, b0_260.x.c0); s_m260_to_norm(b0_m.x.c1, b0_260.x.c1);
        s_m260_to_norm(b0_m.y.c0, b0_260.y.c0); s_m260_to_norm(b0_m.y.c1, b0_260.y.c1);
        s_fp_to_m256(b0_m.x.c0, b0_m.x.c0); s_fp_to_m256(b0_m.x.c1, b0_m.x.c1);
        s_fp_to_m256(b0_m.y.c0, b0_m.y.c0); s_fp_to_m256(b0_m.y.c1, b0_m.y.c1);
        __gm__ G2Affs* out_raw = (__gm__ G2Affs*)out_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            G2JacS j; s_g2_pmul_gls_jac(j, b0_m, kl);
            G2Affs am, an; s_g2_to_aff(am, j);
            s_fp_from_m256(an.x.c0, am.x.c0); s_fp_from_m256(an.x.c1, am.x.c1);
            s_fp_from_m256(an.y.c0, am.y.c0); s_fp_from_m256(an.y.c1, am.y.c1);
            gm_store_g2(&out_raw[base + l], an);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)out_gm, (uint64_t)n * sizeof(G2Affs));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// ============================================================================
// Core Kernel 4: G2 Unknown-Base PMul [k]Q (V = 512, 4D-GLS 15-Entry Affine!)
//   ONLY 63 G2 dbls + 63 G2 mixed adds per point!
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_g2_unknown_pmul_cann(GM_ADDR out_gm, GM_ADDR Q_gm,
                                                                 GM_ADDR k_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM9_L2_SLOTS_G2_UNK * FP_ELEMS;
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)72 * FP_ELEMS); // 1.6 MB L2 scratch
    __gm__ U256s*   su[4];
    for (int i = 0; i < 4; ++i) su[i] = (__gm__ U256s*)(scr + (uint64_t)i * 16384ULL);
    __gm__ U256s*   pref  = (__gm__ U256s*)(scr + 65536ULL);
    __gm__ U256s*   inv   = (__gm__ U256s*)(scr + 81920ULL);
    __gm__ uint8_t* widx  = scr + 98304ULL;                   // 64 * 512 = 32 KB
    __gm__ uint8_t* fl    = scr + 131072ULL;                  // 4 KB
    __gm__ G2Affs*  aff16 = (__gm__ G2Affs*)(scr + 147456ULL); // 16 * 512 * 128B = 1,048,576 B -> ends 1.19 MB < 1.6 MB!

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 72);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_z = masks[FP_V], m_init = masks[2 * FP_V], m_ninit = masks[3 * FP_V];

    const __gm__ G2Affs* gQ = (const __gm__ G2Affs*)Q_gm;
    const __gm__ U256s* gk  = (const __gm__ U256s*)k_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 32u);

    // 72 FpVec slots:
    //   0..21: Z_val[0..10] (11 Fp2s = 22 slots for subset sums with popcount >= 2!)
    //  22..32: norm_pref[0..10] (11 Fp slots for batch inversion of all 11 Fp2 Z norms!)
    //  33..43: norm_val[0..10]  (11 Fp slots!)
    //  44..49: ACC (X,Y,Z = 6)
    //  50..55: N   (X,Y,Z = 6)
    //  56..71: W   (16 slots: 56..59=Q_cur(4), 60..71=12? Wait: v_g2_jac_madd needs 16 scratch!)
    // Let's tighten! We can store Z_val in aff16 or reuse 33..43:
    // Actually we have 72 slots:
    //   0..10:  NP (11 Fp norm prefix)
    //  11..21:  NV (11 Fp norm values)
    //  22..43:  ZV (11 Fp2 Z values = 22 slots)
    //  44..49:  ACC (X,Y,Z = 6)
    //  50..55:  N   (X,Y,Z = 6)
    //  56..71:  W   (16 scratch slots! Q_cur goes into N during madd? No, keep Q_cur in 44..49? Wait: 44+6=50, 50+6=56, 56+16=72 -> where is Q_cur?)
    //  Keep Q_cur in ZV+0..3 (after table build, ZV/NP/NV are 100% DEAD during the 64-bit main loop!!)!
    //  And during table build (building the 11 subset sums), ACC(44..49) + N(50..55) are FREE for Q_cur!!
    constexpr uint32_t NP=0, NV=11, ZV=22, AX=44, AY=46, AZ=48, NX=50, NY=52, NZ=54, W=56;
    constexpr uint32_t QX=0, QY=2, SONE=4; // Used during main 64-bit loop when NP/NV/ZV are dead!

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        // 1. Decompose 512 scalars via 4D-GLS CVP and build Q0, Q1, Q2, Q3 (signed, Mont-2^260) into aff16[1,2,4,8]
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            uint64_t ka[4]; bool kn[4];
            gls_decompose_4d_cvp_s(ka, kn, kl);
            for (int b = 0; b < 64; ++b) {
                uint8_t m = (uint8_t)(((ka[0] >> b) & 1ULL) | (((ka[1] >> b) & 1ULL) << 1) |
                                      (((ka[2] >> b) & 1ULL) << 2) | (((ka[3] >> b) & 1ULL) << 3));
                widx[(uint32_t)b * FP_V + l] = m;
            }
            G2Affs qn, qm; gm_load_g2(qn, &gQ[base + l]);
            s_fp_to_m256(qm.x.c0, qn.x.c0); s_fp_to_m256(qm.x.c1, qn.x.c1);
            s_fp_to_m256(qm.y.c0, qn.y.c0); s_fp_to_m256(qm.y.c1, qn.y.c1);
            G2Affs qi[4]; qi[0] = qm; s_g2_frob1(qi[1], qm); s_g2_frob2(qi[2], qm); s_g2_frob3(qi[3], qm);
            const uint32_t pslot[4] = {1u, 2u, 4u, 8u};
            for (int j = 0; j < 4; ++j) {
                if (kn[j]) s_fp2_neg(qi[j].y, qi[j].y);
                G2Affs q260;
                s_m256_to_m260(q260.x.c0, qi[j].x.c0); s_m256_to_m260(q260.x.c1, qi[j].x.c1);
                s_m256_to_m260(q260.y.c0, qi[j].y.c0); s_m256_to_m260(q260.y.c1, qi[j].y.c1);
                gm_store_g2(&aff16[(uint64_t)pslot[j] * FP_V + l], q260);
            }
        }
        // 2. Build 11 subset-sum Jacobian points {3,5,6,7,9,10,11,12,13,14,15} using 11 madds & ONE batch Fp2 norm inv!
        const uint8_t sub_dst[11] = {3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
        const uint8_t sub_p[11]   = {1, 1, 2, 3, 1,  2,  3,  4,  5,  6,  7}; // base (in aff16 or previous jac)
        const uint8_t sub_q[11]   = {2, 4, 4, 4, 8,  8,  8,  8,  8,  8,  8}; // affine addend (1,2,4,8)
        // Map base index to Z slot (-1 if affine base in {1,2,4,8}, else index in 0..10)
        const int8_t  base_zi[11] = {-1,-1,-1, 0,-1, -1,  0, -1,  1,  2,  3};
        for (uint32_t m = 0; m < 11u; ++m) {
            sm9_g2_load_row(E, aff16, su, sub_p[m], AX, AY);
            if (base_zi[m] < 0) v_fp2_one(E, AZ);
            else v_fp2_copy(E, AZ, ZV + (uint32_t)base_zi[m] * 2u);
            sm9_g2_load_row(E, aff16, su, sub_q[m], NX, NY); // reuse NX, NY as Q_addend!
            v_g2_jac_madd(E, AX, AY, AZ, AX, AY, AZ, NX, NY, W);
            sm9_g2_store_row(E, aff16, su, sub_dst[m], AX, AY);
            v_fp2_copy(E, ZV + m * 2u, AZ);
            E.sm9_sqr(W+0, AZ); E.sm9_sqr(W+1, AZ+1); E.sm9_dbl(W+1, W+1); E.sm9_add(NV + m, W+0, W+1);
            if (m == 0u) E.copy_slot(NP + 0, NV + 0);
            else E.sm9_mul(NP + m, NP + m - 1u, NV + m);
        }
        v_extract_slot(E, NP + 10, su[0]);
        sm9_batch_inv_m260_gm(inv, su[0], pref, fl + 512u, FP_V);
        v_pack_slot(E, W+0, inv);
        for (int m = 10; m >= 0; --m) {
            if (m > 0) { E.sm9_mul(W+1, NP + (uint32_t)(m - 1), W+0); E.sm9_mul(W+0, W+0, NV + (uint32_t)m); }
            else E.copy_slot(W+1, W+0);
            // Fp2 inv of ZV[m]: (Z.c0 * ninv, -Z.c1 * ninv) -> W+2..3
            uint32_t zm = ZV + (uint32_t)m * 2u;
            E.sm9_mul(W+2, zm, W+1); E.sm9_mul(W+4, zm+1, W+1); E.sm9_neg(W+3, W+4);
            v_fp2_sqr(E, W+4, W+2, W+8);       // zi^2
            v_fp2_mul(E, W+6, W+4, W+2, W+8);  // zi^3
            sm9_g2_load_row(E, aff16, su, sub_dst[m], AX, AY);
            v_fp2_mul(E, NX, AX, W+4, W+8);
            v_fp2_mul(E, NY, AY, W+6, W+8);
            sm9_g2_store_row(E, aff16, su, sub_dst[m], NX, NY);
        }

        // 3. 64-bit Shamir GLS Loop: 63 G2 dbls + 63 G2 mixed adds!
        v_fp2_one(E, SONE);
        __gm__ uint8_t* acc_inf = fl;
        for (uint32_t l = 0; l < FP_V; ++l) acc_inf[l] = 1u;
        bool all_inf = true;
        for (int bit = 63; bit >= 0; --bit) {
            if (!all_inf) v_g2_jac_dbl(E, AX, AY, AZ, AX, AY, AZ, W);
            uint32_t any_nz = 0u, any_z = 0u, any_init = 0u;
            for (uint32_t l = 0; l < FP_V; ++l) {
                uint8_t idx = widx[(uint32_t)bit * FP_V + l];
                uint32_t nz = (idx != 0u) ? 1u : 0u;
                any_nz |= nz; any_z |= (nz ^ 1u);
                uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                any_init |= is_init;
                G2Affs pt; gm_load_g2(pt, &aff16[(uint64_t)(nz ? idx : 1u) * FP_V + l]);
                gm_store_u256(&su[0][l], pt.x.c0); gm_store_u256(&su[1][l], pt.x.c1);
                gm_store_u256(&su[2][l], pt.y.c0); gm_store_u256(&su[3][l], pt.y.c1);
                m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);     m_z.SetValue(l, nz ? 0u : 0xFFFFFFFFu);
                m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u); m_ninit.SetValue(l, is_init ? 0u : 0xFFFFFFFFu);
                if (nz) acc_inf[l] = 0u;
            }
            pipe_barrier(PIPE_ALL);
            if (!any_nz) continue;
            v_pack_slot(E, QX+0, su[0]); v_pack_slot(E, QX+1, su[1]);
            v_pack_slot(E, QY+0, su[2]); v_pack_slot(E, QY+1, su[3]);
            if (all_inf) {
                v_fp2_copy(E, AX, QX); v_fp2_copy(E, AY, QY); v_fp2_copy(E, AZ, SONE);
                all_inf = false; continue;
            }
            v_g2_jac_madd(E, NX, NY, NZ, AX, AY, AZ, QX, QY, W);
            if (any_init) {
                v_fp2_select(E, NX, QX, NX, m_init, m_ninit);
                v_fp2_select(E, NY, QY, NY, m_init, m_ninit);
                v_fp2_select(E, NZ, SONE, NZ, m_init, m_ninit);
            }
            if (any_z) {
                v_fp2_select(E, AX, NX, AX, m_nz, m_z);
                v_fp2_select(E, AY, NY, AY, m_nz, m_z);
                v_fp2_select(E, AZ, NZ, AZ, m_nz, m_z);
            } else {
                v_fp2_copy(E, AX, NX); v_fp2_copy(E, AY, NY); v_fp2_copy(E, AZ, NZ);
            }
        }
        // Finalize Jacobian -> Normal Affine (1 Fp2 norm batch inv!)
        E.sm9_sqr(W+0, AZ); E.sm9_sqr(W+1, AZ+1); E.sm9_dbl(W+1, W+1); E.sm9_add(W+0, W+0, W+1);
        v_extract_slot(E, W+0, su[0]);
        sm9_batch_inv_m260_gm(inv, su[0], pref, fl + 1024u, FP_V);
        v_pack_slot(E, W+0, inv);
        E.sm9_mul(W+2, AZ, W+0); E.sm9_mul(W+4, AZ+1, W+0); E.sm9_neg(W+3, W+4);
        v_fp2_sqr(E, W+4, W+2, W+8); v_fp2_mul(E, W+6, W+4, W+2, W+8);
        v_fp2_mul(E, NX, AX, W+4, W+8); v_fp2_mul(E, NY, AY, W+6, W+8);
        v_m260_to_norm(E, NX+0); v_m260_to_norm(E, NX+1);
        v_m260_to_norm(E, NY+0); v_m260_to_norm(E, NY+1);
        v_extract_slot(E, NX+0, su[0]); v_extract_slot(E, NX+1, su[1]);
        v_extract_slot(E, NY+0, su[2]); v_extract_slot(E, NY+1, su[3]);

        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t half = 0; half < 2u; ++half) {
            for (uint32_t i = 0; i < 256u; ++i) {
                uint32_t l = half * 256u + i;
                G2Affs outn;
                if (fl[1024u + l] || fl[512u + l] || fl[l]) {
                    G2Affs qn, qm; gm_load_g2(qn, &gQ[base + l]);
                    s_fp_to_m256(qm.x.c0, qn.x.c0); s_fp_to_m256(qm.x.c1, qn.x.c1);
                    s_fp_to_m256(qm.y.c0, qn.y.c0); s_fp_to_m256(qm.y.c1, qn.y.c1);
                    U256s kl; gm_load_u256(kl, &gk[base + l]);
                    G2JacS j; s_g2_pmul_gls_jac(j, qm, kl);
                    G2Affs am; s_g2_to_aff(am, j);
                    s_fp_from_m256(outn.x.c0, am.x.c0); s_fp_from_m256(outn.x.c1, am.x.c1);
                    s_fp_from_m256(outn.y.c0, am.y.c0); s_fp_from_m256(outn.y.c1, am.y.c1);
                } else {
                    gm_load_u256(outn.x.c0, &su[0][l]); gm_load_u256(outn.x.c1, &su[1][l]);
                    gm_load_u256(outn.y.c0, &su[2][l]); gm_load_u256(outn.y.c1, &su[3][l]);
                }
                for (int w = 0; w < 8; ++w) {
                    ub32.SetValue(i * 32u + 0u  + w, outn.x.c0.v[w]);
                    ub32.SetValue(i * 32u + 8u  + w, outn.x.c1.v[w]);
                    ub32.SetValue(i * 32u + 16u + w, outn.y.c0.v[w]);
                    ub32.SetValue(i * 32u + 24u + w, outn.y.c1.v[w]);
                }
            }
            pipe_barrier(PIPE_ALL);
            DataCopy(gOut[((uint64_t)base + half * 256u) * 32u], ub32, 256u * 32u);
            pipe_barrier(PIPE_ALL);
        }
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        __gm__ G2Affs* out_raw = (__gm__ G2Affs*)out_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            G2Affs qn, qm; gm_load_g2(qn, &gQ[base + l]);
            s_fp_to_m256(qm.x.c0, qn.x.c0); s_fp_to_m256(qm.x.c1, qn.x.c1);
            s_fp_to_m256(qm.y.c0, qn.y.c0); s_fp_to_m256(qm.y.c1, qn.y.c1);
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            G2JacS j; s_g2_pmul_gls_jac(j, qm, kl);
            G2Affs am, an; s_g2_to_aff(am, j);
            s_fp_from_m256(an.x.c0, am.x.c0); s_fp_from_m256(an.x.c1, am.x.c1);
            s_fp_from_m256(an.y.c0, am.y.c0); s_fp_from_m256(an.y.c1, am.y.c1);
            gm_store_g2(&out_raw[base + l], an);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)out_gm, (uint64_t)n * sizeof(G2Affs));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// ============================================================================
// Core Kernel 5: Optimal Ate Pairing e(P, Q) (V = 512 PURE VECTOR ENGINE!)
//   Costello Homogeneous Projective Miller + Scott/Granger-Scott Final Exp!
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_pairing_batch_cann(GM_ADDR out_gm, GM_ADDR P_gm,
                                                               GM_ADDR Q_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(P_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM9_L2_SLOTS_PAIR * FP_ELEMS;
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)116 * FP_ELEMS); // 480 KB scratch
    __gm__ U256s*   su0  = (__gm__ U256s*)(scr + 0ULL);
    __gm__ U256s*   pref = (__gm__ U256s*)(scr + 16384ULL);
    __gm__ U256s*   inv  = (__gm__ U256s*)(scr + 32768ULL);
    __gm__ uint8_t* zf   = scr + 49152ULL;
    __gm__ Fp12s*   fp12_tmp = (__gm__ Fp12s*)(scr + 65536ULL); // 512 * 384B = 196,608 B -> ends 262 KB < 480 KB!

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 116);

    const __gm__ G1Affs* gP = (const __gm__ G1Affs*)P_gm;
    const __gm__ G2Affs* gQ = (const __gm__ G2Affs*)Q_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 96u);

    // 116 FpVec slots:
    //   0..11:  PF   (f)
    //  12..23:  PFT1 (during Miller: TX=12, TY=14, TZ=16, QX=18, QY=20, NQY=22)
    //  24..35:  PFT2 (during Miller: XP=24, YP=25, NXP=26, NYP=27, X3P=28, L00=29, L01=31, L11=33)
    //  36..47:  PT0  (during Miller: QFX=36, QFY=38)
    //  48..59:  PT1
    //  60..71:  PTMP
    //  72..115: PW (44 scratch slots!)
    constexpr uint32_t PF=0, PFT1=12, PFT2=24, PT0=36, PT1=48, PTMP=60, PW=72;
    constexpr uint32_t TX=12, TY=14, TZ=16, QX=18, QY=20, NQY=22;
    constexpr uint32_t XP=24, YP=25, NXP=26, NYP=27, X3P=28, L00=29, L01=31, L11=33, QFX=36, QFY=38;

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        // Pack 512 P and Q coordinates -> Mont-2^260
        for (uint32_t l = 0; l < FP_V; ++l) { G1Affs p; gm_load_g1(p, &gP[base + l]); gm_store_u256(&su0[l], p.x); gm_store_u256(&pref[l], p.y); }
        v_pack_slot(E, XP, su0);  v_norm_to_m260(E, XP);
        v_pack_slot(E, YP, pref); v_norm_to_m260(E, YP);
        E.sm9_neg(NXP, XP); E.sm9_neg(NYP, YP); E.sm9_tpl(X3P, XP);

        for (int c = 0; c < 4; ++c) {
            for (uint32_t l = 0; l < FP_V; ++l) {
                const __gm__ uint32_t* qp = (const __gm__ uint32_t*)&gQ[base + l] + c * 8;
                U256s v; for (int w = 0; w < 8; ++w) v.v[w] = qp[w];
                gm_store_u256(&su0[l], v);
            }
            v_pack_slot(E, QX + (uint32_t)c, su0);
            v_norm_to_m260(E, QX + (uint32_t)c);
        }
        v_fp2_neg(E, NQY, QY);
        v_fp2_copy(E, TX, QX); v_fp2_copy(E, TY, QY); v_fp2_one(E, TZ);

        // Miller Loop over NAF(6t+2):
        v_line_dbl(E, TX, TY, TZ, L00, L01, L11, X3P, NYP, PW);
        v_fp6_zero(E, PF); v_fp6_zero(E, PF + 6);
        v_fp2_copy(E, PF + 0, L00); v_fp2_copy(E, PF + 2, L01); v_fp2_copy(E, PF + 8, L11);

        for (int bit = 63; bit >= 0; --bit) {
            v_fp12_sqr(E, PF, PF, PW);
            v_line_dbl(E, TX, TY, TZ, L00, L01, L11, X3P, NYP, PW);
            v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW);
            if (bit == 62 || bit == 25 || bit == 21 || bit == 8 || bit == 6) {
                v_line_add(E, TX, TY, TZ, QX, QY, L00, L01, L11, NXP, YP, PW, true);
                v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW);
            } else if (bit == 19 || bit == 17 || bit == 13 || bit == 11 || bit == 1) {
                v_line_add(E, TX, TY, TZ, QX, NQY, L00, L01, L11, NXP, YP, PW, true);
                v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW);
            }
        }
        // Final Frobenius steps: Q1 = pi_q(Q), Q2 = -pi_q^2(Q)
        v_fp2_conj(E, QFX, QX); v_fp2_mul_const(E, QFX, QFX, SM9_INV_FROB_V1_L);
        v_fp2_conj(E, QFY, QY); v_fp2_mul_const(E, QFY, QFY, SM9_INV_FROB_W3_L);
        v_line_add(E, TX, TY, TZ, QFX, QFY, L00, L01, L11, NXP, YP, PW, true);
        v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW);

        v_fp2_mul_const(E, QFX, QX, SM9_INV_FROB_V1SQ_L);
        v_fp2_copy(E, QFY, QY);
        v_line_add(E, TX, TY, TZ, QFX, QFY, L00, L01, L11, NXP, YP, PW, false);
        v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW);

        // Final Exponentiation:
        // 1. Easy part: f = f^((q^6 - 1)(q^2 + 1)) (ONE batched inv across 512 lanes!)
        v_fp12_inv_batched(E, PT0, PF, PW, su0, pref, inv, zf);
        v_fp12_conj(E, PT1, PF);
        v_fp12_mul(E, PT0, PT1, PT0, PW);
        v_fp12_frob2(E, PT1, PT0);
        v_fp12_mul(E, PF, PT1, PT0, PW);

        // 2. Hard part: Scott et al. (2009) + Karabina Compressed Cyclotomic Squaring
        v_fp12_exp_t_cyc(E, PFT1, PF,   PTMP, PW, su0, pref, inv, zf);
        v_fp12_exp_t_cyc(E, PFT2, PFT1, PTMP, PW, su0, pref, inv, zf);
        v_fp12_exp_t_cyc(E, PT0,  PFT2, PTMP, PW, su0, pref, inv, zf);
        v_fp12_frob1(E, PTMP, PT0); v_fp12_mul(E, PT0, PT0, PTMP, PW); v_fp12_conj(E, PT0, PT0);
        v_fp12_sqr_cyc(E, PT0, PT0, PW);

        v_fp12_frob1(E, PTMP, PFT2); v_fp12_mul(E, PTMP, PFT1, PTMP, PW); v_fp12_conj(E, PTMP, PTMP);
        v_fp12_mul(E, PT0, PT0, PTMP, PW);

        v_fp12_conj(E, PTMP, PFT2);
        v_fp12_mul(E, PT0, PT0, PTMP, PW);
        v_fp12_mul(E, PT1, PT0, PTMP, PW);

        v_fp12_frob1(E, PTMP, PFT1); v_fp12_conj(E, PTMP, PTMP);
        v_fp12_mul(E, PT1, PT1, PTMP, PW);

        v_fp12_frob2(E, PTMP, PFT2);
        v_fp12_mul(E, PT0, PT0, PTMP, PW);

        v_fp12_sqr_cyc(E, PT1, PT1, PW);
        v_fp12_mul(E, PT1, PT1, PT0, PW);
        v_fp12_sqr_cyc(E, PT1, PT1, PW);

        v_fp12_conj(E, PTMP, PF);
        v_fp12_mul(E, PT0, PT1, PTMP, PW);
        v_fp12_sqr_cyc(E, PT0, PT0, PW);

        v_fp12_frob1(E, PFT1, PF);
        v_fp12_frob2(E, PFT2, PF);
        v_fp12_mul(E, PTMP, PFT1, PFT2, PW);
        v_fp12_frob3(E, PFT1, PF);
        v_fp12_mul(E, PTMP, PTMP, PFT1, PW);
        v_fp12_mul(E, PT1, PT1, PTMP, PW);
        v_fp12_mul(E, PF, PT0, PT1, PW);

        // Convert 12 Fp limbs Mont-2^260 -> Normal and write 512 Fp12s via UB DataCopy!
        for (uint32_t c = 0; c < 12u; ++c) {
            v_m260_to_norm(E, PF + c);
            v_extract_slot(E, PF + c, su0);
            for (uint32_t l = 0; l < FP_V; ++l) {
                U256s v; gm_load_u256(v, &su0[l]);
                gm_store_u256(((__gm__ U256s*)&fp12_tmp[l]) + c, v);
            }
        }
        auto ub32 = E.T.ReinterpretCast<uint32_t>(); // 80 KB UB -> holds 128 Fp12s = 49,152 B cleanly!
        for (uint32_t q = 0; q < 4u; ++q) {
            for (uint32_t i = 0; i < 128u; ++i) {
                Fp12s f; gm_load_fp12(f, &fp12_tmp[q * 128u + i]);
                const uint32_t* pw = (const uint32_t*)&f;
                for (uint32_t w = 0; w < 96u; ++w) ub32.SetValue(i * 96u + w, pw[w]);
            }
            pipe_barrier(PIPE_ALL);
            DataCopy(gOut[((uint64_t)base + q * 128u) * 96u], ub32, 128u * 96u);
            pipe_barrier(PIPE_ALL);
        }
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        __gm__ Fp12s* out_raw = (__gm__ Fp12s*)out_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            G1Affs pn, pm; gm_load_g1(pn, &gP[base + l]); s_fp_to_m256(pm.x, pn.x); s_fp_to_m256(pm.y, pn.y);
            G2Affs qn, qm; gm_load_g2(qn, &gQ[base + l]);
            s_fp_to_m256(qm.x.c0, qn.x.c0); s_fp_to_m256(qm.x.c1, qn.x.c1);
            s_fp_to_m256(qm.y.c0, qn.y.c0); s_fp_to_m256(qm.y.c1, qn.y.c1);
            Fp12s rm, rn; s_sm9_pairing_m256(rm, pm, qm); s_fp12_m256_to_norm(rn, rm);
            gm_store_fp12(&out_raw[base + l], rn);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)out_gm, (uint64_t)n * sizeof(Fp12s));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// ============================================================================
// Core Kernel 6: GT Fixed-Base Exp g^k (V = 512, 4D-GLS CVP w=16 Table!)
//   ONLY 15 Fp12 muls + 3 Frobenius maps!
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_gt_fixed_exp_cann(GM_ADDR out_gm, GM_ADDR k_gm,
                                                              GM_ADDR tbl_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM9_L2_SLOTS_GT_FIX * FP_ELEMS;
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)80 * FP_ELEMS); // 640 KB scratch
    __gm__ U256s*   su0      = (__gm__ U256s*)(scr + 0ULL);
    __gm__ int32_t* digs     = (__gm__ int32_t*)(scr + 16384ULL); // 32 KB
    __gm__ uint8_t* fl       = scr + 49152ULL;
    __gm__ Fp12s*   fp12_tmp = (__gm__ Fp12s*)(scr + 65536ULL); // 196 KB -> ends 262 KB < 640 KB!

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 80);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_z = masks[FP_V], m_init = masks[2 * FP_V], m_ninit = masks[3 * FP_V];

    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    const __gm__ Fp12s* tbl = (const __gm__ Fp12s*)tbl_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 96u);
    U256s q_sm9; for (int i = 0; i < 8; ++i) q_sm9.v[i] = SM9_Q_U32[i];

    constexpr uint32_t ACC=0, TERM=12, NEXT=24, PW=36; // 36+44 = 80 slots!

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        __gm__ uint8_t* acc_inf = fl;
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            uint64_t ka[4]; bool kn[4];
            gls_decompose_4d_cvp_s(ka, kn, kl);
            for (int j = 0; j < 4; ++j) {
                int32_t d4[4]; sm9_decomp_w16_u64(d4, ka[j], kn[j]);
                for (int w = 0; w < 4; ++w) digs[(uint32_t)(j * 4 + w) * FP_V + l] = d4[w];
            }
            acc_inf[l] = 1u;
        }
        v_fp12_one(E, ACC);
        bool all_inf = true;
        for (int j = 3; j >= 0; --j) {
            if (!all_inf) v_fp12_frob1(E, ACC, ACC);
            for (uint32_t win = 0; win < 4u; ++win) {
                uint32_t any_nz = 0u, any_z = 0u, any_init = 0u;
                const __gm__ Fp12s* wbase = tbl + (uint64_t)win * SM9_GLS_W0_LEN;
                for (uint32_t l = 0; l < FP_V; ++l) {
                    int32_t d = digs[(uint32_t)(j * 4 + (int)win) * FP_V + l];
                    uint32_t nz = (d != 0) ? 1u : 0u;
                    any_nz |= nz; any_z |= (nz ^ 1u);
                    uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                    any_init |= is_init;
                    uint32_t idx = (d == 0) ? 0u : (uint32_t)((d > 0 ? d : -d) - 1);
                    Fp12s f; gm_load_fp12(f, &wbase[idx]);
                    if (d < 0) {
                        U256s* p = (U256s*)&f.c1;
                        for (int c = 0; c < 6; ++c) if (!u256_is_zero(p[c])) u256_sub_raw(p[c], q_sm9, p[c]);
                    }
                    gm_store_fp12(&fp12_tmp[l], f);
                    m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);     m_z.SetValue(l, nz ? 0u : 0xFFFFFFFFu);
                    m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u); m_ninit.SetValue(l, is_init ? 0u : 0xFFFFFFFFu);
                    if (nz) acc_inf[l] = 0u;
                }
                pipe_barrier(PIPE_ALL);
                if (!any_nz) continue;
                for (uint32_t c = 0; c < 12u; ++c) {
                    for (uint32_t l = 0; l < FP_V; ++l) {
                        U256s v; gm_load_u256(v, ((const __gm__ U256s*)&fp12_tmp[l]) + c);
                        gm_store_u256(&su0[l], v);
                    }
                    v_pack_slot(E, TERM + c, su0);
                }
                if (all_inf) {
                    if (any_z) v_fp12_select(E, ACC, TERM, ACC, m_nz, m_z);
                    else v_fp12_copy(E, ACC, TERM);
                    all_inf = false; continue;
                }
                v_fp12_mul(E, NEXT, ACC, TERM, PW);
                if (any_init) v_fp12_select(E, NEXT, TERM, NEXT, m_init, m_ninit);
                if (any_z)    v_fp12_select(E, ACC, NEXT, ACC, m_nz, m_z);
                else          v_fp12_copy(E, ACC, NEXT);
            }
        }
        for (uint32_t c = 0; c < 12u; ++c) {
            v_m260_to_norm(E, ACC + c);
            v_extract_slot(E, ACC + c, su0);
            for (uint32_t l = 0; l < FP_V; ++l) {
                U256s v; gm_load_u256(v, &su0[l]);
                gm_store_u256(((__gm__ U256s*)&fp12_tmp[l]) + c, v);
            }
        }
        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t q = 0; q < 4u; ++q) {
            for (uint32_t i = 0; i < 128u; ++i) {
                Fp12s f; gm_load_fp12(f, &fp12_tmp[q * 128u + i]);
                const uint32_t* pw = (const uint32_t*)&f;
                for (uint32_t w = 0; w < 96u; ++w) ub32.SetValue(i * 96u + w, pw[w]);
            }
            pipe_barrier(PIPE_ALL);
            DataCopy(gOut[((uint64_t)base + q * 128u) * 96u], ub32, 128u * 96u);
            pipe_barrier(PIPE_ALL);
        }
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        Fp12s g260, gn, gm; gm_load_fp12(g260, &tbl[0]);
        const U256s* ps = (const U256s*)&g260; U256s* pd = (U256s*)&gn;
        for (int c = 0; c < 12; ++c) s_m260_to_norm(pd[c], ps[c]);
        s_fp12_norm_to_m256(gm, gn);
        __gm__ Fp12s* out_raw = (__gm__ Fp12s*)out_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            Fp12s rm, rn; s_gt_exp_gls(rm, gm, kl); s_fp12_m256_to_norm(rn, rm);
            gm_store_fp12(&out_raw[base + l], rn);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)out_gm, (uint64_t)n * sizeof(Fp12s));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// ============================================================================
// Core Kernel 7: GT Unknown-Base Exp g^k (V = 512, 4D-GLS 15-Entry Table!)
//   ONLY 63 cyclotomic squarings + 63 Fp12 muls per element!
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_gt_unknown_exp_cann(GM_ADDR out_gm, GM_ADDR g_gm,
                                                                GM_ADDR k_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM9_L2_SLOTS_GT_UNK * FP_ELEMS;
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)80 * FP_ELEMS); // 3.52 MB L2 scratch
    __gm__ U256s*   su0      = (__gm__ U256s*)(scr + 0ULL);
    __gm__ uint8_t* widx     = scr + 16384ULL;                   // 64 * 512 = 32 KB
    __gm__ uint8_t* fl       = scr + 49152ULL;                   // 4 KB
    __gm__ Fp12s*   fp12_tmp = (__gm__ Fp12s*)(scr + 65536ULL);  // 196,608 B
    __gm__ Fp12s*   tbl16    = (__gm__ Fp12s*)(scr + 262144ULL); // 16 * 512 * 384B = 3,145,728 B -> ends 3.40 MB < 3.52 MB!

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 80);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_z = masks[FP_V], m_init = masks[2 * FP_V], m_ninit = masks[3 * FP_V];

    const __gm__ Fp12s* gIn = (const __gm__ Fp12s*)g_gm;
    const __gm__ U256s* gk  = (const __gm__ U256s*)k_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 96u);

    constexpr uint32_t ACC=0, TERM=12, NEXT=24, PW=36;

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        // 1. Decompose 512 scalars via 4D-GLS CVP & fill tbl16[1,2,4,8] (Mont-2^260)
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            uint64_t ka[4]; bool kn[4];
            gls_decompose_4d_cvp_s(ka, kn, kl);
            for (int b = 0; b < 64; ++b) {
                uint8_t m = (uint8_t)(((ka[0] >> b) & 1ULL) | (((ka[1] >> b) & 1ULL) << 1) |
                                      (((ka[2] >> b) & 1ULL) << 2) | (((ka[3] >> b) & 1ULL) << 3));
                widx[(uint32_t)b * FP_V + l] = m;
            }
            Fp12s gn, gm; gm_load_fp12(gn, &gIn[base + l]);
            s_fp12_norm_to_m256(gm, gn);
            Fp12s gi[4]; s_fp12_copy(gi[0], gm); s_fp12_frob1(gi[1], gm); s_fp12_frob2(gi[2], gm); s_fp12_frob3(gi[3], gm);
            const uint32_t pslot[4] = {1u, 2u, 4u, 8u};
            for (int j = 0; j < 4; ++j) {
                if (kn[j]) s_fp12_conj(gi[j], gi[j]);
                Fp12s g260; s_fp12_m256_to_m260(g260, gi[j]);
                gm_store_fp12(&tbl16[(uint64_t)pslot[j] * FP_V + l], g260);
            }
        }
        // 2. Build 11 subset products {3,5,6,7,9,10,11,12,13,14,15} using 11 vector Fp12 muls!
        const uint8_t sub_dst[11] = {3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
        const uint8_t sub_a[11]   = {1, 1, 2, 3, 1,  2,  3,  4,  5,  6,  7};
        const uint8_t sub_b[11]   = {2, 4, 4, 4, 8,  8,  8,  8,  8,  8,  8};
        for (uint32_t m = 0; m < 11u; ++m) {
            sm9_fp12_load_row(E, tbl16, su0, sub_a[m], ACC);
            sm9_fp12_load_row(E, tbl16, su0, sub_b[m], TERM);
            v_fp12_mul(E, NEXT, ACC, TERM, PW);
            sm9_fp12_store_row(E, tbl16, su0, sub_dst[m], NEXT);
        }

        // 3. 64-bit Shamir GLS Loop: 63 cyclotomic squarings + 63 Fp12 muls!
        v_fp12_one(E, ACC);
        __gm__ uint8_t* acc_inf = fl;
        for (uint32_t l = 0; l < FP_V; ++l) acc_inf[l] = 1u;
        bool all_inf = true;
        for (int bit = 63; bit >= 0; --bit) {
            if (!all_inf) v_fp12_sqr_cyc(E, ACC, ACC, PW);
            uint32_t any_nz = 0u, any_z = 0u, any_init = 0u;
            for (uint32_t l = 0; l < FP_V; ++l) {
                uint8_t idx = widx[(uint32_t)bit * FP_V + l];
                uint32_t nz = (idx != 0u) ? 1u : 0u;
                any_nz |= nz; any_z |= (nz ^ 1u);
                uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                any_init |= is_init;
                Fp12s f; gm_load_fp12(f, &tbl16[(uint64_t)(nz ? idx : 1u) * FP_V + l]);
                gm_store_fp12(&fp12_tmp[l], f);
                m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);     m_z.SetValue(l, nz ? 0u : 0xFFFFFFFFu);
                m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u); m_ninit.SetValue(l, is_init ? 0u : 0xFFFFFFFFu);
                if (nz) acc_inf[l] = 0u;
            }
            pipe_barrier(PIPE_ALL);
            if (!any_nz) continue;
            for (uint32_t c = 0; c < 12u; ++c) {
                for (uint32_t l = 0; l < FP_V; ++l) {
                    U256s v; gm_load_u256(v, ((const __gm__ U256s*)&fp12_tmp[l]) + c);
                    gm_store_u256(&su0[l], v);
                }
                v_pack_slot(E, TERM + c, su0);
            }
            if (all_inf) {
                if (any_z) v_fp12_select(E, ACC, TERM, ACC, m_nz, m_z);
                else v_fp12_copy(E, ACC, TERM);
                all_inf = false; continue;
            }
            v_fp12_mul(E, NEXT, ACC, TERM, PW);
            if (any_init) v_fp12_select(E, NEXT, TERM, NEXT, m_init, m_ninit);
            if (any_z)    v_fp12_select(E, ACC, NEXT, ACC, m_nz, m_z);
            else          v_fp12_copy(E, ACC, NEXT);
        }
        for (uint32_t c = 0; c < 12u; ++c) {
            v_m260_to_norm(E, ACC + c);
            v_extract_slot(E, ACC + c, su0);
            for (uint32_t l = 0; l < FP_V; ++l) {
                U256s v; gm_load_u256(v, &su0[l]);
                gm_store_u256(((__gm__ U256s*)&fp12_tmp[l]) + c, v);
            }
        }
        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t q = 0; q < 4u; ++q) {
            for (uint32_t i = 0; i < 128u; ++i) {
                Fp12s f; gm_load_fp12(f, &fp12_tmp[q * 128u + i]);
                const uint32_t* pw = (const uint32_t*)&f;
                for (uint32_t w = 0; w < 96u; ++w) ub32.SetValue(i * 96u + w, pw[w]);
            }
            pipe_barrier(PIPE_ALL);
            DataCopy(gOut[((uint64_t)base + q * 128u) * 96u], ub32, 128u * 96u);
            pipe_barrier(PIPE_ALL);
        }
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        __gm__ Fp12s* out_raw = (__gm__ Fp12s*)out_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            Fp12s gn, gm; gm_load_fp12(gn, &gIn[base + l]); s_fp12_norm_to_m256(gm, gn);
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            Fp12s rm, rn; s_gt_exp_gls(rm, gm, kl); s_fp12_m256_to_norm(rn, rm);
            gm_store_fp12(&out_raw[base + l], rn);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)out_gm, (uint64_t)n * sizeof(Fp12s));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// ============================================================================
// C++ Launch Wrappers
// ============================================================================
namespace guomi {
namespace sm9 {

static inline uint32_t blk_v512(uint32_t n, uint32_t num_cores) {
    uint32_t t = n / FP_V;
    if (t == 0u) return 1u;
    return (t < num_cores) ? t : num_cores;
}

void launch_sm9_build_g1_w16_table(void* d_tbl_g1, const void* d_base_or_null, aclrtStream stream) {
    k_sm9_build_g1_w16_tbl_cann<<<48, nullptr, stream>>>((uint8_t*)d_tbl_g1, (uint8_t*)d_base_or_null);
}
void launch_sm9_build_g2_gls_table(void* d_tbl_g2, const void* d_base_or_null, aclrtStream stream) {
    k_sm9_build_g2_gls_tbl_cann<<<48, nullptr, stream>>>((uint8_t*)d_tbl_g2, (uint8_t*)d_base_or_null);
}
void launch_sm9_build_gt_gls_table(void* d_tbl_gt, const void* d_g_fp12_norm, aclrtStream stream) {
    k_sm9_build_gt_gls_tbl_cann<<<48, nullptr, stream>>>((uint8_t*)d_tbl_gt, (uint8_t*)d_g_fp12_norm);
}

void launch_sm9_g1_fixed_pmul(void* d_out_g1, const void* d_k, const void* d_tbl_g1,
                              void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_g1_fixed_pmul_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_out_g1, (uint8_t*)d_k, (uint8_t*)d_tbl_g1, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_g1_unknown_pmul(void* d_out_g1, const void* d_P, const void* d_k,
                                void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_g1_unknown_pmul_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_out_g1, (uint8_t*)d_P, (uint8_t*)d_k, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_g2_fixed_pmul(void* d_out_g2, const void* d_k, const void* d_tbl_g2,
                              void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_g2_fixed_pmul_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_out_g2, (uint8_t*)d_k, (uint8_t*)d_tbl_g2, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_g2_unknown_pmul(void* d_out_g2, const void* d_Q, const void* d_k,
                                void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_g2_unknown_pmul_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_out_g2, (uint8_t*)d_Q, (uint8_t*)d_k, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_pairing_batch(void* d_out_fp12, const void* d_P, const void* d_Q,
                              void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_pairing_batch_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_out_fp12, (uint8_t*)d_P, (uint8_t*)d_Q, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_gt_fixed_exp(void* d_out_fp12, const void* d_k, const void* d_tbl_gt,
                             void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_gt_fixed_exp_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_out_fp12, (uint8_t*)d_k, (uint8_t*)d_tbl_gt, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_gt_unknown_exp(void* d_out_fp12, const void* d_g, const void* d_k,
                               void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_gt_unknown_exp_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_out_fp12, (uint8_t*)d_g, (uint8_t*)d_k, (uint8_t*)d_l2_ws, n);
}

} // namespace sm9
} // namespace guomi
