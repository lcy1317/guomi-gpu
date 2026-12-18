#include "kernel_operator.h"
#include "backends/cann/common/fp256_vec.h"
#include "backends/cann/sm9/sm9_cann_scalar.h"
#include "backends/cann/sm9/sm9_sm3_v512.h"
#include <cstdint>

using namespace AscendC;
using namespace guomi::cann_vec;
using namespace guomi::cann_math;
using namespace guomi::sm9;

namespace {

// ============================================================================
// Vector Slot Pack/Extract & 6-Level Tree Batch-Inv Helpers (Mont-2^260 L13)
// ============================================================================
__aicore__ __attribute__((noinline)) void v_extract_slot(Fp256Engine& E, uint32_t slot, __gm__ U256s* dst) {
    E.extract_slot_to_strided_gm_vec(slot, (__gm__ uint32_t*)dst, 0u, true);
    GlobalTensor<uint32_t> gDst; gDst.SetGlobalBuffer((__gm__ uint32_t*)dst, FP_V * 8u);
    DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gDst);
    pipe_barrier(PIPE_ALL);
}

__aicore__ __attribute__((noinline)) void v_pack_slot(Fp256Engine& E, uint32_t slot, const __gm__ U256s* src) {
    E.pack_gm_u256_to_slot(slot, src);
}

__aicore__ __attribute__((noinline)) void sm9_batch_inv_m260_8(U256s out[8], const U256s in[8]) {
    U256s pref[8], c264, inv_all, cur;
    s_fp_load(c264, SM9_C264_U32);
    u256_copy(pref[0], in[0]);
    for (int i = 1; i < 8; ++i) s_fp_mul(pref[i], pref[i - 1], in[i]);
    s_fp_inv_m256(inv_all, pref[7]);
    s_fp_mul(cur, inv_all, c264);
    for (int i = 7; i >= 1; --i) {
        s_fp_mul(out[i], pref[i - 1], cur);
        s_fp_mul(cur, cur, in[i]);
    }
    u256_copy(out[0], cur);
}

__aicore__ __attribute__((noinline)) void sm9_fn_batch_inv_m260_8(U256s out[8], const U256s in[8]) {
    U256s pref[8], c264, inv_all, cur;
    s_fp_load(c264, SM9_N_C264_U32);
    u256_copy(pref[0], in[0]);
    for (int i = 1; i < 8; ++i) s_fn_mul(pref[i], pref[i - 1], in[i]);
    s_fn_inv_m256(inv_all, pref[7]);
    s_fn_mul(cur, inv_all, c264);
    for (int i = 7; i >= 1; --i) {
        s_fn_mul(out[i], pref[i - 1], cur);
        s_fn_mul(cur, cur, in[i]);
    }
    u256_copy(out[0], cur);
}

__aicore__ inline uint32_t sm9_vec_batch_inv(Fp256Engine& E, uint32_t dst_slot, uint32_t src_slot,
                                             uint32_t tmp0, uint32_t tmp1, uint32_t tmp_p4,
                                             LocalTensor<uint32_t>& m_iszero) {
    U256s p5[8], inv5[8];
    uint32_t any_z = E.vec_batch_inv_tree_fwd(src_slot, tmp0, tmp1, tmp_p4, m_iszero, p5, true);
    sm9_batch_inv_m260_8(inv5, p5);
    E.vec_batch_inv_tree_bwd(dst_slot, tmp0, tmp1, tmp_p4, m_iszero, any_z, inv5, true);
    return any_z;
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
__aicore__ inline void v_fp2_sub2(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b, uint32_t c) { E.sm9_sub2(d, a, b, c); E.sm9_sub2(d + 1, a + 1, b + 1, c + 1); }
__aicore__ inline void v_fp2_sub_dbl(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) { E.sm9_sub_dbl(d, a, b); E.sm9_sub_dbl(d + 1, a + 1, b + 1); }
__aicore__ inline void v_fp2_neg(Fp256Engine& E, uint32_t d, uint32_t a) { E.sm9_neg(d, a); E.sm9_neg(d + 1, a + 1); }
__aicore__ inline void v_fp2_conj(Fp256Engine& E, uint32_t d, uint32_t a) { E.copy_slot(d, a); E.sm9_neg(d + 1, a + 1); }
__aicore__ inline void v_fp2_dbl(Fp256Engine& E, uint32_t d, uint32_t a) { E.sm9_dbl(d, a); E.sm9_dbl(d + 1, a + 1); }
__aicore__ inline void v_fp2_tpl(Fp256Engine& E, uint32_t d, uint32_t a) { E.sm9_tpl(d, a); E.sm9_tpl(d + 1, a + 1); }
__aicore__ inline void v_fp2_mul_small(Fp256Engine& E, uint32_t d, uint32_t a, int32_t k) { E.sm9_mul_small(d, a, k); E.sm9_mul_small(d + 1, a + 1, k); }
__aicore__ inline void v_fp2_half(Fp256Engine& E, uint32_t d, uint32_t a) { E.sm9_half(d, a); E.sm9_half(d + 1, a + 1); }
__aicore__ inline void v_fp2_mul_fp(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t k) { E.sm9_mul(d, a, k); E.sm9_mul(d + 1, a + 1, k); }
__aicore__ inline void v_fp2_mul_const(Fp256Engine& E, uint32_t d, uint32_t a, const int32_t C[20]) {
    E.sm9_mul_const(d, a, C); E.sm9_mul_const(d + 1, a + 1, C);
}
__aicore__ inline void v_fp2_select_m(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b,
                                      const LocalTensor<uint32_t>& m) {
    E.vec_select_m(d, a, b, m); E.vec_select_m(d + 1, a + 1, b + 1, m);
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
// Fused d = b + a*u = (b0 - 2*a1, b1 + a0) — ONLY 2 Fp ops! (Requires d != a; safe when d == b!)
__aicore__ inline void v_fp2_add_mul_u(Fp256Engine& E, uint32_t d, uint32_t b, uint32_t a) {
    E.sm9_sub_dbl(d, b, a + 1);
    E.sm9_add(d + 1, b + 1, a);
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

// In-UB Fused Karatsuba Fp2 Mul: ONLY 2 scratch slots (w, w+1), -33% L2 traffic! Safe when d == a or d == b!
__aicore__ inline void v_fp2_mul(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b, uint32_t w) {
    E.sm9_fp2_mul_fused(d, a, b, w, w + 1u);
}

// In-UB Fused 2-Mul Complex Fp2 Squaring: ONLY 1 scratch slot (w), -62.5% L2 traffic! Safe when d == a!
__aicore__ inline void v_fp2_sqr(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    E.sm9_fp2_sqr_fused(d, a, w);
}

// Fp6 helpers (6 consecutive slots)
__aicore__ inline void v_fp6_copy(Fp256Engine& E, uint32_t d, uint32_t a) {
    if (d == a) return;
    for (uint32_t i = 0; i < 6; ++i) E.copy_slot(d + i, a + i);
}
__aicore__ inline void v_fp6_zero(Fp256Engine& E, uint32_t d) { for (uint32_t i = 0; i < 6; ++i) E.set_zero(d + i); }
__aicore__ inline void v_fp6_add(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) { for (uint32_t i = 0; i < 6; ++i) E.sm9_add(d + i, a + i, b + i); }
__aicore__ inline void v_fp6_sub(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) { for (uint32_t i = 0; i < 6; ++i) E.sm9_sub(d + i, a + i, b + i); }
__aicore__ inline void v_fp6_sub2(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b, uint32_t c) { for (uint32_t i = 0; i < 6; ++i) E.sm9_sub2(d + i, a + i, b + i, c + i); }
__aicore__ inline void v_fp6_neg(Fp256Engine& E, uint32_t d, uint32_t a) { for (uint32_t i = 0; i < 6; ++i) E.sm9_neg(d + i, a + i); }
__aicore__ inline void v_fp6_mul_v(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    // (c0 + c1*v + c2*v^2)*v = c2*u + c0*v + c1*v^2 (needs 3 temp slots w..w+2!)
    v_fp2_mul_u(E, w, a + 4, w + 2);
    v_fp2_copy(E, d + 4, a + 2);
    v_fp2_copy(E, d + 2, a + 0);
    v_fp2_copy(E, d + 0, w);
}
// Fused d = a + b*v = (a0 + b2*u, a1 + b0, a2 + b1) — ZERO copy_slot! (Requires d != b!)
__aicore__ inline void v_fp6_add_mul_v(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b) {
    v_fp2_add_mul_u(E, d + 0, a + 0, b + 4);
    v_fp2_add(E, d + 2, a + 2, b + 0);
    v_fp2_add(E, d + 4, a + 4, b + 2);
}

// Karatsuba Fp6 mul (6 Fp2 muls = 18 Fp muls; ONLY 12 scratch slots when d!=a,b, 18 when aliasing!)
__aicore__ __attribute__((noinline)) void v_fp6_mul(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b, uint32_t w) {
    bool direct = (d != a && d != b);
    uint32_t v0 = w+0, v1 = w+2, v2 = w+4, s0 = w+6, s1 = w+8;
    uint32_t r0 = w+10, r1 = w+12, r2 = w+14, w2 = direct ? (w+10u) : (w+16u);
    v_fp2_mul(E, v0, a+0, b+0, w2);
    v_fp2_mul(E, v1, a+2, b+2, w2);
    v_fp2_mul(E, v2, a+4, b+4, w2);

    v_fp2_add(E, s0, a+2, a+4); v_fp2_add(E, s1, b+2, b+4);
    v_fp2_mul(E, s0, s0, s1, w2);
    v_fp2_sub2(E, s0, s0, v1, v2);
    v_fp2_add_mul_u(E, direct ? d+0 : r0, v0, s0);

    v_fp2_add(E, s0, a+0, a+2); v_fp2_add(E, s1, b+0, b+2);
    v_fp2_mul(E, s0, s0, s1, w2);
    v_fp2_sub2(E, s0, s0, v0, v1);
    v_fp2_add_mul_u(E, direct ? d+2 : r1, s0, v2);

    v_fp2_add(E, s0, a+0, a+4); v_fp2_add(E, s1, b+0, b+4);
    v_fp2_mul(E, s0, s0, s1, w2);
    v_fp2_sub2(E, s0, s0, v0, v2);
    v_fp2_add(E, direct ? d+4 : r2, s0, v1);

    if (!direct) { v_fp2_copy(E, d+0, r0); v_fp2_copy(E, d+2, r1); v_fp2_copy(E, d+4, r2); }
}

// Chung-Hasan Fp6 sqr (5 Fp2 ops = 15 Fp muls; ONLY 14 scratch slots when d!=a, 18 when aliasing!)
__aicore__ __attribute__((noinline)) void v_fp6_sqr(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    bool direct = (d != a);
    uint32_t s0=w+0, s1=w+2, s2=w+4, s3=w+6, s4=w+8, t=w+10;
    uint32_t r0=w+12, r1=w+14, w2 = direct ? (w+12u) : (w+16u);
    v_fp2_sqr(E, s0, a+0, w2);
    v_fp2_mul(E, s1, a+0, a+2, w2); v_fp2_dbl(E, s1, s1);
    v_fp2_sub(E, t, a+0, a+2); v_fp2_add(E, t, t, a+4); v_fp2_sqr(E, s2, t, w2);
    v_fp2_mul(E, s3, a+2, a+4, w2); v_fp2_dbl(E, s3, s3);
    v_fp2_sqr(E, s4, a+4, w2);

    v_fp2_add_mul_u(E, direct ? d+0 : r0, s0, s3);
    v_fp2_add_mul_u(E, direct ? d+2 : r1, s1, s4);
    v_fp2_add(E, d+4, s1, s2); v_fp2_add(E, d+4, d+4, s3);
    v_fp2_sub2(E, d+4, d+4, s0, s4);
    if (!direct) { v_fp2_copy(E, d+0, r0); v_fp2_copy(E, d+2, r1); }
}

// Sparse Fp6 mul by (b0 + b1*v): 5 Fp2 muls (ONLY 10 scratch slots when d!=a,b0,b1, 14 when aliasing!)
__aicore__ __attribute__((noinline)) void v_fp6_mul_01(Fp256Engine& E, uint32_t d, uint32_t a,
                                                       uint32_t b0, uint32_t b1, uint32_t w) {
    bool direct = (d != a && d != b0 && d != b1);
    uint32_t a0b0=w+0, a1b1=w+2, s0=w+4, s1=w+6, r0=w+8, r1=w+10;
    uint32_t w2 = direct ? (w+8u) : (w+12u);
    v_fp2_mul(E, a0b0, a+0, b0, w2);
    v_fp2_mul(E, a1b1, a+2, b1, w2);
    v_fp2_mul(E, s0, a+4, b1, w2);
    v_fp2_add_mul_u(E, direct ? d+0 : r0, a0b0, s0);
    v_fp2_add(E, s0, a+0, a+2); v_fp2_add(E, s1, b0, b1);
    v_fp2_mul(E, direct ? d+2 : r1, s0, s1, w2);
    v_fp2_sub2(E, direct ? d+2 : r1, direct ? d+2 : r1, a0b0, a1b1);
    v_fp2_mul(E, s0, a+4, b0, w2); v_fp2_add(E, d+4, s0, a1b1);
    if (!direct) { v_fp2_copy(E, d+0, r0); v_fp2_copy(E, d+2, r1); }
}

// Sparse Fp6 mul by (b1*v): 3 Fp2 muls (ONLY 4 scratch slots when direct, 8 when aliasing!)
__aicore__ __attribute__((noinline)) void v_fp6_mul_1(Fp256Engine& E, uint32_t d, uint32_t a,
                                                      uint32_t b1, uint32_t w) {
    bool direct = (d != a && d != b1);
    if (direct) {
        uint32_t r0=w+0, w2=w+2;
        v_fp2_mul(E, r0, a+4, b1, w2); v_fp2_mul_u(E, d+0, r0, w2);
        v_fp2_mul(E, d+2, a+0, b1, w2);
        v_fp2_mul(E, d+4, a+2, b1, w2);
    } else {
        uint32_t r0=w+0, r1=w+2, r2=w+4, w2=w+6;
        v_fp2_mul(E, r0, a+4, b1, w2); v_fp2_mul_u(E, r0, r0, w2);
        v_fp2_mul(E, r1, a+0, b1, w2);
        v_fp2_mul(E, r2, a+2, b1, w2);
        v_fp2_copy(E, d+0, r0); v_fp2_copy(E, d+2, r1); v_fp2_copy(E, d+4, r2);
    }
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
__aicore__ inline void v_fp12_select_m(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b,
                                       const LocalTensor<uint32_t>& m) {
    for (uint32_t i = 0; i < 12; ++i) E.vec_select_m(d + i, a + i, b + i, m);
}

// Fp12 mul (3 Fp6 muls = 54 Fp muls; ONLY 36 scratch slots w..w+35, ZERO copy_slots! Safe when d==a or d==b!)
__aicore__ __attribute__((noinline)) void v_fp12_mul(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t b, uint32_t w) {
    uint32_t t0=w+0, t1=w+6, t2=w+12, t3=w+18, fw=w+24;
    v_fp6_mul(E, t0, a+0, b+0, fw);
    v_fp6_mul(E, t1, a+6, b+6, fw);
    v_fp6_add(E, t2, a+0, a+6);
    v_fp6_add(E, t3, b+0, b+6);
    // a and b are dead: write directly to d+6 (direct=true -> 12 fw slots, 0 copy_slots!)
    v_fp6_mul(E, d+6, t2, t3, fw);
    v_fp6_sub2(E, d+6, d+6, t0, t1);
    v_fp6_add_mul_v(E, d+0, t0, t1);
}

// Complex Fp12 sqr (2 Fp6 muls = 36 Fp muls; ONLY 30 scratch slots w..w+29, ZERO copy_slots!)
__aicore__ __attribute__((noinline)) void v_fp12_sqr(Fp256Engine& E, uint32_t d, uint32_t a, uint32_t w) {
    uint32_t ab=w+0, t0=w+6, t1=w+12, fw=w+18;
    v_fp6_mul(E, ab, a+0, a+6, fw);
    v_fp6_add(E, t0, a+0, a+6);
    v_fp6_add_mul_v(E, t1, a+0, a+6);
    // a is dead: write directly to d+0 (direct=true -> 12 fw slots, 0 copy_slots!)
    v_fp6_mul(E, d+0, t0, t1, fw);
    v_fp6_sub(E, d+0, d+0, ab);
    v_fp6_mul_v(E, t1, ab, fw);
    v_fp6_sub(E, d+0, d+0, t1);
    v_fp6_add(E, d+6, ab, ab);
}

// Sparse Fp12 mul for M-type twist line (l00 + l01*v) + (l11*v)*w: ONLY 30 scratch slots w..w+29, ZERO copy_slots!
__aicore__ __attribute__((noinline)) void v_fp12_mul_sparse(Fp256Engine& E, uint32_t d, uint32_t a,
                                                            uint32_t l00, uint32_t l01, uint32_t l11, uint32_t w) {
    uint32_t t0=w+0, t1=w+6, t2=w+12, b01=w+18, fw=w+20;
    v_fp6_mul_01(E, t0, a+0, l00, l01, fw);
    v_fp6_mul_1(E, t1, a+6, l11, fw);
    v_fp6_add(E, t2, a+0, a+6);
    v_fp2_add(E, b01, l01, l11);
    // a is dead: write directly to d+6 (direct=true -> 10 fw slots, 0 copy_slots!)
    v_fp6_mul_01(E, d+6, t2, l00, b01, fw);
    v_fp6_sub2(E, d+6, d+6, t0, t1);
    v_fp6_add_mul_v(E, d+0, t0, t1);
}

// Granger-Scott Cyclotomic Squaring in G_{Phi_6}: ONLY 18 Fp muls (9 x 2-mul Fp2_sqr) + fused add_mul_u!
__aicore__ inline void v_fp4_sqr(Fp256Engine& E, uint32_t r0, uint32_t r1, uint32_t a, uint32_t b, uint32_t w) {
    uint32_t t0=w+0, t1=w+2, ab=w+4, t2=w+6, w2=w+8;
    v_fp2_sqr(E, t0, a, w2);
    v_fp2_sqr(E, t1, b, w2);
    v_fp2_add(E, ab, a, b);
    v_fp2_sqr(E, t2, ab, w2);
    v_fp2_sub2(E, r1, t2, t0, t1);
    v_fp2_add_mul_u(E, r0, t0, t1);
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

// Karabina Compressed Cyclotomic Power (r <- r^(2^steps)): ONLY 12 Fp_muls/step + 6-Level Tree Batch-Inv!
// Uses ONLY 30 scratch slots w..w+29 (w+18..29 saves pre-compressed backup for exact g1==0 lane fallback!)
__aicore__ __attribute__((noinline)) void v_fp12_karabina_pow2k(Fp256Engine& E, uint32_t r, int steps, uint32_t w,
                                                                LocalTensor<uint32_t>& m_z) {
    uint32_t t10=w+0, t11=w+2, t20=w+4, t21=w+6, fw=w+8, bak=w+18;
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
    // Decompress (g1=r+6, g4=r+4, g2=r+2, g5=r+10) -> (g0=r+0, g3=r+8) via 1 tree-batched Fp2 inv of 4*g1!
    uint32_t den=w+0, nrm=w+2, iden=w+4, u0=w+6, u1=w+8, dw=w+10;
    v_fp2_mul_small(E, den, r+6, 4); // 4*g1
    E.sm9_sqr(dw+0, den); E.sm9_sqr(dw+1, den+1); E.sm9_dbl(dw+1, dw+1); E.sm9_add(nrm, dw+0, dw+1);
    uint32_t any_z = sm9_vec_batch_inv(E, nrm, nrm, dw+0, dw+1, dw+2, m_z);
    E.sm9_mul(iden, den, nrm); E.sm9_mul(dw+0, den+1, nrm); E.sm9_neg(iden+1, dw+0);
    // g3 = (u*g5^2 + 3*g2^2 - 2*g4) / (4*g1)
    v_fp2_sqr(E, u0, r+10, dw);
    v_fp2_sqr(E, u1, r+2,  dw); v_fp2_3a_sub_2b(E, u1, u1, r+4);
    v_fp2_add_mul_u(E, u1, u1, u0);
    v_fp2_mul(E, r+8, u1, iden, dw);
    // g0 = 1 + u * (2*g3^2 + g1*g5 - 3*g4*g2)
    v_fp2_sqr(E, u0, r+8, dw); v_fp2_dbl(E, u0, u0);
    v_fp2_mul(E, u1, r+6, r+10, dw); v_fp2_add(E, u0, u0, u1);
    v_fp2_mul(E, u1, r+4, r+2,  dw); v_fp2_tpl(E, u1, u1);
    v_fp2_sub(E, u0, u0, u1);
    v_fp2_one(E, u1);
    v_fp2_add_mul_u(E, r+0, u1, u0);

    // Exact fallback for any lane where 4*g1 == 0 (e.g. trivial element g == 1)!
    if (any_z) {
        for (uint32_t l = 0; l < FP_V; ++l) {
            if (m_z.GetValue(l) == 0u) continue;
            Fp12s fm, f260;
            for (uint32_t c = 0; c < 12u; ++c) {
                E.load_a(bak + c);
                int32_t L[20]; for (uint32_t k = 0; k < 20; ++k) L[k] = E.A.GetValue(fp_idx(k, l));
                U256s v260, vn; limbs13_to_u256_canon(v260, L, SM9_Q_U32);
                U256s* dst_c = ((U256s*)&fm) + c;
                s_m260_to_norm(vn, v260); s_fp_to_m256(*dst_c, vn);
            }
            for (int s = 0; s < steps; ++s) s_fp12_sqr_cyc(fm, fm);
            s_fp12_m256_to_m260(f260, fm);
            for (uint32_t c = 0; c < 12u; ++c) {
                E.load_a(r + c);
                int32_t L[20]; u256_to_limbs13(L, *(((const U256s*)&f260) + c));
                for (uint32_t k = 0; k < 20; ++k) E.A.SetValue(fp_idx(k, l), L[k]);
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
// In-UB Fused G1 XYZZ Mixed Add (-47% L2 traffic! Outputs nx..nzzz must be disjoint from sx..szzz!)
__aicore__ __attribute__((noinline)) void v_g1_xyzz_madd(Fp256Engine& E,
                                                         uint32_t sx, uint32_t sy, uint32_t szz, uint32_t szzz,
                                                         uint32_t qx, uint32_t qy,
                                                         uint32_t nx, uint32_t ny, uint32_t nzz, uint32_t nzzz,
                                                         uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    // 1. P = qx*szz - sx -> t0 (A holds P)
    E.load_ab(qx, szz); E.sm9_mul_ab_to_tlo(); E.sm9_sub_tlo_by_slot_to_a(sx); E.store_a(t0);
    // 2. PP = P^2 -> t2; PPP = P*PP -> t3; Q = sx*PP -> t4; nzz = szz*PP (B stays PP!)
    E.sm9_sqr_a_to_tlo(); E.store_t_lo(t2);
    E.load_ab(t0, t2);    E.sm9_mul_ab_to_tlo(); E.store_t_lo(t3);
    E.load_a(sx);         E.sm9_mul_ab_to_tlo(); E.store_t_lo(t4);
    E.load_a(szz);        E.sm9_mul_ab_to_tlo(); E.store_t_lo(nzz);
    // 3. nzzz = szzz*PPP; t0 = sy*PPP (B stays PPP!)
    E.load_ab(szzz, t3);  E.sm9_mul_ab_to_tlo(); E.store_t_lo(nzzz);
    E.load_a(sy);         E.sm9_mul_ab_to_tlo(); E.store_t_lo(t0);
    // 4. R = qy*szzz - sy -> t1 (A holds R); nx = R^2 - PPP - 2*Q -> nx (A holds nx)
    E.load_ab(qy, szzz);  E.sm9_mul_ab_to_tlo(); E.sm9_sub_tlo_by_slot_to_a(sy); E.store_a(t1);
    E.sm9_sqr_a_to_tlo(); E.sm9_sub_tlo_by_slot_to_a(t3); E.sm9_sub_dbl_a_by_slot(t4); E.store_a(nx);
    // 5. ny = R*(Q - nx) - sy*PPP (B = nx via UB DataCopy, zero reload!)
    DataCopy(E.B, E.A, FP_ELEMS);
    pipe_barrier(PIPE_ALL);
    E.load_a(t4); E.sm9_sub_ab_to_a();
    pipe_barrier(PIPE_ALL);
    E.load_b(t1); E.sm9_mul_ab_to_tlo();
    E.sm9_sub_tlo_by_slot_to_a(t0); E.store_a(ny);
}

// In-UB Fused G1 Jacobian Doubling (a=0, dbl-2009-l, -47% L2 traffic! Safe when ox==ix, oy==iy, oz==iz!)
__aicore__ __attribute__((noinline)) void v_g1_jac_dbl(Fp256Engine& E,
                                                       uint32_t ox, uint32_t oy, uint32_t oz,
                                                       uint32_t ix, uint32_t iy, uint32_t iz,
                                                       uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    // 1. oz = 2*iy*iz (iz is dead after this!)
    E.load_ab(iy, iz); E.sm9_mul_ab_to_tlo();
    DataCopy(E.A, E.T[0], FP_ELEMS); pipe_barrier(PIPE_V);
    E.sm9_dbl_a(); E.store_a(oz);
    // 2. t1 = B = iy^2; t2 = C = B^2 (iy is dead after this!)
    E.load_a(iy); E.sm9_sqr_a_to_tlo(); E.store_t_lo(t1);
    DataCopy(E.A, E.T[0], FP_ELEMS); pipe_barrier(PIPE_V);
    E.sm9_sqr_a_to_tlo(); E.store_t_lo(t2);
    // 3. t0 = A = ix^2
    E.load_a(ix); E.sm9_sqr_a_to_tlo(); E.store_t_lo(t0);
    // 4. t3 = D = 2*((ix + B)^2 - A - C) (ix is dead after this!)
    E.load_ab(ix, t1); Add(E.A, E.A, E.B, (int32_t)FP_ELEMS); pipe_barrier(PIPE_V);
    E.sm9_reduce_a_mod_q(0);
    E.sm9_sqr_a_to_tlo(); E.sm9_sub_tlo_by_slot_to_a(t0); E.sm9_sub_a_by_slot(t2);
    E.sm9_dbl_a(); E.store_a(t3);
    // 5. t0 = E = 3*A; ox = E^2 - 2*D (A holds ox)
    E.load_a(t0); E.sm9_tpl_a(); E.store_a(t0);
    E.sm9_sqr_a_to_tlo();
    DataCopy(E.A, E.T[0], FP_ELEMS); pipe_barrier(PIPE_V);
    E.sm9_sub_dbl_a_by_slot(t3); E.store_a(ox);
    // 6. t4 = E*(D - ox); oy = t4 - 8*C
    DataCopy(E.B, E.A, FP_ELEMS); pipe_barrier(PIPE_ALL);
    E.load_a(t3); E.sm9_sub_ab_to_a();
    pipe_barrier(PIPE_ALL);
    E.load_b(t0); E.sm9_mul_ab_to_tlo(); E.store_t_lo(t4);
    E.load_a(t2); E.sm9_mul_small_a(8);
    DataCopy(E.B, E.A, FP_ELEMS); pipe_barrier(PIPE_ALL);
    E.load_a(t4); E.sm9_sub_ab_to_a(); E.store_a(oy);
}

// In-UB Fused G1 Jacobian Mixed Add (madd-2007-bl, -48% L2 traffic! Safe when ox==ix, oy==iy, oz==iz!)
__aicore__ __attribute__((noinline)) void v_g1_jac_madd(Fp256Engine& E,
                                                        uint32_t ox, uint32_t oy, uint32_t oz,
                                                        uint32_t ix, uint32_t iy, uint32_t iz,
                                                        uint32_t qx, uint32_t qy,
                                                        uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4, uint32_t t5) {
    (void)t5;
    // 1. t0 = Z1Z1 = iz^2; t1 = H = qx*Z1Z1 - ix
    E.load_a(iz); E.sm9_sqr_a_to_tlo(); E.store_t_lo(t0);
    DataCopy(E.B, E.T[0], FP_ELEMS); pipe_barrier(PIPE_ALL);
    E.load_a(qx); E.sm9_mul_ab_to_tlo(); E.sm9_sub_tlo_by_slot_to_a(ix); E.store_a(t1);
    // 2. t2 = r = 2*(qy*iz*Z1Z1 - iy)
    E.load_ab(iz, t0); E.sm9_mul_ab_to_tlo();
    DataCopy(E.A, E.T[0], FP_ELEMS); pipe_barrier(PIPE_ALL);
    E.load_b(qy); E.sm9_mul_ab_to_tlo();
    E.sm9_sub_tlo_by_slot_to_a(iy); E.sm9_dbl_a(); E.store_a(t2);
    // 3. t3 = HH = H^2; oz = (iz + H)^2 - Z1Z1 - HH (iz is dead after this!)
    E.load_a(t1); E.sm9_sqr_a_to_tlo(); E.store_t_lo(t3);
    E.load_ab(iz, t1); Add(E.A, E.A, E.B, (int32_t)FP_ELEMS); pipe_barrier(PIPE_V);
    E.sm9_reduce_a_mod_q(0);
    E.sm9_sqr_a_to_tlo(); E.sm9_sub_tlo_by_slot_to_a(t0); E.sm9_sub_a_by_slot(t3); E.store_a(oz);
    // 4. B = I = 4*HH; t3 = J = H*I; t4 = V = ix*I (ix is dead after this!)
    E.load_a(t3); E.sm9_mul_small_a(4);
    DataCopy(E.B, E.A, FP_ELEMS); pipe_barrier(PIPE_ALL);
    E.load_a(t1); E.sm9_mul_ab_to_tlo(); E.store_t_lo(t3);
    E.load_a(ix); E.sm9_mul_ab_to_tlo(); E.store_t_lo(t4);
    // 5. t0 = iy*J (iy is dead after this!)
    E.load_ab(iy, t3); E.sm9_mul_ab_to_tlo(); E.store_t_lo(t0);
    // 6. ox = r^2 - J - 2*V (A holds ox)
    E.load_a(t2); E.sm9_sqr_a_to_tlo(); E.sm9_sub_tlo_by_slot_to_a(t3); E.sm9_sub_dbl_a_by_slot(t4); E.store_a(ox);
    // 7. oy = r*(V - ox) - 2*t0
    DataCopy(E.B, E.A, FP_ELEMS); pipe_barrier(PIPE_ALL);
    E.load_a(t4); E.sm9_sub_ab_to_a();
    pipe_barrier(PIPE_ALL);
    E.load_b(t2); E.sm9_mul_ab_to_tlo();
    DataCopy(E.A, E.T[0], FP_ELEMS); pipe_barrier(PIPE_V);
    E.sm9_sub_dbl_a_by_slot(t0); E.store_a(oy);
}

__aicore__ __attribute__((noinline)) void v_g2_xyzz_madd(Fp256Engine& E,
                                                         uint32_t sx, uint32_t sy, uint32_t szz, uint32_t szzz,
                                                         uint32_t qx, uint32_t qy,
                                                         uint32_t nx, uint32_t ny, uint32_t nzz, uint32_t nzzz,
                                                         uint32_t w) {
    uint32_t t0=w+0, t1=w+2, t2=w+4, t3=w+6, t4=w+8, w2=w+10;
    v_fp2_mul(E, t0, qx, szz, w2);  v_fp2_mul(E, t1, qy, szzz, w2);
    v_fp2_sub(E, t0, t0, sx);       v_fp2_sub(E, t1, t1, sy);
    v_fp2_sqr(E, t2, t0, w2);       v_fp2_mul(E, t3, t0, t2, w2); v_fp2_mul(E, t4, sx, t2, w2);
    v_fp2_sqr(E, nx, t1, w2);       v_fp2_sub(E, nx, nx, t3); v_fp2_sub_dbl(E, nx, nx, t4);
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
__aicore__ inline void v_g2_aff_frob1(Fp256Engine& E, uint32_t dx, uint32_t dy, uint32_t qx, uint32_t qy) {
    v_fp2_conj(E, dx, qx); v_fp2_mul_const(E, dx, dx, SM9_INV_FROB_V1_L);
    v_fp2_conj(E, dy, qy); v_fp2_mul_const(E, dy, dy, SM9_INV_FROB_W3_L);
}
__aicore__ inline void v_g2_aff_frob2(Fp256Engine& E, uint32_t dx, uint32_t dy, uint32_t qx, uint32_t qy) {
    v_fp2_mul_const(E, dx, qx, SM9_INV_FROB_V1SQ_L);
    v_fp2_neg(E, dy, qy);
}

__aicore__ __attribute__((noinline)) void v_g2_jac_dbl(Fp256Engine& E,
                                                       uint32_t ox, uint32_t oy, uint32_t oz,
                                                       uint32_t ix, uint32_t iy, uint32_t iz, uint32_t w) {
    uint32_t t0=w+0, t1=w+2, t2=w+4, t3=w+6, t4=w+8, w2=w+10;
    v_fp2_sqr(E, t0, ix, w2); v_fp2_sqr(E, t1, iy, w2); v_fp2_sqr(E, t2, t1, w2);
    v_fp2_add(E, t3, ix, t1); v_fp2_sqr(E, t3, t3, w2); v_fp2_sub2(E, t3, t3, t0, t2); v_fp2_dbl(E, t3, t3);
    v_fp2_tpl(E, t0, t0); v_fp2_sqr(E, t4, t0, w2);
    v_fp2_mul(E, t1, iy, iz, w2); v_fp2_dbl(E, oz, t1);
    v_fp2_sub_dbl(E, ox, t4, t3);
    v_fp2_sub(E, t1, t3, ox); v_fp2_mul(E, t4, t0, t1, w2);
    v_fp2_mul_small(E, t2, t2, 8);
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
    v_fp2_add(E, t5, iz, t1); v_fp2_sqr(E, t5, t5, w2); v_fp2_sub2(E, oz, t5, t0, t3);
    v_fp2_mul_small(E, t4, t3, 4);
    v_fp2_mul(E, t3, t1, t4, w2); v_fp2_mul(E, t4, ix, t4, w2);
    v_fp2_sqr(E, t5, t2, w2); v_fp2_sub(E, t5, t5, t3); v_fp2_sub_dbl(E, ox, t5, t4);
    v_fp2_sub(E, t5, t4, ox); v_fp2_mul(E, t5, t2, t5, w2);
    v_fp2_mul(E, t0, iy, t3, w2); v_fp2_sub_dbl(E, oy, t5, t0);
}

// ============================================================================
// Vectorized Costello Miller Line Eval & Final Exp Helpers (Pairing V = 512!)
// ============================================================================
__aicore__ __attribute__((noinline)) void v_line_dbl(Fp256Engine& E,
                                                     uint32_t tx, uint32_t ty, uint32_t tz,
                                                     uint32_t l00, uint32_t l01, uint32_t l11,
                                                     uint32_t x3P, uint32_t neg_yP, uint32_t w) {
    uint32_t A=w+0, B=w+2, C=w+4, eE=w+6, F=w+8, G=w+10, H=w+12, t0=w+14, t1=w+16, w2=w+18;
    v_fp2_mul(E, t0, tx, ty, w2); v_fp2_half(E, A, t0);
    v_fp2_sqr(E, B, ty, w2);
    v_fp2_sqr(E, C, tz, w2);
    v_fp2_mul_3bprime(E, eE, C, w2);
    v_fp2_tpl(E, F, eE);
    v_fp2_add(E, t0, B, F); v_fp2_half(E, G, t0);
    v_fp2_add(E, t0, ty, tz); v_fp2_sqr(E, H, t0, w2); v_fp2_sub2(E, H, H, B, C);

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
    v_fp2_add(E, H, eE, F); v_fp2_sub_dbl(E, H, H, G);

    v_fp2_mul(E, tx, la, H, w2);
    v_fp2_sub(E, t0, G, H); v_fp2_mul(E, t1, th, t0, w2);
    v_fp2_mul(E, t0, ty, eE, w2); v_fp2_sub(E, ty, t1, t0);
    v_fp2_mul(E, tz, tz, eE, w2);
}

__aicore__ __attribute__((noinline)) void v_fp12_exp_t_cyc(Fp256Engine& E, uint32_t r, uint32_t a,
                                                           uint32_t ainv, uint32_t w,
                                                           LocalTensor<uint32_t>& m_z) {
    v_fp12_conj(E, ainv, a);
    v_fp12_copy(E, r, a);
    v_fp12_sqr_cyc(E, r, r, w);
    v_fp12_sqr_cyc(E, r, r, w);
    v_fp12_mul(E, r, r, ainv, w);
    // 38 consecutive cyclotomic squarings via Karabina (ONLY 12 Fp_muls/step + 150us tree-inv!)
    v_fp12_karabina_pow2k(E, r, 38, w, m_z);
    v_fp12_mul(E, r, r, a, w);
    // Remaining NAF bits 22..0: plain Granger-Scott sqr_cyc (beats Karabina on short runs <= 5!)
    v_fp12_sqr_cyc(E, r, r, w); // 22
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, ainv, w); // 21
    v_fp12_sqr_cyc(E, r, r, w); // 20
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, ainv, w); // 19
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, a, w); // 18,17,16
    for (int s = 0; s < 5; ++s) v_fp12_sqr_cyc(E, r, r, w);
    v_fp12_mul(E, r, r, ainv, w); // 15..11
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, a, w); // 10,9
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, ainv, w); // 8,7
    for (int s = 0; s < 4; ++s) v_fp12_sqr_cyc(E, r, r, w);
    v_fp12_mul(E, r, r, a, w); // 6..3
    v_fp12_sqr_cyc(E, r, r, w); v_fp12_sqr_cyc(E, r, r, w); v_fp12_mul(E, r, r, a, w); // 2,1
    v_fp12_sqr_cyc(E, r, r, w); // 0
}

// Batched Fp12 inversion across 512 lanes using 6-Level Tree Batch-Inv on Fp2 norm!
__aicore__ __attribute__((noinline)) void v_fp12_inv_batched(Fp256Engine& E, uint32_t d, uint32_t a,
                                                             uint32_t w, LocalTensor<uint32_t>& m_z) {
    uint32_t t0=w+0, t1=w+6, t2=w+12, fw=w+18;
    v_fp6_sqr(E, t0, a+0, fw);
    v_fp6_sqr(E, t1, a+6, fw);
    v_fp6_mul_v(E, t1, t1, fw);
    v_fp6_sub(E, t0, t0, t1);
    uint32_t A=fw+0, B=fw+2, C=fw+4, F=fw+6, s0=fw+8, s1=fw+10, w2=fw+12;
    v_fp2_sqr(E, s0, t0+0, w2); v_fp2_mul(E, s1, t0+2, t0+4, w2); v_fp2_mul_u(E, s1, s1, w2); v_fp2_sub(E, A, s0, s1);
    v_fp2_sqr(E, s0, t0+4, w2); v_fp2_mul_u(E, s0, s0, w2); v_fp2_mul(E, s1, t0+0, t0+2, w2); v_fp2_sub(E, B, s0, s1);
    v_fp2_sqr(E, s0, t0+2, w2); v_fp2_mul(E, s1, t0+0, t0+4, w2); v_fp2_sub(E, C, s0, s1);
    v_fp2_mul(E, s0, t0+4, B, w2); v_fp2_mul(E, s1, t0+2, C, w2); v_fp2_add(E, s0, s0, s1);
    v_fp2_mul(E, s1, t0+0, A, w2); v_fp2_add_mul_u(E, F, s1, s0);
    E.sm9_sqr(s0, F); E.sm9_sqr(s1, F+1); E.sm9_dbl(s1, s1); E.sm9_add(s0, s0, s1);
    sm9_vec_batch_inv(E, s0, s0, w2+0, w2+1, w2+2, m_z);
    E.sm9_mul(F, F, s0);
    E.sm9_mul(s1, F+1, s0);
    E.sm9_neg(F+1, s1);
    v_fp2_mul(E, t2+0, A, F, w2);
    v_fp2_mul(E, t2+2, B, F, w2);
    v_fp2_mul(E, t2+4, C, F, w2);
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

// Fast 2D-strided MTE2/MTE3 helpers for tile-local 16-entry tables (ZERO scalar loops!)
__aicore__ inline void sm9_g1_store_aff_slot(Fp256Engine& E, __gm__ G1Affs* aff16,
                                             uint32_t tab_idx, uint32_t sx, uint32_t sy) {
    __gm__ uint32_t* row = (__gm__ uint32_t*)(aff16 + (uint64_t)tab_idx * FP_V);
    E.extract_slot_to_strided_gm_vec(sx, row,      1u, true);
    E.extract_slot_to_strided_gm_vec(sy, row + 8u, 1u, true);
}
__aicore__ inline void sm9_g1_load_aff_slot(Fp256Engine& E, const __gm__ G1Affs* aff16,
                                            uint32_t tab_idx, uint32_t sx, uint32_t sy) {
    const __gm__ uint32_t* row = (const __gm__ uint32_t*)(aff16 + (uint64_t)tab_idx * FP_V);
    E.load_strided_gm_to_slot(sx, row,      1u);
    E.load_strided_gm_to_slot(sy, row + 8u, 1u);
}
__aicore__ inline void sm9_g1_save_jac(Fp256Engine& E, __gm__ G1Affs* aff16,
                                       uint32_t ZV, uint32_t ZP, uint32_t tab_idx, uint32_t zi,
                                       uint32_t sx, uint32_t sy, uint32_t sz) {
    sm9_g1_store_aff_slot(E, aff16, tab_idx, sx, sy);
    E.copy_slot(ZV + zi, sz);
    if (zi == 0u) E.copy_slot(ZP + 0, sz);
    else E.sm9_mul(ZP + zi, ZP + zi - 1u, sz);
}
__aicore__ inline void sm9_g2_load_row(Fp256Engine& E, const __gm__ G2Affs* aff16,
                                       uint32_t tab_idx, uint32_t sx, uint32_t sy) {
    const __gm__ uint32_t* row = (const __gm__ uint32_t*)(aff16 + (uint64_t)tab_idx * FP_V);
    E.load_strided_gm_to_slot(sx + 0u, row + 0u,  3u);
    E.load_strided_gm_to_slot(sx + 1u, row + 8u,  3u);
    E.load_strided_gm_to_slot(sy + 0u, row + 16u, 3u);
    E.load_strided_gm_to_slot(sy + 1u, row + 24u, 3u);
}
__aicore__ inline void sm9_g2_store_row(Fp256Engine& E, __gm__ G2Affs* aff16,
                                        uint32_t tab_idx, uint32_t sx, uint32_t sy) {
    __gm__ uint32_t* row = (__gm__ uint32_t*)(aff16 + (uint64_t)tab_idx * FP_V);
    E.extract_slot_to_strided_gm_vec(sx + 0u, row + 0u,  3u, true);
    E.extract_slot_to_strided_gm_vec(sx + 1u, row + 8u,  3u, true);
    E.extract_slot_to_strided_gm_vec(sy + 0u, row + 16u, 3u, true);
    E.extract_slot_to_strided_gm_vec(sy + 1u, row + 24u, 3u, true);
}
__aicore__ inline void sm9_fp12_load_row(Fp256Engine& E, const __gm__ Fp12s* tbl16,
                                         uint32_t tab_idx, uint32_t dst_slot) {
    const __gm__ uint32_t* row = (const __gm__ uint32_t*)(tbl16 + (uint64_t)tab_idx * FP_V);
    for (uint32_t c = 0; c < 12u; ++c) E.load_strided_gm_to_slot(dst_slot + c, row + c * 8u, 11u);
}
__aicore__ inline void sm9_fp12_store_row(Fp256Engine& E, __gm__ Fp12s* tbl16,
                                          uint32_t tab_idx, uint32_t src_slot) {
    __gm__ uint32_t* row = (__gm__ uint32_t*)(tbl16 + (uint64_t)tab_idx * FP_V);
    for (uint32_t c = 0; c < 12u; ++c) E.extract_slot_to_strided_gm_vec(src_slot + c, row + c * 8u, 11u, true);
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
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)16 * FP_ELEMS); // 160 KB L2 scratch
    __gm__ int32_t* digs = (__gm__ int32_t*)(scr + 0ULL); // 32 KB (16*512)

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 16);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_init = masks[FP_V], m_neg = masks[2 * FP_V], m_neg_y = masks[3 * FP_V];

    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    const __gm__ G1Affs* tbl = (const __gm__ G1Affs*)tbl_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 16u);

    constexpr uint32_t SX=0, SY=1, SZZ=2, SZZZ=3, QX=4, QY=5, SONE=6, NX=7, NY=8, NZZ=9, NZZZ=10, T0=11, T1=12, T2=13, T3=14, T4=15;
    E.set_const(SONE, SM9_R260_L);

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        GlobalTensor<uint32_t> gKtile; gKtile.SetGlobalBuffer((__gm__ uint32_t*)&gk[base], FP_V * 8u);
        DataCopy(t32, gKtile, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
        uint8_t acc_inf[FP_V];
        uint32_t any_neg_y = 0u;
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl, kp;
            for (int w = 0; w < 8; ++w) kl.v[w] = t32.GetValue(l * 8u + (uint32_t)w);
            bool ny = sm9_fold_half_n(kp, kl);
            any_neg_y |= ny ? 1u : 0u;
            m_neg_y.SetValue(l, ny ? 0xFFFFFFFFu : 0u);
            int32_t d[16]; sm9_decomp_w16_256(d, kp);
            for (uint32_t w = 0; w < 16u; ++w) digs[w * FP_V + l] = d[w];
            acc_inf[l] = 1u;
        }
        uint32_t sx = SX, sy = SY, szz = SZZ, szzz = SZZZ;
        uint32_t nx = NX, ny = NY, nzz = NZZ, nzzz = NZZZ;
        bool all_inf = true, all_started = false;
        for (uint32_t win = 0; win < 16u; ++win) {
            uint32_t any_nz = 0u, any_z = 0u, any_init = 0u, any_neg = 0u, rem_inf = 0u;
            GlobalTensor<uint32_t> gWin;
            gWin.SetGlobalBuffer((__gm__ uint32_t*)(tbl + (uint64_t)win * SM9_G1_WIN_ENTRIES),
                                 (uint64_t)SM9_G1_WIN_ENTRIES * 16u);
            const __gm__ int32_t* wdig = digs + win * FP_V;
            if (all_started) {
                for (uint32_t l = 0; l < FP_V; ++l) {
                    int32_t d = wdig[l];
                    uint32_t nz = (d != 0) ? 1u : 0u;
                    any_nz |= nz;
                    uint32_t is_neg = (d < 0) ? 1u : 0u;
                    any_neg |= is_neg;
                    uint32_t idx = (d == 0) ? 0u : (uint32_t)((d > 0 ? d : -d) - 1);
                    DataCopy(t32[l * 16u], gWin[(uint64_t)idx * 16u], 16u);
                    m_neg.SetValue(l, is_neg ? 0xFFFFFFFFu : 0u);
                    if (!nz) {
                        if (!any_z) { for (uint32_t k = 0; k < l; ++k) m_nz.SetValue(k, 0xFFFFFFFFu); any_z = 1u; }
                        m_nz.SetValue(l, 0u);
                    } else if (any_z) {
                        m_nz.SetValue(l, 0xFFFFFFFFu);
                    }
                }
            } else {
                for (uint32_t l = 0; l < FP_V; ++l) {
                    int32_t d = wdig[l];
                    uint32_t nz = (d != 0) ? 1u : 0u;
                    any_nz |= nz;
                    uint32_t is_neg = (d < 0) ? 1u : 0u;
                    any_neg |= is_neg;
                    uint32_t idx = (d == 0) ? 0u : (uint32_t)((d > 0 ? d : -d) - 1);
                    DataCopy(t32[l * 16u], gWin[(uint64_t)idx * 16u], 16u);
                    m_neg.SetValue(l, is_neg ? 0xFFFFFFFFu : 0u);
                    if (!nz) {
                        if (!any_z) { for (uint32_t k = 0; k < l; ++k) m_nz.SetValue(k, 0xFFFFFFFFu); any_z = 1u; }
                        m_nz.SetValue(l, 0u);
                    } else if (any_z) {
                        m_nz.SetValue(l, 0xFFFFFFFFu);
                    }
                    uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                    if (is_init) {
                        if (!any_init) { for (uint32_t k = 0; k < l; ++k) m_init.SetValue(k, 0u); any_init = 1u; }
                        m_init.SetValue(l, 0xFFFFFFFFu);
                    } else if (any_init) {
                        m_init.SetValue(l, 0u);
                    }
                    if (nz) acc_inf[l] = 0u;
                    rem_inf |= acc_inf[l];
                }
                if (rem_inf == 0u) all_started = true;
            }
            pipe_barrier(PIPE_ALL);
            if (!any_nz) continue;
            if (all_inf) {
                E.unpack_aos_pair_in_t_to_slots_neg(sx, sy, m_neg, any_neg != 0u, true);
                E.copy_slot(szz, SONE); E.copy_slot(szzz, SONE);
                all_inf = false; continue;
            }
            E.unpack_aos_pair_in_t_to_slots_neg(QX, QY, m_neg, any_neg != 0u, true);
            v_g1_xyzz_madd(E, sx, sy, szz, szzz, QX, QY, nx, ny, nzz, nzzz, T0, T1, T2, T3, T4);
            if (any_init) {
                E.vec_select_m(nx, QX, nx, m_init); E.vec_select_m(ny, QY, ny, m_init);
                E.vec_select_m(nzz, SONE, nzz, m_init); E.vec_select_m(nzzz, SONE, nzzz, m_init);
            }
            if (any_z) {
                E.vec_select_m(sx, nx, sx, m_nz); E.vec_select_m(sy, ny, sy, m_nz);
                E.vec_select_m(szz, nzz, szz, m_nz); E.vec_select_m(szzz, nzzz, szzz, m_nz);
            } else {
                uint32_t tx=sx; sx=nx; nx=tx; tx=sy; sy=ny; ny=tx;
                tx=szz; szz=nzz; nzz=tx; tx=szzz; szzz=nzzz; nzzz=tx;
            }
        }
        // Finalize XYZZ -> Normal Affine via 6-level Tree Batch-Inv + Demont-Before-Split + Direct 2D Strided MTE3!
        E.sm9_mul(T0, szz, szzz);
        uint32_t any_z_inv = sm9_vec_batch_inv(E, T0, T0, T1, T2, T3, m_nz);
        v_m260_to_norm(E, T0);
        E.sm9_mul(T1, T0, szzz); E.sm9_mul(T2, T0, szz);
        E.sm9_mul(nx, sx, T1);   E.sm9_mul(ny, sy, T2);
        if (any_neg_y) E.neg_slot_masked(ny, m_neg_y, true);
        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 16u;
        E.extract_slot_to_strided_gm_vec(nx, dst_tile,      1u, true);
        E.extract_slot_to_strided_gm_vec(ny, dst_tile + 8u, 1u, true);

        uint32_t any_inf = 0u;
        for (uint32_t l = 0; l < FP_V; ++l) any_inf |= acc_inf[l];
        if (any_z_inv || any_inf) {
            GlobalTensor<uint32_t> gTile; gTile.SetGlobalBuffer(dst_tile, FP_V * 16u);
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
            G1Affs b0_260, b0_m; gm_load_g1(b0_260, &tbl[0]);
            s_m260_to_norm(b0_m.x, b0_260.x); s_m260_to_norm(b0_m.y, b0_260.y);
            s_fp_to_m256(b0_m.x, b0_m.x); s_fp_to_m256(b0_m.y, b0_m.y);
            __gm__ G1Affs* out_raw = (__gm__ G1Affs*)out_gm;
            for (uint32_t l = 0; l < FP_V; ++l) {
                if (!acc_inf[l] && (!any_z_inv || m_nz.GetValue(l) == 0u)) continue;
                U256s kl; gm_load_u256(kl, &gk[base + l]);
                G1JacS j; s_g1_pmul_glv_jac(j, b0_m, kl);
                G1Affs am, an; s_g1_to_aff(am, j);
                s_fp_from_m256(an.x, am.x); s_fp_from_m256(an.y, am.y);
                gm_store_g1(&out_raw[base + l], an);
            }
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
        }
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
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)48 * FP_ELEMS); // 880 KB L2 scratch
    __gm__ uint8_t* widx  = scr + 0ULL;                      // 65 * 512 = 33,280 B
    __gm__ G1Affs*  aff16 = (__gm__ G1Affs*)(scr + 36864ULL); // 16 * 512 * 64B = 524,288 B -> ends 561 KB < 880 KB!

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 48);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_init = masks[FP_V], m_neg1 = masks[2 * FP_V], m_neg2 = masks[3 * FP_V];

    const __gm__ G1Affs* gP = (const __gm__ G1Affs*)P_gm;
    const __gm__ U256s* gk  = (const __gm__ U256s*)k_gm;
    GlobalTensor<uint32_t> gOut; gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 16u);

    constexpr uint32_t ZP=0, ZV=13, AX=26, AY=27, AZ=28, NX=29, NY=30, NZ=31;
    constexpr uint32_t Q1X=32, Q1Y=33, Q2X=34, Q2Y=35, SONE=36, T0=37, T1=38, T2=39, T3=40, T4=41, T5=42;
    constexpr uint32_t JX=43, JY=44, JZ=45;
    E.set_const(SONE, SM9_R260_L);

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    GlobalTensor<uint32_t> gAff16; gAff16.SetGlobalBuffer((__gm__ uint32_t*)aff16, 16ULL * FP_V * 16u);
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        GlobalTensor<uint32_t> gKtile; gKtile.SetGlobalBuffer((__gm__ uint32_t*)&gk[base], FP_V * 8u);
        DataCopy(t32, gKtile, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
        uint32_t any_neg1 = 0u, any_neg2 = 0u;
        for (uint32_t l0 = 0; l0 < FP_V; l0 += 64u) {
            uint8_t loc[65][64];
            for (uint32_t j = 0; j < 64u; ++j) {
                uint32_t l = l0 + j;
                U256s kl;
                for (int w = 0; w < 8; ++w) kl.v[w] = t32.GetValue(l * 8u + (uint32_t)w);
                uint64_t d1[3], d2[3]; bool neg1, neg2;
                glv_decompose_g1_s(d1, neg1, d2, neg2, kl);
                any_neg1 |= neg1 ? 1u : 0u;
                any_neg2 |= neg2 ? 1u : 0u;
                m_neg1.SetValue(l, neg1 ? 0xFFFFFFFFu : 0u);
                m_neg2.SetValue(l, neg2 ? 0xFFFFFFFFu : 0u);
                for (int w = 0; w < 65; ++w) {
                    int b = w * 2;
                    uint8_t c1 = (uint8_t)((d1[b >> 6] >> (b & 63)) & 3ULL);
                    uint8_t c2 = (uint8_t)((d2[b >> 6] >> (b & 63)) & 3ULL);
                    loc[w][j] = (uint8_t)(c1 | (c2 << 2));
                }
            }
            for (int w = 0; w < 65; ++w) {
                __gm__ uint8_t* dw = widx + (uint32_t)w * FP_V + l0;
                for (uint32_t j = 0; j < 64u; ++j) dw[j] = loc[w][j];
            }
        }
        pipe_barrier(PIPE_ALL);
        // Load gP[base..base+511] via 1-op MTE2 + Gather unpack (ZERO scalar gm_load_g1!)
        GlobalTensor<uint32_t> gPtile; gPtile.SetGlobalBuffer((__gm__ uint32_t*)&gP[base], FP_V * 16u);
        DataCopy(t32, gPtile, FP_V * 16u);
        pipe_barrier(PIPE_ALL);
        E.unpack_aos_pair_in_t_to_slots_neg(Q1X, Q1Y, m_neg1, false, true);
        v_norm_to_m260(E, Q1X); v_norm_to_m260(E, Q1Y);
        E.sm9_mul_const(Q2X, Q1X, SM9_FROB_V2_L);
        E.copy_slot(Q2Y, Q1Y);
        if (any_neg1) E.neg_slot_masked(Q1Y, m_neg1, true);
        if (any_neg2) E.neg_slot_masked(Q2Y, m_neg2, true);

        sm9_g1_store_aff_slot(E, aff16, 1, Q1X, Q1Y);
        sm9_g1_store_aff_slot(E, aff16, 4, Q2X, Q2Y);

        const uint8_t slots[13] = {2,3,5,6,7,8,9,10,11,12,13,14,15};
        v_g1_jac_dbl(E, AX, AY, AZ, Q1X, Q1Y, SONE, T0, T1, T2, T3, T4); sm9_g1_save_jac(E, aff16, ZV, ZP, 2, 0, AX, AY, AZ);
        v_g1_jac_madd(E, NX, NY, NZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 3, 1, NX, NY, NZ);
        v_g1_jac_madd(E, JX, JY, JZ, AX, AY, AZ, Q2X, Q2Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 6, 3, JX, JY, JZ);
        v_g1_jac_madd(E, JX, JY, JZ, NX, NY, NZ, Q2X, Q2Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 7, 4, JX, JY, JZ);
        v_g1_jac_madd(E, AX, AY, AZ, Q1X, Q1Y, SONE, Q2X, Q2Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 5, 2, AX, AY, AZ);
        v_g1_jac_dbl(E, NX, NY, NZ, AX, AY, AZ, T0, T1, T2, T3, T4); sm9_g1_save_jac(E, aff16, ZV, ZP, 10, 7, NX, NY, NZ);
        v_g1_jac_madd(E, JX, JY, JZ, NX, NY, NZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 11, 8, JX, JY, JZ);
        v_g1_jac_dbl(E, AX, AY, AZ, Q2X, Q2Y, SONE, T0, T1, T2, T3, T4); sm9_g1_save_jac(E, aff16, ZV, ZP, 8, 5, AX, AY, AZ);
        v_g1_jac_madd(E, JX, JY, JZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 9, 6, JX, JY, JZ);
        v_g1_jac_madd(E, AX, AY, AZ, AX, AY, AZ, Q2X, Q2Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 12, 9, AX, AY, AZ);
        v_g1_jac_madd(E, AX, AY, AZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 13, 10, AX, AY, AZ);
        v_g1_jac_madd(E, AX, AY, AZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 14, 11, AX, AY, AZ);
        v_g1_jac_madd(E, AX, AY, AZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5); sm9_g1_save_jac(E, aff16, ZV, ZP, 15, 12, AX, AY, AZ);

        E.copy_slot(ZP + 0, ZV + 0);
        for (uint32_t m = 1; m < 13u; ++m) E.sm9_mul(ZP + m, ZP + m - 1u, ZV + m);

        uint32_t any_z_tbl = sm9_vec_batch_inv(E, T0, ZP + 12, T1, T2, T3, m_nz);
        uint8_t z_tbl[FP_V];
        if (any_z_tbl) {
            for (uint32_t l = 0; l < FP_V; ++l) z_tbl[l] = (m_nz.GetValue(l) != 0u) ? 1u : 0u;
        }
        for (int m = 12; m >= 0; --m) {
            if (m > 0) { E.sm9_mul(T1, ZP + (uint32_t)(m - 1), T0); E.sm9_mul(T0, T0, ZV + (uint32_t)m); }
            else E.copy_slot(T1, T0);
            E.sm9_sqr(T2, T1); E.sm9_mul(T3, T2, T1);
            sm9_g1_load_aff_slot(E, aff16, slots[m], T4, T5);
            E.sm9_mul(T4, T4, T2); E.sm9_mul(T5, T5, T3);
            sm9_g1_store_aff_slot(E, aff16, slots[m], T4, T5);
        }

        // Shamir 2-bit Joint Fixed-Window Loop: 65 windows with Async MTE2 Gather + !all_started!
        uint8_t acc_inf[FP_V];
        for (uint32_t l = 0; l < FP_V; ++l) acc_inf[l] = 1u;
        bool all_inf = true, all_started = false;
        for (int win = 64; win >= 0; --win) {
            if (!all_inf) {
                v_g1_jac_dbl(E, AX, AY, AZ, AX, AY, AZ, T0, T1, T2, T3, T4);
                v_g1_jac_dbl(E, AX, AY, AZ, AX, AY, AZ, T0, T1, T2, T3, T4);
            }
            uint32_t any_nz = 0u, any_z = 0u, any_init = 0u, rem_inf = 0u;
            uint32_t woff = (uint32_t)win * FP_V;
            for (uint32_t l = 0; l < FP_V; ++l) {
                uint8_t idx = widx[woff + l];
                uint32_t nz = (idx != 0u) ? 1u : 0u;
                any_nz |= nz; any_z |= (nz ^ 1u);
                DataCopy(t32[l * 16u], gAff16[((uint64_t)(nz ? idx : 1u) * FP_V + l) * 16u], 16u);
                m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);
                if (!all_started) {
                    uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                    any_init |= is_init;
                    m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u);
                    if (nz) acc_inf[l] = 0u;
                    rem_inf |= acc_inf[l];
                }
            }
            if (!all_started && rem_inf == 0u) all_started = true;
            pipe_barrier(PIPE_ALL);
            if (!any_nz) continue;
            E.unpack_aos_pair_in_t_to_slots_neg(Q1X, Q1Y, m_neg1, false, true);
            if (all_inf) {
                E.copy_slot(AX, Q1X); E.copy_slot(AY, Q1Y); E.copy_slot(AZ, SONE);
                all_inf = false; continue;
            }
            v_g1_jac_madd(E, NX, NY, NZ, AX, AY, AZ, Q1X, Q1Y, T0, T1, T2, T3, T4, T5);
            if (any_init) {
                E.vec_select_m(NX, Q1X, NX, m_init);
                E.vec_select_m(NY, Q1Y, NY, m_init);
                E.vec_select_m(NZ, SONE, NZ, m_init);
            }
            if (any_z) {
                E.vec_select_m(AX, NX, AX, m_nz);
                E.vec_select_m(AY, NY, AY, m_nz);
                E.vec_select_m(AZ, NZ, AZ, m_nz);
            } else {
                E.copy_slot(AX, NX); E.copy_slot(AY, NY); E.copy_slot(AZ, NZ);
            }
        }
        uint32_t any_z_fin = sm9_vec_batch_inv(E, T0, AZ, T1, T2, T3, m_nz);
        E.sm9_sqr(T1, T0); v_m260_to_norm(E, T1);
        E.sm9_mul(T2, T1, T0);
        E.sm9_mul(NX, AX, T1); E.sm9_mul(NY, AY, T2);
        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 16u;
        E.extract_slot_to_strided_gm_vec(NX, dst_tile,      1u, true);
        E.extract_slot_to_strided_gm_vec(NY, dst_tile + 8u, 1u, true);

        uint32_t any_inf = 0u;
        for (uint32_t l = 0; l < FP_V; ++l) any_inf |= acc_inf[l];
        if (any_z_fin || any_z_tbl || any_inf) {
            GlobalTensor<uint32_t> gTile; gTile.SetGlobalBuffer(dst_tile, FP_V * 16u);
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
            __gm__ G1Affs* out_raw = (__gm__ G1Affs*)out_gm;
            for (uint32_t l = 0; l < FP_V; ++l) {
                bool bad = acc_inf[l] || (any_z_tbl && z_tbl[l]) || (any_z_fin && m_nz.GetValue(l) != 0u);
                if (!bad) continue;
                G1Affs pn, pm; gm_load_g1(pn, &gP[base + l]);
                s_fp_to_m256(pm.x, pn.x); s_fp_to_m256(pm.y, pn.y);
                U256s kl; gm_load_u256(kl, &gk[base + l]);
                G1JacS j; s_g1_pmul_glv_jac(j, pm, kl);
                G1Affs am, an; s_g1_to_aff(am, j);
                s_fp_from_m256(an.x, am.x); s_fp_from_m256(an.y, am.y);
                gm_store_g1(&out_raw[base + l], an);
            }
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
        }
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
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)32 * FP_ELEMS); // 80 KB scratch
    __gm__ int32_t* digs = (__gm__ int32_t*)(scr + 0ULL); // 16 * 512 int32 = 32 KB

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 32);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_init = masks[FP_V], m_neg = masks[2 * FP_V];

    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    const __gm__ G2Affs* tbl = (const __gm__ G2Affs*)tbl_gm;

    constexpr uint32_t SX=0, SY=2, SZZ=4, SZZZ=6, QX=8, QY=10, NX=12, NY=14, NZZ=16, NZZZ=18, W=20;

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        GlobalTensor<uint32_t> gKtile; gKtile.SetGlobalBuffer((__gm__ uint32_t*)&gk[base], FP_V * 8u);
        DataCopy(t32, gKtile, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
        uint8_t acc_inf[FP_V];
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl;
            for (int w = 0; w < 8; ++w) kl.v[w] = t32.GetValue(l * 8u + (uint32_t)w);
            uint64_t ka[4]; bool kn[4];
            gls_decompose_4d_cvp_s(ka, kn, kl);
            for (int j = 0; j < 4; ++j) {
                int32_t d4[4]; sm9_decomp_w16_u64(d4, ka[j], kn[j]);
                for (int w = 0; w < 4; ++w) digs[(uint32_t)(j * 4 + w) * FP_V + l] = d4[w];
            }
            acc_inf[l] = 1u;
        }
        uint32_t sx = SX, sy = SY, szz = SZZ, szzz = SZZZ;
        uint32_t nx = NX, ny = NY, nzz = NZZ, nzzz = NZZZ;
        bool all_inf = true, all_started = false;
        for (int j = 3; j >= 0; --j) {
            if (!all_inf) v_g2_xyzz_frob1(E, sx, sy, szz, szzz);
            for (uint32_t win = 0; win < 4u; ++win) {
                uint32_t any_nz = 0u, any_z = 0u, any_init = 0u, any_neg = 0u, rem_inf = 0u;
                GlobalTensor<uint32_t> gWin;
                gWin.SetGlobalBuffer((__gm__ uint32_t*)(tbl + (uint64_t)win * SM9_GLS_W0_LEN),
                                     (uint64_t)SM9_GLS_W0_LEN * 32u);
                uint32_t woff = (uint32_t)(j * 4 + (int)win) * FP_V;
                for (uint32_t l = 0; l < FP_V; ++l) {
                    int32_t d = digs[woff + l];
                    uint32_t nz = (d != 0) ? 1u : 0u;
                    any_nz |= nz;
                    uint32_t is_neg = (d < 0) ? 1u : 0u;
                    any_neg |= is_neg;
                    uint32_t idx = (d == 0) ? 0u : (uint32_t)((d > 0 ? d : -d) - 1);
                    DataCopy(t32[l * 32u], gWin[(uint64_t)idx * 32u], 32u);
                    m_neg.SetValue(l, is_neg ? 0xFFFFFFFFu : 0u);
                    if (!nz) {
                        if (!any_z) { for (uint32_t k = 0; k < l; ++k) m_nz.SetValue(k, 0xFFFFFFFFu); any_z = 1u; }
                        m_nz.SetValue(l, 0u);
                    } else if (any_z) {
                        m_nz.SetValue(l, 0xFFFFFFFFu);
                    }
                    if (!all_started) {
                        uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                        if (is_init) {
                            if (!any_init) { for (uint32_t k = 0; k < l; ++k) m_init.SetValue(k, 0u); any_init = 1u; }
                            m_init.SetValue(l, 0xFFFFFFFFu);
                        } else if (any_init) {
                            m_init.SetValue(l, 0u);
                        }
                        if (nz) acc_inf[l] = 0u;
                        rem_inf |= acc_inf[l];
                    }
                }
                if (!all_started && rem_inf == 0u) all_started = true;
                pipe_barrier(PIPE_ALL);
                if (!any_nz) continue;
                E.unpack_aos_g2_in_t_to_slots_neg(QX, QX+1, QY, QY+1, m_neg, any_neg != 0u);
                if (all_inf) {
                    v_fp2_copy(E, sx, QX); v_fp2_copy(E, sy, QY);
                    v_fp2_one(E, szz); v_fp2_one(E, szzz);
                    all_inf = false; continue;
                }
                v_g2_xyzz_madd(E, sx, sy, szz, szzz, QX, QY, nx, ny, nzz, nzzz, W);
                if (any_init) {
                    v_fp2_one(E, W);
                    v_fp2_select_m(E, nx, QX, nx, m_init);
                    v_fp2_select_m(E, ny, QY, ny, m_init);
                    v_fp2_select_m(E, nzz, W, nzz, m_init);
                    v_fp2_select_m(E, nzzz, W, nzzz, m_init);
                }
                if (any_z) {
                    v_fp2_select_m(E, sx, nx, sx, m_nz);
                    v_fp2_select_m(E, sy, ny, sy, m_nz);
                    v_fp2_select_m(E, szz, nzz, szz, m_nz);
                    v_fp2_select_m(E, szzz, nzzz, szzz, m_nz);
                } else {
                    uint32_t tx=sx; sx=nx; nx=tx; tx=sy; sy=ny; ny=tx;
                    tx=szz; szz=nzz; nzz=tx; tx=szzz; szzz=nzzz; nzzz=tx;
                }
            }
        }
        // Finalize G2 XYZZ -> Normal Affine via 6-level Tree Batch-Inv + Demont-Before-Split + Direct 2D Strided MTE3!
        v_fp2_mul(E, W+0, szz, szzz, W+6);
        E.sm9_sqr(W+2, W+0); E.sm9_sqr(W+3, W+1); E.sm9_dbl(W+3, W+3); E.sm9_add(W+2, W+2, W+3);
        uint32_t any_z_inv = sm9_vec_batch_inv(E, W+2, W+2, W+6, W+7, W+8, m_nz);
        v_m260_to_norm(E, W+2);
        E.sm9_mul(W+4, W+0, W+2); E.sm9_mul(W+3, W+1, W+2); E.sm9_neg(W+5, W+3);
        v_fp2_mul(E, QX, W+4, szzz, W+6);
        v_fp2_mul(E, QY, W+4, szz,  W+6);
        v_fp2_mul(E, nx, sx, QX, W+6);
        v_fp2_mul(E, ny, sy, QY, W+6);

        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 32u;
        E.extract_slot_to_strided_gm_vec(nx+0, dst_tile + 0u,  3u, true);
        E.extract_slot_to_strided_gm_vec(nx+1, dst_tile + 8u,  3u, true);
        E.extract_slot_to_strided_gm_vec(ny+0, dst_tile + 16u, 3u, true);
        E.extract_slot_to_strided_gm_vec(ny+1, dst_tile + 24u, 3u, true);

        uint32_t any_inf = 0u;
        for (uint32_t l = 0; l < FP_V; ++l) any_inf |= acc_inf[l];
        if (any_z_inv || any_inf) {
            GlobalTensor<uint32_t> gTile; gTile.SetGlobalBuffer(dst_tile, FP_V * 32u);
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
            G2Affs b0_260, b0_m; gm_load_g2(b0_260, &tbl[0]);
            s_m260_to_norm(b0_m.x.c0, b0_260.x.c0); s_m260_to_norm(b0_m.x.c1, b0_260.x.c1);
            s_m260_to_norm(b0_m.y.c0, b0_260.y.c0); s_m260_to_norm(b0_m.y.c1, b0_260.y.c1);
            s_fp_to_m256(b0_m.x.c0, b0_m.x.c0); s_fp_to_m256(b0_m.x.c1, b0_m.x.c1);
            s_fp_to_m256(b0_m.y.c0, b0_m.y.c0); s_fp_to_m256(b0_m.y.c1, b0_m.y.c1);
            __gm__ G2Affs* out_raw = (__gm__ G2Affs*)out_gm;
            for (uint32_t l = 0; l < FP_V; ++l) {
                if (!acc_inf[l] && (!any_z_inv || m_nz.GetValue(l) == 0u)) continue;
                U256s kl; gm_load_u256(kl, &gk[base + l]);
                G2JacS j; s_g2_pmul_gls_jac(j, b0_m, kl);
                G2Affs am, outn; s_g2_to_aff(am, j);
                s_fp_from_m256(outn.x.c0, am.x.c0); s_fp_from_m256(outn.x.c1, am.x.c1);
                s_fp_from_m256(outn.y.c0, am.y.c0); s_fp_from_m256(outn.y.c1, am.y.c1);
                gm_store_g2(&out_raw[base + l], outn);
            }
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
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
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)70 * FP_ELEMS); // 1.12 MB L2 scratch (total 183.75 MiB < 192 MiB L2!)
    __gm__ uint8_t* widx  = scr + 0ULL;                       // 64 * 512 = 32 KB
    __gm__ G2Affs*  aff16 = (__gm__ G2Affs*)(scr + 32768ULL); // 16 * 512 * 128B = 1,048,576 B -> ends 1.055 MB < 1.12 MB!

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 70);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_init = masks[FP_V], m_k2 = masks[2 * FP_V], m_k3 = masks[3 * FP_V];

    const __gm__ G2Affs* gQ = (const __gm__ G2Affs*)Q_gm;
    const __gm__ U256s* gk  = (const __gm__ U256s*)k_gm;

    constexpr uint32_t NP=0, NV=11, ZV=22, AX=44, AY=46, AZ=48, NX=50, NY=52, NZ=54, W=56;
    constexpr uint32_t QX=0, QY=2, SONE=4;

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    GlobalTensor<uint32_t> gAff16; gAff16.SetGlobalBuffer((__gm__ uint32_t*)aff16, 16ULL * FP_V * 32u);
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        GlobalTensor<uint32_t> gKtile; gKtile.SetGlobalBuffer((__gm__ uint32_t*)&gk[base], FP_V * 8u);
        DataCopy(t32, gKtile, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
        // 1. Decompose 512 scalars via 4D-GLS CVP (64-lane cache-blocked writes!) & vectorized Q0..Q3 into aff16!
        uint32_t any_kn[4] = {0u, 0u, 0u, 0u};
        for (uint32_t l0 = 0; l0 < FP_V; l0 += 64u) {
            uint8_t loc[64][64];
            for (uint32_t j = 0; j < 64u; ++j) {
                uint32_t l = l0 + j;
                U256s kl;
                for (int w = 0; w < 8; ++w) kl.v[w] = t32.GetValue(l * 8u + (uint32_t)w);
                uint64_t ka[4]; bool kn[4];
                gls_decompose_4d_cvp_s(ka, kn, kl);
                for (int b = 0; b < 64; ++b) {
                    loc[b][j] = (uint8_t)(((ka[0] >> b) & 1ULL) | (((ka[1] >> b) & 1ULL) << 1) |
                                          (((ka[2] >> b) & 1ULL) << 2) | (((ka[3] >> b) & 1ULL) << 3));
                }
                for (int k = 0; k < 4; ++k) {
                    any_kn[k] |= kn[k] ? 1u : 0u;
                    masks.SetValue((uint32_t)k * FP_V + l, kn[k] ? 0xFFFFFFFFu : 0u);
                }
            }
            for (int b = 0; b < 64; ++b) {
                __gm__ uint8_t* dw = widx + (uint32_t)b * FP_V + l0;
                for (uint32_t j = 0; j < 64u; ++j) dw[j] = loc[b][j];
            }
        }
        pipe_barrier(PIPE_ALL);
        // Load gQ[base..base+511] via 1-op 64KB MTE2 + Gather unpack -> Mont-2^260!
        GlobalTensor<uint32_t> gQtile; gQtile.SetGlobalBuffer((__gm__ uint32_t*)&gQ[base], FP_V * 32u);
        DataCopy(t32, gQtile, FP_V * 32u);
        pipe_barrier(PIPE_ALL);
        E.unpack_aos_g2_in_t_to_slots_neg(AX, AX+1, AY, AY+1, m_nz, false);
        v_norm_to_m260(E, AX+0); v_norm_to_m260(E, AX+1);
        v_norm_to_m260(E, AY+0); v_norm_to_m260(E, AY+1);

        // Q1 = frob1(Q0_raw) -> aff16[2]
        v_g2_aff_frob1(E, NX, NY, AX, AY);
        if (any_kn[1]) { E.neg_slot_masked(NY+0, m_init, true); E.neg_slot_masked(NY+1, m_init, true); }
        sm9_g2_store_row(E, aff16, 2, NX, NY);
        // Q2 = frob2(Q0_raw), Q3 = frob1(Q2_raw) -> aff16[4], aff16[8]
        v_g2_aff_frob2(E, NX, NY, AX, AY);
        v_g2_aff_frob1(E, W+0, W+2, NX, NY);
        if (any_kn[2]) { E.neg_slot_masked(NY+0, m_k2, true); E.neg_slot_masked(NY+1, m_k2, true); }
        sm9_g2_store_row(E, aff16, 4, NX, NY);
        if (any_kn[3]) { E.neg_slot_masked(W+2, m_k3, true); E.neg_slot_masked(W+3, m_k3, true); }
        sm9_g2_store_row(E, aff16, 8, W+0, W+2);
        // Q0 (signed by kn[0]) -> aff16[1]
        if (any_kn[0]) { E.neg_slot_masked(AY+0, m_nz, true); E.neg_slot_masked(AY+1, m_nz, true); }
        sm9_g2_store_row(E, aff16, 1, AX, AY);

        // 2. Build 11 subset-sum Jacobian points {3,5,6,7,9,10,11,12,13,14,15} using 2D strided MTE2/MTE3 + Tree-Inv!
        const uint8_t sub_dst[11] = {3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
        const uint8_t sub_p[11]   = {1, 1, 2, 3, 1,  2,  3,  4,  5,  6,  7};
        const uint8_t sub_q[11]   = {2, 4, 4, 4, 8,  8,  8,  8,  8,  8,  8};
        const int8_t  base_zi[11] = {-1,-1,-1, 0,-1, -1,  0, -1,  1,  2,  3};
        for (uint32_t m = 0; m < 11u; ++m) {
            sm9_g2_load_row(E, aff16, sub_p[m], AX, AY);
            if (base_zi[m] < 0) v_fp2_one(E, AZ);
            else v_fp2_copy(E, AZ, ZV + (uint32_t)base_zi[m] * 2u);
            sm9_g2_load_row(E, aff16, sub_q[m], NX, NY);
            v_g2_jac_madd(E, AX, AY, AZ, AX, AY, AZ, NX, NY, W);
            sm9_g2_store_row(E, aff16, sub_dst[m], AX, AY);
            v_fp2_copy(E, ZV + m * 2u, AZ);
            E.sm9_sqr(W+0, AZ); E.sm9_sqr(W+1, AZ+1); E.sm9_dbl(W+1, W+1); E.sm9_add(NV + m, W+0, W+1);
            if (m == 0u) E.copy_slot(NP + 0, NV + 0);
            else E.sm9_mul(NP + m, NP + m - 1u, NV + m);
        }
        uint32_t any_z_tbl = sm9_vec_batch_inv(E, W+0, NP + 10, W+1, W+2, W+3, m_nz);
        uint8_t z_tbl[FP_V];
        if (any_z_tbl) {
            for (uint32_t l = 0; l < FP_V; ++l) z_tbl[l] = (m_nz.GetValue(l) != 0u) ? 1u : 0u;
        }
        for (int m = 10; m >= 0; --m) {
            if (m > 0) { E.sm9_mul(W+1, NP + (uint32_t)(m - 1), W+0); E.sm9_mul(W+0, W+0, NV + (uint32_t)m); }
            else E.copy_slot(W+1, W+0);
            uint32_t zm = ZV + (uint32_t)m * 2u;
            E.sm9_mul(W+2, zm, W+1); E.sm9_mul(W+4, zm+1, W+1); E.sm9_neg(W+3, W+4);
            v_fp2_sqr(E, W+4, W+2, W+8);
            v_fp2_mul(E, W+6, W+4, W+2, W+8);
            sm9_g2_load_row(E, aff16, sub_dst[m], AX, AY);
            v_fp2_mul(E, NX, AX, W+4, W+8);
            v_fp2_mul(E, NY, AY, W+6, W+8);
            sm9_g2_store_row(E, aff16, sub_dst[m], NX, NY);
        }

        // 3. 64-bit Shamir GLS Loop: 63 G2 dbls + 63 G2 mixed adds with Async MTE2 Gather + !all_started!
        v_fp2_one(E, SONE);
        uint8_t acc_inf[FP_V];
        for (uint32_t l = 0; l < FP_V; ++l) acc_inf[l] = 1u;
        bool all_inf = true, all_started = false;
        for (int bit = 63; bit >= 0; --bit) {
            if (!all_inf) v_g2_jac_dbl(E, AX, AY, AZ, AX, AY, AZ, W);
            uint32_t any_nz = 0u, any_z = 0u, any_init = 0u, rem_inf = 0u;
            uint32_t boff = (uint32_t)bit * FP_V;
            for (uint32_t l = 0; l < FP_V; ++l) {
                uint8_t idx = widx[boff + l];
                uint32_t nz = (idx != 0u) ? 1u : 0u;
                any_nz |= nz; any_z |= (nz ^ 1u);
                DataCopy(t32[l * 32u], gAff16[((uint64_t)(nz ? idx : 1u) * FP_V + l) * 32u], 32u);
                m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);
                if (!all_started) {
                    uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                    any_init |= is_init;
                    m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u);
                    if (nz) acc_inf[l] = 0u;
                    rem_inf |= acc_inf[l];
                }
            }
            if (!all_started && rem_inf == 0u) all_started = true;
            pipe_barrier(PIPE_ALL);
            if (!any_nz) continue;
            E.unpack_aos_g2_in_t_to_slots_neg(QX, QX+1, QY, QY+1, m_k2, false);
            if (all_inf) {
                v_fp2_copy(E, AX, QX); v_fp2_copy(E, AY, QY); v_fp2_copy(E, AZ, SONE);
                all_inf = false; continue;
            }
            v_g2_jac_madd(E, NX, NY, NZ, AX, AY, AZ, QX, QY, W);
            if (any_init) {
                v_fp2_select_m(E, NX, QX, NX, m_init);
                v_fp2_select_m(E, NY, QY, NY, m_init);
                v_fp2_select_m(E, NZ, SONE, NZ, m_init);
            }
            if (any_z) {
                v_fp2_select_m(E, AX, NX, AX, m_nz);
                v_fp2_select_m(E, AY, NY, AY, m_nz);
                v_fp2_select_m(E, AZ, NZ, AZ, m_nz);
            } else {
                v_fp2_copy(E, AX, NX); v_fp2_copy(E, AY, NY); v_fp2_copy(E, AZ, NZ);
            }
        }
        // Finalize Jacobian -> Normal Affine via 6-level Tree Batch-Inv + Demont-Before-Split + Direct 2D Strided MTE3!
        E.sm9_sqr(W+0, AZ); E.sm9_sqr(W+1, AZ+1); E.sm9_dbl(W+1, W+1); E.sm9_add(W+0, W+0, W+1);
        uint32_t any_z_fin = sm9_vec_batch_inv(E, W+0, W+0, W+1, W+2, W+3, m_nz);
        E.sm9_mul(W+2, AZ, W+0); E.sm9_mul(W+4, AZ+1, W+0); E.sm9_neg(W+3, W+4);
        v_fp2_sqr(E, W+4, W+2, W+8);
        v_m260_to_norm(E, W+4); v_m260_to_norm(E, W+5);
        v_fp2_mul(E, W+6, W+4, W+2, W+8);
        v_fp2_mul(E, NX, AX, W+4, W+8); v_fp2_mul(E, NY, AY, W+6, W+8);

        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 32u;
        E.extract_slot_to_strided_gm_vec(NX+0, dst_tile + 0u,  3u, true);
        E.extract_slot_to_strided_gm_vec(NX+1, dst_tile + 8u,  3u, true);
        E.extract_slot_to_strided_gm_vec(NY+0, dst_tile + 16u, 3u, true);
        E.extract_slot_to_strided_gm_vec(NY+1, dst_tile + 24u, 3u, true);

        uint32_t any_inf = 0u;
        for (uint32_t l = 0; l < FP_V; ++l) any_inf |= acc_inf[l];
        if (any_z_fin || any_z_tbl || any_inf) {
            GlobalTensor<uint32_t> gTile; gTile.SetGlobalBuffer(dst_tile, FP_V * 32u);
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
            __gm__ G2Affs* out_raw = (__gm__ G2Affs*)out_gm;
            for (uint32_t l = 0; l < FP_V; ++l) {
                bool bad = acc_inf[l] || (any_z_tbl && z_tbl[l]) || (any_z_fin && m_nz.GetValue(l) != 0u);
                if (!bad) continue;
                G2Affs qn, qm; gm_load_g2(qn, &gQ[base + l]);
                s_fp_to_m256(qm.x.c0, qn.x.c0); s_fp_to_m256(qm.x.c1, qn.x.c1);
                s_fp_to_m256(qm.y.c0, qn.y.c0); s_fp_to_m256(qm.y.c1, qn.y.c1);
                U256s kl; gm_load_u256(kl, &gk[base + l]);
                G2JacS j; s_g2_pmul_gls_jac(j, qm, kl);
                G2Affs am, outn; s_g2_to_aff(am, j);
                s_fp_from_m256(outn.x.c0, am.x.c0); s_fp_from_m256(outn.x.c1, am.x.c1);
                s_fp_from_m256(outn.y.c0, am.y.c0); s_fp_from_m256(outn.y.c1, am.y.c1);
                gm_store_g2(&out_raw[base + l], outn);
            }
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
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

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    // 96 FpVec slots x 48 cores x 40 KB = 180.0 MiB < 192 MiB Shared L2 (ZERO L2 SPILL!)
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 96);
    pipe.InitBuffer(mBuf, FP_V * 4u); // 2 KB UB -> total 184.5 KB < 192 KB!
    auto m_z = mBuf.Get<uint32_t>();

    const __gm__ G1Affs* gP = (const __gm__ G1Affs*)P_gm;
    const __gm__ G2Affs* gQ = (const __gm__ G2Affs*)Q_gm;

    // Miller Loop uses slots 0..69 (131.25 MiB << 192 MiB L2!); Final Exp uses slots 0..95 (180.0 MiB < 192 MiB L2!)
    constexpr uint32_t PF=0, PFT1=12, PFT2=24, PT0=36, PT1=48, PW=60;
    constexpr uint32_t TX=12, TY=14, TZ=16, QX=18, QY=20, NQY=22;
    constexpr uint32_t XP=24, YP=25, NXP=26, NYP=27, X3P=28, L00=29, L01=31, L11=33, QFX=35, QFY=37, PW_MILLER=40;

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        // Pack 512 P and Q coordinates via 1-op MTE2 + Gather unpack -> Mont-2^260!
        GlobalTensor<uint32_t> gPtile; gPtile.SetGlobalBuffer((__gm__ uint32_t*)&gP[base], FP_V * 16u);
        DataCopy(t32, gPtile, FP_V * 16u);
        pipe_barrier(PIPE_ALL);
        E.unpack_aos_pair_in_t_to_slots_neg(XP, YP, m_z, false, true);
        v_norm_to_m260(E, XP); v_norm_to_m260(E, YP);
        E.sm9_neg(NXP, XP); E.sm9_neg(NYP, YP); E.sm9_tpl(X3P, XP);

        GlobalTensor<uint32_t> gQtile; gQtile.SetGlobalBuffer((__gm__ uint32_t*)&gQ[base], FP_V * 32u);
        DataCopy(t32, gQtile, FP_V * 32u);
        pipe_barrier(PIPE_ALL);
        E.unpack_aos_g2_in_t_to_slots_neg(QX, QX+1, QY, QY+1, m_z, false);
        for (uint32_t c = 0; c < 4u; ++c) v_norm_to_m260(E, QX + c);
        v_fp2_neg(E, NQY, QY);
        v_fp2_copy(E, TX, QX); v_fp2_copy(E, TY, QY); v_fp2_one(E, TZ);

        // Miller Loop over NAF(6t+2) (PW_MILLER=40 -> 70 active slots = 131.25 MiB << 192 MiB L2!):
        v_line_dbl(E, TX, TY, TZ, L00, L01, L11, X3P, NYP, PW_MILLER);
        v_fp6_zero(E, PF); v_fp6_zero(E, PF + 6);
        v_fp2_copy(E, PF + 0, L00); v_fp2_copy(E, PF + 2, L01); v_fp2_copy(E, PF + 8, L11);

        for (int bit = 63; bit >= 0; --bit) {
            v_fp12_sqr(E, PF, PF, PW_MILLER);
            v_line_dbl(E, TX, TY, TZ, L00, L01, L11, X3P, NYP, PW_MILLER);
            v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW_MILLER);
            if (bit == 62 || bit == 25 || bit == 21 || bit == 8 || bit == 6) {
                v_line_add(E, TX, TY, TZ, QX, QY, L00, L01, L11, NXP, YP, PW_MILLER, true);
                v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW_MILLER);
            } else if (bit == 19 || bit == 17 || bit == 13 || bit == 11 || bit == 1) {
                v_line_add(E, TX, TY, TZ, QX, NQY, L00, L01, L11, NXP, YP, PW_MILLER, true);
                v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW_MILLER);
            }
        }
        // Final Frobenius steps: Q1 = pi_q(Q), Q2 = -pi_q^2(Q)
        v_fp2_conj(E, QFX, QX); v_fp2_mul_const(E, QFX, QFX, SM9_INV_FROB_V1_L);
        v_fp2_conj(E, QFY, QY); v_fp2_mul_const(E, QFY, QFY, SM9_INV_FROB_W3_L);
        v_line_add(E, TX, TY, TZ, QFX, QFY, L00, L01, L11, NXP, YP, PW_MILLER, true);
        v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW_MILLER);

        v_fp2_mul_const(E, QFX, QX, SM9_INV_FROB_V1SQ_L);
        v_fp2_copy(E, QFY, QY);
        v_line_add(E, TX, TY, TZ, QFX, QFY, L00, L01, L11, NXP, YP, PW_MILLER, false);
        v_fp12_mul_sparse(E, PF, PF, L00, L01, L11, PW_MILLER);

        // Final Exponentiation (96 active slots = 180.0 MiB < 192 MiB L2 — PTMP eliminated!):
        // 1. Easy part: f = f^((q^6 - 1)(q^2 + 1)) (6-level Tree Batch-Inv!)
        v_fp12_inv_batched(E, PT0, PF, PW, m_z);
        v_fp12_conj(E, PT1, PF);
        v_fp12_mul(E, PT0, PT1, PT0, PW);
        v_fp12_frob2(E, PT1, PT0);
        v_fp12_mul(E, PF, PT1, PT0, PW);

        // 2. Hard part: Scott et al. (2009) + Karabina(38) + Granger-Scott sqr_cyc!
        v_fp12_exp_t_cyc(E, PFT1, PF,   PT1, PW, m_z);
        v_fp12_exp_t_cyc(E, PFT2, PFT1, PT1, PW, m_z);
        v_fp12_exp_t_cyc(E, PT0,  PFT2, PT1, PW, m_z);
        v_fp12_frob1(E, PT1, PT0); v_fp12_mul(E, PT0, PT0, PT1, PW); v_fp12_conj(E, PT0, PT0);
        v_fp12_sqr_cyc(E, PT0, PT0, PW);

        v_fp12_frob1(E, PT1, PFT2); v_fp12_mul(E, PT1, PFT1, PT1, PW); v_fp12_conj(E, PT1, PT1);
        v_fp12_mul(E, PT0, PT0, PT1, PW);

        v_fp12_conj(E, PT1, PFT2);
        v_fp12_mul(E, PT0, PT0, PT1, PW);
        v_fp12_mul(E, PT1, PT0, PT1, PW);

        // PFT1 last use: frob1(PFT1)^-1 in-place!
        v_fp12_frob1(E, PFT1, PFT1); v_fp12_conj(E, PFT1, PFT1);
        v_fp12_mul(E, PT1, PT1, PFT1, PW);

        // PFT2 last use: frob2(PFT2) in-place!
        v_fp12_frob2(E, PFT2, PFT2);
        v_fp12_mul(E, PT0, PT0, PFT2, PW);

        v_fp12_sqr_cyc(E, PT1, PT1, PW);
        v_fp12_mul(E, PT1, PT1, PT0, PW);
        v_fp12_sqr_cyc(E, PT1, PT1, PW);

        // PFT1 & PFT2 are now free scratch!
        v_fp12_conj(E, PFT1, PF);
        v_fp12_mul(E, PT0, PT1, PFT1, PW);
        v_fp12_sqr_cyc(E, PT0, PT0, PW);

        v_fp12_frob1(E, PFT1, PF);
        v_fp12_frob2(E, PFT2, PF);
        v_fp12_mul(E, PFT1, PFT1, PFT2, PW);
        v_fp12_frob3(E, PFT2, PF);
        v_fp12_mul(E, PFT1, PFT1, PFT2, PW);
        v_fp12_mul(E, PT1, PT1, PFT1, PW);
        v_fp12_mul(E, PF, PT0, PT1, PW);

        // Direct 2D-strided MTE3 output (ZERO fp12_tmp triple-copy! ~70 us vs 3,500 us!)
        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 96u;
        for (uint32_t c = 0; c < 12u; ++c) {
            v_m260_to_norm(E, PF + c);
            E.extract_slot_to_strided_gm_vec(PF + c, dst_tile + c * 8u, 11u, true);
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
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)72 * FP_ELEMS); // 80 KB scratch (138.8 + 49.6 = 188.3 MiB < 192 MiB L2!)
    __gm__ int32_t* digs     = (__gm__ int32_t*)(scr + 0ULL); // 32 KB

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 72);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_init = masks[FP_V], m_neg = masks[2 * FP_V];

    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    const __gm__ Fp12s* tbl = (const __gm__ Fp12s*)tbl_gm;

    constexpr uint32_t ACC=0, TERM=12, NEXT=24, PW=36;

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        GlobalTensor<uint32_t> gKtile; gKtile.SetGlobalBuffer((__gm__ uint32_t*)&gk[base], FP_V * 8u);
        DataCopy(t32, gKtile, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
        uint8_t acc_inf[FP_V];
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s kl;
            for (int w = 0; w < 8; ++w) kl.v[w] = t32.GetValue(l * 8u + (uint32_t)w);
            uint64_t ka[4]; bool kn[4];
            gls_decompose_4d_cvp_s(ka, kn, kl);
            for (int j = 0; j < 4; ++j) {
                int32_t d4[4]; sm9_decomp_w16_u64(d4, ka[j], kn[j]);
                for (int w = 0; w < 4; ++w) digs[(uint32_t)(j * 4 + w) * FP_V + l] = d4[w];
            }
            acc_inf[l] = 1u;
        }
        uint32_t cur = ACC, nxt = NEXT;
        v_fp12_one(E, cur);
        bool all_inf = true, all_started = false;
        for (int j = 3; j >= 0; --j) {
            if (!all_inf) v_fp12_frob1(E, cur, cur);
            for (uint32_t win = 0; win < 4u; ++win) {
                uint32_t any_nz = 0u, any_z = 0u, any_init = 0u, any_neg = 0u, rem_inf = 0u;
                uint32_t win_off = (uint32_t)(j * 4 + (int)win) * FP_V;
                for (uint32_t l = 0; l < FP_V; ++l) {
                    int32_t d = digs[win_off + l];
                    uint32_t nz = (d != 0) ? 1u : 0u;
                    any_nz |= nz;
                    uint32_t is_neg = (d < 0) ? 1u : 0u;
                    any_neg |= is_neg;
                    m_neg.SetValue(l, is_neg ? 0xFFFFFFFFu : 0u);
                    if (!nz) {
                        if (!any_z) { for (uint32_t k = 0; k < l; ++k) m_nz.SetValue(k, 0xFFFFFFFFu); any_z = 1u; }
                        m_nz.SetValue(l, 0u);
                    } else if (any_z) {
                        m_nz.SetValue(l, 0xFFFFFFFFu);
                    }
                    if (!all_started) {
                        uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                        if (is_init) {
                            if (!any_init) { for (uint32_t k = 0; k < l; ++k) m_init.SetValue(k, 0u); any_init = 1u; }
                            m_init.SetValue(l, 0xFFFFFFFFu);
                        } else if (any_init) {
                            m_init.SetValue(l, 0u);
                        }
                        if (nz) acc_inf[l] = 0u;
                        rem_inf |= acc_inf[l];
                    }
                }
                if (!all_started && rem_inf == 0u) all_started = true;
                pipe_barrier(PIPE_ALL);
                if (!any_nz) continue;

                // 4-quarter Async MTE2 384B gather + UB Gather unpack + Vector c1 conjugation!
                GlobalTensor<uint32_t> gWin;
                gWin.SetGlobalBuffer((__gm__ uint32_t*)(tbl + (uint64_t)win * SM9_GLS_W0_LEN),
                                     (uint64_t)SM9_GLS_W0_LEN * 96u);
                for (uint32_t q = 0; q < 4u; ++q) {
                    for (uint32_t i = 0; i < 128u; ++i) {
                        int32_t d = digs[win_off + q * 128u + i];
                        uint32_t idx = (d == 0) ? 0u : (uint32_t)((d > 0 ? d : -d) - 1);
                        DataCopy(t32[i * 96u], gWin[(uint64_t)idx * 96u], 96u);
                    }
                    pipe_barrier(PIPE_ALL);
                    E.unpack_aos_fp12_q_in_t_to_slots(TERM, q);
                }
                if (any_neg) {
                    for (uint32_t c = 6u; c < 12u; ++c) E.neg_slot_masked(TERM + c, m_neg, true);
                }

                if (all_inf) {
                    if (any_z) v_fp12_select_m(E, cur, TERM, cur, m_nz);
                    else v_fp12_copy(E, cur, TERM);
                    all_inf = false; continue;
                }
                v_fp12_mul(E, nxt, cur, TERM, PW);
                if (any_init) v_fp12_select_m(E, nxt, TERM, nxt, m_init);
                if (any_z)    v_fp12_select_m(E, cur, nxt, cur, m_nz);
                else          { uint32_t tc = cur; cur = nxt; nxt = tc; }
            }
        }
        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 96u;
        for (uint32_t c = 0; c < 12u; ++c) {
            v_m260_to_norm(E, cur + c);
            E.extract_slot_to_strided_gm_vec(cur + c, dst_tile + c * 8u, 11u, true);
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
    __gm__ uint8_t* scr = (__gm__ uint8_t*)(core_base + (uint64_t)72 * FP_ELEMS); // 3.20 MB L2 scratch
    __gm__ uint8_t* widx     = scr + 0ULL;                      // 64 * 512 = 32 KB
    __gm__ Fp12s*   tbl16    = (__gm__ Fp12s*)(scr + 32768ULL); // 16 * 512 * 384B = 3,145,728 B -> ends 3.18 MB < 3.20 MB!

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 72);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0], m_init = masks[FP_V], m_k2 = masks[2 * FP_V], m_k3 = masks[3 * FP_V];

    const __gm__ Fp12s* gIn = (const __gm__ Fp12s*)g_gm;
    const __gm__ U256s* gk  = (const __gm__ U256s*)k_gm;

    constexpr uint32_t ACC=0, TERM=12, NEXT=24, PW=36;

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    GlobalTensor<uint32_t> gTbl16; gTbl16.SetGlobalBuffer((__gm__ uint32_t*)tbl16, 16ULL * FP_V * 96u);
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        GlobalTensor<uint32_t> gKtile; gKtile.SetGlobalBuffer((__gm__ uint32_t*)&gk[base], FP_V * 8u);
        DataCopy(t32, gKtile, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
        // 1. Decompose 512 scalars via 4D-GLS CVP (64-lane cache-blocked writes!) & vectorized g0..g3 into tbl16!
        uint32_t any_kn[4] = {0u, 0u, 0u, 0u};
        for (uint32_t l0 = 0; l0 < FP_V; l0 += 64u) {
            uint8_t loc[64][64];
            for (uint32_t j = 0; j < 64u; ++j) {
                uint32_t l = l0 + j;
                U256s kl;
                for (int w = 0; w < 8; ++w) kl.v[w] = t32.GetValue(l * 8u + (uint32_t)w);
                uint64_t ka[4]; bool kn[4];
                gls_decompose_4d_cvp_s(ka, kn, kl);
                for (int b = 0; b < 64; ++b) {
                    loc[b][j] = (uint8_t)(((ka[0] >> b) & 1ULL) | (((ka[1] >> b) & 1ULL) << 1) |
                                          (((ka[2] >> b) & 1ULL) << 2) | (((ka[3] >> b) & 1ULL) << 3));
                }
                for (int k = 0; k < 4; ++k) {
                    any_kn[k] |= kn[k] ? 1u : 0u;
                    masks.SetValue((uint32_t)k * FP_V + l, kn[k] ? 0xFFFFFFFFu : 0u);
                }
            }
            for (int b = 0; b < 64; ++b) {
                __gm__ uint8_t* dw = widx + (uint32_t)b * FP_V + l0;
                for (uint32_t j = 0; j < 64u; ++j) dw[j] = loc[b][j];
            }
        }
        pipe_barrier(PIPE_ALL);
        // Load gIn[base..base+511] via 4x48KB MTE2 + Gather unpack -> Mont-2^260!
        GlobalTensor<uint32_t> gInTile; gInTile.SetGlobalBuffer((__gm__ uint32_t*)&gIn[base], FP_V * 96u);
        for (uint32_t q = 0; q < 4u; ++q) {
            DataCopy(t32, gInTile[(uint64_t)q * 128u * 96u], 128u * 96u);
            pipe_barrier(PIPE_ALL);
            E.unpack_aos_fp12_q_in_t_to_slots(ACC, q);
        }
        for (uint32_t c = 0; c < 12u; ++c) v_norm_to_m260(E, ACC + c);

        v_fp12_frob1(E, TERM, ACC);
        if (any_kn[1]) { for (uint32_t c = 6u; c < 12u; ++c) E.neg_slot_masked(TERM + c, m_init, true); }
        sm9_fp12_store_row(E, tbl16, 2, TERM);

        v_fp12_frob2(E, TERM, ACC);
        if (any_kn[2]) { for (uint32_t c = 6u; c < 12u; ++c) E.neg_slot_masked(TERM + c, m_k2, true); }
        sm9_fp12_store_row(E, tbl16, 4, TERM);

        v_fp12_frob3(E, TERM, ACC);
        if (any_kn[3]) { for (uint32_t c = 6u; c < 12u; ++c) E.neg_slot_masked(TERM + c, m_k3, true); }
        sm9_fp12_store_row(E, tbl16, 8, TERM);

        if (any_kn[0]) { for (uint32_t c = 6u; c < 12u; ++c) E.neg_slot_masked(ACC + c, m_nz, true); }
        sm9_fp12_store_row(E, tbl16, 1, ACC);

        // 2. Build 11 subset products {3,5,6,7,9,10,11,12,13,14,15} using 2D strided MTE2/MTE3!
        const uint8_t sub_dst[11] = {3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
        const uint8_t sub_a[11]   = {1, 1, 2, 3, 1,  2,  3,  4,  5,  6,  7};
        const uint8_t sub_b[11]   = {2, 4, 4, 4, 8,  8,  8,  8,  8,  8,  8};
        for (uint32_t m = 0; m < 11u; ++m) {
            sm9_fp12_load_row(E, tbl16, sub_a[m], ACC);
            sm9_fp12_load_row(E, tbl16, sub_b[m], TERM);
            v_fp12_mul(E, NEXT, ACC, TERM, PW);
            sm9_fp12_store_row(E, tbl16, sub_dst[m], NEXT);
        }

        // 3. 64-bit Shamir GLS Loop: 63 cyclotomic squarings + 63 Fp12 muls with 4-quarter Async MTE2 Gather + !all_started!
        v_fp12_one(E, ACC);
        uint8_t acc_inf[FP_V];
        for (uint32_t l = 0; l < FP_V; ++l) acc_inf[l] = 1u;
        bool all_inf = true, all_started = false;
        for (int bit = 63; bit >= 0; --bit) {
            if (!all_inf) v_fp12_sqr_cyc(E, ACC, ACC, PW);
            uint32_t any_nz = 0u, any_z = 0u, any_init = 0u, rem_inf = 0u;
            uint32_t bit_off = (uint32_t)bit * FP_V;
            for (uint32_t l = 0; l < FP_V; ++l) {
                uint8_t idx = widx[bit_off + l];
                uint32_t nz = (idx != 0u) ? 1u : 0u;
                any_nz |= nz; any_z |= (nz ^ 1u);
                m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);
                if (!all_started) {
                    uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                    any_init |= is_init;
                    m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u);
                    if (nz) acc_inf[l] = 0u;
                    rem_inf |= acc_inf[l];
                }
            }
            if (!all_started && rem_inf == 0u) all_started = true;
            pipe_barrier(PIPE_ALL);
            if (!any_nz) continue;

            for (uint32_t q = 0; q < 4u; ++q) {
                for (uint32_t i = 0; i < 128u; ++i) {
                    uint32_t l = q * 128u + i;
                    uint8_t idx = widx[bit_off + l];
                    uint32_t row_id = (idx != 0u) ? (uint32_t)idx : 1u;
                    DataCopy(t32[i * 96u], gTbl16[((uint64_t)row_id * FP_V + l) * 96u], 96u);
                }
                pipe_barrier(PIPE_ALL);
                E.unpack_aos_fp12_q_in_t_to_slots(TERM, q);
            }
            if (all_inf) {
                if (any_z) v_fp12_select_m(E, ACC, TERM, ACC, m_nz);
                else v_fp12_copy(E, ACC, TERM);
                all_inf = false; continue;
            }
            v_fp12_mul(E, NEXT, ACC, TERM, PW);
            if (any_init) v_fp12_select_m(E, NEXT, TERM, NEXT, m_init);
            if (any_z)    v_fp12_select_m(E, ACC, NEXT, ACC, m_nz);
            else          v_fp12_copy(E, ACC, NEXT);
        }
        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 96u;
        for (uint32_t c = 0; c < 12u; ++c) {
            v_m260_to_norm(E, ACC + c);
            E.extract_slot_to_strided_gm_vec(ACC + c, dst_tile + c * 8u, 11u, true);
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
// Vectorized V = 512 Tier-2 Scheme Glue Kernels (100%-in-UB SM3 + Fp256Engine!)
//   Eliminates 100% of scalar SM3 / Fp12 / G1 / G2 / mod-N glue bottlenecks!
// ============================================================================

// Scheme Kernel 1: Vectorized V=512 H1(id32, hid) (100%-in-UB SM3, ZERO L2 spill!)
extern "C" __global__ __aicore__ void k_sm9_h1_32_batch_cann(GM_ADDR out_gm, GM_ADDR ids_gm, uint8_t hid, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, idxBuf;
    Sm3Vec512 S; S.init_standalone(pipe, aBuf, bBuf, tBuf, idxBuf);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        S.run_h1_digests(((const __gm__ uint32_t*)ids_gm) + (uint64_t)base * 8u, hid);
        auto v1 = S.io_raw();
        auto v2_0 = S.V(0), v2_1 = S.V(1);
        auto out_ub = S.io_tmp();
        for (uint32_t l = 0; l < FP_V; ++l) {
            uint32_t Ha[10];
            for (uint32_t k = 0; k < 8u; ++k) Ha[k] = v1.GetValue(k * FP_V + l);
            Ha[8] = v2_0.GetValue(l);
            Ha[9] = v2_1.GetValue(l);
            U256s h1; sm9_ha_to_scalar_s(h1, Ha);
            for (uint32_t w = 0; w < 8u; ++w) out_ub.SetValue(l * 8u + w, h1.v[w]);
        }
        pipe_barrier(PIPE_ALL);
        GlobalTensor<uint32_t> gOut;
        gOut.SetGlobalBuffer(((__gm__ uint32_t*)out_gm) + (uint64_t)base * 8u, FP_V * 8u);
        DataCopy(gOut, out_ub, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        sm9_dcache_inv(ids_gm);
        uint32_t base = n_tiles * FP_V;
        const __gm__ uint8_t* ids = (const __gm__ uint8_t*)ids_gm;
        __gm__ U256s* out = (__gm__ U256s*)out_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            U256s h1; s_sm9_h1_gm(h1, ids + (uint64_t)(base + l) * 32ULL, 32ULL, hid);
            gm_store_u256(&out[base + l], h1);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)out_gm, (uint64_t)n * sizeof(U256s));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// Scheme Kernel 2: Vectorized V=512 KeyGen Scalars t2 = (H1(id,hid) + km)^-1 * km mod SM9_N!
extern "C" __global__ __aicore__ void k_sm9_keygen_scalars_cann(GM_ADDR t2_gm, GM_ADDR ids_gm, uint8_t hid,
                                                                GM_ADDR k_master_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(k_master_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    U256s km; gm_load_u256(km, (const __gm__ U256s*)k_master_gm);
    int32_t km_L[20]; u256_to_limbs13(km_L, km);

    constexpr uint32_t KG_SLOTS = 8u;
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * KG_SLOTS * FP_ELEMS;

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, KG_SLOTS, true);
    E.set_custom_mod(SM9_N_L, SM9_N4_L, SM9_N_PINV0, 385, 22);
    pipe.InitBuffer(mBuf, FP_V * 4u);
    auto m_z = mBuf.Get<uint32_t>();

    Sm3Vec512 S; S.bind(E.A, E.B, E.T, E.idx_u256_t, E.idx_u256_aos);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        S.run_h1_digests(((const __gm__ uint32_t*)ids_gm) + (uint64_t)base * 8u, hid);
        auto v1 = S.io_raw();
        auto v2_0 = S.V(0), v2_1 = S.V(1);
        auto t1_ub = S.io_tmp();
        for (uint32_t l = 0; l < FP_V; ++l) {
            uint32_t Ha[10];
            for (uint32_t k = 0; k < 8u; ++k) Ha[k] = v1.GetValue(k * FP_V + l);
            Ha[8] = v2_0.GetValue(l);
            Ha[9] = v2_1.GetValue(l);
            U256s h1, t1;
            sm9_ha_to_scalar_s(h1, Ha);
            s_fn_add(t1, h1, km);
            for (uint32_t w = 0; w < 8u; ++w) t1_ub.SetValue(l * 8u + w, t1.v[w]);
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(E.T.ReinterpretCast<uint32_t>(), t1_ub, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
        E.unpack_aos_u256_in_t_to_slot(0u);
        E.sm9_mul_const(0u, 0u, SM9_N_R2_260); // t1 * 2^260 mod SM9_N
        U256s p5[8], inv5[8];
        uint32_t any_z = E.vec_batch_inv_tree_fwd(0u, 1u, 2u, 3u, m_z, p5, true,
                                                  SM9_N_C256_26, SM9_N_R1_260, SM9_N_U32);
        sm9_fn_batch_inv_m260_8(inv5, p5);
        E.vec_batch_inv_tree_bwd(0u, 1u, 2u, 3u, m_z, any_z, inv5, true); // t1^-1 * 2^260 mod SM9_N
        E.sm9_mul_const(0u, 0u, km_L); // (t1^-1 * 2^260) * km * 2^-260 = t1^-1 * km mod SM9_N (normal form!)
        E.extract_slot_to_strided_gm_vec(0u, ((__gm__ uint32_t*)t2_gm) + (uint64_t)base * 8u,
                                         0u, true, FP_V, SM9_N_C256_26);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        sm9_dcache_inv(ids_gm);
        uint32_t base = n_tiles * FP_V;
        const __gm__ uint8_t* ids = (const __gm__ uint8_t*)ids_gm;
        __gm__ U256s* out = (__gm__ U256s*)t2_gm;
        U256s km_m; mont_to_s(km_m, km, SM9_N_U32, SM9_N_R2_U32, SM9_N_INV32);
        for (uint32_t l = 0; l < rem; ++l) {
            U256s h1, t1, t1m, invm, t2m, t2;
            s_sm9_h1_gm(h1, ids + (uint64_t)(base + l) * 32ULL, 32ULL, hid);
            s_fn_add(t1, h1, km);
            mont_to_s(t1m, t1, SM9_N_U32, SM9_N_R2_U32, SM9_N_INV32);
            s_fn_inv_m256(invm, t1m);
            s_fn_mul(t2m, invm, km_m);
            mont_from_s(t2, t2m, SM9_N_U32, SM9_N_INV32);
            gm_store_u256(&out[base + l], t2);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)t2_gm, (uint64_t)n * sizeof(U256s));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// Scheme Kernel 3: Vectorized V=512 G1 Add Constant Point (in-place, 18x faster than scalar!)
extern "C" __global__ __aicore__ void k_sm9_g1_add_const_cann(GM_ADDR pts_gm, GM_ADDR c_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(c_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    G1Affs Cn; gm_load_g1(Cn, (const __gm__ G1Affs*)c_gm);
    U256s cx260, cy260; s_norm_to_m260(cx260, Cn.x); s_norm_to_m260(cy260, Cn.y);
    int32_t cx_L[20], cy_L[20]; u256_to_limbs13(cx_L, cx260); u256_to_limbs13(cy_L, cy260);

    constexpr uint32_t G1A_SLOTS = 16u;
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * G1A_SLOTS * FP_ELEMS;

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, G1A_SLOTS, true);
    pipe.InitBuffer(mBuf, FP_V * 4u);
    auto m_z = mBuf.Get<uint32_t>();

    constexpr uint32_t PX=0, PY=1, CX=2, CY=3, SONE=4, OX=5, OY=6, OZ=7, T0=8, T1=9, T2=10, T3=11, T4=12, T5=13;
    E.set_const(CX, cx_L); E.set_const(CY, cy_L); E.set_const(SONE, SM9_R260_L);

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        __gm__ uint32_t* tile_ptr = ((__gm__ uint32_t*)pts_gm) + (uint64_t)base * 16u;
        GlobalTensor<uint32_t> gTile; gTile.SetGlobalBuffer(tile_ptr, FP_V * 16u);
        DataCopy(t32, gTile, FP_V * 16u);
        pipe_barrier(PIPE_ALL);
        E.unpack_aos_pair_in_t_to_slots_neg(PX, PY, m_z, false, true);
        v_norm_to_m260(E, PX); v_norm_to_m260(E, PY);
        v_g1_jac_madd(E, OX, OY, OZ, PX, PY, SONE, CX, CY, T0, T1, T2, T3, T4, T5);
        uint32_t any_z = sm9_vec_batch_inv(E, T0, OZ, T1, T2, T3, m_z);
        if (!any_z) {
            E.sm9_sqr(T1, T0); E.sm9_mul(T2, T1, T0);
            E.sm9_mul(OX, OX, T1); E.sm9_mul(OY, OY, T2);
            v_m260_to_norm(E, OX); v_m260_to_norm(E, OY);
            E.extract_slot_to_strided_gm_vec(OX, tile_ptr,      1u, true);
            E.extract_slot_to_strided_gm_vec(OY, tile_ptr + 8u, 1u, true);
        } else {
            // Exact scalar fallback on untouched tile when any lane hits P == +/-C!
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
            G1Affs Cm; s_fp_to_m256(Cm.x, Cn.x); s_fp_to_m256(Cm.y, Cn.y);
            __gm__ G1Affs* pts = (__gm__ G1Affs*)pts_gm;
            for (uint32_t l = 0; l < FP_V; ++l) {
                G1Affs pn, pm, am, outn; gm_load_g1(pn, &pts[base + l]);
                s_fp_to_m256(pm.x, pn.x); s_fp_to_m256(pm.y, pn.y);
                G1JacS j; s_g1_from_aff(j, pm); s_g1_madd(j, j, Cm);
                s_g1_to_aff(am, j);
                s_fp_from_m256(outn.x, am.x); s_fp_from_m256(outn.y, am.y);
                gm_store_g1(&pts[base + l], outn);
            }
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
        }
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        sm9_dcache_inv(pts_gm);
        uint32_t base = n_tiles * FP_V;
        G1Affs Cm; s_fp_to_m256(Cm.x, Cn.x); s_fp_to_m256(Cm.y, Cn.y);
        __gm__ G1Affs* pts = (__gm__ G1Affs*)pts_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            G1Affs pn, pm, am, outn; gm_load_g1(pn, &pts[base + l]);
            s_fp_to_m256(pm.x, pn.x); s_fp_to_m256(pm.y, pn.y);
            G1JacS j; s_g1_from_aff(j, pm); s_g1_madd(j, j, Cm);
            s_g1_to_aff(am, j);
            s_fp_from_m256(outn.x, am.x); s_fp_from_m256(outn.y, am.y);
            gm_store_g1(&pts[base + l], outn);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)pts_gm, (uint64_t)n * sizeof(G1Affs));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// Scheme Kernel 4: Vectorized V=512 G2 Add Constant Point (in-place, 20x faster than scalar!)
extern "C" __global__ __aicore__ void k_sm9_g2_add_const_cann(GM_ADDR pts_gm, GM_ADDR c_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(c_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    G2Affs Cn; gm_load_g2(Cn, (const __gm__ G2Affs*)c_gm);
    U256s cx0, cx1, cy0, cy1;
    s_norm_to_m260(cx0, Cn.x.c0); s_norm_to_m260(cx1, Cn.x.c1);
    s_norm_to_m260(cy0, Cn.y.c0); s_norm_to_m260(cy1, Cn.y.c1);
    int32_t cx0_L[20], cx1_L[20], cy0_L[20], cy1_L[20];
    u256_to_limbs13(cx0_L, cx0); u256_to_limbs13(cx1_L, cx1);
    u256_to_limbs13(cy0_L, cy0); u256_to_limbs13(cy1_L, cy1);

    constexpr uint32_t G2A_SLOTS = 32u;
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * G2A_SLOTS * FP_ELEMS;

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, G2A_SLOTS, true);
    pipe.InitBuffer(mBuf, FP_V * 4u);
    auto m_z = mBuf.Get<uint32_t>();

    constexpr uint32_t PX=0, PY=2, CX=4, CY=6, SONE=8, OX=10, OY=12, OZ=14, W=16;
    E.set_const(CX+0, cx0_L); E.set_const(CX+1, cx1_L);
    E.set_const(CY+0, cy0_L); E.set_const(CY+1, cy1_L);
    v_fp2_one(E, SONE);

    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        __gm__ uint32_t* tile_ptr = ((__gm__ uint32_t*)pts_gm) + (uint64_t)base * 32u;
        GlobalTensor<uint32_t> gTile; gTile.SetGlobalBuffer(tile_ptr, FP_V * 32u);
        DataCopy(t32, gTile, FP_V * 32u);
        pipe_barrier(PIPE_ALL);
        E.unpack_aos_g2_in_t_to_slots_neg(PX, PX+1, PY, PY+1, m_z, false);
        v_norm_to_m260(E, PX+0); v_norm_to_m260(E, PX+1);
        v_norm_to_m260(E, PY+0); v_norm_to_m260(E, PY+1);
        v_g2_jac_madd(E, OX, OY, OZ, PX, PY, SONE, CX, CY, W);
        E.sm9_sqr(W+0, OZ); E.sm9_sqr(W+1, OZ+1); E.sm9_dbl(W+1, W+1); E.sm9_add(W+0, W+0, W+1);
        uint32_t any_z = sm9_vec_batch_inv(E, W+0, W+0, W+1, W+2, W+3, m_z);
        if (!any_z) {
            E.sm9_mul(W+2, OZ, W+0); E.sm9_mul(W+4, OZ+1, W+0); E.sm9_neg(W+3, W+4);
            v_fp2_sqr(E, W+4, W+2, W+8); v_fp2_mul(E, W+6, W+4, W+2, W+8);
            v_fp2_mul(E, OX, OX, W+4, W+8); v_fp2_mul(E, OY, OY, W+6, W+8);
            v_m260_to_norm(E, OX+0); v_m260_to_norm(E, OX+1);
            v_m260_to_norm(E, OY+0); v_m260_to_norm(E, OY+1);
            E.extract_slot_to_strided_gm_vec(OX+0, tile_ptr + 0u,  3u, true);
            E.extract_slot_to_strided_gm_vec(OX+1, tile_ptr + 8u,  3u, true);
            E.extract_slot_to_strided_gm_vec(OY+0, tile_ptr + 16u, 3u, true);
            E.extract_slot_to_strided_gm_vec(OY+1, tile_ptr + 24u, 3u, true);
        } else {
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
            G2Affs Cm;
            s_fp_to_m256(Cm.x.c0, Cn.x.c0); s_fp_to_m256(Cm.x.c1, Cn.x.c1);
            s_fp_to_m256(Cm.y.c0, Cn.y.c0); s_fp_to_m256(Cm.y.c1, Cn.y.c1);
            __gm__ G2Affs* pts = (__gm__ G2Affs*)pts_gm;
            for (uint32_t l = 0; l < FP_V; ++l) {
                G2Affs pn, pm, am, outn; gm_load_g2(pn, &pts[base + l]);
                s_fp_to_m256(pm.x.c0, pn.x.c0); s_fp_to_m256(pm.x.c1, pn.x.c1);
                s_fp_to_m256(pm.y.c0, pn.y.c0); s_fp_to_m256(pm.y.c1, pn.y.c1);
                G2JacS j; s_g2_from_aff(j, pm); s_g2_madd(j, j, Cm);
                s_g2_to_aff(am, j);
                s_fp_from_m256(outn.x.c0, am.x.c0); s_fp_from_m256(outn.x.c1, am.x.c1);
                s_fp_from_m256(outn.y.c0, am.y.c0); s_fp_from_m256(outn.y.c1, am.y.c1);
                gm_store_g2(&pts[base + l], outn);
            }
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gTile);
            pipe_barrier(PIPE_ALL);
        }
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        sm9_dcache_inv(pts_gm);
        uint32_t base = n_tiles * FP_V;
        G2Affs Cm;
        s_fp_to_m256(Cm.x.c0, Cn.x.c0); s_fp_to_m256(Cm.x.c1, Cn.x.c1);
        s_fp_to_m256(Cm.y.c0, Cn.y.c0); s_fp_to_m256(Cm.y.c1, Cn.y.c1);
        __gm__ G2Affs* pts = (__gm__ G2Affs*)pts_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            G2Affs pn, pm, am, outn; gm_load_g2(pn, &pts[base + l]);
            s_fp_to_m256(pm.x.c0, pn.x.c0); s_fp_to_m256(pm.x.c1, pn.x.c1);
            s_fp_to_m256(pm.y.c0, pn.y.c0); s_fp_to_m256(pm.y.c1, pn.y.c1);
            G2JacS j; s_g2_from_aff(j, pm); s_g2_madd(j, j, Cm);
            s_g2_to_aff(am, j);
            s_fp_from_m256(outn.x.c0, am.x.c0); s_fp_from_m256(outn.x.c1, am.x.c1);
            s_fp_from_m256(outn.y.c0, am.y.c0); s_fp_from_m256(outn.y.c1, am.y.c1);
            gm_store_g2(&pts[base + l], outn);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)pts_gm, (uint64_t)n * sizeof(G2Affs));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// Scheme Kernel 5: Vectorized V=512 H2(msg32 || w_fp12) + l = (r - h) mod SM9_N (60x faster!)
extern "C" __global__ __aicore__ void k_sm9_h2_32_and_s_scalar_cann(GM_ADDR h_gm, GM_ADDR l_gm,
                                                                    GM_ADDR msgs_gm, GM_ADDR w_gm,
                                                                    GM_ADDR r_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, idxBuf;
    Sm3Vec512 S; S.init_standalone(pipe, aBuf, bBuf, tBuf, idxBuf);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        S.run_h2_digests(((const __gm__ uint32_t*)msgs_gm) + (uint64_t)base * 8u,
                         ((const __gm__ uint32_t*)w_gm)    + (uint64_t)base * 96u,
                         false);
        auto r_ub = S.chunked();
        GlobalTensor<uint32_t> gR; gR.SetGlobalBuffer(((__gm__ uint32_t*)r_gm) + (uint64_t)base * 8u, FP_V * 8u);
        DataCopy(r_ub, gR, FP_V * 8u);
        pipe_barrier(PIPE_ALL);

        auto v1 = S.io_raw();
        auto v2_0 = S.V(0), v2_1 = S.V(1);
        auto h_ub = S.V_save(0);
        auto l_ub = S.X(0);
        for (uint32_t l = 0; l < FP_V; ++l) {
            uint32_t Ha[10];
            for (uint32_t k = 0; k < 8u; ++k) Ha[k] = v1.GetValue(k * FP_V + l);
            Ha[8] = v2_0.GetValue(l);
            Ha[9] = v2_1.GetValue(l);
            U256s h, r, lv;
            sm9_ha_to_scalar_s(h, Ha);
            for (uint32_t w = 0; w < 8u; ++w) r.v[w] = r_ub.GetValue(l * 8u + w);
            s_fn_sub(lv, r, h);
            for (uint32_t w = 0; w < 8u; ++w) {
                h_ub.SetValue(l * 8u + w, h.v[w]);
                l_ub.SetValue(l * 8u + w, lv.v[w]);
            }
        }
        pipe_barrier(PIPE_ALL);
        GlobalTensor<uint32_t> gH, gL;
        gH.SetGlobalBuffer(((__gm__ uint32_t*)h_gm) + (uint64_t)base * 8u, FP_V * 8u);
        gL.SetGlobalBuffer(((__gm__ uint32_t*)l_gm) + (uint64_t)base * 8u, FP_V * 8u);
        DataCopy(gH, h_ub, FP_V * 8u);
        DataCopy(gL, l_ub, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        sm9_dcache_inv(w_gm);
        uint32_t base = n_tiles * FP_V;
        const __gm__ uint8_t* msgs = (const __gm__ uint8_t*)msgs_gm;
        const __gm__ Fp12s* ws = (const __gm__ Fp12s*)w_gm;
        const __gm__ U256s* rs = (const __gm__ U256s*)r_gm;
        __gm__ U256s* hs = (__gm__ U256s*)h_gm;
        __gm__ U256s* ls = (__gm__ U256s*)l_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            Fp12s wn; gm_load_fp12(wn, &ws[base + l]);
            U256s h, r, lv;
            s_sm9_h2_norm_gm(h, msgs + (uint64_t)(base + l) * 32ULL, 32ULL, wn);
            gm_load_u256(r, &rs[base + l]);
            s_fn_sub(lv, r, h);
            gm_store_u256(&hs[base + l], h);
            gm_store_u256(&ls[base + l], lv);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)h_gm, (uint64_t)n * sizeof(U256s));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// Scheme Kernel 6: Vectorized V=512 IBS Verify Finish: w = u*t (Fp12_mul) + H2(M||w) == h (38x faster!)
extern "C" __global__ __aicore__ void k_sm9_ibs_verify_finish_cann(GM_ADDR ok_gm, GM_ADDR u_gm, GM_ADDR t_gm,
                                                                   GM_ADDR msgs_gm, GM_ADDR h_gm,
                                                                   GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    constexpr uint32_t VF_SLOTS = 72u; // PU(0..11), PT(12..23), PWC(24..35), PW(36..71) -> 135 MiB < 192 MiB L2!
    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * VF_SLOTS * FP_ELEMS;

    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf;
    Fp256Engine E; E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, VF_SLOTS, true);
    Sm3Vec512 S; S.bind(E.A, E.B, E.T, E.idx_u256_t, E.idx_u256_aos);

    constexpr uint32_t PU=0, PT=12, PWC=24, PW=36;
    uint32_t n_tiles = n / FP_V;
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        GlobalTensor<uint32_t> gU, gT;
        gU.SetGlobalBuffer(((__gm__ uint32_t*)u_gm) + (uint64_t)base * 96u, FP_V * 96u);
        gT.SetGlobalBuffer(((__gm__ uint32_t*)t_gm) + (uint64_t)base * 96u, FP_V * 96u);
        for (uint32_t q = 0; q < 4u; ++q) {
            DataCopy(t32, gU[(uint64_t)q * 128u * 96u], 128u * 96u);
            pipe_barrier(PIPE_ALL);
            E.unpack_aos_fp12_q_in_t_to_slots(PU, q);
        }
        for (uint32_t c = 0; c < 12u; ++c) v_norm_to_m260(E, PU + c);

        for (uint32_t q = 0; q < 4u; ++q) {
            DataCopy(t32, gT[(uint64_t)q * 128u * 96u], 128u * 96u);
            pipe_barrier(PIPE_ALL);
            E.unpack_aos_fp12_q_in_t_to_slots(PT, q);
        }
        for (uint32_t c = 0; c < 12u; ++c) v_norm_to_m260(E, PT + c);

        // Vectorized Fp12 multiply w = u * t!
        v_fp12_mul(E, PWC, PU, PT, PW);

        // Extract 12 normalized components directly into dead PU slots (0..4.8 = 192 KB) in exact BE order!
        __gm__ uint32_t* w_flat = (__gm__ uint32_t*)core_base;
        for (uint32_t p = 0; p < 12u; ++p) {
            uint32_t c = SM3V_FP12_BE_ORDER[p];
            v_m260_to_norm(E, PWC + c);
            E.extract_slot_to_strided_gm_vec(PWC + c, w_flat + (uint64_t)p * (FP_V * 8u), 0u, true);
        }

        // Vectorized 100%-in-UB SM3 H2(msg32 || w) + compare h2 == h!
        S.run_h2_digests(((const __gm__ uint32_t*)msgs_gm) + (uint64_t)base * 8u, w_flat, true);
        auto h_ub = S.chunked();
        GlobalTensor<uint32_t> gH; gH.SetGlobalBuffer(((__gm__ uint32_t*)h_gm) + (uint64_t)base * 8u, FP_V * 8u);
        DataCopy(h_ub, gH, FP_V * 8u);
        pipe_barrier(PIPE_ALL);

        auto v1 = S.io_raw();
        auto v2_0 = S.V(0), v2_1 = S.V(1);
        auto ok_ub = S.V_save(0).ReinterpretCast<uint8_t>();
        for (uint32_t l = 0; l < FP_V; ++l) {
            uint32_t Ha[10];
            for (uint32_t k = 0; k < 8u; ++k) Ha[k] = v1.GetValue(k * FP_V + l);
            Ha[8] = v2_0.GetValue(l);
            Ha[9] = v2_1.GetValue(l);
            U256s h2, h;
            sm9_ha_to_scalar_s(h2, Ha);
            for (uint32_t w = 0; w < 8u; ++w) h.v[w] = h_ub.GetValue(l * 8u + w);
            ok_ub.SetValue(l, (u256_cmp(h2, h) == 0) ? (uint8_t)1u : (uint8_t)0u);
        }
        pipe_barrier(PIPE_ALL);
        GlobalTensor<uint8_t> gOk; gOk.SetGlobalBuffer(((__gm__ uint8_t*)ok_gm) + base, FP_V);
        DataCopy(gOk, ok_ub, FP_V);
        pipe_barrier(PIPE_ALL);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        sm9_dcache_inv(u_gm);
        uint32_t base = n_tiles * FP_V;
        const __gm__ Fp12s* us = (const __gm__ Fp12s*)u_gm;
        const __gm__ Fp12s* ts = (const __gm__ Fp12s*)t_gm;
        const __gm__ uint8_t* msgs = (const __gm__ uint8_t*)msgs_gm;
        const __gm__ U256s* hs = (const __gm__ U256s*)h_gm;
        __gm__ uint8_t* ok = (__gm__ uint8_t*)ok_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            Fp12s un, tn, um, tm, wm;
            gm_load_fp12(un, &us[base + l]); gm_load_fp12(tn, &ts[base + l]);
            s_fp12_norm_to_m256(um, un); s_fp12_norm_to_m256(tm, tn);
            s_fp12_mul(wm, um, tm);
            U256s h2, h; s_sm9_h2_m256_gm(h2, msgs + (uint64_t)(base + l) * 32ULL, 32ULL, wm);
            gm_load_u256(h, &hs[base + l]);
            ok[base + l] = (u256_cmp(h2, h) == 0) ? 1u : 0u;
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)ok_gm, n > 64u ? n : 64u);
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gF);
    }
}

// Scheme Kernel 7: Vectorized V=512 IBE KDF (32B key, 100%-in-UB SM3, 69x faster!)
extern "C" __global__ __aicore__ void k_sm9_ibe_kdf_32_cann(GM_ADDR key_gm, GM_ADDR c_gm, GM_ADDR w_gm,
                                                            GM_ADDR ids_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    TPipe pipe; TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, idxBuf;
    Sm3Vec512 S; S.init_standalone(pipe, aBuf, bBuf, tBuf, idxBuf);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        S.run_ibe_kdf32(((const __gm__ uint32_t*)c_gm)   + (uint64_t)base * 16u,
                        ((const __gm__ uint32_t*)w_gm)   + (uint64_t)base * 96u,
                        ((const __gm__ uint32_t*)ids_gm) + (uint64_t)base * 8u,
                        ((__gm__ uint32_t*)key_gm)       + (uint64_t)base * 8u);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        sm9_dcache_inv(w_gm);
        uint32_t base = n_tiles * FP_V;
        const __gm__ G1Affs* cs = (const __gm__ G1Affs*)c_gm;
        const __gm__ Fp12s* ws = (const __gm__ Fp12s*)w_gm;
        const __gm__ uint8_t* ids = (const __gm__ uint8_t*)ids_gm;
        __gm__ uint8_t* keys = (__gm__ uint8_t*)key_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            G1Affs C; gm_load_g1(C, &cs[base + l]);
            Fp12s w; gm_load_fp12(w, &ws[base + l]);
            Sm9Sm3Asc st; st.init();
            st.update_u256_be(C.x); st.update_u256_be(C.y);
            st.update_fp12_norm_be(w);
            st.update_gm(ids + (uint64_t)(base + l) * 32ULL, 32ULL);
            uint8_t nz = 0;
            st.finish_kdf_gm(keys + (uint64_t)(base + l) * 32ULL, 32ULL, nz);
        }
        GlobalTensor<uint8_t> gF; gF.SetGlobalBuffer((__gm__ uint8_t*)key_gm, (uint64_t)n * 32ULL);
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

void launch_sm9_h1_32_batch(void* d_out_u256, const void* d_ids32, uint8_t hid,
                            uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_h1_32_batch_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_out_u256, (uint8_t*)d_ids32, hid, n);
}
void launch_sm9_keygen_scalars(void* d_t2_out, const void* d_ids32, uint8_t hid,
                               const void* d_master_k, void* d_l2_ws,
                               uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_keygen_scalars_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_t2_out, (uint8_t*)d_ids32, hid, (uint8_t*)d_master_k, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_g1_add_const(void* d_pts_inout, const void* d_const_pt, void* d_l2_ws,
                             uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_g1_add_const_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_pts_inout, (uint8_t*)d_const_pt, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_g2_add_const(void* d_pts_inout, const void* d_const_pt, void* d_l2_ws,
                             uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_g2_add_const_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_pts_inout, (uint8_t*)d_const_pt, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_h2_32_and_s_scalar(void* d_h_out, void* d_l_out,
                                   const void* d_msgs32, const void* d_w_fp12, const void* d_r_u256,
                                   uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_h2_32_and_s_scalar_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_h_out, (uint8_t*)d_l_out, (uint8_t*)d_msgs32, (uint8_t*)d_w_fp12, (uint8_t*)d_r_u256, n);
}
void launch_sm9_ibs_verify_finish(void* d_ok_u8, const void* d_u_fp12, const void* d_t_fp12,
                                  const void* d_msgs32, const void* d_h_u256, void* d_l2_ws,
                                  uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibs_verify_finish_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_ok_u8, (uint8_t*)d_u_fp12, (uint8_t*)d_t_fp12,
        (uint8_t*)d_msgs32, (uint8_t*)d_h_u256, (uint8_t*)d_l2_ws, n);
}
void launch_sm9_ibe_kdf_32(void* d_key32_out, const void* d_C_g1, const void* d_w_fp12,
                           const void* d_ids32, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibe_kdf_32_cann<<<blk_v512(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_key32_out, (uint8_t*)d_C_g1, (uint8_t*)d_w_fp12, (uint8_t*)d_ids32, n);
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
