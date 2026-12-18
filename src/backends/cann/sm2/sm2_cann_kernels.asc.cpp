#include "kernel_operator.h"
#include "backends/cann/common/fp256_vec.h"
#include "backends/cann/sm2/sm2_cann_internal.h"
#include <cstdint>

using namespace AscendC;
using namespace guomi::cann_vec;
using namespace guomi::cann_math;
using namespace guomi::sm2;

namespace {

// ============================================================================
// Address-Space-Safe __gm__ Word Loaders/Storers & Per-Core L2 Scratch Layout
//   Keeps AIV scalar stack strictly < 8 KB (dav-c220 limit = 32 KB)!
// ============================================================================
__aicore__ inline void gm_load_u256(U256s& dst, const __gm__ U256s* src) {
    const __gm__ uint32_t* p = (const __gm__ uint32_t*)src;
    for (int i = 0; i < 8; ++i) dst.v[i] = p[i];
}
__aicore__ inline void gm_store_u256(__gm__ U256s* dst, const U256s& src) {
    __gm__ uint32_t* p = (__gm__ uint32_t*)dst;
    for (int i = 0; i < 8; ++i) p[i] = src.v[i];
}
__aicore__ inline void gm_load_aff(Sm2Affine& dst, const __gm__ Sm2Affine* src) {
    const __gm__ uint32_t* p = (const __gm__ uint32_t*)src;
    for (int i = 0; i < 8; ++i) { dst.x.v[i] = p[i]; dst.y.v[i] = p[8 + i]; }
}
__aicore__ inline void gm_store_aff(__gm__ Sm2Affine* dst, const Sm2Affine& src) {
    __gm__ uint32_t* p = (__gm__ uint32_t*)dst;
    for (int i = 0; i < 8; ++i) { p[i] = src.x.v[i]; p[8 + i] = src.y.v[i]; }
}
__aicore__ inline void sm2_dcache_inv(GM_ADDR any_ptr) {
    GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer((__gm__ uint8_t*)any_ptr, 64);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(g);
}

// Per-core L2 scratch buffers placed right after FpVec slots in d_l2_ws:
//   Fixed kernels (24 slots): FpVec[0..15] (640 KB) + Scratch (320 KB = 8 slots):
//     [0..16KB)   u0[512]   [16..32KB)  u1[512]   [32..48KB)  u2[512]
//     [48..64KB)  u3[512]   [64..80KB)  u4[512]   [80..96KB)  u5[512]
//     [96..128KB) digits (512*16 int32 = 32 KB)
//     [128..144KB) pref[512]  [144..160KB) inv[512]  [160..176KB) u6[512]
//     [176..180KB) flags[4*512]
//   Unknown/Verify kernels (52 slots): FpVec[0..35] (1440 KB) + Scratch (640 KB = 16 slots):
//     Same 180 KB above + [180..212KB) p_in[512] + [212..244KB) u7/u8 + [256..512KB) aff8[8*512]!
struct Sm2CoreScratch {
    __gm__ U256s*     u[10];      // 10 x 512 U256s (160 KB)
    __gm__ U256s*     pref;       // 512 U256s (16 KB)
    __gm__ U256s*     inv;        // 512 U256s (16 KB)
    __gm__ int32_t*   w16_dig;    // 512 * 16 int32 (32 KB)
    __gm__ int8_t*    w4_dig;     // 512 * 64 int8  (32 KB, aliased with w16_dig)
    __gm__ uint8_t*   fl;         // 8 * 512 uint8  (4 KB)
    __gm__ Sm2Affine* p_in;       // 512 Sm2Affine  (32 KB, UNK only)
    __gm__ Sm2Affine* aff8;       // 8 * 512 Sm2Affine (256 KB, UNK only)

    __aicore__ inline void init(__gm__ uint8_t* base, bool is_unk) {
        for (int i = 0; i < 10; ++i) u[i] = (__gm__ U256s*)(base + (uint64_t)i * 16384ULL);
        pref    = (__gm__ U256s*)(base + 163840ULL);
        inv     = (__gm__ U256s*)(base + 180224ULL);
        w16_dig = (__gm__ int32_t*)(base + 196608ULL);
        w4_dig  = (__gm__ int8_t*)(base + 196608ULL);
        fl      = base + 229376ULL; // 4 KB -> ends at 233,472 B (< 320 KB = 8 slots!)
        p_in    = is_unk ? (__gm__ Sm2Affine*)(base + 245760ULL) : nullptr; // +32 KB = 278,528
        aff8    = is_unk ? (__gm__ Sm2Affine*)(base + 278528ULL) : nullptr; // +256 KB = 540,672 (< 640 KB = 16 slots!)
    }
};

// ============================================================================
// Scalar SM2 Field / Curve Helpers (Mont R = 2^256, ZERO __uint128_t!)
// ============================================================================
struct Sm2JacS {
    U256s X, Y, Z;
    bool inf;
};

static constexpr uint32_t SM2_C264_U32[8] = {
    0x00000100u, 0x00000000u, 0xFFFFFF00u, 0x000000FFu,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000100u
};
static constexpr uint32_t SM2_R260_U32[8] = {
    0x00000010u, 0x00000000u, 0xFFFFFFF0u, 0x0000000Fu,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000010u
};
static constexpr int32_t SM2_B_M260_L[20] = {
    5154, 110, 3247, 1548, 4306, 7515, 3405, 5651, 4985, 6375,
    4337, 5283, 4190, 3082, 5278, 1424, 526, 1133, 8070, 129
};
static constexpr int32_t SM2_N_M260_L[20] = {
    7218, 3468, 7301, 6931, 1925, 5782, 7090, 7972, 4616, 5612,
    4130, 6014, 2643, 4137, 2161, 7896, 61, 329, 3175, 43
};

__aicore__ inline void sm2_fp_add_s(U256s& r, const U256s& a, const U256s& b) { mod_add(r, a, b, SM2_P_U32); }
__aicore__ inline void sm2_fp_sub_s(U256s& r, const U256s& a, const U256s& b) { mod_sub(r, a, b, SM2_P_U32); }
__aicore__ inline void sm2_fp_dbl_s(U256s& r, const U256s& a) { mod_add(r, a, a, SM2_P_U32); }
__aicore__ inline void sm2_fp_tpl_s(U256s& r, const U256s& a) { U256s t; mod_add(t, a, a, SM2_P_U32); mod_add(r, t, a, SM2_P_U32); }
__aicore__ inline void sm2_fp_half_s(U256s& r, const U256s& a) {
    U256s t; u256_copy(t, a);
    uint32_t cy = 0u;
    if (t.v[0] & 1u) {
        U256s pv; for (int i = 0; i < 8; ++i) pv.v[i] = SM2_P_U32[i];
        cy = u256_add_raw(t, t, pv);
    }
    for (int i = 0; i < 7; ++i) r.v[i] = (t.v[i] >> 1) | (t.v[i + 1] << 31);
    r.v[7] = (t.v[7] >> 1) | (cy << 31);
}
__aicore__ inline void sm2_fp_mul_s(U256s& r, const U256s& a, const U256s& b) { mont_mul_s(r, a, b, SM2_P_U32, SM2_P_INV32); }
__aicore__ inline void sm2_fp_sqr_s(U256s& r, const U256s& a) { mont_mul_s(r, a, a, SM2_P_U32, SM2_P_INV32); }
__aicore__ inline void sm2_fp_to_mont_s(U256s& r, const U256s& a) { mont_to_s(r, a, SM2_P_U32, SM2_P_R2_U32, SM2_P_INV32); }
__aicore__ inline void sm2_fp_from_mont_s(U256s& r, const U256s& a) { mont_from_s(r, a, SM2_P_U32, SM2_P_INV32); }
__aicore__ inline void sm2_m256_to_m260_s(U256s& r, const U256s& a) {
    U256s t; u256_copy(t, a);
    sm2_fp_dbl_s(t, t); sm2_fp_dbl_s(t, t); sm2_fp_dbl_s(t, t); sm2_fp_dbl_s(r, t);
}
__aicore__ inline void sm2_m260_to_m256_s(U256s& r, const U256s& a) {
    U256s t; u256_copy(t, a);
    sm2_fp_half_s(t, t); sm2_fp_half_s(t, t); sm2_fp_half_s(t, t); sm2_fp_half_s(r, t);
}

__aicore__ __attribute__((noinline)) void sm2_fp_inv_mont_s(U256s& r, const U256s& a) {
    mont_inv_egcd_s(r, a, SM2_P_U32, SM2_P_R2_U32);
}

// Zero-conversion Montgomery batch inversion directly in Mont-2^260 (SM2_P)!
// Input in[i] = z_i * 2^260 mod P -> Output inv_out[i] = z_i^(-1) * 2^260 mod P (0 if in[i]==0).
__aicore__ __attribute__((noinline)) void sm2_batch_inv_m260_gm(__gm__ U256s* inv_out,
                                                                const __gm__ U256s* in,
                                                                __gm__ U256s* pref,
                                                                __gm__ uint8_t* zf,
                                                                uint32_t count) {
    U256s r260, c264, prev{};
    for (int i = 0; i < 8; ++i) { r260.v[i] = SM2_R260_U32[i]; c264.v[i] = SM2_C264_U32[i]; }
    for (uint32_t i = 0; i < count; ++i) {
        U256s ai; gm_load_u256(ai, &in[i]);
        uint8_t z = u256_is_zero(ai) ? 1u : 0u;
        zf[i] = z;
        const U256s& v = z ? r260 : ai;
        if (i == 0u) u256_copy(prev, v);
        else sm2_fp_mul_s(prev, prev, v);
        gm_store_u256(&pref[i], prev);
    }
    U256s inv_all, cur;
    sm2_fp_inv_mont_s(inv_all, prev);
    sm2_fp_mul_s(cur, inv_all, c264);
    for (int i = (int)count - 1; i >= 1; --i) {
        if (zf[i]) {
            U256s z0{}; u256_zero(z0);
            gm_store_u256(&inv_out[i], z0);
            sm2_fp_mul_s(cur, cur, r260);
        } else {
            U256s p_prev, ai, io;
            gm_load_u256(p_prev, &pref[i - 1]);
            gm_load_u256(ai, &in[i]);
            sm2_fp_mul_s(io, p_prev, cur);
            gm_store_u256(&inv_out[i], io);
            sm2_fp_mul_s(cur, cur, ai);
        }
    }
    if (zf[0]) { U256s z0{}; u256_zero(z0); gm_store_u256(&inv_out[0], z0); }
    else gm_store_u256(&inv_out[0], cur);
}

// Fast 8-lane stack-only Mont-2^260 batch inversion (all inputs guaranteed non-zero by vector tree!)
__aicore__ __attribute__((noinline)) void sm2_batch_inv_m260_8(U256s out[8], const U256s in[8]) {
    U256s pref[8], c264, inv_all, cur;
    for (int i = 0; i < 8; ++i) c264.v[i] = SM2_C264_U32[i];
    u256_copy(pref[0], in[0]);
    for (int i = 1; i < 8; ++i) sm2_fp_mul_s(pref[i], pref[i - 1], in[i]);
    sm2_fp_inv_mont_s(inv_all, pref[7]);
    sm2_fp_mul_s(cur, inv_all, c264);
    for (int i = 7; i >= 1; --i) {
        sm2_fp_mul_s(out[i], pref[i - 1], cur);
        sm2_fp_mul_s(cur, cur, in[i]);
    }
    u256_copy(out[0], cur);
}

__aicore__ inline uint32_t sm2_vec_batch_inv(Fp256Engine& E, uint32_t dst_slot, uint32_t src_slot,
                                             uint32_t tmp0, uint32_t tmp1, uint32_t tmp_p4,
                                             LocalTensor<uint32_t>& m_iszero) {
    U256s p5[8], inv5[8];
    uint32_t any_z = E.vec_batch_inv_tree_fwd(src_slot, tmp0, tmp1, tmp_p4, m_iszero, p5, false);
    sm2_batch_inv_m260_8(inv5, p5);
    E.vec_batch_inv_tree_bwd(dst_slot, tmp0, tmp1, tmp_p4, m_iszero, any_z, inv5, false);
    return any_z;
}

__aicore__ __attribute__((noinline)) void sm2_jac_dbl_s(Sm2JacS& R, const Sm2JacS& P) {
    if (P.inf || u256_is_zero(P.Y)) { R.inf = true; return; }
    U256s delta, gamma, beta, t1, t2, alpha, x3, y3, z3, b4, b8, g2, g8;
    sm2_fp_sqr_s(delta, P.Z);
    sm2_fp_sqr_s(gamma, P.Y);
    sm2_fp_mul_s(beta, P.X, gamma);
    sm2_fp_sub_s(t1, P.X, delta);
    sm2_fp_add_s(t2, P.X, delta);
    sm2_fp_mul_s(alpha, t1, t2);
    sm2_fp_tpl_s(alpha, alpha);
    sm2_fp_dbl_s(b4, beta); sm2_fp_dbl_s(b4, b4);
    sm2_fp_dbl_s(b8, b4);
    sm2_fp_sqr_s(x3, alpha);
    sm2_fp_sub_s(x3, x3, b8);
    sm2_fp_add_s(t1, P.Y, P.Z);
    sm2_fp_sqr_s(z3, t1);
    sm2_fp_sub_s(z3, z3, gamma);
    sm2_fp_sub_s(z3, z3, delta);
    sm2_fp_sub_s(t1, b4, x3);
    sm2_fp_mul_s(t2, alpha, t1);
    sm2_fp_sqr_s(g2, gamma);
    sm2_fp_dbl_s(g8, g2); sm2_fp_dbl_s(g8, g8); sm2_fp_dbl_s(g8, g8);
    sm2_fp_sub_s(y3, t2, g8);
    R.X = x3; R.Y = y3; R.Z = z3; R.inf = false;
}

__aicore__ __attribute__((noinline)) void sm2_jac_madd_s(Sm2JacS& R, const Sm2JacS& P, const U256s& qx, const U256s& qy) {
    if (P.inf) {
        R.X = qx; R.Y = qy;
        for (int i = 0; i < 8; ++i) R.Z.v[i] = SM2_P_R1_U32[i];
        R.inf = false;
        return;
    }
    U256s z1z1, u2, s2, h, r, hh, i4, j, v, x3, y3, z3, t1, t2;
    sm2_fp_sqr_s(z1z1, P.Z);
    sm2_fp_mul_s(u2, qx, z1z1);
    sm2_fp_mul_s(t1, P.Z, z1z1);
    sm2_fp_mul_s(s2, qy, t1);
    sm2_fp_sub_s(h, u2, P.X);
    sm2_fp_sub_s(r, s2, P.Y);
    if (u256_is_zero(h)) {
        if (u256_is_zero(r)) { sm2_jac_dbl_s(R, P); return; }
        R.inf = true; return;
    }
    sm2_fp_sqr_s(hh, h);
    sm2_fp_dbl_s(i4, hh); sm2_fp_dbl_s(i4, i4);
    sm2_fp_mul_s(j, h, i4);
    sm2_fp_dbl_s(r, r);
    sm2_fp_mul_s(v, P.X, i4);
    sm2_fp_sqr_s(x3, r);
    sm2_fp_sub_s(x3, x3, j);
    sm2_fp_dbl_s(t1, v);
    sm2_fp_sub_s(x3, x3, t1);
    sm2_fp_sub_s(t1, v, x3);
    sm2_fp_mul_s(t2, r, t1);
    sm2_fp_mul_s(t1, P.Y, j);
    sm2_fp_dbl_s(t1, t1);
    sm2_fp_sub_s(y3, t2, t1);
    sm2_fp_add_s(t1, P.Z, h);
    sm2_fp_sqr_s(z3, t1);
    sm2_fp_sub_s(z3, z3, z1z1);
    sm2_fp_sub_s(z3, z3, hh);
    R.X = x3; R.Y = y3; R.Z = z3; R.inf = false;
}

__aicore__ __attribute__((noinline)) void sm2_jac_add_s(Sm2JacS& R, const Sm2JacS& P, const Sm2JacS& Q) {
    if (P.inf) { R = Q; return; }
    if (Q.inf) { R = P; return; }
    U256s z1z1, z2z2, u1, u2, s1, s2, h, r, hh, i4, j, v, x3, y3, z3, t1, t2;
    sm2_fp_sqr_s(z1z1, P.Z);
    sm2_fp_sqr_s(z2z2, Q.Z);
    sm2_fp_mul_s(u1, P.X, z2z2);
    sm2_fp_mul_s(u2, Q.X, z1z1);
    sm2_fp_mul_s(t1, Q.Z, z2z2);
    sm2_fp_mul_s(s1, P.Y, t1);
    sm2_fp_mul_s(t2, P.Z, z1z1);
    sm2_fp_mul_s(s2, Q.Y, t2);
    sm2_fp_sub_s(h, u2, u1);
    sm2_fp_sub_s(r, s2, s1);
    if (u256_is_zero(h)) {
        if (u256_is_zero(r)) { sm2_jac_dbl_s(R, P); return; }
        R.inf = true; return;
    }
    sm2_fp_sqr_s(hh, h);
    sm2_fp_dbl_s(i4, hh); sm2_fp_dbl_s(i4, i4);
    sm2_fp_mul_s(j, h, i4);
    sm2_fp_dbl_s(r, r);
    sm2_fp_mul_s(v, u1, i4);
    sm2_fp_sqr_s(x3, r);
    sm2_fp_sub_s(x3, x3, j);
    sm2_fp_dbl_s(t1, v);
    sm2_fp_sub_s(x3, x3, t1);
    sm2_fp_sub_s(t1, v, x3);
    sm2_fp_mul_s(t2, r, t1);
    sm2_fp_mul_s(t1, s1, j);
    sm2_fp_dbl_s(t1, t1);
    sm2_fp_sub_s(y3, t2, t1);
    sm2_fp_add_s(t1, P.Z, Q.Z);
    sm2_fp_sqr_s(z3, t1);
    sm2_fp_sub_s(z3, z3, z1z1);
    sm2_fp_sub_s(z3, z3, z2z2);
    sm2_fp_mul_s(z3, z3, h);
    R.X = x3; R.Y = y3; R.Z = z3; R.inf = false;
}

__aicore__ __attribute__((noinline)) void sm2_scalar_pmul_aff(Sm2Affine& out, const Sm2Affine& P_in, const U256s& k) {
    U256s qx, qy;
    sm2_fp_to_mont_s(qx, P_in.x);
    sm2_fp_to_mont_s(qy, P_in.y);
    Sm2JacS R; R.inf = true;
    for (int bit = 255; bit >= 0; --bit) {
        if (!R.inf) sm2_jac_dbl_s(R, R);
        if ((k.v[bit >> 5] >> (bit & 31)) & 1u) sm2_jac_madd_s(R, R, qx, qy);
    }
    if (R.inf) { u256_zero(out.x); u256_zero(out.y); return; }
    U256s zi, z2, z3, xm, ym;
    sm2_fp_inv_mont_s(zi, R.Z);
    sm2_fp_sqr_s(z2, zi);
    sm2_fp_mul_s(z3, z2, zi);
    sm2_fp_mul_s(xm, R.X, z2);
    sm2_fp_mul_s(ym, R.Y, z3);
    sm2_fp_from_mont_s(out.x, xm);
    sm2_fp_from_mont_s(out.y, ym);
}

__aicore__ __attribute__((noinline)) bool sm2_point_on_curve_normal_s(const U256s& x, const U256s& y) {
    if (!u256_lt_arr(x, SM2_P_U32) || !u256_lt_arr(y, SM2_P_U32)) return false;
    U256s xm, ym, y2, x2, x3, x3t, bm, rhs, diff, b_norm;
    for (int i = 0; i < 8; ++i) b_norm.v[i] = SM2_B_U32[i];
    sm2_fp_to_mont_s(xm, x); sm2_fp_to_mont_s(ym, y); sm2_fp_to_mont_s(bm, b_norm);
    sm2_fp_sqr_s(y2, ym); sm2_fp_sqr_s(x2, xm); sm2_fp_mul_s(x3, x2, xm);
    sm2_fp_tpl_s(x3t, xm); sm2_fp_sub_s(rhs, x3, x3t); sm2_fp_add_s(rhs, rhs, bm);
    sm2_fp_sub_s(diff, y2, rhs);
    return u256_is_zero(diff);
}

static constexpr uint32_t SM2_NHALF_U32[8] = {
    0x9CEAA091u, 0x29DDFA04u, 0x90E30295u, 0xB901EFB5u,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu
};

__aicore__ inline bool sm2_fold_scalar_half_n(U256s& k_out, const U256s& k_in) {
    bool gt = false;
    for (int i = 7; i >= 0; --i) {
        if (k_in.v[i] != SM2_NHALF_U32[i]) { gt = (k_in.v[i] > SM2_NHALF_U32[i]); break; }
    }
    if (gt) {
        U256s nv; for (int i = 0; i < 8; ++i) nv.v[i] = SM2_N_U32[i];
        u256_sub_raw(k_out, nv, k_in);
        return true;
    }
    u256_copy(k_out, k_in);
    return false;
}

__aicore__ inline void sm2_decomp_w16_signed(int32_t d[16], const U256s& kp) {
    int32_t carry = 0;
    for (int w = 0; w < 15; ++w) {
        uint32_t raw = (kp.v[w >> 1] >> ((w & 1) ? 16 : 0)) & 0xFFFFu;
        int32_t v = (int32_t)raw + carry;
        if (v > 32768) { d[w] = v - 65536; carry = 1; }
        else           { d[w] = v; carry = 0; }
    }
    d[15] = (int32_t)((kp.v[7] >> 16) & 0xFFFFu) + carry;
}

__aicore__ inline void sm2_decomp_w4_signed(int8_t d[64], const U256s& kp) {
    int32_t carry = 0;
    for (int w = 0; w < 63; ++w) {
        uint32_t raw = (kp.v[w >> 3] >> ((w & 7) * 4)) & 0xFu;
        int32_t v = (int32_t)raw + carry;
        if (v > 8) { d[w] = (int8_t)(v - 16); carry = 1; }
        else       { d[w] = (int8_t)v; carry = 0; }
    }
    d[63] = (int8_t)((int32_t)((kp.v[7] >> 28) & 0xFu) + carry);
}

// ============================================================================
// Vectorized V = 512 SM2 Curve Primitives (Zero Stack Arrays, __noinline__)
// ============================================================================
static constexpr uint32_t SF_X = 0, SF_Y = 1, SF_ZZ = 2, SF_ZZZ = 3;
static constexpr uint32_t SF_QX = 4, SF_QY = 5, SF_ONE = 6;
static constexpr uint32_t SF_NX = 7, SF_NY = 8, SF_NZZ = 9, SF_NZZZ = 10;
static constexpr uint32_t SF_T0 = 11, SF_T1 = 12, SF_T2 = 13, SF_T3 = 14, SF_T4 = 15;

static constexpr uint32_t SU_X = 0, SU_Y = 1, SU_Z = 2;
static constexpr uint32_t SU_NX = 3, SU_NY = 4, SU_NZ = 5;
static constexpr uint32_t SU_QX = 6, SU_QY = 7, SU_ONE = 8;
static constexpr uint32_t SU_T0 = 9, SU_T1 = 10, SU_T2 = 11, SU_T3 = 12, SU_T4 = 13, SU_T5 = 14;
static constexpr uint32_t SU_P2X = 15;

// In-UB Fused SM2 XYZZ Mixed Add (cuts L2 traffic 42 -> 21 = 2.0x less L2!)
__aicore__ __attribute__((noinline)) void vec_sm2_xyzz_madd(Fp256Engine& E,
                                                            uint32_t sx, uint32_t sy, uint32_t szz, uint32_t szzz,
                                                            uint32_t qx, uint32_t qy,
                                                            uint32_t nx, uint32_t ny, uint32_t nzz, uint32_t nzzz,
                                                            bool x_only) {
    // 1. H = qx*szz - sx -> HH = H^2 -> HHH = H*HH (ZERO intermediate reload of H or HH!)
    E.load_ab(qx, szz); E.sm2_mul_ab_to_a();
    E.sm2_sub_a_by_slot(sx); E.store_a(SF_T0);      // SF_T0 = H; A still holds H!
    E.sm2_sqr_a_no_store();  E.store_a(SF_T2);      // SF_T2 = HH; A still holds HH!
    E.load_b(SF_T0); E.sm2_mul_ab_to_a(); E.store_a(SF_T3); // SF_T3 = HHH!
    // 2. V = sx * HH
    E.sm2_mul(SF_T4, sx, SF_T2);
    // 3. R = qy*szzz - sy -> nx = R^2 - HHH - 2*V (ALL IN-UB!)
    E.load_ab(qy, szzz); E.sm2_mul_ab_to_a();
    E.sm2_sub_a_by_slot(sy);
    if (!x_only) E.store_a(SF_T1);                  // SF_T1 = R (skip store if x_only!); A holds R!
    E.sm2_sqr_a_no_store();                         // A = R^2
    E.sm2_sub_a_by_slot(SF_T3);                     // A = R^2 - HHH
    E.sm2_sub_dbl_a_by_slot(SF_T4);                 // A = R^2 - HHH - 2*V
    E.store_a(nx);
    // 4. nzz = szz * HH
    E.sm2_mul(nzz, szz, SF_T2);
    if (!x_only) {
        // 5. SF_T0 = sy * HHH; ny = R*(V - nx) - sy*HHH (ALL IN-UB!)
        E.sm2_mul(SF_T0, sy, SF_T3);
        E.load_ab(SF_T4, nx); E.sm2_sub_ab_to_a();  // A = V - nx
        E.load_b(SF_T1); E.sm2_mul_ab_to_a();       // A = R*(V - nx)
        E.sm2_sub_a_by_slot(SF_T0); E.store_a(ny);
        E.sm2_mul(nzzz, szzz, SF_T3);
    }
}

// In-UB Fused SM2 Jacobian Doubling (a = -3; safe when ox==ix, oy==iy, oz==iz; 2.14x less L2!)
__aicore__ __attribute__((noinline)) void vec_sm2_jac_dbl(Fp256Engine& E,
                                                          uint32_t ox, uint32_t oy, uint32_t oz,
                                                          uint32_t ix, uint32_t iy, uint32_t iz,
                                                          uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    (void)t4;
    E.load_a(iz); E.sm2_sqr_a_no_store(); E.store_a(t0);        // t0 = Z^2
    E.load_a(iy); E.sm2_sqr_a_no_store(); E.store_a(t1);        // t1 = Y^2; A = Y^2!
    E.load_b(ix); E.sm2_mul_ab_to_a();    E.store_a(t2);        // t2 = X*Y^2
    E.load_ab(ix, t0); E.sm2_sub_ab_to_a(); E.store_a(t3);      // t3 = X - Z^2
    E.load_ab(ix, t0); E.sm2_add_ab_to_a();                     // A = X + Z^2
    E.load_b(t3); E.sm2_mul_ab_to_a(); E.sm2_tpl_a(); E.store_a(t3); // t3 = M = 3*(X-Z^2)*(X+Z^2)
    // oz = (Y + Z)^2 - Y^2 - Z^2 (iz dead after load_ab!)
    E.load_ab(iy, iz); E.sm2_add_ab_to_a();
    E.sm2_sqr_a_no_store();
    E.sm2_sub_a_by_slot(t1);
    E.sm2_sub_a_by_slot(t0); E.store_a(oz);
    // t0 = S = 4*X*Y^2; ox = M^2 - 2*S (ix dead!)
    E.load_a(t2); E.sm2_mul_small_a(4); E.store_a(t0);
    E.load_a(t3); E.sm2_sqr_a_no_store();
    E.sm2_sub_dbl_a_by_slot(t0); E.store_a(ox);
    // t1 = 8*Y^4; oy = M*(S - ox) - 8*Y^4 (iy dead!)
    E.load_a(t1); E.sm2_sqr_a_no_store(); E.sm2_mul_small_a(8); E.store_a(t1);
    E.load_ab(t0, ox); E.sm2_sub_ab_to_a();
    E.load_b(t3); E.sm2_mul_ab_to_a();
    E.sm2_sub_a_by_slot(t1); E.store_a(oy);
}

// In-UB Fused SM2 Jacobian Mixed Add (2.15x less L2!)
__aicore__ __attribute__((noinline)) void vec_sm2_jac_madd(Fp256Engine& E,
                                                           uint32_t ox, uint32_t oy, uint32_t oz,
                                                           uint32_t ix, uint32_t iy, uint32_t iz,
                                                           uint32_t qx, uint32_t qy,
                                                           uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4, uint32_t t5) {
    (void)t5;
    E.load_a(iz); E.sm2_sqr_a_no_store(); E.store_a(t0);        // t0 = Z^2; A = Z^2!
    E.load_b(qx); E.sm2_mul_ab_to_a();
    E.sm2_sub_a_by_slot(ix); E.store_a(t1);                     // t1 = H; A = H!
    E.sm2_sqr_a_no_store(); E.store_a(t3);                      // t3 = HH
    // t2 = r = 2*(qy*Z^3 - iy)
    E.load_ab(iz, t0); E.sm2_mul_ab_to_a();
    E.load_b(qy); E.sm2_mul_ab_to_a();
    E.sm2_sub_a_by_slot(iy); E.sm2_dbl_a(); E.store_a(t2);
    // oz = (Z + H)^2 - Z^2 - HH
    E.load_ab(iz, t1); E.sm2_add_ab_to_a();
    E.sm2_sqr_a_no_store();
    E.sm2_sub_a_by_slot(t0);
    E.sm2_sub_a_by_slot(t3); E.store_a(oz);
    // t4 = I = 4*HH; t3 = J = H*I; t4 = V = ix*I
    E.load_a(t3); E.sm2_mul_small_a(4); E.store_a(t4);          // t4 = I; A = I!
    E.load_b(t1); E.sm2_mul_ab_to_a(); E.store_a(t3);           // t3 = J
    E.load_ab(ix, t4); E.sm2_mul_ab_to_a(); E.store_a(t4);      // t4 = V
    // ox = r^2 - J - 2*V
    E.load_a(t2); E.sm2_sqr_a_no_store();
    E.sm2_sub_a_by_slot(t3);
    E.sm2_sub_dbl_a_by_slot(t4); E.store_a(ox);
    // t0 = 2*iy*J; oy = r*(V - ox) - 2*iy*J
    E.load_ab(iy, t3); E.sm2_mul_ab_to_a(); E.sm2_dbl_a(); E.store_a(t0);
    E.load_ab(t4, ox); E.sm2_sub_ab_to_a();
    E.load_b(t2); E.sm2_mul_ab_to_a();
    E.sm2_sub_a_by_slot(t0); E.store_a(oy);
}

__aicore__ __attribute__((noinline)) void extract_slot_to_gm(Fp256Engine& E, uint32_t slot, __gm__ U256s* dst) {
    E.extract_slot_to_strided_gm_vec(slot, (__gm__ uint32_t*)dst, 0u, false);
    GlobalTensor<uint32_t> gDst; gDst.SetGlobalBuffer((__gm__ uint32_t*)dst, FP_V * 8u);
    DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gDst);
    pipe_barrier(PIPE_ALL);
}

__aicore__ __attribute__((noinline)) void pack_gm_to_slot(Fp256Engine& E, uint32_t slot, const __gm__ U256s* src) {
    E.pack_gm_u256_to_slot(slot, src);
}

// Core V = 512 Fixed-Base XYZZ driver (Mont-2^260, UB k-load + Stack acc_inf + Fast Ping-Pong!)
// Returns non-zero if any lane needs final Y negation (mask written to m_neg_y).
__aicore__ __attribute__((noinline)) uint32_t sm2_core_fixed_xyzz_v512(Fp256Engine& E,
                                                                       Sm2CoreScratch& S,
                                                                       const __gm__ U256s* k_in,
                                                                       const __gm__ Sm2Affine* tbl,
                                                                       bool x_only_last,
                                                                       LocalTensor<uint32_t>& m_nz,
                                                                       LocalTensor<uint32_t>& m_init,
                                                                       LocalTensor<uint32_t>& m_neg,
                                                                       LocalTensor<uint32_t>& m_neg_y,
                                                                       bool k_from_scalar = false) {
    E.set_const(SF_ONE, SM2_P_R1_260_L);
    auto t32 = E.T.ReinterpretCast<uint32_t>();
    // 1-op MTE2 load of all 512 scalars (16 KB) into UB -> zero GM scalar loads!
    GlobalTensor<uint32_t> gK; gK.SetGlobalBuffer((__gm__ uint32_t*)k_in, FP_V * 8u);
    if (k_from_scalar) {
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gK);
        pipe_barrier(PIPE_ALL);
    }
    DataCopy(t32, gK, FP_V * 8u);
    pipe_barrier(PIPE_ALL);

    uint8_t acc_inf[FP_V];
    uint32_t any_neg_y = 0u;
    for (uint32_t l = 0; l < FP_V; ++l) {
        U256s kl, kp;
        for (uint32_t w = 0; w < 8u; ++w) kl.v[w] = t32.GetValue(l * 8u + w);
        bool ny = sm2_fold_scalar_half_n(kp, kl);
        any_neg_y |= ny ? 1u : 0u;
        m_neg_y.SetValue(l, ny ? 0xFFFFFFFFu : 0u);
        int32_t d[16]; sm2_decomp_w16_signed(d, kp);
        for (uint32_t w = 0; w < 16u; ++w) S.w16_dig[w * FP_V + l] = d[w];
        acc_inf[l] = 1u;
    }

    // Start cx in SF_NX so after 15 odd fast-path swaps cx lands directly in SF_X (ZERO end copies!)
    uint32_t cx = SF_NX, cy = SF_NY, czz = SF_NZZ, czzz = SF_NZZZ;
    uint32_t nx = SF_X,  ny = SF_Y,  nzz = SF_ZZ,  nzzz = SF_ZZZ;
    bool all_started = false;
    for (uint32_t win = 0; win < 16u; ++win) {
        uint32_t any_nz = 0u, any_z = 0u, any_init = 0u, any_neg = 0u, rem_inf = 0u;
        GlobalTensor<uint32_t> gWin;
        gWin.SetGlobalBuffer((__gm__ uint32_t*)(tbl + (uint64_t)win * SM2_CANN_WIN_ENTRIES),
                             (uint64_t)SM2_CANN_WIN_ENTRIES * 16u);
        const __gm__ int32_t* wdig = S.w16_dig + win * FP_V;
        if (all_started) {
            // 99.2% fast path: no acc_inf / m_init checks needed!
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

        if (win == 0u) {
            // Unpack directly into (cx, cy): ZERO copy_slots on window 0!
            E.unpack_aos_pair_in_t_to_slots_neg(cx, cy, m_neg, any_neg != 0u, false);
            E.copy_slot(czz, SF_ONE);
            E.copy_slot(czzz, SF_ONE);
            continue;
        }
        E.unpack_aos_pair_in_t_to_slots_neg(SF_QX, SF_QY, m_neg, any_neg != 0u, false);

        bool x_only = (x_only_last && win == 15u);
        vec_sm2_xyzz_madd(E, cx, cy, czz, czzz, SF_QX, SF_QY,
                          nx, ny, nzz, nzzz, x_only);

        if (!any_z && !any_init) {
            // Ping-pong swap: ZERO copy_slots on 99.2% fast path!
            uint32_t t;
            t = cx; cx = nx; nx = t;
            t = cy; cy = ny; ny = t;
            t = czz; czz = nzz; nzz = t;
            t = czzz; czzz = nzzz; nzzz = t;
        } else {
            if (any_init) {
                E.vec_select_m(nx, SF_QX, nx, m_init);
                E.vec_select_m(nzz, SF_ONE, nzz, m_init);
                if (!x_only) {
                    E.vec_select_m(ny, SF_QY, ny, m_init);
                    E.vec_select_m(nzzz, SF_ONE, nzzz, m_init);
                }
            }
            if (any_z) {
                E.vec_select_m(cx, nx, cx, m_nz);
                E.vec_select_m(czz, nzz, czz, m_nz);
                if (!x_only) {
                    E.vec_select_m(cy, ny, cy, m_nz);
                    E.vec_select_m(czzz, nzzz, czzz, m_nz);
                }
            } else {
                uint32_t t;
                t = cx; cx = nx; nx = t;
                t = cy; cy = ny; ny = t;
                t = czz; czz = nzz; nzz = t;
                t = czzz; czzz = nzzz; nzzz = t;
            }
        }
    }
    if (cx != SF_X) {
        E.copy_slot(SF_X, cx);
        E.copy_slot(SF_ZZ, czz);
        if (!x_only_last) {
            E.copy_slot(SF_Y, cy);
            E.copy_slot(SF_ZZZ, czzz);
        }
    }
    return any_neg_y;
}

// Core V = 512 Unknown-Base w=4 Signed Jacobian PMul (Vector Table Build + Tree-Inv + Async MTE2 Gather!)
__aicore__ __attribute__((noinline)) void sm2_core_unknown_jac_v512(Fp256Engine& E,
                                                                    Sm2CoreScratch& S,
                                                                    const __gm__ Sm2Affine* P_in,
                                                                    const __gm__ U256s* k_in,
                                                                    bool p_in_from_scalar,
                                                                    LocalTensor<uint32_t>& m_nz,
                                                                    LocalTensor<uint32_t>& m_init,
                                                                    LocalTensor<uint32_t>& m_neg) {
    E.set_const(SU_ONE, SM2_P_R1_260_L);

    auto t32 = E.T.ReinterpretCast<uint32_t>();
    GlobalTensor<uint32_t> gKin; gKin.SetGlobalBuffer((__gm__ uint32_t*)k_in, FP_V * 8u);
    if (p_in_from_scalar || k_in == S.u[0]) {
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gKin);
        pipe_barrier(PIPE_ALL);
    }
    DataCopy(t32, gKin, FP_V * 8u);
    pipe_barrier(PIPE_ALL);

    uint32_t any_neg_in = 0u;
    for (uint32_t l0 = 0; l0 < FP_V; l0 += 64u) {
        int8_t loc[64][64];
        for (uint32_t j = 0; j < 64u; ++j) {
            uint32_t l = l0 + j;
            U256s kl, kp;
            for (uint32_t w = 0; w < 8u; ++w) kl.v[w] = t32.GetValue(l * 8u + w);
            bool neg = sm2_fold_scalar_half_n(kp, kl);
            any_neg_in |= neg ? 1u : 0u;
            m_neg.SetValue(l, neg ? 0xFFFFFFFFu : 0u);
            int8_t d[64]; sm2_decomp_w4_signed(d, kp);
            for (uint32_t w = 0; w < 64u; ++w) loc[w][j] = d[w];
        }
        for (uint32_t w = 0; w < 64u; ++w) {
            __gm__ int8_t* dw = S.w4_dig + w * FP_V + l0;
            for (uint32_t j = 0; j < 64u; ++j) dw[j] = loc[w][j];
        }
    }
    pipe_barrier(PIPE_ALL);
    if (p_in_from_scalar) {
        GlobalTensor<uint32_t> gP; gP.SetGlobalBuffer((__gm__ uint32_t*)P_in, FP_V * 16u);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gP);
        pipe_barrier(PIPE_ALL);
    }
    // Load P_in[0..511] via 1-op MTE2 + Gather unpack + optional masked Y neg!
    GlobalTensor<uint32_t> gPin; gPin.SetGlobalBuffer((__gm__ uint32_t*)P_in, FP_V * 16u);
    DataCopy(E.T.ReinterpretCast<uint32_t>(), gPin, FP_V * 16u);
    pipe_barrier(PIPE_ALL);
    E.unpack_aos_pair_in_t_to_slots_neg(SU_QX, SU_QY, m_neg, any_neg_in != 0u, false);

    // Convert Q1 to Mont-2^260 & save aff8[0] via 2D strided MTE3 (10 us, ZERO scalar loop!)
    E.sm2_mul_const(SU_QX, SU_QX, SM2_P_R2_260_L);
    E.sm2_mul_const(SU_QY, SU_QY, SM2_P_R2_260_L);
    E.extract_slot_to_strided_gm_vec(SU_QX, (__gm__ uint32_t*)S.aff8,        1u, false);
    E.extract_slot_to_strided_gm_vec(SU_QY, ((__gm__ uint32_t*)S.aff8) + 8u, 1u, false);

    vec_sm2_jac_dbl(E,  SU_P2X + 0,  SU_P2X + 1,  SU_P2X + 2,  SU_QX, SU_QY, SU_ONE, SU_T0, SU_T1, SU_T2, SU_T3, SU_T4);
    vec_sm2_jac_madd(E, SU_P2X + 3,  SU_P2X + 4,  SU_P2X + 5,  SU_P2X + 0,  SU_P2X + 1,  SU_P2X + 2,  SU_QX, SU_QY, SU_T0, SU_T1, SU_T2, SU_T3, SU_T4, SU_T5);
    vec_sm2_jac_dbl(E,  SU_P2X + 6,  SU_P2X + 7,  SU_P2X + 8,  SU_P2X + 0,  SU_P2X + 1,  SU_P2X + 2,  SU_T0, SU_T1, SU_T2, SU_T3, SU_T4);
    vec_sm2_jac_madd(E, SU_P2X + 9,  SU_P2X + 10, SU_P2X + 11, SU_P2X + 6,  SU_P2X + 7,  SU_P2X + 8,  SU_QX, SU_QY, SU_T0, SU_T1, SU_T2, SU_T3, SU_T4, SU_T5);
    vec_sm2_jac_dbl(E,  SU_P2X + 12, SU_P2X + 13, SU_P2X + 14, SU_P2X + 3,  SU_P2X + 4,  SU_P2X + 5,  SU_T0, SU_T1, SU_T2, SU_T3, SU_T4);
    vec_sm2_jac_madd(E, SU_P2X + 15, SU_P2X + 16, SU_P2X + 17, SU_P2X + 12, SU_P2X + 13, SU_P2X + 14, SU_QX, SU_QY, SU_T0, SU_T1, SU_T2, SU_T3, SU_T4, SU_T5);
    vec_sm2_jac_dbl(E,  SU_P2X + 18, SU_P2X + 19, SU_P2X + 20, SU_P2X + 6,  SU_P2X + 7,  SU_P2X + 8,  SU_T0, SU_T1, SU_T2, SU_T3, SU_T4);

    // 6-Level Vector Tree Batch-Inversion of Z2..Z8 (~140 us vs 1,850 us!)
    E.copy_slot(0, SU_P2X + 2);
    for (uint32_t m = 1; m < 7; ++m) E.sm2_mul(m, m - 1, SU_P2X + m * 3 + 2);
    sm2_vec_batch_inv(E, SU_T0, 6, SU_T1, SU_T2, SU_T3, m_nz);

    for (int m = 6; m >= 0; --m) {
        uint32_t sx = SU_P2X + (uint32_t)m * 3u;
        uint32_t sy = sx + 1u;
        uint32_t sz = sx + 2u;
        if (m > 0) {
            E.sm2_mul(SU_T1, (uint32_t)(m - 1), SU_T0);
            E.sm2_mul(SU_T0, SU_T0, sz);
        } else {
            E.copy_slot(SU_T1, SU_T0);
        }
        E.sm2_sqr(SU_T2, SU_T1);
        E.sm2_mul(SU_T3, SU_T2, SU_T1);
        E.sm2_mul(SU_T4, sx, SU_T2);
        E.sm2_mul(SU_T5, sy, SU_T3);
        __gm__ uint32_t* dst_row = (__gm__ uint32_t*)(S.aff8 + (uint64_t)(m + 1) * FP_V);
        E.extract_slot_to_strided_gm_vec(SU_T4, dst_row,      1u, false);
        E.extract_slot_to_strided_gm_vec(SU_T5, dst_row + 8u, 1u, false);
    }

    uint8_t acc_inf[FP_V];
    for (uint32_t l = 0; l < FP_V; ++l) acc_inf[l] = 1u;
    bool all_inf = true;
    bool any_inf_left = true;
    GlobalTensor<uint32_t> gAff8;
    gAff8.SetGlobalBuffer((__gm__ uint32_t*)S.aff8, 8ULL * FP_V * 16u);

    for (int win = 63; win >= 0; --win) {
        if (!all_inf) {
            vec_sm2_jac_dbl(E, SU_X, SU_Y, SU_Z, SU_X, SU_Y, SU_Z, SU_T0, SU_T1, SU_T2, SU_T3, SU_T4);
            vec_sm2_jac_dbl(E, SU_X, SU_Y, SU_Z, SU_X, SU_Y, SU_Z, SU_T0, SU_T1, SU_T2, SU_T3, SU_T4);
            vec_sm2_jac_dbl(E, SU_X, SU_Y, SU_Z, SU_X, SU_Y, SU_Z, SU_T0, SU_T1, SU_T2, SU_T3, SU_T4);
            vec_sm2_jac_dbl(E, SU_X, SU_Y, SU_Z, SU_X, SU_Y, SU_Z, SU_T0, SU_T1, SU_T2, SU_T3, SU_T4);
        }
        uint32_t any_nz = 0u, any_z = 0u, any_init = 0u, any_neg = 0u, rem_inf = 0u;
        const __gm__ int8_t* wdig = S.w4_dig + (uint32_t)win * FP_V;
        for (uint32_t l = 0; l < FP_V; ++l) {
            int32_t d = (int32_t)wdig[l];
            uint32_t nz = (d != 0) ? 1u : 0u;
            any_nz |= nz;
            any_z  |= (nz ^ 1u);
            uint32_t is_neg = (d < 0) ? 1u : 0u;
            any_neg |= is_neg;
            uint32_t mag = (uint32_t)((d == 0) ? 0 : ((d > 0 ? d : -d) - 1));
            DataCopy(t32[l * 16u], gAff8[((uint64_t)mag * FP_V + l) * 16u], 16u);
            m_nz.SetValue(l, nz ? 0xFFFFFFFFu : 0u);
            m_neg.SetValue(l, is_neg ? 0xFFFFFFFFu : 0u);
            if (any_inf_left) {
                uint32_t is_init = (nz && acc_inf[l]) ? 1u : 0u;
                any_init |= is_init;
                m_init.SetValue(l, is_init ? 0xFFFFFFFFu : 0u);
                if (nz) acc_inf[l] = 0u;
                rem_inf |= acc_inf[l];
            }
        }
        if (any_inf_left && rem_inf == 0u) any_inf_left = false;
        pipe_barrier(PIPE_ALL);
        if (!any_nz) continue;

        E.unpack_aos_pair_in_t_to_slots_neg(SU_QX, SU_QY, m_neg, any_neg != 0u, false);

        if (all_inf) {
            E.copy_slot(SU_X, SU_QX);
            E.copy_slot(SU_Y, SU_QY);
            E.copy_slot(SU_Z, SU_ONE);
            all_inf = false;
            continue;
        }

        vec_sm2_jac_madd(E, SU_NX, SU_NY, SU_NZ, SU_X, SU_Y, SU_Z, SU_QX, SU_QY,
                         SU_T0, SU_T1, SU_T2, SU_T3, SU_T4, SU_T5);
        if (any_init) {
            E.vec_select_m(SU_NX, SU_QX,  SU_NX, m_init);
            E.vec_select_m(SU_NY, SU_QY,  SU_NY, m_init);
            E.vec_select_m(SU_NZ, SU_ONE, SU_NZ, m_init);
        }
        if (any_z) {
            E.vec_select_m(SU_X, SU_NX, SU_X, m_nz);
            E.vec_select_m(SU_Y, SU_NY, SU_Y, m_nz);
            E.vec_select_m(SU_Z, SU_NZ, SU_Z, m_nz);
        } else {
            E.copy_slot(SU_X, SU_NX);
            E.copy_slot(SU_Y, SU_NY);
            E.copy_slot(SU_Z, SU_NZ);
        }
    }
}

// Vectorized V = 512 SM2 On-Curve Check: Y^2 == X^3 - 3*X + b (mod P) -> m_on[l] = 0xFFFFFFFF if on curve!
__aicore__ __attribute__((noinline)) void sm2_vec_on_curve_check(Fp256Engine& E,
                                                                 const __gm__ Sm2Affine* pa_in,
                                                                 bool pa_from_scalar,
                                                                 LocalTensor<uint32_t>& m_on) {
    if (pa_from_scalar) {
        GlobalTensor<uint32_t> gP; gP.SetGlobalBuffer((__gm__ uint32_t*)pa_in, FP_V * 16u);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gP);
        pipe_barrier(PIPE_ALL);
    }
    GlobalTensor<uint32_t> gPa; gPa.SetGlobalBuffer((__gm__ uint32_t*)pa_in, FP_V * 16u);
    DataCopy(E.T.ReinterpretCast<uint32_t>(), gPa, FP_V * 16u);
    pipe_barrier(PIPE_ALL);
    E.unpack_aos_pair_in_t_to_slots_neg(0, 1, m_on, false, false);
    E.sm2_mul_const(0, 0, SM2_P_R2_260_L); // xm
    E.sm2_mul_const(1, 1, SM2_P_R2_260_L); // ym
    E.sm2_sqr(2, 0);                       // x^2
    E.sm2_mul(2, 2, 0);                    // x^3
    E.sm2_tpl(3, 0);                       // 3x
    E.sm2_sub(2, 2, 3);                    // x^3 - 3x
    E.set_const(4, SM2_B_M260_L);          // b * R260
    E.sm2_add(2, 2, 4);                    // rhs = x^3 - 3x + b
    E.sm2_sqr(3, 1);                       // y^2
    E.sm2_sub(2, 3, 2);                    // y^2 - rhs
    E.slot_is_zero_mask(2, m_on, false);   // m_on[l] = 0xFFFFFFFF iff y^2 == rhs mod P!
}

// Lightweight Scalar SM3 on AIV
__aicore__ inline uint32_t sm2_sm3_rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

__aicore__ __attribute__((noinline)) void sm2_sm3_compress_s(uint32_t V[8], const uint8_t blk[64]) {
    uint32_t W[68];
    const volatile uint8_t* vb = blk;
    for (int i = 0; i < 16; ++i) {
        W[i] = ((uint32_t)vb[4*i] << 24) | ((uint32_t)vb[4*i+1] << 16) |
               ((uint32_t)vb[4*i+2] << 8) | (uint32_t)vb[4*i+3];
    }
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W[j - 16] ^ W[j - 9] ^ sm2_sm3_rotl(W[j - 3], 15);
        W[j] = (x ^ sm2_sm3_rotl(x, 15) ^ sm2_sm3_rotl(x, 23)) ^ sm2_sm3_rotl(W[j - 13], 7) ^ W[j - 6];
    }
    uint32_t A=V[0], B=V[1], C=V[2], D=V[3], E=V[4], F=V[5], G=V[6], H=V[7];
    for (int j = 0; j < 64; ++j) {
        uint32_t T = (j < 16) ? sm2_sm3_rotl(0x79cc4519u, j) : sm2_sm3_rotl(0x7a879d8au, j & 31);
        uint32_t a12 = sm2_sm3_rotl(A, 12);
        uint32_t SS1 = sm2_sm3_rotl(a12 + E + T, 7);
        uint32_t SS2 = SS1 ^ a12;
        uint32_t FF  = (j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C));
        uint32_t GG  = (j < 16) ? (E ^ F ^ G) : ((E & F) | (~E & G));
        uint32_t TT1 = FF + D + SS2 + (W[j] ^ W[j + 4]);
        uint32_t TT2 = GG + H + SS1 + W[j];
        D = C; C = sm2_sm3_rotl(B, 9); B = A; A = TT1;
        H = G; G = sm2_sm3_rotl(F, 19); F = E;
        E = TT2 ^ sm2_sm3_rotl(TT2, 9) ^ sm2_sm3_rotl(TT2, 17);
    }
    V[0]^=A; V[1]^=B; V[2]^=C; V[3]^=D; V[4]^=E; V[5]^=F; V[6]^=G; V[7]^=H;
}

struct Sm2Sm3Asc {
    uint32_t V[8]; uint8_t blk[64]; int pos; uint64_t total;
    __aicore__ inline void init() {
        V[0]=0x7380166fu; V[1]=0x4914b2b9u; V[2]=0x172442d7u; V[3]=0xda8a0600u;
        V[4]=0xa96f30bcu; V[5]=0x163138aau; V[6]=0xe38dee4du; V[7]=0xb0fb0e4eu;
        pos = 0; total = 0;
    }
    __aicore__ inline void update_byte(uint8_t b) {
        blk[pos++] = b; total += 1ULL;
        if (pos == 64) { sm2_sm3_compress_s(V, blk); pos = 0; }
    }
    __aicore__ inline void update_local(const uint8_t* p, uint64_t len) {
        for (uint64_t i = 0; i < len; ++i) update_byte(p[i]);
    }
    __aicore__ inline void update_gm(const __gm__ uint8_t* p, uint64_t len) {
        for (uint64_t i = 0; i < len; ++i) update_byte(p[i]);
    }
    __aicore__ inline void finish(uint8_t out[32]) {
        uint64_t bitlen = total * 8ULL;
        blk[pos++] = 0x80u;
        if (pos == 64) { sm2_sm3_compress_s(V, blk); pos = 0; }
        if (pos > 56) { while (pos < 64) blk[pos++] = 0; sm2_sm3_compress_s(V, blk); pos = 0; }
        while (pos < 56) blk[pos++] = 0;
        uint32_t bhi = (uint32_t)(bitlen >> 32), blo = (uint32_t)bitlen;
        volatile uint8_t* vb = blk;
        vb[56] = (uint8_t)(bhi >> 24); vb[57] = (uint8_t)(bhi >> 16);
        vb[58] = (uint8_t)(bhi >> 8);  vb[59] = (uint8_t)bhi;
        vb[60] = (uint8_t)(blo >> 24); vb[61] = (uint8_t)(blo >> 16);
        vb[62] = (uint8_t)(blo >> 8);  vb[63] = (uint8_t)blo;
        sm2_sm3_compress_s(V, blk);
        volatile uint8_t* vo = out;
        for (int i = 0; i < 8; ++i) {
            uint32_t w = V[i];
            vo[4*i+0] = (uint8_t)(w >> 24); vo[4*i+1] = (uint8_t)(w >> 16);
            vo[4*i+2] = (uint8_t)(w >> 8);  vo[4*i+3] = (uint8_t)(w);
        }
    }
};

__aicore__ __attribute__((noinline)) uint8_t sm2_verify_finalize_one_s(
    const U256s& tx, const U256s& ty, const U256s& tz,
    const U256s& sx, const U256s& sy, const U256s& szz, const U256s& szzz,
    const U256s& r, const U256s& e) {
    U256s txm, tym, tzm, sxm, sym, szzm, szzzm;
    sm2_m260_to_m256_s(txm, tx); sm2_m260_to_m256_s(tym, ty); sm2_m260_to_m256_s(tzm, tz);
    sm2_m260_to_m256_s(sxm, sx); sm2_m260_to_m256_s(sym, sy);
    sm2_m260_to_m256_s(szzm, szz); sm2_m260_to_m256_s(szzzm, szzz);

    U256s tz2, tz3, u1, u2, s1, s2, h, R, vx, vz2;
    sm2_fp_sqr_s(tz2, tzm); sm2_fp_mul_s(tz3, tz2, tzm);
    sm2_fp_mul_s(u1, txm, szzm); sm2_fp_mul_s(u2, sxm, tz2);
    sm2_fp_mul_s(s1, tym, szzzm); sm2_fp_mul_s(s2, sym, tz3);
    sm2_fp_sub_s(h, u2, u1); sm2_fp_sub_s(R, s2, s1);

    if (u256_is_zero(h)) {
        if (!u256_is_zero(R)) return 0u;
        Sm2JacS tpa{txm, tym, tzm, false}, dbl{};
        sm2_jac_dbl_s(dbl, tpa);
        if (dbl.inf || u256_is_zero(dbl.Z)) return 0u;
        vx = dbl.X; sm2_fp_sqr_s(vz2, dbl.Z);
    } else {
        U256s hh, hhh, t1, t2, r2;
        sm2_fp_sqr_s(hh, h); sm2_fp_mul_s(hhh, hh, h);
        sm2_fp_mul_s(t1, u1, hh); sm2_fp_dbl_s(t1, t1);
        sm2_fp_sqr_s(r2, R);
        sm2_fp_sub_s(vx, r2, hhh); sm2_fp_sub_s(vx, vx, t1);
        sm2_fp_mul_s(t2, tz2, szzm); sm2_fp_mul_s(vz2, t2, hh);
        if (u256_is_zero(vz2)) return 0u;
    }

    U256s e_red = e, zero{}; u256_zero(zero);
    if (!u256_lt_arr(e_red, SM2_N_U32)) mod_add(e_red, e_red, zero, SM2_N_U32);
    U256s x_exp, x_exp_m, rhs, diff;
    mod_sub(x_exp, r, e_red, SM2_N_U32);
    sm2_fp_to_mont_s(x_exp_m, x_exp);
    sm2_fp_mul_s(rhs, x_exp_m, vz2);
    sm2_fp_sub_s(diff, vx, rhs);
    if (u256_is_zero(diff)) return 1u;
    if (u256_lt_arr(x_exp, SM2_P_MINUS_N_U32)) {
        U256s nu, nm; for (int i = 0; i < 8; ++i) nu.v[i] = SM2_N_U32[i];
        sm2_fp_to_mont_s(nm, nu);
        sm2_fp_add_s(x_exp_m, x_exp_m, nm);
        sm2_fp_mul_s(rhs, x_exp_m, vz2);
        sm2_fp_sub_s(diff, vx, rhs);
        return u256_is_zero(diff) ? 1u : 0u;
    }
    return 0u;
}

__aicore__ __attribute__((noinline)) uint8_t sm2_verify_one_scalar(
    const Sm2Affine& pa, const U256s& r, const U256s& s, const U256s& e) {
    bool ok = !u256_is_zero(r) && u256_lt_arr(r, SM2_N_U32) &&
              !u256_is_zero(s) && u256_lt_arr(s, SM2_N_U32) &&
              sm2_point_on_curve_normal_s(pa.x, pa.y);
    U256s t; mod_add(t, r, s, SM2_N_U32);
    if (!ok || u256_is_zero(t)) return 0u;
    U256s gx, gy, paxm, paym, gxm, gym;
    for (int i = 0; i < 8; ++i) { gx.v[i] = SM2_GX_U32[i]; gy.v[i] = SM2_GY_U32[i]; }
    sm2_fp_to_mont_s(paxm, pa.x); sm2_fp_to_mont_s(paym, pa.y);
    sm2_fp_to_mont_s(gxm, gx);    sm2_fp_to_mont_s(gym, gy);
    Sm2JacS tpa; tpa.inf = true;
    Sm2JacS sg;  sg.inf = true;
    for (int bit = 255; bit >= 0; --bit) {
        if (!tpa.inf) sm2_jac_dbl_s(tpa, tpa);
        if ((t.v[bit >> 5] >> (bit & 31)) & 1u) sm2_jac_madd_s(tpa, tpa, paxm, paym);
        if (!sg.inf) sm2_jac_dbl_s(sg, sg);
        if ((s.v[bit >> 5] >> (bit & 31)) & 1u) sm2_jac_madd_s(sg, sg, gxm, gym);
    }
    Sm2JacS V; sm2_jac_add_s(V, tpa, sg);
    if (V.inf || u256_is_zero(V.Z)) return 0u;
    U256s vz2, e_red = e, zero{}; u256_zero(zero);
    if (!u256_lt_arr(e_red, SM2_N_U32)) mod_add(e_red, e_red, zero, SM2_N_U32);
    sm2_fp_sqr_s(vz2, V.Z);
    U256s x_exp, x_exp_m, rhs, diff;
    mod_sub(x_exp, r, e_red, SM2_N_U32);
    sm2_fp_to_mont_s(x_exp_m, x_exp);
    sm2_fp_mul_s(rhs, x_exp_m, vz2);
    sm2_fp_sub_s(diff, V.X, rhs);
    if (u256_is_zero(diff)) return 1u;
    if (u256_lt_arr(x_exp, SM2_P_MINUS_N_U32)) {
        U256s nu, nm; for (int i = 0; i < 8; ++i) nu.v[i] = SM2_N_U32[i];
        sm2_fp_to_mont_s(nm, nu);
        sm2_fp_add_s(x_exp_m, x_exp_m, nm);
        sm2_fp_mul_s(rhs, x_exp_m, vz2);
        sm2_fp_sub_s(diff, V.X, rhs);
        return u256_is_zero(diff) ? 1u : 0u;
    }
    return 0u;
}

} // anonymous namespace

// ============================================================================
// Kernel 1: Build 32 MiB Signed w=16 Table (64-pt tiles -> < 12 KB stack!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm2_build_w16_table_cann(GM_ADDR tbl_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> outBuf;
    pipe.InitBuffer(outBuf, 64u * sizeof(Sm2Affine)); // 4 KB UB
    auto ub_out = outBuf.Get<uint32_t>();
    GlobalTensor<uint32_t> gTbl;
    gTbl.SetGlobalBuffer((__gm__ uint32_t*)tbl_gm, (uint64_t)SM2_CANN_TBL_ENTRIES * 16u);

    Sm2JacS B_aff[16];
    U256s gx, gy;
    for (int i = 0; i < 8; ++i) { gx.v[i] = SM2_GX_U32[i]; gy.v[i] = SM2_GY_U32[i]; }
    sm2_fp_to_mont_s(B_aff[0].X, gx);
    sm2_fp_to_mont_s(B_aff[0].Y, gy);
    for (int i = 0; i < 8; ++i) B_aff[0].Z.v[i] = SM2_P_R1_U32[i];
    B_aff[0].inf = false;

    for (uint32_t w = 1; w < 16u; ++w) {
        Sm2JacS cur = B_aff[w - 1];
        for (int b = 0; b < 16; ++b) sm2_jac_dbl_s(cur, cur);
        U256s zi, z2, z3;
        sm2_fp_inv_mont_s(zi, cur.Z); sm2_fp_sqr_s(z2, zi); sm2_fp_mul_s(z3, z2, zi);
        sm2_fp_mul_s(B_aff[w].X, cur.X, z2);
        sm2_fp_mul_s(B_aff[w].Y, cur.Y, z3);
        for (int i = 0; i < 8; ++i) B_aff[w].Z.v[i] = SM2_P_R1_U32[i];
        B_aff[w].inf = false;
    }

    constexpr uint32_t TILES_PER_WIN = SM2_CANN_WIN_ENTRIES / 64u; // 512
    constexpr uint32_t TOTAL_TILES = SM2_CANN_WIN * TILES_PER_WIN; // 8,192
    for (uint32_t t = bid; t < TOTAL_TILES; t += nblk) {
        uint32_t win = t / TILES_PER_WIN;
        uint32_t sub = t % TILES_PER_WIN;
        uint32_t d_start = sub * 64u + 1u;
        const U256s& bx = B_aff[win].X;
        const U256s& by = B_aff[win].Y;

        Sm2JacS cur; cur.inf = true;
        for (int bit = 15; bit >= 0; --bit) {
            if (!cur.inf) sm2_jac_dbl_s(cur, cur);
            if ((d_start >> bit) & 1u) sm2_jac_madd_s(cur, cur, bx, by);
        }

        U256s xs[64], ys[64], zs[64], pref[64]; // 8 KB total stack!
        for (uint32_t i = 0; i < 64u; ++i) {
            xs[i] = cur.X; ys[i] = cur.Y; zs[i] = cur.Z;
            if (i == 0u) pref[0] = zs[0];
            else sm2_fp_mul_s(pref[i], pref[i - 1], zs[i]);
            if (i + 1u < 64u) sm2_jac_madd_s(cur, cur, bx, by);
        }
        U256s cur_inv;
        sm2_fp_inv_mont_s(cur_inv, pref[63]);
        for (int i = 63; i >= 0; --i) {
            U256s zi;
            if (i > 0) {
                sm2_fp_mul_s(zi, pref[i - 1], cur_inv);
                sm2_fp_mul_s(cur_inv, cur_inv, zs[i]);
            } else {
                zi = cur_inv;
            }
            U256s z2, z3, xm, ym, xn, yn;
            sm2_fp_sqr_s(z2, zi); sm2_fp_mul_s(z3, z2, zi);
            sm2_fp_mul_s(xm, xs[i], z2); sm2_fp_mul_s(ym, ys[i], z3);
            sm2_m256_to_m260_s(xn, xm); sm2_m256_to_m260_s(yn, ym);
            for (int w = 0; w < 8; ++w) {
                ub_out.SetValue((uint32_t)i * 16u + w, xn.v[w]);
                ub_out.SetValue((uint32_t)i * 16u + 8u + w, yn.v[w]);
            }
        }
        pipe_barrier(PIPE_ALL);
        uint64_t out_off = ((uint64_t)win * SM2_CANN_WIN_ENTRIES + (uint64_t)sub * 64u) * 16u;
        DataCopy(gTbl[out_off], ub_out, 64u * 16u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Kernel 2: SM2 Fixed-Base PMul [k]G (V = 512, w = 16 L2 Table, < 4 KB stack!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm2_fixed_pmul_cann(GM_ADDR out_gm, GM_ADDR k_gm,
                                                            GM_ADDR tbl_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();

    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM2_CANN_L2_SLOTS_FIX * FP_ELEMS;
    Sm2CoreScratch S; S.init((__gm__ uint8_t*)(core_base + (uint64_t)16 * FP_ELEMS), false);

    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E;
    E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 16, false);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0]; auto m_init = masks[FP_V]; auto m_neg = masks[2 * FP_V]; auto m_neg_y = masks[3 * FP_V];

    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    const __gm__ Sm2Affine* tbl = (const __gm__ Sm2Affine*)tbl_gm;
    GlobalTensor<uint32_t> gOut;
    gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 16u);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        uint32_t any_neg_y = sm2_core_fixed_xyzz_v512(E, S, &gk[base], tbl, false, m_nz, m_init, m_neg, m_neg_y);

        E.sm2_mul(SF_T0, SF_ZZ, SF_ZZZ);
        sm2_vec_batch_inv(E, SF_T0, SF_T0, SF_T1, SF_T2, SF_T3, m_nz);
        E.sm2_mul_const(SF_T0, SF_T0, FP_ONE_RAW_L);
        E.sm2_mul(SF_T1, SF_T0, SF_ZZZ);
        E.sm2_mul(SF_T2, SF_T0, SF_ZZ);
        E.sm2_mul(SF_NX, SF_X, SF_T1);
        E.sm2_mul(SF_NY, SF_Y, SF_T2);
        if (any_neg_y) E.neg_slot_masked(SF_NY, m_neg_y, false);

        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 16u;
        E.extract_slot_to_strided_gm_vec(SF_NX, dst_tile,      1u, false);
        E.extract_slot_to_strided_gm_vec(SF_NY, dst_tile + 8u, 1u, false);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        Sm2Affine G; for (int i = 0; i < 8; ++i) { G.x.v[i] = SM2_GX_U32[i]; G.y.v[i] = SM2_GY_U32[i]; }
        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t l = 0; l < rem; ++l) {
            U256s kl; gm_load_u256(kl, &gk[base + l]);
            Sm2Affine res; sm2_scalar_pmul_aff(res, G, kl);
            for (int w = 0; w < 8; ++w) {
                ub32.SetValue(l * 16u + w, res.x.v[w]);
                ub32.SetValue(l * 16u + 8u + w, res.y.v[w]);
            }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gOut[(uint64_t)base * 16u], ub32, rem * 16u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Kernel 3: SM2 Batch Sign (V = 512, x-only w=16 XYZZ + Batch Inv + mod n!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm2_sign_batch_cann(GM_ADDR r_gm, GM_ADDR s_gm,
                                                            GM_ADDR e_gm, GM_ADDR k_gm,
                                                            GM_ADDR inv1d_gm, GM_ADDR dA_inv1d_gm,
                                                            GM_ADDR tbl_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();

    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM2_CANN_L2_SLOTS_FIX * FP_ELEMS;
    Sm2CoreScratch S; S.init((__gm__ uint8_t*)(core_base + (uint64_t)16 * FP_ELEMS), false);

    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E;
    E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 16, false);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0]; auto m_init = masks[FP_V]; auto m_neg = masks[2 * FP_V]; auto m_neg_y = masks[3 * FP_V];

    const __gm__ U256s* ge = (const __gm__ U256s*)e_gm;
    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    const __gm__ U256s* ginv = (const __gm__ U256s*)inv1d_gm;
    const __gm__ U256s* gdinv = (const __gm__ U256s*)dA_inv1d_gm;
    const __gm__ Sm2Affine* tbl = (const __gm__ Sm2Affine*)tbl_gm;
    GlobalTensor<uint32_t> gR, gS;
    gR.SetGlobalBuffer((__gm__ uint32_t*)r_gm, (uint64_t)n * 8u);
    gS.SetGlobalBuffer((__gm__ uint32_t*)s_gm, (uint64_t)n * 8u);
    U256s zero{}; u256_zero(zero);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        sm2_core_fixed_xyzz_v512(E, S, &gk[base], tbl, true, m_nz, m_init, m_neg, m_neg_y);

        sm2_vec_batch_inv(E, SF_T0, SF_ZZ, SF_T1, SF_T2, SF_T3, m_nz);
        E.sm2_mul(SF_NX, SF_X, SF_T0);
        E.sm2_mul_const(SF_NX, SF_NX, FP_ONE_RAW_L);
        // Canonicalize x1 in [0, SM2_P-1] -> unpack back to SF_NX, then 100% vectorized mod SM2_N (~65 us vs 600 us!)
        E.extract_slot_to_ub_t_u256(SF_NX, false);
        E.unpack_aos_u256_in_t_to_slot(SF_NX);

        E.set_custom_mod(SM2_N_L, SM2_N4_L, SM2_N_PINV0, 535, 16);
        E.load_strided_gm_to_slot(SF_T0, (const __gm__ uint32_t*)&ge[base],    0u);
        E.load_strided_gm_to_slot(SF_T1, (const __gm__ uint32_t*)&gk[base],    0u);
        E.load_strided_gm_to_slot(SF_T2, (const __gm__ uint32_t*)&ginv[base],  0u);
        E.load_strided_gm_to_slot(SF_T3, (const __gm__ uint32_t*)&gdinv[base], 0u);

        // r = (e + x1) mod n -> direct MTE3 write to r_gm!
        E.sm9_add(SF_T0, SF_T0, SF_NX);
        E.extract_slot_to_strided_gm_vec(SF_T0, ((__gm__ uint32_t*)r_gm) + (uint64_t)base * 8u,
                                         0u, true, FP_V, SM2_N_C256_26);
        // s = 16 * (Mont260(k, inv1d_m256) - Mont260(r, dinv1d_m256)) mod n -> direct MTE3 write to s_gm!
        E.sm9_mul(SF_T4, SF_T1, SF_T2);
        E.sm9_mul(SF_T2, SF_T0, SF_T3);
        E.sm9_sub(SF_T4, SF_T4, SF_T2);
        E.sm9_mul_small(SF_T4, SF_T4, 4);
        E.sm9_mul_small(SF_T4, SF_T4, 4);
        E.extract_slot_to_strided_gm_vec(SF_T4, ((__gm__ uint32_t*)s_gm) + (uint64_t)base * 8u,
                                         0u, true, FP_V, SM2_N_C256_26);

        // Restore SM2_P Q_vec / Q4_vec before next tile!
        if (tile + nblk < n_tiles) {
            E.set_custom_mod(SM2_P2_L, SM2_P18_L, 0, 0, 0);
        }
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        Sm2Affine G; for (int i = 0; i < 8; ++i) { G.x.v[i] = SM2_GX_U32[i]; G.y.v[i] = SM2_GY_U32[i]; }
        auto ubR = E.T.ReinterpretCast<uint32_t>();
        auto ubS = ubR[FP_V * 8u];
        for (uint32_t l = 0; l < rem; ++l) {
            U256s k, e, inv1d, dinv1d;
            gm_load_u256(k, &gk[base + l]); gm_load_u256(e, &ge[base + l]);
            gm_load_u256(inv1d, &ginv[base + l]); gm_load_u256(dinv1d, &gdinv[base + l]);
            Sm2Affine pt; sm2_scalar_pmul_aff(pt, G, k);
            U256s x1 = pt.x;
            if (!u256_lt_arr(e, SM2_N_U32)) mod_add(e, e, zero, SM2_N_U32);
            if (!u256_lt_arr(x1, SM2_N_U32)) mod_add(x1, x1, zero, SM2_N_U32);
            U256s r, t1, t2, s;
            mod_add(r, e, x1, SM2_N_U32);
            mont_mul_s(t1, k, inv1d, SM2_N_U32, SM2_N_INV32);
            mont_mul_s(t2, r, dinv1d, SM2_N_U32, SM2_N_INV32);
            mod_sub(s, t1, t2, SM2_N_U32);
            for (int w = 0; w < 8; ++w) {
                ubR.SetValue(l * 8u + w, r.v[w]);
                ubS.SetValue(l * 8u + w, s.v[w]);
            }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gR[(uint64_t)base * 8u], ubR, rem * 8u);
        DataCopy(gS[(uint64_t)base * 8u], ubS, rem * 8u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Kernel 4: SM2 Unknown-Base PMul [k]P (V = 512, w = 4 Signed Jacobian!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm2_unknown_pmul_cann(GM_ADDR out_gm, GM_ADDR in_gm,
                                                              GM_ADDR k_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(k_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();

    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM2_CANN_L2_SLOTS_UNK * FP_ELEMS;
    Sm2CoreScratch S; S.init((__gm__ uint8_t*)(core_base + (uint64_t)36 * FP_ELEMS), true);

    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E;
    E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 36, false);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0]; auto m_init = masks[FP_V]; auto m_neg = masks[2 * FP_V];

    const __gm__ Sm2Affine* gIn = (const __gm__ Sm2Affine*)in_gm;
    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    GlobalTensor<uint32_t> gOut;
    gOut.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (uint64_t)n * 16u);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        sm2_core_unknown_jac_v512(E, S, &gIn[base], &gk[base], false, m_nz, m_init, m_neg);

        sm2_vec_batch_inv(E, SU_T0, SU_Z, SU_T1, SU_T2, SU_T3, m_nz);
        E.sm2_sqr(SU_T1, SU_T0);
        E.sm2_mul_const(SU_T1, SU_T1, FP_ONE_RAW_L);
        E.sm2_mul(SU_T2, SU_T1, SU_T0);
        E.sm2_mul(SU_NX, SU_X, SU_T1);
        E.sm2_mul(SU_NY, SU_Y, SU_T2);

        __gm__ uint32_t* dst_tile = ((__gm__ uint32_t*)out_gm) + (uint64_t)base * 16u;
        E.extract_slot_to_strided_gm_vec(SU_NX, dst_tile,      1u, false);
        E.extract_slot_to_strided_gm_vec(SU_NY, dst_tile + 8u, 1u, false);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        auto ub32 = E.T.ReinterpretCast<uint32_t>();
        for (uint32_t l = 0; l < rem; ++l) {
            Sm2Affine pin; U256s kl;
            gm_load_aff(pin, &gIn[base + l]); gm_load_u256(kl, &gk[base + l]);
            Sm2Affine res; sm2_scalar_pmul_aff(res, pin, kl);
            for (int w = 0; w < 8; ++w) {
                ub32.SetValue(l * 16u + w, res.x.v[w]);
                ub32.SetValue(l * 16u + 8u + w, res.y.v[w]);
            }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gOut[(uint64_t)base * 16u], ub32, rem * 16u);
        pipe_barrier(PIPE_ALL);
    }
}

// ============================================================================
// Kernel 5: SM2 Batch Zero-Inversion Verify (V = 512, [t]PA + [s]G!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm2_verify_batch_cann(GM_ADDR ok_gm, GM_ADDR PA_gm,
                                                              GM_ADDR r_gm, GM_ADDR s_gm, GM_ADDR e_gm,
                                                              GM_ADDR tbl_gm, GM_ADDR l2_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(r_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();

    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM2_CANN_L2_SLOTS_UNK * FP_ELEMS;
    Sm2CoreScratch S; S.init((__gm__ uint8_t*)(core_base + (uint64_t)36 * FP_ELEMS), true);

    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E;
    E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 36, false);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0]; auto m_init = masks[FP_V]; auto m_neg = masks[2 * FP_V]; auto m_neg_y = masks[3 * FP_V];

    const __gm__ Sm2Affine* gPA = (const __gm__ Sm2Affine*)PA_gm;
    const __gm__ U256s* gr = (const __gm__ U256s*)r_gm;
    const __gm__ U256s* gs = (const __gm__ U256s*)s_gm;
    const __gm__ U256s* ge = (const __gm__ U256s*)e_gm;
    const __gm__ Sm2Affine* tbl = (const __gm__ Sm2Affine*)tbl_gm;
    GlobalTensor<uint8_t> gOk;
    gOk.SetGlobalBuffer((__gm__ uint8_t*)ok_gm, n);

    Sm2Affine G; for (int i = 0; i < 8; ++i) { G.x.v[i] = SM2_GX_U32[i]; G.y.v[i] = SM2_GY_U32[i]; }
    U256s one = {{1u,0,0,0,0,0,0,0}}, zero{}; u256_zero(zero);

    uint32_t n_tiles = n / FP_V;
    for (uint32_t tile = bid; tile < n_tiles; tile += nblk) {
        uint32_t base = tile * FP_V;
        __gm__ uint8_t* pre_ok = S.fl + 2048u;
        __gm__ uint8_t* lt_pmn = S.fl + 2560u;
        // 1. Vectorized On-Curve Check on gPA[base..base+511] (~65 us vs 2,500 us!)
        sm2_vec_on_curve_check(E, &gPA[base], false, m_nz);
        uint32_t any_lt_pmn = 0u;
        for (uint32_t l = 0; l < FP_V; ++l) {
            Sm2Affine pa; U256s r, s, e;
            gm_load_aff(pa, &gPA[base + l]);
            gm_load_u256(r, &gr[base + l]); gm_load_u256(s, &gs[base + l]); gm_load_u256(e, &ge[base + l]);
            bool ok = !u256_is_zero(r) && u256_lt_arr(r, SM2_N_U32) &&
                      !u256_is_zero(s) && u256_lt_arr(s, SM2_N_U32) &&
                      u256_lt_arr(pa.x, SM2_P_U32) && u256_lt_arr(pa.y, SM2_P_U32) &&
                      (m_nz.GetValue(l) != 0u);
            U256s t; mod_add(t, r, s, SM2_N_U32);
            if (u256_is_zero(t)) ok = false;
            pre_ok[l] = ok ? 1u : 0u;
            if (ok) { gm_store_aff(&S.p_in[l], pa); gm_store_u256(&S.u[0][l], t); gm_store_u256(&S.u[1][l], s); }
            else    { gm_store_aff(&S.p_in[l], G);  gm_store_u256(&S.u[0][l], one); gm_store_u256(&S.u[1][l], one); }
            // Precompute x_exp = (r - e mod n) mod n into S.u[9]!
            if (!u256_lt_arr(e, SM2_N_U32)) mod_add(e, e, zero, SM2_N_U32);
            U256s x_exp; mod_sub(x_exp, r, e, SM2_N_U32);
            gm_store_u256(&S.u[9][l], x_exp);
            uint8_t lp = u256_lt_arr(x_exp, SM2_P_MINUS_N_U32) ? 1u : 0u;
            lt_pmn[l] = lp; any_lt_pmn |= lp;
        }

        // 2. [t]PA -> save in high slots 20, 21, 22 (ZERO extract/pack!)
        sm2_core_unknown_jac_v512(E, S, S.p_in, S.u[0], true, m_nz, m_init, m_neg);
        E.copy_slot(20, SU_X); E.copy_slot(21, SU_Y); E.copy_slot(22, SU_Z);

        // 3. [s]G -> slots 0..3 + vector masked neg on SF_Y!
        uint32_t any_neg_y = sm2_core_fixed_xyzz_v512(E, S, S.u[1], tbl, false, m_nz, m_init, m_neg, m_neg_y, true);
        if (any_neg_y) E.neg_slot_masked(SF_Y, m_neg_y, false);

        // 4. Vectorized Zero-Inversion Finalize: V = [t]PA + [s]G, check V.X == x_exp * V.Z^2!
        E.sm2_sqr(23, 22);                     // tz2
        E.sm2_mul(24, 23, 22);                 // tz3
        E.sm2_mul(25, 20, SF_ZZ);              // u1 = tx * szz
        E.sm2_mul(26, SF_X, 23);               // u2 = sx * tz2
        E.sm2_mul(27, 21, SF_ZZZ);             // s1 = ty * szzz
        E.sm2_mul(28, SF_Y, 24);               // s2 = sy * tz3
        E.sm2_sub(29, 26, 25);                 // h = u2 - u1
        E.sm2_sub(30, 28, 27);                 // R = s2 - s1
        uint32_t any_h0 = E.slot_is_zero_mask(29, m_nz, false); // m_nz = m_h0
        E.sm2_sqr(31, 29);                     // hh
        E.sm2_mul(32, 31, 29);                 // hhh
        E.sm2_mul(33, 25, 31); E.sm2_dbl(33, 33); // t1 = 2 * u1 * hh
        E.sm2_sqr(34, 30);                     // r2
        E.sm2_sub(4, 34, 32); E.sm2_sub(4, 4, 33); // vx
        E.sm2_mul(33, 23, SF_ZZ); E.sm2_mul(5, 33, 31); // vz2 = tz2 * szz * hh
        E.slot_is_zero_mask(5, m_init, false); // m_init = m_vz0
        E.pack_gm_u256_to_slot(6, S.u[9]);
        E.sm2_mul_const(6, 6, SM2_P_R2_260_L); // x_exp_m
        E.sm2_mul(7, 6, 5); E.sm2_sub(7, 4, 7);
        E.slot_is_zero_mask(7, m_neg, false);  // m_neg = m_eq1
        if (any_lt_pmn) {
            E.set_const(8, SM2_N_M260_L);
            E.sm2_add(6, 6, 8);
            E.sm2_mul(7, 6, 5); E.sm2_sub(7, 4, 7);
            E.slot_is_zero_mask(7, m_neg_y, false); // m_neg_y = m_eq2
        }
        if (any_h0) {
            extract_slot_to_gm(E, 20, S.u[2]); extract_slot_to_gm(E, 21, S.u[3]); extract_slot_to_gm(E, 22, S.u[4]);
            extract_slot_to_gm(E, SF_X, S.u[5]); extract_slot_to_gm(E, SF_Y, S.u[6]);
            extract_slot_to_gm(E, SF_ZZ, S.u[7]); extract_slot_to_gm(E, SF_ZZZ, S.u[8]);
        }

        auto ub_ok = E.T.ReinterpretCast<uint8_t>();
        for (uint32_t l = 0; l < FP_V; ++l) {
            if (!pre_ok[l]) { ub_ok.SetValue(l, (uint8_t)0u); continue; }
            if (any_h0 && m_nz.GetValue(l) != 0u) {
                U256s tx, ty, tz, sx, sy, szz, szzz, r, e;
                gm_load_u256(tx, &S.u[2][l]); gm_load_u256(ty, &S.u[3][l]); gm_load_u256(tz, &S.u[4][l]);
                gm_load_u256(sx, &S.u[5][l]); gm_load_u256(sy, &S.u[6][l]);
                gm_load_u256(szz, &S.u[7][l]); gm_load_u256(szzz, &S.u[8][l]);
                gm_load_u256(r, &gr[base + l]); gm_load_u256(e, &ge[base + l]);
                ub_ok.SetValue(l, sm2_verify_finalize_one_s(tx, ty, tz, sx, sy, szz, szzz, r, e));
            } else {
                bool ok_l = (m_init.GetValue(l) == 0u) &&
                            ((m_neg.GetValue(l) != 0u) || (any_lt_pmn && lt_pmn[l] && m_neg_y.GetValue(l) != 0u));
                ub_ok.SetValue(l, ok_l ? (uint8_t)1u : (uint8_t)0u);
            }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gOk[base], ub_ok, FP_V);
        pipe_barrier(PIPE_ALL);
    }

    uint32_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0u) {
        uint32_t base = n_tiles * FP_V;
        __gm__ uint8_t* ok_raw = (__gm__ uint8_t*)ok_gm;
        for (uint32_t l = 0; l < rem; ++l) {
            Sm2Affine pa; U256s r, s, e;
            gm_load_aff(pa, &gPA[base + l]);
            gm_load_u256(r, &gr[base + l]); gm_load_u256(s, &gs[base + l]); gm_load_u256(e, &ge[base + l]);
            ok_raw[base + l] = sm2_verify_one_scalar(pa, r, s, e);
        }
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gOk);
    }
}

// ============================================================================
// Helper Kernels for Benchmark Setup & Direct Verification
// ============================================================================
extern "C" __global__ __aicore__ void k_sm2_fill_scalars_cann(GM_ADDR out_gm, uint32_t n, uint64_t seed, int for_privkey) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();
    uint32_t pairs = (n + 1u) / 2u;
    uint32_t p_per = (pairs + nblk - 1u) / nblk;
    uint32_t start = bid * p_per * 2u;
    uint32_t end = start + p_per * 2u;
    if (end > n) end = n;
    __gm__ U256s* out = (__gm__ U256s*)out_gm;
    for (uint32_t i = start; i < end; ++i) {
        uint64_t st = seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
        U256s v{};
        for (int attempt = 0; attempt < 16; ++attempt) {
            for (int w = 0; w < 8; ++w) {
                st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                v.v[w] = (uint32_t)((st * 2685821657736338717ULL) >> 32);
            }
            bool ok = !u256_is_zero(v) && (for_privkey ? u256_lt_arr(v, SM2_NM1_U32) : u256_lt_arr(v, SM2_N_U32));
            if (ok) break;
        }
        gm_store_u256(&out[i], v);
    }
    GlobalTensor<uint8_t> g; g.SetGlobalBuffer((__gm__ uint8_t*)out_gm, (uint64_t)n * sizeof(U256s));
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(g);
}

extern "C" __global__ __aicore__ void k_sm2_prep_sign_params_cann(GM_ADDR inv1d_gm, GM_ADDR dA_inv1d_gm,
                                                                  GM_ADDR priv_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(priv_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();
    uint32_t pairs = (n + 1u) / 2u;
    uint32_t p_per = (pairs + nblk - 1u) / nblk;
    uint32_t start = bid * p_per * 2u;
    uint32_t end = start + p_per * 2u;
    if (end > n) end = n;

    const __gm__ U256s* gp = (const __gm__ U256s*)priv_gm;
    __gm__ U256s* ginv = (__gm__ U256s*)inv1d_gm;
    __gm__ U256s* gdinv = (__gm__ U256s*)dA_inv1d_gm;
    U256s one = {{1u,0,0,0,0,0,0,0}};

    for (uint32_t chunk = start; chunk < end; chunk += 64u) {
        uint32_t cnt = (end - chunk < 64u) ? (end - chunk) : 64u;
        U256s d_arr[64], d1_m[64], pref[64]; // 6 KB stack!
        for (uint32_t i = 0; i < cnt; ++i) {
            gm_load_u256(d_arr[i], &gp[chunk + i]);
            U256s d1; mod_add(d1, d_arr[i], one, SM2_N_U32);
            mont_to_s(d1_m[i], d1, SM2_N_U32, SM2_N_R2_U32, SM2_N_INV32);
            if (i == 0) pref[0] = d1_m[0];
            else mont_mul_s(pref[i], pref[i - 1], d1_m[i], SM2_N_U32, SM2_N_INV32);
        }
        U256s cur_inv;
        mont_inv_fermat_s(cur_inv, pref[cnt - 1], SM2_N_U32, SM2_N_R1_U32, SM2_N_INV32);
        for (int i = (int)cnt - 1; i >= 0; --i) {
            U256s inv1d_R;
            if (i > 0) {
                mont_mul_s(inv1d_R, pref[i - 1], cur_inv, SM2_N_U32, SM2_N_INV32);
                mont_mul_s(cur_inv, cur_inv, d1_m[i], SM2_N_U32, SM2_N_INV32);
            } else {
                inv1d_R = cur_inv;
            }
            U256s dA_R, dA_inv1d_R;
            mont_to_s(dA_R, d_arr[i], SM2_N_U32, SM2_N_R2_U32, SM2_N_INV32);
            mont_mul_s(dA_inv1d_R, dA_R, inv1d_R, SM2_N_U32, SM2_N_INV32);
            gm_store_u256(&ginv[chunk + (uint32_t)i], inv1d_R);
            gm_store_u256(&gdinv[chunk + (uint32_t)i], dA_inv1d_R);
        }
    }
    GlobalTensor<uint8_t> g1; g1.SetGlobalBuffer((__gm__ uint8_t*)inv1d_gm, (uint64_t)n * sizeof(U256s));
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(g1);
}

extern "C" __global__ __aicore__ void k_sm2_ref_pmul_cann(GM_ADDR out_gm, GM_ADDR in_gm_or_null,
                                                          GM_ADDR k_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm2_dcache_inv(k_gm);
    __gm__ Sm2Affine* out = (__gm__ Sm2Affine*)out_gm;
    const __gm__ Sm2Affine* in_pts = (const __gm__ Sm2Affine*)in_gm_or_null;
    const __gm__ U256s* gk = (const __gm__ U256s*)k_gm;
    Sm2Affine G; for (int i = 0; i < 8; ++i) { G.x.v[i] = SM2_GX_U32[i]; G.y.v[i] = SM2_GY_U32[i]; }
    for (uint32_t i = 0; i < n; ++i) {
        Sm2Affine base;
        if (in_pts != nullptr) gm_load_aff(base, &in_pts[i]);
        else base = G;
        U256s ki; gm_load_u256(ki, &gk[i]);
        Sm2Affine res; sm2_scalar_pmul_aff(res, base, ki);
        gm_store_aff(&out[i], res);
    }
    GlobalTensor<uint8_t> g; g.SetGlobalBuffer((__gm__ uint8_t*)out_gm, (uint64_t)n * sizeof(Sm2Affine));
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(g);
}

// ============================================================================
// Public Wire-Format API Kernels (GB/T 32918.2 BE Byte Encodings)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm2_msg_digest_cann(GM_ADDR pub64_gm,
                                                            GM_ADDR ids_gm, GM_ADDR ioff_gm, GM_ADDR ilen_gm,
                                                            GM_ADDR msgs_gm, GM_ADDR moff_gm, GM_ADDR mlen_gm,
                                                            GM_ADDR dgst32_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(pub64_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();
    uint64_t pairs = (n + 1ULL) / 2ULL;
    uint64_t p_per = (pairs + nblk - 1ULL) / nblk;
    uint64_t start = (uint64_t)bid * p_per * 2ULL;
    uint64_t end = start + p_per * 2ULL;
    if (end > n) end = n;

    static const uint8_t ZA_PARAMS[128] = {
        0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
        0xFF,0xFF,0xFF,0xFF,0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFC,
        0x28,0xE9,0xFA,0x9E,0x9D,0x9F,0x5E,0x34,0x4D,0x5A,0x9E,0x4B,0xCF,0x65,0x09,0xA7,
        0xF3,0x97,0x89,0xF5,0x15,0xAB,0x8F,0x92,0xDD,0xBC,0xBD,0x41,0x4D,0x94,0x0E,0x93,
        0x32,0xC4,0xAE,0x2C,0x1F,0x19,0x81,0x19,0x5F,0x99,0x04,0x46,0x6A,0x39,0xC9,0x94,
        0x8F,0xE3,0x0B,0xBF,0xF2,0x66,0x0B,0xE1,0x71,0x5A,0x45,0x89,0x33,0x4C,0x74,0xC7,
        0xBC,0x37,0x36,0xA2,0xF4,0xF6,0x77,0x9C,0x59,0xBD,0xCE,0xE3,0x6B,0x69,0x21,0x53,
        0xD0,0xA9,0x87,0x7C,0xC6,0x2A,0x47,0x40,0x02,0xDF,0x32,0xE5,0x21,0x39,0xF0,0xA0
    };

    const __gm__ uint8_t* pub64 = (const __gm__ uint8_t*)pub64_gm;
    const __gm__ uint8_t* ids   = (const __gm__ uint8_t*)ids_gm;
    const __gm__ uint64_t* ioff = (const __gm__ uint64_t*)ioff_gm;
    const __gm__ uint64_t* ilen = (const __gm__ uint64_t*)ilen_gm;
    const __gm__ uint8_t* msgs  = (const __gm__ uint8_t*)msgs_gm;
    const __gm__ uint64_t* moff = (const __gm__ uint64_t*)moff_gm;
    const __gm__ uint64_t* mlen = (const __gm__ uint64_t*)mlen_gm;
    __gm__ uint8_t* dgst32      = (__gm__ uint8_t*)dgst32_gm;

    for (uint64_t idx = start; idx < end; ++idx) {
        uint64_t il = ilen[idx];
        uint16_t entla = (uint16_t)(il * 8u);
        Sm2Sm3Asc st;
        st.init();
        st.update_byte((uint8_t)(entla >> 8));
        st.update_byte((uint8_t)(entla & 0xFFu));
        if (il > 0) st.update_gm(ids + ioff[idx], il);
        st.update_local(ZA_PARAMS, 128);
        st.update_gm(pub64 + idx * 64ULL, 64);
        uint8_t za[32]; st.finish(za);
        st.init();
        st.update_local(za, 32);
        uint64_t ml = mlen[idx];
        if (ml > 0) st.update_gm(msgs + moff[idx], ml);
        uint8_t dg[32]; st.finish(dg);
        for (int b = 0; b < 32; ++b) dgst32[idx * 32ULL + b] = dg[b];
    }
    GlobalTensor<uint8_t> g; g.SetGlobalBuffer(dgst32, n * 32ULL);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(g);
}

extern "C" __global__ __aicore__ void k_sm2_pubkey_api_cann(GM_ADDR priv32_gm, GM_ADDR pub64_gm,
                                                            GM_ADDR err_gm, GM_ADDR tbl_gm,
                                                            GM_ADDR l2_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(priv32_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();

    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM2_CANN_L2_SLOTS_FIX * FP_ELEMS;
    Sm2CoreScratch S; S.init((__gm__ uint8_t*)(core_base + (uint64_t)16 * FP_ELEMS), false);

    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E;
    E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 16, false);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0]; auto m_init = masks[FP_V]; auto m_neg = masks[2 * FP_V]; auto m_neg_y = masks[3 * FP_V];

    const __gm__ uint8_t* priv32 = (const __gm__ uint8_t*)priv32_gm;
    __gm__ uint8_t* pub64 = (__gm__ uint8_t*)pub64_gm;
    __gm__ int32_t* err_arr = (__gm__ int32_t*)err_gm;
    const __gm__ Sm2Affine* tbl = (const __gm__ Sm2Affine*)tbl_gm;
    U256s one = {{1u,0,0,0,0,0,0,0}};

    int32_t local_err = 0;
    uint64_t n_tiles = n / FP_V;
    GlobalTensor<uint8_t> gPub; gPub.SetGlobalBuffer(pub64, n * 64ULL);

    for (uint64_t tile = bid; tile < n_tiles; tile += nblk) {
        uint64_t base = tile * FP_V;
        for (uint32_t l = 0; l < FP_V; ++l) {
            uint8_t buf[32];
            for (int b = 0; b < 32; ++b) buf[b] = priv32[(base + l) * 32ULL + b];
            U256s d; u256_from_be(d, buf);
            if (u256_is_zero(d) || !u256_lt_arr(d, SM2_NM1_U32)) { local_err = 1; gm_store_u256(&S.u[0][l], one); }
            else gm_store_u256(&S.u[0][l], d);
        }
        uint32_t any_neg_y = sm2_core_fixed_xyzz_v512(E, S, S.u[0], tbl, false, m_nz, m_init, m_neg, m_neg_y, true);
        E.sm2_mul(SF_T0, SF_ZZ, SF_ZZZ);
        sm2_vec_batch_inv(E, SF_T0, SF_T0, SF_T1, SF_T2, SF_T3, m_nz);
        E.sm2_mul_const(SF_T0, SF_T0, FP_ONE_RAW_L);
        E.sm2_mul(SF_T1, SF_T0, SF_ZZZ);
        E.sm2_mul(SF_T2, SF_T0, SF_ZZ);
        E.sm2_mul(SF_NX, SF_X, SF_T1);
        E.sm2_mul(SF_NY, SF_Y, SF_T2);
        if (any_neg_y) E.neg_slot_masked(SF_NY, m_neg_y, false);
        extract_slot_to_gm(E, SF_NX, S.u[1]);
        extract_slot_to_gm(E, SF_NY, S.u[2]);
        auto ub8 = E.T.ReinterpretCast<uint8_t>();
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s xo, yo; gm_load_u256(xo, &S.u[1][l]); gm_load_u256(yo, &S.u[2][l]);
            uint8_t bx[32], by[32]; u256_to_be(bx, xo); u256_to_be(by, yo);
            for (int b = 0; b < 32; ++b) {
                ub8.SetValue(l * 64u + b, bx[b]);
                ub8.SetValue(l * 64u + 32u + b, by[b]);
            }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gPub[base * 64ULL], ub8, FP_V * 64u);
        pipe_barrier(PIPE_ALL);
    }

    uint64_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0ULL) {
        uint64_t base = n_tiles * FP_V;
        Sm2Affine G; for (int i = 0; i < 8; ++i) { G.x.v[i] = SM2_GX_U32[i]; G.y.v[i] = SM2_GY_U32[i]; }
        for (uint64_t l = 0; l < rem; ++l) {
            uint8_t buf[32];
            for (int b = 0; b < 32; ++b) buf[b] = priv32[(base + l) * 32ULL + b];
            U256s d; u256_from_be(d, buf);
            if (u256_is_zero(d) || !u256_lt_arr(d, SM2_NM1_U32)) { local_err = 1; continue; }
            Sm2Affine pt; sm2_scalar_pmul_aff(pt, G, d);
            uint8_t bx[32], by[32]; u256_to_be(bx, pt.x); u256_to_be(by, pt.y);
            for (int b = 0; b < 32; ++b) {
                pub64[(base + l) * 64ULL + b] = bx[b];
                pub64[(base + l) * 64ULL + 32u + b] = by[b];
            }
        }
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gPub);
    }
    err_arr[bid * 16u] = local_err;
    GlobalTensor<int32_t> gErr; gErr.SetGlobalBuffer(err_arr, (uint64_t)nblk * 16u);
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(gErr);
}

extern "C" __global__ __aicore__ void k_sm2_sign_api_cann(GM_ADDR priv32_gm, GM_ADDR dgst32_gm,
                                                          GM_ADDR k32_gm, GM_ADDR sig64_gm,
                                                          GM_ADDR retry_gm, GM_ADDR tbl_gm,
                                                          GM_ADDR l2_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(retry_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();

    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM2_CANN_L2_SLOTS_FIX * FP_ELEMS;
    Sm2CoreScratch S; S.init((__gm__ uint8_t*)(core_base + (uint64_t)16 * FP_ELEMS), false);

    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E;
    E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 16, false);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0]; auto m_init = masks[FP_V]; auto m_neg = masks[2 * FP_V]; auto m_neg_y = masks[3 * FP_V];

    const __gm__ uint8_t* priv32 = (const __gm__ uint8_t*)priv32_gm;
    const __gm__ uint8_t* dgst32 = (const __gm__ uint8_t*)dgst32_gm;
    const __gm__ uint8_t* k32    = (const __gm__ uint8_t*)k32_gm;
    __gm__ uint8_t* sig64        = (__gm__ uint8_t*)sig64_gm;
    __gm__ uint8_t* retry        = (__gm__ uint8_t*)retry_gm;
    const __gm__ Sm2Affine* tbl  = (const __gm__ Sm2Affine*)tbl_gm;
    GlobalTensor<uint8_t> gSig, gRet;
    gSig.SetGlobalBuffer(sig64, n * 64ULL);
    gRet.SetGlobalBuffer(retry, n);
    U256s one = {{1u,0,0,0,0,0,0,0}}, zero{}; u256_zero(zero);

    uint64_t n_tiles = n / FP_V;
    for (uint64_t tile = bid; tile < n_tiles; tile += nblk) {
        uint64_t base = tile * FP_V;
        // S.u[0]=dA, S.u[1]=e, S.u[2]=k, S.u[3]=x1, S.u[4]=d1_m, S.u[5]=inv1d_R, S.fl+2048=st
        __gm__ uint8_t* st_arr = S.fl + 2048u;
        bool any_active = false;
        for (uint32_t l = 0; l < FP_V; ++l) {
            uint8_t rf = retry[base + l];
            if (rf == 0u) { st_arr[l] = 0u; gm_store_u256(&S.u[2][l], one); continue; }
            any_active = true;
            uint8_t b1[32], b2[32], b3[32];
            for (int b = 0; b < 32; ++b) {
                b1[b] = priv32[(base + l) * 32ULL + b];
                b2[b] = dgst32[(base + l) * 32ULL + b];
                b3[b] = k32[(base + l) * 32ULL + b];
            }
            U256s dA, e, k;
            u256_from_be(dA, b1); u256_from_be(e, b2); u256_from_be(k, b3);
            gm_store_u256(&S.u[0][l], dA);
            gm_store_u256(&S.u[1][l], e);
            if (u256_is_zero(dA) || !u256_lt_arr(dA, SM2_NM1_U32)) {
                st_arr[l] = 2u; gm_store_u256(&S.u[2][l], one);
            } else if (u256_is_zero(k) || !u256_lt_arr(k, SM2_N_U32)) {
                st_arr[l] = 1u; gm_store_u256(&S.u[2][l], one);
            } else {
                st_arr[l] = 3u; gm_store_u256(&S.u[2][l], k);
            }
        }
        if (!any_active) continue;

        sm2_core_fixed_xyzz_v512(E, S, S.u[2], tbl, true, m_nz, m_init, m_neg, m_neg_y, true);
        sm2_vec_batch_inv(E, SF_T0, SF_ZZ, SF_T1, SF_T2, SF_T3, m_nz);
        E.sm2_mul(SF_NX, SF_X, SF_T0);
        E.sm2_mul_const(SF_NX, SF_NX, FP_ONE_RAW_L);
        extract_slot_to_gm(E, SF_NX, S.u[3]);

        // Batch-invert (1 + dA) mod n across 512 lanes using S.u[4] & S.pref!
        U256s prev{};
        for (uint32_t l = 0; l < FP_V; ++l) {
            U256s d1, d1m;
            if (st_arr[l] == 3u) { U256s dA; gm_load_u256(dA, &S.u[0][l]); mod_add(d1, dA, one, SM2_N_U32); }
            else d1 = one;
            mont_to_s(d1m, d1, SM2_N_U32, SM2_N_R2_U32, SM2_N_INV32);
            gm_store_u256(&S.u[4][l], d1m);
            if (l == 0) prev = d1m;
            else mont_mul_s(prev, prev, d1m, SM2_N_U32, SM2_N_INV32);
            gm_store_u256(&S.pref[l], prev);
        }
        U256s cur_inv;
        mont_inv_fermat_s(cur_inv, prev, SM2_N_U32, SM2_N_R1_U32, SM2_N_INV32);
        for (int l = (int)FP_V - 1; l >= 1; --l) {
            U256s p_prev, d1m, invl;
            gm_load_u256(p_prev, &S.pref[l - 1]);
            gm_load_u256(d1m, &S.u[4][l]);
            mont_mul_s(invl, p_prev, cur_inv, SM2_N_U32, SM2_N_INV32);
            gm_store_u256(&S.u[5][l], invl);
            mont_mul_s(cur_inv, cur_inv, d1m, SM2_N_U32, SM2_N_INV32);
        }
        gm_store_u256(&S.u[5][0], cur_inv);

        auto ubSig = E.T.ReinterpretCast<uint8_t>();
        auto ubRet = ubSig[FP_V * 64u];
        for (uint32_t l = 0; l < FP_V; ++l) {
            if (st_arr[l] == 0u) {
                for (int b = 0; b < 64; ++b) ubSig.SetValue(l * 64u + b, sig64[(base + l) * 64ULL + b]);
                ubRet.SetValue(l, (uint8_t)0u); continue;
            }
            if (st_arr[l] != 3u) {
                for (int b = 0; b < 64; ++b) ubSig.SetValue(l * 64u + b, (uint8_t)0u);
                ubRet.SetValue(l, st_arr[l]); continue;
            }
            U256s dA, e, k, x1, inv1d_R;
            gm_load_u256(dA, &S.u[0][l]); gm_load_u256(e, &S.u[1][l]);
            gm_load_u256(k, &S.u[2][l]);  gm_load_u256(x1, &S.u[3][l]);
            gm_load_u256(inv1d_R, &S.u[5][l]);
            if (!u256_lt_arr(e, SM2_N_U32)) mod_add(e, e, zero, SM2_N_U32);
            if (!u256_lt_arr(x1, SM2_N_U32)) mod_add(x1, x1, zero, SM2_N_U32);
            U256s r, rk;
            mod_add(r, e, x1, SM2_N_U32); mod_add(rk, r, k, SM2_N_U32);
            if (u256_is_zero(r) || u256_is_zero(rk)) {
                for (int b = 0; b < 64; ++b) ubSig.SetValue(l * 64u + b, (uint8_t)0u);
                ubRet.SetValue(l, (uint8_t)1u); continue;
            }
            U256s dA_m, rdA, k_sub, s;
            mont_to_s(dA_m, dA, SM2_N_U32, SM2_N_R2_U32, SM2_N_INV32);
            mont_mul_s(rdA, r, dA_m, SM2_N_U32, SM2_N_INV32);
            mod_sub(k_sub, k, rdA, SM2_N_U32);
            mont_mul_s(s, inv1d_R, k_sub, SM2_N_U32, SM2_N_INV32);
            if (u256_is_zero(s)) {
                for (int b = 0; b < 64; ++b) ubSig.SetValue(l * 64u + b, (uint8_t)0u);
                ubRet.SetValue(l, (uint8_t)1u); continue;
            }
            uint8_t br[32], bs[32]; u256_to_be(br, r); u256_to_be(bs, s);
            for (int b = 0; b < 32; ++b) {
                ubSig.SetValue(l * 64u + b, br[b]);
                ubSig.SetValue(l * 64u + 32u + b, bs[b]);
            }
            ubRet.SetValue(l, (uint8_t)0u);
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gSig[base * 64ULL], ubSig, FP_V * 64u);
        DataCopy(gRet[base], ubRet, FP_V);
        pipe_barrier(PIPE_ALL);
    }

    uint64_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0ULL) {
        uint64_t base = n_tiles * FP_V;
        Sm2Affine G; for (int i = 0; i < 8; ++i) { G.x.v[i] = SM2_GX_U32[i]; G.y.v[i] = SM2_GY_U32[i]; }
        for (uint64_t l = 0; l < rem; ++l) {
            if (retry[base + l] == 0u) continue;
            uint8_t b1[32], b2[32], b3[32];
            for (int b = 0; b < 32; ++b) {
                b1[b] = priv32[(base + l) * 32ULL + b];
                b2[b] = dgst32[(base + l) * 32ULL + b];
                b3[b] = k32[(base + l) * 32ULL + b];
            }
            U256s dA, e, k; u256_from_be(dA, b1); u256_from_be(e, b2); u256_from_be(k, b3);
            if (u256_is_zero(dA) || !u256_lt_arr(dA, SM2_NM1_U32)) { retry[base + l] = 2u; continue; }
            if (u256_is_zero(k) || !u256_lt_arr(k, SM2_N_U32)) { retry[base + l] = 1u; continue; }
            Sm2Affine pt; sm2_scalar_pmul_aff(pt, G, k);
            U256s x1 = pt.x;
            if (!u256_lt_arr(e, SM2_N_U32)) mod_add(e, e, zero, SM2_N_U32);
            if (!u256_lt_arr(x1, SM2_N_U32)) mod_add(x1, x1, zero, SM2_N_U32);
            U256s r, rk; mod_add(r, e, x1, SM2_N_U32); mod_add(rk, r, k, SM2_N_U32);
            if (u256_is_zero(r) || u256_is_zero(rk)) { retry[base + l] = 1u; continue; }
            U256s dA1, dA1_m, inv1d_R, dA_m, rdA, k_sub, s;
            mod_add(dA1, dA, one, SM2_N_U32);
            mont_to_s(dA1_m, dA1, SM2_N_U32, SM2_N_R2_U32, SM2_N_INV32);
            mont_inv_fermat_s(inv1d_R, dA1_m, SM2_N_U32, SM2_N_R1_U32, SM2_N_INV32);
            mont_to_s(dA_m, dA, SM2_N_U32, SM2_N_R2_U32, SM2_N_INV32);
            mont_mul_s(rdA, r, dA_m, SM2_N_U32, SM2_N_INV32);
            mod_sub(k_sub, k, rdA, SM2_N_U32);
            mont_mul_s(s, inv1d_R, k_sub, SM2_N_U32, SM2_N_INV32);
            if (u256_is_zero(s)) { retry[base + l] = 1u; continue; }
            uint8_t br[32], bs[32]; u256_to_be(br, r); u256_to_be(bs, s);
            for (int b = 0; b < 32; ++b) {
                sig64[(base + l) * 64ULL + b] = br[b];
                sig64[(base + l) * 64ULL + 32u + b] = bs[b];
            }
            retry[base + l] = 0u;
        }
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gSig);
    }
}

extern "C" __global__ __aicore__ void k_sm2_verify_api_cann(GM_ADDR pub64_gm, GM_ADDR dgst32_gm,
                                                            GM_ADDR sig64_gm, GM_ADDR valid_gm,
                                                            GM_ADDR tbl_gm, GM_ADDR l2_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm2_dcache_inv(sig64_gm);
    uint32_t bid = GetBlockIdx();
    uint32_t nblk = GetBlockNum();

    __gm__ int32_t* core_base = (__gm__ int32_t*)l2_gm + (uint64_t)bid * SM2_CANN_L2_SLOTS_UNK * FP_ELEMS;
    Sm2CoreScratch S; S.init((__gm__ uint8_t*)(core_base + (uint64_t)36 * FP_ELEMS), true);

    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuf, bBuf, tBuf, tmpBuf, cBuf, mBuf;
    Fp256Engine E;
    E.init(pipe, aBuf, bBuf, tBuf, tmpBuf, cBuf, core_base, 36, false);
    pipe.InitBuffer(mBuf, 4u * FP_V * 4u);
    auto masks = mBuf.Get<uint32_t>();
    auto m_nz = masks[0]; auto m_init = masks[FP_V]; auto m_neg = masks[2 * FP_V]; auto m_neg_y = masks[3 * FP_V];

    const __gm__ uint8_t* pub64  = (const __gm__ uint8_t*)pub64_gm;
    const __gm__ uint8_t* dgst32 = (const __gm__ uint8_t*)dgst32_gm;
    const __gm__ uint8_t* sig64  = (const __gm__ uint8_t*)sig64_gm;
    __gm__ uint8_t* valid        = (__gm__ uint8_t*)valid_gm;
    const __gm__ Sm2Affine* tbl  = (const __gm__ Sm2Affine*)tbl_gm;
    GlobalTensor<uint8_t> gVal; gVal.SetGlobalBuffer(valid, n);

    Sm2Affine G; for (int i = 0; i < 8; ++i) { G.x.v[i] = SM2_GX_U32[i]; G.y.v[i] = SM2_GY_U32[i]; }
    U256s one = {{1u,0,0,0,0,0,0,0}}, zero{}; u256_zero(zero);

    uint64_t n_tiles = n / FP_V;
    for (uint64_t tile = bid; tile < n_tiles; tile += nblk) {
        uint64_t base = tile * FP_V;
        __gm__ uint8_t* pre_ok = S.fl + 2048u;
        __gm__ uint8_t* lt_pmn = S.fl + 2560u;
        uint32_t any_lt_pmn = 0u;
        for (uint32_t l = 0; l < FP_V; ++l) {
            uint8_t bpx[32], bpy[32], br[32], bs[32], be[32];
            for (int b = 0; b < 32; ++b) {
                bpx[b] = pub64[(base + l) * 64ULL + b];
                bpy[b] = pub64[(base + l) * 64ULL + 32u + b];
                br[b]  = sig64[(base + l) * 64ULL + b];
                bs[b]  = sig64[(base + l) * 64ULL + 32u + b];
                be[b]  = dgst32[(base + l) * 32ULL + b];
            }
            Sm2Affine pa; U256s r, s, e;
            u256_from_be(pa.x, bpx); u256_from_be(pa.y, bpy);
            u256_from_be(r, br); u256_from_be(s, bs); u256_from_be(e, be);
            bool ok = !u256_is_zero(r) && u256_lt_arr(r, SM2_N_U32) &&
                      !u256_is_zero(s) && u256_lt_arr(s, SM2_N_U32) &&
                      u256_lt_arr(pa.x, SM2_P_U32) && u256_lt_arr(pa.y, SM2_P_U32);
            U256s t; mod_add(t, r, s, SM2_N_U32);
            if (u256_is_zero(t)) ok = false;
            pre_ok[l] = ok ? 1u : 0u;
            gm_store_aff(&S.p_in[l], ok ? pa : G);
            gm_store_u256(&S.u[0][l], ok ? t : one);
            gm_store_u256(&S.u[1][l], ok ? s : one);
            if (!u256_lt_arr(e, SM2_N_U32)) mod_add(e, e, zero, SM2_N_U32);
            U256s x_exp; mod_sub(x_exp, r, e, SM2_N_U32);
            gm_store_u256(&S.u[9][l], x_exp);
            uint8_t lp = u256_lt_arr(x_exp, SM2_P_MINUS_N_U32) ? 1u : 0u;
            lt_pmn[l] = lp; any_lt_pmn |= lp;
        }
        sm2_vec_on_curve_check(E, S.p_in, true, m_nz);
        bool any_bad_curve = false;
        for (uint32_t l = 0; l < FP_V; ++l) {
            if (pre_ok[l] && m_nz.GetValue(l) == 0u) {
                pre_ok[l] = 0u; any_bad_curve = true;
                gm_store_aff(&S.p_in[l], G); gm_store_u256(&S.u[0][l], one); gm_store_u256(&S.u[1][l], one);
            }
        }
        sm2_core_unknown_jac_v512(E, S, S.p_in, S.u[0], any_bad_curve, m_nz, m_init, m_neg);
        E.copy_slot(20, SU_X); E.copy_slot(21, SU_Y); E.copy_slot(22, SU_Z);

        uint32_t any_neg_y = sm2_core_fixed_xyzz_v512(E, S, S.u[1], tbl, false, m_nz, m_init, m_neg, m_neg_y, true);
        if (any_neg_y) E.neg_slot_masked(SF_Y, m_neg_y, false);

        E.sm2_sqr(23, 22);
        E.sm2_mul(24, 23, 22);
        E.sm2_mul(25, 20, SF_ZZ);
        E.sm2_mul(26, SF_X, 23);
        E.sm2_mul(27, 21, SF_ZZZ);
        E.sm2_mul(28, SF_Y, 24);
        E.sm2_sub(29, 26, 25);
        E.sm2_sub(30, 28, 27);
        uint32_t any_h0 = E.slot_is_zero_mask(29, m_nz, false);
        E.sm2_sqr(31, 29);
        E.sm2_mul(32, 31, 29);
        E.sm2_mul(33, 25, 31); E.sm2_dbl(33, 33);
        E.sm2_sqr(34, 30);
        E.sm2_sub(4, 34, 32); E.sm2_sub(4, 4, 33);
        E.sm2_mul(33, 23, SF_ZZ); E.sm2_mul(5, 33, 31);
        E.slot_is_zero_mask(5, m_init, false);
        E.pack_gm_u256_to_slot(6, S.u[9]);
        E.sm2_mul_const(6, 6, SM2_P_R2_260_L);
        E.sm2_mul(7, 6, 5); E.sm2_sub(7, 4, 7);
        E.slot_is_zero_mask(7, m_neg, false);
        if (any_lt_pmn) {
            E.set_const(8, SM2_N_M260_L);
            E.sm2_add(6, 6, 8);
            E.sm2_mul(7, 6, 5); E.sm2_sub(7, 4, 7);
            E.slot_is_zero_mask(7, m_neg_y, false);
        }
        if (any_h0) {
            extract_slot_to_gm(E, 20, S.u[2]); extract_slot_to_gm(E, 21, S.u[3]); extract_slot_to_gm(E, 22, S.u[4]);
            extract_slot_to_gm(E, SF_X, S.u[5]); extract_slot_to_gm(E, SF_Y, S.u[6]);
            extract_slot_to_gm(E, SF_ZZ, S.u[7]); extract_slot_to_gm(E, SF_ZZZ, S.u[8]);
        }

        auto ub_ok = E.T.ReinterpretCast<uint8_t>();
        for (uint32_t l = 0; l < FP_V; ++l) {
            if (!pre_ok[l]) { ub_ok.SetValue(l, (uint8_t)0u); continue; }
            if (any_h0 && m_nz.GetValue(l) != 0u) {
                uint8_t be[32], br[32];
                for (int b = 0; b < 32; ++b) {
                    be[b] = dgst32[(base + l) * 32ULL + b];
                    br[b] = sig64[(base + l) * 64ULL + b];
                }
                U256s tx, ty, tz, sx, sy, szz, szzz, r, e;
                u256_from_be(e, be); u256_from_be(r, br);
                gm_load_u256(tx, &S.u[2][l]); gm_load_u256(ty, &S.u[3][l]); gm_load_u256(tz, &S.u[4][l]);
                gm_load_u256(sx, &S.u[5][l]); gm_load_u256(sy, &S.u[6][l]);
                gm_load_u256(szz, &S.u[7][l]); gm_load_u256(szzz, &S.u[8][l]);
                ub_ok.SetValue(l, sm2_verify_finalize_one_s(tx, ty, tz, sx, sy, szz, szzz, r, e));
            } else {
                bool ok_l = (m_init.GetValue(l) == 0u) &&
                            ((m_neg.GetValue(l) != 0u) || (any_lt_pmn && lt_pmn[l] && m_neg_y.GetValue(l) != 0u));
                ub_ok.SetValue(l, ok_l ? (uint8_t)1u : (uint8_t)0u);
            }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(gVal[base], ub_ok, FP_V);
        pipe_barrier(PIPE_ALL);
    }

    uint64_t rem = n - n_tiles * FP_V;
    if (bid == 0 && rem > 0ULL) {
        uint64_t base = n_tiles * FP_V;
        for (uint64_t l = 0; l < rem; ++l) {
            uint8_t bpx[32], bpy[32], be[32], br[32], bs[32];
            for (int b = 0; b < 32; ++b) {
                bpx[b] = pub64[(base + l) * 64ULL + b];
                bpy[b] = pub64[(base + l) * 64ULL + 32u + b];
                be[b]  = dgst32[(base + l) * 32ULL + b];
                br[b]  = sig64[(base + l) * 64ULL + b];
                bs[b]  = sig64[(base + l) * 64ULL + 32u + b];
            }
            Sm2Affine pa; U256s r, s, e;
            u256_from_be(pa.x, bpx); u256_from_be(pa.y, bpy);
            u256_from_be(e, be); u256_from_be(r, br); u256_from_be(s, bs);
            valid[base + l] = sm2_verify_one_scalar(pa, r, s, e);
        }
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gVal);
    }
}

// ============================================================================
// C++ Launch Wrappers
// ============================================================================
namespace guomi {
namespace sm2 {

void launch_sm2_build_w16_table(void* d_tbl, aclrtStream stream) {
    k_sm2_build_w16_table_cann<<<48, nullptr, stream>>>((uint8_t*)d_tbl);
}

void launch_sm2_fixed_pmul(void* d_out_aff, const void* d_k_u256, const void* d_tbl,
                           void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    uint32_t n_tiles = n / FP_V;
    uint32_t blk = (n_tiles == 0u) ? 1u : (n_tiles < num_cores ? n_tiles : num_cores);
    k_sm2_fixed_pmul_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_out_aff, (uint8_t*)d_k_u256, (uint8_t*)d_tbl, (uint8_t*)d_l2_ws, n);
}

void launch_sm2_sign_batch(void* d_r_u256, void* d_s_u256,
                           const void* d_e_u256, const void* d_k_u256,
                           const void* d_inv1d_R, const void* d_dA_inv1d_R,
                           const void* d_tbl, void* d_l2_ws,
                           uint32_t n, uint32_t num_cores, aclrtStream stream) {
    uint32_t n_tiles = n / FP_V;
    uint32_t blk = (n_tiles == 0u) ? 1u : (n_tiles < num_cores ? n_tiles : num_cores);
    k_sm2_sign_batch_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_r_u256, (uint8_t*)d_s_u256, (uint8_t*)d_e_u256, (uint8_t*)d_k_u256,
        (uint8_t*)d_inv1d_R, (uint8_t*)d_dA_inv1d_R, (uint8_t*)d_tbl, (uint8_t*)d_l2_ws, n);
}

void launch_sm2_unknown_pmul(void* d_out_aff, const void* d_in_aff, const void* d_k_u256,
                             void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    uint32_t n_tiles = n / FP_V;
    uint32_t blk = (n_tiles == 0u) ? 1u : (n_tiles < num_cores ? n_tiles : num_cores);
    k_sm2_unknown_pmul_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_out_aff, (uint8_t*)d_in_aff, (uint8_t*)d_k_u256, (uint8_t*)d_l2_ws, n);
}

void launch_sm2_verify_batch(void* d_ok_u8,
                             const void* d_PA_aff, const void* d_r_u256,
                             const void* d_s_u256, const void* d_e_u256,
                             const void* d_tbl, void* d_l2_ws,
                             uint32_t n, uint32_t num_cores, aclrtStream stream) {
    uint32_t n_tiles = n / FP_V;
    uint32_t blk = (n_tiles == 0u) ? 1u : (n_tiles < num_cores ? n_tiles : num_cores);
    k_sm2_verify_batch_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_ok_u8, (uint8_t*)d_PA_aff, (uint8_t*)d_r_u256, (uint8_t*)d_s_u256,
        (uint8_t*)d_e_u256, (uint8_t*)d_tbl, (uint8_t*)d_l2_ws, n);
}

void launch_sm2_fill_scalars(void* d_out_u256, uint32_t n, uint64_t seed, int for_privkey,
                             uint32_t num_cores, aclrtStream stream) {
    uint32_t pairs = (n + 1u) / 2u;
    uint32_t blk = (pairs < num_cores) ? (pairs ? pairs : 1u) : num_cores;
    k_sm2_fill_scalars_cann<<<blk, nullptr, stream>>>((uint8_t*)d_out_u256, n, seed, for_privkey);
}

void launch_sm2_prep_sign_params(void* d_inv1d_R, void* d_dA_inv1d_R, const void* d_priv_u256,
                                 uint32_t n, uint32_t num_cores, aclrtStream stream) {
    uint32_t pairs = (n + 1u) / 2u;
    uint32_t blk = (pairs < num_cores) ? (pairs ? pairs : 1u) : num_cores;
    k_sm2_prep_sign_params_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_inv1d_R, (uint8_t*)d_dA_inv1d_R, (uint8_t*)d_priv_u256, n);
}

void launch_sm2_ref_pmul(void* d_out_aff, const void* d_in_aff_or_null, const void* d_k_u256,
                         uint32_t n, aclrtStream stream) {
    k_sm2_ref_pmul_cann<<<1, nullptr, stream>>>(
        (uint8_t*)d_out_aff, (uint8_t*)d_in_aff_or_null, (uint8_t*)d_k_u256, n);
}

void launch_sm2_msg_digest_cann(const void* d_pub64,
                                const void* d_ids, const void* d_ioff, const void* d_ilen,
                                const void* d_msgs, const void* d_moff, const void* d_mlen,
                                void* d_dgst32, uint64_t n, uint32_t num_cores, aclrtStream stream) {
    uint64_t pairs = (n + 1ULL) / 2ULL;
    uint32_t blk = (pairs < num_cores) ? (uint32_t)(pairs ? pairs : 1ULL) : num_cores;
    k_sm2_msg_digest_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_pub64, (uint8_t*)d_ids, (uint8_t*)d_ioff, (uint8_t*)d_ilen,
        (uint8_t*)d_msgs, (uint8_t*)d_moff, (uint8_t*)d_mlen, (uint8_t*)d_dgst32, n);
}

void launch_sm2_pubkey_api_cann(const void* d_priv32, void* d_pub64, void* d_err_i32,
                                const void* d_tbl, void* d_l2_ws,
                                uint64_t n, uint32_t num_cores, aclrtStream stream) {
    uint64_t n_tiles = n / FP_V;
    uint32_t blk = (n_tiles == 0ULL) ? 1u : (uint32_t)(n_tiles < num_cores ? n_tiles : num_cores);
    k_sm2_pubkey_api_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_priv32, (uint8_t*)d_pub64, (uint8_t*)d_err_i32,
        (uint8_t*)d_tbl, (uint8_t*)d_l2_ws, n);
}

void launch_sm2_sign_api_cann(const void* d_priv32, const void* d_dgst32, const void* d_k32,
                              void* d_sig64, void* d_retry_u8,
                              const void* d_tbl, void* d_l2_ws,
                              uint64_t n, uint32_t num_cores, aclrtStream stream) {
    uint64_t n_tiles = n / FP_V;
    uint32_t blk = (n_tiles == 0ULL) ? 1u : (uint32_t)(n_tiles < num_cores ? n_tiles : num_cores);
    k_sm2_sign_api_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_priv32, (uint8_t*)d_dgst32, (uint8_t*)d_k32, (uint8_t*)d_sig64,
        (uint8_t*)d_retry_u8, (uint8_t*)d_tbl, (uint8_t*)d_l2_ws, n);
}

void launch_sm2_verify_api_cann(const void* d_pub64, const void* d_dgst32, const void* d_sig64,
                                void* d_valid_u8, const void* d_tbl, void* d_l2_ws,
                                uint64_t n, uint32_t num_cores, aclrtStream stream) {
    uint64_t n_tiles = n / FP_V;
    uint32_t blk = (n_tiles == 0ULL) ? 1u : (uint32_t)(n_tiles < num_cores ? n_tiles : num_cores);
    k_sm2_verify_api_cann<<<blk, nullptr, stream>>>(
        (uint8_t*)d_pub64, (uint8_t*)d_dgst32, (uint8_t*)d_sig64, (uint8_t*)d_valid_u8,
        (uint8_t*)d_tbl, (uint8_t*)d_l2_ws, n);
}

} // namespace sm2
} // namespace guomi
