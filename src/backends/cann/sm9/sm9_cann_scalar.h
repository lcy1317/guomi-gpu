#pragma once
#include "kernel_operator.h"
#include "backends/cann/common/u256_scalar.h"
#include "backends/cann/sm9/sm9_cann_internal.h"
#include <cstdint>

namespace {

using namespace AscendC;
using namespace guomi::cann_math;
using namespace guomi::sm9;

// ============================================================================
// Address-Space-Safe __gm__ Word Loaders/Storers & D-Cache Helper
// ============================================================================
__aicore__ inline void sm9_dcache_inv(GM_ADDR any_ptr) {
    GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer((__gm__ uint8_t*)any_ptr, 64);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(g);
}
__aicore__ inline void gm_load_u256(U256s& dst, const __gm__ U256s* src) {
    const __gm__ uint32_t* p = (const __gm__ uint32_t*)src;
    for (int i = 0; i < 8; ++i) dst.v[i] = p[i];
}
__aicore__ inline void gm_store_u256(__gm__ U256s* dst, const U256s& src) {
    __gm__ uint32_t* p = (__gm__ uint32_t*)dst;
    for (int i = 0; i < 8; ++i) p[i] = src.v[i];
}
__aicore__ inline void gm_load_g1(G1Affs& dst, const __gm__ G1Affs* src) {
    const __gm__ uint32_t* p = (const __gm__ uint32_t*)src;
    for (int i = 0; i < 8; ++i) { dst.x.v[i] = p[i]; dst.y.v[i] = p[8 + i]; }
}
__aicore__ inline void gm_store_g1(__gm__ G1Affs* dst, const G1Affs& src) {
    __gm__ uint32_t* p = (__gm__ uint32_t*)dst;
    for (int i = 0; i < 8; ++i) { p[i] = src.x.v[i]; p[8 + i] = src.y.v[i]; }
}
__aicore__ inline void gm_load_g2(G2Affs& dst, const __gm__ G2Affs* src) {
    const __gm__ uint32_t* p = (const __gm__ uint32_t*)src;
    for (int i = 0; i < 8; ++i) {
        dst.x.c0.v[i] = p[i];      dst.x.c1.v[i] = p[8 + i];
        dst.y.c0.v[i] = p[16 + i]; dst.y.c1.v[i] = p[24 + i];
    }
}
__aicore__ inline void gm_store_g2(__gm__ G2Affs* dst, const G2Affs& src) {
    __gm__ uint32_t* p = (__gm__ uint32_t*)dst;
    for (int i = 0; i < 8; ++i) {
        p[i]      = src.x.c0.v[i]; p[8 + i]  = src.x.c1.v[i];
        p[16 + i] = src.y.c0.v[i]; p[24 + i] = src.y.c1.v[i];
    }
}
__aicore__ inline void gm_load_fp12(Fp12s& dst, const __gm__ Fp12s* src) {
    const __gm__ uint32_t* p = (const __gm__ uint32_t*)src;
    uint32_t* d = (uint32_t*)&dst;
    for (int i = 0; i < 96; ++i) d[i] = p[i];
}
__aicore__ inline void gm_store_fp12(__gm__ Fp12s* dst, const Fp12s& src) {
    __gm__ uint32_t* p = (__gm__ uint32_t*)dst;
    const uint32_t* s = (const uint32_t*)&src;
    for (int i = 0; i < 96; ++i) p[i] = s[i];
}

// ============================================================================
// Portable 64x64->128 & 128-bit Signed Arithmetic (ZERO __int128 / __multi3!)
// ============================================================================
struct U128s { uint64_t lo, hi; };

__aicore__ inline void mul64x64_s(uint64_t& lo, uint64_t& hi, uint64_t a, uint64_t b) {
    uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo = ((mid & 0xFFFFFFFFULL) << 32) | (p00 & 0xFFFFFFFFULL);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}
__aicore__ inline U128s add128_s(U128s a, U128s b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t c = (lo < a.lo) ? 1ULL : 0ULL;
    return {lo, a.hi + b.hi + c};
}
__aicore__ inline U128s sub128_s(U128s a, U128s b) {
    uint64_t lo = a.lo - b.lo;
    uint64_t bw = (a.lo < b.lo) ? 1ULL : 0ULL;
    return {lo, a.hi - b.hi - bw};
}
__aicore__ inline U128s neg128_s(U128s a) { return sub128_s({0ULL, 0ULL}, a); }
__aicore__ inline bool is_neg128_s(U128s a) { return (a.hi >> 63) != 0ULL; }
__aicore__ inline U128s abs128_s(U128s a) { return is_neg128_s(a) ? neg128_s(a) : a; }
__aicore__ inline int cmp128_u_s(U128s a, U128s b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}
__aicore__ inline U128s mul128_u64_s(U128s a, uint64_t s) {
    uint64_t p0l, p0h, p1l, p1h;
    mul64x64_s(p0l, p0h, a.lo, s);
    mul64x64_s(p1l, p1h, a.hi, s);
    return {p0l, p0h + p1l};
}
__aicore__ inline void u256_mul_hi_s(U256s& hi, const U256s& a, const U256s& b) {
    uint32_t acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    for (int i = 0; i < 8; ++i) {
        uint64_t cy = 0ULL;
        for (int j = 0; j < 8; ++j) {
            uint64_t prod = (uint64_t)a.v[i] * (uint64_t)b.v[j] + acc[i + j] + cy;
            acc[i + j] = (uint32_t)prod;
            cy = prod >> 32;
        }
        acc[i + 8] = (uint32_t)cy;
    }
    for (int i = 0; i < 8; ++i) hi.v[i] = acc[i + 8];
}

// ============================================================================
// Scalar SM9 Fp (Mont R = 2^256 mod Q_SM9) & Fn (mod N_SM9)
// ============================================================================
__aicore__ inline void s_fp_load(U256s& r, const uint32_t c[8]) { for (int i = 0; i < 8; ++i) r.v[i] = c[i]; }
__aicore__ inline void s_fp_set_one(U256s& r) { s_fp_load(r, SM9_Q_R1_U32); }
__aicore__ inline void s_fp_add(U256s& r, const U256s& a, const U256s& b) { mod_add(r, a, b, SM9_Q_U32); }
__aicore__ inline void s_fp_sub(U256s& r, const U256s& a, const U256s& b) { mod_sub(r, a, b, SM9_Q_U32); }
__aicore__ inline void s_fp_neg(U256s& r, const U256s& a) { mod_neg(r, a, SM9_Q_U32); }
__aicore__ inline void s_fp_dbl(U256s& r, const U256s& a) { mod_add(r, a, a, SM9_Q_U32); }
__aicore__ inline void s_fp_tpl(U256s& r, const U256s& a) { U256s t; mod_add(t, a, a, SM9_Q_U32); mod_add(r, t, a, SM9_Q_U32); }
__aicore__ inline void s_fp_half(U256s& r, const U256s& a) {
    U256s t; u256_copy(t, a);
    uint32_t cy = 0u;
    if (t.v[0] & 1u) {
        U256s qv; s_fp_load(qv, SM9_Q_U32);
        cy = u256_add_raw(t, t, qv);
    }
    for (int i = 0; i < 7; ++i) r.v[i] = (t.v[i] >> 1) | (t.v[i + 1] << 31);
    r.v[7] = (t.v[7] >> 1) | (cy << 31);
}
__aicore__ __attribute__((noinline)) void s_fp_mul(U256s& r, const U256s& a, const U256s& b) {
    mont_mul_s(r, a, b, SM9_Q_U32, SM9_Q_INV32);
}
__aicore__ inline void s_fp_sqr(U256s& r, const U256s& a) { s_fp_mul(r, a, a); }
__aicore__ inline void s_fp_to_m256(U256s& r, const U256s& a) {
    U256s r2; s_fp_load(r2, SM9_Q_R2_U32); s_fp_mul(r, a, r2);
}
__aicore__ inline void s_fp_from_m256(U256s& r, const U256s& a) {
    U256s one = {{1u,0,0,0,0,0,0,0}}; s_fp_mul(r, a, one);
}
__aicore__ __attribute__((noinline)) void s_fp_inv_m256(U256s& r, const U256s& a) {
    mont_inv_egcd_s(r, a, SM9_Q_U32, SM9_Q_R2_U32);
}
__aicore__ inline void s_fn_add(U256s& r, const U256s& a, const U256s& b) { mod_add(r, a, b, SM9_N_U32); }
__aicore__ inline void s_fn_sub(U256s& r, const U256s& a, const U256s& b) { mod_sub(r, a, b, SM9_N_U32); }
__aicore__ __attribute__((noinline)) void s_fn_mul(U256s& r, const U256s& a, const U256s& b) {
    mont_mul_s(r, a, b, SM9_N_U32, SM9_N_INV32);
}
__aicore__ __attribute__((noinline)) void s_fn_inv_m256(U256s& r, const U256s& a) {
    mont_inv_egcd_s(r, a, SM9_N_U32, SM9_N_R2_U32);
}

// Convert Mont-2^256 (a * 2^256) -> Mont-2^260 (a * 2^260) via 4 doublings mod Q (ZERO mults!)
__aicore__ inline void s_m256_to_m260(U256s& r, const U256s& a) {
    U256s t; u256_copy(t, a);
    s_fp_dbl(t, t); s_fp_dbl(t, t); s_fp_dbl(t, t); s_fp_dbl(r, t);
}
// Convert Normal [0, Q) -> Mont-2^260 via to_m256 + 4 doublings!
__aicore__ inline void s_norm_to_m260(U256s& r, const U256s& a) {
    U256s m; s_fp_to_m256(m, a); s_m256_to_m260(r, m);
}
// Convert Mont-2^260 -> Normal [0, Q) via 4 halves + from_m256!
__aicore__ inline void s_m260_to_norm(U256s& r, const U256s& a) {
    U256s t; u256_copy(t, a);
    s_fp_half(t, t); s_fp_half(t, t); s_fp_half(t, t); s_fp_half(t, t);
    s_fp_from_m256(r, t);
}

// Zero-conversion 512-lane scalar batch inversion directly in Mont-2^260!
// Input in[i] = z_i * 2^260 mod Q -> Output inv_out[i] = z_i^(-1) * 2^260 mod Q (0 if in[i]==0).
__aicore__ __attribute__((noinline)) void sm9_batch_inv_m260_gm(__gm__ U256s* inv_out,
                                                                const __gm__ U256s* in,
                                                                __gm__ U256s* pref,
                                                                __gm__ uint8_t* zf,
                                                                uint32_t count) {
    U256s r1, c264, prev{};
    s_fp_load(r1, SM9_Q_R1_U32);
    s_fp_load(c264, SM9_C264_U32);
    for (uint32_t i = 0; i < count; ++i) {
        U256s ai; gm_load_u256(ai, &in[i]);
        uint8_t z = u256_is_zero(ai) ? 1u : 0u;
        zf[i] = z;
        const U256s& v = z ? r1 : ai;
        if (i == 0u) u256_copy(prev, v);
        else s_fp_mul(prev, prev, v);
        gm_store_u256(&pref[i], prev);
    }
    U256s inv_all, cur;
    s_fp_inv_m256(inv_all, prev);
    s_fp_mul(cur, inv_all, c264); // shifts exponent 2^512 -> 2^520!
    for (int i = (int)count - 1; i >= 1; --i) {
        if (zf[i]) {
            U256s z0{}; u256_zero(z0);
            gm_store_u256(&inv_out[i], z0);
        } else {
            U256s p_prev, ai, io;
            gm_load_u256(p_prev, &pref[i - 1]);
            gm_load_u256(ai, &in[i]);
            s_fp_mul(io, p_prev, cur);
            gm_store_u256(&inv_out[i], io);
            s_fp_mul(cur, cur, ai);
        }
    }
    if (zf[0]) { U256s z0{}; u256_zero(z0); gm_store_u256(&inv_out[0], z0); }
    else gm_store_u256(&inv_out[0], cur);
}

// ============================================================================
// Scalar SM9 Tower: Fp2 = Fp[u]/(u^2+2), Fp6 = Fp2[v]/(v^3-u), Fp12 = Fp6[w]/(w^2-v)
// ============================================================================
__aicore__ inline void s_fp2_zero(Fp2s& r) { u256_zero(r.c0); u256_zero(r.c1); }
__aicore__ inline void s_fp2_set_one(Fp2s& r) { s_fp_set_one(r.c0); u256_zero(r.c1); }
__aicore__ inline void s_fp2_copy(Fp2s& r, const Fp2s& a) { u256_copy(r.c0, a.c0); u256_copy(r.c1, a.c1); }
__aicore__ inline bool s_fp2_is_zero(const Fp2s& a) { return u256_is_zero(a.c0) && u256_is_zero(a.c1); }
__aicore__ inline void s_fp2_add(Fp2s& r, const Fp2s& a, const Fp2s& b) { s_fp_add(r.c0, a.c0, b.c0); s_fp_add(r.c1, a.c1, b.c1); }
__aicore__ inline void s_fp2_sub(Fp2s& r, const Fp2s& a, const Fp2s& b) { s_fp_sub(r.c0, a.c0, b.c0); s_fp_sub(r.c1, a.c1, b.c1); }
__aicore__ inline void s_fp2_neg(Fp2s& r, const Fp2s& a) { s_fp_neg(r.c0, a.c0); s_fp_neg(r.c1, a.c1); }
__aicore__ inline void s_fp2_conj(Fp2s& r, const Fp2s& a) { u256_copy(r.c0, a.c0); s_fp_neg(r.c1, a.c1); }
__aicore__ inline void s_fp2_dbl(Fp2s& r, const Fp2s& a) { s_fp_dbl(r.c0, a.c0); s_fp_dbl(r.c1, a.c1); }
__aicore__ inline void s_fp2_tpl(Fp2s& r, const Fp2s& a) { s_fp_tpl(r.c0, a.c0); s_fp_tpl(r.c1, a.c1); }
__aicore__ inline void s_fp2_half(Fp2s& r, const Fp2s& a) { s_fp_half(r.c0, a.c0); s_fp_half(r.c1, a.c1); }
__aicore__ inline void s_fp2_mul_fp(Fp2s& r, const Fp2s& a, const U256s& k) { s_fp_mul(r.c0, a.c0, k); s_fp_mul(r.c1, a.c1, k); }
__aicore__ inline void s_fp2_mul_u(Fp2s& r, const Fp2s& a) {
    U256s t0, t1; s_fp_dbl(t0, a.c1); s_fp_neg(t1, t0); u256_copy(r.c1, a.c0); u256_copy(r.c0, t1);
}
__aicore__ inline void s_fp2_mul_3bprime(Fp2s& r, const Fp2s& a) {
    // 15*u * (c0 + c1*u) = -30*c1 + 15*c0*u
    U256s c0_4, c0_5, c0_15, c1_4, c1_5, c1_10, c1_30;
    s_fp_dbl(c0_4, a.c0); s_fp_dbl(c0_4, c0_4); s_fp_add(c0_5, c0_4, a.c0); s_fp_tpl(c0_15, c0_5);
    s_fp_dbl(c1_4, a.c1); s_fp_dbl(c1_4, c1_4); s_fp_add(c1_5, c1_4, a.c1); s_fp_dbl(c1_10, c1_5); s_fp_tpl(c1_30, c1_10);
    s_fp_neg(r.c0, c1_30); u256_copy(r.c1, c0_15);
}
__aicore__ __attribute__((noinline)) void s_fp2_mul(Fp2s& r, const Fp2s& a, const Fp2s& b) {
    U256s t0, t1, s0, s1, m, c0, c1;
    s_fp_mul(t0, a.c0, b.c0);
    s_fp_mul(t1, a.c1, b.c1);
    s_fp_add(s0, a.c0, a.c1); s_fp_add(s1, b.c0, b.c1);
    s_fp_mul(m, s0, s1);
    s_fp_sub(c1, m, t0); s_fp_sub(c1, c1, t1);
    s_fp_dbl(s0, t1); s_fp_sub(c0, t0, s0);
    u256_copy(r.c0, c0); u256_copy(r.c1, c1);
}
__aicore__ __attribute__((noinline)) void s_fp2_sqr(Fp2s& r, const Fp2s& a) {
    U256s t0, t1, t2, c0, c1;
    s_fp_sqr(t0, a.c0); s_fp_sqr(t1, a.c1);
    s_fp_mul(t2, a.c0, a.c1); s_fp_dbl(c1, t2);
    s_fp_dbl(t2, t1); s_fp_sub(c0, t0, t2);
    u256_copy(r.c0, c0); u256_copy(r.c1, c1);
}
__aicore__ __attribute__((noinline)) void s_fp2_inv(Fp2s& r, const Fp2s& a) {
    U256s t0, t1, norm, ninv;
    s_fp_sqr(t0, a.c0); s_fp_sqr(t1, a.c1); s_fp_dbl(t1, t1); s_fp_add(norm, t0, t1);
    s_fp_inv_m256(ninv, norm);
    s_fp_mul(r.c0, a.c0, ninv);
    s_fp_mul(t0, a.c1, ninv);
    s_fp_neg(r.c1, t0);
}

__aicore__ inline void s_fp6_zero(Fp6s& r) { s_fp2_zero(r.c0); s_fp2_zero(r.c1); s_fp2_zero(r.c2); }
__aicore__ inline void s_fp6_set_one(Fp6s& r) { s_fp2_set_one(r.c0); s_fp2_zero(r.c1); s_fp2_zero(r.c2); }
__aicore__ inline void s_fp6_copy(Fp6s& r, const Fp6s& a) { s_fp2_copy(r.c0, a.c0); s_fp2_copy(r.c1, a.c1); s_fp2_copy(r.c2, a.c2); }
__aicore__ inline void s_fp6_add(Fp6s& r, const Fp6s& a, const Fp6s& b) { s_fp2_add(r.c0, a.c0, b.c0); s_fp2_add(r.c1, a.c1, b.c1); s_fp2_add(r.c2, a.c2, b.c2); }
__aicore__ inline void s_fp6_sub(Fp6s& r, const Fp6s& a, const Fp6s& b) { s_fp2_sub(r.c0, a.c0, b.c0); s_fp2_sub(r.c1, a.c1, b.c1); s_fp2_sub(r.c2, a.c2, b.c2); }
__aicore__ inline void s_fp6_neg(Fp6s& r, const Fp6s& a) { s_fp2_neg(r.c0, a.c0); s_fp2_neg(r.c1, a.c1); s_fp2_neg(r.c2, a.c2); }
__aicore__ inline void s_fp6_mul_v(Fp6s& r, const Fp6s& a) {
    Fp2s t; s_fp2_mul_u(t, a.c2); s_fp2_copy(r.c2, a.c1); s_fp2_copy(r.c1, a.c0); s_fp2_copy(r.c0, t);
}
__aicore__ __attribute__((noinline)) void s_fp6_mul(Fp6s& r, const Fp6s& a, const Fp6s& b) {
    Fp2s v0, v1, v2, s0, s1, t0, t1, t2, rc0, rc1, rc2;
    s_fp2_mul(v0, a.c0, b.c0); s_fp2_mul(v1, a.c1, b.c1); s_fp2_mul(v2, a.c2, b.c2);
    s_fp2_add(s0, a.c1, a.c2); s_fp2_add(s1, b.c1, b.c2); s_fp2_mul(t0, s0, s1);
    s_fp2_sub(t0, t0, v1); s_fp2_sub(t0, t0, v2); s_fp2_mul_u(t0, t0); s_fp2_add(rc0, v0, t0);
    s_fp2_add(s0, a.c0, a.c1); s_fp2_add(s1, b.c0, b.c1); s_fp2_mul(t1, s0, s1);
    s_fp2_sub(t1, t1, v0); s_fp2_sub(t1, t1, v1); s_fp2_mul_u(t2, v2); s_fp2_add(rc1, t1, t2);
    s_fp2_add(s0, a.c0, a.c2); s_fp2_add(s1, b.c0, b.c2); s_fp2_mul(t2, s0, s1);
    s_fp2_sub(t2, t2, v0); s_fp2_sub(t2, t2, v2); s_fp2_add(rc2, t2, v1);
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}
__aicore__ __attribute__((noinline)) void s_fp6_sqr(Fp6s& r, const Fp6s& a) {
    Fp2s s0, s1, s2, s3, s4, t, rc0, rc1, rc2;
    s_fp2_sqr(s0, a.c0);
    s_fp2_mul(s1, a.c0, a.c1); s_fp2_dbl(s1, s1);
    s_fp2_sub(t, a.c0, a.c1); s_fp2_add(t, t, a.c2); s_fp2_sqr(s2, t);
    s_fp2_mul(s3, a.c1, a.c2); s_fp2_dbl(s3, s3);
    s_fp2_sqr(s4, a.c2);
    s_fp2_mul_u(t, s3); s_fp2_add(rc0, s0, t);
    s_fp2_mul_u(t, s4); s_fp2_add(rc1, s1, t);
    s_fp2_add(rc2, s1, s2); s_fp2_add(rc2, rc2, s3); s_fp2_sub(rc2, rc2, s0); s_fp2_sub(rc2, rc2, s4);
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}
__aicore__ __attribute__((noinline)) void s_fp6_mul_01(Fp6s& r, const Fp6s& a, const Fp2s& b0, const Fp2s& b1) {
    Fp2s a0b0, a1b1, t0, s0, s1, rc0, rc1, rc2;
    s_fp2_mul(a0b0, a.c0, b0); s_fp2_mul(a1b1, a.c1, b1);
    s_fp2_mul(t0, a.c2, b1); s_fp2_mul_u(t0, t0); s_fp2_add(rc0, a0b0, t0);
    s_fp2_add(s0, a.c0, a.c1); s_fp2_add(s1, b0, b1); s_fp2_mul(rc1, s0, s1);
    s_fp2_sub(rc1, rc1, a0b0); s_fp2_sub(rc1, rc1, a1b1);
    s_fp2_mul(t0, a.c2, b0); s_fp2_add(rc2, t0, a1b1);
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}
__aicore__ __attribute__((noinline)) void s_fp6_mul_1(Fp6s& r, const Fp6s& a, const Fp2s& b1) {
    Fp2s rc0, rc1, rc2;
    s_fp2_mul(rc0, a.c2, b1); s_fp2_mul_u(rc0, rc0);
    s_fp2_mul(rc1, a.c0, b1);
    s_fp2_mul(rc2, a.c1, b1);
    r.c0 = rc0; r.c1 = rc1; r.c2 = rc2;
}
__aicore__ __attribute__((noinline)) void s_fp6_inv(Fp6s& r, const Fp6s& a) {
    Fp2s A, B, C, t0, t1, F, Finv;
    s_fp2_sqr(t0, a.c0); s_fp2_mul(t1, a.c1, a.c2); s_fp2_mul_u(t1, t1); s_fp2_sub(A, t0, t1);
    s_fp2_sqr(t0, a.c2); s_fp2_mul_u(t0, t0); s_fp2_mul(t1, a.c0, a.c1); s_fp2_sub(B, t0, t1);
    s_fp2_sqr(t0, a.c1); s_fp2_mul(t1, a.c0, a.c2); s_fp2_sub(C, t0, t1);
    s_fp2_mul(t0, a.c2, B); s_fp2_mul(t1, a.c1, C); s_fp2_add(t0, t0, t1); s_fp2_mul_u(t0, t0);
    s_fp2_mul(t1, a.c0, A); s_fp2_add(F, t1, t0);
    s_fp2_inv(Finv, F);
    s_fp2_mul(r.c0, A, Finv); s_fp2_mul(r.c1, B, Finv); s_fp2_mul(r.c2, C, Finv);
}

__aicore__ inline void s_fp12_set_one(Fp12s& r) { s_fp6_set_one(r.c0); s_fp6_zero(r.c1); }
__aicore__ inline void s_fp12_copy(Fp12s& r, const Fp12s& a) { s_fp6_copy(r.c0, a.c0); s_fp6_copy(r.c1, a.c1); }
__aicore__ inline void s_fp12_conj(Fp12s& r, const Fp12s& a) { s_fp6_copy(r.c0, a.c0); s_fp6_neg(r.c1, a.c1); }
__aicore__ __attribute__((noinline)) void s_fp12_mul(Fp12s& r, const Fp12s& a, const Fp12s& b) {
    Fp6s t0, t1, t2, t3;
    s_fp6_mul(t0, a.c0, b.c0); s_fp6_mul(t1, a.c1, b.c1);
    s_fp6_add(t2, a.c0, a.c1); s_fp6_add(t3, b.c0, b.c1);
    s_fp6_mul(t2, t2, t3); s_fp6_sub(t2, t2, t0); s_fp6_sub(r.c1, t2, t1);
    s_fp6_mul_v(t3, t1); s_fp6_add(r.c0, t0, t3);
}
__aicore__ __attribute__((noinline)) void s_fp12_sqr(Fp12s& r, const Fp12s& a) {
    Fp6s ab, t0, t1;
    s_fp6_mul(ab, a.c0, a.c1);
    s_fp6_add(t0, a.c0, a.c1); s_fp6_mul_v(t1, a.c1); s_fp6_add(t1, a.c0, t1);
    s_fp6_mul(t0, t0, t1); s_fp6_sub(t0, t0, ab);
    s_fp6_mul_v(t1, ab); s_fp6_sub(r.c0, t0, t1);
    s_fp6_add(r.c1, ab, ab);
}
__aicore__ __attribute__((noinline)) void s_fp12_mul_sparse(Fp12s& r, const Fp12s& a,
                                                            const Fp2s& l00, const Fp2s& l01, const Fp2s& l11) {
    Fp6s t0, t1, t2; Fp2s b01;
    s_fp6_mul_01(t0, a.c0, l00, l01);
    s_fp6_mul_1(t1, a.c1, l11);
    s_fp6_add(t2, a.c0, a.c1); s_fp2_add(b01, l01, l11);
    s_fp6_mul_01(t2, t2, l00, b01);
    s_fp6_sub(t2, t2, t0); s_fp6_sub(r.c1, t2, t1);
    s_fp6_mul_v(t2, t1); s_fp6_add(r.c0, t0, t2);
}
__aicore__ inline void s_fp4_sqr(Fp2s& r0, Fp2s& r1, const Fp2s& a, const Fp2s& b) {
    Fp2s t0, t1, ab, t2;
    s_fp2_sqr(t0, a); s_fp2_sqr(t1, b);
    s_fp2_add(ab, a, b); s_fp2_sqr(t2, ab);
    s_fp2_sub(r1, t2, t0); s_fp2_sub(r1, r1, t1);
    s_fp2_mul_u(t2, t1); s_fp2_add(r0, t0, t2);
}
__aicore__ __attribute__((noinline)) void s_fp12_sqr_cyc(Fp12s& r, const Fp12s& a) {
    Fp2s t00, t01, t10, t11, t20, t21, tmp;
    s_fp4_sqr(t00, t01, a.c0.c0, a.c1.c1);
    s_fp4_sqr(t10, t11, a.c1.c0, a.c0.c2);
    s_fp4_sqr(t20, t21, a.c0.c1, a.c1.c2);
    s_fp2_sub(tmp, t00, a.c0.c0); s_fp2_dbl(tmp, tmp); s_fp2_add(r.c0.c0, t00, tmp);
    s_fp2_add(tmp, t01, a.c1.c1); s_fp2_dbl(tmp, tmp); s_fp2_add(r.c1.c1, t01, tmp);
    s_fp2_sub(tmp, t10, a.c0.c1); s_fp2_dbl(tmp, tmp); s_fp2_add(r.c0.c1, t10, tmp);
    s_fp2_add(tmp, t11, a.c1.c2); s_fp2_dbl(tmp, tmp); s_fp2_add(r.c1.c2, t11, tmp);
    s_fp2_sub(tmp, t20, a.c0.c2); s_fp2_dbl(tmp, tmp); s_fp2_add(r.c0.c2, t20, tmp);
    s_fp2_mul_u(t21, t21);
    s_fp2_add(tmp, t21, a.c1.c0); s_fp2_dbl(tmp, tmp); s_fp2_add(r.c1.c0, t21, tmp);
}
__aicore__ __attribute__((noinline)) void s_fp12_inv(Fp12s& r, const Fp12s& a) {
    Fp6s t0, t1, t2;
    s_fp6_sqr(t0, a.c0); s_fp6_sqr(t1, a.c1); s_fp6_mul_v(t1, t1);
    s_fp6_sub(t0, t0, t1); s_fp6_inv(t2, t0);
    s_fp6_mul(r.c0, a.c0, t2); s_fp6_mul(r.c1, a.c1, t2); s_fp6_neg(r.c1, r.c1);
}
__aicore__ __attribute__((noinline)) void s_fp12_frob1(Fp12s& r, const Fp12s& a) {
    U256s w1, v1, w3, v2, w5;
    s_fp_load(w1, SM9_FROB_W1_M256); s_fp_load(v1, SM9_FROB_V1_M256);
    s_fp_load(w3, SM9_FROB_W3_M256); s_fp_load(v2, SM9_FROB_V2_M256); s_fp_load(w5, SM9_FROB_W5_M256);
    Fp2s t;
    s_fp2_conj(r.c0.c0, a.c0.c0);
    s_fp2_conj(t, a.c0.c1); s_fp2_mul_fp(r.c0.c1, t, v1);
    s_fp2_conj(t, a.c0.c2); s_fp2_mul_fp(r.c0.c2, t, v2);
    s_fp2_conj(t, a.c1.c0); s_fp2_mul_fp(r.c1.c0, t, w1);
    s_fp2_conj(t, a.c1.c1); s_fp2_mul_fp(r.c1.c1, t, w3);
    s_fp2_conj(t, a.c1.c2); s_fp2_mul_fp(r.c1.c2, t, w5);
}
__aicore__ __attribute__((noinline)) void s_fp12_frob2(Fp12s& r, const Fp12s& a) {
    U256s v1, v2; s_fp_load(v1, SM9_FROB_V1_M256); s_fp_load(v2, SM9_FROB_V2_M256);
    Fp2s t;
    s_fp2_copy(r.c0.c0, a.c0.c0);
    s_fp2_mul_fp(r.c0.c1, a.c0.c1, v2);
    s_fp2_mul_fp(t, a.c0.c2, v1); s_fp2_neg(r.c0.c2, t);
    s_fp2_mul_fp(r.c1.c0, a.c1.c0, v1);
    s_fp2_neg(r.c1.c1, a.c1.c1);
    s_fp2_mul_fp(t, a.c1.c2, v2); s_fp2_neg(r.c1.c2, t);
}
__aicore__ __attribute__((noinline)) void s_fp12_frob3(Fp12s& r, const Fp12s& a) {
    U256s w3; s_fp_load(w3, SM9_FROB_W3_M256);
    Fp2s t;
    s_fp2_conj(r.c0.c0, a.c0.c0);
    s_fp2_conj(t, a.c0.c1); s_fp2_neg(r.c0.c1, t);
    s_fp2_conj(r.c0.c2, a.c0.c2);
    s_fp2_conj(t, a.c1.c0); s_fp2_mul_fp(r.c1.c0, t, w3);
    s_fp2_conj(t, a.c1.c1); s_fp2_mul_fp(t, t, w3); s_fp2_neg(r.c1.c1, t);
    s_fp2_conj(t, a.c1.c2); s_fp2_mul_fp(r.c1.c2, t, w3);
}
__aicore__ inline void s_fp12_norm_to_m256(Fp12s& r, const Fp12s& a) {
    const U256s* s = (const U256s*)&a; U256s* d = (U256s*)&r;
    for (int i = 0; i < 12; ++i) s_fp_to_m256(d[i], s[i]);
}
__aicore__ inline void s_fp12_m256_to_norm(Fp12s& r, const Fp12s& a) {
    const U256s* s = (const U256s*)&a; U256s* d = (U256s*)&r;
    for (int i = 0; i < 12; ++i) s_fp_from_m256(d[i], s[i]);
}
__aicore__ inline void s_fp12_m256_to_m260(Fp12s& r, const Fp12s& a) {
    const U256s* s = (const U256s*)&a; U256s* d = (U256s*)&r;
    for (int i = 0; i < 12; ++i) s_m256_to_m260(d[i], s[i]);
}

// ============================================================================
// Scalar G1 / G2 / Optimal Ate Pairing (Mont R = 2^256)
// ============================================================================
struct G1JacS { U256s X, Y, Z; bool inf; };
struct G2JacS { Fp2s X, Y, Z; bool inf; };
struct G2HomS { Fp2s X, Y, Z; };

__aicore__ inline void s_g1_set_inf(G1JacS& R) { u256_zero(R.X); s_fp_set_one(R.Y); u256_zero(R.Z); R.inf = true; }
__aicore__ inline void s_g1_from_aff(G1JacS& R, const G1Affs& P) { u256_copy(R.X, P.x); u256_copy(R.Y, P.y); s_fp_set_one(R.Z); R.inf = false; }
__aicore__ __attribute__((noinline)) void s_g1_dbl(G1JacS& R, const G1JacS& P) {
    if (P.inf || u256_is_zero(P.Y)) { s_g1_set_inf(R); return; }
    U256s A, B, C, D, E, F, X3, Y3, Z3, t;
    s_fp_sqr(A, P.X); s_fp_sqr(B, P.Y); s_fp_sqr(C, B);
    s_fp_add(t, P.X, B); s_fp_sqr(D, t); s_fp_sub(D, D, A); s_fp_sub(D, D, C); s_fp_dbl(D, D);
    s_fp_tpl(E, A); s_fp_sqr(F, E);
    s_fp_dbl(t, D); s_fp_sub(X3, F, t);
    s_fp_sub(t, D, X3); s_fp_mul(Y3, E, t);
    s_fp_dbl(t, C); s_fp_dbl(t, t); s_fp_dbl(t, t); s_fp_sub(Y3, Y3, t);
    s_fp_mul(Z3, P.Y, P.Z); s_fp_dbl(Z3, Z3);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}
__aicore__ __attribute__((noinline)) void s_g1_madd(G1JacS& R, const G1JacS& P, const G1Affs& Q) {
    if (P.inf) { s_g1_from_aff(R, Q); return; }
    U256s z1z1, u2, s2, h, hh, i4, j, r, v, x3, y3, z3, t;
    s_fp_sqr(z1z1, P.Z); s_fp_mul(u2, Q.x, z1z1);
    s_fp_mul(t, P.Z, z1z1); s_fp_mul(s2, Q.y, t);
    s_fp_sub(h, u2, P.X); s_fp_sub(r, s2, P.Y);
    if (u256_is_zero(h)) { if (u256_is_zero(r)) { s_g1_dbl(R, P); return; } s_g1_set_inf(R); return; }
    s_fp_sqr(hh, h); s_fp_dbl(i4, hh); s_fp_dbl(i4, i4); s_fp_mul(j, h, i4);
    s_fp_dbl(r, r); s_fp_mul(v, P.X, i4);
    s_fp_sqr(x3, r); s_fp_sub(x3, x3, j); s_fp_dbl(t, v); s_fp_sub(x3, x3, t);
    s_fp_sub(t, v, x3); s_fp_mul(y3, r, t);
    s_fp_mul(t, P.Y, j); s_fp_dbl(t, t); s_fp_sub(y3, y3, t);
    s_fp_add(t, P.Z, h); s_fp_sqr(z3, t); s_fp_sub(z3, z3, z1z1); s_fp_sub(z3, z3, hh);
    R.X = x3; R.Y = y3; R.Z = z3; R.inf = false;
}
__aicore__ __attribute__((noinline)) void s_g1_to_aff(G1Affs& out, const G1JacS& P) {
    if (P.inf) { u256_zero(out.x); u256_zero(out.y); return; }
    U256s zi, z2, z3;
    s_fp_inv_m256(zi, P.Z); s_fp_sqr(z2, zi); s_fp_mul(z3, z2, zi);
    s_fp_mul(out.x, P.X, z2); s_fp_mul(out.y, P.Y, z3);
}

__aicore__ inline void s_g2_set_inf(G2JacS& R) { s_fp2_zero(R.X); s_fp2_set_one(R.Y); s_fp2_zero(R.Z); R.inf = true; }
__aicore__ inline void s_g2_from_aff(G2JacS& R, const G2Affs& P) { s_fp2_copy(R.X, P.x); s_fp2_copy(R.Y, P.y); s_fp2_set_one(R.Z); R.inf = false; }
__aicore__ __attribute__((noinline)) void s_g2_dbl(G2JacS& R, const G2JacS& P) {
    if (P.inf || s_fp2_is_zero(P.Y)) { s_g2_set_inf(R); return; }
    Fp2s A, B, C, D, E, F, X3, Y3, Z3, t;
    s_fp2_sqr(A, P.X); s_fp2_sqr(B, P.Y); s_fp2_sqr(C, B);
    s_fp2_add(t, P.X, B); s_fp2_sqr(D, t); s_fp2_sub(D, D, A); s_fp2_sub(D, D, C); s_fp2_dbl(D, D);
    s_fp2_tpl(E, A); s_fp2_sqr(F, E);
    s_fp2_dbl(t, D); s_fp2_sub(X3, F, t);
    s_fp2_sub(t, D, X3); s_fp2_mul(Y3, E, t);
    s_fp2_dbl(t, C); s_fp2_dbl(t, t); s_fp2_dbl(t, t); s_fp2_sub(Y3, Y3, t);
    s_fp2_mul(Z3, P.Y, P.Z); s_fp2_dbl(Z3, Z3);
    R.X = X3; R.Y = Y3; R.Z = Z3; R.inf = false;
}
__aicore__ __attribute__((noinline)) void s_g2_madd(G2JacS& R, const G2JacS& P, const G2Affs& Q) {
    if (P.inf) { s_g2_from_aff(R, Q); return; }
    Fp2s z1z1, u2, s2, h, hh, i4, j, r, v, x3, y3, z3, t;
    s_fp2_sqr(z1z1, P.Z); s_fp2_mul(u2, Q.x, z1z1);
    s_fp2_mul(t, P.Z, z1z1); s_fp2_mul(s2, Q.y, t);
    s_fp2_sub(h, u2, P.X); s_fp2_sub(r, s2, P.Y);
    if (s_fp2_is_zero(h)) { if (s_fp2_is_zero(r)) { s_g2_dbl(R, P); return; } s_g2_set_inf(R); return; }
    s_fp2_sqr(hh, h); s_fp2_dbl(i4, hh); s_fp2_dbl(i4, i4); s_fp2_mul(j, h, i4);
    s_fp2_dbl(r, r); s_fp2_mul(v, P.X, i4);
    s_fp2_sqr(x3, r); s_fp2_sub(x3, x3, j); s_fp2_dbl(t, v); s_fp2_sub(x3, x3, t);
    s_fp2_sub(t, v, x3); s_fp2_mul(y3, r, t);
    s_fp2_mul(t, P.Y, j); s_fp2_dbl(t, t); s_fp2_sub(y3, y3, t);
    s_fp2_add(t, P.Z, h); s_fp2_sqr(z3, t); s_fp2_sub(z3, z3, z1z1); s_fp2_sub(z3, z3, hh);
    R.X = x3; R.Y = y3; R.Z = z3; R.inf = false;
}
__aicore__ __attribute__((noinline)) void s_g2_to_aff(G2Affs& out, const G2JacS& P) {
    if (P.inf) { s_fp2_zero(out.x); s_fp2_zero(out.y); return; }
    Fp2s zi, z2, z3;
    s_fp2_inv(zi, P.Z); s_fp2_sqr(z2, zi); s_fp2_mul(z3, z2, zi);
    s_fp2_mul(out.x, P.X, z2); s_fp2_mul(out.y, P.Y, z3);
}
__aicore__ inline void s_g2_frob1(G2Affs& R, const G2Affs& Q) {
    U256s iv1, iw3; s_fp_load(iv1, SM9_INV_FROB_V1_M256); s_fp_load(iw3, SM9_INV_FROB_W3_M256);
    Fp2s t;
    s_fp2_conj(t, Q.x); s_fp2_mul_fp(R.x, t, iv1);
    s_fp2_conj(t, Q.y); s_fp2_mul_fp(R.y, t, iw3);
}
__aicore__ inline void s_g2_frob2(G2Affs& R, const G2Affs& Q) {
    U256s iv1sq; s_fp_load(iv1sq, SM9_INV_FROB_V1_SQ_M256);
    s_fp2_mul_fp(R.x, Q.x, iv1sq); s_fp2_neg(R.y, Q.y);
}
__aicore__ inline void s_g2_frob2_neg(G2Affs& R, const G2Affs& Q) {
    U256s iv1sq; s_fp_load(iv1sq, SM9_INV_FROB_V1_SQ_M256);
    s_fp2_mul_fp(R.x, Q.x, iv1sq); s_fp2_copy(R.y, Q.y);
}
__aicore__ inline void s_g2_frob3(G2Affs& R, const G2Affs& Q) { G2Affs t; s_g2_frob2(t, Q); s_g2_frob1(R, t); }
__aicore__ inline void s_g2_jac_frob1(G2JacS& P) {
    if (P.inf) return;
    U256s iv1, iw3; s_fp_load(iv1, SM9_INV_FROB_V1_M256); s_fp_load(iw3, SM9_INV_FROB_W3_M256);
    Fp2s t;
    s_fp2_conj(t, P.X); s_fp2_mul_fp(P.X, t, iv1);
    s_fp2_conj(t, P.Y); s_fp2_mul_fp(P.Y, t, iw3);
    s_fp2_conj(P.Z, P.Z);
}

// Fast exact Frobenius G2 subgroup membership check on E'(Fp2): [2t](Q+psi^2(Q))+Q+psi^3(Q)==O
__aicore__ __attribute__((noinline)) bool s_g2_is_in_subgroup(const G2Affs& Q) {
    G2Affs Q2, Q3; s_g2_frob2(Q2, Q); s_g2_frob3(Q3, Q);
    G2JacS s0, acc; s_g2_from_aff(s0, Q); s_g2_madd(s0, s0, Q2);
    if (s0.inf) {
        s_g2_set_inf(acc);
    } else {
        G2Affs s0a; s_g2_to_aff(s0a, s0);
        constexpr uint64_t TWO_T = 0xC000000000B1F314ULL;
        s_g2_from_aff(acc, s0a);
        for (int bit = 62; bit >= 0; --bit) {
            s_g2_dbl(acc, acc);
            if ((TWO_T >> bit) & 1ULL) s_g2_madd(acc, acc, s0a);
        }
    }
    s_g2_madd(acc, acc, Q);
    s_g2_madd(acc, acc, Q3);
    return acc.inf;
}

// ============================================================================
// Zero-__int128 Scalar Decompositions (2D-GLV for G1, 4D-GLS CVP & w5 for G2/GT)
// ============================================================================
__aicore__ inline void glv_mul128_lo3_s(uint64_t x0, uint64_t x1, uint64_t y0, uint64_t y1, uint64_t o[3]) {
    uint64_t p00l, p00h, p01l, p01h, p10l, p10h, p11l, p11h;
    mul64x64_s(p00l, p00h, x0, y0);
    mul64x64_s(p01l, p01h, x0, y1);
    mul64x64_s(p10l, p10h, x1, y0);
    mul64x64_s(p11l, p11h, x1, y1);
    o[0] = p00l;
    uint64_t s1 = p00h + p01l, c1 = (s1 < p00h) ? 1ULL : 0ULL;
    uint64_t s2 = s1 + p10l,   c2 = (s2 < s1)   ? 1ULL : 0ULL;
    o[1] = s2;
    o[2] = c1 + c2 + p01h + p10h + p11l;
}
__aicore__ inline void glv_add3_s(const uint64_t a[3], const uint64_t b[3], uint64_t o[3]) {
    uint64_t c = 0ULL;
    for (int i = 0; i < 3; ++i) {
        uint64_t s1 = a[i] + b[i], c1 = (s1 < a[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + c,      c2 = (s2 < s1)   ? 1ULL : 0ULL;
        o[i] = s2; c = c1 + c2;
    }
}
__aicore__ inline void glv_sub3_s(const uint64_t a[3], const uint64_t b[3], uint64_t o[3]) {
    uint64_t bw = 0ULL;
    for (int i = 0; i < 3; ++i) {
        uint64_t b1 = b[i] + bw, bw1 = (b1 < b[i]) ? 1ULL : 0ULL;
        uint64_t bw2 = (a[i] < b1) ? 1ULL : 0ULL;
        o[i] = a[i] - b1; bw = bw1 + bw2;
    }
}
__aicore__ inline void glv_neg3_s(uint64_t a[3]) {
    uint64_t z[3] = {0,0,0}, r[3];
    glv_sub3_s(z, a, r);
    a[0] = r[0]; a[1] = r[1]; a[2] = r[2];
}

// Fast exact high-256 of k * b where b has only NB non-zero 32-bit words
template <int NB>
__aicore__ inline void u256_mul_hi_nw_s(U256s& hi, const U256s& a, const uint32_t b[NB]) {
    uint32_t acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    for (int j = 0; j < NB; ++j) {
        uint64_t bj = b[j];
        uint64_t cy = 0ULL;
        for (int i = 0; i < 8; ++i) {
            uint64_t prod = (uint64_t)a.v[i] * bj + acc[i + j] + cy;
            acc[i + j] = (uint32_t)prod;
            cy = prod >> 32;
        }
        acc[j + 8] = (uint32_t)cy;
    }
    for (int i = 0; i < 8; ++i) hi.v[i] = acc[i + 8];
}

__aicore__ __attribute__((noinline)) void glv_decompose_g1_s(uint64_t d1[3], bool& neg1,
                                                             uint64_t d2[3], bool& neg2,
                                                             const U256s& k) {
    const uint32_t g1[3] = {0xF17B78D1u, 0x0DB20A88u, 1u};
    const uint32_t g2[5] = {0x8B6E04A9u, 0x7600F27Cu, 0x10C41C30u, 0x2F684BDAu, 1u};
    U256s u1_u, u2_u;
    u256_mul_hi_nw_s<3>(u1_u, k, g1);
    u256_mul_hi_nw_s<5>(u2_u, k, g2);
    uint64_t u1_0 = ((uint64_t)u1_u.v[1] << 32) | u1_u.v[0], u1_1 = (uint64_t)u1_u.v[2];
    uint64_t u2_0 = ((uint64_t)u2_u.v[1] << 32) | u2_u.v[0];
    uint64_t u2_1 = ((uint64_t)u2_u.v[3] << 32) | u2_u.v[2];

    uint64_t kv[3] = {
        ((uint64_t)k.v[1] << 32) | k.v[0],
        ((uint64_t)k.v[3] << 32) | k.v[2],
        ((uint64_t)k.v[5] << 32) | k.v[4]
    };
    uint64_t p1[3], p2[3], sv[3];
    glv_mul128_lo3_s(u1_0, u1_1, 0xC000000000B1F315ULL, 0ULL, p1);
    glv_mul128_lo3_s(u2_0, u2_1, 0x8000B98B0E165C81ULL, 0xD8000000019062EEULL, p2);
    glv_add3_s(p1, p2, sv); glv_sub3_s(kv, sv, d1);
    neg1 = ((d1[2] >> 63) != 0ULL); if (neg1) glv_neg3_s(d1);

    glv_mul128_lo3_s(u1_0, u1_1, 0xC000B98B0D64696CULL, 0xD8000000019062EDULL, p1);
    glv_mul128_lo3_s(u2_0, u2_1, 0xC000000000B1F315ULL, 0ULL, p2);
    glv_sub3_s(p1, p2, d2);
    neg2 = ((d2[2] >> 63) != 0ULL); if (neg2) glv_neg3_s(d2);
}

// Precomputed 20 x 4 exact CVP lattice vectors v[idx][j] = m*T + d (ZERO muls in CVP loop!)
static constexpr U128s SM9_GLS_CVP_V[20][4] = {
    {{0x3FFFFFFFFF4E0CECULL,0xFFFFFFFFFFFFFFFFULL}, {0x9FFFFFFFFFA70675ULL,0xFFFFFFFFFFFFFFFFULL}, {0x600000000058F98AULL,0x0000000000000000ULL}, {0x9FFFFFFFFFA70676ULL,0xFFFFFFFFFFFFFFFFULL}},
    {{0x9FFFFFFFFFA70675ULL,0xFFFFFFFFFFFFFFFFULL}, {0x9FFFFFFFFFA70676ULL,0xFFFFFFFFFFFFFFFFULL}, {0x9FFFFFFFFFA70676ULL,0xFFFFFFFFFFFFFFFFULL}, {0xC000000000B1F314ULL,0x0000000000000000ULL}},
    {{0xC000000000B1F315ULL,0x0000000000000000ULL}, {0x0000000000000000ULL,0x0000000000000000ULL}, {0xC000000000B1F314ULL,0x0000000000000000ULL}, {0x0000000000000001ULL,0x0000000000000000ULL}},
    {{0x0000000000000001ULL,0x0000000000000000ULL}, {0x3FFFFFFFFF4E0CEBULL,0xFFFFFFFFFFFFFFFFULL}, {0xFFFFFFFFFFFFFFFFULL,0xFFFFFFFFFFFFFFFFULL}, {0x3FFFFFFFFF4E0CECULL,0xFFFFFFFFFFFFFFFFULL}},
    {{0xDFFFFFFFFEF51361ULL,0xFFFFFFFFFFFFFFFEULL}, {0x3FFFFFFFFF4E0CEBULL,0xFFFFFFFFFFFFFFFFULL}, {0x0000000000000000ULL,0x0000000000000000ULL}, {0x600000000058F98AULL,0x0000000000000000ULL}},
    {{0x9FFFFFFFFFA70677ULL,0xFFFFFFFFFFFFFFFFULL}, {0xFFFFFFFFFFFFFFFFULL,0xFFFFFFFFFFFFFFFFULL}, {0xC000000000B1F314ULL,0x0000000000000000ULL}, {0xDFFFFFFFFEF51362ULL,0xFFFFFFFFFFFFFFFEULL}},
    {{0x600000000058F98AULL,0x0000000000000000ULL}, {0x9FFFFFFFFFA70676ULL,0xFFFFFFFFFFFFFFFFULL}, {0x600000000058F98AULL,0x0000000000000000ULL}, {0xC000000000B1F315ULL,0x0000000000000000ULL}},
    {{0x9FFFFFFFFFA70676ULL,0xFFFFFFFFFFFFFFFFULL}, {0xDFFFFFFFFEF51361ULL,0xFFFFFFFFFFFFFFFEULL}, {0x9FFFFFFFFFA70675ULL,0xFFFFFFFFFFFFFFFFULL}, {0x0000000000000000ULL,0x0000000000000000ULL}},
    {{0x0000000000000001ULL,0x0000000000000000ULL}, {0x9FFFFFFFFFA70675ULL,0xFFFFFFFFFFFFFFFFULL}, {0x20000000010AEC9EULL,0x0000000000000001ULL}, {0x9FFFFFFFFFA70677ULL,0xFFFFFFFFFFFFFFFFULL}},
    {{0xC000000000B1F315ULL,0x0000000000000000ULL}, {0x9FFFFFFFFFA70676ULL,0xFFFFFFFFFFFFFFFFULL}, {0x9FFFFFFFFFA70675ULL,0xFFFFFFFFFFFFFFFFULL}, {0x9FFFFFFFFFA70676ULL,0xFFFFFFFFFFFFFFFFULL}},
    {{0xC000000000B1F316ULL,0x0000000000000000ULL}, {0x3FFFFFFFFF4E0CEBULL,0xFFFFFFFFFFFFFFFFULL}, {0xC000000000B1F313ULL,0x0000000000000000ULL}, {0x3FFFFFFFFF4E0CEDULL,0xFFFFFFFFFFFFFFFFULL}},
    {{0xC000000000B1F314ULL,0x0000000000000000ULL}, {0xC000000000B1F315ULL,0x0000000000000000ULL}, {0xC000000000B1F315ULL,0x0000000000000000ULL}, {0xC000000000B1F315ULL,0x0000000000000000ULL}},
    {{0x600000000058F98AULL,0x0000000000000000ULL}, {0x3FFFFFFFFF4E0CECULL,0xFFFFFFFFFFFFFFFFULL}, {0x3FFFFFFFFF4E0CEBULL,0xFFFFFFFFFFFFFFFFULL}, {0x600000000058F98AULL,0x0000000000000000ULL}},
    {{0x600000000058F98BULL,0x0000000000000000ULL}, {0xDFFFFFFFFEF51361ULL,0xFFFFFFFFFFFFFFFEULL}, {0x600000000058F989ULL,0x0000000000000000ULL}, {0x0000000000000001ULL,0x0000000000000000ULL}},
    {{0x9FFFFFFFFFA70676ULL,0xFFFFFFFFFFFFFFFFULL}, {0x3FFFFFFFFF4E0CEBULL,0xFFFFFFFFFFFFFFFFULL}, {0xC000000000B1F314ULL,0x0000000000000000ULL}, {0x600000000058F98BULL,0x0000000000000000ULL}},
    {{0x0000000000000000ULL,0x0000000000000000ULL}, {0x600000000058F98AULL,0x0000000000000000ULL}, {0x20000000010AEC9FULL,0x0000000000000001ULL}, {0x600000000058F98BULL,0x0000000000000000ULL}},
    {{0x20000000010AECA0ULL,0x0000000000000001ULL}, {0x0000000000000000ULL,0x0000000000000000ULL}, {0xFFFFFFFFFFFFFFFFULL,0xFFFFFFFFFFFFFFFFULL}, {0xDFFFFFFFFEF51362ULL,0xFFFFFFFFFFFFFFFEULL}},
    {{0x9FFFFFFFFFA70675ULL,0xFFFFFFFFFFFFFFFFULL}, {0x0000000000000000ULL,0x0000000000000000ULL}, {0xC000000000B1F315ULL,0x0000000000000000ULL}, {0x20000000010AEC9FULL,0x0000000000000001ULL}},
    {{0x20000000010AEC9EULL,0x0000000000000001ULL}, {0x0000000000000001ULL,0x0000000000000000ULL}, {0x0000000000000000ULL,0x0000000000000000ULL}, {0x20000000010AEC9FULL,0x0000000000000001ULL}},
    {{0x20000000010AEC9FULL,0x0000000000000001ULL}, {0x3FFFFFFFFF4E0CECULL,0xFFFFFFFFFFFFFFFFULL}, {0xFFFFFFFFFFFFFFFFULL,0xFFFFFFFFFFFFFFFFULL}, {0x600000000058F98BULL,0x0000000000000000ULL}},
};

__aicore__ inline U128s gls_rnd_hi_s(const U256s& hi) {
    U128s v = {((uint64_t)hi.v[3] << 32) | hi.v[2], ((uint64_t)hi.v[5] << 32) | hi.v[4]};
    return add128_s(v, {(uint64_t)(hi.v[1] >> 31), 0ULL});
}
__aicore__ inline U128s gls_mul_rnd_s(const U256s& k, const U256s& g) {
    U256s hi; u256_mul_hi_s(hi, k, g);
    return gls_rnd_hi_s(hi);
}
__aicore__ inline U128s gls_max4_s(const U128s a[4]) {
    U128s m = abs128_s(a[0]);
    for (int j = 1; j < 4; ++j) { U128s aj = abs128_s(a[j]); if (cmp128_u_s(aj, m) > 0) m = aj; }
    return m;
}
__aicore__ inline U128s dbl128_s(U128s a) {
    return {a.lo << 1, (a.hi << 1) | (a.lo >> 63)};
}

__aicore__ __attribute__((noinline)) void gls_decompose_4d_cvp_s(uint64_t k_abs[4], bool k_neg[4], const U256s& k) {
    const U256s g0 = {{0x210396A3u,0x72EDBC8Eu,0x005A094Eu,0x7EE62E24u,0xE3EC39C4u,0x097BA41Au,0xC6B2FE2Du,0x71C71C71u}};
    const U256s g1 = {{0x09BE79EEu,0x80F6F61Au,0x879C4CE6u,0xF80D28DFu,0xE3EC39C3u,0x097BA41Au,0xC6B2FE2Du,0x71C71C71u}};
    const U256s g2 = {{0xF0ABCA5Au,0x40A22407u,0x83CA9524u,0x7A195F42u,0xB7145757u,0xE38EFC5Bu,0x8D65FC58u,0xE38E38E3u}};
    const uint32_t g3_5[5] = {0x19E19311u,0x4B859AF4u,0xF17B78D1u,0x0DB20A88u,0x00000001u};
    U256s hi3; u256_mul_hi_nw_s<5>(hi3, k, g3_5);
    U128s u0 = gls_mul_rnd_s(k, g0), u1 = gls_mul_rnd_s(k, g1);
    U128s u2 = neg128_s(gls_mul_rnd_s(k, g2)), u3 = neg128_s(gls_rnd_hi_s(hi3));
    const uint64_t T = 0x600000000058F98AULL;
    // Share ONLY 4 mul128_u64_s calls instead of 12!
    U128s p0 = mul128_u64_s(u0, T), p1 = mul128_u64_s(u1, T);
    U128s p2 = mul128_u64_s(u2, T), p3 = mul128_u64_s(u3, T);
    U128s p0_2 = dbl128_s(p0), p1_2 = dbl128_s(p1), p2_2 = dbl128_s(p2), p3_2 = dbl128_s(p3);
    U128s klo = {((uint64_t)k.v[1] << 32) | k.v[0], ((uint64_t)k.v[3] << 32) | k.v[2]};
    U128s ks[4];
    ks[0] = sub128_s(klo, sub128_s(sub128_s(add128_s(add128_s(p0_2, u0), u1), p2_2), add128_s(p3, u3)));
    ks[1] = add128_s(add128_s(add128_s(p1_2, u1), add128_s(p2, u2)), p3);
    ks[2] = add128_s(sub128_s(add128_s(neg128_s(p0_2), u1), p2), p3);
    ks[3] = sub128_s(add128_s(add128_s(neg128_s(u0), p1_2), p2), p3_2);

    const U128s thresh = {0x9003000000000000ULL, 0ULL};
    U128s bm = gls_max4_s(ks);
    if (cmp128_u_s(bm, thresh) > 0) {
        U128s best[4] = {ks[0], ks[1], ks[2], ks[3]};
        for (int idx = 0; idx < 20; ++idx) {
            const U128s* v = SM9_GLS_CVP_V[idx];
            U128s cm_s[4], cm_a[4];
            for (int j = 0; j < 4; ++j) {
                cm_s[j] = sub128_s(ks[j], v[j]);
                cm_a[j] = add128_s(ks[j], v[j]);
            }
            U128s ms = gls_max4_s(cm_s);
            if (cmp128_u_s(ms, bm) < 0) { bm = ms; for (int j = 0; j < 4; ++j) best[j] = cm_s[j]; }
            U128s ma = gls_max4_s(cm_a);
            if (cmp128_u_s(ma, bm) < 0) { bm = ma; for (int j = 0; j < 4; ++j) best[j] = cm_a[j]; }
            if (cmp128_u_s(bm, thresh) <= 0) break;
        }
        for (int j = 0; j < 4; ++j) ks[j] = best[j];
    }
    for (int j = 0; j < 4; ++j) {
        k_neg[j] = is_neg128_s(ks[j]);
        k_abs[j] = abs128_s(ks[j]).lo;
    }
}

__aicore__ inline void gls_u64_to_w5_digits(int8_t digs[4][13], const uint64_t k_abs[4], const bool k_neg[4]) {
    for (int j = 0; j < 4; ++j) {
        uint64_t rem = k_abs[j];
        int32_t carry = 0;
        for (int w = 0; w < 12; ++w) {
            int32_t v = (int32_t)(rem & 31ULL) + carry;
            rem >>= 5;
            if (v >= 16) { v -= 32; carry = 1; } else carry = 0;
            digs[j][w] = (int8_t)(k_neg[j] ? -v : v);
        }
        int32_t top = (int32_t)rem + carry;
        digs[j][12] = (int8_t)(k_neg[j] ? -top : top);
    }
}

// ============================================================================
// Scalar Pairing (Costello Homogeneous Projective + Scott + Karabina)
// ============================================================================
__aicore__ __attribute__((noinline)) void s_line_dbl(G2HomS& T, Fp2s& l00, Fp2s& l01, Fp2s& l11,
                                                     const U256s& x3P, const U256s& neg_yP) {
    Fp2s A, B, C, E, F, G, H, t0, t1;
    s_fp2_mul(t0, T.X, T.Y); s_fp2_half(A, t0);
    s_fp2_sqr(B, T.Y); s_fp2_sqr(C, T.Z);
    s_fp2_mul_3bprime(E, C); s_fp2_tpl(F, E);
    s_fp2_add(t0, B, F); s_fp2_half(G, t0);
    s_fp2_add(t0, T.Y, T.Z); s_fp2_sqr(H, t0); s_fp2_sub(H, H, B); s_fp2_sub(H, H, C);
    s_fp2_sub(l00, E, B);
    s_fp2_sqr(t1, T.X); s_fp2_mul_fp(l01, t1, x3P);
    s_fp2_mul_fp(l11, H, neg_yP);
    s_fp2_sub(t0, B, F); s_fp2_mul(T.X, A, t0);
    s_fp2_sqr(t0, G); s_fp2_sqr(t1, E); s_fp2_tpl(t1, t1); s_fp2_sub(T.Y, t0, t1);
    s_fp2_mul(T.Z, B, H);
}
__aicore__ __attribute__((noinline)) void s_line_add(G2HomS& T, const G2Affs& Q,
                                                     Fp2s& l00, Fp2s& l01, Fp2s& l11,
                                                     const U256s& neg_xP, const U256s& yP) {
    Fp2s theta, lambda, C, D, E, F, G, H, t0, t1;
    s_fp2_mul(t0, Q.y, T.Z); s_fp2_sub(theta, T.Y, t0);
    s_fp2_mul(t0, Q.x, T.Z); s_fp2_sub(lambda, T.X, t0);
    s_fp2_sqr(C, theta); s_fp2_sqr(D, lambda);
    s_fp2_mul(E, lambda, D); s_fp2_mul(F, T.Z, C); s_fp2_mul(G, T.X, D);
    s_fp2_add(H, E, F); s_fp2_sub(H, H, G); s_fp2_sub(H, H, G);
    s_fp2_mul(t0, theta, Q.x); s_fp2_mul(t1, lambda, Q.y); s_fp2_sub(l00, t0, t1);
    s_fp2_mul_fp(l01, theta, neg_xP);
    s_fp2_mul_fp(l11, lambda, yP);
    s_fp2_mul(T.X, lambda, H);
    s_fp2_sub(t0, G, H); s_fp2_mul(t1, theta, t0); s_fp2_mul(t0, T.Y, E); s_fp2_sub(T.Y, t1, t0);
    s_fp2_mul(T.Z, T.Z, E);
}
__aicore__ __attribute__((noinline)) void s_fp12_exp_t_cyc(Fp12s& r, const Fp12s& a) {
    Fp12s ainv; s_fp12_conj(ainv, a);
    s_fp12_copy(r, a);
    s_fp12_sqr_cyc(r, r); s_fp12_sqr_cyc(r, r); s_fp12_mul(r, r, ainv);
    for (int s = 0; s < 38; ++s) s_fp12_sqr_cyc(r, r);
    s_fp12_mul(r, r, a);
    for (int bit = 22; bit >= 0; --bit) {
        s_fp12_sqr_cyc(r, r);
        if (bit == 16 || bit == 9 || bit == 3 || bit == 1) s_fp12_mul(r, r, a);
        else if (bit == 21 || bit == 19 || bit == 11 || bit == 7) s_fp12_mul(r, r, ainv);
    }
}
__aicore__ __attribute__((noinline)) void s_sm9_pairing_m256(Fp12s& out, const G1Affs& P, const G2Affs& Q) {
    U256s neg_xP, neg_yP, x3P;
    s_fp_neg(neg_xP, P.x); s_fp_neg(neg_yP, P.y); s_fp_tpl(x3P, P.x);
    G2Affs negQ; s_fp2_copy(negQ.x, Q.x); s_fp2_neg(negQ.y, Q.y);
    G2HomS T; s_fp2_copy(T.X, Q.x); s_fp2_copy(T.Y, Q.y); s_fp2_set_one(T.Z);
    Fp12s f; Fp2s l00, l01, l11;
    s_line_dbl(T, l00, l01, l11, x3P, neg_yP);
    s_fp6_zero(f.c0); s_fp6_zero(f.c1);
    s_fp2_copy(f.c0.c0, l00); s_fp2_copy(f.c0.c1, l01); s_fp2_copy(f.c1.c1, l11);
    for (int bit = 63; bit >= 0; --bit) {
        s_fp12_sqr(f, f);
        s_line_dbl(T, l00, l01, l11, x3P, neg_yP);
        s_fp12_mul_sparse(f, f, l00, l01, l11);
        if (bit == 62 || bit == 25 || bit == 21 || bit == 8 || bit == 6) {
            s_line_add(T, Q, l00, l01, l11, neg_xP, P.y);
            s_fp12_mul_sparse(f, f, l00, l01, l11);
        } else if (bit == 19 || bit == 17 || bit == 13 || bit == 11 || bit == 1) {
            s_line_add(T, negQ, l00, l01, l11, neg_xP, P.y);
            s_fp12_mul_sparse(f, f, l00, l01, l11);
        }
    }
    G2Affs Qf;
    s_g2_frob1(Qf, Q);     s_line_add(T, Qf, l00, l01, l11, neg_xP, P.y); s_fp12_mul_sparse(f, f, l00, l01, l11);
    s_g2_frob2_neg(Qf, Q); s_line_add(T, Qf, l00, l01, l11, neg_xP, P.y); s_fp12_mul_sparse(f, f, l00, l01, l11);

    Fp12s ft1, ft2, T0, T1, tmp;
    s_fp12_inv(T0, f); s_fp12_conj(T1, f); s_fp12_mul(T0, T1, T0);
    s_fp12_frob2(T1, T0); s_fp12_mul(f, T1, T0);
    s_fp12_exp_t_cyc(ft1, f); s_fp12_exp_t_cyc(ft2, ft1); s_fp12_exp_t_cyc(T0, ft2);
    s_fp12_frob1(tmp, T0); s_fp12_mul(T0, T0, tmp); s_fp12_conj(T0, T0); s_fp12_sqr_cyc(T0, T0);
    s_fp12_frob1(tmp, ft2); s_fp12_mul(tmp, ft1, tmp); s_fp12_conj(tmp, tmp); s_fp12_mul(T0, T0, tmp);
    s_fp12_conj(tmp, ft2); s_fp12_mul(T0, T0, tmp); s_fp12_mul(T1, T0, tmp);
    s_fp12_frob1(tmp, ft1); s_fp12_conj(tmp, tmp); s_fp12_mul(T1, T1, tmp);
    s_fp12_frob2(tmp, ft2); s_fp12_mul(T0, T0, tmp);
    s_fp12_sqr_cyc(T1, T1); s_fp12_mul(T1, T1, T0); s_fp12_sqr_cyc(T1, T1);
    s_fp12_conj(tmp, f); s_fp12_mul(T0, T1, tmp); s_fp12_sqr_cyc(T0, T0);
    s_fp12_frob1(ft1, f); s_fp12_frob2(ft2, f); s_fp12_mul(tmp, ft1, ft2);
    s_fp12_frob3(ft1, f); s_fp12_mul(tmp, tmp, ft1);
    s_fp12_mul(T1, T1, tmp); s_fp12_mul(out, T0, T1);
}

// Scalar GLV G1, GLS G2, GLS GT (compact stack, Mont-2^256)
__aicore__ __attribute__((noinline)) void s_g1_pmul_glv_jac(G1JacS& acc, const G1Affs& P, const U256s& k) {
    uint64_t d1[3], d2[3]; bool neg1, neg2;
    glv_decompose_g1_s(d1, neg1, d2, neg2, k);
    G1Affs Q1 = P, Q2;
    if (neg1) s_fp_neg(Q1.y, Q1.y);
    U256s beta; s_fp_load(beta, SM9_FROB_V2_M256);
    s_fp_mul(Q2.x, P.x, beta); u256_copy(Q2.y, P.y);
    if (neg2) s_fp_neg(Q2.y, Q2.y);
    G1JacS j12; s_g1_from_aff(j12, Q1); s_g1_madd(j12, j12, Q2);
    G1Affs Q12; s_g1_to_aff(Q12, j12);
    s_g1_set_inf(acc);
    for (int bit = 129; bit >= 0; --bit) {
        if (!acc.inf) s_g1_dbl(acc, acc);
        int b1 = (int)((d1[bit >> 6] >> (bit & 63)) & 1ULL);
        int b2 = (int)((d2[bit >> 6] >> (bit & 63)) & 1ULL);
        if (b1 && b2) { if (!j12.inf) s_g1_madd(acc, acc, Q12); }
        else if (b1) s_g1_madd(acc, acc, Q1);
        else if (b2) s_g1_madd(acc, acc, Q2);
    }
}
__aicore__ __attribute__((noinline)) void s_g2_pmul_gls_jac(G2JacS& acc, const G2Affs& Q, const U256s& k) {
    uint64_t ka[4]; bool kn[4];
    gls_decompose_4d_cvp_s(ka, kn, k);
    G2Affs Qi[4];
    Qi[0] = Q; s_g2_frob1(Qi[1], Q); s_g2_frob2(Qi[2], Q); s_g2_frob3(Qi[3], Q);
    for (int j = 0; j < 4; ++j) if (kn[j]) s_fp2_neg(Qi[j].y, Qi[j].y);
    s_g2_set_inf(acc);
    for (int bit = 63; bit >= 0; --bit) {
        if (!acc.inf) s_g2_dbl(acc, acc);
        for (int j = 0; j < 4; ++j) {
            if ((ka[j] >> bit) & 1ULL) s_g2_madd(acc, acc, Qi[j]);
        }
    }
}
__aicore__ __attribute__((noinline)) void s_gt_exp_gls(Fp12s& out, const Fp12s& g, const U256s& k) {
    uint64_t ka[4]; bool kn[4];
    gls_decompose_4d_cvp_s(ka, kn, k);
    Fp12s gi[4];
    s_fp12_copy(gi[0], g); s_fp12_frob1(gi[1], g); s_fp12_frob2(gi[2], g); s_fp12_frob3(gi[3], g);
    for (int j = 0; j < 4; ++j) if (kn[j]) s_fp12_conj(gi[j], gi[j]);
    s_fp12_set_one(out);
    bool init = false;
    for (int bit = 63; bit >= 0; --bit) {
        if (init) s_fp12_sqr_cyc(out, out);
        for (int j = 0; j < 4; ++j) {
            if ((ka[j] >> bit) & 1ULL) {
                if (!init) { s_fp12_copy(out, gi[j]); init = true; }
                else s_fp12_mul(out, out, gi[j]);
            }
        }
    }
}

// Transient compact L2 table helpers (for Production Tier-3 APIs)
__aicore__ __attribute__((noinline)) void s_fp12_pow_gls_w5_tbl(Fp12s& out, const __gm__ Fp12s* tbl, const U256s& e) {
    uint64_t ka[4]; bool kn[4]; int8_t digs[4][13];
    gls_decompose_4d_cvp_s(ka, kn, e);
    gls_u64_to_w5_digits(digs, ka, kn);
    s_fp12_set_one(out);
    bool init = false;
    for (int j = 3; j >= 0; --j) {
        if (init) s_fp12_frob1(out, out);
        for (int w = 0; w < 13; ++w) {
            int d = (int)digs[j][w];
            if (d != 0) {
                int ad = (d < 0) ? -d : d;
                Fp12s term; gm_load_fp12(term, &tbl[w * 16 + (ad - 1)]);
                if (d < 0) s_fp12_conj(term, term);
                if (!init) { s_fp12_copy(out, term); init = true; }
                else s_fp12_mul(out, out, term);
            }
        }
    }
}
__aicore__ __attribute__((noinline)) void s_g2_mul_p2_gls_w5_tbl(G2JacS& out, const __gm__ G2Affs* tbl, const U256s& e) {
    uint64_t ka[4]; bool kn[4]; int8_t digs[4][13];
    gls_decompose_4d_cvp_s(ka, kn, e);
    gls_u64_to_w5_digits(digs, ka, kn);
    s_g2_set_inf(out);
    for (int j = 3; j >= 0; --j) {
        if (!out.inf) s_g2_jac_frob1(out);
        for (int w = 0; w < 13; ++w) {
            int d = (int)digs[j][w];
            if (d != 0) {
                int ad = (d < 0) ? -d : d;
                G2Affs pt; gm_load_g2(pt, &tbl[w * 16 + (ad - 1)]);
                if (d < 0) s_fp2_neg(pt.y, pt.y);
                s_g2_madd(out, out, pt);
            }
        }
    }
}
__aicore__ __attribute__((noinline)) void s_g1_mul_p1_w4_tbl(G1JacS& out, const __gm__ G1Affs* tbl, const U256s& k) {
    s_g1_set_inf(out);
    int carry = 0;
    for (int w = 0; w < 64; ++w) {
        int nib = (int)((k.v[w >> 3] >> ((w & 7) * 4)) & 0xFu) + carry;
        carry = 0;
        if (nib >= 8) { nib -= 16; carry = 1; }
        if (nib != 0) {
            int an = (nib < 0) ? -nib : nib;
            G1Affs pt; gm_load_g1(pt, &tbl[w * 8 + (an - 1)]);
            if (nib < 0) s_fp_neg(pt.y, pt.y);
            s_g1_madd(out, out, pt);
        }
    }
    if (carry) { G1Affs top; gm_load_g1(top, &tbl[512]); s_g1_madd(out, out, top); }
}

// ============================================================================
// Scalar SM3, Barrett H1/H2, KDF, and GB/T 38635.2 Wire Serialization
//   (volatile uint8_t* everywhere -> ZERO LLVM i64=bswap crashes!)
// ============================================================================
__aicore__ inline uint32_t s_sm3_rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

__aicore__ __attribute__((noinline)) void s_sm3_compress(uint32_t V[8], const uint8_t blk[64]) {
    uint32_t W[68];
    const volatile uint8_t* vb = blk;
    for (int i = 0; i < 16; ++i) {
        W[i] = ((uint32_t)vb[4*i] << 24) | ((uint32_t)vb[4*i+1] << 16) |
               ((uint32_t)vb[4*i+2] << 8) | (uint32_t)vb[4*i+3];
    }
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W[j - 16] ^ W[j - 9] ^ s_sm3_rotl(W[j - 3], 15);
        W[j] = (x ^ s_sm3_rotl(x, 15) ^ s_sm3_rotl(x, 23)) ^ s_sm3_rotl(W[j - 13], 7) ^ W[j - 6];
    }
    uint32_t A=V[0], B=V[1], C=V[2], D=V[3], E=V[4], F=V[5], G=V[6], H=V[7];
    for (int j = 0; j < 64; ++j) {
        uint32_t T = (j < 16) ? s_sm3_rotl(0x79cc4519u, j) : s_sm3_rotl(0x7a879d8au, j & 31);
        uint32_t a12 = s_sm3_rotl(A, 12);
        uint32_t SS1 = s_sm3_rotl(a12 + E + T, 7);
        uint32_t SS2 = SS1 ^ a12;
        uint32_t FF  = (j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C));
        uint32_t GG  = (j < 16) ? (E ^ F ^ G) : ((E & F) | (~E & G));
        uint32_t TT1 = FF + D + SS2 + (W[j] ^ W[j + 4]);
        uint32_t TT2 = GG + H + SS1 + W[j];
        D = C; C = s_sm3_rotl(B, 9); B = A; A = TT1;
        H = G; G = s_sm3_rotl(F, 19); F = E;
        E = TT2 ^ s_sm3_rotl(TT2, 9) ^ s_sm3_rotl(TT2, 17);
    }
    V[0]^=A; V[1]^=B; V[2]^=C; V[3]^=D; V[4]^=E; V[5]^=F; V[6]^=G; V[7]^=H;
}

__aicore__ __attribute__((noinline)) void sm9_ha_to_scalar_s(U256s& out, const uint32_t Ha[10]) {
    uint32_t nm1[8] = {
        SM9_N_U32[0] - 1u, SM9_N_U32[1], SM9_N_U32[2], SM9_N_U32[3],
        SM9_N_U32[4],      SM9_N_U32[5], SM9_N_U32[6], SM9_N_U32[7]
    };
    uint64_t ha_hi64 = ((uint64_t)Ha[0] << 32) | Ha[1];
    uint64_t ha_md64 = ((uint64_t)Ha[2] << 32) | Ha[3];
    const uint64_t MU_LO = 0x67980E0BEB5759A6ULL;
    uint64_t p_hi_lo, p_hi_hi, p_md_lo, p_md_hi;
    mul64x64_s(p_hi_lo, p_hi_hi, ha_hi64, MU_LO);
    mul64x64_s(p_md_lo, p_md_hi, ha_md64, MU_LO);
    uint64_t s1 = ha_md64 + p_hi_lo, c1 = (s1 < ha_md64) ? 1ULL : 0ULL;
    uint64_t s2 = s1 + p_md_hi,      c2 = (s2 < s1)      ? 1ULL : 0ULL;
    uint64_t mid_cy = c1 + c2;
    uint64_t q_lo = ha_hi64 + p_hi_hi, qc1 = (q_lo < ha_hi64) ? 1ULL : 0ULL;
    uint64_t q_lo2 = q_lo + mid_cy,    qc2 = (q_lo2 < q_lo)   ? 1ULL : 0ULL;
    uint32_t q0 = (uint32_t)q_lo2, q1 = (uint32_t)(q_lo2 >> 32), q2 = (uint32_t)(qc1 + qc2);

    uint32_t prod[9] = {0,0,0,0,0,0,0,0,0};
    { uint64_t c = 0; for (int i = 0; i < 8; ++i) { uint64_t s = (uint64_t)nm1[i]*q0 + c; prod[i] = (uint32_t)s; c = s >> 32; } prod[8] = (uint32_t)c; }
    { uint64_t c = 0; for (int i = 0; i < 8; ++i) { uint64_t s = (uint64_t)prod[i+1] + (uint64_t)nm1[i]*q1 + c; prod[i+1] = (uint32_t)s; c = s >> 32; } }
    if (q2) { uint64_t c = 0; for (int i = 0; i < 7; ++i) { uint64_t s = (uint64_t)prod[i+2] + (uint64_t)nm1[i]*q2 + c; prod[i+2] = (uint32_t)s; c = s >> 32; } }

    uint32_t ha_le[9] = {Ha[9], Ha[8], Ha[7], Ha[6], Ha[5], Ha[4], Ha[3], Ha[2], Ha[1]};
    uint32_t acc[9];
    { uint64_t bw = 0; for (int i = 0; i < 9; ++i) { uint64_t av = ha_le[i], bv = (uint64_t)prod[i] + bw; acc[i] = (uint32_t)(av - bv); bw = (av < bv) ? 1ULL : 0ULL; } }
    for (int it = 0; it < 2; ++it) {
        uint32_t sub[8]; uint64_t bw = 0;
        for (int i = 0; i < 8; ++i) { uint64_t av = acc[i], bv = (uint64_t)nm1[i] + bw; sub[i] = (uint32_t)(av - bv); bw = (av < bv) ? 1ULL : 0ULL; }
        if (acc[8] > 0u || bw == 0ULL) { if (bw) acc[8] -= 1u; for (int i = 0; i < 8; ++i) acc[i] = sub[i]; }
    }
    uint64_t c = 1ULL;
    for (int i = 0; i < 8; ++i) { uint64_t s = (uint64_t)acc[i] + c; out.v[i] = (uint32_t)s; c = s >> 32; }
}

struct Sm9Sm3Asc {
    uint32_t V[8]; uint8_t blk[64]; int pos; uint64_t total;
    __aicore__ inline void init() {
        V[0]=0x7380166fu; V[1]=0x4914b2b9u; V[2]=0x172442d7u; V[3]=0xda8a0600u;
        V[4]=0xa96f30bcu; V[5]=0x163138aau; V[6]=0xe38dee4du; V[7]=0xb0fb0e4eu;
        pos = 0; total = 0;
    }
    __aicore__ inline void update_byte(uint8_t b) {
        blk[pos++] = b; total += 1ULL;
        if (pos == 64) { s_sm3_compress(V, blk); pos = 0; }
    }
    __aicore__ inline void update_local(const uint8_t* p, uint64_t len) {
        for (uint64_t i = 0; i < len; ++i) update_byte(p[i]);
    }
    __aicore__ inline void update_gm(const __gm__ uint8_t* p, uint64_t len) {
        for (uint64_t i = 0; i < len; ++i) update_byte(p[i]);
    }
    __aicore__ inline void update_u256_be(const U256s& x) {
        uint8_t b[32]; u256_to_be(b, x); update_local(b, 32);
    }
    __aicore__ inline void update_u256_m256_be(const U256s& xm) {
        U256s x; s_fp_from_m256(x, xm); update_u256_be(x);
    }
    __aicore__ inline void update_fp2_be(const Fp2s& a) { update_u256_be(a.c1); update_u256_be(a.c0); }
    __aicore__ inline void update_fp2_m256_be(const Fp2s& a) { update_u256_m256_be(a.c1); update_u256_m256_be(a.c0); }
    __aicore__ inline void update_fp12_norm_be(const Fp12s& w) {
        update_fp2_be(w.c1.c2); update_fp2_be(w.c0.c1); update_fp2_be(w.c0.c2);
        update_fp2_be(w.c1.c0); update_fp2_be(w.c1.c1); update_fp2_be(w.c0.c0);
    }
    __aicore__ inline void update_fp12_m256_be(const Fp12s& w) {
        update_fp2_m256_be(w.c1.c2); update_fp2_m256_be(w.c0.c1); update_fp2_m256_be(w.c0.c2);
        update_fp2_m256_be(w.c1.c0); update_fp2_m256_be(w.c1.c1); update_fp2_m256_be(w.c0.c0);
    }
    __aicore__ __attribute__((noinline)) void finish_with_ct(uint32_t out_V[8], uint32_t ct) const {
        Sm9Sm3Asc tmp = *this;
        tmp.update_byte((uint8_t)(ct >> 24)); tmp.update_byte((uint8_t)(ct >> 16));
        tmp.update_byte((uint8_t)(ct >> 8));  tmp.update_byte((uint8_t)ct);
        uint64_t bitlen = tmp.total * 8ULL;
        tmp.blk[tmp.pos++] = 0x80u;
        if (tmp.pos == 64) { s_sm3_compress(tmp.V, tmp.blk); tmp.pos = 0; }
        if (tmp.pos > 56) { while (tmp.pos < 64) tmp.blk[tmp.pos++] = 0; s_sm3_compress(tmp.V, tmp.blk); tmp.pos = 0; }
        while (tmp.pos < 56) tmp.blk[tmp.pos++] = 0;
        uint32_t bhi = (uint32_t)(bitlen >> 32), blo = (uint32_t)bitlen;
        volatile uint8_t* vb = tmp.blk;
        vb[56]=(uint8_t)(bhi>>24); vb[57]=(uint8_t)(bhi>>16); vb[58]=(uint8_t)(bhi>>8); vb[59]=(uint8_t)bhi;
        vb[60]=(uint8_t)(blo>>24); vb[61]=(uint8_t)(blo>>16); vb[62]=(uint8_t)(blo>>8); vb[63]=(uint8_t)blo;
        s_sm3_compress(tmp.V, tmp.blk);
        for (int i = 0; i < 8; ++i) out_V[i] = tmp.V[i];
    }
    __aicore__ inline void finish_h_scalar(U256s& out) const {
        uint32_t V1[8], V2[8];
        finish_with_ct(V1, 1u); finish_with_ct(V2, 2u);
        uint32_t Ha[10] = {V1[0],V1[1],V1[2],V1[3],V1[4],V1[5],V1[6],V1[7],V2[0],V2[1]};
        sm9_ha_to_scalar_s(out, Ha);
    }
    __aicore__ inline void finish_kdf_gm(__gm__ uint8_t* dst, uint64_t klen, uint8_t& nz_out) const {
        uint64_t written = 0; uint32_t ct = 1u; uint8_t nz = 0;
        while (written < klen) {
            uint32_t Vc[8]; finish_with_ct(Vc, ct++);
            for (int w = 0; w < 8 && written < klen; ++w) {
                uint32_t word = Vc[w];
                volatile uint8_t bs[4];
                bs[0] = (uint8_t)(word >> 24);
                bs[1] = (uint8_t)(word >> 16);
                bs[2] = (uint8_t)(word >> 8);
                bs[3] = (uint8_t)word;
                for (int b = 0; b < 4 && written < klen; ++b) {
                    uint8_t byte_val = bs[b];
                    dst[written++] = byte_val; nz |= byte_val;
                }
            }
        }
        nz_out = nz;
    }
};

__aicore__ inline void s_emit_fp_m256(uint8_t* dst, const U256s& xm) {
    U256s x; s_fp_from_m256(x, xm); u256_to_be(dst, x);
}
__aicore__ inline void s_emit_fp2_m256(uint8_t* dst, const Fp2s& a) {
    s_emit_fp_m256(dst, a.c1); s_emit_fp_m256(dst + 32, a.c0);
}
__aicore__ inline void s_fp12_m256_to_bytes384(uint8_t out[384], const Fp12s& w) {
    s_emit_fp2_m256(out +   0, w.c1.c2); s_emit_fp2_m256(out +  64, w.c0.c1); s_emit_fp2_m256(out + 128, w.c0.c2);
    s_emit_fp2_m256(out + 192, w.c1.c0); s_emit_fp2_m256(out + 256, w.c1.c1); s_emit_fp2_m256(out + 320, w.c0.c0);
}

__aicore__ inline void s_g1_m256_to_bytes65(uint8_t out[65], const G1Affs& Pm) {
    U256s x, y; s_fp_from_m256(x, Pm.x); s_fp_from_m256(y, Pm.y);
    out[0] = 0x04u; u256_to_be(out + 1, x); u256_to_be(out + 33, y);
}
__aicore__ __attribute__((noinline)) bool s_g1_from_bytes65_checked(G1Affs& Pm, const uint8_t in[65]) {
    if (in[0] != 0x04u) return false;
    U256s x, y; u256_from_be(x, in + 1); u256_from_be(y, in + 33);
    if (!u256_lt_arr(x, SM9_Q_U32) || !u256_lt_arr(y, SM9_Q_U32)) return false;
    s_fp_to_m256(Pm.x, x); s_fp_to_m256(Pm.y, y);
    U256s y2, x2, x3, five_m, rhs, diff;
    s_fp_sqr(y2, Pm.y); s_fp_sqr(x2, Pm.x); s_fp_mul(x3, x2, Pm.x);
    s_fp_load(five_m, SM9_FIVE_M256); s_fp_add(rhs, x3, five_m); s_fp_sub(diff, y2, rhs);
    return u256_is_zero(diff);
}
__aicore__ inline void s_g2_m256_to_bytes129(uint8_t out[129], const G2Affs& Qm) {
    U256s x1, x0, y1, y0;
    s_fp_from_m256(x1, Qm.x.c1); s_fp_from_m256(x0, Qm.x.c0);
    s_fp_from_m256(y1, Qm.y.c1); s_fp_from_m256(y0, Qm.y.c0);
    out[0] = 0x04u;
    u256_to_be(out + 1, x1); u256_to_be(out + 33, x0);
    u256_to_be(out + 65, y1); u256_to_be(out + 97, y0);
}
__aicore__ __attribute__((noinline)) bool s_g2_from_bytes129_checked(G2Affs& Qm, const uint8_t in[129]) {
    if (in[0] != 0x04u) return false;
    U256s x1, x0, y1, y0;
    u256_from_be(x1, in + 1);  u256_from_be(x0, in + 33);
    u256_from_be(y1, in + 65); u256_from_be(y0, in + 97);
    if (!u256_lt_arr(x1, SM9_Q_U32) || !u256_lt_arr(x0, SM9_Q_U32) ||
        !u256_lt_arr(y1, SM9_Q_U32) || !u256_lt_arr(y0, SM9_Q_U32)) return false;
    s_fp_to_m256(Qm.x.c1, x1); s_fp_to_m256(Qm.x.c0, x0);
    s_fp_to_m256(Qm.y.c1, y1); s_fp_to_m256(Qm.y.c0, y0);
    Fp2s y2, x2, x3, b2, rhs, diff;
    s_fp2_sqr(y2, Qm.y); s_fp2_sqr(x2, Qm.x); s_fp2_mul(x3, x2, Qm.x);
    u256_zero(b2.c0); s_fp_load(b2.c1, SM9_FIVE_M256);
    s_fp2_add(rhs, x3, b2); s_fp2_sub(diff, y2, rhs);
    if (!s_fp2_is_zero(diff)) return false;
    return s_g2_is_in_subgroup(Qm);
}

__aicore__ inline void s_sm9_h1_gm(U256s& out, const __gm__ uint8_t* id, uint64_t len, uint8_t hid) {
    Sm9Sm3Asc st; st.init();
    st.update_byte(0x01u);
    if (len > 0) st.update_gm(id, len);
    st.update_byte(hid);
    st.finish_h_scalar(out);
}
__aicore__ inline void s_sm9_h2_m256_gm(U256s& out, const __gm__ uint8_t* msg, uint64_t len, const Fp12s& wm) {
    Sm9Sm3Asc st; st.init();
    st.update_byte(0x02u);
    if (len > 0) st.update_gm(msg, len);
    st.update_fp12_m256_be(wm);
    st.finish_h_scalar(out);
}
__aicore__ inline void s_sm9_h2_norm_gm(U256s& out, const __gm__ uint8_t* msg, uint64_t len, const Fp12s& wn) {
    Sm9Sm3Asc st; st.init();
    st.update_byte(0x02u);
    if (len > 0) st.update_gm(msg, len);
    st.update_fp12_norm_be(wn);
    st.finish_h_scalar(out);
}

} // anonymous namespace
