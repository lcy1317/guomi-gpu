#include "backends/cann/sm9/sm9_cann_scalar.h"

namespace {

__aicore__ inline void sm9_chunk64_range(uint64_t n, uint32_t bid, uint32_t nblk,
                                         uint64_t& start, uint64_t& end) {
    uint64_t chunks = (n + 63ULL) / 64ULL;
    uint64_t c_per  = (chunks + (uint64_t)nblk - 1ULL) / (uint64_t)nblk;
    start = (uint64_t)bid * c_per * 64ULL;
    end   = start + c_per * 64ULL;
    if (end > n) end = n;
}

__aicore__ inline void sm9_flush_dcache(GM_ADDR ptr, uint64_t bytes) {
    GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer((__gm__ uint8_t*)ptr, bytes > 64ULL ? bytes : 64ULL);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(g);
}

__aicore__ inline void load_p1_m256(G1Affs& P1) {
    s_fp_load(P1.x, SM9_P1_X_M256);
    s_fp_load(P1.y, SM9_P1_Y_M256);
}
__aicore__ inline void load_p2_m256(G2Affs& P2) {
    s_fp_load(P2.x.c0, SM9_P2_X0_M256); s_fp_load(P2.x.c1, SM9_P2_X1_M256);
    s_fp_load(P2.y.c0, SM9_P2_Y0_M256); s_fp_load(P2.y.c1, SM9_P2_Y1_M256);
}

__aicore__ __attribute__((noinline)) void build_gt_w5_slab(__gm__ Fp12s* tbl, const Fp12s& g_base) {
    Fp12s base_w; s_fp12_copy(base_w, g_base);
    for (int w = 0; w < 13; ++w) {
        if (w > 0) {
            for (int s = 0; s < 5; ++s) s_fp12_sqr_cyc(base_w, base_w);
        }
        __gm__ Fp12s* row = tbl + w * 16;
        gm_store_fp12(&row[0], base_w);
        for (int k = 1; k <= 7; ++k) {
            Fp12s e; gm_load_fp12(e, &row[k - 1]);
            s_fp12_sqr_cyc(e, e);
            gm_store_fp12(&row[2 * k - 1], e);
            s_fp12_mul(e, e, base_w);
            gm_store_fp12(&row[2 * k], e);
        }
        Fp12s e15; gm_load_fp12(e15, &row[7]);
        s_fp12_sqr_cyc(e15, e15);
        gm_store_fp12(&row[15], e15);
    }
}

__aicore__ __attribute__((noinline)) void build_p2_w5_slab(__gm__ G2Affs* tbl) {
    G2Affs P2; load_p2_m256(P2);
    G2JacS cur; s_g2_from_aff(cur, P2);
    G2Affs bw = P2;
    for (int w = 0; w < 13; ++w) {
        if (w > 0) {
            for (int s = 0; s < 5; ++s) s_g2_dbl(cur, cur);
            s_g2_to_aff(bw, cur);
        }
        __gm__ G2Affs* row = tbl + w * 16;
        G2JacS J[16];
        s_g2_from_aff(J[0], bw);
        for (int k = 1; k <= 7; ++k) {
            s_g2_dbl(J[2 * k - 1], J[k - 1]);
            s_g2_madd(J[2 * k], J[2 * k - 1], bw);
        }
        s_g2_dbl(J[15], J[7]);
        for (int k = 0; k < 16; ++k) {
            G2Affs a; s_g2_to_aff(a, J[k]);
            gm_store_g2(&row[k], a);
        }
    }
}

__aicore__ __attribute__((noinline)) void build_p1_w4_slab(__gm__ G1Affs* tbl) {
    G1Affs P1; load_p1_m256(P1);
    G1JacS cur; s_g1_from_aff(cur, P1);
    G1Affs bw = P1;
    for (int w = 0; w < 64; ++w) {
        if (w > 0) {
            for (int s = 0; s < 4; ++s) s_g1_dbl(cur, cur);
            s_g1_to_aff(bw, cur);
        }
        __gm__ G1Affs* row = tbl + w * 8;
        G1JacS J[8];
        s_g1_from_aff(J[0], bw);
        s_g1_dbl(J[1], J[0]);
        s_g1_madd(J[2], J[1], bw);
        s_g1_dbl(J[3], J[1]);
        s_g1_madd(J[4], J[3], bw);
        s_g1_dbl(J[5], J[2]);
        s_g1_madd(J[6], J[5], bw);
        s_g1_dbl(J[7], J[3]);
        for (int k = 0; k < 8; ++k) {
            G1Affs a; s_g1_to_aff(a, J[k]);
            gm_store_g1(&row[k], a);
        }
    }
    for (int s = 0; s < 4; ++s) s_g1_dbl(cur, cur);
    G1Affs top; s_g1_to_aff(top, cur);
    gm_store_g1(&tbl[512], top);
}

} // anonymous namespace

// ============================================================================
// Benchmark Setup & Tier-2 Scheme Helper Kernels (64-item cache-line aligned!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_fill_scalars_cann(GM_ADDR out_gm, uint32_t n, uint64_t seed) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    __gm__ U256s* out = (__gm__ U256s*)out_gm;
    for (uint64_t i = start; i < end; ++i) {
        uint64_t st = seed ^ (i * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
        U256s v{};
        for (int attempt = 0; attempt < 16; ++attempt) {
            for (int w = 0; w < 8; ++w) {
                st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                v.v[w] = (uint32_t)((st * 2685821657736338717ULL) >> 32);
            }
            if (!u256_is_zero(v) && u256_lt_arr(v, SM9_N_U32)) break;
        }
        if (u256_is_zero(v) || !u256_lt_arr(v, SM9_N_U32)) { v.v[7] &= 0x7FFFFFFFu; v.v[0] |= 1u; }
        gm_store_u256(&out[i], v);
    }
    sm9_flush_dcache(out_gm, (uint64_t)n * sizeof(U256s));
}

extern "C" __global__ __aicore__ void k_sm9_fill_ids_cann(GM_ADDR ids_gm, uint32_t n, uint32_t party_b) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    __gm__ uint8_t* dst = (__gm__ uint8_t*)ids_gm;
    for (uint64_t i = start; i < end; ++i) {
        uint64_t x = (i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ (party_b ? 0xA5A5A5A55A5A5A5AULL : 0x123456789ABCDEF0ULL);
        for (int b = 0; b < 32; ++b) {
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            dst[i * 32ULL + b] = (uint8_t)(x >> 56);
        }
    }
    sm9_flush_dcache(ids_gm, (uint64_t)n * 32ULL);
}

extern "C" __global__ __aicore__ void k_sm9_h1_32_batch_cann(GM_ADDR out_gm, GM_ADDR ids_gm, uint8_t hid, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(ids_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* ids = (const __gm__ uint8_t*)ids_gm;
    __gm__ U256s* out = (__gm__ U256s*)out_gm;
    for (uint64_t i = start; i < end; ++i) {
        U256s h1; s_sm9_h1_gm(h1, ids + i * 32ULL, 32ULL, hid);
        gm_store_u256(&out[i], h1);
    }
    sm9_flush_dcache(out_gm, (uint64_t)n * sizeof(U256s));
}

extern "C" __global__ __aicore__ void k_sm9_keygen_scalars_cann(GM_ADDR t2_gm, GM_ADDR ids_gm, uint8_t hid,
                                                                GM_ADDR k_master_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(ids_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* ids = (const __gm__ uint8_t*)ids_gm;
    __gm__ U256s* out = (__gm__ U256s*)t2_gm;
    U256s km; gm_load_u256(km, (const __gm__ U256s*)k_master_gm);
    U256s km_m; mont_to_s(km_m, km, SM9_N_U32, SM9_N_R2_U32, SM9_N_INV32);

    // Batch-invert t1 = H1(ID) + km mod N in 64-element chunks (ZERO 512-stack!)
    for (uint64_t ch = start; ch < end; ch += 64ULL) {
        uint32_t cnt = (end - ch < 64ULL) ? (uint32_t)(end - ch) : 64u;
        U256s t1m[64], pref[64]; // 4 KB stack!
        for (uint32_t i = 0; i < cnt; ++i) {
            U256s h1, t1;
            s_sm9_h1_gm(h1, ids + (ch + i) * 32ULL, 32ULL, hid);
            s_fn_add(t1, h1, km);
            mont_to_s(t1m[i], t1, SM9_N_U32, SM9_N_R2_U32, SM9_N_INV32);
            if (i == 0u) pref[0] = t1m[0];
            else s_fn_mul(pref[i], pref[i - 1], t1m[i]);
        }
        U256s cur_inv; s_fn_inv_m256(cur_inv, pref[cnt - 1]);
        for (int i = (int)cnt - 1; i >= 0; --i) {
            U256s inv_m;
            if (i > 0) { s_fn_mul(inv_m, pref[i - 1], cur_inv); s_fn_mul(cur_inv, cur_inv, t1m[i]); }
            else inv_m = cur_inv;
            U256s t2_m, t2;
            s_fn_mul(t2_m, inv_m, km_m);
            mont_from_s(t2, t2_m, SM9_N_U32, SM9_N_INV32);
            gm_store_u256(&out[ch + (uint64_t)i], t2);
        }
    }
    sm9_flush_dcache(t2_gm, (uint64_t)n * sizeof(U256s));
}

extern "C" __global__ __aicore__ void k_sm9_h1_plus_k_batch_cann(GM_ADDR out_gm, GM_ADDR ids_gm, uint8_t hid,
                                                                 GM_ADDR k_master_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(ids_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* ids = (const __gm__ uint8_t*)ids_gm;
    __gm__ U256s* out = (__gm__ U256s*)out_gm;
    U256s km; gm_load_u256(km, (const __gm__ U256s*)k_master_gm);
    for (uint64_t i = start; i < end; ++i) {
        U256s h1, t1; s_sm9_h1_gm(h1, ids + i * 32ULL, 32ULL, hid);
        s_fn_add(t1, h1, km);
        gm_store_u256(&out[i], t1);
    }
    sm9_flush_dcache(out_gm, (uint64_t)n * sizeof(U256s));
}

// Add constant normal-form G1 point C to pts[0..n-1] (in-place, batched inversion in 64-pt tiles!)
extern "C" __global__ __aicore__ void k_sm9_g1_add_const_cann(GM_ADDR pts_gm, GM_ADDR c_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(pts_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    __gm__ G1Affs* pts = (__gm__ G1Affs*)pts_gm;
    G1Affs Cn, Cm; gm_load_g1(Cn, (const __gm__ G1Affs*)c_gm);
    s_fp_to_m256(Cm.x, Cn.x); s_fp_to_m256(Cm.y, Cn.y);

    for (uint64_t ch = start; ch < end; ch += 64ULL) {
        uint32_t cnt = (end - ch < 64ULL) ? (uint32_t)(end - ch) : 64u;
        U256s xs[64], ys[64], zs[64], pref[64]; // 8 KB stack!
        for (uint32_t i = 0; i < cnt; ++i) {
            G1Affs pn, pm; gm_load_g1(pn, &pts[ch + i]);
            s_fp_to_m256(pm.x, pn.x); s_fp_to_m256(pm.y, pn.y);
            G1JacS j; s_g1_from_aff(j, pm); s_g1_madd(j, j, Cm);
            xs[i] = j.X; ys[i] = j.Y;
            if (j.inf) s_fp_set_one(zs[i]); else zs[i] = j.Z;
            if (i == 0u) pref[0] = zs[0]; else s_fp_mul(pref[i], pref[i - 1], zs[i]);
        }
        U256s cur_inv; s_fp_inv_m256(cur_inv, pref[cnt - 1]);
        for (int i = (int)cnt - 1; i >= 0; --i) {
            U256s zi;
            if (i > 0) { s_fp_mul(zi, pref[i - 1], cur_inv); s_fp_mul(cur_inv, cur_inv, zs[i]); }
            else zi = cur_inv;
            U256s z2, z3, xm, ym; G1Affs outn;
            s_fp_sqr(z2, zi); s_fp_mul(z3, z2, zi);
            s_fp_mul(xm, xs[i], z2); s_fp_mul(ym, ys[i], z3);
            s_fp_from_m256(outn.x, xm); s_fp_from_m256(outn.y, ym);
            gm_store_g1(&pts[ch + (uint64_t)i], outn);
        }
    }
    sm9_flush_dcache(pts_gm, (uint64_t)n * sizeof(G1Affs));
}

// Add constant normal-form G2 point C to pts[0..n-1] (in-place, batched Fp2 norm inversion in 32-pt tiles!)
extern "C" __global__ __aicore__ void k_sm9_g2_add_const_cann(GM_ADDR pts_gm, GM_ADDR c_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(pts_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    __gm__ G2Affs* pts = (__gm__ G2Affs*)pts_gm;
    G2Affs Cn, Cm; gm_load_g2(Cn, (const __gm__ G2Affs*)c_gm);
    s_fp_to_m256(Cm.x.c0, Cn.x.c0); s_fp_to_m256(Cm.x.c1, Cn.x.c1);
    s_fp_to_m256(Cm.y.c0, Cn.y.c0); s_fp_to_m256(Cm.y.c1, Cn.y.c1);

    for (uint64_t ch = start; ch < end; ch += 32ULL) {
        uint32_t cnt = (end - ch < 32ULL) ? (uint32_t)(end - ch) : 32u;
        Fp2s xs[32], ys[32], zs[32]; U256s norms[32], pref[32]; // 8 KB stack!
        for (uint32_t i = 0; i < cnt; ++i) {
            G2Affs pn, pm; gm_load_g2(pn, &pts[ch + i]);
            s_fp_to_m256(pm.x.c0, pn.x.c0); s_fp_to_m256(pm.x.c1, pn.x.c1);
            s_fp_to_m256(pm.y.c0, pn.y.c0); s_fp_to_m256(pm.y.c1, pn.y.c1);
            G2JacS j; s_g2_from_aff(j, pm); s_g2_madd(j, j, Cm);
            xs[i] = j.X; ys[i] = j.Y;
            if (j.inf) s_fp2_set_one(zs[i]); else zs[i] = j.Z;
            U256s t0, t1; s_fp_sqr(t0, zs[i].c0); s_fp_sqr(t1, zs[i].c1); s_fp_dbl(t1, t1); s_fp_add(norms[i], t0, t1);
            if (i == 0u) pref[0] = norms[0]; else s_fp_mul(pref[i], pref[i - 1], norms[i]);
        }
        U256s cur_inv; s_fp_inv_m256(cur_inv, pref[cnt - 1]);
        for (int i = (int)cnt - 1; i >= 0; --i) {
            U256s ninv, t0;
            if (i > 0) { s_fp_mul(ninv, pref[i - 1], cur_inv); s_fp_mul(cur_inv, cur_inv, norms[i]); }
            else ninv = cur_inv;
            Fp2s zi, z2, z3, xm, ym; G2Affs outn;
            s_fp_mul(zi.c0, zs[i].c0, ninv); s_fp_mul(t0, zs[i].c1, ninv); s_fp_neg(zi.c1, t0);
            s_fp2_sqr(z2, zi); s_fp2_mul(z3, z2, zi);
            s_fp2_mul(xm, xs[i], z2); s_fp2_mul(ym, ys[i], z3);
            s_fp_from_m256(outn.x.c0, xm.c0); s_fp_from_m256(outn.x.c1, xm.c1);
            s_fp_from_m256(outn.y.c0, ym.c0); s_fp_from_m256(outn.y.c1, ym.c1);
            gm_store_g2(&pts[ch + (uint64_t)i], outn);
        }
    }
    sm9_flush_dcache(pts_gm, (uint64_t)n * sizeof(G2Affs));
}

extern "C" __global__ __aicore__ void k_sm9_h2_32_and_s_scalar_cann(GM_ADDR h_gm, GM_ADDR l_gm,
                                                                    GM_ADDR msgs_gm, GM_ADDR w_gm,
                                                                    GM_ADDR r_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(w_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* msgs = (const __gm__ uint8_t*)msgs_gm;
    const __gm__ Fp12s* ws = (const __gm__ Fp12s*)w_gm;
    const __gm__ U256s* rs = (const __gm__ U256s*)r_gm;
    __gm__ U256s* hs = (__gm__ U256s*)h_gm;
    __gm__ U256s* ls = (__gm__ U256s*)l_gm;
    for (uint64_t i = start; i < end; ++i) {
        Fp12s wn; gm_load_fp12(wn, &ws[i]);
        U256s h, r, l;
        s_sm9_h2_norm_gm(h, msgs + i * 32ULL, 32ULL, wn);
        gm_load_u256(r, &rs[i]);
        s_fn_sub(l, r, h);
        gm_store_u256(&hs[i], h);
        gm_store_u256(&ls[i], l);
    }
    sm9_flush_dcache(h_gm, (uint64_t)n * sizeof(U256s));
}

extern "C" __global__ __aicore__ void k_sm9_ibs_verify_finish_cann(GM_ADDR ok_gm, GM_ADDR u_gm, GM_ADDR t_gm,
                                                                   GM_ADDR msgs_gm, GM_ADDR h_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(u_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ Fp12s* us = (const __gm__ Fp12s*)u_gm;
    const __gm__ Fp12s* ts = (const __gm__ Fp12s*)t_gm;
    const __gm__ uint8_t* msgs = (const __gm__ uint8_t*)msgs_gm;
    const __gm__ U256s* hs = (const __gm__ U256s*)h_gm;
    __gm__ uint8_t* ok = (__gm__ uint8_t*)ok_gm;
    for (uint64_t i = start; i < end; ++i) {
        Fp12s un, tn, um, tm, wm;
        gm_load_fp12(un, &us[i]); gm_load_fp12(tn, &ts[i]);
        s_fp12_norm_to_m256(um, un); s_fp12_norm_to_m256(tm, tn);
        s_fp12_mul(wm, um, tm);
        U256s h2, h; s_sm9_h2_m256_gm(h2, msgs + i * 32ULL, 32ULL, wm);
        gm_load_u256(h, &hs[i]);
        ok[i] = (u256_cmp(h2, h) == 0) ? 1u : 0u;
    }
    sm9_flush_dcache(ok_gm, n);
}

extern "C" __global__ __aicore__ void k_sm9_ibe_kdf_32_cann(GM_ADDR key_gm, GM_ADDR c_gm, GM_ADDR w_gm,
                                                            GM_ADDR ids_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(w_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ G1Affs* cs = (const __gm__ G1Affs*)c_gm;
    const __gm__ Fp12s* ws = (const __gm__ Fp12s*)w_gm;
    const __gm__ uint8_t* ids = (const __gm__ uint8_t*)ids_gm;
    __gm__ uint8_t* keys = (__gm__ uint8_t*)key_gm;
    for (uint64_t i = start; i < end; ++i) {
        G1Affs C; gm_load_g1(C, &cs[i]);
        Fp12s w; gm_load_fp12(w, &ws[i]);
        Sm9Sm3Asc st; st.init();
        st.update_u256_be(C.x); st.update_u256_be(C.y);
        st.update_fp12_norm_be(w);
        st.update_gm(ids + i * 32ULL, 32ULL);
        uint8_t nz = 0;
        st.finish_kdf_gm(keys + i * 32ULL, 32ULL, nz);
    }
    sm9_flush_dcache(key_gm, (uint64_t)n * 32ULL);
}

extern "C" __global__ __aicore__ void k_sm9_ka_kdf_32_cann(GM_ADDR sk_gm, GM_ADDR idA_gm, GM_ADDR idB_gm,
                                                           GM_ADDR RA_gm, GM_ADDR RB_gm,
                                                           GM_ADDR g1_gm, GM_ADDR g2_gm, GM_ADDR g3_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(g3_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* idA = (const __gm__ uint8_t*)idA_gm;
    const __gm__ uint8_t* idB = (const __gm__ uint8_t*)idB_gm;
    const __gm__ G1Affs* RAs = (const __gm__ G1Affs*)RA_gm;
    const __gm__ G1Affs* RBs = (const __gm__ G1Affs*)RB_gm;
    const __gm__ Fp12s* g1s = (const __gm__ Fp12s*)g1_gm;
    const __gm__ Fp12s* g2s = (const __gm__ Fp12s*)g2_gm;
    const __gm__ Fp12s* g3s = (const __gm__ Fp12s*)g3_gm;
    __gm__ uint8_t* sks = (__gm__ uint8_t*)sk_gm;
    for (uint64_t i = start; i < end; ++i) {
        G1Affs RA, RB; gm_load_g1(RA, &RAs[i]); gm_load_g1(RB, &RBs[i]);
        Fp12s g1, g2, g3; gm_load_fp12(g1, &g1s[i]); gm_load_fp12(g2, &g2s[i]); gm_load_fp12(g3, &g3s[i]);
        Sm9Sm3Asc st; st.init();
        st.update_gm(idA + i * 32ULL, 32ULL);
        st.update_gm(idB + i * 32ULL, 32ULL);
        st.update_u256_be(RA.x); st.update_u256_be(RA.y);
        st.update_u256_be(RB.x); st.update_u256_be(RB.y);
        st.update_fp12_norm_be(g1); st.update_fp12_norm_be(g2); st.update_fp12_norm_be(g3);
        uint8_t nz = 0;
        st.finish_kdf_gm(sks + i * 32ULL, 32ULL, nz);
    }
    sm9_flush_dcache(sk_gm, (uint64_t)n * 32ULL);
}

// ============================================================================
// Reference Compliance & Scalar Cross-Check Kernels (GM/T 0044-2016)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_ref_checks_cann(GM_ADDR flags_gm, GM_ADDR e1_384_gm,
                                                            GM_ADDR g_384_gm, GM_ADDR g_norm_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    __gm__ int32_t* flags = (__gm__ int32_t*)flags_gm;
    __gm__ uint8_t* e1_384 = (__gm__ uint8_t*)e1_384_gm;
    __gm__ uint8_t* g_384  = (__gm__ uint8_t*)g_384_gm;
    __gm__ Fp12s*   g_norm = (__gm__ Fp12s*)g_norm_gm;

    G1Affs P1; load_p1_m256(P1);
    G2Affs P2; load_p2_m256(P2);

    // 1. Bilinearity e(2*P1, P2) == e(P1, P2)^2
    Fp12s e1, e2, e1sq;
    s_sm9_pairing_m256(e1, P1, P2);
    G1JacS j1, j2; s_g1_from_aff(j1, P1); s_g1_dbl(j2, j1);
    G1Affs P1_2; s_g1_to_aff(P1_2, j2);
    s_sm9_pairing_m256(e2, P1_2, P2);
    s_fp12_sqr_cyc(e1sq, e1);
    int32_t eq_pair = 1;
    const uint32_t* pA = (const uint32_t*)&e2;
    const uint32_t* pB = (const uint32_t*)&e1sq;
    for (int i = 0; i < 96; ++i) if (pA[i] != pB[i]) eq_pair = 0;
    flags[0] = eq_pair;

    // 2. Full 384B e(P1, P2)
    uint8_t buf[384];
    s_fp12_m256_to_bytes384(buf, e1);
    for (int i = 0; i < 384; ++i) e1_384[i] = buf[i];

    // 3. Full 384B g = e(P1, [ks]P2) vs GM/T 0044 Appendix A.1 + normal Fp12s export
    U256s ks_test = {{0x1F2DC5F4u,0x348A1D5Bu,0x340F319Fu,0x80CE0B66u,
                      0x87E02CF4u,0x45CB54C5u,0x8459D785u,0x000130E7u}};
    G2JacS jpub; s_g2_pmul_gls_jac(jpub, P2, ks_test);
    G2Affs Ppub; s_g2_to_aff(Ppub, jpub);
    Fp12s g_app, g_n; s_sm9_pairing_m256(g_app, P1, Ppub);
    s_fp12_m256_to_bytes384(buf, g_app);
    for (int i = 0; i < 384; ++i) g_384[i] = buf[i];
    s_fp12_m256_to_norm(g_n, g_app);
    gm_store_fp12(g_norm, g_n);

    // 4. H1("Alice", 0x01) exact GM/T 0044-2016 Appendix A.1 check
    const uint8_t alice[5] = {'A','l','i','c','e'};
    Sm9Sm3Asc st; st.init();
    st.update_byte(0x01u); st.update_local(alice, 5); st.update_byte(0x01u);
    U256s h_alice; st.finish_h_scalar(h_alice);
    const uint32_t exp_alice[8] = {
        0x67862fabu,0x418027b6u,0xbc7d5fbfu,0xde9ced8du,
        0xff26e084u,0xb2767e99u,0x3926b0bdu,0x2acc468cu
    };
    int32_t eq_h1 = 1;
    for (int i = 0; i < 8; ++i) if (h_alice.v[i] != exp_alice[i]) eq_h1 = 0;
    flags[1] = eq_h1;

    // 5. Fermat modular inverse checks (mod Q and mod N on edge cases + counterexamples)
    U256s q_r, n_r, q_ce = {{0xd7849d1bu,0x1860358cu,0x501c5e34u,0xe0d3b80fu,0xedd3200fu,0x96976680u,0xd68aa8a5u,0x70b0137du}};
    U256s n_ce = {{0xe5b17d01u,0xf3ac2b17u,0x153c17f9u,0x08477e6du,0xb0963f44u,0x66306eadu,0x89aed48eu,0x68d12d58u}};
    s_fp_load(q_r, SM9_Q_R1_U32); s_fp_load(n_r, SM9_N_R1_U32);
    U256s iq, prodq, in, prodn;
    s_fp_inv_m256(iq, q_ce); s_fp_mul(prodq, iq, q_ce);
    s_fn_inv_m256(in, n_ce); s_fn_mul(prodn, in, n_ce);
    flags[2] = (u256_cmp(prodq, q_r) == 0 && u256_cmp(prodn, n_r) == 0) ? 1 : 0;

    sm9_flush_dcache(flags_gm, 64);
    sm9_flush_dcache(e1_384_gm, 384);
    sm9_flush_dcache(g_384_gm, 384);
    sm9_flush_dcache(g_norm_gm, sizeof(Fp12s));
}

extern "C" __global__ __aicore__ void k_sm9_ref_g1_pmul_cann(GM_ADDR out_gm, GM_ADDR in_or_null_gm, GM_ADDR k_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm9_dcache_inv(k_gm);
    __gm__ G1Affs* out = (__gm__ G1Affs*)out_gm;
    const __gm__ G1Affs* in = (const __gm__ G1Affs*)in_or_null_gm;
    const __gm__ U256s* ks = (const __gm__ U256s*)k_gm;
    G1Affs P1; load_p1_m256(P1);
    for (uint32_t i = 0; i < n; ++i) {
        G1Affs base = P1;
        if (in != nullptr) { G1Affs pn; gm_load_g1(pn, &in[i]); s_fp_to_m256(base.x, pn.x); s_fp_to_m256(base.y, pn.y); }
        U256s k; gm_load_u256(k, &ks[i]);
        G1JacS j; s_g1_pmul_glv_jac(j, base, k);
        G1Affs am, an; s_g1_to_aff(am, j);
        s_fp_from_m256(an.x, am.x); s_fp_from_m256(an.y, am.y);
        gm_store_g1(&out[i], an);
    }
    sm9_flush_dcache(out_gm, (uint64_t)n * sizeof(G1Affs));
}

extern "C" __global__ __aicore__ void k_sm9_ref_g2_pmul_cann(GM_ADDR out_gm, GM_ADDR in_or_null_gm, GM_ADDR k_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm9_dcache_inv(k_gm);
    __gm__ G2Affs* out = (__gm__ G2Affs*)out_gm;
    const __gm__ G2Affs* in = (const __gm__ G2Affs*)in_or_null_gm;
    const __gm__ U256s* ks = (const __gm__ U256s*)k_gm;
    G2Affs P2; load_p2_m256(P2);
    for (uint32_t i = 0; i < n; ++i) {
        G2Affs base = P2;
        if (in != nullptr) {
            G2Affs qn; gm_load_g2(qn, &in[i]);
            s_fp_to_m256(base.x.c0, qn.x.c0); s_fp_to_m256(base.x.c1, qn.x.c1);
            s_fp_to_m256(base.y.c0, qn.y.c0); s_fp_to_m256(base.y.c1, qn.y.c1);
        }
        U256s k; gm_load_u256(k, &ks[i]);
        G2JacS j; s_g2_pmul_gls_jac(j, base, k);
        G2Affs am, an; s_g2_to_aff(am, j);
        s_fp_from_m256(an.x.c0, am.x.c0); s_fp_from_m256(an.x.c1, am.x.c1);
        s_fp_from_m256(an.y.c0, am.y.c0); s_fp_from_m256(an.y.c1, am.y.c1);
        gm_store_g2(&out[i], an);
    }
    sm9_flush_dcache(out_gm, (uint64_t)n * sizeof(G2Affs));
}

extern "C" __global__ __aicore__ void k_sm9_ref_gt_exp_cann(GM_ADDR out_gm, GM_ADDR in_g_gm, GM_ADDR k_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm9_dcache_inv(k_gm);
    __gm__ Fp12s* out = (__gm__ Fp12s*)out_gm;
    const __gm__ Fp12s* gs = (const __gm__ Fp12s*)in_g_gm;
    const __gm__ U256s* ks = (const __gm__ U256s*)k_gm;
    for (uint32_t i = 0; i < n; ++i) {
        Fp12s gn, gm, rm, rn; gm_load_fp12(gn, &gs[i]);
        s_fp12_norm_to_m256(gm, gn);
        U256s k; gm_load_u256(k, &ks[i]);
        s_gt_exp_gls(rm, gm, k);
        s_fp12_m256_to_norm(rn, rm);
        gm_store_fp12(&out[i], rn);
    }
    sm9_flush_dcache(out_gm, (uint64_t)n * sizeof(Fp12s));
}

extern "C" __global__ __aicore__ void k_sm9_ref_pairing_cann(GM_ADDR out_gm, GM_ADDR P_gm, GM_ADDR Q_gm, uint32_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm9_dcache_inv(P_gm);
    __gm__ Fp12s* out = (__gm__ Fp12s*)out_gm;
    const __gm__ G1Affs* Ps = (const __gm__ G1Affs*)P_gm;
    const __gm__ G2Affs* Qs = (const __gm__ G2Affs*)Q_gm;
    for (uint32_t i = 0; i < n; ++i) {
        G1Affs pn, pm; gm_load_g1(pn, &Ps[i]);
        s_fp_to_m256(pm.x, pn.x); s_fp_to_m256(pm.y, pn.y);
        G2Affs qn, qm; gm_load_g2(qn, &Qs[i]);
        s_fp_to_m256(qm.x.c0, qn.x.c0); s_fp_to_m256(qm.x.c1, qn.x.c1);
        s_fp_to_m256(qm.y.c0, qn.y.c0); s_fp_to_m256(qm.y.c1, qn.y.c1);
        Fp12s rm, rn; s_sm9_pairing_m256(rm, pm, qm);
        s_fp12_m256_to_norm(rn, rm);
        gm_store_fp12(&out[i], rn);
    }
    sm9_flush_dcache(out_gm, (uint64_t)n * sizeof(Fp12s));
}

// ============================================================================
// Production GB/T 38635.2 Wire-Format API Kernels
// ============================================================================
extern "C" __global__ __aicore__ void k_sm9_h1_api_cann(GM_ADDR ids_gm, GM_ADDR ioff_gm, GM_ADDR ilen_gm,
                                                        uint8_t hid, GM_ADDR h1_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(ioff_gm);
    uint64_t start, end;
    sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t*  ids  = (const __gm__ uint8_t*)ids_gm;
    const __gm__ uint64_t* ioff = (const __gm__ uint64_t*)ioff_gm;
    const __gm__ uint64_t* ilen = (const __gm__ uint64_t*)ilen_gm;
    __gm__ uint8_t* out = (__gm__ uint8_t*)h1_gm;
    for (uint64_t i = start; i < end; ++i) {
        U256s h1; s_sm9_h1_gm(h1, ilen[i] ? (ids + ioff[i]) : nullptr, ilen[i], hid);
        uint8_t b[32]; u256_to_be(b, h1);
        for (int k = 0; k < 32; ++k) out[i * 32ULL + k] = b[k];
    }
    sm9_flush_dcache(h1_gm, n * 32ULL);
}

extern "C" __global__ __aicore__ void k_sm9_ibs_mpk_api_cann(GM_ADDR ks32_gm, GM_ADDR ppubs129_gm, GM_ADDR ok_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm9_dcache_inv(ks32_gm);
    const __gm__ uint8_t* ks32 = (const __gm__ uint8_t*)ks32_gm;
    __gm__ uint8_t* out = (__gm__ uint8_t*)ppubs129_gm;
    __gm__ int32_t* ok = (__gm__ int32_t*)ok_gm;
    uint8_t kb[32]; for (int i = 0; i < 32; ++i) kb[i] = ks32[i];
    U256s ks; u256_from_be(ks, kb);
    if (u256_is_zero(ks) || !u256_lt_arr(ks, SM9_N_U32)) { ok[0] = 0; sm9_flush_dcache(ok_gm, 64); return; }
    G2Affs P2; load_p2_m256(P2);
    G2JacS j; s_g2_pmul_gls_jac(j, P2, ks);
    if (j.inf) { ok[0] = 0; sm9_flush_dcache(ok_gm, 64); return; }
    G2Affs pub; s_g2_to_aff(pub, j);
    uint8_t b[129]; s_g2_m256_to_bytes129(b, pub);
    for (int i = 0; i < 129; ++i) out[i] = b[i];
    ok[0] = 1;
    sm9_flush_dcache(ppubs129_gm, 129);
    sm9_flush_dcache(ok_gm, 64);
}

extern "C" __global__ __aicore__ void k_sm9_ibe_mpk_api_cann(GM_ADDR ke32_gm, GM_ADDR ppube65_gm, GM_ADDR ok_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm9_dcache_inv(ke32_gm);
    const __gm__ uint8_t* ke32 = (const __gm__ uint8_t*)ke32_gm;
    __gm__ uint8_t* out = (__gm__ uint8_t*)ppube65_gm;
    __gm__ int32_t* ok = (__gm__ int32_t*)ok_gm;
    uint8_t kb[32]; for (int i = 0; i < 32; ++i) kb[i] = ke32[i];
    U256s ke; u256_from_be(ke, kb);
    if (u256_is_zero(ke) || !u256_lt_arr(ke, SM9_N_U32)) { ok[0] = 0; sm9_flush_dcache(ok_gm, 64); return; }
    G1Affs P1; load_p1_m256(P1);
    G1JacS j; s_g1_pmul_glv_jac(j, P1, ke);
    if (j.inf) { ok[0] = 0; sm9_flush_dcache(ok_gm, 64); return; }
    G1Affs pub; s_g1_to_aff(pub, j);
    uint8_t b[65]; s_g1_m256_to_bytes65(b, pub);
    for (int i = 0; i < 65; ++i) out[i] = b[i];
    ok[0] = 1;
    sm9_flush_dcache(ppube65_gm, 65);
    sm9_flush_dcache(ok_gm, 64);
}

extern "C" __global__ __aicore__ void k_sm9_ibs_keygen_api_cann(GM_ADDR ks32_gm, GM_ADDR ids_gm,
                                                                GM_ADDR ioff_gm, GM_ADDR ilen_gm,
                                                                GM_ADDR dsa65_gm, GM_ADDR err_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(ks32_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    uint64_t start, end; sm9_chunk64_range(n, bid, nblk, start, end);
    const __gm__ uint8_t* ks32 = (const __gm__ uint8_t*)ks32_gm;
    const __gm__ uint8_t* ids  = (const __gm__ uint8_t*)ids_gm;
    const __gm__ uint64_t* ioff = (const __gm__ uint64_t*)ioff_gm;
    const __gm__ uint64_t* ilen = (const __gm__ uint64_t*)ilen_gm;
    __gm__ uint8_t* out = (__gm__ uint8_t*)dsa65_gm;
    __gm__ int32_t* err_arr = (__gm__ int32_t*)err_gm;

    uint8_t kb[32]; for (int i = 0; i < 32; ++i) kb[i] = ks32[i];
    U256s ks; u256_from_be(ks, kb);
    U256s ks_m; mont_to_s(ks_m, ks, SM9_N_U32, SM9_N_R2_U32, SM9_N_INV32);
    G1Affs P1; load_p1_m256(P1);

    int32_t lerr = (u256_is_zero(ks) || !u256_lt_arr(ks, SM9_N_U32)) ? 1 : 0;
    for (uint64_t i = start; i < end && !lerr; ++i) {
        U256s h1, t1, t1m, t1inv, t2m, t2;
        s_sm9_h1_gm(h1, ilen[i] ? (ids + ioff[i]) : nullptr, ilen[i], HID_SIGN);
        s_fn_add(t1, h1, ks);
        if (u256_is_zero(t1)) { lerr = 1; break; }
        mont_to_s(t1m, t1, SM9_N_U32, SM9_N_R2_U32, SM9_N_INV32);
        s_fn_inv_m256(t1inv, t1m);
        s_fn_mul(t2m, t1inv, ks_m);
        mont_from_s(t2, t2m, SM9_N_U32, SM9_N_INV32);
        G1JacS j; s_g1_pmul_glv_jac(j, P1, t2);
        if (j.inf) { lerr = 1; break; }
        G1Affs ds; s_g1_to_aff(ds, j);
        uint8_t b[65]; s_g1_m256_to_bytes65(b, ds);
        for (int k = 0; k < 65; ++k) out[i * 65ULL + k] = b[k];
    }
    err_arr[bid * 16u] = lerr;
    sm9_flush_dcache(dsa65_gm, n * 65ULL);
    sm9_flush_dcache(err_gm, (uint64_t)nblk * 64ULL);
}

extern "C" __global__ __aicore__ void k_sm9_ibe_keygen_api_cann(GM_ADDR ke32_gm, uint8_t hid, GM_ADDR ids_gm,
                                                                GM_ADDR ioff_gm, GM_ADDR ilen_gm,
                                                                GM_ADDR de129_gm, GM_ADDR err_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(ke32_gm);
    uint32_t bid = GetBlockIdx(), nblk = GetBlockNum();
    uint64_t start, end; sm9_chunk64_range(n, bid, nblk, start, end);
    const __gm__ uint8_t* ke32 = (const __gm__ uint8_t*)ke32_gm;
    const __gm__ uint8_t* ids  = (const __gm__ uint8_t*)ids_gm;
    const __gm__ uint64_t* ioff = (const __gm__ uint64_t*)ioff_gm;
    const __gm__ uint64_t* ilen = (const __gm__ uint64_t*)ilen_gm;
    __gm__ uint8_t* out = (__gm__ uint8_t*)de129_gm;
    __gm__ int32_t* err_arr = (__gm__ int32_t*)err_gm;

    uint8_t kb[32]; for (int i = 0; i < 32; ++i) kb[i] = ke32[i];
    U256s ke; u256_from_be(ke, kb);
    U256s ke_m; mont_to_s(ke_m, ke, SM9_N_U32, SM9_N_R2_U32, SM9_N_INV32);
    G2Affs P2; load_p2_m256(P2);

    int32_t lerr = (u256_is_zero(ke) || !u256_lt_arr(ke, SM9_N_U32)) ? 1 : 0;
    for (uint64_t i = start; i < end && !lerr; ++i) {
        U256s h1, t1, t1m, t1inv, t2m, t2;
        s_sm9_h1_gm(h1, ilen[i] ? (ids + ioff[i]) : nullptr, ilen[i], hid);
        s_fn_add(t1, h1, ke);
        if (u256_is_zero(t1)) { lerr = 1; break; }
        mont_to_s(t1m, t1, SM9_N_U32, SM9_N_R2_U32, SM9_N_INV32);
        s_fn_inv_m256(t1inv, t1m);
        s_fn_mul(t2m, t1inv, ke_m);
        mont_from_s(t2, t2m, SM9_N_U32, SM9_N_INV32);
        G2JacS j; s_g2_pmul_gls_jac(j, P2, t2);
        if (j.inf) { lerr = 1; break; }
        G2Affs de; s_g2_to_aff(de, j);
        uint8_t b[129]; s_g2_m256_to_bytes129(b, de);
        for (int k = 0; k < 129; ++k) out[i * 129ULL + k] = b[k];
    }
    err_arr[bid * 16u] = lerr;
    sm9_flush_dcache(de129_gm, n * 129ULL);
    sm9_flush_dcache(err_gm, (uint64_t)nblk * 64ULL);
}

extern "C" __global__ __aicore__ void k_sm9_ibs_prep_mpk_cache_cann(GM_ADDR ppubs129_gm, GM_ADDR slab_gm,
                                                                    GM_ADDR ok_gm, int build_p2) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm9_dcache_inv(ppubs129_gm);
    const __gm__ uint8_t* ppubs129 = (const __gm__ uint8_t*)ppubs129_gm;
    __gm__ uint8_t* slab = (__gm__ uint8_t*)slab_gm;
    __gm__ int32_t* ok = (__gm__ int32_t*)ok_gm;

    uint8_t pb[129]; for (int i = 0; i < 129; ++i) pb[i] = ppubs129[i];
    G2Affs Ppubs;
    if (!s_g2_from_bytes129_checked(Ppubs, pb)) {
        ok[0] = 0; sm9_flush_dcache(ok_gm, 64); return;
    }
    G1Affs P1; load_p1_m256(P1);
    Fp12s g; s_sm9_pairing_m256(g, P1, Ppubs);
    gm_store_g2((__gm__ G2Affs*)(slab + SM9_IBS_OFF_PPUBS), Ppubs);
    gm_store_fp12((__gm__ Fp12s*)(slab + SM9_IBS_OFF_G), g);
    build_gt_w5_slab((__gm__ Fp12s*)(slab + SM9_IBS_OFF_GTTBL), g);
    if (build_p2) build_p2_w5_slab((__gm__ G2Affs*)(slab + SM9_IBS_OFF_P2TBL));
    ok[0] = 1;
    sm9_flush_dcache(slab_gm, SM9_IBS_CACHE_SLAB_BYTES);
    sm9_flush_dcache(ok_gm, 64);
}

extern "C" __global__ __aicore__ void k_sm9_ibe_prep_mpk_cache_cann(GM_ADDR ppube65_gm, GM_ADDR slab_gm,
                                                                    GM_ADDR ok_gm, int build_p1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    sm9_dcache_inv(ppube65_gm);
    const __gm__ uint8_t* ppube65 = (const __gm__ uint8_t*)ppube65_gm;
    __gm__ uint8_t* slab = (__gm__ uint8_t*)slab_gm;
    __gm__ int32_t* ok = (__gm__ int32_t*)ok_gm;

    uint8_t pb[65]; for (int i = 0; i < 65; ++i) pb[i] = ppube65[i];
    G1Affs Ppube;
    if (!s_g1_from_bytes65_checked(Ppube, pb)) {
        ok[0] = 0; sm9_flush_dcache(ok_gm, 64); return;
    }
    G2Affs P2; load_p2_m256(P2);
    Fp12s g; s_sm9_pairing_m256(g, Ppube, P2);
    gm_store_g1((__gm__ G1Affs*)(slab + SM9_IBE_OFF_PPUBE), Ppube);
    gm_store_fp12((__gm__ Fp12s*)(slab + SM9_IBE_OFF_G), g);
    build_gt_w5_slab((__gm__ Fp12s*)(slab + SM9_IBE_OFF_GTTBL), g);
    if (build_p1) build_p1_w4_slab((__gm__ G1Affs*)(slab + SM9_IBE_OFF_P1TBL));
    ok[0] = 1;
    sm9_flush_dcache(slab_gm, SM9_IBE_CACHE_SLAB_BYTES);
    sm9_flush_dcache(ok_gm, 64);
}

extern "C" __global__ __aicore__ void k_sm9_ibs_sign_api_cann(GM_ADDR slab_gm, GM_ADDR dsa65_gm,
                                                              GM_ADDR msgs_gm, GM_ADDR moff_gm, GM_ADDR mlen_gm,
                                                              GM_ADDR r32_gm, GM_ADDR h32_gm, GM_ADDR s65_gm,
                                                              GM_ADDR retry_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(retry_gm);
    uint64_t start, end; sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* slab  = (const __gm__ uint8_t*)slab_gm;
    const __gm__ Fp12s* gt_tbl  = (const __gm__ Fp12s*)(slab + SM9_IBS_OFF_GTTBL);
    const __gm__ uint8_t* dsa65 = (const __gm__ uint8_t*)dsa65_gm;
    const __gm__ uint8_t* msgs  = (const __gm__ uint8_t*)msgs_gm;
    const __gm__ uint64_t* moff = (const __gm__ uint64_t*)moff_gm;
    const __gm__ uint64_t* mlen = (const __gm__ uint64_t*)mlen_gm;
    const __gm__ uint8_t* r32   = (const __gm__ uint8_t*)r32_gm;
    __gm__ uint8_t* h32         = (__gm__ uint8_t*)h32_gm;
    __gm__ uint8_t* s65         = (__gm__ uint8_t*)s65_gm;
    __gm__ uint8_t* retry       = (__gm__ uint8_t*)retry_gm;

    for (uint64_t i = start; i < end; ++i) {
        if (retry[i] == 0u) continue;
        uint8_t db[65]; for (int k = 0; k < 65; ++k) db[k] = dsa65[i * 65ULL + k];
        G1Affs dsA;
        if (!s_g1_from_bytes65_checked(dsA, db)) { retry[i] = 2u; continue; }
        uint8_t rb[32]; for (int k = 0; k < 32; ++k) rb[k] = r32[i * 32ULL + k];
        U256s r; u256_from_be(r, rb);
        if (u256_is_zero(r) || !u256_lt_arr(r, SM9_N_U32)) { retry[i] = 1u; continue; }
        Fp12s w; s_fp12_pow_gls_w5_tbl(w, gt_tbl, r);
        U256s h; s_sm9_h2_m256_gm(h, mlen[i] ? (msgs + moff[i]) : nullptr, mlen[i], w);
        U256s l; s_fn_sub(l, r, h);
        if (u256_is_zero(l)) { retry[i] = 1u; continue; }
        G1JacS jS; s_g1_pmul_glv_jac(jS, dsA, l);
        if (jS.inf) { retry[i] = 2u; continue; }
        G1Affs S; s_g1_to_aff(S, jS);
        uint8_t hb[32], sb[65]; u256_to_be(hb, h); s_g1_m256_to_bytes65(sb, S);
        for (int k = 0; k < 32; ++k) h32[i * 32ULL + k] = hb[k];
        for (int k = 0; k < 65; ++k) s65[i * 65ULL + k] = sb[k];
        retry[i] = 0u;
    }
    sm9_flush_dcache(h32_gm, n * 32ULL);
    sm9_flush_dcache(s65_gm, n * 65ULL);
    sm9_flush_dcache(retry_gm, n);
}

extern "C" __global__ __aicore__ void k_sm9_ibs_verify_api_cann(GM_ADDR slab_gm,
                                                                GM_ADDR ids_gm, GM_ADDR ioff_gm, GM_ADDR ilen_gm,
                                                                GM_ADDR msgs_gm, GM_ADDR moff_gm, GM_ADDR mlen_gm,
                                                                GM_ADDR h32_gm, GM_ADDR s65_gm, GM_ADDR valid_gm,
                                                                uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(h32_gm);
    uint64_t start, end; sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* slab   = (const __gm__ uint8_t*)slab_gm;
    const __gm__ Fp12s* gt_tbl   = (const __gm__ Fp12s*)(slab + SM9_IBS_OFF_GTTBL);
    const __gm__ G2Affs* p2_tbl  = (const __gm__ G2Affs*)(slab + SM9_IBS_OFF_P2TBL);
    G2Affs Ppubs; gm_load_g2(Ppubs, (const __gm__ G2Affs*)(slab + SM9_IBS_OFF_PPUBS));

    const __gm__ uint8_t* ids   = (const __gm__ uint8_t*)ids_gm;
    const __gm__ uint64_t* ioff = (const __gm__ uint64_t*)ioff_gm;
    const __gm__ uint64_t* ilen = (const __gm__ uint64_t*)ilen_gm;
    const __gm__ uint8_t* msgs  = (const __gm__ uint8_t*)msgs_gm;
    const __gm__ uint64_t* moff = (const __gm__ uint64_t*)moff_gm;
    const __gm__ uint64_t* mlen = (const __gm__ uint64_t*)mlen_gm;
    const __gm__ uint8_t* h32   = (const __gm__ uint8_t*)h32_gm;
    const __gm__ uint8_t* s65   = (const __gm__ uint8_t*)s65_gm;
    __gm__ uint8_t* valid       = (__gm__ uint8_t*)valid_gm;

    for (uint64_t i = start; i < end; ++i) {
        uint8_t hb[32], sb[65];
        for (int k = 0; k < 32; ++k) hb[k] = h32[i * 32ULL + k];
        for (int k = 0; k < 65; ++k) sb[k] = s65[i * 65ULL + k];
        U256s h; u256_from_be(h, hb);
        if (u256_is_zero(h) || !u256_lt_arr(h, SM9_N_U32)) { valid[i] = 0u; continue; }
        G1Affs S;
        if (!s_g1_from_bytes65_checked(S, sb)) { valid[i] = 0u; continue; }
        Fp12s t; s_fp12_pow_gls_w5_tbl(t, gt_tbl, h);
        U256s h1; s_sm9_h1_gm(h1, ilen[i] ? (ids + ioff[i]) : nullptr, ilen[i], HID_SIGN);
        G2JacS jP; s_g2_mul_p2_gls_w5_tbl(jP, p2_tbl, h1);
        s_g2_madd(jP, jP, Ppubs);
        if (jP.inf) { valid[i] = 0u; continue; }
        G2Affs P; s_g2_to_aff(P, jP);
        Fp12s u, w; s_sm9_pairing_m256(u, S, P); s_fp12_mul(w, u, t);
        U256s h2; s_sm9_h2_m256_gm(h2, mlen[i] ? (msgs + moff[i]) : nullptr, mlen[i], w);
        valid[i] = (u256_cmp(h2, h) == 0) ? 1u : 0u;
    }
    sm9_flush_dcache(valid_gm, n);
}

extern "C" __global__ __aicore__ void k_sm9_ibe_encap_api_cann(GM_ADDR slab_gm,
                                                               GM_ADDR ids_gm, GM_ADDR ioff_gm, GM_ADDR ilen_gm,
                                                               GM_ADDR r32_gm, uint64_t klen,
                                                               GM_ADDR c65_gm, GM_ADDR key_gm, GM_ADDR retry_gm,
                                                               uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(retry_gm);
    uint64_t start, end; sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* slab  = (const __gm__ uint8_t*)slab_gm;
    const __gm__ Fp12s* gt_tbl  = (const __gm__ Fp12s*)(slab + SM9_IBE_OFF_GTTBL);
    const __gm__ G1Affs* p1_tbl = (const __gm__ G1Affs*)(slab + SM9_IBE_OFF_P1TBL);
    G1Affs Ppube; gm_load_g1(Ppube, (const __gm__ G1Affs*)(slab + SM9_IBE_OFF_PPUBE));

    const __gm__ uint8_t* ids   = (const __gm__ uint8_t*)ids_gm;
    const __gm__ uint64_t* ioff = (const __gm__ uint64_t*)ioff_gm;
    const __gm__ uint64_t* ilen = (const __gm__ uint64_t*)ilen_gm;
    const __gm__ uint8_t* r32   = (const __gm__ uint8_t*)r32_gm;
    __gm__ uint8_t* c65         = (__gm__ uint8_t*)c65_gm;
    __gm__ uint8_t* key         = (__gm__ uint8_t*)key_gm;
    __gm__ uint8_t* retry       = (__gm__ uint8_t*)retry_gm;

    for (uint64_t i = start; i < end; ++i) {
        if (retry[i] == 0u) continue;
        uint8_t rb[32]; for (int k = 0; k < 32; ++k) rb[k] = r32[i * 32ULL + k];
        U256s r; u256_from_be(r, rb);
        if (u256_is_zero(r) || !u256_lt_arr(r, SM9_N_U32)) { retry[i] = 1u; continue; }
        const __gm__ uint8_t* idp = ilen[i] ? (ids + ioff[i]) : nullptr;
        U256s h1; s_sm9_h1_gm(h1, idp, ilen[i], HID_ENC);
        G1JacS jQ; s_g1_mul_p1_w4_tbl(jQ, p1_tbl, h1);
        s_g1_madd(jQ, jQ, Ppube);
        if (jQ.inf) { retry[i] = 2u; continue; }
        G1Affs QB; s_g1_to_aff(QB, jQ);
        G1JacS jC; s_g1_pmul_glv_jac(jC, QB, r);
        if (jC.inf) { retry[i] = 2u; continue; }
        G1Affs C; s_g1_to_aff(C, jC);
        Fp12s w; s_fp12_pow_gls_w5_tbl(w, gt_tbl, r);

        Sm9Sm3Asc st; st.init();
        st.update_u256_m256_be(C.x); st.update_u256_m256_be(C.y);
        st.update_fp12_m256_be(w);
        if (ilen[i]) st.update_gm(idp, ilen[i]);
        uint8_t nz = 0;
        st.finish_kdf_gm(key + i * klen, klen, nz);
        if (nz == 0u) { retry[i] = 1u; continue; }
        uint8_t cb[65]; s_g1_m256_to_bytes65(cb, C);
        for (int k = 0; k < 65; ++k) c65[i * 65ULL + k] = cb[k];
        retry[i] = 0u;
    }
    sm9_flush_dcache(c65_gm, n * 65ULL);
    sm9_flush_dcache(key_gm, n * klen);
    sm9_flush_dcache(retry_gm, n);
}

extern "C" __global__ __aicore__ void k_sm9_ibe_decap_api_cann(GM_ADDR deb129_gm,
                                                               GM_ADDR ids_gm, GM_ADDR ioff_gm, GM_ADDR ilen_gm,
                                                               GM_ADDR c65_gm, uint64_t klen,
                                                               GM_ADDR key_gm, GM_ADDR ok_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(deb129_gm);
    uint64_t start, end; sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* deb129 = (const __gm__ uint8_t*)deb129_gm;
    const __gm__ uint8_t* ids    = (const __gm__ uint8_t*)ids_gm;
    const __gm__ uint64_t* ioff  = (const __gm__ uint64_t*)ioff_gm;
    const __gm__ uint64_t* ilen  = (const __gm__ uint64_t*)ilen_gm;
    const __gm__ uint8_t* c65    = (const __gm__ uint8_t*)c65_gm;
    __gm__ uint8_t* key          = (__gm__ uint8_t*)key_gm;
    __gm__ uint8_t* ok           = (__gm__ uint8_t*)ok_gm;

    for (uint64_t i = start; i < end; ++i) {
        uint8_t db[129], cb[65];
        for (int k = 0; k < 129; ++k) db[k] = deb129[i * 129ULL + k];
        for (int k = 0; k < 65; ++k)  cb[k] = c65[i * 65ULL + k];
        G2Affs deB; G1Affs C;
        if (!s_g2_from_bytes129_checked(deB, db) || !s_g1_from_bytes65_checked(C, cb)) { ok[i] = 0u; continue; }
        Fp12s w; s_sm9_pairing_m256(w, C, deB);
        Sm9Sm3Asc st; st.init();
        st.update_u256_m256_be(C.x); st.update_u256_m256_be(C.y);
        st.update_fp12_m256_be(w);
        if (ilen[i]) st.update_gm(ids + ioff[i], ilen[i]);
        uint8_t nz = 0;
        st.finish_kdf_gm(key + i * klen, klen, nz);
        ok[i] = (nz != 0u) ? 1u : 0u;
    }
    sm9_flush_dcache(key_gm, n * klen);
    sm9_flush_dcache(ok_gm, n);
}

extern "C" __global__ __aicore__ void k_sm9_ka_msgexch_api_cann(GM_ADDR ppube65_gm, GM_ADDR p1_tbl_gm,
                                                                GM_ADDR ids_gm, GM_ADDR ioff_gm, GM_ADDR ilen_gm,
                                                                GM_ADDR r32_gm, GM_ADDR R65_gm, GM_ADDR ok_gm,
                                                                uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(ppube65_gm);
    uint64_t start, end; sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* ppube65 = (const __gm__ uint8_t*)ppube65_gm;
    const __gm__ G1Affs* p1_tbl   = (const __gm__ G1Affs*)p1_tbl_gm;
    const __gm__ uint8_t* ids     = (const __gm__ uint8_t*)ids_gm;
    const __gm__ uint64_t* ioff   = (const __gm__ uint64_t*)ioff_gm;
    const __gm__ uint64_t* ilen   = (const __gm__ uint64_t*)ilen_gm;
    const __gm__ uint8_t* r32     = (const __gm__ uint8_t*)r32_gm;
    __gm__ uint8_t* R65           = (__gm__ uint8_t*)R65_gm;
    __gm__ uint8_t* ok            = (__gm__ uint8_t*)ok_gm;

    uint8_t pb[65]; for (int k = 0; k < 65; ++k) pb[k] = ppube65[k];
    G1Affs Ppube, P1; bool mpk_ok = s_g1_from_bytes65_checked(Ppube, pb);
    load_p1_m256(P1);

    for (uint64_t i = start; i < end; ++i) {
        if (!mpk_ok) { ok[i] = 0u; continue; }
        uint8_t rb[32]; for (int k = 0; k < 32; ++k) rb[k] = r32[i * 32ULL + k];
        U256s r; u256_from_be(r, rb);
        if (u256_is_zero(r) || !u256_lt_arr(r, SM9_N_U32)) { ok[i] = 0u; continue; }
        U256s h1; s_sm9_h1_gm(h1, ilen[i] ? (ids + ioff[i]) : nullptr, ilen[i], HID_EXCH);
        G1JacS jQ;
        if (p1_tbl != nullptr) s_g1_mul_p1_w4_tbl(jQ, p1_tbl, h1);
        else s_g1_pmul_glv_jac(jQ, P1, h1);
        s_g1_madd(jQ, jQ, Ppube);
        if (jQ.inf) { ok[i] = 0u; continue; }
        G1Affs Q; s_g1_to_aff(Q, jQ);
        G1JacS jR; s_g1_pmul_glv_jac(jR, Q, r);
        if (jR.inf) { ok[i] = 0u; continue; }
        G1Affs R; s_g1_to_aff(R, jR);
        uint8_t outb[65]; s_g1_m256_to_bytes65(outb, R);
        for (int k = 0; k < 65; ++k) R65[i * 65ULL + k] = outb[k];
        ok[i] = 1u;
    }
    sm9_flush_dcache(R65_gm, n * 65ULL);
    sm9_flush_dcache(ok_gm, n);
}

extern "C" __global__ __aicore__ void k_sm9_ka_sesskey_api_cann(int is_initiator, GM_ADDR slab_gm,
                                                                GM_ADDR de129_gm, GM_ADDR r32_gm,
                                                                GM_ADDR selfR65_gm, GM_ADDR peerR65_gm,
                                                                GM_ADDR sids_gm, GM_ADDR sioff_gm, GM_ADDR silen_gm,
                                                                GM_ADDR pids_gm, GM_ADDR pioff_gm, GM_ADDR pilen_gm,
                                                                uint64_t klen, GM_ADDR sk_gm, GM_ADDR ok_gm, uint64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sm9_dcache_inv(de129_gm);
    uint64_t start, end; sm9_chunk64_range(n, GetBlockIdx(), GetBlockNum(), start, end);
    const __gm__ uint8_t* slab    = (const __gm__ uint8_t*)slab_gm;
    const __gm__ Fp12s* gt_tbl    = (const __gm__ Fp12s*)(slab + SM9_IBE_OFF_GTTBL);
    const __gm__ uint8_t* de129   = (const __gm__ uint8_t*)de129_gm;
    const __gm__ uint8_t* r32     = (const __gm__ uint8_t*)r32_gm;
    const __gm__ uint8_t* selfR65 = (const __gm__ uint8_t*)selfR65_gm;
    const __gm__ uint8_t* peerR65 = (const __gm__ uint8_t*)peerR65_gm;
    const __gm__ uint8_t* sids    = (const __gm__ uint8_t*)sids_gm;
    const __gm__ uint64_t* sioff  = (const __gm__ uint64_t*)sioff_gm;
    const __gm__ uint64_t* silen  = (const __gm__ uint64_t*)silen_gm;
    const __gm__ uint8_t* pids    = (const __gm__ uint8_t*)pids_gm;
    const __gm__ uint64_t* pioff  = (const __gm__ uint64_t*)pioff_gm;
    const __gm__ uint64_t* pilen  = (const __gm__ uint64_t*)pilen_gm;
    __gm__ uint8_t* sk            = (__gm__ uint8_t*)sk_gm;
    __gm__ uint8_t* ok            = (__gm__ uint8_t*)ok_gm;

    for (uint64_t i = start; i < end; ++i) {
        uint8_t db[129], srb[65], prb[65], rb[32];
        for (int k = 0; k < 129; ++k) db[k]  = de129[i * 129ULL + k];
        for (int k = 0; k < 65; ++k)  { srb[k] = selfR65[i * 65ULL + k]; prb[k] = peerR65[i * 65ULL + k]; }
        for (int k = 0; k < 32; ++k)  rb[k]  = r32[i * 32ULL + k];
        G2Affs de; G1Affs sR, pR;
        if (!s_g2_from_bytes129_checked(de, db) || !s_g1_from_bytes65_checked(sR, srb) ||
            !s_g1_from_bytes65_checked(pR, prb)) { ok[i] = 0u; continue; }
        U256s r; u256_from_be(r, rb);
        if (u256_is_zero(r) || !u256_lt_arr(r, SM9_N_U32)) { ok[i] = 0u; continue; }

        Fp12s g1, g2, g3;
        if (is_initiator) {
            s_fp12_pow_gls_w5_tbl(g1, gt_tbl, r);
            s_sm9_pairing_m256(g2, pR, de);
            s_gt_exp_gls(g3, g2, r);
        } else {
            s_sm9_pairing_m256(g1, pR, de);
            s_fp12_pow_gls_w5_tbl(g2, gt_tbl, r);
            s_gt_exp_gls(g3, g1, r);
        }
        const __gm__ uint8_t* idA = is_initiator ? (silen[i] ? sids + sioff[i] : nullptr) : (pilen[i] ? pids + pioff[i] : nullptr);
        uint64_t idA_len = is_initiator ? silen[i] : pilen[i];
        const __gm__ uint8_t* idB = is_initiator ? (pilen[i] ? pids + pioff[i] : nullptr) : (silen[i] ? sids + sioff[i] : nullptr);
        uint64_t idB_len = is_initiator ? pilen[i] : silen[i];
        const G1Affs& RA = is_initiator ? sR : pR;
        const G1Affs& RB = is_initiator ? pR : sR;

        Sm9Sm3Asc st; st.init();
        if (idA_len) st.update_gm(idA, idA_len);
        if (idB_len) st.update_gm(idB, idB_len);
        st.update_u256_m256_be(RA.x); st.update_u256_m256_be(RA.y);
        st.update_u256_m256_be(RB.x); st.update_u256_m256_be(RB.y);
        st.update_fp12_m256_be(g1); st.update_fp12_m256_be(g2); st.update_fp12_m256_be(g3);
        uint8_t nz = 0;
        st.finish_kdf_gm(sk + i * klen, klen, nz);
        ok[i] = (nz != 0u) ? 1u : 0u;
    }
    sm9_flush_dcache(sk_gm, n * klen);
    sm9_flush_dcache(ok_gm, n);
}

// ============================================================================
// C++ Launch Wrappers
// ============================================================================
namespace guomi {
namespace sm9 {

static inline uint32_t blk_chunk64(uint64_t n, uint32_t num_cores) {
    uint64_t c = (n + 63ULL) / 64ULL;
    if (c == 0ULL) return 1u;
    return (c < (uint64_t)num_cores) ? (uint32_t)c : num_cores;
}

void launch_sm9_fill_scalars(void* d_out, uint32_t n, uint64_t seed, uint32_t num_cores, aclrtStream stream) {
    k_sm9_fill_scalars_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>((uint8_t*)d_out, n, seed);
}
void launch_sm9_fill_ids(void* d_ids32, uint32_t n, uint32_t party_b, uint32_t num_cores, aclrtStream stream) {
    k_sm9_fill_ids_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>((uint8_t*)d_ids32, n, party_b);
}
void launch_sm9_h1_32_batch(void* d_out_u256, const void* d_ids32, uint8_t hid,
                            uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_h1_32_batch_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>((uint8_t*)d_out_u256, (uint8_t*)d_ids32, hid, n);
}
void launch_sm9_keygen_scalars(void* d_t2_out, const void* d_ids32, uint8_t hid,
                               const void* d_master_k, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_keygen_scalars_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>((uint8_t*)d_t2_out, (uint8_t*)d_ids32, hid, (uint8_t*)d_master_k, n);
}
void launch_sm9_h1_plus_k_batch(void* d_out_u256, const void* d_ids32, uint8_t hid,
                                const void* d_master_k, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_h1_plus_k_batch_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>((uint8_t*)d_out_u256, (uint8_t*)d_ids32, hid, (uint8_t*)d_master_k, n);
}
void launch_sm9_g1_add_const(void* d_pts_inout, const void* d_const_pt, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_g1_add_const_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>((uint8_t*)d_pts_inout, (uint8_t*)d_const_pt, n);
}
void launch_sm9_g2_add_const(void* d_pts_inout, const void* d_const_pt, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_g2_add_const_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>((uint8_t*)d_pts_inout, (uint8_t*)d_const_pt, n);
}
void launch_sm9_h2_32_and_s_scalar(void* d_h_out, void* d_l_out,
                                   const void* d_msgs32, const void* d_w_fp12, const void* d_r_u256,
                                   uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_h2_32_and_s_scalar_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_h_out, (uint8_t*)d_l_out, (uint8_t*)d_msgs32, (uint8_t*)d_w_fp12, (uint8_t*)d_r_u256, n);
}
void launch_sm9_ibs_verify_finish(void* d_ok_u8, const void* d_u_fp12, const void* d_t_fp12,
                                  const void* d_msgs32, const void* d_h_u256,
                                  uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibs_verify_finish_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_ok_u8, (uint8_t*)d_u_fp12, (uint8_t*)d_t_fp12, (uint8_t*)d_msgs32, (uint8_t*)d_h_u256, n);
}
void launch_sm9_ibe_kdf_32(void* d_key32_out, const void* d_C_g1, const void* d_w_fp12,
                           const void* d_ids32, uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibe_kdf_32_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_key32_out, (uint8_t*)d_C_g1, (uint8_t*)d_w_fp12, (uint8_t*)d_ids32, n);
}
void launch_sm9_ka_kdf_32(void* d_sk32_out, const void* d_idA32, const void* d_idB32,
                          const void* d_RA, const void* d_RB,
                          const void* d_g1, const void* d_g2, const void* d_g3,
                          uint32_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ka_kdf_32_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_sk32_out, (uint8_t*)d_idA32, (uint8_t*)d_idB32, (uint8_t*)d_RA, (uint8_t*)d_RB,
        (uint8_t*)d_g1, (uint8_t*)d_g2, (uint8_t*)d_g3, n);
}

void launch_sm9_ref_checks(void* d_flags_i32, void* d_e1_384, void* d_g_384, void* d_g_fp12_norm, aclrtStream stream) {
    k_sm9_ref_checks_cann<<<1, nullptr, stream>>>((uint8_t*)d_flags_i32, (uint8_t*)d_e1_384, (uint8_t*)d_g_384, (uint8_t*)d_g_fp12_norm);
}
void launch_sm9_ref_g1_pmul(void* d_out, const void* d_in_or_null, const void* d_k, uint32_t n, aclrtStream stream) {
    k_sm9_ref_g1_pmul_cann<<<1, nullptr, stream>>>((uint8_t*)d_out, (uint8_t*)d_in_or_null, (uint8_t*)d_k, n);
}
void launch_sm9_ref_g2_pmul(void* d_out, const void* d_in_or_null, const void* d_k, uint32_t n, aclrtStream stream) {
    k_sm9_ref_g2_pmul_cann<<<1, nullptr, stream>>>((uint8_t*)d_out, (uint8_t*)d_in_or_null, (uint8_t*)d_k, n);
}
void launch_sm9_ref_gt_exp(void* d_out, const void* d_in_g, const void* d_k, uint32_t n, aclrtStream stream) {
    k_sm9_ref_gt_exp_cann<<<1, nullptr, stream>>>((uint8_t*)d_out, (uint8_t*)d_in_g, (uint8_t*)d_k, n);
}
void launch_sm9_ref_pairing(void* d_out, const void* d_P, const void* d_Q, uint32_t n, aclrtStream stream) {
    k_sm9_ref_pairing_cann<<<1, nullptr, stream>>>((uint8_t*)d_out, (uint8_t*)d_P, (uint8_t*)d_Q, n);
}

void launch_sm9_h1_api_cann(const void* d_ids, const void* d_ioff, const void* d_ilen,
                            uint8_t hid, void* d_h1_32, uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_h1_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_ids, (uint8_t*)d_ioff, (uint8_t*)d_ilen, hid, (uint8_t*)d_h1_32, n);
}
void launch_sm9_ibs_mpk_api_cann(const void* d_ks32, void* d_ppubs129, void* d_ok_i32, aclrtStream stream) {
    k_sm9_ibs_mpk_api_cann<<<1, nullptr, stream>>>((uint8_t*)d_ks32, (uint8_t*)d_ppubs129, (uint8_t*)d_ok_i32);
}
void launch_sm9_ibe_mpk_api_cann(const void* d_ke32, void* d_ppube65, void* d_ok_i32, aclrtStream stream) {
    k_sm9_ibe_mpk_api_cann<<<1, nullptr, stream>>>((uint8_t*)d_ke32, (uint8_t*)d_ppube65, (uint8_t*)d_ok_i32);
}
void launch_sm9_ibs_keygen_api_cann(const void* d_ks32, const void* d_ids, const void* d_ioff, const void* d_ilen,
                                    void* d_dsa65, void* d_err_i32, uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibs_keygen_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_ks32, (uint8_t*)d_ids, (uint8_t*)d_ioff, (uint8_t*)d_ilen, (uint8_t*)d_dsa65, (uint8_t*)d_err_i32, n);
}
void launch_sm9_ibe_keygen_api_cann(const void* d_ke32, uint8_t hid, const void* d_ids, const void* d_ioff, const void* d_ilen,
                                    void* d_de129, void* d_err_i32, uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibe_keygen_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_ke32, hid, (uint8_t*)d_ids, (uint8_t*)d_ioff, (uint8_t*)d_ilen, (uint8_t*)d_de129, (uint8_t*)d_err_i32, n);
}
void launch_sm9_ibs_prep_mpk_cache_cann(const void* d_ppubs129, void* d_cache_slab, void* d_ok_i32, int build_p2, aclrtStream stream) {
    k_sm9_ibs_prep_mpk_cache_cann<<<1, nullptr, stream>>>((uint8_t*)d_ppubs129, (uint8_t*)d_cache_slab, (uint8_t*)d_ok_i32, build_p2);
}
void launch_sm9_ibe_prep_mpk_cache_cann(const void* d_ppube65, void* d_cache_slab, void* d_ok_i32, int build_p1, aclrtStream stream) {
    k_sm9_ibe_prep_mpk_cache_cann<<<1, nullptr, stream>>>((uint8_t*)d_ppube65, (uint8_t*)d_cache_slab, (uint8_t*)d_ok_i32, build_p1);
}
void launch_sm9_ibs_sign_api_cann(const void* d_cache_slab, const void* d_dsa65,
                                  const void* d_msgs, const void* d_moff, const void* d_mlen,
                                  const void* d_r32, void* d_h32, void* d_s65, void* d_retry_u8,
                                  uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibs_sign_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_cache_slab, (uint8_t*)d_dsa65, (uint8_t*)d_msgs, (uint8_t*)d_moff, (uint8_t*)d_mlen,
        (uint8_t*)d_r32, (uint8_t*)d_h32, (uint8_t*)d_s65, (uint8_t*)d_retry_u8, n);
}
void launch_sm9_ibs_verify_api_cann(const void* d_cache_slab,
                                    const void* d_ids, const void* d_ioff, const void* d_ilen,
                                    const void* d_msgs, const void* d_moff, const void* d_mlen,
                                    const void* d_h32, const void* d_s65, void* d_valid_u8,
                                    uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibs_verify_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_cache_slab, (uint8_t*)d_ids, (uint8_t*)d_ioff, (uint8_t*)d_ilen,
        (uint8_t*)d_msgs, (uint8_t*)d_moff, (uint8_t*)d_mlen, (uint8_t*)d_h32, (uint8_t*)d_s65, (uint8_t*)d_valid_u8, n);
}
void launch_sm9_ibe_encap_api_cann(const void* d_cache_slab,
                                   const void* d_ids, const void* d_ioff, const void* d_ilen,
                                   const void* d_r32, uint64_t klen, void* d_c65, void* d_key, void* d_retry_u8,
                                   uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibe_encap_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_cache_slab, (uint8_t*)d_ids, (uint8_t*)d_ioff, (uint8_t*)d_ilen,
        (uint8_t*)d_r32, klen, (uint8_t*)d_c65, (uint8_t*)d_key, (uint8_t*)d_retry_u8, n);
}
void launch_sm9_ibe_decap_api_cann(const void* d_deb129,
                                   const void* d_ids, const void* d_ioff, const void* d_ilen,
                                   const void* d_c65, uint64_t klen, void* d_key, void* d_ok_u8,
                                   uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ibe_decap_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_deb129, (uint8_t*)d_ids, (uint8_t*)d_ioff, (uint8_t*)d_ilen,
        (uint8_t*)d_c65, klen, (uint8_t*)d_key, (uint8_t*)d_ok_u8, n);
}
void launch_sm9_ka_msgexch_api_cann(const void* d_ppube65, const void* d_p1_tbl_or_null,
                                    const void* d_ids, const void* d_ioff, const void* d_ilen,
                                    const void* d_r32, void* d_R65, void* d_ok_u8,
                                    uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ka_msgexch_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        (uint8_t*)d_ppube65, (uint8_t*)d_p1_tbl_or_null, (uint8_t*)d_ids, (uint8_t*)d_ioff, (uint8_t*)d_ilen,
        (uint8_t*)d_r32, (uint8_t*)d_R65, (uint8_t*)d_ok_u8, n);
}
void launch_sm9_ka_sesskey_api_cann(int is_initiator, const void* d_cache_slab,
                                    const void* d_de129, const void* d_r32,
                                    const void* d_selfR65, const void* d_peerR65,
                                    const void* d_sids, const void* d_sioff, const void* d_silen,
                                    const void* d_pids, const void* d_pioff, const void* d_pilen,
                                    uint64_t klen, void* d_sk, void* d_ok_u8,
                                    uint64_t n, uint32_t num_cores, aclrtStream stream) {
    k_sm9_ka_sesskey_api_cann<<<blk_chunk64(n, num_cores), nullptr, stream>>>(
        is_initiator, (uint8_t*)d_cache_slab, (uint8_t*)d_de129, (uint8_t*)d_r32,
        (uint8_t*)d_selfR65, (uint8_t*)d_peerR65,
        (uint8_t*)d_sids, (uint8_t*)d_sioff, (uint8_t*)d_silen,
        (uint8_t*)d_pids, (uint8_t*)d_pioff, (uint8_t*)d_pilen,
        klen, (uint8_t*)d_sk, (uint8_t*)d_ok_u8, n);
}

} // namespace sm9
} // namespace guomi
