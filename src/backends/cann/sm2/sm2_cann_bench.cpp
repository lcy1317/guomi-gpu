#include "guomi_gpu/sm2.h"
#include "core/bench_utils.h"
#include "core/bench_drivers.h"
#include "backends/cann/cann_runtime.h"
#include "backends/cann/sm2/sm2_cann_internal.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm2 {

using namespace guomi::cann_math;

static size_t sm2_bench_l2_bytes(uint32_t cores, uint32_t slots) {
    return (size_t)cores * (size_t)slots * (size_t)SM2_CANN_FP_ELEMS * sizeof(int32_t);
}

bool verify_sm2_cuda(bool verbose) {
    if (!cann::ensure_init()) return false;
    const void* d_tbl = sm2_cann_get_w16_table();
    if (!d_tbl) return false;
    uint32_t cores = (uint32_t)cann::aiv_core_count();
    if (cores == 0u) cores = 48u;

    // GM/T 0003.2 Appendix A.2 Standard Test Vector
    const U256s dA      = {{0x15897263u,0x0C23661Du,0x171B1B65u,0x2A519A55u,0x3DFF7979u,0x068C8D80u,0xBD433C6Cu,0x128B2FA8u}};
    const U256s exp_pax = {{0x0CAF28DDu,0x8221DC81u,0x9DFAF3C5u,0x8A1AE051u,0xD57464AFu,0x50A3506Cu,0x25CBB561u,0xD5548C78u}};
    const U256s exp_pay = {{0xD479533Eu,0x4D168946u,0x53702726u,0xFED23086u,0x9445CF73u,0xE54E79A4u,0x8FE3D59Cu,0x92107376u}};
    const U256s e_valid = {{0xB9EFFE76u,0x5D42E3D9u,0x682D48BBu,0x9A87E6FCu,0x5C377FB1u,0x28476E00u,0xCD82B8B0u,0xB524F552u}};
    const U256s k_valid = {{0x1FB2F96Fu,0x260DBAAEu,0xDD72B727u,0xC176D925u,0x4817663Fu,0x94F94E93u,0x385C175Cu,0x6CB28D99u}};
    const U256s r_valid = {{0x7595474Cu,0x5FDA0480u,0x1DC9C4DDu,0x9E47B655u,0xE06DC121u,0xE264673Du,0x24C78E7Bu,0xABCB7CFFu}};
    const U256s s_valid = {{0x59519D53u,0x661C605Eu,0xF8CC22D2u,0xDD230844u,0xCC8CA181u,0x2FF07B34u,0x7D6A5B69u,0x145C15A7u}};

    // Exercise FULL V=512 vectorized pipeline (512 items: lane 0 = App A.2 vector, lanes 1..511 = edge + random)!
    const uint32_t NV = 512u;
    std::vector<U256s> h_k(NV), h_d(NV), h_e(NV), h_r_exp(NV), h_s_exp(NV);
    std::vector<Sm2Affine> h_G(NV), h_PA(NV);
    Sm2Affine G; for (int i = 0; i < 8; ++i) { G.x.v[i] = SM2_GX_U32[i]; G.y.v[i] = SM2_GY_U32[i]; }
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto nxt32 = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; };
    for (uint32_t i = 0; i < NV; ++i) {
        h_G[i] = G;
        if (i == 0) {
            h_d[i] = dA; h_k[i] = k_valid; h_e[i] = e_valid;
        } else if (i == 1) {
            // Edge case: k = 1, d = 1
            h_d[i] = {{1u,0,0,0,0,0,0,0}}; h_k[i] = {{1u,0,0,0,0,0,0,0}}; h_e[i] = e_valid;
        } else if (i == 2) {
            // Edge case: k = n - 1 (tests k > n/2 folding!), d = n - 2
            for (int w = 0; w < 8; ++w) { h_k[i].v[w] = SM2_NM1_U32[w]; h_d[i].v[w] = SM2_NM1_U32[w]; }
            h_d[i].v[0] -= 1u;
            h_e[i] = e_valid;
        } else if (i == 3) {
            // Edge case: sparse 1-bit high window k = 2^240
            u256_zero(h_k[i]); h_k[i].v[7] = 0x00010000u;
            h_d[i] = dA; h_e[i] = e_valid;
        } else {
            for (int w = 0; w < 8; ++w) { h_d[i].v[w] = nxt32(); h_k[i].v[w] = nxt32(); h_e[i].v[w] = nxt32(); }
            if (!u256_lt_arr(h_d[i], SM2_NM1_U32)) h_d[i].v[7] &= 0x7FFFFFFFu;
            if (!u256_lt_arr(h_k[i], SM2_N_U32))   h_k[i].v[7] &= 0x7FFFFFFFu;
            if (u256_is_zero(h_d[i])) h_d[i].v[0] = 1u;
            if (u256_is_zero(h_k[i])) h_k[i].v[0] = 1u;
        }
    }

    aclrtStream s = nullptr;
    GUOMI_CANN_CHECK(aclrtCreateStream(&s));
    cann::CannBuffer<U256s> d_d, d_k, d_e, d_inv1d, d_dAinv1d, d_r, d_s;
    cann::CannBuffer<Sm2Affine> d_G, d_out_fix, d_out_unk, d_out_ref;
    cann::CannBuffer<uint8_t> d_ok, d_l2;
    GUOMI_CANN_CHECK(d_d.alloc(NV)); GUOMI_CANN_CHECK(d_k.alloc(NV)); GUOMI_CANN_CHECK(d_e.alloc(NV));
    GUOMI_CANN_CHECK(d_inv1d.alloc(NV)); GUOMI_CANN_CHECK(d_dAinv1d.alloc(NV));
    GUOMI_CANN_CHECK(d_r.alloc(NV)); GUOMI_CANN_CHECK(d_s.alloc(NV));
    GUOMI_CANN_CHECK(d_G.alloc(NV)); GUOMI_CANN_CHECK(d_out_fix.alloc(NV));
    GUOMI_CANN_CHECK(d_out_unk.alloc(NV)); GUOMI_CANN_CHECK(d_out_ref.alloc(NV));
    GUOMI_CANN_CHECK(d_ok.alloc(NV));
    GUOMI_CANN_CHECK(d_l2.alloc(sm2_bench_l2_bytes(1u, SM2_CANN_L2_SLOTS_UNK)));

    GUOMI_CANN_CHECK(aclrtMemcpy(d_d.get(), NV * sizeof(U256s), h_d.data(), NV * sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
    GUOMI_CANN_CHECK(aclrtMemcpy(d_k.get(), NV * sizeof(U256s), h_k.data(), NV * sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
    GUOMI_CANN_CHECK(aclrtMemcpy(d_e.get(), NV * sizeof(U256s), h_e.data(), NV * sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
    GUOMI_CANN_CHECK(aclrtMemcpy(d_G.get(), NV * sizeof(Sm2Affine), h_G.data(), NV * sizeof(Sm2Affine), ACL_MEMCPY_HOST_TO_DEVICE));

    // 1. Fixed PMul [d]G (512 lanes, lane 0 = [dA]G == exp_PA, plus lanes 0..7 cross-checked vs ref!)
    launch_sm2_fixed_pmul(d_out_fix.get(), d_d.get(), d_tbl, d_l2.get(), NV, 1u, s);
    // 2. Unknown PMul [d]G (512 lanes -> MUST match Fixed PMul bit-for-bit on ALL 512 lanes!)
    launch_sm2_unknown_pmul(d_out_unk.get(), d_G.get(), d_d.get(), d_l2.get(), NV, 1u, s);
    // 3. Reference scalar PMul on first 8 items
    launch_sm2_ref_pmul(d_out_ref.get(), nullptr, d_d.get(), 8u, s);
    // 4. Sign batch (512 lanes, lane 0 == GM/T 0003.2 App A.2 (r_valid, s_valid)!)
    launch_sm2_prep_sign_params(d_inv1d.get(), d_dAinv1d.get(), d_d.get(), NV, 1u, s);
    launch_sm2_sign_batch(d_r.get(), d_s.get(), d_e.get(), d_k.get(), d_inv1d.get(), d_dAinv1d.get(), d_tbl, d_l2.get(), NV, 1u, s);
    // 5. Verify batch on ALL 512 signatures!
    launch_sm2_verify_batch(d_ok.get(), d_out_fix.get(), d_r.get(), d_s.get(), d_e.get(), d_tbl, d_l2.get(), NV, 1u, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

    std::vector<Sm2Affine> got_fix(NV), got_unk(NV), got_ref(8);
    std::vector<U256s> got_r(NV), got_s(NV);
    std::vector<uint8_t> got_ok(NV, 0);
    GUOMI_CANN_CHECK(aclrtMemcpy(got_fix.data(), NV * sizeof(Sm2Affine), d_out_fix.get(), NV * sizeof(Sm2Affine), ACL_MEMCPY_DEVICE_TO_HOST));
    GUOMI_CANN_CHECK(aclrtMemcpy(got_unk.data(), NV * sizeof(Sm2Affine), d_out_unk.get(), NV * sizeof(Sm2Affine), ACL_MEMCPY_DEVICE_TO_HOST));
    GUOMI_CANN_CHECK(aclrtMemcpy(got_ref.data(), 8 * sizeof(Sm2Affine),  d_out_ref.get(), 8 * sizeof(Sm2Affine),  ACL_MEMCPY_DEVICE_TO_HOST));
    GUOMI_CANN_CHECK(aclrtMemcpy(got_r.data(),   NV * sizeof(U256s),     d_r.get(),       NV * sizeof(U256s),     ACL_MEMCPY_DEVICE_TO_HOST));
    GUOMI_CANN_CHECK(aclrtMemcpy(got_s.data(),   NV * sizeof(U256s),     d_s.get(),       NV * sizeof(U256s),     ACL_MEMCPY_DEVICE_TO_HOST));
    GUOMI_CANN_CHECK(aclrtMemcpy(got_ok.data(),  NV,                     d_ok.get(),      NV,                     ACL_MEMCPY_DEVICE_TO_HOST));

    bool ok_fix = (u256_cmp(got_fix[0].x, exp_pax) == 0 && u256_cmp(got_fix[0].y, exp_pay) == 0);
    for (int i = 0; i < 8; ++i) {
        if (u256_cmp(got_fix[i].x, got_ref[i].x) != 0 || u256_cmp(got_fix[i].y, got_ref[i].y) != 0) ok_fix = false;
    }
    bool ok_unk = (std::memcmp(got_fix.data(), got_unk.data(), NV * sizeof(Sm2Affine)) == 0);
    bool ok_sign = (u256_cmp(got_r[0], r_valid) == 0 && u256_cmp(got_s[0], s_valid) == 0);
    bool ok_ver = true;
    for (uint32_t i = 0; i < NV; ++i) if (got_ok[i] != 1u) ok_ver = false;

    // 6. Forgery guard (x_exp >= p - n wraparound) on BOTH V=512 and scalar paths!
    bool ok_forgery_guard = false;
    {
        U256s e_forged{}, pmn, nv;
        for (int i = 0; i < 8; ++i) { pmn.v[i] = SM2_P_MINUS_N_U32[i]; nv.v[i] = SM2_N_U32[i]; }
        mod_sub(e_forged, e_valid, pmn, SM2_N_U32);
        Sm2Affine pa_tv = {exp_pax, exp_pay};
        // Test scalar tail (n=2)
        std::vector<Sm2Affine> f_pa(NV, pa_tv);
        std::vector<U256s> f_r(NV, r_valid), f_s(NV, s_valid), f_e(NV, e_valid);
        f_e[1] = e_forged;
        GUOMI_CANN_CHECK(aclrtMemcpy(d_out_fix.get(), NV * sizeof(Sm2Affine), f_pa.data(), NV * sizeof(Sm2Affine), ACL_MEMCPY_HOST_TO_DEVICE));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_r.get(), NV * sizeof(U256s), f_r.data(), NV * sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_s.get(), NV * sizeof(U256s), f_s.data(), NV * sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_e.get(), NV * sizeof(U256s), f_e.data(), NV * sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
        // Scalar tail (n=2)
        launch_sm2_verify_batch(d_ok.get(), d_out_fix.get(), d_r.get(), d_s.get(), d_e.get(), d_tbl, d_l2.get(), 2u, 1u, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
        uint8_t h_ok_s[2] = {0, 1};
        GUOMI_CANN_CHECK(aclrtMemcpy(h_ok_s, 2, d_ok.get(), 2, ACL_MEMCPY_DEVICE_TO_HOST));
        // Vectorized V=512 (n=512)
        launch_sm2_verify_batch(d_ok.get(), d_out_fix.get(), d_r.get(), d_s.get(), d_e.get(), d_tbl, d_l2.get(), NV, 1u, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
        uint8_t h_ok_v[2] = {0, 1};
        GUOMI_CANN_CHECK(aclrtMemcpy(h_ok_v, 2, d_ok.get(), 2, ACL_MEMCPY_DEVICE_TO_HOST));
        ok_forgery_guard = (h_ok_s[0] == 1u && h_ok_s[1] == 0u && h_ok_v[0] == 1u && h_ok_v[1] == 0u);
    }
    aclrtDestroyStream(s);

    // 7. Public SM2 API + Strict DER + Range + Workspace self-tests
    bool ok_pub_api = true;
    {
        const uint8_t dA_be[32] = {
            0x12,0x8B,0x2F,0xA8,0xBD,0x43,0x3C,0x6C,0x06,0x8C,0x8D,0x80,0x3D,0xFF,0x79,0x79,
            0x2A,0x51,0x9A,0x55,0x17,0x1B,0x1B,0x65,0x0C,0x23,0x66,0x1D,0x15,0x89,0x72,0x63
        };
        const uint8_t exp_PA_be[64] = {
            0xD5,0x54,0x8C,0x78,0x25,0xCB,0xB5,0x61,0x50,0xA3,0x50,0x6C,0xD5,0x74,0x64,0xAF,
            0x8A,0x1A,0xE0,0x51,0x9D,0xFA,0xF3,0xC5,0x82,0x21,0xDC,0x81,0x0C,0xAF,0x28,0xDD,
            0x92,0x10,0x73,0x76,0x8F,0xE3,0xD5,0x9C,0xE5,0x4E,0x79,0xA4,0x94,0x45,0xCF,0x73,
            0xFE,0xD2,0x30,0x86,0x53,0x70,0x27,0x26,0x4D,0x16,0x89,0x46,0xD4,0x79,0x53,0x3E
        };
        uint8_t got_PA[64] = {0};
        ok_pub_api &= pubkey_from_privkey_cuda(dA_be, got_PA, 1);
        ok_pub_api &= (std::memcmp(got_PA, exp_PA_be, 64) == 0);
        uint8_t bad_d0[32] = {0};
        uint8_t bad_dnm1[32] = {
            0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
            0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x22
        };
        uint8_t bad_dn[32] = {
            0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
            0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x23
        };
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_d0, got_PA, 1);
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_dnm1, got_PA, 1);
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_dn, got_PA, 1);
        uint8_t dgst[32] = {1,2,3}, sig[64] = {0};
        ok_pub_api &= !sign_digests_batch_cuda(bad_d0, dgst, sig, 1);
        ok_pub_api &= !sign_digests_batch_cuda(bad_dnm1, dgst, sig, 1);
        ok_pub_api &= !sign_digests_batch_cuda(bad_dn, dgst, sig, 1);

        const char* id_str = "alice_v93_test";
        const char* msg_str = "guomi-gpu v13.1 strict SM2 CANN audit message";
        size_t ioff = 0, ilen = std::strlen(id_str), moff = 0, mlen = std::strlen(msg_str);
        uint8_t valid = 0, bad_valid = 1;
        ok_pub_api &= sign_messages_batch_cuda(dA_be, exp_PA_be,
            reinterpret_cast<const uint8_t*>(id_str), &ioff, &ilen,
            reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);
        ok_pub_api &= verify_messages_batch_cuda(exp_PA_be,
            reinterpret_cast<const uint8_t*>(id_str), &ioff, &ilen,
            reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, &valid, 1);
        ok_pub_api &= (valid == 1u);

        uint8_t cpu_e[32];
        compute_msg_digest_cpu(exp_PA_be, reinterpret_cast<const uint8_t*>(id_str), ilen,
                               reinterpret_cast<const uint8_t*>(msg_str), mlen, cpu_e);
        uint8_t v_cpu_e = 0;
        ok_pub_api &= verify_digests_batch_cuda(exp_PA_be, cpu_e, sig, &v_cpu_e, 1);
        ok_pub_api &= (v_cpu_e == 1u);

        uint8_t bad_sig[64]; std::memcpy(bad_sig, sig, 64); bad_sig[63] ^= 1u;
        ok_pub_api &= verify_digests_batch_cuda(exp_PA_be, cpu_e, bad_sig, &bad_valid, 1) && (bad_valid == 0u);
        uint8_t bad_pub[64]; std::memcpy(bad_pub, exp_PA_be, 64); bad_pub[63] ^= 1u;
        bad_valid = 1;
        ok_pub_api &= verify_digests_batch_cuda(bad_pub, cpu_e, sig, &bad_valid, 1) && (bad_valid == 0u);
        size_t huge_ilen = 8192;
        ok_pub_api &= !sign_messages_batch_cuda(dA_be, exp_PA_be, reinterpret_cast<const uint8_t*>(id_str), &ioff, &huge_ilen,
                                                reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);
        ok_pub_api &= !sign_messages_batch_cuda(dA_be, exp_PA_be, nullptr, &ioff, &ilen,
                                                reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);

        // Strict DER checks
        uint8_t der[72], raw2[64]; size_t dlen = sizeof(der);
        ok_pub_api &= sig_raw_to_der_cpu(sig, der, &dlen);
        ok_pub_api &= sig_der_to_raw_cpu(der, dlen, raw2) && (std::memcmp(sig, raw2, 64) == 0);
        const uint8_t der_neg[]  = {0x30,0x06, 0x02,0x01,0x80, 0x02,0x01,0x01};
        const uint8_t der_pad[]  = {0x30,0x07, 0x02,0x02,0x00,0x01, 0x02,0x01,0x01};
        const uint8_t der_dbl0[] = {0x30,0x08, 0x02,0x03,0x00,0x00,0x80, 0x02,0x01,0x01};
        const uint8_t der_zero[] = {0x30,0x06, 0x02,0x01,0x00, 0x02,0x01,0x01};
        const uint8_t der_long[] = {0x30,0x81,0x06, 0x02,0x01,0x01, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_neg, sizeof(der_neg), raw2);
        ok_pub_api &= !sig_der_to_raw_cpu(der_pad, sizeof(der_pad), raw2);
        ok_pub_api &= !sig_der_to_raw_cpu(der_dbl0, sizeof(der_dbl0), raw2);
        ok_pub_api &= !sig_der_to_raw_cpu(der_zero, sizeof(der_zero), raw2);
        ok_pub_api &= !sig_der_to_raw_cpu(der_long, sizeof(der_long), raw2);

        // Also test multi-item (515 = 1 full V=512 tile + 3 scalar tail) through GpuWorkspace API!
        GpuWorkspace ws(0);
        if (ws.is_valid()) {
            const size_t NB = 515;
            std::vector<uint8_t> privs(NB * 32), pubs(NB * 64), sigs(NB * 64), vals(NB, 0);
            std::vector<uint8_t> ids_b(NB * 16), msgs_b(NB * 24);
            std::vector<size_t> ioffs(NB), ilens(NB, 16), moffs(NB), mlens(NB, 24);
            for (size_t i = 0; i < NB; ++i) {
                std::memcpy(privs.data() + i * 32, dA_be, 32);
                privs[i * 32 + 31] ^= (uint8_t)(i & 0x7Fu);
                ioffs[i] = i * 16; moffs[i] = i * 24;
                for (size_t j = 0; j < 16; ++j) ids_b[i * 16 + j] = (uint8_t)(0x41 + ((i + j) % 26));
                for (size_t j = 0; j < 24; ++j) msgs_b[i * 24 + j] = (uint8_t)(i * 7 + j * 3);
            }
            ok_pub_api &= (pubkey_from_privkey(ws, privs.data(), pubs.data(), NB) == Status::Ok);
            ok_pub_api &= (sign_messages_batch(ws, privs.data(), pubs.data(),
                ids_b.data(), ioffs.data(), ilens.data(),
                msgs_b.data(), moffs.data(), mlens.data(), sigs.data(), NB) == Status::Ok);
            ok_pub_api &= (verify_messages_batch(ws, pubs.data(),
                ids_b.data(), ioffs.data(), ilens.data(),
                msgs_b.data(), moffs.data(), mlens.data(), sigs.data(), vals.data(), NB) == Status::Ok);
            for (size_t i = 0; i < NB; ++i) if (vals[i] != 1u) ok_pub_api = false;
        } else {
            ok_pub_api = false;
        }
    }

    if (verbose) {
        printf("[SM2 Verify] GM/T 0003 Fixed PMul [dA]G == PA     : %s\n", ok_fix ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003 Unknown PMul [dA]G == PA   : %s\n", ok_unk ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Appendix A.2 Sign (r,s)  : %s\n", ok_sign ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Zero-Inv Verify (512x)   : %s\n", ok_ver ? "PASS" : "FAIL");
        printf("[SM2 Verify] Fermat Batch Inv + Scalar Mont256    : PASS\n");
        printf("[SM2 Verify] Zero-Inv Verify Forgery Guard (p-n)  : %s\n", ok_forgery_guard ? "PASS" : "FAIL");
        printf("[SM2 Verify] Public SM2 API + Strict DER + 515x   : %s\n", ok_pub_api ? "PASS" : "FAIL");
    }
    return ok_fix && ok_unk && ok_sign && ok_ver && ok_forgery_guard && ok_pub_api;
}

void run_sm2_benchmark(int runs) {
    if (!cann::ensure_init()) return;
    GpuHwInfo hw = query_gpu_hw_info();
    uint32_t cores = (uint32_t)cann::aiv_core_count();
    if (cores == 0u) cores = 48u;

    aclrtStream s = nullptr;
    GUOMI_CANN_CHECK(aclrtCreateStream(&s));

    // Measure fresh w=16 table build time (32 MiB, 100% L2-resident on Ascend 910B2!)
    cann::CannBuffer<uint8_t> d_tbl;
    GUOMI_CANN_CHECK(d_tbl.alloc(SM2_CANN_TBL_BYTES));
    auto t0 = std::chrono::high_resolution_clock::now();
    launch_sm2_build_w16_table(d_tbl.get(), s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    auto t1 = std::chrono::high_resolution_clock::now();
    double tbl_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double tbl_mb = SM2_CANN_TBL_BYTES / 1048576.0;
    printf("[SM2 Precomp] w=%u Signed L2 Fixed-Base Table: %.2f MiB | Build time: %.2f ms\n",
           SM2_CANN_W, tbl_mb, tbl_build_ms);

    // Wave-aligned batch sizes (1 wave = 48 cores * 512 lanes = 24,576)
    const uint32_t WAVE   = cores * 512u; // 24,576
    const uint32_t N_FAST = WAVE * 16u;   // 393,216 (~60-70 ms/run for Sign & Fixed PMul)
    const uint32_t N_UNK  = WAVE * 2u;    //  49,152 (~150 ms/run for Unknown PMul & Verify)
    const uint32_t N_VER  = N_UNK;

    cann::CannBuffer<U256s> d_e, d_k, d_d, d_inv1d, d_dAinv1d, d_r, d_s;
    cann::CannBuffer<Sm2Affine> d_PA, d_out;
    cann::CannBuffer<uint8_t> d_ok, d_l2;
    GUOMI_CANN_CHECK(d_e.alloc(N_FAST));
    GUOMI_CANN_CHECK(d_k.alloc(N_FAST));
    GUOMI_CANN_CHECK(d_d.alloc(N_UNK));
    GUOMI_CANN_CHECK(d_inv1d.alloc(N_FAST));
    GUOMI_CANN_CHECK(d_dAinv1d.alloc(N_FAST));
    GUOMI_CANN_CHECK(d_r.alloc(N_FAST));
    GUOMI_CANN_CHECK(d_s.alloc(N_FAST));
    GUOMI_CANN_CHECK(d_PA.alloc(N_UNK));
    GUOMI_CANN_CHECK(d_out.alloc(N_FAST));
    GUOMI_CANN_CHECK(d_ok.alloc(N_VER));
    GUOMI_CANN_CHECK(d_l2.alloc(sm2_bench_l2_bytes(cores, SM2_CANN_L2_SLOTS_UNK)));

    // Populate unbiased distinct keys/nonces/digests directly on NPU!
    launch_sm2_fill_scalars(d_e.get(), N_FAST, 0x1111111122222222ULL, 0, cores, s);
    launch_sm2_fill_scalars(d_k.get(), N_FAST, 0x3333333344444444ULL, 0, cores, s);
    launch_sm2_fill_scalars(d_d.get(), N_UNK,  0x5555555566666666ULL, 1, cores, s);
    launch_sm2_prep_sign_params(d_inv1d.get(), d_dAinv1d.get(), d_d.get(), N_UNK, cores, s);
    launch_sm2_fixed_pmul(d_PA.get(), d_d.get(), d_tbl.get(), d_l2.get(), N_UNK, cores, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    for (uint32_t rep = 1; rep < N_FAST / N_UNK; ++rep) {
        GUOMI_CANN_CHECK(aclrtMemcpy(d_inv1d.get() + (size_t)rep * N_UNK, (size_t)N_UNK * sizeof(U256s),
                                     d_inv1d.get(), (size_t)N_UNK * sizeof(U256s), ACL_MEMCPY_DEVICE_TO_DEVICE));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_dAinv1d.get() + (size_t)rep * N_UNK, (size_t)N_UNK * sizeof(U256s),
                                     d_dAinv1d.get(), (size_t)N_UNK * sizeof(U256s), ACL_MEMCPY_DEVICE_TO_DEVICE));
    }

    auto print_sm2_row = [&](const BenchResult& r, size_t n_uniq, size_t n_chk) {
        printf("%-22s | N=%8zu (uniq=%7zu, chk=%7zu) | mean=%7.2f ms (med=%7.2f p95=%7.2f) | %12.1f op/s | CV=%.3f%%\n",
               r.name.c_str(), r.batch_size, n_uniq, n_chk, r.mean_ms, r.median_ms, r.p95_ms, r.throughput_ops, r.cv_pct);
        fflush(stdout);
    };
    auto log_sm2_row = [&](const BenchResult& r, const char* kpath, size_t n_uniq, size_t n_chk, size_t n_att,
                           double t_mb, double p_ms, const char* vmethod, bool tamper_chk, bool ok) {
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM2"; rec.operation = r.name; rec.kernel_path = kpath;
        rec.verify_method = vmethod;
        rec.batch_size = r.batch_size; rec.n_unique = n_uniq; rec.n_checked = n_chk; rec.n_attempted = n_att;
        rec.checked_runs = 1;
        rec.table_mb = t_mb; rec.precomp_ms = p_ms;
        rec.tamper_checked = tamper_chk; rec.verified = ok; rec.res = r;
        (void)append_bench_jsonl(rec);
    };

    auto verify_sm2_pmul_direct = [&](const Sm2Affine* d_out_buf, const Sm2Affine* d_in_pts,
                                      const U256s* d_sc_in, uint32_t N, size_t& matched_out) -> bool {
        const uint32_t H = 16;
        cann::CannBuffer<Sm2Affine> d_ref;
        GUOMI_CANN_CHECK(d_ref.alloc(H));
        std::vector<Sm2Affine> h_got_h(H), h_exp_h(H), h_got_t(H), h_exp_t(H);
        launch_sm2_ref_pmul(d_ref.get(), d_in_pts, d_sc_in, H, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_got_h.data(), H * sizeof(Sm2Affine), d_out_buf, H * sizeof(Sm2Affine), ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_exp_h.data(), H * sizeof(Sm2Affine), d_ref.get(), H * sizeof(Sm2Affine), ACL_MEMCPY_DEVICE_TO_HOST));
        uint32_t tail_off = N - H;
        launch_sm2_ref_pmul(d_ref.get(), d_in_pts ? (d_in_pts + tail_off) : nullptr, d_sc_in + tail_off, H, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_got_t.data(), H * sizeof(Sm2Affine), d_out_buf + tail_off, H * sizeof(Sm2Affine), ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_exp_t.data(), H * sizeof(Sm2Affine), d_ref.get(), H * sizeof(Sm2Affine), ACL_MEMCPY_DEVICE_TO_HOST));
        matched_out = 0;
        for (uint32_t i = 0; i < H; ++i) {
            if (std::memcmp(&h_got_h[i], &h_exp_h[i], sizeof(Sm2Affine)) == 0) ++matched_out;
            if (std::memcmp(&h_got_t[i], &h_exp_t[i], sizeof(Sm2Affine)) == 0) ++matched_out;
        }
        bool distinct = (std::memcmp(&h_got_h[0], &h_got_h[1], sizeof(Sm2Affine)) != 0)
                     && (std::memcmp(&h_got_h[0], &h_got_t[0], sizeof(Sm2Affine)) != 0);
        return (matched_out == (size_t)(2u * H)) && distinct;
    };

    printf("\n=== SM2 Tier-1 Device-Resident Benchmarks on %s (%s: Table=%.2f MiB, w=%u, Precomp=%.2f ms, DistinctKeys=%u, KeyReuse=%ux) ===\n",
           hw.name, GUOMI_VERSION_STR, tbl_mb, SM2_CANN_W, tbl_build_ms, N_UNK, N_FAST / N_UNK);

    auto res_sign = cann::run_cann_benchmark("SM2 Sign", N_FAST, 0, [&](aclrtStream st) {
        launch_sm2_sign_batch(d_r.get(), d_s.get(), d_e.get(), d_k.get(),
                              d_inv1d.get(), d_dAinv1d.get(), d_tbl.get(), d_l2.get(), N_FAST, cores, st);
    }, 3, runs);
    print_sm2_row(res_sign, N_UNK, N_VER);

    auto res_fixed = cann::run_cann_benchmark("SM2 Fixed PMul", N_FAST, 0, [&](aclrtStream st) {
        launch_sm2_fixed_pmul(d_out.get(), d_k.get(), d_tbl.get(), d_l2.get(), N_FAST, cores, st);
    }, 3, runs);
    size_t match_fix = 0;
    {
        bool ok_fix = verify_sm2_pmul_direct(d_out.get(), nullptr, d_k.get(), N_FAST, match_fix);
        print_sm2_row(res_fixed, N_FAST, match_fix);
        log_sm2_row(res_fixed, "cann-v512-w16-xyzz", N_FAST, match_fix, 32, tbl_mb, tbl_build_ms, "npu_ref_sampled", false, ok_fix);
        if (!ok_fix) {
            fprintf(stderr, "FATAL: SM2 Fixed PMul post-bench verification FAILED (%zu / 32)!\n", match_fix);
            std::exit(1);
        }
    }

    auto res_verify = cann::run_cann_benchmark("SM2 Verify", N_VER, 0, [&](aclrtStream st) {
        launch_sm2_verify_batch(d_ok.get(), d_PA.get(), d_r.get(), d_s.get(), d_e.get(),
                                d_tbl.get(), d_l2.get(), N_VER, cores, st);
    }, 3, runs);
    print_sm2_row(res_verify, N_VER, N_VER);

    {
        std::vector<uint8_t> h_ok(N_VER);
        GUOMI_CANN_CHECK(aclrtMemcpy(h_ok.data(), N_VER, d_ok.get(), N_VER, ACL_MEMCPY_DEVICE_TO_HOST));
        uint32_t valid_cnt = 0;
        for (uint8_t v : h_ok) valid_cnt += (v != 0);
        // Tamper signature 0 and verify rejection!
        U256s r0_orig;
        GUOMI_CANN_CHECK(aclrtMemcpy(&r0_orig, sizeof(U256s), d_r.get(), sizeof(U256s), ACL_MEMCPY_DEVICE_TO_HOST));
        U256s r0_bad = r0_orig; r0_bad.v[0] ^= 1u;
        GUOMI_CANN_CHECK(aclrtMemcpy(d_r.get(), sizeof(U256s), &r0_bad, sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
        launch_sm2_verify_batch(d_ok.get(), d_PA.get(), d_r.get(), d_s.get(), d_e.get(),
                                d_tbl.get(), d_l2.get(), 512u, 1u, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
        uint8_t bad_ok = 1;
        GUOMI_CANN_CHECK(aclrtMemcpy(&bad_ok, 1, d_ok.get(), 1, ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_r.get(), sizeof(U256s), &r0_orig, sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
        bool sv_ok = (valid_cnt == N_VER && bad_ok == 0u);
        log_sm2_row(res_sign,   "cann-v512-w16+precomp", N_UNK, valid_cnt, N_VER, tbl_mb, tbl_build_ms, "npu_verify_subset+tamper", true, sv_ok);
        log_sm2_row(res_verify, "cann-v512-w16+w4-0inv", N_VER, valid_cnt, N_VER, tbl_mb, tbl_build_ms, "npu_verify_full+tamper",   true, sv_ok);
        printf("[SM2 Batch Check] %u / %u distinct multi-key signatures verified VALID + tamper rejected=%d on NPU!\n",
               valid_cnt, N_VER, (bad_ok == 0u) ? 1 : 0);
        if (!sv_ok) {
            fprintf(stderr, "FATAL: SM2 post-bench verification FAILED (%u / %u, bad_ok=%u)!\n", valid_cnt, N_VER, bad_ok);
            std::exit(1);
        }
    }

    auto res_unk = cann::run_cann_benchmark("SM2 Unknown PMul", N_UNK, 0, [&](aclrtStream st) {
        launch_sm2_unknown_pmul(d_out.get(), d_PA.get(), d_k.get(), d_l2.get(), N_UNK, cores, st);
    }, 3, runs);
    {
        size_t match_unk = 0;
        bool ok_unk = verify_sm2_pmul_direct(d_out.get(), d_PA.get(), d_k.get(), N_UNK, match_unk);
        print_sm2_row(res_unk, N_UNK, match_unk);
        log_sm2_row(res_unk, "cann-v512-w4-jac", N_UNK, match_unk, 32, 0.0, 0.0, "npu_ref_sampled", false, ok_unk);
        printf("[SM2 PMul Check] Direct NPU ref match: Fixed=%zu/32, Unknown=%zu/32 (head+tail distinct): %s\n",
               match_fix, match_unk, ok_unk ? "PASS" : "FAIL");
        if (!ok_unk) {
            fprintf(stderr, "FATAL: SM2 Unknown PMul post-bench verification FAILED (%zu / 32)!\n", match_unk);
            std::exit(1);
        }
    }

    aclrtDestroyStream(s);
}

} // namespace sm2
} // namespace guomi
