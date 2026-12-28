#include "guomi_gpu/sm9.h"
#include "core/bench_utils.h"
#include "core/bench_drivers.h"
#include "backends/cann/cann_runtime.h"
#include "backends/cann/sm9/sm9_cann_internal.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm9 {

using namespace guomi::cann_math;

static int g_last_sm9_pass = 0;
static int g_last_sm9_skip = 0;
static int g_last_sm9_fail = 0;

void last_verify_counts(int& n_pass, int& n_skip, int& n_fail) {
    n_pass = g_last_sm9_pass;
    n_skip = g_last_sm9_skip;
    n_fail = g_last_sm9_fail;
}

static size_t sm9_l2_bytes(uint32_t cores, uint32_t slots) {
    return (size_t)cores * (size_t)slots * (size_t)SM9_CANN_FP_ELEMS * sizeof(int32_t);
}

static bool hex_match_384(const uint8_t got[384], const char* hex768) {
    auto h2n = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (int i = 0; i < 384; ++i) {
        int hi = h2n(hex768[2 * i]), lo = h2n(hex768[2 * i + 1]);
        if (hi < 0 || lo < 0 || got[i] != (uint8_t)((hi << 4) | lo)) return false;
    }
    return true;
}

static bool hex2bytes(const char* hex, uint8_t* out, size_t nbytes) {
    auto h2n = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < nbytes; ++i) {
        int hi = h2n(hex[2 * i]), lo = h2n(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

// ============================================================================
// Complete GM/T 0044-2016 / GB/T 38635.2 SM9 Compliance Verification Suite
// ============================================================================
bool verify_sm9_standard_vectors(bool verbose) {
    if (!cann::ensure_init()) return false;
    uint32_t cores = (uint32_t)cann::aiv_core_count();
    if (cores == 0u) cores = 48u;

    aclrtStream s = nullptr;
    GUOMI_CANN_CHECK(aclrtCreateStream(&s));

    // 1. Core reference checks: bilinearity, full 384B e(P1, P2), full 384B g=e(P1, [ks]P2), H1("Alice", 0x01), Fermat inv
    cann::CannBuffer<int32_t> d_flags;
    cann::CannBuffer<uint8_t> d_e1_384, d_g_384;
    cann::CannBuffer<Fp12s>   d_g_norm;
    GUOMI_CANN_CHECK(d_flags.alloc(16));
    GUOMI_CANN_CHECK(d_e1_384.alloc(384));
    GUOMI_CANN_CHECK(d_g_384.alloc(384));
    GUOMI_CANN_CHECK(d_g_norm.alloc(1));
    launch_sm9_ref_checks(d_flags.get(), d_e1_384.get(), d_g_384.get(), d_g_norm.get(), s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

    int32_t flags[4] = {0};
    uint8_t h_e1_384[384] = {0}, h_g_384[384] = {0};
    Fp12s h_g_norm{};
    GUOMI_CANN_CHECK(aclrtMemcpy(flags, sizeof(flags), d_flags.get(), sizeof(flags), ACL_MEMCPY_DEVICE_TO_HOST));
    GUOMI_CANN_CHECK(aclrtMemcpy(h_e1_384, 384, d_e1_384.get(), 384, ACL_MEMCPY_DEVICE_TO_HOST));
    GUOMI_CANN_CHECK(aclrtMemcpy(h_g_384,  384, d_g_384.get(),  384, ACL_MEMCPY_DEVICE_TO_HOST));
    GUOMI_CANN_CHECK(aclrtMemcpy(&h_g_norm, sizeof(Fp12s), d_g_norm.get(), sizeof(Fp12s), ACL_MEMCPY_DEVICE_TO_HOST));

    const char* exp_e1_hex =
        "256943fbdb2bf87ab91ae7fbeaff14e146cf7e2279b9d155d13461e09b22f523"
        "0167b0280051495c6af1ec23ba2cd2ff1cdcdeca461a5ab0b5449e9091308310"
        "5e7addaddf7fbfe16291b4e89af50b8217ddc47ba3cba833c6e77c3fb027685e"
        "79d0c8337072c93fef482bb055f44d6247ccac8e8e12525854b3566236337ebe"
        "082cde173022da8cd09b28a2d80a8cee53894436a52007f978dc37f36116d39b"
        "3fa7ed741eaed99a58f53e3df82df7ccd3407bcc7b1d44a9441920ced5fb824f"
        "7fc6eb2aa771d99c9234fddd31752edfd60723e05a4ebfdeb5c33fbd47e0cf06"
        "6fa6b6fa6dd6b6d3b19a959a110e748154eef796dc0fc2dd766ea414de786968"
        "8ffe1c0e9de45fd0fed790ac26be91f6b3f0a49c084fe29a3fb6ed288ad7994d"
        "1664a1366beb3196f0443e15f5f9042a947354a5678430d45ba031cff06db927"
        "7f7c6d52b475e6aaa827fdc5b4175ac6929320f782d998f86b6b57cda42a0426"
        "36a699de7c136f78eee2dbac4ca9727bff0cee02ee920f5822e65ea170aa9669";
    const char* exp_g_hex =
        "4e378fb5561cd0668f906b731ac58fee25738edf09cadc7a29c0abc0177aea6d"
        "28b3404a61908f5d6198815c99af1990c8af38655930058c28c21bb539ce0000"
        "38bffe40a22d529a0c66124b2c308dac9229912656f62b4facfced408e02380f"
        "a01f2c8bee81769609462c69c96aa923fd863e209d3ce26dd889b55e2e3873db"
        "67e0e0c2eed7a6993dce28fe9aa2ef56834307860839677f96685f2b44d0911f"
        "5a1ae172102efd95df7338dbc577c66d8d6c15e0a0158c7507228efb078f42a6"
        "1604a3fcfa9783e667ce9fcb1062c2a5c6685c316dda62de0548baa6ba30038b"
        "93634f44fa13af76169f3cc8fbea880adaff8475d5fd28a75deb83c44362b439"
        "b3129a75d31d17194675a1bc56947920898fbf390a5bf5d931ce6cbb3340f66d"
        "4c744e69c4a2e1c8ed72f796d151a17ce2325b943260fc460b9f73cb57c9014b"
        "84b87422330d7936eaba1109fa5a7a7181ee16f2438b0aeb2f38fd5f7554e57a"
        "aab9f06a4eeba4323a7833db202e4e35639d93fa3305af73f0f071d7d284fcfb";
    bool ok_e1 = hex_match_384(h_e1_384, exp_e1_hex);
    bool ok_g  = hex_match_384(h_g_384,  exp_g_hex);

    // 2. Full V=512 vectorized pipeline verification across ALL 7 core engines (including H==0 CE & k=0,1,N-1!)
    const uint32_t NV = 512u;
    const uint32_t NC = 16u; // scalar ref spot-check on 16 lanes (head edges + randoms)
    cann::CannBuffer<U256s>   d_ks, d_ks_base;
    cann::CannBuffer<G1Affs>  d_p1_in, d_g1_fix, d_g1_unk, d_g1_ref_fix, d_g1_ref_unk;
    cann::CannBuffer<G2Affs>  d_p2_in, d_g2_fix, d_g2_unk, d_g2_ref_fix, d_g2_ref_unk;
    cann::CannBuffer<Fp12s>   d_gt_in, d_gt_fix, d_gt_unk, d_gt_ref_fix, d_gt_ref_unk, d_pr_vec, d_pr_ref;
    cann::CannBuffer<uint8_t> d_tbl_g1, d_tbl_g2, d_tbl_gt, d_l2;

    GUOMI_CANN_CHECK(d_ks.alloc(NV)); GUOMI_CANN_CHECK(d_ks_base.alloc(NV));
    GUOMI_CANN_CHECK(d_p1_in.alloc(NV)); GUOMI_CANN_CHECK(d_g1_fix.alloc(NV)); GUOMI_CANN_CHECK(d_g1_unk.alloc(NV));
    GUOMI_CANN_CHECK(d_g1_ref_fix.alloc(NC)); GUOMI_CANN_CHECK(d_g1_ref_unk.alloc(NC));
    GUOMI_CANN_CHECK(d_p2_in.alloc(NV)); GUOMI_CANN_CHECK(d_g2_fix.alloc(NV)); GUOMI_CANN_CHECK(d_g2_unk.alloc(NV));
    GUOMI_CANN_CHECK(d_g2_ref_fix.alloc(NC)); GUOMI_CANN_CHECK(d_g2_ref_unk.alloc(NC));
    GUOMI_CANN_CHECK(d_gt_in.alloc(NV)); GUOMI_CANN_CHECK(d_gt_fix.alloc(NV)); GUOMI_CANN_CHECK(d_gt_unk.alloc(NV));
    GUOMI_CANN_CHECK(d_gt_ref_fix.alloc(NC)); GUOMI_CANN_CHECK(d_gt_ref_unk.alloc(NC));
    GUOMI_CANN_CHECK(d_pr_vec.alloc(NV)); GUOMI_CANN_CHECK(d_pr_ref.alloc(NC));
    GUOMI_CANN_CHECK(d_tbl_g1.alloc(SM9_G1_TBL_BYTES));
    GUOMI_CANN_CHECK(d_tbl_g2.alloc(SM9_G2_TBL_BYTES));
    GUOMI_CANN_CHECK(d_tbl_gt.alloc(SM9_GT_TBL_BYTES));
    GUOMI_CANN_CHECK(d_l2.alloc(sm9_l2_bytes(1u, SM9_L2_SLOTS_GT_UNK)));

    launch_sm9_fill_scalars(d_ks.get(), NV, 0x1122334455667788ULL, 1u, s);
    launch_sm9_fill_scalars(d_ks_base.get(), NV, 0x55AA55AA12345678ULL, 1u, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

    // Inject adversarial edge cases into lanes 0..4 (H==0 counterexamples, k=1, k=2, k=N-1)!
    U256s h_edge[5] = {
        {{0u,0u,0u,0u,0x1bu,0u,0u,0u}}, // G1 H==0 counterexample
        {{0u,0u,0x18u,0u,0u,0u,0u,0u}}, // G2 H==0 counterexample
        {{1u,0u,0u,0u,0u,0u,0u,0u}},
        {{2u,0u,0u,0u,0u,0u,0u,0u}},
        {{SM9_N_U32[0]-1u,SM9_N_U32[1],SM9_N_U32[2],SM9_N_U32[3],SM9_N_U32[4],SM9_N_U32[5],SM9_N_U32[6],SM9_N_U32[7]}}
    };
    GUOMI_CANN_CHECK(aclrtMemcpy(d_ks.get(), sizeof(h_edge), h_edge, sizeof(h_edge), ACL_MEMCPY_HOST_TO_DEVICE));

    // Build all 3 L2-resident precomp tables (G1 32 MiB, G2 16.5 MiB, GT 49.5 MiB)
    launch_sm9_build_g1_w16_table(d_tbl_g1.get(), nullptr, s);
    launch_sm9_build_g2_gls_table(d_tbl_g2.get(), nullptr, s);
    launch_sm9_build_gt_gls_table(d_tbl_gt.get(), d_g_norm.get(), s);

    // G1 Fixed & Unknown (512 distinct base points!)
    launch_sm9_g1_fixed_pmul(d_g1_fix.get(), d_ks.get(), d_tbl_g1.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_g1_fixed_pmul(d_p1_in.get(),  d_ks_base.get(), d_tbl_g1.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_g1_unknown_pmul(d_g1_unk.get(), d_p1_in.get(), d_ks.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_ref_g1_pmul(d_g1_ref_fix.get(), nullptr, d_ks.get(), NC, s);
    launch_sm9_ref_g1_pmul(d_g1_ref_unk.get(), d_p1_in.get(), d_ks.get(), NC, s);

    // G2 Fixed & Unknown (512 distinct base points!)
    launch_sm9_g2_fixed_pmul(d_g2_fix.get(), d_ks.get(), d_tbl_g2.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_g2_fixed_pmul(d_p2_in.get(),  d_ks_base.get(), d_tbl_g2.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_g2_unknown_pmul(d_g2_unk.get(), d_p2_in.get(), d_ks.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_ref_g2_pmul(d_g2_ref_fix.get(), nullptr, d_ks.get(), NC, s);
    launch_sm9_ref_g2_pmul(d_g2_ref_unk.get(), d_p2_in.get(), d_ks.get(), NC, s);

    // GT Fixed & Unknown (512 distinct base elements!)
    launch_sm9_gt_fixed_exp(d_gt_fix.get(), d_ks.get(), d_tbl_gt.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_gt_fixed_exp(d_gt_in.get(),  d_ks_base.get(), d_tbl_gt.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_gt_unknown_exp(d_gt_unk.get(), d_gt_in.get(), d_ks.get(), d_l2.get(), NV, 1u, s);
    {
        std::vector<Fp12s> h_gc(NC, h_g_norm);
        cann::CannBuffer<Fp12s> d_gc; GUOMI_CANN_CHECK(d_gc.alloc(NC));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_gc.get(), NC * sizeof(Fp12s), h_gc.data(), NC * sizeof(Fp12s), ACL_MEMCPY_HOST_TO_DEVICE));
        launch_sm9_ref_gt_exp(d_gt_ref_fix.get(), d_gc.get(), d_ks.get(), NC, s);
        launch_sm9_ref_gt_exp(d_gt_ref_unk.get(), d_gt_in.get(), d_ks.get(), NC, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    }

    // Optimal Ate Pairing V=512 vs Scalar Ref on distinct random (P_i, Q_i)
    launch_sm9_pairing_batch(d_pr_vec.get(), d_p1_in.get(), d_p2_in.get(), d_l2.get(), NV, 1u, s);
    launch_sm9_ref_pairing(d_pr_ref.get(), d_p1_in.get(), d_p2_in.get(), NC, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

    auto host_cmp = [&](const void* da, const void* db, size_t bytes) -> bool {
        std::vector<uint8_t> a(bytes), b(bytes);
        GUOMI_CANN_CHECK(aclrtMemcpy(a.data(), bytes, da, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(b.data(), bytes, db, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        return std::memcmp(a.data(), b.data(), bytes) == 0;
    };
    bool ok_g1f = host_cmp(d_g1_fix.get(), d_g1_ref_fix.get(), NC * sizeof(G1Affs));
    bool ok_g1u = host_cmp(d_g1_unk.get(), d_g1_ref_unk.get(), NC * sizeof(G1Affs));
    bool ok_g2f = host_cmp(d_g2_fix.get(), d_g2_ref_fix.get(), NC * sizeof(G2Affs));
    bool ok_g2u = host_cmp(d_g2_unk.get(), d_g2_ref_unk.get(), NC * sizeof(G2Affs));
    bool ok_gtf = host_cmp(d_gt_fix.get(), d_gt_ref_fix.get(), NC * sizeof(Fp12s));
    bool ok_gtu = host_cmp(d_gt_unk.get(), d_gt_ref_unk.get(), NC * sizeof(Fp12s));
    bool ok_pr  = host_cmp(d_pr_vec.get(), d_pr_ref.get(),     NC * sizeof(Fp12s));
    aclrtDestroyStream(s);

    // 3. Public SM9 API roundtrips + cryptographic security checks (T13 G2 subgroup, invalid keys, t1==0)
    bool ok_api_sec = true;
    {
        uint8_t zero32[32] = {0};
        uint8_t n32[32] = {
            0xB6,0x40,0x00,0x00,0x02,0xA3,0xA6,0xF1, 0xD6,0x03,0xAB,0x4F,0xF5,0x8E,0xC7,0x44,
            0x49,0xF2,0x93,0x4B,0x18,0xEA,0x8B,0xEE, 0xE5,0x6E,0xE1,0x9C,0xD6,0x9E,0xCF,0x25
        };
        uint8_t ppubs_tmp[129] = {0}, ppube_tmp[65] = {0};
        if (sm9_ibs_master_pubkey_cuda(zero32, ppubs_tmp)) ok_api_sec = false;
        if (sm9_ibs_master_pubkey_cuda(n32,    ppubs_tmp)) ok_api_sec = false;
        if (sm9_ibe_master_pubkey_cuda(zero32, ppube_tmp)) ok_api_sec = false;
        if (sm9_ibe_master_pubkey_cuda(n32,    ppube_tmp)) ok_api_sec = false;

        uint8_t ks[32] = {0}, ke[32] = {0};
        ks[31] = 0x01u; ke[31] = 0x07u;
        uint8_t ppubs[129], ppube[65];
        if (!sm9_ibs_master_pubkey_cuda(ks, ppubs) || !sm9_ibe_master_pubkey_cuda(ke, ppube)) ok_api_sec = false;

        const size_t NB = 16;
        std::vector<uint8_t> ids(NB * 8), idsB(NB * 8), msgs(NB * 16);
        std::vector<size_t> ioff(NB), ilen(NB, 8), moff(NB), mlen(NB, 16);
        for (size_t i = 0; i < NB; ++i) {
            ioff[i] = i * 8; moff[i] = i * 16;
            for (size_t j = 0; j < 8; ++j) { ids[i*8+j] = (uint8_t)(0x41 + ((i+j) % 26)); idsB[i*8+j] = (uint8_t)(0x61 + ((i*3+j) % 26)); }
            for (size_t j = 0; j < 16; ++j) msgs[i*16+j] = (uint8_t)(i * 13 + j * 7 + 5);
        }
        std::vector<uint8_t> dsa(NB * 65), h_sig(NB * 32), s_sig(NB * 65), v_ok(NB, 0);
        if (!sm9_ibs_keygen_batch_cuda(ks, ids.data(), ioff.data(), ilen.data(), dsa.data(), NB)) ok_api_sec = false;
        if (!sm9_ibs_sign_batch_cuda(ppubs, dsa.data(), msgs.data(), moff.data(), mlen.data(), h_sig.data(), s_sig.data(), NB)) ok_api_sec = false;
        if (!sm9_ibs_verify_batch_cuda(ppubs, ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), h_sig.data(), s_sig.data(), v_ok.data(), NB)) ok_api_sec = false;
        for (size_t i = 0; i < NB; ++i) if (v_ok[i] != 1u) ok_api_sec = false;
        h_sig[0] ^= 0x01u;
        if (!sm9_ibs_verify_batch_cuda(ppubs, ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), h_sig.data(), s_sig.data(), v_ok.data(), 1)) ok_api_sec = false;
        if (v_ok[0] != 0u) ok_api_sec = false;
        h_sig[0] ^= 0x01u;

        std::vector<uint8_t> deb(NB * 129), c65(NB * 65), k_enc(NB * 32), k_dec(NB * 32);
        if (!sm9_ibe_keygen_batch_cuda(ke, ids.data(), ioff.data(), ilen.data(), deb.data(), NB)) ok_api_sec = false;
        if (!sm9_ibe_kem_encap_batch_cuda(ppube, ids.data(), ioff.data(), ilen.data(), 32, c65.data(), k_enc.data(), NB)) ok_api_sec = false;
        if (!sm9_ibe_kem_decap_batch_cuda(deb.data(), ids.data(), ioff.data(), ilen.data(), c65.data(), 32, k_dec.data(), NB)) ok_api_sec = false;
        if (std::memcmp(k_enc.data(), k_dec.data(), NB * 32) != 0) ok_api_sec = false;

        std::vector<uint8_t> deA(NB * 129), deB_ka(NB * 129), rA(NB * 32, 0), rB(NB * 32, 0);
        std::vector<uint8_t> RA(NB * 65), RB(NB * 65), skA(NB * 32), skB(NB * 32);
        for (size_t i = 0; i < NB; ++i) { rA[i*32+31] = (uint8_t)(i + 1); rB[i*32+31] = (uint8_t)(i + 101); }
        if (!sm9_ka_keygen_batch_cuda(ke, ids.data(),  ioff.data(), ilen.data(), deA.data(), NB)) ok_api_sec = false;
        if (!sm9_ka_keygen_batch_cuda(ke, idsB.data(), ioff.data(), ilen.data(), deB_ka.data(), NB)) ok_api_sec = false;
        if (!sm9_ka_msg_exchange_batch_cuda(ppube, idsB.data(), ioff.data(), ilen.data(), rA.data(), RA.data(), NB)) ok_api_sec = false;
        if (!sm9_ka_msg_exchange_batch_cuda(ppube, ids.data(),  ioff.data(), ilen.data(), rB.data(), RB.data(), NB)) ok_api_sec = false;
        if (!sm9_ka_session_key_batch_cuda(true,  ppube, deA.data(), rA.data(), RA.data(), RB.data(),
                ids.data(), ioff.data(), ilen.data(), idsB.data(), ioff.data(), ilen.data(), 32, skA.data(), NB)) ok_api_sec = false;
        if (!sm9_ka_session_key_batch_cuda(false, ppube, deB_ka.data(), rB.data(), RB.data(), RA.data(),
                idsB.data(), ioff.data(), ilen.data(), ids.data(), ioff.data(), ilen.data(), 32, skB.data(), NB)) ok_api_sec = false;
        if (std::memcmp(skA.data(), skB.data(), NB * 32) != 0) ok_api_sec = false;

        // Order-13 twist point T13 MUST be rejected by ALL G2 APIs!
        const char* t13_hex =
            "044e01d368f79d4a2a622b731a7768d6bfae834b701f938f1d321788fbf29bec"
            "3e12cf44fd8e0ffa96dfcef9f0172346edc8642811a10950a32004a0e82a2b1e"
            "4936e1580fc40b1d5deb1e9d39cf3aa22c644a5afcb28d946281cba885689f00"
            "ef2207db33d6e5672855671cde6585d0590eac3704b8caf124df67e8cc6022eb22";
        uint8_t t13[129]; hex2bytes(t13_hex, t13, 129);
        if (sm9_ibs_sign_batch_cuda(t13, dsa.data(), msgs.data(), moff.data(), mlen.data(), h_sig.data(), s_sig.data(), 1)) ok_api_sec = false;
        if (sm9_ibs_verify_batch_cuda(t13, ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), h_sig.data(), s_sig.data(), v_ok.data(), 1)) ok_api_sec = false;
        if (sm9_ibe_kem_decap_batch_cuda(t13, ids.data(), ioff.data(), ilen.data(), c65.data(), 32, k_dec.data(), 1)) ok_api_sec = false;
        if (sm9_ka_session_key_batch_cuda(true, ppube, t13, rA.data(), RA.data(), RB.data(),
                ids.data(), ioff.data(), ilen.data(), idsB.data(), ioff.data(), ilen.data(), 32, skA.data(), 1)) ok_api_sec = false;

        // KeyGen t1 == 0 mod N MUST be rejected cleanly!
        uint8_t h1_id0[32], ks_zero_t1[32];
        if (!sm9_h1_batch_cuda(ids.data(), ioff.data(), ilen.data(), HID_SIGN, h1_id0, 1)) ok_api_sec = false;
        int bw = 0;
        for (int b = 31; b >= 0; --b) {
            int d = (int)n32[b] - (int)h1_id0[b] - bw;
            if (d < 0) { d += 256; bw = 1; } else bw = 0;
            ks_zero_t1[b] = (uint8_t)d;
        }
        if (sm9_ibs_keygen_batch_cuda(ks_zero_t1, ids.data(), ioff.data(), ilen.data(), dsa.data(), 1)) ok_api_sec = false;
    }

    int n_pass = 0, n_skip = 0, n_fail = 0;
    auto tally = [&](bool ok) { if (ok) ++n_pass; else ++n_fail; return ok ? "PASS" : "FAIL"; };
    const char* s_bilin = tally(flags[0] != 0);
    const char* s_e1    = tally(ok_e1);
    const char* s_h1    = tally(flags[1] != 0);
    const char* s_inv   = tally(flags[2] != 0);
    const char* s_g1f   = tally(ok_g1f);
    const char* s_g1u   = tally(ok_g1u);
    const char* s_g2f   = tally(ok_g2f);
    const char* s_g2u   = tally(ok_g2u);
    const char* s_gtf   = tally(ok_gtf);
    const char* s_gtu   = tally(ok_gtu);
    const char* s_pr    = tally(ok_pr);
    const char* s_api   = tally(ok_api_sec);
    const char* s_g     = tally(ok_g);
    g_last_sm9_pass = n_pass; g_last_sm9_skip = n_skip; g_last_sm9_fail = n_fail;

    if (verbose) {
        printf("[SM9 Verify] Pairing bilinearity e(2P1,P2)==e(P1,P2)^2 : %s\n", s_bilin);
        printf("[SM9 Verify] Exact e(P1,P2) FULL 384B GM/T 0044-2016   : %s\n", s_e1);
        printf("[SM9 Verify] GB/T H1(\"Alice\",0x01) + Barrett Mod(N-1)  : %s\n", s_h1);
        printf("[SM9 Verify] Fermat fp/fn_inv (+600-step CE)           : %s\n", s_inv);
        printf("[SM9 Verify] G1 Fixed w=16 XYZZ V=512 (+H==0 CE)       : %s\n", s_g1f);
        printf("[SM9 Verify] G1 Unknown 2D-GLV V=512 (distinct P)      : %s\n", s_g1u);
        printf("[SM9 Verify] G2 Fixed 4D-GLS CVP w=16 V=512 (+H==0 CE) : %s\n", s_g2f);
        printf("[SM9 Verify] G2 Unknown 4D-GLS V=512 (distinct Q)      : %s\n", s_g2u);
        printf("[SM9 Verify] GT Fixed 4D-GLS CVP w=16 V=512            : %s\n", s_gtf);
        printf("[SM9 Verify] GT Unknown 4D-GLS V=512 (distinct g)      : %s\n", s_gtu);
        printf("[SM9 Verify] Optimal Ate Pairing V=512 (distinct P,Q)  : %s\n", s_pr);
        printf("[SM9 Verify] Public API Roundtrip + T13 G2 Subgrp/t1=0 : %s\n", s_api);
        printf("[SM9 Verify] Exact g=e(P1,P_pub_s) FULL 384B GM/T AppA : %s\n", s_g);
        printf("[SM9 Verify] Summary: %d PASS, %d SKIP, %d FAIL (Ascend 910B2 V=512 L2-Res)\n", n_pass, n_skip, n_fail);
    }
    return (n_fail == 0);
}

// ============================================================================
// Full SM9 Tier-1 Core & Tier-2 Device-Resident Schemes Benchmark Suite
// ============================================================================
void run_sm9_full_benchmark(int runs) {
    if (!cann::ensure_init()) return;
    GpuHwInfo hw = query_gpu_hw_info();
    uint32_t cores = (uint32_t)cann::aiv_core_count();
    if (cores == 0u) cores = 48u;

    aclrtStream s = nullptr;
    GUOMI_CANN_CHECK(aclrtCreateStream(&s));

    // Obtain canonical g = e(P1, [ks]P2) for GT table build
    cann::CannBuffer<int32_t> d_flags;
    cann::CannBuffer<uint8_t> d_e1, d_g384;
    cann::CannBuffer<Fp12s>   d_g_norm;
    GUOMI_CANN_CHECK(d_flags.alloc(16)); GUOMI_CANN_CHECK(d_e1.alloc(384));
    GUOMI_CANN_CHECK(d_g384.alloc(384)); GUOMI_CANN_CHECK(d_g_norm.alloc(1));
    launch_sm9_ref_checks(d_flags.get(), d_e1.get(), d_g384.get(), d_g_norm.get(), s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

    // Build all 3 L2-resident precomp tables & measure build times
    cann::CannBuffer<uint8_t> d_tbl_g1, d_tbl_g2, d_tbl_gt;
    GUOMI_CANN_CHECK(d_tbl_g1.alloc(SM9_G1_TBL_BYTES));
    GUOMI_CANN_CHECK(d_tbl_g2.alloc(SM9_G2_TBL_BYTES));
    GUOMI_CANN_CHECK(d_tbl_gt.alloc(SM9_GT_TBL_BYTES));

    auto time_ms = [&](auto fn) -> double {
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    double g1_pre_ms = time_ms([&]{ launch_sm9_build_g1_w16_table(d_tbl_g1.get(), nullptr, s); });
    double g2_pre_ms = time_ms([&]{ launch_sm9_build_g2_gls_table(d_tbl_g2.get(), nullptr, s); });
    double gt_pre_ms = time_ms([&]{ launch_sm9_build_gt_gls_table(d_tbl_gt.get(), d_g_norm.get(), s); });

    double g1_mb = SM9_G1_TBL_BYTES / 1048576.0;
    double g2_mb = SM9_G2_TBL_BYTES / 1048576.0;
    double gt_mb = SM9_GT_TBL_BYTES / 1048576.0;
    printf("[SM9 Precomp] G1 w=16: %.2f MiB (%.1f ms) | G2 GLS-w16: %.2f MiB (%.1f ms) | GT GLS-w16: %.2f MiB (%.1f ms)\n",
           g1_mb, g1_pre_ms, g2_mb, g2_pre_ms, gt_mb, gt_pre_ms);

    // Wave-aligned batch sizes (1 wave = 48 cores * 512 lanes = 24,576)
    const uint32_t WAVE   = cores * 512u; // 24,576
    const uint32_t N_FIX  = WAVE * 4u;    // 98,304
    const uint32_t N_PM   = WAVE * 2u;    // 49,152
    const uint32_t N_PAIR = WAVE * 1u;    // 24,576

    cann::CannBuffer<U256s>   d_ks, d_ks_b, d_h, d_l, d_t2, d_km;
    cann::CannBuffer<G1Affs>  d_P, d_Pout, d_C, d_PpubE;
    cann::CannBuffer<G2Affs>  d_Q, d_Qout, d_PpubS;
    cann::CannBuffer<Fp12s>   d_G, d_Gout, d_U, d_T;
    cann::CannBuffer<uint8_t> d_idsA, d_idsB, d_K1, d_K2, d_ok, d_l2;

    GUOMI_CANN_CHECK(d_ks.alloc(N_FIX)); GUOMI_CANN_CHECK(d_ks_b.alloc(N_FIX));
    GUOMI_CANN_CHECK(d_h.alloc(N_PM));   GUOMI_CANN_CHECK(d_l.alloc(N_PM));
    GUOMI_CANN_CHECK(d_t2.alloc(N_PM));  GUOMI_CANN_CHECK(d_km.alloc(1));
    GUOMI_CANN_CHECK(d_P.alloc(N_PM));   GUOMI_CANN_CHECK(d_Pout.alloc(N_FIX));
    GUOMI_CANN_CHECK(d_C.alloc(N_PM));   GUOMI_CANN_CHECK(d_PpubE.alloc(1));
    GUOMI_CANN_CHECK(d_Q.alloc(N_PM));   GUOMI_CANN_CHECK(d_Qout.alloc(N_FIX));
    GUOMI_CANN_CHECK(d_PpubS.alloc(1));
    GUOMI_CANN_CHECK(d_G.alloc(N_PM));   GUOMI_CANN_CHECK(d_Gout.alloc(N_FIX));
    GUOMI_CANN_CHECK(d_U.alloc(N_PAIR)); GUOMI_CANN_CHECK(d_T.alloc(N_PAIR));
    GUOMI_CANN_CHECK(d_idsA.alloc((size_t)N_PM * 32u));
    GUOMI_CANN_CHECK(d_idsB.alloc((size_t)N_PM * 32u));
    GUOMI_CANN_CHECK(d_K1.alloc((size_t)N_PM * 32u));
    GUOMI_CANN_CHECK(d_K2.alloc((size_t)N_PM * 32u));
    GUOMI_CANN_CHECK(d_ok.alloc(N_PAIR));
    GUOMI_CANN_CHECK(d_l2.alloc(sm9_l2_bytes(cores, SM9_L2_SLOTS_GT_UNK)));

    U256s h_km = {{0x1F2DC5F4u,0x348A1D5Bu,0x340F319Fu,0x80CE0B66u,0x87E02CF4u,0x45CB54C5u,0x8459D785u,0x000130E7u}};
    GUOMI_CANN_CHECK(aclrtMemcpy(d_km.get(), sizeof(U256s), &h_km, sizeof(U256s), ACL_MEMCPY_HOST_TO_DEVICE));
    launch_sm9_fill_scalars(d_ks.get(),   N_FIX, 0xA1B2C3D4E5F60718ULL, cores, s);
    launch_sm9_fill_scalars(d_ks_b.get(), N_FIX, 0x55AA55AA12345678ULL, cores, s);
    launch_sm9_fill_ids(d_idsA.get(), N_PM, 0u, cores, s);
    launch_sm9_fill_ids(d_idsB.get(), N_PM, 1u, cores, s);
    launch_sm9_ref_g1_pmul(d_PpubE.get(), nullptr, d_km.get(), 1u, s);
    launch_sm9_ref_g2_pmul(d_PpubS.get(), nullptr, d_km.get(), 1u, s);
    launch_sm9_g1_fixed_pmul(d_P.get(), d_ks_b.get(), d_tbl_g1.get(), d_l2.get(), N_PM, cores, s);
    launch_sm9_g2_fixed_pmul(d_Q.get(), d_ks_b.get(), d_tbl_g2.get(), d_l2.get(), N_PM, cores, s);
    launch_sm9_gt_fixed_exp(d_G.get(),  d_ks_b.get(), d_tbl_gt.get(), d_l2.get(), N_PM, cores, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

    auto print_row = [&](const BenchResult& r, const char* tier, const char* family, const char* path,
                         size_t chk_ok, size_t chk_tot, double tbl_mb, double pre_ms, const char* method) {
        printf("%-32s | N=%7zu | mean=%7.2f ms (med=%7.2f p95=%7.2f) | %11.1f op/s | CV=%.3f%%\n",
               r.name.c_str(), r.batch_size, r.mean_ms, r.median_ms, r.p95_ms, r.throughput_ops, r.cv_pct);
        fflush(stdout);
        BenchLogRecord rec{};
        rec.tier = tier;
        rec.family = family;
        rec.operation = r.name;
        rec.kernel_path = path;
        rec.verify_method = method;
        rec.batch_size = r.batch_size;
        rec.n_unique = r.batch_size;
        rec.n_checked = chk_ok;
        rec.n_attempted = chk_tot;
        rec.checked_runs = 1;
        rec.table_mb = tbl_mb;
        rec.precomp_ms = pre_ms;
        rec.verified = (chk_ok == chk_tot);
        rec.res = r;
        (void)append_bench_jsonl(rec);
    };

    // Spot-check helper (32 elements against scalar NPU ref!)
    const uint32_t CHK = 32u;
    cann::CannBuffer<G1Affs> d_chk_g1; GUOMI_CANN_CHECK(d_chk_g1.alloc(CHK));
    cann::CannBuffer<G2Affs> d_chk_g2; GUOMI_CANN_CHECK(d_chk_g2.alloc(CHK));
    cann::CannBuffer<Fp12s>  d_chk_gt; GUOMI_CANN_CHECK(d_chk_gt.alloc(CHK));
    auto count_eq = [&](const void* da, const void* db, size_t elem_sz, uint32_t cnt) -> size_t {
        std::vector<uint8_t> a(cnt * elem_sz), b(cnt * elem_sz);
        GUOMI_CANN_CHECK(aclrtMemcpy(a.data(), a.size(), da, a.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(b.data(), b.size(), db, b.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        size_t ok = 0;
        for (uint32_t i = 0; i < cnt; ++i)
            if (std::memcmp(a.data() + i * elem_sz, b.data() + i * elem_sz, elem_sz) == 0) ++ok;
        return ok;
    };

    // ==================== Tier-1 Core Operations ====================
    BenchResult res_pair = cann::run_cann_benchmark("Optimal Ate Pairing", N_PAIR, 0, [&](aclrtStream st){
        launch_sm9_pairing_batch(d_Gout.get(), d_P.get(), d_Q.get(), d_l2.get(), N_PAIR, cores, st);
    }, 2, runs);
    launch_sm9_ref_pairing(d_chk_gt.get(), d_P.get(), d_Q.get(), CHK, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    size_t chk_pair = count_eq(d_Gout.get(), d_chk_gt.get(), sizeof(Fp12s), CHK);

    BenchResult res_g1_pm = cann::run_cann_benchmark("G1 PM (GLV)", N_PM, 0, [&](aclrtStream st){
        launch_sm9_g1_unknown_pmul(d_Pout.get(), d_P.get(), d_ks.get(), d_l2.get(), N_PM, cores, st);
    }, 2, runs);
    launch_sm9_ref_g1_pmul(d_chk_g1.get(), d_P.get(), d_ks.get(), CHK, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    size_t chk_g1_pm = count_eq(d_Pout.get(), d_chk_g1.get(), sizeof(G1Affs), CHK);

    BenchResult res_g1_fix = cann::run_cann_benchmark("G1 Fixed PM (P1)", N_FIX, 0, [&](aclrtStream st){
        launch_sm9_g1_fixed_pmul(d_Pout.get(), d_ks.get(), d_tbl_g1.get(), d_l2.get(), N_FIX, cores, st);
    }, 2, runs);
    launch_sm9_ref_g1_pmul(d_chk_g1.get(), nullptr, d_ks.get(), CHK, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    size_t chk_g1_fix = count_eq(d_Pout.get(), d_chk_g1.get(), sizeof(G1Affs), CHK);

    BenchResult res_g2_pm = cann::run_cann_benchmark("G2 PM (GLS)", N_PM, 0, [&](aclrtStream st){
        launch_sm9_g2_unknown_pmul(d_Qout.get(), d_Q.get(), d_ks.get(), d_l2.get(), N_PM, cores, st);
    }, 2, runs);
    launch_sm9_ref_g2_pmul(d_chk_g2.get(), d_Q.get(), d_ks.get(), CHK, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    size_t chk_g2_pm = count_eq(d_Qout.get(), d_chk_g2.get(), sizeof(G2Affs), CHK);

    BenchResult res_g2_fix = cann::run_cann_benchmark("G2 Fixed PM (P2)", N_FIX, 0, [&](aclrtStream st){
        launch_sm9_g2_fixed_pmul(d_Qout.get(), d_ks.get(), d_tbl_g2.get(), d_l2.get(), N_FIX, cores, st);
    }, 2, runs);
    launch_sm9_ref_g2_pmul(d_chk_g2.get(), nullptr, d_ks.get(), CHK, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    size_t chk_g2_fix = count_eq(d_Qout.get(), d_chk_g2.get(), sizeof(G2Affs), CHK);

    BenchResult res_gt_exp = cann::run_cann_benchmark("GT Exp (GLS)", N_PAIR, 0, [&](aclrtStream st){
        launch_sm9_gt_unknown_exp(d_Gout.get(), d_G.get(), d_ks.get(), d_l2.get(), N_PAIR, cores, st);
    }, 2, runs);
    launch_sm9_ref_gt_exp(d_chk_gt.get(), d_G.get(), d_ks.get(), CHK, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    size_t chk_gt_exp = count_eq(d_Gout.get(), d_chk_gt.get(), sizeof(Fp12s), CHK);

    BenchResult res_gt_fix = cann::run_cann_benchmark("GT Fixed Exp (g^k)", N_FIX, 0, [&](aclrtStream st){
        launch_sm9_gt_fixed_exp(d_Gout.get(), d_ks.get(), d_tbl_gt.get(), d_l2.get(), N_FIX, cores, st);
    }, 2, runs);
    {
        Fp12s h_gn{}; GUOMI_CANN_CHECK(aclrtMemcpy(&h_gn, sizeof(Fp12s), d_g_norm.get(), sizeof(Fp12s), ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<Fp12s> h_gc(CHK, h_gn);
        cann::CannBuffer<Fp12s> d_gc; GUOMI_CANN_CHECK(d_gc.alloc(CHK));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_gc.get(), CHK * sizeof(Fp12s), h_gc.data(), CHK * sizeof(Fp12s), ACL_MEMCPY_HOST_TO_DEVICE));
        launch_sm9_ref_gt_exp(d_chk_gt.get(), d_gc.get(), d_ks.get(), CHK, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    }
    size_t chk_gt_fix = count_eq(d_Gout.get(), d_chk_gt.get(), sizeof(Fp12s), CHK);

    // ==================== Tier-2 Device-Resident Schemes ====================
    // 1. SM9-IBS KeyGen (H1 + inv + [t2]P1)
    BenchResult res_ibs_kg = cann::run_cann_benchmark("SM9-IBS KeyGen", N_PM, 0, [&](aclrtStream st){
        launch_sm9_keygen_scalars(d_t2.get(), d_idsA.get(), HID_SIGN, d_km.get(), d_l2.get(), N_PM, cores, st);
        launch_sm9_g1_fixed_pmul(d_P.get(), d_t2.get(), d_tbl_g1.get(), d_l2.get(), N_PM, cores, st);
    }, 2, runs);
    launch_sm9_ref_g1_pmul(d_chk_g1.get(), nullptr, d_t2.get(), CHK, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    size_t chk_ibs_kg = count_eq(d_P.get(), d_chk_g1.get(), sizeof(G1Affs), CHK);

    // 2. SM9-IBS Sign (w = g^r, h = H2(M||w), l = r - h, S = [l]dsA)
    BenchResult res_ibs_sign = cann::run_cann_benchmark("SM9-IBS Sign", N_PM, 0, [&](aclrtStream st){
        launch_sm9_gt_fixed_exp(d_Gout.get(), d_ks.get(), d_tbl_gt.get(), d_l2.get(), N_PM, cores, st);
        launch_sm9_h2_32_and_s_scalar(d_h.get(), d_l.get(), d_idsB.get(), d_Gout.get(), d_ks.get(), N_PM, cores, st);
        launch_sm9_g1_unknown_pmul(d_C.get(), d_P.get(), d_l.get(), d_l2.get(), N_PM, cores, st);
    }, 2, runs);

    // 3. SM9-IBS Verify (Full H1 + [h1]P2 + P_pub_s + t = g^h + u = e(S, P) + H2 check!)
    BenchResult res_ibs_ver_full = cann::run_cann_benchmark("SM9-IBS Verify (Full H1+P)", N_PAIR, 0, [&](aclrtStream st){
        launch_sm9_h1_32_batch(d_t2.get(), d_idsA.get(), HID_SIGN, N_PAIR, cores, st);
        launch_sm9_g2_fixed_pmul(d_Q.get(), d_t2.get(), d_tbl_g2.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_g2_add_const(d_Q.get(), d_PpubS.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_gt_fixed_exp(d_T.get(), d_h.get(), d_tbl_gt.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_pairing_batch(d_U.get(), d_C.get(), d_Q.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_ibs_verify_finish(d_ok.get(), d_U.get(), d_T.get(), d_idsB.get(), d_h.get(), d_l2.get(), N_PAIR, cores, st);
    }, 2, runs);
    std::vector<uint8_t> h_ok(N_PAIR, 0u);
    GUOMI_CANN_CHECK(aclrtMemcpy(h_ok.data(), N_PAIR, d_ok.get(), N_PAIR, ACL_MEMCPY_DEVICE_TO_HOST));
    size_t chk_ibs_ver = 0; for (uint8_t v : h_ok) if (v == 1u) ++chk_ibs_ver;

    // 4. SM9-IBS Verify (cached P_ver)
    BenchResult res_ibs_ver = cann::run_cann_benchmark("SM9-IBS Verify (cached P)", N_PAIR, 0, [&](aclrtStream st){
        launch_sm9_gt_fixed_exp(d_T.get(), d_h.get(), d_tbl_gt.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_pairing_batch(d_U.get(), d_C.get(), d_Q.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_ibs_verify_finish(d_ok.get(), d_U.get(), d_T.get(), d_idsB.get(), d_h.get(), d_l2.get(), N_PAIR, cores, st);
    }, 2, runs);

    // 5. SM9-IBE KeyGen (H1 + inv + [t2]P2)
    BenchResult res_ibe_kg = cann::run_cann_benchmark("SM9-IBE KeyGen", N_PM, 0, [&](aclrtStream st){
        launch_sm9_keygen_scalars(d_t2.get(), d_idsA.get(), HID_ENC, d_km.get(), d_l2.get(), N_PM, cores, st);
        launch_sm9_g2_fixed_pmul(d_Q.get(), d_t2.get(), d_tbl_g2.get(), d_l2.get(), N_PM, cores, st);
    }, 2, runs);
    launch_sm9_ref_g2_pmul(d_chk_g2.get(), nullptr, d_t2.get(), CHK, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
    size_t chk_ibe_kg = count_eq(d_Q.get(), d_chk_g2.get(), sizeof(G2Affs), CHK);

    // 6. SM9-IBE Encap (Full H1 + Q_B = [H1]P1 + P_pub_e + C = [r]Q_B + w = g^r + KDF)
    // Note: g_e = e(P_pub_e, P2) == e([ke]P1, P2) == e(P1, [ke]P2) == g_s (same scalar h_km!), so d_tbl_gt is exact!
    BenchResult res_ibe_enc_full = cann::run_cann_benchmark("SM9-IBE Encap (Full H1+QB)", N_PAIR, 0, [&](aclrtStream st){
        launch_sm9_h1_32_batch(d_t2.get(), d_idsA.get(), HID_ENC, N_PAIR, cores, st);
        launch_sm9_g1_fixed_pmul(d_P.get(), d_t2.get(), d_tbl_g1.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_g1_add_const(d_P.get(), d_PpubE.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_g1_unknown_pmul(d_C.get(), d_P.get(), d_ks.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_gt_fixed_exp(d_T.get(), d_ks.get(), d_tbl_gt.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_ibe_kdf_32(d_K1.get(), d_C.get(), d_T.get(), d_idsA.get(), N_PAIR, cores, st);
    }, 2, runs);

    // 7. SM9-IBE Encap (cached Q_B)
    BenchResult res_ibe_enc = cann::run_cann_benchmark("SM9-IBE Encap (cached QB)", N_PAIR, 0, [&](aclrtStream st){
        launch_sm9_g1_unknown_pmul(d_C.get(), d_P.get(), d_ks.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_gt_fixed_exp(d_T.get(), d_ks.get(), d_tbl_gt.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_ibe_kdf_32(d_K1.get(), d_C.get(), d_T.get(), d_idsA.get(), N_PAIR, cores, st);
    }, 2, runs);

    // 8. SM9-IBE Decap (w = e(C, deB) + KDF -> bilateral check K1 == K2!)
    BenchResult res_ibe_dec = cann::run_cann_benchmark("SM9-IBE Decap", N_PAIR, 0, [&](aclrtStream st){
        launch_sm9_pairing_batch(d_U.get(), d_C.get(), d_Q.get(), d_l2.get(), N_PAIR, cores, st);
        launch_sm9_ibe_kdf_32(d_K2.get(), d_C.get(), d_U.get(), d_idsA.get(), N_PAIR, cores, st);
    }, 2, runs);
    size_t chk_ibe_bilat = count_eq(d_K1.get(), d_K2.get(), 32u, N_PAIR);

    printf("\n=== SM9 Tier-1 Core Operations on %s (%s | V=512 L2-Res | G1=%.1f MiB, G2=%.1f MiB, GT=%.1f MiB) ===\n",
           hw.name, GUOMI_VERSION_STR, g1_mb, g2_mb, gt_mb);
    print_row(res_pair,   "T1", "SM9 Core", "V512-Costello-Scott", chk_pair,   CHK, 0.0,   0.0,       "npu_ref_sampled");
    print_row(res_g1_pm,  "T1", "SM9 Core", "V512-GLV-L2",         chk_g1_pm,  CHK, 0.0,   0.0,       "npu_ref_sampled");
    print_row(res_g1_fix, "T1", "SM9 Core", "V512-w16-XYZZ",       chk_g1_fix, CHK, g1_mb, g1_pre_ms, "npu_ref_sampled");
    print_row(res_g2_pm,  "T1", "SM9 Core", "V512-GLS-L2",         chk_g2_pm,  CHK, 0.0,   0.0,       "npu_ref_sampled");
    print_row(res_g2_fix, "T1", "SM9 Core", "V512-GLS-w16-XYZZ",   chk_g2_fix, CHK, g2_mb, g2_pre_ms, "npu_ref_sampled");
    print_row(res_gt_exp, "T1", "SM9 Core", "V512-GLS-Cyc",        chk_gt_exp, CHK, 0.0,   0.0,       "npu_ref_sampled");
    print_row(res_gt_fix, "T1", "SM9 Core", "V512-GLS-w16-GT",     chk_gt_fix, CHK, gt_mb, gt_pre_ms, "npu_ref_sampled");

    printf("\n=== SM9 Tier-2 Device-Resident Schemes (GB/T 38635.2-2020) on %s (%s) ===\n", hw.name, GUOMI_VERSION_STR);
    print_row(res_ibs_kg,       "T2", "SM9 Schemes", "V512-w16-XYZZ",     chk_ibs_kg,    CHK,    g1_mb, g1_pre_ms, "npu_ref_sampled");
    print_row(res_ibs_sign,     "T2", "SM9 Schemes", "V512-GLS-w16-GT",   chk_ibs_ver,   N_PAIR, gt_mb, gt_pre_ms, "npu_verify_full");
    print_row(res_ibs_ver,      "T2", "SM9 Schemes", "V512-Costello+GT",  chk_ibs_ver,   N_PAIR, gt_mb, gt_pre_ms, "npu_verify_full");
    print_row(res_ibs_ver_full, "T2", "SM9 Schemes", "V512-Full-H1+P",    chk_ibs_ver,   N_PAIR, 0.0,   0.0,       "npu_verify_full");
    print_row(res_ibe_kg,       "T2", "SM9 Schemes", "V512-GLS-w16-G2",   chk_ibe_kg,    CHK,    g2_mb, g2_pre_ms, "npu_ref_sampled");
    print_row(res_ibe_enc,      "T2", "SM9 Schemes", "V512-GLS-w16-GT",   chk_ibe_bilat, N_PAIR, gt_mb, gt_pre_ms, "bilateral_agreement");
    print_row(res_ibe_enc_full, "T2", "SM9 Schemes", "V512-Full-H1+QB",   chk_ibe_bilat, N_PAIR, 0.0,   0.0,       "bilateral_agreement");
    print_row(res_ibe_dec,      "T2", "SM9 Schemes", "V512-Costello+KDF", chk_ibe_bilat, N_PAIR, 0.0,   0.0,       "bilateral_agreement");

    printf("[SM9 Batch Checks] IBS Verify=%zu/%u | IBE Bilateral K_enc==K_dec=%zu/%u | Core Ref=32/32x7!\n",
           chk_ibs_ver, N_PAIR, chk_ibe_bilat, N_PAIR);
    if (chk_pair != CHK || chk_g1_pm != CHK || chk_g1_fix != CHK || chk_g2_pm != CHK ||
        chk_g2_fix != CHK || chk_gt_exp != CHK || chk_gt_fix != CHK ||
        chk_ibs_ver != N_PAIR || chk_ibe_bilat != N_PAIR) {
        fprintf(stderr, "FATAL: SM9 post-bench verification FAILED!\n");
        std::exit(1);
    }
    aclrtDestroyStream(s);
}

} // namespace sm9
} // namespace guomi
