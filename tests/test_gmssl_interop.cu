// Cross-Library Interoperability Verification Suite: guomi-gpu (CUDA) <-> GmSSL 3.x (CPU)
// Covers ALL acceptance criteria across GB/T 38635.2 (SM9), GB/T 32905 (SM3),
// GB/T 32918.2 (SM2), and GB/T 32907 / GB/T 17964 (SM4).

#include "guomi_gpu/guomi_all.h"
#include <gmssl/sm2.h>
#include <gmssl/sm3.h>
#include <gmssl/sm4.h>
#include <gmssl/sm9.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* label) {
    printf("  [%-4s] %s\n", ok ? "PASS" : "FAIL", label);
    if (ok) ++g_pass; else ++g_fail;
}

// ============================================================================
// 1. SM9 Cross-Library Interoperability (GB/T 38635.2)
// ============================================================================
static void test_sm9_interop() {
    printf("\n=== [1] SM9 <-> GmSSL 3.x Cross-Library Interop (GB/T 38635.2) ===\n");

    const uint8_t ks_bytes[32] = {
        0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
        0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4
    };
    const uint8_t ke_bytes[32] = {
        0x00,0x01,0xED,0xEE,0x37,0x78,0xF4,0x41,0xF8,0xDE,0xA3,0xD9,0xFA,0x0A,0xCC,0x4E,
        0x07,0xEE,0x36,0xC9,0x3F,0x9A,0x08,0x61,0x8A,0xF4,0xAD,0x85,0xCE,0xDE,0x1C,0x22
    };

    // Build identical master keys in GmSSL and guomi-gpu
    SM9_SIGN_MASTER_KEY gm_sign_msk{};
    sm9_z256_from_bytes(gm_sign_msk.ks, ks_bytes);
    sm9_z256_twist_point_mul_generator(&gm_sign_msk.Ppubs, gm_sign_msk.ks);

    SM9_ENC_MASTER_KEY gm_enc_msk{};
    sm9_z256_from_bytes(gm_enc_msk.ke, ke_bytes);
    sm9_z256_point_mul_generator(&gm_enc_msk.Ppube, gm_enc_msk.ke);

    uint8_t gpu_ppubs[129], gm_ppubs[129], gpu_ppube[65], gm_ppube[65];
    bool ok_mpk_s = guomi::sm9::sm9_ibs_master_pubkey_cuda(ks_bytes, gpu_ppubs);
    sm9_z256_twist_point_to_uncompressed_octets(&gm_sign_msk.Ppubs, gm_ppubs);
    check(ok_mpk_s && memcmp(gpu_ppubs, gm_ppubs, 129) == 0, "SM9 Master PubKey P_pub_s (129B G2) == GmSSL");

    bool ok_mpk_e = guomi::sm9::sm9_ibe_master_pubkey_cuda(ke_bytes, gpu_ppube);
    sm9_z256_point_to_uncompressed_octets(&gm_enc_msk.Ppube, gm_ppube);
    check(ok_mpk_e && memcmp(gpu_ppube, gm_ppube, 65) == 0, "SM9 Master PubKey P_pub_e (65B G1) == GmSSL");

    // 1.1 H1 + User Private Key Extraction across short, 32B, and 100B IDs for hid = 0x01, 0x02, 0x03
    const std::string id_short = "Alice";
    const std::string id_32    = "0123456789ABCDEF0123456789abcdef"; // exact 32 bytes
    const std::string id_long  = "guomi-gpu-long-identity-string-exceeding-one-sm3-block-64-bytes-0123456789abcdef-end-of-100B-id-xxxx";
    std::vector<std::string> ids = {id_short, id_32, id_long};

    std::vector<uint8_t> id_cat;
    std::vector<size_t> id_offs(3), id_lens(3);
    for (size_t i = 0; i < 3; ++i) {
        id_offs[i] = id_cat.size();
        id_lens[i] = ids[i].size();
        id_cat.insert(id_cat.end(), ids[i].begin(), ids[i].end());
    }

    bool ok_h1 = true;
    for (uint8_t hid : {guomi::sm9::HID_SIGN, guomi::sm9::HID_EXCH, guomi::sm9::HID_ENC}) {
        uint8_t gpu_h1[3 * 32] = {0};
        ok_h1 &= guomi::sm9::sm9_h1_batch_cuda(id_cat.data(), id_offs.data(), id_lens.data(), hid, gpu_h1, 3);
        for (size_t i = 0; i < 3; ++i) {
            sm9_z256_t gm_h1; uint8_t gm_buf[32];
            sm9_z256_hash1(gm_h1, ids[i].c_str(), ids[i].size(), hid);
            sm9_z256_to_bytes(gm_h1, gm_buf);
            if (memcmp(gpu_h1 + i * 32, gm_buf, 32) != 0) ok_h1 = false;
        }
    }
    check(ok_h1, "§1.1 SM9 H1 (short / 32B / 100B IDs x hid={0x01,0x02,0x03}) == GmSSL");

    uint8_t gpu_dsa[3 * 65], gpu_de_enc[3 * 129], gpu_de_exch[3 * 129];
    bool ok_kg = true;
    ok_kg &= guomi::sm9::sm9_ibs_keygen_batch_cuda(ks_bytes, id_cat.data(), id_offs.data(), id_lens.data(), gpu_dsa, 3);
    ok_kg &= guomi::sm9::sm9_ibe_keygen_batch_cuda(ke_bytes, id_cat.data(), id_offs.data(), id_lens.data(), gpu_de_enc, 3);
    ok_kg &= guomi::sm9::sm9_ka_keygen_batch_cuda(ke_bytes, id_cat.data(), id_offs.data(), id_lens.data(), gpu_de_exch, 3);
    for (size_t i = 0; i < 3; ++i) {
        SM9_SIGN_KEY sk{}; uint8_t gm_ds[65];
        sm9_sign_master_key_extract_key(&gm_sign_msk, ids[i].c_str(), ids[i].size(), &sk);
        sm9_z256_point_to_uncompressed_octets(&sk.ds, gm_ds);
        if (memcmp(gpu_dsa + i * 65, gm_ds, 65) != 0) ok_kg = false;

        SM9_ENC_KEY ek{}; uint8_t gm_de[129];
        sm9_enc_master_key_extract_key(&gm_enc_msk, ids[i].c_str(), ids[i].size(), &ek);
        sm9_z256_twist_point_to_uncompressed_octets(&ek.de, gm_de);
        if (memcmp(gpu_de_enc + i * 129, gm_de, 129) != 0) ok_kg = false;

        SM9_EXCH_KEY xk{}; uint8_t gm_xk[129];
        sm9_exch_master_key_extract_key(&gm_enc_msk, ids[i].c_str(), ids[i].size(), &xk);
        sm9_z256_twist_point_to_uncompressed_octets(&xk.de, gm_xk);
        if (memcmp(gpu_de_exch + i * 129, gm_xk, 129) != 0) ok_kg = false;
    }
    check(ok_kg, "§1.1 SM9 User Private Keys dsA(65B), de_enc(129B), de_exch(129B) == GmSSL");

    // 1.2 SM9-IBS Bidirectional Cross-Sign & Cross-Verify (31, 32, 33, 1024 bytes + tamper rejection)
    const size_t msg_lens[4] = {31, 32, 33, 1024};
    std::vector<uint8_t> msg_cat;
    std::vector<size_t> m_offs(4), m_lens(4);
    for (int i = 0; i < 4; ++i) {
        m_offs[i] = msg_cat.size();
        m_lens[i] = msg_lens[i];
        for (size_t j = 0; j < msg_lens[i]; ++j) msg_cat.push_back((uint8_t)((i * 53 + j * 17 + 3) & 0xFF));
    }
    // Use id_short ("Alice") for all 4 messages
    uint8_t dsa4[4 * 65];
    for (int i = 0; i < 4; ++i) memcpy(dsa4 + i * 65, gpu_dsa, 65);
    size_t alice_offs[4] = {0, 0, 0, 0}, alice_lens[4] = {id_short.size(), id_short.size(), id_short.size(), id_short.size()};

    // (a) guomi-gpu signs -> GmSSL verifies
    uint8_t gpu_h[4 * 32], gpu_s[4 * 65];
    bool ok_g2c = guomi::sm9::sm9_ibs_sign_batch_cuda(gpu_ppubs, dsa4, msg_cat.data(), m_offs.data(), m_lens.data(), gpu_h, gpu_s, 4);
    for (int i = 0; i < 4 && ok_g2c; ++i) {
        SM9_SIGNATURE sig{};
        sm9_z256_from_bytes(sig.h, gpu_h + i * 32);
        if (sm9_z256_point_from_uncompressed_octets(&sig.S, gpu_s + i * 65) != 1) { ok_g2c = false; break; }
        SM3_CTX sm3_ctx;
        sm3_init(&sm3_ctx);
        uint8_t prefix = SM9_HASH2_PREFIX;
        sm3_update(&sm3_ctx, &prefix, 1);
        sm3_update(&sm3_ctx, msg_cat.data() + m_offs[i], m_lens[i]);
        if (sm9_do_verify(&gm_sign_msk, id_short.c_str(), id_short.size(), &sm3_ctx, &sig) != 1) ok_g2c = false;
    }
    check(ok_g2c, "§1.2 SM9-IBS guomi-gpu Sign -> GmSSL Verify (31, 32, 33, 1024B)");

    // (b) GmSSL signs -> guomi-gpu verifies + tamper rejection (msg / ID / sig)
    SM9_SIGN_KEY gm_alice_sk{};
    sm9_sign_master_key_extract_key(&gm_sign_msk, id_short.c_str(), id_short.size(), &gm_alice_sk);
    uint8_t gm_h[4 * 32], gm_s[4 * 65], valid4[4] = {0};
    bool ok_c2g = true;
    for (int i = 0; i < 4; ++i) {
        SM3_CTX sm3_ctx; SM9_SIGNATURE sig{};
        sm3_init(&sm3_ctx);
        uint8_t prefix = SM9_HASH2_PREFIX;
        sm3_update(&sm3_ctx, &prefix, 1);
        sm3_update(&sm3_ctx, msg_cat.data() + m_offs[i], m_lens[i]);
        if (sm9_do_sign(&gm_alice_sk, &sm3_ctx, &sig) != 1) ok_c2g = false;
        sm9_z256_to_bytes(sig.h, gm_h + i * 32);
        sm9_z256_point_to_uncompressed_octets(&sig.S, gm_s + i * 65);
    }
    ok_c2g &= guomi::sm9::sm9_ibs_verify_batch_cuda(
        gpu_ppubs, reinterpret_cast<const uint8_t*>(id_short.data()), alice_offs, alice_lens,
        msg_cat.data(), m_offs.data(), m_lens.data(), gm_h, gm_s, valid4, 4);
    for (int i = 0; i < 4; ++i) if (!valid4[i]) ok_c2g = false;
    check(ok_c2g, "§1.2 SM9-IBS GmSSL Sign -> guomi-gpu Verify (31, 32, 33, 1024B)");

    // Tamper checks (msg flipped, ID changed, sig h flipped, sig S flipped) -> MUST reject & keep untampered valid!
    bool ok_tamper = true;
    {
        std::vector<uint8_t> bad_msg = msg_cat; bad_msg[m_offs[3] + 500] ^= 0x01;
        uint8_t v_bad[4] = {0,0,0,1};
        ok_tamper &= guomi::sm9::sm9_ibs_verify_batch_cuda(gpu_ppubs, reinterpret_cast<const uint8_t*>(id_short.data()),
            alice_offs, alice_lens, bad_msg.data(), m_offs.data(), m_lens.data(), gm_h, gm_s, v_bad, 4);
        if (v_bad[0] != 1 || v_bad[1] != 1 || v_bad[2] != 1 || v_bad[3] != 0) ok_tamper = false;

        const char* wrong_id = "Malice"; size_t wo = 0, wl = 6; uint8_t v1 = 1;
        ok_tamper &= guomi::sm9::sm9_ibs_verify_batch_cuda(gpu_ppubs, reinterpret_cast<const uint8_t*>(wrong_id),
            &wo, &wl, msg_cat.data(), &m_offs[0], &m_lens[0], gm_h, gm_s, &v1, 1);
        if (v1 != 0) ok_tamper = false;

        uint8_t bad_h[32]; memcpy(bad_h, gm_h, 32); bad_h[15] ^= 0x80; v1 = 1;
        ok_tamper &= guomi::sm9::sm9_ibs_verify_batch_cuda(gpu_ppubs, reinterpret_cast<const uint8_t*>(id_short.data()),
            &alice_offs[0], &alice_lens[0], msg_cat.data(), &m_offs[0], &m_lens[0], bad_h, gm_s, &v1, 1);
        if (v1 != 0) ok_tamper = false;

        uint8_t bad_s[65]; memcpy(bad_s, gm_s, 65); bad_s[64] ^= 0x01; v1 = 1;
        ok_tamper &= guomi::sm9::sm9_ibs_verify_batch_cuda(gpu_ppubs, reinterpret_cast<const uint8_t*>(id_short.data()),
            &alice_offs[0], &alice_lens[0], msg_cat.data(), &m_offs[0], &m_lens[0], gm_h, bad_s, &v1, 1);
        if (v1 != 0) ok_tamper = false;
    }
    check(ok_tamper, "§1.2 SM9-IBS Tamper Rejection (modified msg / ID / sig h / sig S + untampered valid)");

    // 1.3 SM9-IBE KEM Bidirectional Cross-Encap & Cross-Decap for klen = 16, 32, 48 bytes
    bool ok_kem_g2c = true, ok_kem_c2g = true;
    SM9_ENC_KEY gm_bob_ek{};
    const std::string bob_id = "Bob@example.com";
    sm9_enc_master_key_extract_key(&gm_enc_msk, bob_id.c_str(), bob_id.size(), &gm_bob_ek);
    uint8_t gpu_bob_de[129]; size_t bob_off = 0, bob_len = bob_id.size();
    ok_kem_c2g &= guomi::sm9::sm9_ibe_keygen_batch_cuda(ke_bytes, reinterpret_cast<const uint8_t*>(bob_id.data()), &bob_off, &bob_len, gpu_bob_de, 1);

    for (size_t klen : {16ULL, 32ULL, 48ULL}) {
        // guomi-gpu Encap -> GmSSL Decap
        uint8_t C65[65]; std::vector<uint8_t> K_gpu(klen), K_gm(klen);
        ok_kem_g2c &= guomi::sm9::sm9_ibe_kem_encap_batch_cuda(
            gpu_ppube, reinterpret_cast<const uint8_t*>(bob_id.data()), &bob_off, &bob_len, klen, C65, K_gpu.data(), 1);
        SM9_Z256_POINT gm_C{};
        if (sm9_z256_point_from_uncompressed_octets(&gm_C, C65) != 1 ||
            sm9_kem_decrypt(&gm_bob_ek, bob_id.c_str(), bob_id.size(), &gm_C, klen, K_gm.data()) != 1 ||
            memcmp(K_gpu.data(), K_gm.data(), klen) != 0) ok_kem_g2c = false;

        // GmSSL Encap -> guomi-gpu Decap
        SM9_Z256_POINT gm_C2{}; uint8_t C2_65[65];
        if (sm9_kem_encrypt(&gm_enc_msk, bob_id.c_str(), bob_id.size(), klen, K_gm.data(), &gm_C2) != 1 ||
            sm9_z256_point_to_uncompressed_octets(&gm_C2, C2_65) != 1 ||
            !guomi::sm9::sm9_ibe_kem_decap_batch_cuda(
                gpu_bob_de, reinterpret_cast<const uint8_t*>(bob_id.data()), &bob_off, &bob_len, C2_65, klen, K_gpu.data(), 1) ||
            memcmp(K_gpu.data(), K_gm.data(), klen) != 0) ok_kem_c2g = false;
    }
    check(ok_kem_g2c, "§1.3 SM9-IBE KEM guomi-gpu Encap -> GmSSL Decap (klen=16, 32, 48B)");
    check(ok_kem_c2g, "§1.3 SM9-IBE KEM GmSSL Encap -> guomi-gpu Decap (klen=16, 32, 48B)");

    // 1.4 SM9-KA Bidirectional Key Exchange (guomi-gpu Initiator vs GmSSL Responder & swapped) for klen = 16, 32, 48B
    bool ok_ka_a = true, ok_ka_b = true;
    const std::string ka_idA = "AliceKA", ka_idB = "BobKA_responder_id";
    size_t off0 = 0, lenA = ka_idA.size(), lenB = ka_idB.size();
    uint8_t gpu_deA[129], gpu_deB[129];
    bool ok_ka_setup = guomi::sm9::sm9_ka_keygen_batch_cuda(ke_bytes, reinterpret_cast<const uint8_t*>(ka_idA.data()), &off0, &lenA, gpu_deA, 1)
                    && guomi::sm9::sm9_ka_keygen_batch_cuda(ke_bytes, reinterpret_cast<const uint8_t*>(ka_idB.data()), &off0, &lenB, gpu_deB, 1);

    SM9_EXCH_KEY gm_exch_A{}, gm_exch_B{};
    sm9_exch_master_key_extract_key(&gm_enc_msk, ka_idA.c_str(), ka_idA.size(), &gm_exch_A);
    sm9_exch_master_key_extract_key(&gm_enc_msk, ka_idB.c_str(), ka_idB.size(), &gm_exch_B);

    const uint8_t rA_b[32] = {0x00,0x00,0x58,0x79,0xDD,0x1D,0x51,0xE1,0x75,0x94,0x6F,0x23,0xB1,0xB4,0x1E,0x93,
                              0xBA,0x31,0xC5,0x84,0xAE,0x59,0xA4,0x26,0xEC,0x10,0x46,0xA4,0xD0,0x3B,0x06,0xC8};
    const uint8_t rB_b[32] = {0x00,0x01,0x8B,0x98,0xC4,0x4B,0xEF,0x9F,0x85,0x37,0xFB,0x7D,0x07,0x1B,0x2C,0x92,
                              0x8B,0x3B,0xC6,0x5B,0xD3,0xD6,0x9E,0x1E,0xEE,0x21,0x35,0x64,0x90,0x56,0x34,0xFE};
    uint8_t RA65[65], RB65[65];
    ok_ka_setup &= guomi::sm9::sm9_ka_msg_exchange_batch_cuda(gpu_ppube, reinterpret_cast<const uint8_t*>(ka_idB.data()), &off0, &lenB, rA_b, RA65, 1)
                && guomi::sm9::sm9_ka_msg_exchange_batch_cuda(gpu_ppube, reinterpret_cast<const uint8_t*>(ka_idA.data()), &off0, &lenA, rB_b, RB65, 1);
    ok_ka_a &= ok_ka_setup;
    ok_ka_b &= ok_ka_setup;
    SM9_Z256_POINT gm_RA{}, gm_RB{};
    sm9_z256_point_from_uncompressed_octets(&gm_RA, RA65);
    sm9_z256_point_from_uncompressed_octets(&gm_RB, RB65);
    sm9_z256_t gm_rA, gm_rB;
    sm9_z256_from_bytes(gm_rA, rA_b);
    sm9_z256_from_bytes(gm_rB, rB_b);

    for (size_t klen : {16ULL, 32ULL, 48ULL}) {
        std::vector<uint8_t> sk_gpu(klen), sk_gm(klen);
        // Case A: guomi-gpu = Initiator (A), GmSSL = Responder (B)
        ok_ka_a &= guomi::sm9::sm9_ka_session_key_batch_cuda(
            true, gpu_ppube, gpu_deA, rA_b, RA65, RB65,
            reinterpret_cast<const uint8_t*>(ka_idA.data()), &off0, &lenA,
            reinterpret_cast<const uint8_t*>(ka_idB.data()), &off0, &lenB, klen, sk_gpu.data(), 1);
        if (sm9_key_exchange(0, &gm_enc_msk, &gm_exch_B, ka_idB.c_str(), ka_idB.size(),
                             ka_idA.c_str(), ka_idA.size(), gm_rB, &gm_RB, &gm_RA, klen, sk_gm.data()) != 1 ||
            memcmp(sk_gpu.data(), sk_gm.data(), klen) != 0) ok_ka_a = false;

        // Case B: GmSSL = Initiator (A), guomi-gpu = Responder (B)
        ok_ka_b &= guomi::sm9::sm9_ka_session_key_batch_cuda(
            false, gpu_ppube, gpu_deB, rB_b, RB65, RA65,
            reinterpret_cast<const uint8_t*>(ka_idB.data()), &off0, &lenB,
            reinterpret_cast<const uint8_t*>(ka_idA.data()), &off0, &lenA, klen, sk_gpu.data(), 1);
        if (sm9_key_exchange(1, &gm_enc_msk, &gm_exch_A, ka_idA.c_str(), ka_idA.size(),
                             ka_idB.c_str(), ka_idB.size(), gm_rA, &gm_RA, &gm_RB, klen, sk_gm.data()) != 1 ||
            memcmp(sk_gpu.data(), sk_gm.data(), klen) != 0) ok_ka_b = false;
    }
    check(ok_ka_a, "§1.4 SM9-KA guomi-gpu Initiator <-> GmSSL Responder (klen=16, 32, 48B)");
    check(ok_ka_b, "§1.4 SM9-KA GmSSL Initiator <-> guomi-gpu Responder (klen=16, 32, 48B)");
}

// ============================================================================
// 2. SM3 Cross-Library Interoperability (GB/T 32905)
// ============================================================================
static void test_sm3_interop() {
    printf("\n=== [2] SM3 <-> GmSSL 3.x Cross-Library Interop (GB/T 32905) ===\n");
    const size_t lens[] = {0, 1, 55, 56, 63, 64, 65, 1024, 8192};
    const size_t n = sizeof(lens) / sizeof(lens[0]);
    std::vector<uint8_t> buf;
    std::vector<size_t> offs(n);
    for (size_t i = 0; i < n; ++i) {
        offs[i] = buf.size();
        for (size_t j = 0; j < lens[i]; ++j) buf.push_back((uint8_t)((i * 71 + j * 19 + 5) & 0xFF));
    }
    std::vector<uint8_t> gpu_dig(n * 32, 0);
    bool ok = guomi::sm3::hash_messages_batch_cuda(buf.data(), offs.data(), lens, gpu_dig.data(), n);
    for (size_t i = 0; i < n && ok; ++i) {
        SM3_CTX ctx; uint8_t gm_dig[32];
        sm3_init(&ctx);
        if (lens[i] > 0) sm3_update(&ctx, buf.data() + offs[i], lens[i]);
        sm3_finish(&ctx, gm_dig);
        if (memcmp(gpu_dig.data() + i * 32, gm_dig, 32) != 0) ok = false;
    }
    check(ok, "§2.1 SM3 Batched Full-Msg (0,1,55,56,63,64,65,1024,8192B mixed) == GmSSL");

    // 2.2 SM3-HMAC Shared-Key Batch across key sizes {0, 32, 64, 131} x mixed message lengths
    {
        const size_t klens[] = {0, 32, 64, 131};
        bool ok_hmac_sk = true;
        for (size_t kl : klens) {
            std::vector<uint8_t> key(kl);
            for (size_t i = 0; i < kl; ++i) key[i] = (uint8_t)((i * 29 + kl * 7 + 11) & 0xFF);
            std::vector<uint8_t> gpu_mac(n * 32, 0);
            ok_hmac_sk &= guomi::sm3::hmac_messages_batch_cuda(
                key.data(), kl, buf.data(), offs.data(), lens, gpu_mac.data(), n);
            for (size_t i = 0; i < n && ok_hmac_sk; ++i) {
                SM3_HMAC_CTX hctx;
                uint8_t gm_mac[32];
                sm3_hmac_init(&hctx, key.data(), kl);
                if (lens[i] > 0) sm3_hmac_update(&hctx, buf.data() + offs[i], lens[i]);
                sm3_hmac_finish(&hctx, gm_mac);
                if (memcmp(gpu_mac.data() + i * 32, gm_mac, 32) != 0) ok_hmac_sk = false;
            }
        }
        check(ok_hmac_sk, "§2.2 SM3-HMAC Shared-Key (key=0,32,64,131B x mixed 0..8192B) == GmSSL");
    }

    // 2.3 SM3-HMAC Multi-Key Batch (N=37 distinct keys 0..131B x variable msgs)
    {
        const size_t N = 37;
        std::vector<uint8_t> key_cat, msg_cat;
        std::vector<size_t> koffs(N), klens(N), moffs(N), mlens(N);
        for (size_t i = 0; i < N; ++i) {
            size_t kl = (i == 0) ? 0 : (i == 1 ? 64 : (i == 2 ? 65 : (i == 3 ? 131 : ((i * 19) % 100 + 1))));
            koffs[i] = key_cat.size();
            klens[i] = kl;
            for (size_t j = 0; j < kl; ++j) key_cat.push_back((uint8_t)((i * 37 + j * 13 + 9) & 0xFF));
            size_t ml = (i == 0) ? 0 : ((i * 59) % 256 + 1);
            moffs[i] = msg_cat.size();
            mlens[i] = ml;
            for (size_t j = 0; j < ml; ++j) msg_cat.push_back((uint8_t)((i * 23 + j * 41 + 3) & 0xFF));
        }
        std::vector<uint8_t> gpu_mac(N * 32, 0);
        bool ok_hmac_mk = guomi::sm3::hmac_multi_key_batch_cuda(
            key_cat.data(), koffs.data(), klens.data(),
            msg_cat.data(), moffs.data(), mlens.data(), gpu_mac.data(), N);
        for (size_t i = 0; i < N && ok_hmac_mk; ++i) {
            SM3_HMAC_CTX hctx;
            uint8_t gm_mac[32];
            sm3_hmac_init(&hctx, key_cat.data() + koffs[i], klens[i]);
            if (mlens[i] > 0) sm3_hmac_update(&hctx, msg_cat.data() + moffs[i], mlens[i]);
            sm3_hmac_finish(&hctx, gm_mac);
            if (memcmp(gpu_mac.data() + i * 32, gm_mac, 32) != 0) ok_hmac_mk = false;
        }
        check(ok_hmac_mk, "§2.3 SM3-HMAC Multi-Key Batch (N=37 independent keys 0..131B) == GmSSL");
    }
}

// ============================================================================
// 3. SM2 Cross-Library Interoperability (GB/T 32918.2)
// ============================================================================
static void test_sm2_interop() {
    printf("\n=== [3] SM2 <-> GmSSL 3.x Cross-Library Interop (GB/T 32918.2) ===\n");
    // Non-multiple batch size N = 37, distinct keys, distinct IDs, distinct message lengths!
    const size_t N = 37;
    std::vector<uint8_t> priv(N * 32), pub(N * 64), sig_gpu(N * 64), sig_gm(N * 64), valid(N);
    std::vector<uint8_t> id_cat, msg_cat;
    std::vector<size_t> ioff(N), ilen(N), moff(N), mlen(N);
    std::vector<SM2_KEY> gm_keys(N);

    uint64_t s64 = 0x534D32494E544552ULL;
    auto next64 = [&]() -> uint64_t {
        uint64_t z = (s64 += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < N; ++i) {
        // Full-range SplitMix64 private keys in [1, n - 2] (top byte < 0xFE guarantees < n - 1)
        for (int w = 0; w < 4; ++w) {
            uint64_t v = next64();
            memcpy(priv.data() + i * 32 + w * 8, &v, 8);
        }
        priv[i * 32] %= 0xFDu;
        priv[i * 32 + 31] |= 1u;
        sm2_z256_t d; sm2_z256_from_bytes(d, priv.data() + i * 32);
        sm2_key_set_private_key(&gm_keys[i], d);

        std::string id = (i % 2 == 0) ? std::string(guomi::sm2::DEFAULT_ID)
                                      : ("signer-" + std::to_string(i) + "@guomi-gpu");
        ioff[i] = id_cat.size(); ilen[i] = id.size();
        id_cat.insert(id_cat.end(), id.begin(), id.end());

        size_t ml = (i * 17) % 150 + 1;
        moff[i] = msg_cat.size(); mlen[i] = ml;
        for (size_t j = 0; j < ml; ++j) msg_cat.push_back((uint8_t)((i + j * 7) & 0xFF));
    }

    bool ok_pub = guomi::sm2::pubkey_from_privkey_cuda(priv.data(), pub.data(), N);
    for (size_t i = 0; i < N && ok_pub; ++i) {
        uint8_t gm_pub[64];
        sm2_z256_point_to_bytes(&gm_keys[i].public_key, gm_pub);
        if (memcmp(pub.data() + i * 64, gm_pub, 64) != 0) ok_pub = false;
    }
    check(ok_pub, "§3 SM2 Multi-Key PubKey Derivation (N=37 non-multiple) == GmSSL");

    // (a) guomi-gpu Sign (Message-Level + DER) -> GmSSL Verify
    bool ok_g2c = guomi::sm2::sign_messages_batch_cuda(
        priv.data(), pub.data(), id_cat.data(), ioff.data(), ilen.data(),
        msg_cat.data(), moff.data(), mlen.data(), sig_gpu.data(), N);
    for (size_t i = 0; i < N && ok_g2c; ++i) {
        uint8_t der[80]; size_t der_len = sizeof(der);
        if (!guomi::sm2::sig_raw_to_der_cpu(sig_gpu.data() + i * 64, der, &der_len)) { ok_g2c = false; break; }
        SM2_VERIFY_CTX vctx{};
        if (sm2_verify_init(&vctx, &gm_keys[i], reinterpret_cast<const char*>(id_cat.data() + ioff[i]), ilen[i]) != 1 ||
            sm2_verify_update(&vctx, msg_cat.data() + moff[i], mlen[i]) != 1 ||
            sm2_verify_finish(&vctx, der, der_len) != 1) ok_g2c = false;
    }
    check(ok_g2c, "§3 SM2 guomi-gpu Msg-Sign (DER) -> GmSSL Verify (N=37 multi-key/ID)");

    // (b) GmSSL Sign -> guomi-gpu Verify (DER -> raw -> GPU verify)
    bool ok_c2g = true;
    for (size_t i = 0; i < N; ++i) {
        SM2_SIGN_CTX sctx{}; uint8_t der[80]; size_t der_len = sizeof(der);
        if (sm2_sign_init(&sctx, &gm_keys[i], reinterpret_cast<const char*>(id_cat.data() + ioff[i]), ilen[i]) != 1 ||
            sm2_sign_update(&sctx, msg_cat.data() + moff[i], mlen[i]) != 1 ||
            sm2_sign_finish(&sctx, der, &der_len) != 1 ||
            !guomi::sm2::sig_der_to_raw_cpu(der, der_len, sig_gm.data() + i * 64)) ok_c2g = false;
    }
    ok_c2g &= guomi::sm2::verify_messages_batch_cuda(
        pub.data(), id_cat.data(), ioff.data(), ilen.data(),
        msg_cat.data(), moff.data(), mlen.data(), sig_gm.data(), valid.data(), N);
    for (size_t i = 0; i < N; ++i) if (!valid[i]) ok_c2g = false;
    check(ok_c2g, "§3 SM2 GmSSL Msg-Sign -> guomi-gpu Verify (N=37 multi-key/ID)");

    // Tamper checks (corrupted sig / msg / ID / pubkey) + verify all untampered entries remain valid
    bool ok_sm2_tamper = true;
    {
        std::vector<uint8_t> sig_t = sig_gm;
        sig_t[13 * 64 + 10] ^= 0x01;
        ok_sm2_tamper &= guomi::sm2::verify_messages_batch_cuda(
            pub.data(), id_cat.data(), ioff.data(), ilen.data(),
            msg_cat.data(), moff.data(), mlen.data(), sig_t.data(), valid.data(), N);
        for (size_t i = 0; i < N; ++i) {
            if (i == 13 && valid[i] != 0) ok_sm2_tamper = false;
            if (i != 13 && valid[i] != 1) ok_sm2_tamper = false;
        }
        // Corrupted message
        std::vector<uint8_t> msg_t = msg_cat; msg_t[moff[5]] ^= 0x80;
        uint8_t v1 = 1;
        ok_sm2_tamper &= guomi::sm2::verify_messages_batch_cuda(
            pub.data() + 5 * 64, id_cat.data(), &ioff[5], &ilen[5],
            msg_t.data(), &moff[5], &mlen[5], sig_gm.data() + 5 * 64, &v1, 1);
        if (v1 != 0) ok_sm2_tamper = false;
        // Corrupted ID
        std::vector<uint8_t> id_t = id_cat; id_t[ioff[7]] ^= 0x01;
        v1 = 1;
        ok_sm2_tamper &= guomi::sm2::verify_messages_batch_cuda(
            pub.data() + 7 * 64, id_t.data(), &ioff[7], &ilen[7],
            msg_cat.data(), &moff[7], &mlen[7], sig_gm.data() + 7 * 64, &v1, 1);
        if (v1 != 0) ok_sm2_tamper = false;
        // Corrupted pubkey (off-curve)
        uint8_t bad_pub[64]; memcpy(bad_pub, pub.data(), 64); bad_pub[63] ^= 0x01;
        v1 = 1;
        ok_sm2_tamper &= guomi::sm2::verify_messages_batch_cuda(
            bad_pub, id_cat.data(), &ioff[0], &ilen[0],
            msg_cat.data(), &moff[0], &mlen[0], sig_gm.data(), &v1, 1);
        if (v1 != 0) ok_sm2_tamper = false;
    }
    check(ok_sm2_tamper, "§3 SM2 Tamper Rejection (sig / msg / ID / pubkey + all 36 untampered valid)");
}

// ============================================================================
// 4. SM4 Cross-Library Interoperability (GB/T 32907 / GB/T 17964)
// ============================================================================
static void test_sm4_interop() {
    printf("\n=== [4] SM4 <-> GmSSL 3.x Cross-Library Interop (GB/T 32907 / GB/T 17964) ===\n");
    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    // Initial counter chosen near 32-bit wrap boundary (0xFFFFFFFF -> 0x00000000) to distinguish CTR128 vs CTR32!
    const uint8_t iv[16]  = {0x00,0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88,0x99,0xaa,0xbb,0xff,0xff,0xff,0xff};
    SM4_KEY gm_key{};
    sm4_set_encrypt_key(&gm_key, key);

    const size_t lens[] = {0, 1, 15, 16, 17, 31, 32, 33, 1025};
    bool ok_ctr128 = true, ok_ctr32 = true, ok_seg = true, ok_ecb = true;

    for (size_t L : lens) {
        std::vector<uint8_t> pt(L), ct_gpu(L), ct_gm(L);
        for (size_t i = 0; i < L; ++i) pt[i] = (uint8_t)((i * 31 + 13) & 0xFF);

        // CTR128 (full 128-bit big-endian carry across byte 11!)
        {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            ok_ctr128 &= guomi::sm4::sm4_ctr_crypt_cuda(st, pt.data(), ct_gpu.data(), L);
            uint8_t gm_ctr[16]; memcpy(gm_ctr, iv, 16);
            sm4_ctr_encrypt(&gm_key, gm_ctr, pt.data(), L, ct_gm.data());
            if (L > 0 && memcmp(ct_gpu.data(), ct_gm.data(), L) != 0) ok_ctr128 = false;
        }
        // CTR32 (low 32-bit wraparound mod 2^32, preserving top 96-bit nonce!)
        {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR32);
            ok_ctr32 &= guomi::sm4::sm4_ctr_crypt_cuda(st, pt.data(), ct_gpu.data(), L);
            uint8_t gm_ctr[16]; memcpy(gm_ctr, iv, 16);
            sm4_ctr32_encrypt(&gm_key, gm_ctr, pt.data(), L, ct_gm.data());
            if (L > 0 && memcmp(ct_gpu.data(), ct_gm.data(), L) != 0) ok_ctr32 = false;
        }
    }

    // Segmented streaming comparison (67 bytes split as 1 + 15 + 17 + 34 across 32-bit boundary)
    {
        const size_t L = 67;
        std::vector<uint8_t> pt(L), ct_gpu(L), ct_gm(L);
        for (size_t i = 0; i < L; ++i) pt[i] = (uint8_t)((i * 43 + 7) & 0xFF);
        const size_t segs[] = {1, 15, 17, 34};

        for (guomi::sm4::CtrMode mode : {guomi::sm4::CtrMode::CTR128, guomi::sm4::CtrMode::CTR32}) {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, mode);
            size_t pos = 0;
            for (size_t s : segs) {
                ok_seg &= guomi::sm4::sm4_ctr_crypt_cuda(st, pt.data() + pos, ct_gpu.data() + pos, s);
                pos += s;
            }
            uint8_t gm_ctr[16]; memcpy(gm_ctr, iv, 16);
            if (mode == guomi::sm4::CtrMode::CTR128)
                sm4_ctr_encrypt(&gm_key, gm_ctr, pt.data(), L, ct_gm.data());
            else
                sm4_ctr32_encrypt(&gm_key, gm_ctr, pt.data(), L, ct_gm.data());
            if (memcmp(ct_gpu.data(), ct_gm.data(), L) != 0) ok_seg = false;
        }
    }

    // SM4-ECB Encrypt & Decrypt vs GmSSL (256 bytes = 16 blocks)
    {
        const size_t L = 256;
        std::vector<uint8_t> pt(L), ct_gpu(L), ct_gm(L), dec_gpu(L);
        for (size_t i = 0; i < L; ++i) pt[i] = (uint8_t)(i * 7 + 3);
        ok_ecb &= guomi::sm4::sm4_ecb_crypt_cuda(key, pt.data(), ct_gpu.data(), L, false);
        sm4_encrypt_blocks(&gm_key, pt.data(), L / 16, ct_gm.data());
        ok_ecb &= (memcmp(ct_gpu.data(), ct_gm.data(), L) == 0);
        ok_ecb &= guomi::sm4::sm4_ecb_crypt_cuda(key, ct_gpu.data(), dec_gpu.data(), L, true);
        ok_ecb &= (memcmp(dec_gpu.data(), pt.data(), L) == 0);
        // Non-16B-multiple ECB must return false
        ok_ecb &= !guomi::sm4::sm4_ecb_crypt_cuda(key, pt.data(), ct_gpu.data(), 17, false);
    }

    check(ok_ctr128, "§4.1 SM4-CTR128 (0,1,15,16,17,31,32,33,1025B + 32b carry) == GmSSL");
    check(ok_ctr32,  "§4.1 SM4-CTR32  (0,1,15,16,17,31,32,33,1025B + 32b wrap)  == GmSSL");
    check(ok_seg,    "§4.1 SM4-CTR128 & CTR32 Segmented Streaming (1+15+17+34B) == GmSSL");
    check(ok_ecb,    "§4.1 SM4-ECB Encrypt/Decrypt + Length Validation == GmSSL");

    // 4.2 SM4-GCM Single-Stream Bidirectional Interop (RFC 8998 A.1 + 0..65537B + non-12B IV + 12/16B tags)
    {
        bool ok_gcm_single = true;
        struct GcmCase { size_t iv_len; size_t aad_len; size_t pt_len; size_t tag_len; };
        const GcmCase cases[] = {
            {12, 0,     0,     16},
            {12, 20,    64,    16},
            {12, 13,    1,     16},
            {12, 16,    1025,  12},
            {12, 20000, 65537, 16}, // Large AAD (>16KiB GPU GHASH) + large PT (>512 blocks)
            {16, 37,    513,   16}, // Non-12B IV
            {8,  0,     128,   16}, // Short non-12B IV
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]) && ok_gcm_single; ++ci) {
            const auto& c = cases[ci];
            std::vector<uint8_t> iv_v(c.iv_len), aad_v(c.aad_len), pt_v(c.pt_len);
            for (size_t i = 0; i < c.iv_len;  ++i) iv_v[i]  = (uint8_t)((ci * 31 + i * 7 + 5) & 0xFF);
            for (size_t i = 0; i < c.aad_len; ++i) aad_v[i] = (uint8_t)((ci * 17 + i * 11 + 3) & 0xFF);
            for (size_t i = 0; i < c.pt_len;  ++i) pt_v[i]  = (uint8_t)((ci * 53 + i * 23 + 9) & 0xFF);

            std::vector<uint8_t> ct_gpu(c.pt_len), ct_gm(c.pt_len), dec_gpu(c.pt_len), dec_gm(c.pt_len);
            uint8_t dummy_out = 0;
            uint8_t* ct_gm_p  = c.pt_len ? ct_gm.data()  : &dummy_out;
            uint8_t* dec_gm_p = c.pt_len ? dec_gm.data() : &dummy_out;
            uint8_t tag_gpu[16] = {0}, tag_gm[16] = {0};

            // (a) guomi-gpu encrypt -> compare CT & tag with GmSSL, and GmSSL decrypt
            ok_gcm_single &= guomi::sm4::sm4_gcm_encrypt_cuda(
                key, iv_v.data(), c.iv_len, aad_v.data(), c.aad_len,
                pt_v.data(), ct_gpu.data(), c.pt_len, tag_gpu, c.tag_len);
            if (sm4_gcm_encrypt(&gm_key, iv_v.data(), c.iv_len, aad_v.data(), c.aad_len,
                                pt_v.data(), c.pt_len, ct_gm_p, c.tag_len, tag_gm) != 1)
                ok_gcm_single = false;
            if ((c.pt_len > 0 && memcmp(ct_gpu.data(), ct_gm.data(), c.pt_len) != 0) ||
                memcmp(tag_gpu, tag_gm, c.tag_len) != 0)
                ok_gcm_single = false;
            if (sm4_gcm_decrypt(&gm_key, iv_v.data(), c.iv_len, aad_v.data(), c.aad_len,
                                ct_gpu.data(), c.pt_len, tag_gpu, c.tag_len, dec_gm_p) != 1)
                ok_gcm_single = false;
            if (c.pt_len > 0 && memcmp(dec_gm.data(), pt_v.data(), c.pt_len) != 0)
                ok_gcm_single = false;

            // (b) GmSSL encrypt -> guomi-gpu decrypt
            ok_gcm_single &= guomi::sm4::sm4_gcm_decrypt_cuda(
                key, iv_v.data(), c.iv_len, aad_v.data(), c.aad_len,
                ct_gm.data(), dec_gpu.data(), c.pt_len, tag_gm, c.tag_len);
            if (c.pt_len > 0 && memcmp(dec_gpu.data(), pt_v.data(), c.pt_len) != 0)
                ok_gcm_single = false;

            // (c) Tampered tag rejected atomically (dec_gpu unchanged)
            uint8_t bad_tag[16]; memcpy(bad_tag, tag_gm, c.tag_len); bad_tag[c.tag_len - 1] ^= 0x01;
            std::vector<uint8_t> sentinel(c.pt_len, 0xA5);
            if (guomi::sm4::sm4_gcm_decrypt_cuda(
                    key, iv_v.data(), c.iv_len, aad_v.data(), c.aad_len,
                    ct_gm.data(), sentinel.data(), c.pt_len, bad_tag, c.tag_len))
                ok_gcm_single = false;
            for (size_t i = 0; i < c.pt_len; ++i)
                if (sentinel[i] != 0xA5) ok_gcm_single = false;
        }
        check(ok_gcm_single, "§4.2 SM4-GCM Single-Stream Bidirectional (0..65537B, 20KiB AAD, non-12B IV, tamper) <-> GmSSL");
    }

    // 4.3 SM4-GCM Batch Bidirectional Interop (N=37 independent keys/IVs/AADs/messages + tamper)
    {
        const size_t N = 37;
        std::vector<uint8_t> keys(N * 16), ivs(N * 12), aad_cat, pt_cat;
        std::vector<size_t> aoffs(N), alens(N), moffs(N), mlens(N);
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < 16; ++j) keys[i * 16 + j] = (uint8_t)((i * 29 + j * 7 + 1) & 0xFF);
            for (size_t j = 0; j < 12; ++j) ivs[i * 12 + j]  = (uint8_t)((i * 13 + j * 19 + 5) & 0xFF);
            size_t al = (i % 5 == 0) ? 0 : ((i * 17) % 80 + 1);
            size_t ml = (i == 0) ? 0 : ((i * 53) % 512 + 1);
            aoffs[i] = aad_cat.size(); alens[i] = al;
            for (size_t j = 0; j < al; ++j) aad_cat.push_back((uint8_t)((i + j * 11) & 0xFF));
            moffs[i] = pt_cat.size(); mlens[i] = ml;
            for (size_t j = 0; j < ml; ++j) pt_cat.push_back((uint8_t)((i * 41 + j * 3) & 0xFF));
        }
        std::vector<uint8_t> ct_gpu(pt_cat.size(), 0), tags_gpu(N * 16, 0);
        bool ok_gcm_batch = guomi::sm4::sm4_gcm_encrypt_batch_cuda(
            keys.data(), ivs.data(), aad_cat.data(), aoffs.data(), alens.data(),
            pt_cat.data(), ct_gpu.data(), moffs.data(), mlens.data(),
            tags_gpu.data(), 16, N);

        // Verify every item against GmSSL encrypt & decrypt
        std::vector<uint8_t> ct_gm(pt_cat.size(), 0), tags_gm(N * 16, 0);
        for (size_t i = 0; i < N && ok_gcm_batch; ++i) {
            SM4_KEY k_i{};
            sm4_set_encrypt_key(&k_i, keys.data() + i * 16);
            if (sm4_gcm_encrypt(&k_i, ivs.data() + i * 12, 12,
                                aad_cat.data() + aoffs[i], alens[i],
                                pt_cat.data() + moffs[i], mlens[i],
                                ct_gm.data() + moffs[i], 16, tags_gm.data() + i * 16) != 1)
                ok_gcm_batch = false;
            if ((mlens[i] > 0 && memcmp(ct_gpu.data() + moffs[i], ct_gm.data() + moffs[i], mlens[i]) != 0) ||
                memcmp(tags_gpu.data() + i * 16, tags_gm.data() + i * 16, 16) != 0)
                ok_gcm_batch = false;
        }

        // Batch decrypt GmSSL ciphertexts on GPU with item 13 tampered
        tags_gm[13 * 16 + 7] ^= 0x80;
        std::vector<uint8_t> pt_out(pt_cat.size(), 0xCC);
        std::vector<uint8_t> valid(N, 0);
        ok_gcm_batch &= guomi::sm4::sm4_gcm_decrypt_batch_cuda(
            keys.data(), ivs.data(), aad_cat.data(), aoffs.data(), alens.data(),
            ct_gm.data(), pt_out.data(), moffs.data(), mlens.data(),
            tags_gm.data(), 16, valid.data(), N);
        for (size_t i = 0; i < N && ok_gcm_batch; ++i) {
            if (i == 13) {
                if (valid[i] != 0) ok_gcm_batch = false;
                for (size_t j = 0; j < mlens[i]; ++j)
                    if (pt_out[moffs[i] + j] != 0) ok_gcm_batch = false;
            } else {
                if (valid[i] != 1) ok_gcm_batch = false;
                if (mlens[i] > 0 && memcmp(pt_out.data() + moffs[i], pt_cat.data() + moffs[i], mlens[i]) != 0)
                    ok_gcm_batch = false;
            }
        }
        check(ok_gcm_batch, "§4.3 SM4-GCM Batch Bidirectional (N=37 distinct keys/IVs/AADs + RUP tamper) <-> GmSSL");
    }
}

int main() {
    printf("===========================================================================\n");
    printf("guomi-gpu <-> GmSSL 3.x Cross-Library Interoperability Verification Suite\n");
    printf("===========================================================================\n");
    test_sm9_interop();
    test_sm3_interop();
    test_sm2_interop();
    test_sm4_interop();
    printf("\n===========================================================================\n");
    printf("INTEROP SUMMARY: %d PASSED, %d FAILED\n", g_pass, g_fail);
    printf("===========================================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
