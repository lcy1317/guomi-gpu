#include "guomi_gpu/guomi_all.h"
#include <cstdio>
#include <cstring>
#include <vector>

static void print_hex(const char* label, const uint8_t* data, size_t len) {
    printf("  %-24s: ", label);
    for (size_t i = 0; i < len && i < 16; ++i) printf("%02x", data[i]);
    if (len > 16) printf("... (%zu bytes)", len);
    printf("\n");
}

int main() {
    printf("=== guomi-gpu Minimal Application Integration Demo (SM2 | SM3 | SM4 | SM9) ===\n\n");

    // 1. SM3: Full-message padded batched hashing (GB/T 32905)
    {
        const char* msgs_concat = "abcHello, guomi-gpu!";
        size_t offs[2] = {0, 3};
        size_t lens[2] = {3, 17};
        uint8_t digests[64] = {0};
        if (!guomi::sm3::hash_messages_batch_cuda(
                reinterpret_cast<const uint8_t*>(msgs_concat), offs, lens, digests, 2)) {
            fprintf(stderr, "SM3 failed\n"); return 1;
        }
        uint8_t ref0[32], ref1[32];
        guomi::sm3::sm3_cpu(reinterpret_cast<const uint8_t*>(msgs_concat), 3, ref0);
        guomi::sm3::sm3_cpu(reinterpret_cast<const uint8_t*>(msgs_concat) + 3, 17, ref1);
        if (memcmp(ref0, digests, 32) != 0 || memcmp(ref1, digests + 32, 32) != 0) {
            fprintf(stderr, "SM3 CPU cross-check failed\n"); return 1;
        }
        printf("[1] SM3 Full-Message Padded Batch:\n");
        print_hex("SM3(\"abc\")", digests, 32);
        print_hex("SM3(\"Hello, guomi-gpu!\")", digests + 32, 32);
        printf("  CPU ref cross-check     : PASS\n");
    }

    // 2. SM4: Streaming CTR128 with arbitrary byte length (GB/T 32907 / GB/T 17964)
    {
        const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
        const uint8_t iv[16]  = {0x00,0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88,0x99,0xaa,0xbb,0xff,0xff,0xff,0xfe};
        const char* msg = "Arbitrary-length 33-byte payload!";
        size_t len = strlen(msg); // 33 bytes
        std::vector<uint8_t> ct(len), pt(len);
        guomi::sm4::Sm4CtrState enc_st, dec_st;
        guomi::sm4::sm4_ctr_init(enc_st, key, iv, guomi::sm4::CtrMode::CTR128);
        guomi::sm4::sm4_ctr_init(dec_st, key, iv, guomi::sm4::CtrMode::CTR128);
        if (!guomi::sm4::sm4_ctr_crypt_cuda(enc_st, reinterpret_cast<const uint8_t*>(msg), ct.data(), 17) ||
            !guomi::sm4::sm4_ctr_crypt_cuda(enc_st, reinterpret_cast<const uint8_t*>(msg) + 17, ct.data() + 17, len - 17) ||
            !guomi::sm4::sm4_ctr_crypt_cuda(dec_st, ct.data(), pt.data(), len) ||
            memcmp(pt.data(), msg, len) != 0) {
            fprintf(stderr, "SM4 CTR128 failed\n"); return 1;
        }
        printf("\n[2] SM4-CTR128 Streaming (33 bytes split 17+16 across 32-bit wrap):\n");
        print_hex("Ciphertext", ct.data(), len);
        printf("  Round-trip decrypt      : PASS\n");
    }

    // 3. SM2: Full message-level sign & verify with ZA + DER encoding (GB/T 32918.2)
    {
        uint8_t priv[32] = {0x39,0x45,0x20,0x8f,0x7b,0x21,0x44,0xb1,0x3f,0x36,0xe3,0x8a,0xc6,0xd3,0x9f,0x95,
                            0x88,0x93,0x93,0x69,0x28,0x60,0xb5,0x1a,0x42,0xfb,0x81,0xef,0x4d,0xf7,0xc5,0xb8};
        uint8_t pub[64] = {0}, sig[64] = {0}, sig_rt[64] = {0}, der[80] = {0}, valid = 0;
        size_t der_len = sizeof(der);
        const char* id = guomi::sm2::DEFAULT_ID;
        const char* msg = "message digest";
        size_t id_off = 0, id_len = strlen(id), msg_off = 0, msg_len = strlen(msg);
        if (!guomi::sm2::pubkey_from_privkey_cuda(priv, pub, 1) ||
            !guomi::sm2::sign_messages_batch_cuda(priv, pub, reinterpret_cast<const uint8_t*>(id), &id_off, &id_len,
                                                  reinterpret_cast<const uint8_t*>(msg), &msg_off, &msg_len, sig, 1) ||
            !guomi::sm2::sig_raw_to_der_cpu(sig, der, &der_len) ||
            !guomi::sm2::sig_der_to_raw_cpu(der, der_len, sig_rt) ||
            memcmp(sig, sig_rt, 64) != 0 ||
            !guomi::sm2::verify_messages_batch_cuda(pub, reinterpret_cast<const uint8_t*>(id), &id_off, &id_len,
                                                    reinterpret_cast<const uint8_t*>(msg), &msg_off, &msg_len, sig_rt, &valid, 1) ||
            !valid) {
            fprintf(stderr, "SM2 failed\n"); return 1;
        }
        printf("\n[3] SM2 Message-Level Sign & Verify (ZA + SM3 + DER roundtrip):\n");
        print_hex("Raw sig (r||s)", sig, 64);
        print_hex("DER sig", der, der_len);
        printf("  Verify status           : VALID\n");
    }

    // 4. SM9: IBS Sign/Verify + IBE KEM Encap/Decap + KA Key Exchange (GB/T 38635.2)
    {
        uint8_t ks[32] = {0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
                          0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4};
        uint8_t ke[32] = {0x00,0x01,0xED,0xEE,0x37,0x78,0xF4,0x41,0xF8,0xDE,0xA3,0xD9,0xFA,0x0A,0xCC,0x4E,
                          0x07,0xEE,0x36,0xC9,0x3F,0x9A,0x08,0x61,0x8A,0xF4,0xAD,0x85,0xCE,0xDE,0x1C,0x22};
        uint8_t ppubs[129], ppube[65], dsA[65], deB[129], h32[32], s65[65], ok = 0;
        const char* idA = "Alice"; size_t off0 = 0, lenA = 5;
        const char* idB = "Bob";   size_t lenB = 3;
        const char* msg = "Chinese IBS standard (GB/T 38635.2)"; size_t mlen = strlen(msg);
        if (!guomi::sm9::sm9_ibs_master_pubkey_cuda(ks, ppubs) ||
            !guomi::sm9::sm9_ibs_keygen_batch_cuda(ks, reinterpret_cast<const uint8_t*>(idA), &off0, &lenA, dsA, 1) ||
            !guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsA, reinterpret_cast<const uint8_t*>(msg), &off0, &mlen, h32, s65, 1) ||
            !guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, reinterpret_cast<const uint8_t*>(idA), &off0, &lenA,
                                                   reinterpret_cast<const uint8_t*>(msg), &off0, &mlen, h32, s65, &ok, 1) ||
            !ok) {
            fprintf(stderr, "SM9-IBS failed\n"); return 1;
        }
        uint8_t C[65], K_enc[48], K_dec[48];
        if (!guomi::sm9::sm9_ibe_master_pubkey_cuda(ke, ppube) ||
            !guomi::sm9::sm9_ibe_keygen_batch_cuda(ke, reinterpret_cast<const uint8_t*>(idB), &off0, &lenB, deB, 1) ||
            !guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, reinterpret_cast<const uint8_t*>(idB), &off0, &lenB, 48, C, K_enc, 1) ||
            !guomi::sm9::sm9_ibe_kem_decap_batch_cuda(deB, reinterpret_cast<const uint8_t*>(idB), &off0, &lenB, C, 48, K_dec, 1) ||
            memcmp(K_enc, K_dec, 48) != 0) {
            fprintf(stderr, "SM9-IBE KEM failed\n"); return 1;
        }
        // SM9-KA Bilateral Key Exchange (Alice <-> Bob)
        uint8_t deA_ka[129], deB_ka[129], RA[65], RB[65], skA[32], skB[32];
        const uint8_t rA[32] = {0x00,0x00,0x58,0x79,0xDD,0x1D,0x51,0xE1,0x75,0x94,0x6F,0x23,0xB1,0xB4,0x1E,0x93,
                                0xBA,0x31,0xC5,0x84,0xAE,0x59,0xA4,0x26,0xEC,0x10,0x46,0xA4,0xD0,0x3B,0x06,0xC8};
        const uint8_t rB[32] = {0x00,0x01,0x8B,0x98,0xC4,0x4B,0xEF,0x9F,0x85,0x37,0xFB,0x7D,0x07,0x1B,0x2C,0x92,
                                0x8B,0x3B,0xC6,0x5B,0xD3,0xD6,0x9E,0x1E,0xEE,0x21,0x35,0x64,0x90,0x56,0x34,0xFE};
        if (!guomi::sm9::sm9_ka_keygen_batch_cuda(ke, reinterpret_cast<const uint8_t*>(idA), &off0, &lenA, deA_ka, 1) ||
            !guomi::sm9::sm9_ka_keygen_batch_cuda(ke, reinterpret_cast<const uint8_t*>(idB), &off0, &lenB, deB_ka, 1) ||
            !guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, reinterpret_cast<const uint8_t*>(idB), &off0, &lenB, rA, RA, 1) ||
            !guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, reinterpret_cast<const uint8_t*>(idA), &off0, &lenA, rB, RB, 1) ||
            !guomi::sm9::sm9_ka_session_key_batch_cuda(true, ppube, deA_ka, rA, RA, RB,
                reinterpret_cast<const uint8_t*>(idA), &off0, &lenA,
                reinterpret_cast<const uint8_t*>(idB), &off0, &lenB, 32, skA, 1) ||
            !guomi::sm9::sm9_ka_session_key_batch_cuda(false, ppube, deB_ka, rB, RB, RA,
                reinterpret_cast<const uint8_t*>(idB), &off0, &lenB,
                reinterpret_cast<const uint8_t*>(idA), &off0, &lenA, 32, skB, 1) ||
            memcmp(skA, skB, 32) != 0) {
            fprintf(stderr, "SM9-KA failed\n"); return 1;
        }
        printf("\n[4] SM9-IBS, SM9-IBE KEM & SM9-KA (GB/T 38635.2):\n");
        print_hex("IBS signature h", h32, 32);
        printf("  IBS Verify              : VALID\n");
        print_hex("IBE KEM 48B key", K_enc, 48);
        printf("  IBE KEM Encap == Decap  : PASS\n");
        print_hex("KA 32B session key", skA, 32);
        printf("  KA Initiator == Resp    : PASS\n");
    }

    printf("\nALL INTEGRATION DEMOS PASSED!\n");
    return 0;
}
