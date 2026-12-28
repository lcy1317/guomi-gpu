#include <guomi_gpu/opensmx_c.h>
#include <stdio.h>
#include <string.h>

#define CHECK_C(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "C99 Consumer FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

int main(void) {
    opensmx_workspace_t* ws = NULL;
    opensmx_dispatcher_t* disp = NULL;
    opensmx_device_info_t dev;
    opensmx_workspace_stats_t stats;

    CHECK_C(opensmx_abi_version() == 1, "ABI version must be 1");
    CHECK_C(opensmx_has_component("core") == 1, "core component missing");
    CHECK_C(opensmx_has_component("c_api") == 1, "c_api component missing");
    CHECK_C(opensmx_query_cuda_device(&dev) == OPENSMX_OK, "query accelerator");

    CHECK_C(opensmx_workspace_create(&ws) == OPENSMX_OK && ws != NULL, "workspace create");
    CHECK_C(opensmx_dispatcher_create(&disp) == OPENSMX_OK && disp != NULL, "dispatcher create");

    /* 1. SM3 */
    if (opensmx_has_component("sm3")) {
        const uint8_t msg[3] = {'a', 'b', 'c'};
        const uint8_t expect[32] = {
            0x66,0xc7,0xf0,0xf4,0x62,0xee,0xed,0xd9,0xd1,0xf2,0xd4,0x6b,0xdc,0x10,0xe4,0xe2,
            0x41,0x67,0xc4,0x87,0x5c,0xf2,0xf7,0xa2,0x29,0x7d,0xa0,0x2b,0x8f,0x4b,0xa8,0xe0
        };
        uint8_t d_cpu[32], d_batch[32];
        size_t off = 0, len = 3;
        opensmx_dispatch_decision_t dec;
        CHECK_C(opensmx_sm3_cpu(msg, 3, d_cpu) == OPENSMX_OK, "sm3 cpu");
        CHECK_C(memcmp(d_cpu, expect, 32) == 0, "sm3 vector mismatch");
        CHECK_C(opensmx_dispatcher_sm3_hash_batch(disp, ws, msg, &off, &len, d_batch, 1, NULL, &dec) == OPENSMX_OK,
                "dispatcher sm3");
        CHECK_C(memcmp(d_batch, expect, 32) == 0, "dispatcher sm3 mismatch");

        /* SM3-HMAC (Wycheproof tcId 1) */
        const uint8_t hk[32] = {
            0x1e,0x22,0x5c,0xaf,0xb9,0x03,0x39,0xbb,0xa1,0xb2,0x40,0x76,0xd4,0x20,0x6c,0x3e,
            0x79,0xc3,0x55,0x80,0x5d,0x85,0x16,0x82,0xbc,0x81,0x8b,0xaa,0x4f,0x5a,0x77,0x79
        };
        const uint8_t hexp[32] = {
            0xf9,0x93,0x8b,0x1b,0x25,0x15,0x11,0x7f,0x25,0xdc,0xd6,0x36,0xc9,0xa6,0xa0,0xe7,
            0xf0,0x0b,0xcc,0xaf,0x53,0x47,0xe0,0xe0,0xdf,0x43,0x5c,0xfc,0xa7,0x36,0xcf,0xc1
        };
        uint8_t hmac_cpu[32], hmac_disp[32];
        size_t zlen = 0;
        CHECK_C(opensmx_sm3_hmac_cpu(hk, 32, NULL, 0, hmac_cpu) == OPENSMX_OK, "sm3 hmac cpu");
        CHECK_C(memcmp(hmac_cpu, hexp, 32) == 0, "sm3 hmac cpu mismatch");
        CHECK_C(opensmx_dispatcher_sm3_hmac_batch(disp, ws, hk, 32, NULL, &off, &zlen, hmac_disp, 1, NULL, &dec) == OPENSMX_OK,
                "dispatcher sm3 hmac");
        CHECK_C(memcmp(hmac_disp, hexp, 32) == 0, "dispatcher sm3 hmac mismatch");
    }

    /* 2. SM4-CTR */
    if (opensmx_has_component("sm4")) {
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1};
        const uint8_t pt[32]  = "OpenSMX v13.0 pure C99 ABI test";
        uint8_t ct[32], rt[32];
        opensmx_sm4_ctr_state_t s1, s2;
        CHECK_C(opensmx_sm4_ctr_init(&s1, key, iv, OPENSMX_SM4_CTR128) == OPENSMX_OK, "sm4 init 1");
        CHECK_C(opensmx_sm4_ctr_init(&s2, key, iv, OPENSMX_SM4_CTR128) == OPENSMX_OK, "sm4 init 2");
        CHECK_C(opensmx_dispatcher_sm4_ctr_crypt(disp, ws, &s1, pt, ct, sizeof(pt), 0, NULL, NULL) == OPENSMX_OK,
                "sm4 enc");
        CHECK_C(opensmx_dispatcher_sm4_ctr_crypt(disp, ws, &s2, ct, rt, sizeof(pt), 0, NULL, NULL) == OPENSMX_OK,
                "sm4 dec");
        CHECK_C(memcmp(pt, rt, sizeof(pt)) == 0, "sm4 roundtrip mismatch");

        /* SM4-GCM AEAD (RFC 8998 Appendix A.1 + tamper reject) */
        {
            const uint8_t gk[16]  = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
            const uint8_t giv[12] = {0x00,0x00,0x12,0x34,0x56,0x78,0x00,0x00,0x00,0x00,0xab,0xcd};
            const uint8_t gaad[20] = {
                0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xab,0xad,0xda,0xd2
            };
            const uint8_t gexptag[16] = {
                0x83,0xde,0x35,0x41,0xe4,0xc2,0xb5,0x81,0x77,0xe0,0x65,0xa9,0xbf,0x7b,0x62,0xec
            };
            const uint8_t gpt[64] = {
                0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,
                0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,
                0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
                0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa
            };
            uint8_t gct[64], grt[64], gtag[16];
            CHECK_C(opensmx_dispatcher_sm4_gcm_encrypt(disp, ws, gk, giv, 12, gaad, 20, gpt, gct, 64, gtag, 16, NULL, NULL) == OPENSMX_OK,
                    "sm4 gcm enc");
            CHECK_C(memcmp(gtag, gexptag, 16) == 0, "sm4 gcm RFC 8998 tag mismatch");
            CHECK_C(opensmx_dispatcher_sm4_gcm_decrypt(disp, ws, gk, giv, 12, gaad, 20, gct, grt, 64, gtag, 16, NULL, NULL) == OPENSMX_OK,
                    "sm4 gcm dec");
            CHECK_C(memcmp(gpt, grt, 64) == 0, "sm4 gcm plaintext mismatch");
            gtag[0] ^= 0x01u;
            CHECK_C(opensmx_dispatcher_sm4_gcm_decrypt(disp, ws, gk, giv, 12, gaad, 20, gct, grt, 64, gtag, 16, NULL, NULL) == OPENSMX_ERR_VERIFY_FAILED,
                    "sm4 gcm tampered tag must fail");
        }
    }

    /* 3. SM2 sign + DER-to-bitmap verify (when an accelerator is available) */
    if (opensmx_has_component("sm2") && dev.available) {
        uint8_t priv[32], pub[64], sig[64], der[80];
        uint8_t id[16] = "1234567812345678";
        uint8_t msg[16] = "C99 SM2 payload!";
        size_t io = 0, il = 16, mo = 0, ml = 16, dl = sizeof(der), doff = 0;
        uint8_t code = 0xFFu;
        memset(priv, 0, sizeof(priv));
        priv[31] = 0x2Au;
        CHECK_C(opensmx_sm2_pubkey_from_privkey(ws, priv, pub, 1) == OPENSMX_OK, "sm2 pubkey");
        CHECK_C(opensmx_sm2_sign_messages_batch(ws, priv, pub, id, &io, &il, msg, &mo, &ml, sig, 1) == OPENSMX_OK,
                "sm2 sign");
        CHECK_C(opensmx_sm2_sig_raw_to_der_cpu(sig, der, &dl) == OPENSMX_OK, "sm2 der encode");
        CHECK_C(opensmx_sm2_verify_der_messages_batch(ws, pub, id, &io, &il, msg, &mo, &ml,
                                                      der, &doff, &dl, &code, 1) == OPENSMX_OK,
                "sm2 der verify");
        CHECK_C(code == OPENSMX_VERIFY_VALID, "sm2 der verify expected VALID");
    }

    /* 4. SM9 IBS sign + verify (when an accelerator is available) */
    if (opensmx_has_component("sm9") && dev.available) {
        const uint8_t ks[32] = {
            0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
            0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4
        };
        uint8_t ppubs[129], dsa[65], h[32], s[65], ok = 0;
        const uint8_t id[5] = {'A','l','i','c','e'};
        const uint8_t msg[12] = "C99 SM9 IBS!";
        size_t io = 0, il = 5, mo = 0, ml = 12;
        CHECK_C(opensmx_sm9_ibs_master_pubkey(ks, ppubs) == OPENSMX_OK, "sm9 mpk");
        CHECK_C(opensmx_sm9_ibs_keygen_batch(ks, id, &io, &il, dsa, 1) == OPENSMX_OK, "sm9 keygen");
        CHECK_C(opensmx_sm9_ibs_sign_batch(ws, ppubs, dsa, msg, &mo, &ml, h, s, 1) == OPENSMX_OK, "sm9 sign");
        CHECK_C(opensmx_sm9_ibs_verify_batch(ws, ppubs, id, &io, &il, msg, &mo, &ml, h, s, &ok, 1) == OPENSMX_OK,
                "sm9 verify");
        CHECK_C(ok == 1u, "sm9 verify expected valid");
    }

    CHECK_C(opensmx_workspace_get_stats(ws, &stats) == OPENSMX_OK, "workspace stats");
    opensmx_dispatcher_destroy(disp);
    opensmx_workspace_destroy(ws);

    printf("[Consumer C99 ABI] PASS (version=%s, accelerator_available=%d, sm9_mpk_hits=%zu)\n",
           opensmx_version_string(), dev.available, stats.sm9_mpk_cache_hits);
    return 0;
}
