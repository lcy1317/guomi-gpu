#include "guomi_gpu/guomi_all.h"
#include "core/bench_utils.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// 3-Tier End-to-End Benchmark (v9.1 — Strict Return-Value & Output Verification on Every Algorithm):
//   - Tier 1 (GPU-resident kernel-only): measured by ./build/bench_all
//   - Tier 2 (GPU-resident full standard protocol, data already on GPU)
//   - Tier 3 (Host-to-Host End-to-End: host prep + H2D + GPU compute + D2H + sync)
// Every benchmark checks ALL API return values on EVERY run and strictly verifies
// cryptographic outputs (CPU reference / roundtrip / verify count / KEM & KA bilateral match).
// Any failure prints a diagnostic error and returns non-zero exit status (1).
int main() {
    auto hw = guomi::query_gpu_hw_info(0);
    printf("===========================================================================\n");
    printf("guomi-gpu v9.1 Tier-3 End-to-End Host-to-Host Benchmark (Verified Outputs)\n");
    printf("GPU: %s (CC %d.%d, %d SMs, L2=%.1f MB)\n",
           hw.name, hw.cc_major, hw.cc_minor, hw.num_sms, hw.l2_bytes / 1048576.0);
    printf("===========================================================================\n\n");

    bool all_ok = true;
    auto require_true = [&](bool cond, const char* what) -> bool {
        if (!cond) {
            fprintf(stderr, "FATAL [E2E]: %s FAILED!\n", what);
            all_ok = false;
            return false;
        }
        return true;
    };

    auto measure_e2e = [&](const char* name, size_t batch, size_t payload_bytes, int runs, auto&& fn) -> bool {
        if (!fn()) {
            fprintf(stderr, "FATAL [E2E]: %s warmup call returned false!\n", name);
            all_ok = false;
            return false;
        }
        double sum_ms = 0.0;
        for (int r = 0; r < runs; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            bool ok = fn();
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!ok) {
                fprintf(stderr, "FATAL [E2E]: %s run %d/%d returned false!\n", name, r + 1, runs);
                all_ok = false;
                return false;
            }
            sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        double mean_ms = sum_ms / runs;
        double ops = (double)batch / (mean_ms * 1e-3);
        if (payload_bytes > 0) {
            double gbps = ((double)payload_bytes * 8.0) / (mean_ms * 1e6);
            printf("%-44s | N=%7zu | %8.2f ms | %11.1f op/s | %7.2f Gbps\n",
                   name, batch, mean_ms, ops, gbps);
        } else {
            printf("%-44s | N=%7zu | %8.2f ms | %11.1f op/s | %6.3f us/op\n",
                   name, batch, mean_ms, ops, (mean_ms * 1000.0) / (double)batch);
        }
        fflush(stdout);
        return true;
    };

    // 1. SM3 Full-Message Padded E2E (1024B x 65536 = 64 MiB, distinct messages + CPU cross-check)
    {
        const size_t N = 65536, L = 1024;
        std::vector<uint8_t> msgs(N * L, 0x61), dig(N * 32, 0);
        std::vector<size_t> offs(N), lens(N, L);
        for (size_t i = 0; i < N; ++i) {
            offs[i] = i * L;
            msgs[i * L + 0] = (uint8_t)(i & 0xFFu);
            msgs[i * L + 1] = (uint8_t)((i >> 8) & 0xFFu);
        }
        if (measure_e2e("SM3 Full-Msg Padded E2E (1024B, 64 MiB)", N, N * L, 5, [&]() -> bool {
            return guomi::sm3::hash_messages_batch_cuda(msgs.data(), offs.data(), lens.data(), dig.data(), N);
        })) {
            const size_t check_idxs[] = {0, 1, 17, N / 3, N / 2, N - 1};
            int ok_cnt = 0;
            for (size_t idx : check_idxs) {
                uint8_t ref[32];
                guomi::sm3::sm3_cpu(msgs.data() + offs[idx], lens[idx], ref);
                if (memcmp(ref, dig.data() + idx * 32, 32) == 0) ++ok_cnt;
            }
            bool distinct = (memcmp(dig.data(), dig.data() + 32, 32) != 0);
            printf("  [E2E Check] SM3 CPU ref match: %d/6 sampled + distinct=%d : %s\n",
                   ok_cnt, distinct ? 1 : 0, (ok_cnt == 6 && distinct) ? "PASS" : "FAIL");
            require_true(ok_cnt == 6 && distinct, "SM3 Full-Msg E2E output verification");
        }
    }

    // 2. SM4-CTR128 & SM4-ECB E2E (64 MiB payload, single key + full 64 MiB roundtrip verify)
    {
        const size_t bytes = 64ULL << 20;
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        std::vector<uint8_t> in(bytes), out(bytes, 0), dec(bytes, 0);
        for (size_t i = 0; i < bytes; i += 4096) in[i] = (uint8_t)((i >> 12) ^ 0x5Au);

        if (measure_e2e("SM4-CTR128 E2E (64 MiB, 1-key)", bytes / 16, bytes, 5, [&]() -> bool {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            return guomi::sm4::sm4_ctr_crypt_cuda(st, in.data(), out.data(), bytes);
        })) {
            guomi::sm4::Sm4CtrState st_dec;
            guomi::sm4::sm4_ctr_init(st_dec, key, iv, guomi::sm4::CtrMode::CTR128);
            bool ok_dec = guomi::sm4::sm4_ctr_crypt_cuda(st_dec, out.data(), dec.data(), bytes);
            bool diff_ct = (memcmp(in.data(), out.data(), 64) != 0);
            bool eq_pt   = (memcmp(in.data(), dec.data(), bytes) == 0);
            printf("  [E2E Check] SM4-CTR128 64 MiB roundtrip decrypt == plaintext : %s\n",
                   (ok_dec && diff_ct && eq_pt) ? "PASS" : "FAIL");
            require_true(ok_dec && diff_ct && eq_pt, "SM4-CTR128 E2E roundtrip verification");
        }

        if (measure_e2e("SM4-ECB E2E (64 MiB, 1-key)", bytes / 16, bytes, 5, [&]() -> bool {
            return guomi::sm4::sm4_ecb_crypt_cuda(key, in.data(), out.data(), bytes, false);
        })) {
            bool ok_dec = guomi::sm4::sm4_ecb_crypt_cuda(key, out.data(), dec.data(), bytes, true);
            bool diff_ct = (memcmp(in.data(), out.data(), 64) != 0);
            bool eq_pt   = (memcmp(in.data(), dec.data(), bytes) == 0);
            printf("  [E2E Check] SM4-ECB 64 MiB roundtrip decrypt == plaintext    : %s\n",
                   (ok_dec && diff_ct && eq_pt) ? "PASS" : "FAIL");
            require_true(ok_dec && diff_ct && eq_pt, "SM4-ECB E2E roundtrip verification");
        }
    }

    // 3. SM2 Multi-Key Message-Level Sign & Verify E2E (ZA + SM3 + GPU, 0 MB precomp table!)
    {
        const size_t N = 4096;
        std::vector<uint8_t> priv(N * 32), pub(N * 64), sig(N * 64), valid(N, 0);
        std::vector<uint8_t> ids(N * 16), msgs(N * 64, 0x42);
        std::vector<size_t> ioff(N), ilen(N, 16), moff(N), mlen(N, 64);
        for (size_t i = 0; i < N; ++i) {
            for (int j = 0; j < 32; ++j) priv[i * 32 + j] = (uint8_t)((i + j * 7 + 1) & 0x7F);
            priv[i * 32 + 31] |= 1u;
            memcpy(ids.data() + i * 16, guomi::sm2::DEFAULT_ID, 16);
            msgs[i * 64] = (uint8_t)(i & 0xFFu);
            ioff[i] = i * 16; moff[i] = i * 64;
        }
        if (require_true(guomi::sm2::pubkey_from_privkey_cuda(priv.data(), pub.data(), N),
                         "SM2 pubkey_from_privkey_cuda")) {
            measure_e2e("SM2 Msg-Level Sign E2E (multi-key, 64B)", N, 0, 3, [&]() -> bool {
                return guomi::sm2::sign_messages_batch_cuda(priv.data(), pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), N);
            });
            if (measure_e2e("SM2 Msg-Level Verify E2E (multi-key, 64B)", N, 0, 3, [&]() -> bool {
                return guomi::sm2::verify_messages_batch_cuda(pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), valid.data(), N);
            })) {
                size_t pass_cnt = 0;
                for (uint8_t v : valid) pass_cnt += (v != 0);
                // Tamper check on item 0: flipping 1 bit of signature MUST fail verification
                uint8_t bad_sig[64], bad_ok = 1;
                memcpy(bad_sig, sig.data(), 64);
                bad_sig[0] ^= 0x01u;
                size_t z0 = 0, l16 = 16, l64 = 64;
                bool ok_tamper_call = guomi::sm2::verify_messages_batch_cuda(
                    pub.data(), ids.data(), &z0, &l16, msgs.data(), &z0, &l64, bad_sig, &bad_ok, 1);
                bool sm2_ok = (pass_cnt == N) && ok_tamper_call && (bad_ok == 0);
                printf("  [E2E Check] SM2 Verify: %zu / %zu valid + tamper rejected=%d : %s\n",
                       pass_cnt, N, (bad_ok == 0) ? 1 : 0, sm2_ok ? "PASS" : "FAIL");
                require_true(sm2_ok, "SM2 Msg-Level E2E verify count & tamper check");
            }
        }
    }

    // 4. SM9 GB/T 38635.2 Full-Protocol E2E (IBS + IBE KEM + Bilateral KA, cold 0 MB table)
    {
        const size_t N = 1024;
        uint8_t ks[32] = {0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
                          0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4};
        uint8_t ke[32] = {0x00,0x01,0xED,0xEE,0x37,0x78,0xF4,0x41,0xF8,0xDE,0xA3,0xD9,0xFA,0x0A,0xCC,0x4E,
                          0x07,0xEE,0x36,0xC9,0x3F,0x9A,0x08,0x61,0x8A,0xF4,0xAD,0x85,0xCE,0xDE,0x1C,0x22};
        uint8_t ppubs[129], ppube[65];
        require_true(guomi::sm9::sm9_ibs_master_pubkey_cuda(ks, ppubs), "SM9 IBS master pubkey");
        require_true(guomi::sm9::sm9_ibe_master_pubkey_cuda(ke, ppube), "SM9 IBE/KA master pubkey");

        std::vector<uint8_t> idsA(N * 16), idsB(N * 16), msgs(N * 64, 0x33);
        std::vector<size_t> ioff(N), ilenA(N, 12), ilenB(N, 12), moff(N), mlen(N, 64);
        for (size_t i = 0; i < N; ++i) {
            snprintf(reinterpret_cast<char*>(idsA.data() + i * 16), 16, "alice_%06zu", i);
            snprintf(reinterpret_cast<char*>(idsB.data() + i * 16), 16, "bob___%06zu", i);
            msgs[i * 64] = (uint8_t)(i & 0xFFu);
            ioff[i] = i * 16; moff[i] = i * 64;
        }
        std::vector<uint8_t> dsA(N * 65), deB(N * 129), h32(N * 32), s65(N * 65), valid(N, 0);
        std::vector<uint8_t> C65(N * 65), Kenc(N * 32, 0), Kdec(N * 32, 0);

        // 4a. SM9-IBS KeyGen + Sign + Verify
        measure_e2e("SM9-IBS KeyGen E2E (cold, 0 MB tbl)", N, 0, 3, [&]() -> bool {
            return guomi::sm9::sm9_ibs_keygen_batch_cuda(ks, idsA.data(), ioff.data(), ilenA.data(), dsA.data(), N);
        });
        measure_e2e("SM9-IBS Sign E2E (cold, 64B msg)", N, 0, 3, [&]() -> bool {
            return guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsA.data(), msgs.data(), moff.data(), mlen.data(),
                                                       h32.data(), s65.data(), N);
        });
        if (measure_e2e("SM9-IBS Verify E2E (cold, 64B msg)", N, 0, 3, [&]() -> bool {
            return guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, idsA.data(), ioff.data(), ilenA.data(),
                msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), valid.data(), N);
        })) {
            size_t pass_cnt = 0;
            for (uint8_t v : valid) pass_cnt += (v != 0);
            uint8_t bad_h[32], bad_ok = 1;
            memcpy(bad_h, h32.data(), 32);
            bad_h[0] ^= 0x01u;
            size_t z0 = 0, l12 = 12, l64 = 64;
            bool ok_t = guomi::sm9::sm9_ibs_verify_batch_cuda(
                ppubs, idsA.data(), &z0, &l12, msgs.data(), &z0, &l64, bad_h, s65.data(), &bad_ok, 1);
            bool ibs_ok = (pass_cnt == N) && ok_t && (bad_ok == 0);
            printf("  [E2E Check] SM9-IBS Verify: %zu / %zu valid + tamper rejected=%d : %s\n",
                   pass_cnt, N, (bad_ok == 0) ? 1 : 0, ibs_ok ? "PASS" : "FAIL");
            require_true(ibs_ok, "SM9-IBS E2E verify count & tamper check");
        }

        // 4b. SM9-IBE KEM Encap + Decap
        measure_e2e("SM9-IBE KEM Encap E2E (cold, 32B key)", N, 0, 3, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, idsB.data(), ioff.data(), ilenB.data(),
                                                            32, C65.data(), Kenc.data(), N);
        });
        require_true(guomi::sm9::sm9_ibe_keygen_batch_cuda(ke, idsB.data(), ioff.data(), ilenB.data(), deB.data(), N),
                     "SM9-IBE KeyGen");
        if (measure_e2e("SM9-IBE KEM Decap E2E (cold, 32B key)", N, 0, 3, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_decap_batch_cuda(deB.data(), idsB.data(), ioff.data(), ilenB.data(),
                                                            C65.data(), 32, Kdec.data(), N);
        })) {
            size_t match_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (memcmp(Kenc.data() + i * 32, Kdec.data() + i * 32, 32) == 0) ++match_cnt;
            }
            bool distinct = (memcmp(Kenc.data(), Kenc.data() + 32, 32) != 0);
            bool kem_ok = (match_cnt == N) && distinct;
            printf("  [E2E Check] SM9-IBE KEM Encap==Decap: %zu / %zu matched (distinct=%d) : %s\n",
                   match_cnt, N, distinct ? 1 : 0, kem_ok ? "PASS" : "FAIL");
            require_true(kem_ok, "SM9-IBE KEM E2E key agreement check");
        }

        // 4c. SM9-KA Bilateral Key Exchange E2E (distinct ID_A vs ID_B, Initiator SK_A == Responder SK_B)
        std::vector<uint8_t> deA_ka(N * 129), deB_ka(N * 129), rA(N * 32), rB(N * 32);
        std::vector<uint8_t> RA(N * 65), RB(N * 65), SK_A(N * 32, 0), SK_B(N * 32, 0);
        for (size_t i = 0; i < N; ++i) {
            for (int j = 0; j < 32; ++j) {
                rA[i * 32 + j] = (uint8_t)((i * 3 + j * 11 + 5) & 0x7Fu);
                rB[i * 32 + j] = (uint8_t)((i * 5 + j * 13 + 9) & 0x7Fu);
            }
            rA[i * 32 + 31] |= 1u;
            rB[i * 32 + 31] |= 1u;
        }
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, idsA.data(), ioff.data(), ilenA.data(), deA_ka.data(), N),
                     "SM9-KA KeyGen A");
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, idsB.data(), ioff.data(), ilenB.data(), deB_ka.data(), N),
                     "SM9-KA KeyGen B");
        require_true(guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, idsB.data(), ioff.data(), ilenB.data(),
                                                                rA.data(), RA.data(), N),
                     "SM9-KA MsgExchange A");
        require_true(guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, idsA.data(), ioff.data(), ilenA.data(),
                                                                rB.data(), RB.data(), N),
                     "SM9-KA MsgExchange B");

        measure_e2e("SM9-KA SKeyGen Initiator E2E (cold, 32B)", N, 0, 3, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(
                true, ppube, deA_ka.data(), rA.data(), RA.data(), RB.data(),
                idsA.data(), ioff.data(), ilenA.data(), idsB.data(), ioff.data(), ilenB.data(),
                32, SK_A.data(), N);
        });
        if (measure_e2e("SM9-KA SKeyGen Responder E2E (cold, 32B)", N, 0, 3, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(
                false, ppube, deB_ka.data(), rB.data(), RB.data(), RA.data(),
                idsB.data(), ioff.data(), ilenB.data(), idsA.data(), ioff.data(), ilenA.data(),
                32, SK_B.data(), N);
        })) {
            size_t match_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (memcmp(SK_A.data() + i * 32, SK_B.data() + i * 32, 32) == 0) ++match_cnt;
            }
            bool distinct = (memcmp(SK_A.data(), SK_A.data() + 32, 32) != 0);
            bool ka_ok = (match_cnt == N) && distinct;
            printf("  [E2E Check] SM9-KA Bilateral SK_A==SK_B: %zu / %zu matched (distinct=%d) : %s\n",
                   match_cnt, N, distinct ? 1 : 0, ka_ok ? "PASS" : "FAIL");
            require_true(ka_ok, "SM9-KA Bilateral E2E session key check");
        }
    }

    if (!all_ok) {
        fprintf(stderr, "\nSOME TIER-3 E2E VERIFICATION CHECKS FAILED!\n");
        return 1;
    }
    printf("\nALL TIER-3 E2E VERIFICATION CHECKS PASSED!\n");
    return 0;
}
