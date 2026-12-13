#include "guomi_gpu/guomi_all.h"
#include "core/bench_utils.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

// 3-Tier End-to-End Benchmark (Review §5.3):
//   - Tier 1 (GPU-resident kernel-only): measured by ./build/bench_all
//   - Tier 2 (GPU-resident full standard protocol, data already on GPU)
//   - Tier 3 (Host-to-Host End-to-End: host prep + H2D + GPU compute + D2H + sync)
int main() {
    auto hw = guomi::query_gpu_hw_info(0);
    printf("===========================================================================\n");
    printf("guomi-gpu Tier-3 End-to-End Host-to-Host Benchmark (H2D + Kernel + D2H + Sync)\n");
    printf("GPU: %s (CC %d.%d, %d SMs, L2=%.1f MB)\n",
           hw.name, hw.cc_major, hw.cc_minor, hw.num_sms, hw.l2_bytes / 1048576.0);
    printf("===========================================================================\n\n");

    auto measure_e2e = [](const char* name, size_t batch, size_t payload_bytes, int runs, auto&& fn) {
        fn(); // warmup
        double sum_ms = 0.0;
        for (int r = 0; r < runs; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            fn();
            auto t1 = std::chrono::high_resolution_clock::now();
            sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        double mean_ms = sum_ms / runs;
        double ops = (double)batch / (mean_ms * 1e-3);
        if (payload_bytes > 0) {
            double gbps = ((double)payload_bytes * 8.0) / (mean_ms * 1e6);
            printf("%-42s | N=%7zu | %8.2f ms | %11.1f op/s | %7.2f Gbps\n",
                   name, batch, mean_ms, ops, gbps);
        } else {
            printf("%-42s | N=%7zu | %8.2f ms | %11.1f op/s | %6.3f us/op\n",
                   name, batch, mean_ms, ops, (mean_ms * 1000.0) / (double)batch);
        }
        fflush(stdout);
    };

    // 1. SM3 Full-Message Padded E2E (1024B x 65536 = 64 MiB)
    {
        const size_t N = 65536, L = 1024;
        std::vector<uint8_t> msgs(N * L, 0x61), dig(N * 32);
        std::vector<size_t> offs(N), lens(N, L);
        for (size_t i = 0; i < N; ++i) offs[i] = i * L;
        measure_e2e("SM3 Full-Msg Padded E2E (1024B, 64 MiB)", N, N * L, 5, [&]() {
            guomi::sm3::hash_messages_batch_cuda(msgs.data(), offs.data(), lens.data(), dig.data(), N);
        });
    }

    // 2. SM4-CTR128 & SM4-ECB E2E (64 MiB random payload, single key)
    {
        const size_t bytes = 64ULL << 20;
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        std::vector<uint8_t> in(bytes, 0x5a), out(bytes);
        measure_e2e("SM4-CTR128 E2E (64 MiB, 1-key)", bytes / 16, bytes, 5, [&]() {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            guomi::sm4::sm4_ctr_crypt_cuda(st, in.data(), out.data(), bytes);
        });
        measure_e2e("SM4-ECB E2E (64 MiB, 1-key)", bytes / 16, bytes, 5, [&]() {
            guomi::sm4::sm4_ecb_crypt_cuda(key, in.data(), out.data(), bytes, false);
        });
    }

    // 3. SM2 Multi-Key Message-Level Sign & Verify E2E (ZA + SM3 + GPU, 0 MB precomp table!)
    {
        const size_t N = 4096;
        std::vector<uint8_t> priv(N * 32), pub(N * 64), sig(N * 64), valid(N);
        std::vector<uint8_t> ids(N * 16), msgs(N * 64, 0x42);
        std::vector<size_t> ioff(N), ilen(N, 16), moff(N), mlen(N, 64);
        for (size_t i = 0; i < N; ++i) {
            for (int j = 0; j < 32; ++j) priv[i * 32 + j] = (uint8_t)((i + j * 7 + 1) & 0x7F);
            priv[i * 32 + 31] |= 1u;
            memcpy(ids.data() + i * 16, guomi::sm2::DEFAULT_ID, 16);
            ioff[i] = i * 16; moff[i] = i * 64;
        }
        guomi::sm2::pubkey_from_privkey_cuda(priv.data(), pub.data(), N);
        measure_e2e("SM2 Msg-Level Sign E2E (multi-key, 64B)", N, 0, 3, [&]() {
            guomi::sm2::sign_messages_batch_cuda(priv.data(), pub.data(),
                ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), N);
        });
        measure_e2e("SM2 Msg-Level Verify E2E (multi-key, 64B)", N, 0, 3, [&]() {
            guomi::sm2::verify_messages_batch_cuda(pub.data(),
                ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), valid.data(), N);
        });
    }

    // 4. SM9 GB/T 38635.2 Full-Protocol E2E (cold 0 MB table, 1024-item batch, 64B msg, 32B klen)
    {
        const size_t N = 1024;
        uint8_t ks[32] = {0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
                          0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4};
        uint8_t ke[32] = {0x00,0x01,0xED,0xEE,0x37,0x78,0xF4,0x41,0xF8,0xDE,0xA3,0xD9,0xFA,0x0A,0xCC,0x4E,
                          0x07,0xEE,0x36,0xC9,0x3F,0x9A,0x08,0x61,0x8A,0xF4,0xAD,0x85,0xCE,0xDE,0x1C,0x22};
        uint8_t ppubs[129], ppube[65];
        guomi::sm9::sm9_ibs_master_pubkey_cuda(ks, ppubs);
        guomi::sm9::sm9_ibe_master_pubkey_cuda(ke, ppube);

        std::vector<uint8_t> ids(N * 16), msgs(N * 64, 0x33);
        std::vector<size_t> ioff(N), ilen(N, 16), moff(N), mlen(N, 64);
        for (size_t i = 0; i < N; ++i) {
            snprintf(reinterpret_cast<char*>(ids.data() + i * 16), 16, "user_%06zu", i);
            ilen[i] = 11; ioff[i] = i * 16; moff[i] = i * 64;
        }
        std::vector<uint8_t> dsA(N * 65), deB(N * 129), h32(N * 32), s65(N * 65), valid(N);
        std::vector<uint8_t> C65(N * 65), Kenc(N * 32), Kdec(N * 32);

        measure_e2e("SM9-IBS KeyGen E2E (cold, 0 MB tbl)", N, 0, 3, [&]() {
            guomi::sm9::sm9_ibs_keygen_batch_cuda(ks, ids.data(), ioff.data(), ilen.data(), dsA.data(), N);
        });
        measure_e2e("SM9-IBS Sign E2E (cold, 64B msg)", N, 0, 3, [&]() {
            guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsA.data(), msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), N);
        });
        measure_e2e("SM9-IBS Verify E2E (cold, 64B msg)", N, 0, 3, [&]() {
            guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, ids.data(), ioff.data(), ilen.data(),
                msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), valid.data(), N);
        });
        measure_e2e("SM9-IBE KEM Encap E2E (cold, 32B key)", N, 0, 3, [&]() {
            guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, ids.data(), ioff.data(), ilen.data(), 32, C65.data(), Kenc.data(), N);
        });
        guomi::sm9::sm9_ibe_keygen_batch_cuda(ke, ids.data(), ioff.data(), ilen.data(), deB.data(), N);
        measure_e2e("SM9-IBE KEM Decap E2E (cold, 32B key)", N, 0, 3, [&]() {
            guomi::sm9::sm9_ibe_kem_decap_batch_cuda(deB.data(), ids.data(), ioff.data(), ilen.data(), C65.data(), 32, Kdec.data(), N);
        });
    }
    return 0;
}
