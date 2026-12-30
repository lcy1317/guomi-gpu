#include "guomi_gpu/backend.h"
#include "guomi_gpu/status.h"
#include "guomi_gpu/workspace.h"

#ifdef GUOMI_ENABLE_SM3
#include "guomi_gpu/sm3.h"
#endif
#ifdef GUOMI_ENABLE_SM4
#include "guomi_gpu/sm4.h"
#endif
#ifdef GUOMI_ENABLE_SM2
#include "guomi_gpu/sm2.h"
#endif
#ifdef GUOMI_ENABLE_SM9
#include "guomi_gpu/sm9.h"
#endif

#if defined(GUOMI_ENABLE_CUDA) || defined(GUOMI_ENABLE_MACA) || defined(GUOMI_ENABLE_KUDA)
#include <cuda_runtime.h>
#elif defined(GUOMI_ENABLE_CANN)
#include <acl/acl.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace guomi;

static void percentiles(std::vector<double> v, double& p50, double& p95, double& p99) {
    if (v.empty()) { p50 = p95 = p99 = 0.0; return; }
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    p50 = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    auto pct = [&](double q) {
        size_t idx = (size_t)std::ceil(q * (double)n);
        if (idx == 0) idx = 1;
        if (idx > n) idx = n;
        return v[idx - 1];
    };
    p95 = pct(0.95);
    p99 = pct(0.99);
}

int main(int argc, char** argv) {
    double duration_sec = 3.0;
    int num_streams = 4;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seconds" && i + 1 < argc) {
            duration_sec = std::atof(argv[++i]);
        } else if (a == "--streams" && i + 1 < argc) {
            num_streams = std::atoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--seconds N] [--streams K]\n", argv[0]);
            return 0;
        }
    }
    if (duration_sec <= 0.1) duration_sec = 0.5;
    if (num_streams < 1) num_streams = 1;
    if (num_streams > 16) num_streams = 16;

    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) {
        std::fprintf(stderr, "[Soak] SKIP: No accelerator available (returning CTest skip code 77).\n");
        return 77;
    }

    // Prepare deterministic shared read-only test fixtures across enabled algorithms
#ifdef GUOMI_ENABLE_SM3
    const size_t SM3_N = 512, SM3_L = 1024;
    const uint8_t sm3_hmac_key[32] = {
        0x1e,0x22,0x5c,0xaf,0xb9,0x03,0x39,0xbb,0xa1,0xb2,0x40,0x76,0xd4,0x20,0x6c,0x3e,
        0x79,0xc3,0x55,0x80,0x5d,0x85,0x16,0x82,0xbc,0x81,0x8b,0xaa,0x4f,0x5a,0x77,0x79
    };
    std::vector<uint8_t> sm3_msgs(SM3_N * SM3_L), sm3_ref(SM3_N * 32), sm3_hmac_ref(SM3_N * 32);
    std::vector<size_t> sm3_off(SM3_N), sm3_len(SM3_N, SM3_L);
    for (size_t i = 0; i < sm3_msgs.size(); ++i) sm3_msgs[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
    for (size_t i = 0; i < SM3_N; ++i) sm3_off[i] = i * SM3_L;
    sm3::hash_messages_batch_cpu(sm3_msgs.data(), sm3_off.data(), sm3_len.data(), sm3_ref.data(), SM3_N);
    sm3::hmac_messages_batch_cpu(sm3_hmac_key, sizeof(sm3_hmac_key), sm3_msgs.data(), sm3_off.data(), sm3_len.data(), sm3_hmac_ref.data(), SM3_N);
#endif

#ifdef GUOMI_ENABLE_SM4
    const size_t SM4_BYTES = 131072; // 128 KiB
    const uint8_t sm4_key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t sm4_iv[16]  = {0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe,0xef,0xcd,0xab,0x89,0x67,0x45,0x23,0x01};
    const uint8_t sm4_aad[20] = {0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xab,0xad,0xda,0xd2};
    std::vector<uint8_t> sm4_pt(SM4_BYTES), sm4_ref(SM4_BYTES), sm4_gcm_ct_ref(SM4_BYTES);
    uint8_t sm4_gcm_tag_ref[16] = {0};
    for (size_t i = 0; i < SM4_BYTES; ++i) sm4_pt[i] = (uint8_t)((i * 53u + 3u) & 0xFFu);
    {
        sm4::Sm4CtrState ref_st{};
        sm4::sm4_ctr_init(ref_st, sm4_key, sm4_iv);
        sm4::sm4_ctr_crypt_cpu(ref_st, sm4_pt.data(), sm4_ref.data(), SM4_BYTES);
        sm4::sm4_gcm_encrypt_cpu(sm4_key, sm4_iv, 12u, sm4_aad, sizeof(sm4_aad),
                                 sm4_pt.data(), sm4_gcm_ct_ref.data(), SM4_BYTES, sm4_gcm_tag_ref, 16u);
    }
#endif

#ifdef GUOMI_ENABLE_SM2
    const size_t SM2_N = 64;
    std::vector<uint8_t> sm2_priv(SM2_N * 32, 0u), sm2_pub(SM2_N * 64), sm2_sig(SM2_N * 64);
    std::vector<uint8_t> sm2_ids(SM2_N * 16), sm2_msgs(SM2_N * 64);
    std::vector<size_t> sm2_io(SM2_N), sm2_il(SM2_N, 16), sm2_mo(SM2_N), sm2_ml(SM2_N, 64);
    for (size_t i = 0; i < SM2_N; ++i) {
        sm2_priv[i * 32 + 31] = (uint8_t)(i + 5u);
        std::memcpy(sm2_ids.data() + i * 16, sm2::DEFAULT_ID, 16);
        sm2_io[i] = i * 16; sm2_mo[i] = i * 64;
        sm2_msgs[i * 64] = (uint8_t)i;
    }
    {
        GpuWorkspace prep;
        if (sm2::pubkey_from_privkey(prep, sm2_priv.data(), sm2_pub.data(), SM2_N) != Status::Ok ||
            sm2::sign_messages_batch(prep, sm2_priv.data(), sm2_pub.data(),
                                     sm2_ids.data(), sm2_io.data(), sm2_il.data(),
                                     sm2_msgs.data(), sm2_mo.data(), sm2_ml.data(),
                                     sm2_sig.data(), SM2_N) != Status::Ok) {
            std::fprintf(stderr, "ERROR: Failed preparing SM2 soak fixture\n");
            return 1;
        }
    }
#endif

#ifdef GUOMI_ENABLE_SM9
    const size_t SM9_N = 32;
    const uint8_t sm9_ks[32] = {
        0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
        0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4
    };
    uint8_t sm9_ppubs[129];
    std::vector<uint8_t> sm9_ids(SM9_N * 12, 'u'), sm9_msgs(SM9_N * 48, 'm'), sm9_dsa(SM9_N * 65);
    std::vector<uint8_t> sm9_h(SM9_N * 32), sm9_s(SM9_N * 65);
    std::vector<size_t> sm9_io(SM9_N), sm9_il(SM9_N, 12), sm9_mo(SM9_N), sm9_ml(SM9_N, 48);
    for (size_t i = 0; i < SM9_N; ++i) {
        sm9_io[i] = i * 12; sm9_mo[i] = i * 48;
        sm9_ids[i * 12] = (uint8_t)('a' + (i % 26));
        sm9_ids[i * 12 + 1] = (uint8_t)('0' + (i / 26));
    }
    if (!sm9::sm9_ibs_master_pubkey_cuda(sm9_ks, sm9_ppubs) ||
        !sm9::sm9_ibs_keygen_batch_cuda(sm9_ks, sm9_ids.data(), sm9_io.data(), sm9_il.data(), sm9_dsa.data(), SM9_N)) {
        std::fprintf(stderr, "ERROR: Failed preparing SM9 soak fixture\n");
        return 1;
    }
    {
        GpuWorkspace prep;
        if (sm9::ibs_sign_batch(prep, sm9_ppubs, sm9_dsa.data(),
                                sm9_msgs.data(), sm9_mo.data(), sm9_ml.data(),
                                sm9_h.data(), sm9_s.data(), SM9_N) != Status::Ok) {
            std::fprintf(stderr, "ERROR: Failed signing SM9 soak fixture\n");
            return 1;
        }
    }
#endif

    // Create K persistent workspaces and warm each one up BEFORE baseline VRAM measurement
    std::vector<GpuWorkspace> workspaces((size_t)num_streams);
    std::vector<size_t> warmup_allocs((size_t)num_streams, 0u);

    auto run_cycle = [&](GpuWorkspace& ws,
                         std::vector<uint8_t>& out_sm3,
                         std::vector<uint8_t>& out_sm4,
                         std::vector<uint8_t>& out_sm2,
                         std::vector<uint8_t>& out_sm9) -> bool {
        (void)ws; (void)out_sm3; (void)out_sm4; (void)out_sm2; (void)out_sm9;
#ifdef GUOMI_ENABLE_SM3
        if (sm3::hash_messages_batch(ws, sm3_msgs.data(), sm3_off.data(), sm3_len.data(),
                                     out_sm3.data(), SM3_N) != Status::Ok) return false;
        if (std::memcmp(out_sm3.data(), sm3_ref.data(), SM3_N * 32) != 0) return false;
        if (sm3::hmac_messages_batch(ws, sm3_hmac_key, sizeof(sm3_hmac_key),
                                     sm3_msgs.data(), sm3_off.data(), sm3_len.data(),
                                     out_sm3.data(), SM3_N) != Status::Ok) return false;
        if (std::memcmp(out_sm3.data(), sm3_hmac_ref.data(), SM3_N * 32) != 0) return false;
#endif
#ifdef GUOMI_ENABLE_SM4
        {
            sm4::Sm4CtrState st{};
            sm4::sm4_ctr_init(st, sm4_key, sm4_iv);
            if (sm4::ctr_crypt(ws, st, sm4_pt.data(), out_sm4.data(), SM4_BYTES) != Status::Ok) return false;
            if (std::memcmp(out_sm4.data(), sm4_ref.data(), SM4_BYTES) != 0) return false;
            uint8_t gcm_tag[16] = {0};
            if (sm4::gcm_encrypt(ws, sm4_key, sm4_iv, 12u, sm4_aad, sizeof(sm4_aad),
                                 sm4_pt.data(), out_sm4.data(), SM4_BYTES, gcm_tag, 16u) != Status::Ok) return false;
            if (std::memcmp(out_sm4.data(), sm4_gcm_ct_ref.data(), SM4_BYTES) != 0 ||
                std::memcmp(gcm_tag, sm4_gcm_tag_ref, 16u) != 0) return false;
            if (sm4::gcm_decrypt(ws, sm4_key, sm4_iv, 12u, sm4_aad, sizeof(sm4_aad),
                                 sm4_gcm_ct_ref.data(), out_sm4.data(), SM4_BYTES, gcm_tag, 16u) != Status::Ok) return false;
            if (std::memcmp(out_sm4.data(), sm4_pt.data(), SM4_BYTES) != 0) return false;
        }
#endif
#ifdef GUOMI_ENABLE_SM2
        if (sm2::verify_messages_batch(ws, sm2_pub.data(),
                                       sm2_ids.data(), sm2_io.data(), sm2_il.data(),
                                       sm2_msgs.data(), sm2_mo.data(), sm2_ml.data(),
                                       sm2_sig.data(), out_sm2.data(), SM2_N) != Status::Ok) return false;
        for (size_t i = 0; i < SM2_N; ++i) if (out_sm2[i] != 1u) return false;
#endif
#ifdef GUOMI_ENABLE_SM9
        if (sm9::ibs_verify_batch(ws, sm9_ppubs,
                                  sm9_ids.data(), sm9_io.data(), sm9_il.data(),
                                  sm9_msgs.data(), sm9_mo.data(), sm9_ml.data(),
                                  sm9_h.data(), sm9_s.data(), out_sm9.data(), SM9_N) != Status::Ok) return false;
        for (size_t i = 0; i < SM9_N; ++i) if (out_sm9[i] != 1u) return false;
#endif
        return true;
    };

    for (int k = 0; k < num_streams; ++k) {
        std::vector<uint8_t> b3(512 * 32), b4(131072), b2(64), b9(32);
        if (!run_cycle(workspaces[k], b3, b4, b2, b9)) {
            std::fprintf(stderr, "ERROR: Warmup cycle failed on workspace %d\n", k);
            return 1;
        }
        warmup_allocs[k] = workspaces[k].stats().alloc_count;
    }

    size_t vram_free_start = 0, vram_total = 0;
#if defined(GUOMI_ENABLE_CUDA) || defined(GUOMI_ENABLE_MACA) || defined(GUOMI_ENABLE_KUDA)
    cudaMemGetInfo(&vram_free_start, &vram_total);
#elif defined(GUOMI_ENABLE_CANN)
    (void)aclrtGetMemInfo(ACL_HBM_MEM, &vram_free_start, &vram_total);
#else
    (void)vram_total;
#endif

    std::atomic<bool> failed{false};
    std::atomic<uint64_t> total_cycles{0};
    std::mutex lat_mtx;
    std::vector<double> cycle_us;

    auto t_start = std::chrono::steady_clock::now();
    auto t_deadline = t_start + std::chrono::duration<double>(duration_sec);

    std::vector<std::thread> threads;
    threads.reserve((size_t)num_streams);
    for (int k = 0; k < num_streams; ++k) {
        threads.emplace_back([&, k]() {
            std::vector<uint8_t> b3(512 * 32), b4(131072), b2(64), b9(32);
            std::vector<double> local_us;
            local_us.reserve(512);
            while (std::chrono::steady_clock::now() < t_deadline && !failed.load(std::memory_order_relaxed)) {
                auto c0 = std::chrono::steady_clock::now();
                if (!run_cycle(workspaces[k], b3, b4, b2, b9)) {
                    failed.store(true);
                    break;
                }
                auto c1 = std::chrono::steady_clock::now();
                local_us.push_back(std::chrono::duration<double, std::micro>(c1 - c0).count());
                total_cycles.fetch_add(1, std::memory_order_relaxed);
            }
            std::lock_guard<std::mutex> lk(lat_mtx);
            cycle_us.insert(cycle_us.end(), local_us.begin(), local_us.end());
        });
    }
    for (auto& t : threads) t.join();

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    size_t steady_alloc_delta = 0;
    size_t total_reuse_hits = 0;
    size_t total_mpk_hits = 0;
    for (int k = 0; k < num_streams; ++k) {
        auto st = workspaces[k].stats();
        if (st.alloc_count > warmup_allocs[k]) {
            steady_alloc_delta += (st.alloc_count - warmup_allocs[k]);
        }
        total_reuse_hits += st.reuse_hits;
        total_mpk_hits += st.sm9_mpk_cache_hits;
    }

    size_t vram_free_end = 0;
#if defined(GUOMI_ENABLE_CUDA) || defined(GUOMI_ENABLE_MACA) || defined(GUOMI_ENABLE_KUDA)
    cudaMemGetInfo(&vram_free_end, &vram_total);
#elif defined(GUOMI_ENABLE_CANN)
    (void)aclrtGetMemInfo(ACL_HBM_MEM, &vram_free_end, &vram_total);
#endif
    long long vram_leak_bytes = (vram_free_start > vram_free_end)
                                ? (long long)(vram_free_start - vram_free_end)
                                : 0LL;

    // Release workspaces and run workspace create/destroy churn check
    for (int k = 0; k < num_streams; ++k) workspaces[k].release();
    size_t vram_after_release = 0;
#if defined(GUOMI_ENABLE_CUDA) || defined(GUOMI_ENABLE_MACA) || defined(GUOMI_ENABLE_KUDA)
    cudaMemGetInfo(&vram_after_release, &vram_total);
#elif defined(GUOMI_ENABLE_CANN)
    (void)aclrtGetMemInfo(ACL_HBM_MEM, &vram_after_release, &vram_total);
#endif
    for (int c = 0; c < 16; ++c) {
        GpuWorkspace churn_ws;
        std::vector<uint8_t> b3(512 * 32), b4(131072), b2(64), b9(32);
        if (!run_cycle(churn_ws, b3, b4, b2, b9)) {
            std::fprintf(stderr, "FAIL: Workspace create/destroy churn failed on iter %d!\n", c);
            return 1;
        }
    }
    size_t vram_after_churn = 0;
#if defined(GUOMI_ENABLE_CUDA) || defined(GUOMI_ENABLE_MACA) || defined(GUOMI_ENABLE_KUDA)
    cudaMemGetInfo(&vram_after_churn, &vram_total);
#elif defined(GUOMI_ENABLE_CANN)
    (void)aclrtGetMemInfo(ACL_HBM_MEM, &vram_after_churn, &vram_total);
#endif
    long long churn_drop_bytes = (vram_after_release > vram_after_churn)
                                 ? (long long)(vram_after_release - vram_after_churn)
                                 : 0LL;

    double p50 = 0.0, p95 = 0.0, p99 = 0.0;
    percentiles(cycle_us, p50, p95, p99);

    std::printf("=== OpenSMX v%d.%d.%d Multi-Stream Stability Soak Report ===\n",
                OPENSMX_VERSION_MAJOR, OPENSMX_VERSION_MINOR, OPENSMX_VERSION_PATCH);
    std::printf("  Duration                  : %.2f s (%d concurrent workspaces/streams)\n", elapsed_s, num_streams);
    std::printf("  Completed cycles          : %llu (SM3+SM4+SM2+SM9 verified every cycle)\n",
                (unsigned long long)total_cycles.load());
    std::printf("  Cycle latency (us)        : p50=%.1f | p95=%.1f | p99=%.1f\n", p50, p95, p99);
    std::printf("  Steady-state pool allocs  : %zu (reuse_hits=%zu, sm9_mpk_hits=%zu)\n",
                steady_alloc_delta, total_reuse_hits, total_mpk_hits);
    std::printf("  Sampled VRAM net drop     : %lld bytes (free start=%.1f MiB, end=%.1f MiB)\n",
                vram_leak_bytes, vram_free_start / 1048576.0, vram_free_end / 1048576.0);
    std::printf("  Create/destroy churn drop : %lld bytes (16 fresh workspace lifecycles)\n",
                churn_drop_bytes);

    if (failed.load()) {
        std::fprintf(stderr, "FAIL: One or more soak workers encountered an execution or verification error!\n");
        return 1;
    }
    if (total_cycles.load() == 0) {
        std::fprintf(stderr, "FAIL: Zero cycles completed!\n");
        return 1;
    }
    if (steady_alloc_delta != 0) {
        std::fprintf(stderr, "FAIL: Steady-state workspace allocation leak detected (%zu extra allocs)!\n",
                     steady_alloc_delta);
        return 1;
    }
    if (vram_leak_bytes > (4LL << 20) || churn_drop_bytes > (4LL << 20)) {
        std::fprintf(stderr, "FAIL: Sampled VRAM drop exceeded threshold (steady=%lld B, churn=%lld B)!\n",
                     vram_leak_bytes, churn_drop_bytes);
        return 1;
    }

    std::printf("[Soak] STABILITY & STEADY-STATE POOL VERIFICATION : PASS\n");
    return 0;
}
