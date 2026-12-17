#include "guomi_gpu/sm4.h"
#include "backends/cann/sm4/sm4_cann_internal.h"
#include "core/bench_drivers.h"
#include "core/bench_utils.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm4 {

bool verify_sm4_cuda(bool verbose) {
    if (!cann::ensure_init()) return false;
    const void* d_tab = cann_impl::get_sm4_device_tables();
    if (!d_tab) return false;

    const uint8_t key[16]   = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t pt[16]    = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t exp1[16]  = {0x68,0x1e,0xdf,0x34,0xd2,0x06,0x96,0x5e,0x86,0xb3,0xe9,0x4f,0x53,0x6e,0x42,0x46};
    const uint8_t exp1m[16] = {0x59,0x52,0x98,0xc7,0xc6,0xfd,0x27,0x1f,0x04,0x02,0xf8,0x04,0xc3,0x3d,0x3f,0x66};
    uint32_t rk[32];
    sm4_set_key_cpu(key, rk, false);

    uint8_t cpu_ct[16] = {};
    sm4_ecb_block_cpu(pt, cpu_ct, rk);
    uint8_t npu_ct[16] = {};
    bool ok_ecb_call = sm4_ecb_crypt_cuda(key, pt, npu_ct, 16, false);
    bool ok1 = ok_ecb_call && (std::memcmp(npu_ct, exp1, 16) == 0) && (std::memcmp(cpu_ct, exp1, 16) == 0);

    // 1,000,000-iteration GM/T 0002-2016 Appendix A.2 on NPU
    bool ok1m = false;
    {
        cann::CannBuffer<uint8_t> d_blk;
        cann::CannBuffer<uint32_t> d_rk(true);
        GUOMI_CANN_CHECK(d_blk.alloc(64));
        GUOMI_CANN_CHECK(d_rk.alloc(32));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_blk.get(), 64, pt, 16, ACL_MEMCPY_HOST_TO_DEVICE));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_rk.get(), d_rk.bytes, rk, sizeof(rk), ACL_MEMCPY_HOST_TO_DEVICE));
        aclrtStream s = nullptr;
        GUOMI_CANN_CHECK(aclrtCreateStream(&s));
        cann_impl::launch_sm4_ecb_1m(d_blk.get(), d_rk.get(), d_tab, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
        (void)aclrtDestroyStream(s);
        uint8_t got1m[16] = {};
        GUOMI_CANN_CHECK(aclrtMemcpy(got1m, 16, d_blk.get(), 16, ACL_MEMCPY_DEVICE_TO_HOST));
        ok1m = (std::memcmp(got1m, exp1m, 16) == 0);
    }

    // Verify full 4096-block vector path + tail blocks (N = 4096 + 128 = 4224 blocks) for BOTH ECB and CTR!
    const size_t VBLKS = 4224;
    std::vector<uint8_t> h_pt(VBLKS * 16), h_ecb_ct(VBLKS * 16), h_ecb_dec(VBLKS * 16);
    std::vector<uint8_t> h_ctr_ct(VBLKS * 16), h_ctr_dec(VBLKS * 16);
    for (size_t i = 0; i < h_pt.size(); ++i) h_pt[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);

    bool ok_ecb_vec = sm4_ecb_crypt_cuda(key, h_pt.data(), h_ecb_ct.data(), h_pt.size(), false)
                   && sm4_ecb_crypt_cuda(key, h_ecb_ct.data(), h_ecb_dec.data(), h_pt.size(), true)
                   && (std::memcmp(h_pt.data(), h_ecb_dec.data(), h_pt.size()) == 0);
    for (size_t b = 0; b < VBLKS && ok_ecb_vec; ++b) {
        uint8_t ref[16];
        sm4_ecb_block_cpu(h_pt.data() + b * 16, ref, rk);
        if (std::memcmp(ref, h_ecb_ct.data() + b * 16, 16) != 0) ok_ecb_vec = false;
    }

    Sm4CtrState st_enc{}, st_dec{};
    sm4_ctr_init(st_enc, key, pt, CtrMode::CTR128);
    sm4_ctr_init(st_dec, key, pt, CtrMode::CTR128);
    bool ok_ctr_vec = sm4_ctr_crypt_cuda(st_enc, h_pt.data(), h_ctr_ct.data(), h_pt.size())
                   && sm4_ctr_crypt_cuda(st_dec, h_ctr_ct.data(), h_ctr_dec.data(), h_pt.size())
                   && (std::memcmp(h_pt.data(), h_ctr_dec.data(), h_pt.size()) == 0);
    {
        std::vector<uint8_t> h_ctr_ref(h_pt.size());
        Sm4CtrState st_ref{};
        sm4_ctr_init(st_ref, key, pt, CtrMode::CTR128);
        sm4_ctr_crypt_cpu(st_ref, h_pt.data(), h_ctr_ref.data(), h_pt.size());
        if (std::memcmp(h_ctr_ct.data(), h_ctr_ref.data(), h_pt.size()) != 0) ok_ctr_vec = false;
    }

    // Verify arbitrary byte lengths (0..65 + 70000B crossing 4096-blk + wraparound!) + CTR128/CTR32 + exhaustion
    bool ok_ctr_api = true;
    {
        const size_t lens[] = {0, 1, 15, 16, 17, 31, 32, 33, 65, 65553};
        const uint8_t iv_wrap[16] = {0,1,2,3,4,5,6,7,8,9,10,11,0xFF,0xFF,0xFF,0xFE};
        for (CtrMode mode : {CtrMode::CTR128, CtrMode::CTR32}) {
            for (size_t L : lens) {
                std::vector<uint8_t> p(L), ct1(L), ct2(L), dec(L), ref(L);
                for (size_t i = 0; i < L; ++i) p[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
                Sm4CtrState sr{}, s1{}, s2{}, sd{};
                sm4_ctr_init(sr, key, iv_wrap, mode);
                sm4_ctr_init(s1, key, iv_wrap, mode);
                sm4_ctr_init(s2, key, iv_wrap, mode);
                sm4_ctr_init(sd, key, iv_wrap, mode);
                ok_ctr_api &= (sm4_ctr_crypt_cpu(sr, p.data(), ref.data(), L) == Status::Ok);
                ok_ctr_api &= sm4_ctr_crypt_cuda(s1, p.data(), ct1.data(), L);
                size_t pos = 0;
                const size_t cuts[] = {3, 14, 1, 65536, 100};
                for (size_t c : cuts) {
                    if (pos >= L) break;
                    size_t take = std::min(c, L - pos);
                    ok_ctr_api &= sm4_ctr_crypt_cuda(s2, p.data() + pos, ct2.data() + pos, take);
                    pos += take;
                }
                ok_ctr_api &= sm4_ctr_crypt_cuda(sd, ct1.data(), dec.data(), L);
                if (L > 0) {
                    if (std::memcmp(ct1.data(), ref.data(), L) != 0) ok_ctr_api = false;
                    if (std::memcmp(ct1.data(), ct2.data(), L) != 0) ok_ctr_api = false;
                    if (std::memcmp(dec.data(), p.data(), L) != 0) ok_ctr_api = false;
                }
            }
        }
        // CTR32 exhaustion check (atomic failure contract)
        Sm4CtrState sex{};
        sm4_ctr_init(sex, key, iv_wrap, CtrMode::CTR32);
        sex.blocks_processed = (1ULL << 32) - 1ULL;
        uint8_t b32[32] = {1,2,3}, o32[32] = {};
        if (sm4_ctr_crypt_cuda(sex, b32, o32, 32, false)) ok_ctr_api = false;
        if (!sm4_ctr_crypt_cuda(sex, b32, o32, 32, true)) ok_ctr_api = false;
    }

    if (verbose) {
        printf("[SM4 Verify] GM/T 0002-2016 Appendix A.1 (1-iter)      : %s\n", ok1 ? "PASS" : "FAIL");
        printf("[SM4 Verify] GM/T 0002-2016 Appendix A.2 (1,000,000x)  : %s\n", ok1m ? "PASS" : "FAIL");
        printf("[SM4 Verify] Ascend T4-Gather ECB (4224 blks == CPU)   : %s\n", ok_ecb_vec ? "PASS" : "FAIL");
        printf("[SM4 Verify] Ascend T4-Gather CTR (4224 blks == CPU)   : %s\n", ok_ctr_vec ? "PASS" : "FAIL");
        printf("[SM4 Verify] CTR128/CTR32 Streaming + Wrap + Exhaust   : %s\n", ok_ctr_api ? "PASS" : "FAIL");
    }
    return ok1 && ok1m && ok_ecb_vec && ok_ctr_vec && ok_ctr_api;
}

void run_sm4_benchmark(int runs) {
    if (!cann::ensure_init()) return;
    const void* d_tab = cann_impl::get_sm4_device_tables();
    GpuHwInfo hw = query_gpu_hw_info();
    const int n_cores = cann::aiv_core_count();

    printf("\n=== SM4 Ascend CANN Benchmarks on %s (%d AIV cores) ===\n", hw.name, n_cores);

    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    uint32_t rk[32];
    sm4_set_key_cpu(key, rk, false);

    // 256 MiB working set (> 192 MiB L2 cache on Ascend 910B2!)
    const uint64_t n_blocks = 16ULL * 1024ULL * 1024ULL; // 16M blocks = 256 MiB
    const size_t total_bytes = (size_t)n_blocks * 16u;

    cann::CannBuffer<uint32_t> d_rk(true);
    cann::CannBuffer<uint8_t> d_in, d_out;
    GUOMI_CANN_CHECK(d_rk.alloc(32));
    GUOMI_CANN_CHECK(d_in.alloc(total_bytes));
    GUOMI_CANN_CHECK(d_out.alloc(total_bytes));
    GUOMI_CANN_CHECK(aclrtMemcpy(d_rk.get(), d_rk.bytes, rk, sizeof(rk), ACL_MEMCPY_HOST_TO_DEVICE));

    aclrtStream s = nullptr;
    GUOMI_CANN_CHECK(aclrtCreateStream(&s));
    cann_impl::launch_sm4_fill_random(d_in.get(), total_bytes / 4, 0x534D3431u, n_cores, s);
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

    // 1. SM4-CTR (256 MiB)
    auto r_ctr = cann::run_cann_benchmark("SM4-CTR T4-Gather (256 MiB)", n_blocks, (double)total_bytes,
        [&](aclrtStream st) {
            cann_impl::launch_sm4_ctr(d_in.get(), d_out.get(), d_rk.get(), d_tab,
                                      0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u,
                                      0u, n_blocks, n_cores, st);
        }, 5, runs, s);
    printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ctr.name.c_str(), r_ctr.mean_ms, r_ctr.median_ms, r_ctr.p95_ms,
           r_ctr.throughput_gbps, r_ctr.throughput_gbps / 8.0, r_ctr.cv_pct);

    // Post-benchmark spot verification against CPU reference
    {
        const uint64_t idx_list[] = {0, 1, 4095, 4096, n_blocks / 2, n_blocks - 1};
        bool ok = true;
        size_t ok_cnt = 0;
        for (uint64_t bi : idx_list) {
            uint8_t pt[16], got[16], iv[16], ks[16];
            GUOMI_CANN_CHECK(aclrtMemcpy(pt, 16, d_in.get() + bi * 16, 16, ACL_MEMCPY_DEVICE_TO_HOST));
            GUOMI_CANN_CHECK(aclrtMemcpy(got, 16, d_out.get() + bi * 16, 16, ACL_MEMCPY_DEVICE_TO_HOST));
            uint32_t ivw[4] = {0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u};
            uint64_t s3 = (uint64_t)ivw[3] + bi;
            ivw[3] = (uint32_t)s3;
            uint64_t s2 = (uint64_t)ivw[2] + (s3 >> 32);
            ivw[2] = (uint32_t)s2;
            for (int w = 0; w < 4; ++w) {
                iv[4*w+0] = (uint8_t)(ivw[w] >> 24); iv[4*w+1] = (uint8_t)(ivw[w] >> 16);
                iv[4*w+2] = (uint8_t)(ivw[w] >> 8);  iv[4*w+3] = (uint8_t)ivw[w];
            }
            sm4_ecb_block_cpu(iv, ks, rk);
            uint8_t exp[16];
            for (int j = 0; j < 16; ++j) exp[j] = pt[j] ^ ks[j];
            if (std::memcmp(exp, got, 16) != 0) ok = false; else ++ok_cnt;
        }
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM4"; rec.operation = "SM4-CTR"; rec.kernel_path = "AscendC-T4-Gather-4096";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)n_blocks; rec.n_unique = (size_t)n_blocks;
        rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.payload_bytes = total_bytes;
        rec.verified = ok; rec.res = r_ctr;
        (void)append_bench_jsonl(rec);
        if (!ok) { fprintf(stderr, "FATAL: SM4-CTR post-bench verify FAILED!\n"); exit(1); }
    }

    // 2. SM4-ECB (256 MiB)
    auto r_ecb = cann::run_cann_benchmark("SM4-ECB T4-Gather (256 MiB)", n_blocks, (double)total_bytes,
        [&](aclrtStream st) {
            cann_impl::launch_sm4_ecb(d_in.get(), d_out.get(), d_rk.get(), d_tab,
                                      n_blocks, n_cores, st);
        }, 5, runs, s);
    printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ecb.name.c_str(), r_ecb.mean_ms, r_ecb.median_ms, r_ecb.p95_ms,
           r_ecb.throughput_gbps, r_ecb.throughput_gbps / 8.0, r_ecb.cv_pct);

    {
        const uint64_t idx_list[] = {0, 1, 4095, 4096, n_blocks / 2, n_blocks - 1};
        bool ok = true;
        size_t ok_cnt = 0;
        for (uint64_t bi : idx_list) {
            uint8_t pt[16], got[16], exp[16];
            GUOMI_CANN_CHECK(aclrtMemcpy(pt, 16, d_in.get() + bi * 16, 16, ACL_MEMCPY_DEVICE_TO_HOST));
            GUOMI_CANN_CHECK(aclrtMemcpy(got, 16, d_out.get() + bi * 16, 16, ACL_MEMCPY_DEVICE_TO_HOST));
            sm4_ecb_block_cpu(pt, exp, rk);
            if (std::memcmp(exp, got, 16) != 0) ok = false; else ++ok_cnt;
        }
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM4"; rec.operation = "SM4-ECB"; rec.kernel_path = "AscendC-T4-Gather-4096";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)n_blocks; rec.n_unique = (size_t)n_blocks;
        rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.payload_bytes = total_bytes;
        rec.verified = ok; rec.res = r_ecb;
        (void)append_bench_jsonl(rec);
        if (!ok) { fprintf(stderr, "FATAL: SM4-ECB post-bench verify FAILED!\n"); exit(1); }
    }

    (void)aclrtDestroyStream(s);
}

} // namespace sm4
} // namespace guomi
