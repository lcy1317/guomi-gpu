#include "guomi_gpu/sm4.h"
#include "backends/cann/sm4/sm4_cann_internal.h"
#include "core/bench_drivers.h"
#include "core/bench_utils.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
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

    // Verify SM4-GCM (GB/T 36624 / RFC 8998): single-stream (small + 512 KiB vector + tamper + non-12B IV) + batch (uniform 600x1024B + var + RUP tamper)
    bool ok_gcm = true;
    {
        // RFC 8998 Appendix A.1 SM4-GCM official vector
        const uint8_t rfc_key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
        const uint8_t rfc_iv[12]  = {0x00,0x00,0x12,0x34,0x56,0x78,0x00,0x00,0x00,0x00,0xab,0xcd};
        const uint8_t rfc_aad[20] = {0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xab,0xad,0xda,0xd2};
        const uint8_t rfc_pt[64]  = {
            0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,
            0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,
            0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
            0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa
        };
        const uint8_t rfc_ct[64]  = {
            0x17,0xf3,0x99,0xf0,0x8c,0x67,0xd5,0xee,0x19,0xd0,0xdc,0x99,0x69,0xc4,0xbb,0x7d,
            0x5f,0xd4,0x6f,0xd3,0x75,0x64,0x89,0x06,0x91,0x57,0xb2,0x82,0xbb,0x20,0x07,0x35,
            0xd8,0x27,0x10,0xca,0x5c,0x22,0xf0,0xcc,0xfa,0x7c,0xbf,0x93,0xd4,0x96,0xac,0x15,
            0xa5,0x68,0x34,0xcb,0xcf,0x98,0xc3,0x97,0xb4,0x02,0x4a,0x26,0x91,0x23,0x3b,0x8d
        };
        const uint8_t rfc_tag[16] = {
            0x83,0xde,0x35,0x41,0xe4,0xc2,0xb5,0x81,0x77,0xe0,0x65,0xa9,0xbf,0x7b,0x62,0xec
        };
        uint8_t ct[64] = {}, dec[64] = {}, tag[16] = {};
        ok_gcm &= sm4_gcm_encrypt_cuda(rfc_key, rfc_iv, 12, rfc_aad, 20, rfc_pt, ct, 64, tag, 16);
        ok_gcm &= (std::memcmp(ct, rfc_ct, 64) == 0 && std::memcmp(tag, rfc_tag, 16) == 0);
        ok_gcm &= sm4_gcm_decrypt_cuda(rfc_key, rfc_iv, 12, rfc_aad, 20, ct, dec, 64, tag, 16);
        ok_gcm &= (std::memcmp(dec, rfc_pt, 64) == 0);

        // Large single-stream (512 KiB + 7B tail -> crosses GHASH_L=2048 vector tiles + tail + atomic decrypt!)
        const size_t GL = 512u * 1024u + 7u;
        std::vector<uint8_t> gpt(GL), gct(GL), gct_ref(GL), gdec(GL, 0xA5);
        for (size_t i = 0; i < GL; ++i) gpt[i] = (uint8_t)((i * 59u + 17u) ^ (i >> 7));
        uint8_t gtag[16] = {}, gtag_ref[16] = {};
        ok_gcm &= (sm4_gcm_encrypt_cpu(rfc_key, rfc_iv, 12, rfc_aad, 20, gpt.data(), gct_ref.data(), GL, gtag_ref, 16) == Status::Ok);
        ok_gcm &= sm4_gcm_encrypt_cuda(rfc_key, rfc_iv, 12, rfc_aad, 20, gpt.data(), gct.data(), GL, gtag, 16);
        ok_gcm &= (std::memcmp(gct.data(), gct_ref.data(), GL) == 0 && std::memcmp(gtag, gtag_ref, 16) == 0);
        // Tamper test: atomic decrypt must NOT modify gdec!
        uint8_t bad_tag[16]; std::memcpy(bad_tag, gtag, 16); bad_tag[7] ^= 0x01u;
        if (sm4_gcm_decrypt_cuda(rfc_key, rfc_iv, 12, rfc_aad, 20, gct.data(), gdec.data(), GL, bad_tag, 16)) ok_gcm = false;
        if (gdec[0] != 0xA5 || gdec[GL - 1] != 0xA5) ok_gcm = false;
        ok_gcm &= sm4_gcm_decrypt_cuda(rfc_key, rfc_iv, 12, rfc_aad, 20, gct.data(), gdec.data(), GL, gtag, 16);
        ok_gcm &= (std::memcmp(gdec.data(), gpt.data(), GL) == 0);

        // Batched multi-key uniform (600 x 1024B crossing GB_L=256 tiles + scalar tail + RUP tamper!)
        const size_t BN = 600, BL = 1024, BA = 16;
        std::vector<uint8_t> bk(BN * 16), bi(BN * 12), ba(BN * BA), bp(BN * BL), bc(BN * BL), bd(BN * BL), bt(BN * 16), bv(BN, 0);
        std::vector<size_t> bao(BN), bal(BN, BA), bmo(BN), bml(BN, BL);
        for (size_t i = 0; i < bk.size(); ++i) bk[i] = (uint8_t)((i * 23u + 5u) & 0xFFu);
        for (size_t i = 0; i < bi.size(); ++i) bi[i] = (uint8_t)((i * 31u + 11u) & 0xFFu);
        for (size_t i = 0; i < ba.size(); ++i) ba[i] = (uint8_t)((i * 17u + 3u) & 0xFFu);
        for (size_t i = 0; i < bp.size(); ++i) bp[i] = (uint8_t)((i * 43u + 19u) & 0xFFu);
        for (size_t i = 0; i < BN; ++i) { bao[i] = i * BA; bmo[i] = i * BL; }
        ok_gcm &= sm4_gcm_encrypt_batch_cuda(bk.data(), bi.data(), ba.data(), bao.data(), bal.data(),
                                             bp.data(), bc.data(), bmo.data(), bml.data(), bt.data(), 16, BN);
        for (size_t idx : {size_t(0), size_t(1), size_t(255), size_t(256), BN - 1}) {
            std::vector<uint8_t> rc(BL); uint8_t rt[16];
            sm4_gcm_encrypt_cpu(bk.data() + idx * 16, bi.data() + idx * 12, 12,
                                ba.data() + idx * BA, BA, bp.data() + idx * BL, rc.data(), BL, rt, 16);
            if (std::memcmp(rc.data(), bc.data() + idx * BL, BL) != 0 || std::memcmp(rt, bt.data() + idx * 16, 16) != 0)
                ok_gcm = false;
        }
        // Tamper message 3 and 599 -> RUP-safe decrypt must zero those plaintexts and return valid=0!
        bt[3 * 16 + 0] ^= 0x80u;
        bt[(BN - 1) * 16 + 15] ^= 0x01u;
        ok_gcm &= sm4_gcm_decrypt_batch_cuda(bk.data(), bi.data(), ba.data(), bao.data(), bal.data(),
                                             bc.data(), bd.data(), bmo.data(), bml.data(), bt.data(), 16, bv.data(), BN);
        for (size_t i = 0; i < BN && ok_gcm; ++i) {
            if (i == 3 || i == BN - 1) {
                if (bv[i] != 0u) ok_gcm = false;
                for (size_t j = 0; j < BL; ++j) if (bd[i * BL + j] != 0u) ok_gcm = false;
            } else {
                if (bv[i] != 1u || std::memcmp(bd.data() + i * BL, bp.data() + i * BL, BL) != 0) ok_gcm = false;
            }
        }
    }

    if (verbose) {
        printf("[SM4 Verify] GM/T 0002-2016 Appendix A.1 (1-iter)      : %s\n", ok1 ? "PASS" : "FAIL");
        printf("[SM4 Verify] GM/T 0002-2016 Appendix A.2 (1,000,000x)  : %s\n", ok1m ? "PASS" : "FAIL");
        printf("[SM4 Verify] Ascend T4-Gather ECB (4224 blks == CPU)   : %s\n", ok_ecb_vec ? "PASS" : "FAIL");
        printf("[SM4 Verify] Ascend T4-Gather CTR (4224 blks == CPU)   : %s\n", ok_ctr_vec ? "PASS" : "FAIL");
        printf("[SM4 Verify] CTR128/CTR32 Streaming + Wrap + Exhaust   : %s\n", ok_ctr_api ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-GCM Single + Batch + RUP (GB/T 36624) : %s\n", ok_gcm ? "PASS" : "FAIL");
    }
    return ok1 && ok1m && ok_ecb_vec && ok_ctr_vec && ok_ctr_api && ok_gcm;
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
        rec.tier = "T1"; rec.family = "SM4"; rec.operation = "SM4-CTR"; rec.kernel_path = "AscendC-T4-Gather-5632";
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
        rec.tier = "T1"; rec.family = "SM4"; rec.operation = "SM4-ECB"; rec.kernel_path = "AscendC-T4-Gather-5632";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)n_blocks; rec.n_unique = (size_t)n_blocks;
        rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.payload_bytes = total_bytes;
        rec.verified = ok; rec.res = r_ecb;
        (void)append_bench_jsonl(rec);
        if (!ok) { fprintf(stderr, "FATAL: SM4-ECB post-bench verify FAILED!\n"); exit(1); }
    }

    // 3. SM4-GCM Single-Stream (AEAD, 256 MiB > 192 MiB L2)
    {
        auto bswap32_l = [](uint32_t x) {
            return ((x & 0x000000FFu) << 24) | ((x & 0x0000FF00u) << 8) |
                   ((x & 0x00FF0000u) >> 8)  | ((x & 0xFF000000u) >> 24);
        };
        auto ld_be = [](const uint8_t* p) -> uint32_t {
            return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
        };
        auto gf_mul = [](const uint32_t X[4], const uint32_t Y[4], uint32_t out[4]) {
            uint32_t Z[4] = {0,0,0,0}, V[4] = {Y[0],Y[1],Y[2],Y[3]};
            for (int i = 0; i < 128; ++i) {
                if ((X[i >> 5] >> (31 - (i & 31))) & 1u) { Z[0]^=V[0]; Z[1]^=V[1]; Z[2]^=V[2]; Z[3]^=V[3]; }
                uint32_t lsb = V[3] & 1u;
                V[3]=(V[3]>>1)|(V[2]<<31); V[2]=(V[2]>>1)|(V[1]<<31); V[1]=(V[1]>>1)|(V[0]<<31);
                V[0]=(V[0]>>1)^(lsb ? 0xE1000000u : 0u);
            }
            out[0]=Z[0]; out[1]=Z[1]; out[2]=Z[2]; out[3]=Z[3];
        };
        uint8_t z16[16] = {0}, hb[16] = {0};
        sm4_ecb_block_cpu(z16, hb, rk);
        uint32_t H[4] = {ld_be(hb), ld_be(hb+4), ld_be(hb+8), ld_be(hb+12)};
        uint32_t HL[4] = {0x80000000u, 0, 0, 0}, base[4] = {H[0],H[1],H[2],H[3]};
        uint64_t exp = cann_impl::SM4_GHASH_VEC_L;
        while (exp) {
            uint32_t tmp[4];
            if (exp & 1ULL) { gf_mul(HL, base, tmp); std::memcpy(HL, tmp, 16); }
            exp >>= 1;
            if (exp) { gf_mul(base, base, tmp); std::memcpy(base, tmp, 16); }
        }
        auto mk_tab = [&](const uint32_t K[4], std::vector<uint32_t>& out) {
            out.assign(16384u, 0u);
            for (int b = 0; b < 16; ++b) {
                uint32_t bs[8][4];
                for (int bit = 0; bit < 8; ++bit) {
                    uint8_t blk[16] = {0}; blk[b] = (uint8_t)(1u << bit);
                    uint32_t xb[4] = {ld_be(blk), ld_be(blk+4), ld_be(blk+8), ld_be(blk+12)}, pb[4];
                    gf_mul(xb, K, pb);
                    for (int w = 0; w < 4; ++w) bs[bit][w] = bswap32_l(pb[w]);
                }
                for (int bit = 0; bit < 8; ++bit) {
                    int step = 1 << bit;
                    for (int v = 0; v < step; ++v)
                        for (int w = 0; w < 4; ++w)
                            out[b * 1024 + w * 256 + step + v] = out[b * 1024 + w * 256 + v] ^ bs[bit][w];
                }
            }
        };
        std::vector<uint32_t> h_thl, h_th1;
        mk_tab(HL, h_thl); mk_tab(H, h_th1);
        cann::CannBuffer<uint32_t> d_thl(true), d_th1(true);
        cann::CannBuffer<uint8_t> d_part;
        GUOMI_CANN_CHECK(d_thl.alloc(16384u));
        GUOMI_CANN_CHECK(d_th1.alloc(16384u));
        GUOMI_CANN_CHECK(d_part.alloc((size_t)n_cores * 32u));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_thl.get(), d_thl.bytes, h_thl.data(), d_thl.bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_th1.get(), d_th1.bytes, h_th1.data(), d_th1.bytes, ACL_MEMCPY_HOST_TO_DEVICE));

        auto r_gcm = cann::run_cann_benchmark("SM4-GCM Single-Stream (256 MiB)", n_blocks, (double)total_bytes,
            [&](aclrtStream st) {
                cann_impl::launch_sm4_ctr(d_in.get(), d_out.get(), d_rk.get(), d_tab,
                                          0x00001234u, 0x56780000u, 0x0000abcdu, 2u,
                                          1u, n_blocks, n_cores, st);
                cann_impl::launch_sm4_ghash_vec(d_out.get(), d_thl.get(), d_th1.get(),
                                                d_part.get(), n_blocks, (uint32_t)n_cores, st);
            }, 5, runs, s);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
               r_gcm.name.c_str(), r_gcm.mean_ms, r_gcm.median_ms, r_gcm.p95_ms,
               r_gcm.throughput_gbps, r_gcm.throughput_gbps / 8.0, r_gcm.cv_pct);

        // Full 100% CPU reference verification directly on the timed 256 MiB d_out + d_part buffers + tamper rejection
        std::vector<uint8_t> h_part((size_t)n_cores * 32u);
        std::vector<uint8_t> h_pt(total_bytes), h_ct(total_bytes), h_dec(total_bytes);
        GUOMI_CANN_CHECK(aclrtMemcpy(h_part.data(), h_part.size(), d_part.get(), h_part.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_pt.data(),   total_bytes,   d_in.get(),   total_bytes,   ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_ct.data(),   total_bytes,   d_out.get(),  total_bytes,   ACL_MEMCPY_DEVICE_TO_HOST));

        auto gf_pow = [&](const uint32_t B[4], uint64_t e, uint32_t out[4]) {
            uint32_t acc[4] = {0x80000000u, 0, 0, 0}, cur[4] = {B[0], B[1], B[2], B[3]};
            while (e) {
                uint32_t tmp[4];
                if (e & 1ULL) { gf_mul(acc, cur, tmp); std::memcpy(acc, tmp, 16); }
                e >>= 1;
                if (e) { gf_mul(cur, cur, tmp); std::memcpy(cur, tmp, 16); }
            }
            std::memcpy(out, acc, 16);
        };
        uint32_t Y[4] = {0, 0, 0, 0};
        for (uint32_t b = 0; b < (uint32_t)n_cores; ++b) {
            uint64_t cs = (n_blocks * b) / (uint64_t)n_cores;
            uint64_t ce = (n_blocks * (b + 1ULL)) / (uint64_t)n_cores;
            uint64_t nl = ce - cs;
            if (nl == 0ULL) continue;
            uint32_t hp[4], tmp[4];
            gf_pow(H, nl, hp);
            gf_mul(Y, hp, tmp);
            const uint8_t* pb = h_part.data() + (size_t)b * 32u;
            Y[0] = tmp[0] ^ ld_be(pb + 0); Y[1] = tmp[1] ^ ld_be(pb + 4);
            Y[2] = tmp[2] ^ ld_be(pb + 8); Y[3] = tmp[3] ^ ld_be(pb + 12);
        }
        uint64_t cbits = (uint64_t)total_bytes << 3;
        Y[2] ^= (uint32_t)(cbits >> 32);
        Y[3] ^= (uint32_t)cbits;
        uint32_t fin[4];
        gf_mul(Y, H, fin);
        const uint8_t viv[12] = {0,0,0x12,0x34,0x56,0x78,0,0,0,0,0xab,0xcd};
        uint8_t j0[16] = {}, j0_enc[16] = {}, npu_tag[16] = {};
        std::memcpy(j0, viv, 12u);
        j0[15] = 1u;
        sm4_ecb_block_cpu(j0, j0_enc, rk);
        for (int w = 0; w < 4; ++w) {
            uint32_t v = fin[w];
            npu_tag[4 * w + 0] = (uint8_t)((v >> 24) & 0xFFu) ^ j0_enc[4 * w + 0];
            npu_tag[4 * w + 1] = (uint8_t)((v >> 16) & 0xFFu) ^ j0_enc[4 * w + 1];
            npu_tag[4 * w + 2] = (uint8_t)((v >>  8) & 0xFFu) ^ j0_enc[4 * w + 2];
            npu_tag[4 * w + 3] = (uint8_t)((v >>  0) & 0xFFu) ^ j0_enc[4 * w + 3];
        }
        bool ok_full = (sm4_gcm_decrypt_cpu(key, viv, 12u, nullptr, 0u,
                                            h_ct.data(), h_dec.data(), total_bytes, npu_tag, 16u) == Status::Ok)
                    && (std::memcmp(h_dec.data(), h_pt.data(), total_bytes) == 0);
        uint8_t bt[16]; std::memcpy(bt, npu_tag, 16u); bt[0] ^= 0x40u;
        bool ok_tamp = (sm4_gcm_decrypt_cpu(key, viv, 12u, nullptr, 0u,
                                            h_ct.data(), h_dec.data(), total_bytes, bt, 16u) == Status::VerifyFailed);
        bool ok_g = ok_full && ok_tamp;

        BenchLogRecord rec{};
        rec.tier = "T2"; rec.family = "SM4"; rec.operation = "SM4-GCM Single-Stream (AEAD)";
        rec.kernel_path = "AscendC-T4CTR+VecGHASH-2048";
        rec.verify_method = "cpu_ref_full+tamper";
        rec.batch_size = (size_t)n_blocks; rec.n_unique = (size_t)n_blocks;
        rec.n_checked = ok_full ? (size_t)n_blocks : 0u; rec.n_attempted = (size_t)n_blocks; rec.checked_runs = 1;
        rec.payload_bytes = total_bytes;
        rec.tamper_checked = ok_tamp; rec.verified = ok_g; rec.res = r_gcm;
        (void)append_bench_jsonl(rec);
        if (!ok_g) { fprintf(stderr, "FATAL: SM4-GCM Single-Stream full CPU verify FAILED (full=%d, tamper=%d)!\n", ok_full ? 1 : 0, ok_tamp ? 1 : 0); exit(1); }
    }

    // 4. SM4-GCM Batch Multi-Key (48 * 256 * 6 = 73,728 x 1024B = 72 MiB, exact 6 full waves across 48 AIV cores!)
    {
        const uint64_t BN = (uint64_t)n_cores * 256ULL * 6ULL;
        const uint64_t BL = 1024ULL;
        const size_t b_bytes = (size_t)(BN * BL);
        cann::CannBuffer<uint8_t> d_bk(true), d_bi, d_bp, d_bc, d_bt;
        GUOMI_CANN_CHECK(d_bk.alloc((size_t)BN * 16u));
        GUOMI_CANN_CHECK(d_bi.alloc((size_t)BN * 12u));
        GUOMI_CANN_CHECK(d_bp.alloc(b_bytes));
        GUOMI_CANN_CHECK(d_bc.alloc(b_bytes));
        GUOMI_CANN_CHECK(d_bt.alloc((size_t)BN * 16u));
        cann_impl::launch_sm4_fill_random(d_bk.get(), (BN * 16ULL) / 4, 0x47434D31u, n_cores, s);
        cann_impl::launch_sm4_fill_random(d_bi.get(), (BN * 12ULL) / 4, 0x47434D32u, n_cores, s);
        cann_impl::launch_sm4_fill_random(d_bp.get(), b_bytes / 4,      0x47434D33u, n_cores, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

        auto r_gb = cann::run_cann_benchmark("SM4-GCM Batch Multi-Key (72 MiB)", (size_t)BN, (double)b_bytes,
            [&](aclrtStream st) {
                cann_impl::launch_sm4_gcm_batch_uniform(d_bk.get(), d_bi.get(), nullptr, d_bp.get(), d_bc.get(),
                                                        d_bt.get(), nullptr, d_tab, BN, 0ULL, BL, 16u, 0u, n_cores, st);
            }, 5, runs, s);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
               r_gb.name.c_str(), r_gb.mean_ms, r_gb.median_ms, r_gb.p95_ms,
               r_gb.throughput_gbps, r_gb.throughput_gbps / 8.0, r_gb.cv_pct);

        // Full 100% CPU reference verification across all BN packets (ciphertext + tag) + tamper rejection
        std::vector<uint8_t> h_bk((size_t)BN * 16u), h_bi((size_t)BN * 12u);
        std::vector<uint8_t> h_bp(b_bytes), h_bc(b_bytes), h_bt((size_t)BN * 16u);
        GUOMI_CANN_CHECK(aclrtMemcpy(h_bk.data(), h_bk.size(), d_bk.get(), h_bk.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_bi.data(), h_bi.size(), d_bi.get(), h_bi.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_bp.data(), h_bp.size(), d_bp.get(), h_bp.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_bc.data(), h_bc.size(), d_bc.get(), h_bc.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        GUOMI_CANN_CHECK(aclrtMemcpy(h_bt.data(), h_bt.size(), d_bt.get(), h_bt.size(), ACL_MEMCPY_DEVICE_TO_HOST));

        const unsigned n_threads = std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
        std::atomic<size_t> ok_cnt{0};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (unsigned tid = 0; tid < n_threads; ++tid) {
            const size_t beg = ((size_t)BN * tid) / n_threads;
            const size_t end = ((size_t)BN * (tid + 1u)) / n_threads;
            workers.emplace_back([&, beg, end]() {
                std::vector<uint8_t> rc((size_t)BL);
                uint8_t rt[16];
                size_t local_ok = 0;
                for (size_t idx = beg; idx < end; ++idx) {
                    Status est = sm4_gcm_encrypt_cpu(h_bk.data() + idx * 16u,
                                                     h_bi.data() + idx * 12u, 12u,
                                                     nullptr, 0u,
                                                     h_bp.data() + idx * (size_t)BL, rc.data(), (size_t)BL,
                                                     rt, 16u);
                    if (est == Status::Ok &&
                        std::memcmp(h_bc.data() + idx * (size_t)BL, rc.data(), (size_t)BL) == 0 &&
                        std::memcmp(h_bt.data() + idx * 16u, rt, 16u) == 0) {
                        ++local_ok;
                    }
                }
                ok_cnt.fetch_add(local_ok, std::memory_order_relaxed);
            });
        }
        for (auto& th : workers) th.join();

        const size_t checked = ok_cnt.load(std::memory_order_relaxed);
        bool ok_distinct = (BN < 2ULL) || (std::memcmp(h_bt.data(), h_bt.data() + 16u, 16u) != 0);
        std::vector<uint8_t> dec_c((size_t)BL);
        bool ok_tamper = true;
        for (size_t idx : {size_t(0), (size_t)BN - 1u}) {
            uint8_t bad_t[16];
            std::memcpy(bad_t, h_bt.data() + idx * 16u, 16u);
            bad_t[0] ^= 0x01u;
            if (sm4_gcm_decrypt_cpu(h_bk.data() + idx * 16u,
                                    h_bi.data() + idx * 12u, 12u,
                                    nullptr, 0u,
                                    h_bc.data() + idx * (size_t)BL, dec_c.data(), (size_t)BL,
                                    bad_t, 16u) != Status::VerifyFailed) {
                ok_tamper = false;
            }
        }
        bool ok_b = (checked == (size_t)BN) && ok_distinct && ok_tamper;

        BenchLogRecord rec{};
        rec.tier = "T2"; rec.family = "SM4"; rec.operation = "SM4-GCM Batch (1024B)";
        rec.kernel_path = "AscendC-UB-RK32+Shoup4-256L";
        rec.verify_method = "cpu_ref_full+tamper";
        rec.batch_size = (size_t)BN; rec.n_unique = (size_t)BN;
        rec.n_checked = checked; rec.n_attempted = (size_t)BN; rec.checked_runs = 1;
        rec.payload_bytes = b_bytes;
        rec.tamper_checked = ok_tamper; rec.verified = ok_b; rec.res = r_gb;
        (void)append_bench_jsonl(rec);
        if (!ok_b) { fprintf(stderr, "FATAL: SM4-GCM Batch full CPU verify FAILED (%zu/%zu, distinct=%d, tamper=%d)!\n", checked, (size_t)BN, ok_distinct ? 1 : 0, ok_tamper ? 1 : 0); exit(1); }
    }

    (void)aclrtDestroyStream(s);
}

} // namespace sm4
} // namespace guomi
