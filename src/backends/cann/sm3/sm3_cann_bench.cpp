#include "guomi_gpu/sm3.h"
#include "backends/cann/sm3/sm3_cann_internal.h"
#include "core/bench_drivers.h"
#include "core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm3 {

namespace {

inline uint32_t sm3_rotl32_h(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

void sm3_compress_block_host(uint32_t V[8], const uint8_t blk[64]) {
    uint32_t W[68], W1[64];
    for (int i = 0; i < 16; ++i)
        W[i] = ((uint32_t)blk[4*i]<<24)|((uint32_t)blk[4*i+1]<<16)|((uint32_t)blk[4*i+2]<<8)|blk[4*i+3];
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W[j-16] ^ W[j-9] ^ sm3_rotl32_h(W[j-3], 15);
        W[j] = (x ^ sm3_rotl32_h(x, 15) ^ sm3_rotl32_h(x, 23)) ^ sm3_rotl32_h(W[j-13], 7) ^ W[j-6];
    }
    for (int j = 0; j < 64; ++j) W1[j] = W[j] ^ W[j+4];
    uint32_t A=V[0], B=V[1], C=V[2], D=V[3], E=V[4], F=V[5], G=V[6], H=V[7];
    for (int j = 0; j < 64; ++j) {
        uint32_t T = (j < 16) ? sm3_rotl32_h(0x79cc4519u, j) : sm3_rotl32_h(0x7a879d8au, j & 31);
        uint32_t SS1 = sm3_rotl32_h(sm3_rotl32_h(A, 12) + E + T, 7);
        uint32_t SS2 = SS1 ^ sm3_rotl32_h(A, 12);
        uint32_t TT1 = ((j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C))) + D + SS2 + W1[j];
        uint32_t TT2 = ((j < 16) ? (E ^ F ^ G) : ((E & F) | (~E & G))) + H + SS1 + W[j];
        D = C; C = sm3_rotl32_h(B, 9); B = A; A = TT1;
        H = G; G = sm3_rotl32_h(F, 19); F = E; E = TT2 ^ sm3_rotl32_h(TT2, 9) ^ sm3_rotl32_h(TT2, 17);
    }
    V[0]^=A; V[1]^=B; V[2]^=C; V[3]^=D; V[4]^=E; V[5]^=F; V[6]^=G; V[7]^=H;
}

void sm3_v_to_be32(uint8_t out[32], const uint32_t V[8]) {
    for (int i = 0; i < 8; ++i) {
        out[4*i+0] = (uint8_t)(V[i] >> 24); out[4*i+1] = (uint8_t)(V[i] >> 16);
        out[4*i+2] = (uint8_t)(V[i] >> 8);  out[4*i+3] = (uint8_t)(V[i]);
    }
}

} // namespace

bool verify_sm3_cuda(bool verbose) {
    if (!cann::ensure_init()) return false;
    const int n_cores = cann::aiv_core_count();

    // GM/T 0004-2012 Vector 1: "abc"
    const uint8_t m1[3] = {'a', 'b', 'c'};
    const uint8_t exp1[32] = {
        0x66,0xc7,0xf0,0xf4,0x62,0xee,0xed,0xd9,0xd1,0xf2,0xd4,0x6b,0xdc,0x10,0xe4,0xe2,
        0x41,0x67,0xc4,0x87,0x5c,0xf2,0xf7,0xa2,0x29,0x7d,0xa0,0x2b,0x8f,0x4b,0xa8,0xe0
    };
    // GM/T 0004-2012 Vector 2: 16 x "abcd"
    uint8_t m2[64];
    for (int i = 0; i < 16; ++i) std::memcpy(m2 + 4 * i, "abcd", 4);
    const uint8_t exp2[32] = {
        0xde,0xbe,0x9f,0xf9,0x22,0x75,0xb8,0xa1,0x38,0x60,0x48,0x89,0xc1,0x8e,0x5a,0x4d,
        0x6f,0xdb,0x70,0xe5,0x38,0x7e,0x57,0x65,0x29,0x3d,0xcb,0xa3,0x9c,0x0c,0x57,0x32
    };

    uint8_t h_o1[32] = {}, h_o2[32] = {}, cpu_o1[32] = {}, cpu_o2[32] = {};
    size_t z = 0, l1 = 3, l2 = 64;
    bool ok1 = hash_messages_batch_cuda(m1, &z, &l1, h_o1, 1);
    sm3_cpu(m1, 3, cpu_o1);
    ok1 = ok1 && (std::memcmp(h_o1, exp1, 32) == 0) && (std::memcmp(cpu_o1, exp1, 32) == 0);

    bool ok2 = hash_messages_batch_cuda(m2, &z, &l2, h_o2, 1);
    sm3_cpu(m2, 64, cpu_o2);
    ok2 = ok2 && (std::memcmp(h_o2, exp2, 32) == 0) && (std::memcmp(cpu_o2, exp2, 32) == 0);

    // Mixed-length batch + uniform-length vector batch (1100 x 128B crossing 1024-lane tile + tail!)
    const size_t lens[] = {0, 1, 55, 56, 63, 64, 65, 1024, 8192};
    const size_t n_cases = sizeof(lens) / sizeof(lens[0]);
    std::vector<uint8_t> buf;
    std::vector<size_t> offs(n_cases);
    for (size_t i = 0; i < n_cases; ++i) {
        offs[i] = buf.size();
        for (size_t j = 0; j < lens[i]; ++j) buf.push_back((uint8_t)((i * 37u + j * 13u + 7u) & 0xFFu));
    }
    std::vector<uint8_t> npu_dig(n_cases * 32, 0);
    bool ok_batch = hash_messages_batch_cuda(buf.data(), offs.data(), lens, npu_dig.data(), n_cases);
    for (size_t i = 0; i < n_cases && ok_batch; ++i) {
        uint8_t ref[32];
        sm3_cpu(lens[i] ? (buf.data() + offs[i]) : nullptr, lens[i], ref);
        if (std::memcmp(npu_dig.data() + i * 32, ref, 32) != 0) ok_batch = false;
    }
    // Edge API tests + uniform vector batch (1100 x 128B)
    {
        size_t zoff[2] = {123, 456}, zlen[2] = {0, 0};
        uint8_t zdig[64] = {}, ref0[32] = {};
        sm3_cpu(nullptr, 0, ref0);
        ok_batch &= hash_messages_batch_cuda(nullptr, nullptr, nullptr, nullptr, 0);
        ok_batch &= hash_messages_batch_cuda(nullptr, zoff, zlen, zdig, 2);
        ok_batch &= (std::memcmp(zdig, ref0, 32) == 0 && std::memcmp(zdig + 32, ref0, 32) == 0);
        size_t ovf_off = SIZE_MAX - 10, ovf_len = 100;
        ok_batch &= !hash_messages_batch_cuda(buf.data(), &ovf_off, &ovf_len, zdig, 1);

        const size_t NU = 1100, LU = 128;
        std::vector<uint8_t> ubuf(NU * LU), udig(NU * 32, 0);
        std::vector<size_t> uoff(NU), ulen(NU, LU);
        for (size_t i = 0; i < ubuf.size(); ++i) ubuf[i] = (uint8_t)((i * 53u + 11u) & 0xFFu);
        for (size_t i = 0; i < NU; ++i) uoff[i] = i * LU;
        ok_batch &= hash_messages_batch_cuda(ubuf.data(), uoff.data(), ulen.data(), udig.data(), NU);
        for (size_t i : {size_t(0), size_t(1), size_t(1023), size_t(1024), NU - 1}) {
            uint8_t ref[32];
            sm3_cpu(ubuf.data() + i * LU, LU, ref);
            if (std::memcmp(ref, udig.data() + i * 32, 32) != 0) ok_batch = false;
        }
    }

    // Verify Tier-1 64B batch (N = 1024 + 77 = 1101 exercises BOTH 1024-lane vector AND tail!)
    bool ok_t1_64b = true;
    {
        const size_t N64 = 1101;
        std::vector<uint8_t> h_in(N64 * 64), h_out(N64 * 32, 0);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = (uint8_t)((i * 73u + 19u) ^ (i >> 3));
        cann::CannBuffer<uint8_t> d_in, d_out, d_ws;
        uint32_t blks = 1u, sl = 64u;
        GUOMI_CANN_CHECK(d_in.alloc(h_in.size()));
        GUOMI_CANN_CHECK(d_out.alloc(h_out.size()));
        GUOMI_CANN_CHECK(d_ws.alloc(cann_impl::sm3_l2_ws_bytes(N64, n_cores, blks, sl)));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_in.get(), d_in.bytes, h_in.data(), h_in.size(), ACL_MEMCPY_HOST_TO_DEVICE));
        aclrtStream s = nullptr;
        GUOMI_CANN_CHECK(aclrtCreateStream(&s));
        cann_impl::launch_sm3_compress_64b(d_in.get(), d_out.get(), d_ws.get(), N64, n_cores, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));
        (void)aclrtDestroyStream(s);
        GUOMI_CANN_CHECK(aclrtMemcpy(h_out.data(), h_out.size(), d_out.get(), h_out.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t i = 0; i < N64 && ok_t1_64b; ++i) {
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            sm3_compress_block_host(V, h_in.data() + i * 64);
            uint8_t ref[32]; sm3_v_to_be32(ref, V);
            if (std::memcmp(ref, h_out.data() + i * 32, 32) != 0) ok_t1_64b = false;
        }
    }

    // Verify Tier-1 Multi-Block SoA (NS = 1024 + 96 = 1120 streams x 4 blocks!)
    bool ok_t1_mb = true;
    {
        const uint32_t NS = 1120, BPM = 4;
        std::vector<uint8_t> h_msgs((size_t)NS * BPM * 64);
        for (size_t i = 0; i < h_msgs.size(); ++i) h_msgs[i] = (uint8_t)((i * 41u + 29u) ^ (i >> 5));
        std::vector<uint32_t> h_soa((size_t)BPM * 16u * NS);
        for (uint32_t s = 0; s < NS; ++s) {
            for (uint32_t b = 0; b < BPM; ++b) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(h_msgs.data() + ((size_t)s * BPM + b) * 64u);
                for (uint32_t w = 0; w < 16u; ++w) {
                    h_soa[((size_t)b * 16u + w) * NS + s] = src[w];
                }
            }
        }
        cann::CannBuffer<uint32_t> d_in, d_out;
        cann::CannBuffer<uint8_t> d_ws;
        uint32_t blks = 1u, sl = 64u;
        GUOMI_CANN_CHECK(d_in.alloc(h_soa.size()));
        GUOMI_CANN_CHECK(d_out.alloc((size_t)8u * NS));
        GUOMI_CANN_CHECK(d_ws.alloc(cann_impl::sm3_l2_ws_bytes(NS, n_cores, blks, sl)));
        GUOMI_CANN_CHECK(aclrtMemcpy(d_in.get(), d_in.bytes, h_soa.data(), h_soa.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
        aclrtStream st = nullptr;
        GUOMI_CANN_CHECK(aclrtCreateStream(&st));
        cann_impl::launch_sm3_multiblock_soa(d_in.get(), d_out.get(), d_ws.get(), NS, BPM, n_cores, st);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(st));
        (void)aclrtDestroyStream(st);
        std::vector<uint32_t> h_out((size_t)8u * NS);
        GUOMI_CANN_CHECK(aclrtMemcpy(h_out.data(), h_out.size() * 4, d_out.get(), h_out.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST));
        for (uint32_t s = 0; s < NS && ok_t1_mb; ++s) {
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            for (uint32_t b = 0; b < BPM; ++b)
                sm3_compress_block_host(V, h_msgs.data() + ((size_t)s * BPM + b) * 64u);
            uint8_t ref[32], got[32];
            sm3_v_to_be32(ref, V);
            for (uint32_t w = 0; w < 8u; ++w) {
                std::memcpy(got + w * 4, &h_out[(size_t)w * NS + s], 4);
            }
            if (std::memcmp(ref, got, 32) != 0) ok_t1_mb = false;
        }
    }

    // Verify SM3-HMAC (GB/T 33560-2026): shared-key uniform + mixed + >64B key + multi-key uniform + mixed + edge cases
    bool ok_hmac = true;
    {
        const uint8_t k32[32] = {
            0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,
            0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88,0x99,0xaa,0xbb,0xcc,0xdd,0xee,0xff,0x00
        };
        uint8_t k131[131];
        for (int i = 0; i < 131; ++i) k131[i] = (uint8_t)(i * 7u + 3u);

        // Shared-key uniform vector (1100 x 1024B crossing 1024-lane + tail)
        const size_t NH = 1100, LH = 1024;
        std::vector<uint8_t> hmsgs(NH * LH), hmacs(NH * 32, 0), hkeys(NH * 32);
        std::vector<size_t> hoffs(NH), hlens(NH, LH), hkoffs(NH), hklens(NH, 32);
        for (size_t i = 0; i < hmsgs.size(); ++i) hmsgs[i] = (uint8_t)((i * 31u + 17u) & 0xFFu);
        for (size_t i = 0; i < hkeys.size(); ++i) hkeys[i] = (uint8_t)((i * 47u + 9u) & 0xFFu);
        for (size_t i = 0; i < NH; ++i) { hoffs[i] = i * LH; hkoffs[i] = i * 32; }

        ok_hmac &= hmac_messages_batch_cuda(k32, 32, hmsgs.data(), hoffs.data(), hlens.data(), hmacs.data(), NH);
        for (size_t i : {size_t(0), size_t(1), size_t(63), size_t(64), size_t(1023), size_t(1024), NH - 1}) {
            uint8_t ref[32];
            sm3_hmac_cpu(k32, 32, hmsgs.data() + i * LH, LH, ref);
            if (std::memcmp(ref, hmacs.data() + i * 32, 32) != 0) ok_hmac = false;
        }
        // Long key (>64B) + mixed lengths
        std::vector<uint8_t> mix_macs(n_cases * 32, 0);
        ok_hmac &= hmac_messages_batch_cuda(k131, sizeof(k131), buf.data(), offs.data(), lens, mix_macs.data(), n_cases);
        for (size_t i = 0; i < n_cases && ok_hmac; ++i) {
            uint8_t ref[32];
            sm3_hmac_cpu(k131, sizeof(k131), lens[i] ? (buf.data() + offs[i]) : nullptr, lens[i], ref);
            if (std::memcmp(ref, mix_macs.data() + i * 32, 32) != 0) ok_hmac = false;
        }
        // Multi-key uniform vector (1100 x 32B key, 1024B msg)
        std::fill(hmacs.begin(), hmacs.end(), 0);
        ok_hmac &= hmac_multi_key_batch_cuda(hkeys.data(), hkoffs.data(), hklens.data(),
                                             hmsgs.data(), hoffs.data(), hlens.data(), hmacs.data(), NH);
        for (size_t i : {size_t(0), size_t(1), size_t(63), size_t(64), size_t(1023), size_t(1024), NH - 1}) {
            uint8_t ref[32];
            sm3_hmac_cpu(hkeys.data() + i * 32, 32, hmsgs.data() + i * LH, LH, ref);
            if (std::memcmp(ref, hmacs.data() + i * 32, 32) != 0) ok_hmac = false;
        }
        // Multi-key mixed key lengths (0, 1, 32, 64, 65, 131)
        const size_t mk_klens[] = {0, 1, 16, 32, 64, 65, 131, 32, 13};
        std::vector<uint8_t> mk_kbuf;
        std::vector<size_t> mk_koffs(n_cases);
        for (size_t i = 0; i < n_cases; ++i) {
            mk_koffs[i] = mk_kbuf.size();
            for (size_t j = 0; j < mk_klens[i]; ++j) mk_kbuf.push_back((uint8_t)((i * 19u + j * 11u + 5u) & 0xFFu));
        }
        std::fill(mix_macs.begin(), mix_macs.end(), 0);
        ok_hmac &= hmac_multi_key_batch_cuda(mk_kbuf.data(), mk_koffs.data(), mk_klens,
                                             buf.data(), offs.data(), lens, mix_macs.data(), n_cases);
        for (size_t i = 0; i < n_cases && ok_hmac; ++i) {
            uint8_t ref[32];
            sm3_hmac_cpu(mk_klens[i] ? (mk_kbuf.data() + mk_koffs[i]) : nullptr, mk_klens[i],
                         lens[i] ? (buf.data() + offs[i]) : nullptr, lens[i], ref);
            if (std::memcmp(ref, mix_macs.data() + i * 32, 32) != 0) ok_hmac = false;
        }
    }

    if (verbose) {
        printf("[SM3 Verify] GM/T 0004 Vector 1 (\"abc\")         : %s\n", ok1 ? "PASS" : "FAIL");
        printf("[SM3 Verify] GM/T 0004 Vector 2 (16x\"abcd\")     : %s\n", ok2 ? "PASS" : "FAIL");
        printf("[SM3 Verify] Full-Msg Batch (0..8192B + 1100vec): %s\n", ok_batch ? "PASS" : "FAIL");
        printf("[SM3 Verify] Tier-1 64B Batch == CPU (1101 blks): %s\n", ok_t1_64b ? "PASS" : "FAIL");
        printf("[SM3 Verify] Tier-1 Multi-Blk SoA == CPU(1120x4): %s\n", ok_t1_mb ? "PASS" : "FAIL");
        printf("[SM3 Verify] SM3-HMAC Shared+Multi (GB/T 33560) : %s\n", ok_hmac ? "PASS" : "FAIL");
    }
    return ok1 && ok2 && ok_batch && ok_t1_64b && ok_t1_mb && ok_hmac;
}

void run_sm3_benchmark(int runs) {
    if (!cann::ensure_init()) return;
    const int n_cores = cann::aiv_core_count();
    aclrtStream s = nullptr;
    GUOMI_CANN_CHECK(aclrtCreateStream(&s));

    // Test 1: 64B-block batch (1,048,576 x 64B = 64 MiB)
    {
        const uint64_t n_msgs = 1ULL << 20;
        const size_t bytes64 = (size_t)n_msgs * 64u;
        cann::CannBuffer<uint8_t> d_in, d_out, d_ws;
        uint32_t blks = 1u, sl = 64u;
        GUOMI_CANN_CHECK(d_in.alloc(bytes64));
        GUOMI_CANN_CHECK(d_out.alloc((size_t)n_msgs * 32u));
        GUOMI_CANN_CHECK(d_ws.alloc(cann_impl::sm3_l2_ws_bytes(n_msgs, n_cores, blks, sl)));
        cann_impl::launch_sm3_fill_random(d_in.get(), bytes64 / 4, 0x534D3331u, n_cores, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

        auto r1 = cann::run_cann_benchmark("SM3 64B-block batch (64 MiB)", (size_t)n_msgs, (double)bytes64,
            [&](aclrtStream st) {
                cann_impl::launch_sm3_compress_64b(d_in.get(), d_out.get(), d_ws.get(), n_msgs, n_cores, st);
            }, 5, runs, s);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
               r1.name.c_str(), r1.mean_ms, r1.median_ms, r1.p95_ms,
               r1.throughput_gbps, r1.throughput_gbps / 8.0, r1.throughput_ops / 1e6, r1.cv_pct);

        const uint64_t chk[] = {0, 1, 1023, 1024, n_msgs / 2, n_msgs - 1};
        bool ok = true; size_t ok_cnt = 0;
        for (uint64_t idx : chk) {
            uint8_t blk[64], got[32], ref[32];
            GUOMI_CANN_CHECK(aclrtMemcpy(blk, 64, d_in.get() + idx * 64, 64, ACL_MEMCPY_DEVICE_TO_HOST));
            GUOMI_CANN_CHECK(aclrtMemcpy(got, 32, d_out.get() + idx * 32, 32, ACL_MEMCPY_DEVICE_TO_HOST));
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            sm3_compress_block_host(V, blk);
            sm3_v_to_be32(ref, V);
            if (std::memcmp(ref, got, 32) != 0) ok = false; else ++ok_cnt;
        }
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM3"; rec.operation = "SM3 64B"; rec.kernel_path = "AscendC-L2W-3072L";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)n_msgs; rec.n_unique = (size_t)n_msgs;
        rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.payload_bytes = bytes64;
        rec.verified = ok; rec.res = r1;
        (void)append_bench_jsonl(rec);
        if (!ok) { fprintf(stderr, "FATAL: SM3 64B post-bench verify FAILED!\n"); exit(1); }
    }

    // Test 2: High-throughput Multi-Block SoA (48 * 3072 = 147,456 streams x 44 blocks = 396 MiB > 192 MiB L2!)
    {
        const uint32_t NS = (uint32_t)n_cores * 3072u; // 147,456 streams (exact 1 x r=48 tile/core!)
        const uint32_t BPM = 44u;                      // 44 x 64B = 2816 B/stream -> 396 MiB (> 2x L2!)
        const size_t total_bytes = (size_t)NS * BPM * 64u;
        cann::CannBuffer<uint32_t> d_in, d_out;
        cann::CannBuffer<uint8_t> d_ws;
        uint32_t blks = 1u, sl = 64u;
        GUOMI_CANN_CHECK(d_in.alloc((size_t)BPM * 16u * NS));
        GUOMI_CANN_CHECK(d_out.alloc((size_t)8u * NS));
        GUOMI_CANN_CHECK(d_ws.alloc(cann_impl::sm3_l2_ws_bytes(NS, n_cores, blks, sl)));
        cann_impl::launch_sm3_fill_random(d_in.get(), total_bytes / 4, 0x534D3332u, n_cores, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

        auto r2 = cann::run_cann_benchmark("SM3 Multi-Block SoA (396 MiB)", (size_t)NS * BPM, (double)total_bytes,
            [&](aclrtStream st) {
                cann_impl::launch_sm3_multiblock_soa(d_in.get(), d_out.get(), d_ws.get(), NS, BPM, n_cores, st);
            }, 5, runs, s);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
               r2.name.c_str(), r2.mean_ms, r2.median_ms, r2.p95_ms,
               r2.throughput_gbps, r2.throughput_gbps / 8.0, r2.throughput_ops / 1e6, r2.cv_pct);

        const uint32_t chk[] = {0, 1, 1023, 1024, NS / 2, NS - 1};
        bool ok = true; size_t ok_cnt = 0;
        for (uint32_t idx : chk) {
            uint32_t V[8] = {0x7380166fu,0x4914b2b9u,0x172442d7u,0xda8a0600u,
                             0xa96f30bcu,0x163138aau,0xe38dee4du,0xb0fb0e4eu};
            for (uint32_t b = 0; b < BPM; ++b) {
                uint8_t blk[64];
                for (uint32_t w = 0; w < 16u; ++w) {
                    uint32_t val = 0;
                    size_t elem = ((size_t)b * 16u + w) * NS + idx;
                    GUOMI_CANN_CHECK(aclrtMemcpy(&val, 4, d_in.get() + elem, 4, ACL_MEMCPY_DEVICE_TO_HOST));
                    std::memcpy(blk + w * 4, &val, 4);
                }
                sm3_compress_block_host(V, blk);
            }
            uint8_t ref[32], got[32];
            sm3_v_to_be32(ref, V);
            for (uint32_t w = 0; w < 8u; ++w) {
                uint32_t val = 0;
                GUOMI_CANN_CHECK(aclrtMemcpy(&val, 4, d_out.get() + (size_t)w * NS + idx, 4, ACL_MEMCPY_DEVICE_TO_HOST));
                std::memcpy(got + w * 4, &val, 4);
            }
            if (std::memcmp(ref, got, 32) != 0) ok = false; else ++ok_cnt;
        }
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM3"; rec.operation = "SM3 Multi-Block"; rec.kernel_path = "AscendC-SoA-L2W-3072L";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)NS * BPM; rec.n_unique = NS;
        rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.payload_bytes = total_bytes;
        rec.verified = ok; rec.res = r2;
        (void)append_bench_jsonl(rec);
        if (!ok) { fprintf(stderr, "FATAL: SM3 Multi-Block post-bench verify FAILED!\n"); exit(1); }
    }

    // Test 3: Full-Message Padded SM3 (131,072 x 1024B = 128 MiB, GB/T 32905 compliant)
    {
        const uint64_t N = 131072ULL;
        const uint64_t L = 1024ULL;
        const size_t total_bytes = (size_t)(N * L);
        cann::CannBuffer<uint8_t> d_msgs, d_dig, d_ws;
        uint32_t blks = 1u, sl = 64u;
        GUOMI_CANN_CHECK(d_msgs.alloc(total_bytes));
        GUOMI_CANN_CHECK(d_dig.alloc((size_t)N * 32u));
        GUOMI_CANN_CHECK(d_ws.alloc(cann_impl::sm3_l2_ws_bytes(N, n_cores, blks, sl)));
        cann_impl::launch_sm3_fill_random(d_msgs.get(), total_bytes / 4, 0x534D3333u, n_cores, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

        auto r3 = cann::run_cann_benchmark("SM3 Full-Msg Padded (128 MiB)", (size_t)N, (double)total_bytes,
            [&](aclrtStream st) {
                cann_impl::launch_sm3_uniform_msg(d_msgs.get(), d_dig.get(), d_ws.get(), N, L, n_cores, st);
            }, 5, runs, s);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
               r3.name.c_str(), r3.mean_ms, r3.median_ms, r3.p95_ms,
               r3.throughput_gbps, r3.throughput_gbps / 8.0, r3.throughput_ops / 1e6, r3.cv_pct);

        const uint64_t chk[] = {0, 1, 1023, 1024, N / 2, N - 1};
        bool ok = true; size_t ok_cnt = 0;
        std::vector<uint8_t> msg(L);
        for (uint64_t idx : chk) {
            uint8_t got[32], ref[32];
            GUOMI_CANN_CHECK(aclrtMemcpy(msg.data(), L, d_msgs.get() + idx * L, L, ACL_MEMCPY_DEVICE_TO_HOST));
            GUOMI_CANN_CHECK(aclrtMemcpy(got, 32, d_dig.get() + idx * 32, 32, ACL_MEMCPY_DEVICE_TO_HOST));
            sm3_cpu(msg.data(), L, ref);
            if (std::memcmp(ref, got, 32) != 0) ok = false; else ++ok_cnt;
        }
        BenchLogRecord rec{};
        rec.tier = "T2"; rec.family = "SM3"; rec.operation = "SM3 Full-Msg Padded (1024B)"; rec.kernel_path = "AscendC-Uniform-L2W-3072L";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)N; rec.n_unique = (size_t)N;
        rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.payload_bytes = total_bytes;
        rec.verified = ok; rec.res = r3;
        (void)append_bench_jsonl(rec);
        if (!ok) { fprintf(stderr, "FATAL: SM3 Full-Msg post-bench verify FAILED!\n"); exit(1); }
    }

    // Test 4: SM3-HMAC Shared-Key (131,072 x 1024B = 128 MiB, GB/T 33560-2026)
    {
        const uint64_t N = 131072ULL;
        const uint64_t L = 1024ULL;
        const size_t total_bytes = (size_t)(N * L);
        const uint8_t key[32] = {
            0x1e,0x22,0x5c,0xaf,0xb9,0x03,0x39,0xbb,0xa1,0xb2,0x40,0x76,0xd4,0x20,0x6c,0x3e,
            0x79,0xc3,0x55,0x80,0x5d,0x85,0x16,0x82,0xbc,0x81,0x8b,0xaa,0x4f,0x5a,0x77,0x79
        };
        Sm3HmacKeyState kst{};
        sm3_hmac_init_key(kst, key, sizeof(key));

        cann::CannBuffer<uint8_t> d_msgs, d_macs, d_ws;
        uint32_t blks = 1u, sl = 64u;
        GUOMI_CANN_CHECK(d_msgs.alloc(total_bytes));
        GUOMI_CANN_CHECK(d_macs.alloc((size_t)N * 32u));
        GUOMI_CANN_CHECK(d_ws.alloc(cann_impl::sm3_l2_ws_bytes(N, n_cores, blks, sl)));
        cann_impl::launch_sm3_fill_random(d_msgs.get(), total_bytes / 4, 0x534D3334u, n_cores, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

        auto r4 = cann::run_cann_benchmark("SM3-HMAC Shared-Key (128 MiB)", (size_t)N, (double)total_bytes,
            [&](aclrtStream st) {
                cann_impl::launch_sm3_hmac_shared_uniform(d_msgs.get(), d_macs.get(), d_ws.get(),
                                                          N, L, kst.ipad_iv, kst.opad_iv, n_cores, st);
            }, 5, runs, s);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
               r4.name.c_str(), r4.mean_ms, r4.median_ms, r4.p95_ms,
               r4.throughput_gbps, r4.throughput_gbps / 8.0, r4.throughput_ops / 1e6, r4.cv_pct);

        const uint64_t chk[] = {0, 1, 1023, 1024, N / 2, N - 1};
        bool ok = true; size_t ok_cnt = 0;
        std::vector<uint8_t> msg(L);
        for (uint64_t idx : chk) {
            uint8_t got[32], ref[32];
            GUOMI_CANN_CHECK(aclrtMemcpy(msg.data(), L, d_msgs.get() + idx * L, L, ACL_MEMCPY_DEVICE_TO_HOST));
            GUOMI_CANN_CHECK(aclrtMemcpy(got, 32, d_macs.get() + idx * 32, 32, ACL_MEMCPY_DEVICE_TO_HOST));
            sm3_hmac_cpu(key, sizeof(key), msg.data(), L, ref);
            if (std::memcmp(ref, got, 32) != 0) ok = false; else ++ok_cnt;
        }
        BenchLogRecord rec{};
        rec.tier = "T2"; rec.family = "SM3"; rec.operation = "SM3-HMAC Shared-Key (1024B)"; rec.kernel_path = "AscendC-HMAC-Shared-L2W-3072L";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)N; rec.n_unique = (size_t)N;
        rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.payload_bytes = total_bytes;
        rec.verified = ok; rec.res = r4;
        (void)append_bench_jsonl(rec);
        if (!ok) { fprintf(stderr, "FATAL: SM3-HMAC Shared-Key post-bench verify FAILED!\n"); exit(1); }
    }

    // Test 5: SM3-HMAC Multi-Key (131,072 x 32B key / 1024B msg = 128 MiB, GB/T 33560-2026)
    {
        const uint64_t N = 131072ULL;
        const uint64_t KL = 32ULL;
        const uint64_t L = 1024ULL;
        const size_t total_bytes = (size_t)(N * L);
        cann::CannBuffer<uint8_t> d_keys(true), d_msgs, d_macs, d_ws(true);
        uint32_t blks = 1u, sl = 64u;
        GUOMI_CANN_CHECK(d_keys.alloc((size_t)(N * KL)));
        GUOMI_CANN_CHECK(d_msgs.alloc(total_bytes));
        GUOMI_CANN_CHECK(d_macs.alloc((size_t)N * 32u));
        GUOMI_CANN_CHECK(d_ws.alloc(cann_impl::sm3_l2_ws_bytes(N, n_cores, blks, sl)));
        cann_impl::launch_sm3_fill_random(d_keys.get(), (N * KL) / 4, 0x534D3335u, n_cores, s);
        cann_impl::launch_sm3_fill_random(d_msgs.get(), total_bytes / 4, 0x534D3336u, n_cores, s);
        GUOMI_CANN_CHECK(aclrtSynchronizeStream(s));

        auto r5 = cann::run_cann_benchmark("SM3-HMAC Multi-Key (128 MiB)", (size_t)N, (double)total_bytes,
            [&](aclrtStream st) {
                cann_impl::launch_sm3_hmac_multikey_uniform(d_keys.get(), d_msgs.get(), d_macs.get(), d_ws.get(),
                                                            N, KL, L, n_cores, st);
            }, 5, runs, s);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
               r5.name.c_str(), r5.mean_ms, r5.median_ms, r5.p95_ms,
               r5.throughput_gbps, r5.throughput_gbps / 8.0, r5.throughput_ops / 1e6, r5.cv_pct);

        const uint64_t chk[] = {0, 1, 1023, 1024, N / 2, N - 1};
        bool ok = true; size_t ok_cnt = 0;
        std::vector<uint8_t> msg(L);
        for (uint64_t idx : chk) {
            uint8_t kb[32], got[32], ref[32];
            GUOMI_CANN_CHECK(aclrtMemcpy(kb, 32, d_keys.get() + idx * KL, 32, ACL_MEMCPY_DEVICE_TO_HOST));
            GUOMI_CANN_CHECK(aclrtMemcpy(msg.data(), L, d_msgs.get() + idx * L, L, ACL_MEMCPY_DEVICE_TO_HOST));
            GUOMI_CANN_CHECK(aclrtMemcpy(got, 32, d_macs.get() + idx * 32, 32, ACL_MEMCPY_DEVICE_TO_HOST));
            sm3_hmac_cpu(kb, 32, msg.data(), L, ref);
            if (std::memcmp(ref, got, 32) != 0) ok = false; else ++ok_cnt;
        }
        BenchLogRecord rec{};
        rec.tier = "T2"; rec.family = "SM3"; rec.operation = "SM3-HMAC Multi-Key (1024B)"; rec.kernel_path = "AscendC-HMAC-Multi-L2W-3072L";
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)N; rec.n_unique = (size_t)N;
        rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.payload_bytes = total_bytes;
        rec.verified = ok; rec.res = r5;
        (void)append_bench_jsonl(rec);
        if (!ok) { fprintf(stderr, "FATAL: SM3-HMAC Multi-Key post-bench verify FAILED!\n"); exit(1); }
    }

    (void)aclrtDestroyStream(s);
}

} // namespace sm3
} // namespace guomi
