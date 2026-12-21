#include "guomi_gpu/guomi_all.h"
#include "core/bench_utils.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

// 3-Tier End-to-End Benchmark (v13.2):
//   - Tier 1 (GPU-resident kernel-only): measured by ./build/bench_all
//   - Tier 2 (GPU-resident full standard protocol): measured by ./build/bench_all
//   - Tier 3 (Host-to-Host End-to-End, this binary):
//       * Default mode: reports unwarmed 1st-call latency (ONLY when truly the first call to
//         that CUDA API in-process; shared-API follow-up rows explicitly mark "(warm)"), plus
//         steady-state mean, median, p95, CV%, amortized time/item, AND single-item (N=1)
//         steady latency using strictly monotonic std::chrono::steady_clock.
//       * Timing boundary: ONLY the target public API call (plus DER codec on explicit +DER rows)
//         runs inside the timed window. Input distinctness assertions, CPU reference cross-checks,
//         and tampered-input rejection checks execute strictly OUTSIDE the timed window.
//       * Logging contract: Every JSONL record is emitted ONLY AFTER post-timing verification
//         completes, recording exact verified status, verify_method, n_checked,
//         n_roundtrip_checked, tamper_checked, and includes_csprng.
//       * Fresh-process true cold-start mode (`./build/bench_e2e --cold <op>`): executes ZERO
//         prior CUDA calls (not even query_gpu_hw_info) and ZERO warmup before timing the single
//         API call from cold process start, then verifies outputs AFTER stopping the timer.

static inline uint64_t splitmix64_next(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void fill_prng_bytes(uint8_t* dst, size_t len, uint64_t seed) {
    uint64_t s = seed;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w = splitmix64_next(s);
        std::memcpy(dst + i, &w, 8);
    }
    if (i < len) {
        uint64_t w = splitmix64_next(s);
        std::memcpy(dst + i, &w, len - i);
    }
}

static const uint8_t E2E_SM2_NM1_BE[32] = {
    0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B, 0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x22
};

static const uint8_t E2E_SM9_N_BE[32] = {
    0xB6,0x40,0x00,0x00,0x02,0xA3,0xA6,0xF1, 0xD6,0x03,0xAB,0x4F,0xF5,0x8E,0xC7,0x44,
    0x49,0xF2,0x93,0x4B,0x18,0xEA,0x8B,0xEE, 0xE5,0x6E,0xE1,0x9C,0xD6,0x9E,0xCF,0x25
};

static bool scalar_is_nonzero_lt(const uint8_t s[32], const uint8_t bound[32]) {
    uint8_t nz = 0;
    for (int i = 0; i < 32; ++i) nz |= s[i];
    return (nz != 0) && (std::memcmp(s, bound, 32) < 0);
}

static void fill_sm2_privkeys(uint8_t* dst, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* k = dst + i * 32;
        do {
            for (int w = 0; w < 4; ++w) {
                uint64_t v = splitmix64_next(s);
                std::memcpy(k + w * 8, &v, 8);
            }
        } while (!scalar_is_nonzero_lt(k, E2E_SM2_NM1_BE));
    }
}

static void fill_sm9_scalars(uint8_t* dst, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* k = dst + i * 32;
        do {
            for (int w = 0; w < 4; ++w) {
                uint64_t v = splitmix64_next(s);
                std::memcpy(k + w * 8, &v, 8);
            }
        } while (!scalar_is_nonzero_lt(k, E2E_SM9_N_BE));
    }
}

static size_t count_unique_fixed(const uint8_t* data, size_t n, size_t item_bytes) {
    std::unordered_set<std::string> uniq;
    uniq.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        uniq.emplace(reinterpret_cast<const char*>(data + i * item_bytes), item_bytes);
    }
    return uniq.size();
}

static size_t count_unique_var(const uint8_t* data, const size_t* offs, const size_t* lens, size_t n) {
    std::unordered_set<std::string> uniq;
    uniq.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        uniq.emplace(reinterpret_cast<const char*>(data + offs[i]), lens[i]);
    }
    return uniq.size();
}

static void sm4_ctr128_cpu_ref(const uint8_t key[16], const uint8_t iv[16],
                               const uint8_t* in, uint8_t* out, size_t len) {
    uint32_t rk[32];
    guomi::sm4::sm4_set_key_cpu(key, rk, false);
    uint8_t ctr[16], ks[16];
    std::memcpy(ctr, iv, 16);
    for (size_t off = 0; off < len; off += 16) {
        guomi::sm4::sm4_ecb_block_cpu(ctr, ks, rk);
        size_t chunk = std::min<size_t>(16, len - off);
        for (size_t j = 0; j < chunk; ++j) out[off + j] = in[off + j] ^ ks[j];
        for (int b = 15; b >= 0; --b) {
            if (++ctr[b] != 0u) break;
        }
    }
}

static int run_true_cold_single(const std::string& op) {
    auto now = []() { return std::chrono::steady_clock::now(); };
    double cold_ms = 0.0;
    size_t N = 0;
    size_t payload_bytes = 0;
    size_t n_checked = 0;
    size_t n_attempted = 0;
    size_t n_rt_checked = 0;
    const char* verify_method = "none";
    bool ok = false;
    bool verified = false;

    if (op == "sm3") {
        N = 65536;
        const size_t L = 1024;
        payload_bytes = N * L;
        std::vector<uint8_t> msgs(N * L), dig(N * 32, 0);
        fill_prng_bytes(msgs.data(), msgs.size(), 0x534D33434F4C4401ULL);
        std::vector<size_t> offs(N), lens(N, L);
        for (size_t i = 0; i < N; ++i) offs[i] = i * L;
        auto t0 = now();
        ok = guomi::sm3::hash_messages_batch_cuda(msgs.data(), offs.data(), lens.data(), dig.data(), N);
        auto t1 = now();
        cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        verify_method = "cpu_ref_full";
        if (ok) {
            size_t ok_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                uint8_t ref[32];
                guomi::sm3::sm3_cpu(msgs.data() + offs[i], L, ref);
                if (std::memcmp(ref, dig.data() + i * 32, 32) == 0) ++ok_cnt;
            }
            bool distinct = (std::memcmp(dig.data(), dig.data() + 32, 32) != 0);
            n_checked = ok_cnt;
            n_attempted = N;
            verified = (ok_cnt == N) && distinct;
        }
    } else if (op == "sm3_hmac") {
        N = 65536;
        const size_t L = 1024;
        payload_bytes = N * L;
        uint8_t hkey[32];
        fill_prng_bytes(hkey, 32, 0x534D33484D414301ULL);
        std::vector<uint8_t> msgs(N * L), mac(N * 32, 0), ref(N * 32, 0);
        fill_prng_bytes(msgs.data(), msgs.size(), 0x534D33484D414302ULL);
        std::vector<size_t> offs(N), lens(N, L);
        for (size_t i = 0; i < N; ++i) offs[i] = i * L;
        auto t0 = now();
        ok = guomi::sm3::hmac_messages_batch_cuda(hkey, 32, msgs.data(), offs.data(), lens.data(), mac.data(), N);
        auto t1 = now();
        cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        verify_method = "cpu_ref_full";
        if (ok) {
            bool cpu_ok = (guomi::sm3::hmac_messages_batch_cpu(hkey, 32, msgs.data(), offs.data(), lens.data(), ref.data(), N) == guomi::Status::Ok);
            size_t ok_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (cpu_ok && std::memcmp(ref.data() + i * 32, mac.data() + i * 32, 32) == 0) ++ok_cnt;
            }
            bool distinct = (std::memcmp(mac.data(), mac.data() + 32, 32) != 0);
            n_checked = ok_cnt;
            n_attempted = N;
            verified = (ok_cnt == N) && distinct;
        }
    } else if (op == "sm4_gcm") {
        const size_t bytes = 64ULL << 20;
        payload_bytes = bytes;
        N = bytes / 16;
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[12]  = {0,1,2,3,4,5,6,7,8,9,10,11};
        const uint8_t aad[20] = {0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xab,0xad,0xda,0xd2};
        std::vector<uint8_t> in(bytes), out(bytes, 0), dec(bytes, 0);
        uint8_t tag[16] = {0};
        fill_prng_bytes(in.data(), bytes, 0x534D3447434D0001ULL);
        auto t0 = now();
        ok = guomi::sm4::sm4_gcm_encrypt_cuda(key, iv, 12, aad, 20, in.data(), out.data(), bytes, tag, 16);
        auto t1 = now();
        cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        verify_method = "cpu_ref_full";
        if (ok) {
            bool cpu_ok = (guomi::sm4::sm4_gcm_decrypt_cpu(key, iv, 12, aad, 20, out.data(), dec.data(), bytes, tag, 16) == guomi::Status::Ok);
            bool eq_pt  = cpu_ok && (std::memcmp(in.data(), dec.data(), bytes) == 0);
            n_checked = eq_pt ? N : 0;
            n_attempted = N;
            verified = eq_pt;
        }
    } else if (op == "sm4_gcm_batch") {
        N = 16384;
        const size_t L = 1024, A = 16;
        payload_bytes = N * L;
        std::vector<uint8_t> keys(N * 16), ivs(N * 12), aads(N * A), pts(N * L), cts(N * L, 0), tags(N * 16, 0);
        std::vector<uint8_t> cts_ref(N * L, 0), tags_ref(N * 16, 0);
        std::vector<size_t> aoff(N), alen(N, A), moff(N), mlen(N, L);
        fill_prng_bytes(keys.data(), keys.size(), 0x534D344742000001ULL);
        fill_prng_bytes(ivs.data(),  ivs.size(),  0x534D344742000002ULL);
        fill_prng_bytes(aads.data(), aads.size(), 0x534D344742000003ULL);
        fill_prng_bytes(pts.data(),  pts.size(),  0x534D344742000004ULL);
        for (size_t i = 0; i < N; ++i) { aoff[i] = i * A; moff[i] = i * L; }
        auto t0 = now();
        ok = guomi::sm4::sm4_gcm_encrypt_batch_cuda(keys.data(), ivs.data(), aads.data(), aoff.data(), alen.data(),
                                                    pts.data(), cts.data(), moff.data(), mlen.data(), tags.data(), 16, N);
        auto t1 = now();
        cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        verify_method = "cpu_ref_full";
        if (ok) {
            bool cpu_ok = (guomi::sm4::sm4_gcm_encrypt_batch_cpu(keys.data(), ivs.data(), aads.data(), aoff.data(), alen.data(),
                                                                 pts.data(), cts_ref.data(), moff.data(), mlen.data(), tags_ref.data(), 16, N) == guomi::Status::Ok);
            size_t ok_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (cpu_ok && std::memcmp(cts.data() + i * L, cts_ref.data() + i * L, L) == 0 &&
                    std::memcmp(tags.data() + i * 16, tags_ref.data() + i * 16, 16) == 0) ++ok_cnt;
            }
            n_checked = ok_cnt;
            n_attempted = N;
            verified = (ok_cnt == N);
        }
    } else if (op == "sm4_ctr" || op == "sm4_ecb") {
        const size_t bytes = 64ULL << 20;
        payload_bytes = bytes;
        N = bytes / 16;
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        std::vector<uint8_t> in(bytes), out(bytes, 0), dec(bytes, 0);
        fill_prng_bytes(in.data(), bytes, 0x534D34434F4C4402ULL);
        verify_method = "cpu_ref_sampled+gpu_roundtrip";
        if (op == "sm4_ctr") {
            auto t0 = now();
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            ok = guomi::sm4::sm4_ctr_crypt_cuda(st, in.data(), out.data(), bytes);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                const size_t ref_blocks = 64;
                std::vector<uint8_t> ref(ref_blocks * 16);
                sm4_ctr128_cpu_ref(key, iv, in.data(), ref.data(), ref.size());
                size_t cpu_ok_blks = 0;
                for (size_t b = 0; b < ref_blocks; ++b) {
                    if (std::memcmp(ref.data() + b * 16, out.data() + b * 16, 16) == 0) ++cpu_ok_blks;
                }
                guomi::sm4::Sm4CtrState st_dec;
                guomi::sm4::sm4_ctr_init(st_dec, key, iv, guomi::sm4::CtrMode::CTR128);
                bool ok_dec = guomi::sm4::sm4_ctr_crypt_cuda(st_dec, out.data(), dec.data(), bytes);
                bool eq_pt = ok_dec && (std::memcmp(in.data(), dec.data(), bytes) == 0);
                n_checked = cpu_ok_blks;
                n_attempted = ref_blocks;
                n_rt_checked = eq_pt ? N : 0;
                verified = (cpu_ok_blks == ref_blocks) && eq_pt;
            }
        } else {
            auto t0 = now();
            ok = guomi::sm4::sm4_ecb_crypt_cuda(key, in.data(), out.data(), bytes, false);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                uint32_t rk[32];
                guomi::sm4::sm4_set_key_cpu(key, rk, false);
                const size_t ref_blocks = 64;
                size_t cpu_ok_blks = 0;
                for (size_t i = 0; i < ref_blocks; ++i) {
                    size_t blk = (i < 32) ? i : (N - (ref_blocks - i));
                    uint8_t ref[16];
                    guomi::sm4::sm4_ecb_block_cpu(in.data() + blk * 16, ref, rk);
                    if (std::memcmp(ref, out.data() + blk * 16, 16) == 0) ++cpu_ok_blks;
                }
                bool ok_dec = guomi::sm4::sm4_ecb_crypt_cuda(key, out.data(), dec.data(), bytes, true);
                bool eq_pt = ok_dec && (std::memcmp(in.data(), dec.data(), bytes) == 0);
                n_checked = cpu_ok_blks;
                n_attempted = ref_blocks;
                n_rt_checked = eq_pt ? N : 0;
                verified = (cpu_ok_blks == ref_blocks) && eq_pt;
            }
        }
    } else if (op == "sm2_keygen") {
        N = 4096;
        std::vector<uint8_t> priv(N * 32), pub(N * 64, 0);
        fill_sm2_privkeys(priv.data(), N, 0x534D32434F4C4403ULL);
        if (count_unique_fixed(priv.data(), N, 32) != N) return 1;
        auto t0 = now();
        ok = guomi::sm2::pubkey_from_privkey_cuda(priv.data(), pub.data(), N);
        auto t1 = now();
        cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        verify_method = "gpu_verify_sampled+uniqueness";
        if (ok) {
            uint8_t sig[64] = {0}, v = 0;
            const char* id = "cold_verify"; size_t io = 0, il = 11, mo = 0, ml = 8;
            const uint8_t msg[8] = {1,2,3,4,5,6,7,8};
            size_t ok_cnt = 0;
            for (size_t idx : {size_t(0), N / 2, N - 1}) {
                v = 0;
                if (guomi::sm2::sign_messages_batch_cuda(priv.data() + idx * 32, pub.data() + idx * 64,
                        reinterpret_cast<const uint8_t*>(id), &io, &il, msg, &mo, &ml, sig, 1) &&
                    guomi::sm2::verify_messages_batch_cuda(pub.data() + idx * 64,
                        reinterpret_cast<const uint8_t*>(id), &io, &il, msg, &mo, &ml, sig, &v, 1) &&
                    v == 1u) {
                    ++ok_cnt;
                }
            }
            n_checked = ok_cnt;
            n_attempted = 3;
            verified = (ok_cnt == 3) && (count_unique_fixed(pub.data(), N, 64) == N);
        }
    } else if (op == "sm9_ibs_keygen" || op == "sm9_ibe_keygen" || op == "sm9_ka_keygen") {
        N = 1024;
        uint8_t k[32] = {0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
                         0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4};
        std::vector<uint8_t> ids(N * 16);
        std::vector<size_t> ioff(N), ilen(N, 12);
        for (size_t i = 0; i < N; ++i) {
            snprintf(reinterpret_cast<char*>(ids.data() + i * 16), 16, "alice_%06zu", i);
            ioff[i] = i * 16;
        }
        verify_method = "scheme_roundtrip_sampled+uniqueness";
        if (op == "sm9_ibs_keygen") {
            std::vector<uint8_t> out(N * 65, 0);
            auto t0 = now();
            ok = guomi::sm9::sm9_ibs_keygen_batch_cuda(k, ids.data(), ioff.data(), ilen.data(), out.data(), N);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                uint8_t ppubs[129], h32[32], s65[65], v = 0;
                const uint8_t m[8] = {9,8,7,6,5,4,3,2}; size_t mo = 0, ml = 8;
                bool ok_mpk = guomi::sm9::sm9_ibs_master_pubkey_cuda(k, ppubs);
                size_t ok_cnt = 0;
                for (size_t idx : {size_t(0), N / 2, N - 1}) {
                    v = 0;
                    if (ok_mpk &&
                        guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, out.data() + idx * 65, m, &mo, &ml, h32, s65, 1) &&
                        guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, ids.data(), &ioff[idx], &ilen[idx], m, &mo, &ml, h32, s65, &v, 1) &&
                        v == 1u) {
                        ++ok_cnt;
                    }
                }
                n_checked = ok_cnt;
                n_attempted = 3;
                verified = (ok_cnt == 3) && (count_unique_fixed(out.data(), N, 65) == N);
            }
        } else if (op == "sm9_ibe_keygen") {
            std::vector<uint8_t> out(N * 129, 0);
            auto t0 = now();
            ok = guomi::sm9::sm9_ibe_keygen_batch_cuda(k, ids.data(), ioff.data(), ilen.data(), out.data(), N);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                uint8_t ppube[65], C65[65], ke_out[32], kd_out[32];
                bool ok_mpk = guomi::sm9::sm9_ibe_master_pubkey_cuda(k, ppube);
                size_t ok_cnt = 0;
                for (size_t idx : {size_t(0), N / 2, N - 1}) {
                    if (ok_mpk &&
                        guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, ids.data(), &ioff[idx], &ilen[idx], 32, C65, ke_out, 1) &&
                        guomi::sm9::sm9_ibe_kem_decap_batch_cuda(out.data() + idx * 129, ids.data(), &ioff[idx], &ilen[idx], C65, 32, kd_out, 1) &&
                        std::memcmp(ke_out, kd_out, 32) == 0) {
                        ++ok_cnt;
                    }
                }
                n_checked = ok_cnt;
                n_attempted = 3;
                verified = (ok_cnt == 3) && (count_unique_fixed(out.data(), N, 129) == N);
            }
        } else {
            std::vector<uint8_t> out(N * 129, 0);
            auto t0 = now();
            ok = guomi::sm9::sm9_ka_keygen_batch_cuda(k, ids.data(), ioff.data(), ilen.data(), out.data(), N);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                uint8_t ppube[65], rA[32] = {0}, rB[32] = {0}, RA[65], RB[65], skA[32], skB[32];
                rA[31] = 3; rB[31] = 5;
                bool ok_c = guomi::sm9::sm9_ibe_master_pubkey_cuda(k, ppube)
                    && guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, ids.data(), &ioff[1], &ilen[1], rA, RA, 1)
                    && guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, ids.data(), &ioff[0], &ilen[0], rB, RB, 1)
                    && guomi::sm9::sm9_ka_session_key_batch_cuda(true, ppube, out.data(), rA, RA, RB,
                           ids.data(), &ioff[0], &ilen[0], ids.data(), &ioff[1], &ilen[1], 32, skA, 1)
                    && guomi::sm9::sm9_ka_session_key_batch_cuda(false, ppube, out.data() + 129, rB, RB, RA,
                           ids.data(), &ioff[1], &ilen[1], ids.data(), &ioff[0], &ilen[0], 32, skB, 1)
                    && (std::memcmp(skA, skB, 32) == 0);
                n_checked = ok_c ? 2 : 0;
                n_attempted = 2;
                verified = ok_c && (count_unique_fixed(out.data(), N, 129) == N);
            }
        }
    } else {
        fprintf(stderr, "Unknown --cold op: %s (supported: sm3, sm3_hmac, sm4_ctr, sm4_ecb, sm4_gcm, sm4_gcm_batch, sm2_keygen, sm9_ibs_keygen, sm9_ibe_keygen, sm9_ka_keygen)\n",
                op.c_str());
        return 2;
    }

    double ops = (cold_ms > 0.0) ? ((double)N / (cold_ms * 1e-3)) : 0.0;
    double gbps = (payload_bytes > 0 && cold_ms > 0.0) ? (((double)payload_bytes * 8.0) / (cold_ms * 1e6)) : 0.0;
    printf("[TRUE COLD START | 0 warmup | fresh process] %-16s | N=%7zu | %8.2f ms | %10.1f op/s | verify=%s (%s, chk=%zu)\n",
           op.c_str(), N, cold_ms, ops, (ok && verified) ? "PASS" : "FAIL", verify_method, n_checked);
    bool io_ok = true;
    if (!guomi::get_bench_jsonl_path().empty()) {
        guomi::BenchLogRecord rec{};
        rec.tier = "cold";
        if (op.rfind("sm3", 0) == 0) rec.family = "SM3";
        else if (op.rfind("sm4", 0) == 0) rec.family = "SM4";
        else if (op.rfind("sm2", 0) == 0) rec.family = "SM2";
        else rec.family = "SM9";
        rec.operation = op;
        rec.kernel_path = "cold-fresh-proc";
        rec.verify_method = verify_method;
        rec.batch_size = N;
        rec.n_unique = N;
        rec.n_checked = n_checked;
        rec.n_attempted = n_attempted;
        rec.n_roundtrip_checked = n_rt_checked;
        rec.checked_runs = 1;
        rec.payload_bytes = payload_bytes;
        rec.includes_h2d_d2h = true;
        rec.includes_csprng = false;
        rec.tamper_checked = false;
        rec.verified = (ok && verified);
        rec.first_ms = cold_ms;
        rec.res.name = op;
        rec.res.batch_size = N;
        rec.res.mean_ms = cold_ms;
        rec.res.median_ms = cold_ms;
        rec.res.p95_ms = cold_ms;
        rec.res.min_ms = cold_ms;
        rec.res.max_ms = cold_ms;
        rec.res.throughput_ops = ops;
        rec.res.throughput_gbps = gbps;
        rec.res.raw_ms = {cold_ms};
        io_ok = guomi::append_bench_jsonl(rec);
    }
    return (ok && verified && io_ok && !guomi::bench_jsonl_had_error()) ? 0 : 1;
}

static void print_e2e_usage(const char* prog) {
    printf("Usage: %s [--runs N] [--json path.jsonl] [--cold <op>]\n"
           "  --cold ops: sm3, sm3_hmac, sm4_ctr, sm4_ecb, sm4_gcm, sm4_gcm_batch, sm2_keygen, sm9_ibs_keygen, sm9_ibe_keygen, sm9_ka_keygen\n",
           prog);
}

static bool parse_pos_int_e2e(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (!end || *end != '\0' || v <= 0 || v > 100000L) return false;
    out = (int)v;
    return true;
}

int main(int argc, char** argv) {
    int default_runs = 10;
    std::string cold_op;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_e2e_usage(argv[0]);
            return 0;
        } else if (arg == "--cold" && i + 1 < argc) {
            cold_op = argv[++i];
        } else if (arg.rfind("--cold=", 0) == 0) {
            cold_op = arg.substr(7);
        } else if (arg == "--runs" && i + 1 < argc) {
            if (!parse_pos_int_e2e(argv[++i], default_runs)) {
                fprintf(stderr, "ERROR: Invalid --runs value (must be a positive integer)\n");
                return 1;
            }
        } else if (arg.rfind("--runs=", 0) == 0) {
            if (!parse_pos_int_e2e(arg.substr(7), default_runs)) {
                fprintf(stderr, "ERROR: Invalid --runs value (must be a positive integer)\n");
                return 1;
            }
        } else if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg.rfind("--json=", 0) == 0) {
            json_path = arg.substr(7);
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_e2e_usage(argv[0]);
            return 1;
        }
    }
    if (!json_path.empty()) {
        if (!guomi::set_bench_jsonl_path(json_path, cold_op.empty())) {
            return 1;
        }
    } else if (!guomi::validate_bench_jsonl_env(false)) {
        return 1;
    }
    if (!cold_op.empty()) {
        return run_true_cold_single(cold_op);
    }

    auto best = guomi::BackendSelector::select_best();
    auto dev = (best == guomi::BackendType::Cpu) ? guomi::DeviceInfo{} : guomi::BackendSelector::query_device(best);
    if (!dev.available) {
        fprintf(stderr, "ERROR: No GPU/NPU accelerator available!\n");
        return 1;
    }
    auto hw = guomi::query_gpu_hw_info(guomi::active_cuda_device());
    printf("========================================================================================================================\n");
    printf("guomi-gpu %s Tier-3 End-to-End Host-to-Host Benchmark (Monotonic steady_clock | %d Steady Runs | Mean/Med/p95/CV%%)\n",
           guomi::GUOMI_VERSION_STR, default_runs);
    printf("Device: %s [%s] (Arch %d.%d, %d Cores, L2=%.1f MiB)\n",
           hw.name, guomi::BackendSelector::backend_name(best),
           hw.cc_major, hw.cc_minor, hw.num_sms, hw.l2_bytes / 1048576.0);
    printf("Scope: Timing covers ONLY the public API call (+ DER codec on DER rows); verification/tamper checks run OUTSIDE timing.\n");
    printf("       JSONL records are committed ONLY AFTER verification completes (verified=false on any mismatch).\n");
    printf("       For fresh-process cold start (0 prior CUDA calls): ./bench_e2e --cold <op>\n");
    printf("========================================================================================================================\n\n");

    bool all_ok = true;
    auto require_true = [&](bool cond, const char* what) -> bool {
        if (!cond) {
            fprintf(stderr, "FATAL [E2E]: %s FAILED!\n", what);
            all_ok = false;
            return false;
        }
        return true;
    };

    // Time a public API workload and populate rec_out WITHOUT logging to JSONL yet.
    // Callers MUST run post-timing verification and then call commit_record().
    auto measure_e2e = [&](guomi::BenchLogRecord& rec_out, const char* name, size_t batch, size_t payload_bytes,
                           int runs, bool is_first_api_call, bool includes_csprng, auto&& fn,
                           const char* tier_tag, const char* fam_tag) -> bool {
        rec_out = guomi::BenchLogRecord{};
        auto w0 = std::chrono::steady_clock::now();
        bool ok0 = fn();
        auto w1 = std::chrono::steady_clock::now();
        if (!ok0) {
            fprintf(stderr, "FATAL [E2E]: %s 1st call returned false!\n", name);
            all_ok = false;
            return false;
        }
        double first_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

        std::vector<double> times(runs);
        double sum_ms = 0.0;
        for (int r = 0; r < runs; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            bool ok = fn();
            auto t1 = std::chrono::steady_clock::now();
            if (!ok) {
                fprintf(stderr, "FATAL [E2E]: %s steady run %d/%d returned false!\n", name, r + 1, runs);
                all_ok = false;
                return false;
            }
            times[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            sum_ms += times[r];
        }
        double mean_ms = sum_ms / runs;
        double var = 0.0;
        if (runs > 1) {
            for (double t : times) var += (t - mean_ms) * (t - mean_ms);
            var /= (double)(runs - 1);
        }
        double cv_pct = (mean_ms > 0.0) ? (100.0 * std::sqrt(var) / mean_ms) : 0.0;
        double med_ms = 0.0, p95_ms = 0.0;
        guomi::compute_percentiles(times, med_ms, p95_ms);
        double ops = (mean_ms > 0.0) ? ((double)batch / (mean_ms * 1e-3)) : 0.0;
        double gbps = (payload_bytes > 0 && mean_ms > 0.0) ? (((double)payload_bytes * 8.0) / (mean_ms * 1e6)) : 0.0;

        char first_col[24];
        if (is_first_api_call) snprintf(first_col, sizeof(first_col), "%7.2f ms", first_ms);
        else                   snprintf(first_col, sizeof(first_col), "    (warm)");

        if (payload_bytes > 0) {
            printf("%-45s | N=%7zu | 1st=%s | mean=%7.2f med=%7.2f p95=%7.2f ms (CV=%4.2f%%) | %11.1f op/s | %6.2f Gbps\n",
                   name, batch, first_col, mean_ms, med_ms, p95_ms, cv_pct, ops, gbps);
        } else {
            printf("%-45s | N=%7zu | 1st=%s | mean=%7.2f med=%7.2f p95=%7.2f ms (CV=%4.2f%%) | %11.1f op/s | %7.3f us/item\n",
                   name, batch, first_col, mean_ms, med_ms, p95_ms, cv_pct, ops, (mean_ms * 1000.0) / (double)batch);
        }
        fflush(stdout);

        rec_out.tier = tier_tag;
        rec_out.family = fam_tag;
        rec_out.operation = name;
        rec_out.kernel_path = "host-public-api";
        rec_out.batch_size = batch;
        rec_out.n_unique = batch;
        rec_out.payload_bytes = payload_bytes;
        rec_out.includes_h2d_d2h = true;
        rec_out.includes_csprng = includes_csprng;
        rec_out.verified = false;
        rec_out.first_ms = is_first_api_call ? first_ms : -1.0;
        rec_out.res.name = name;
        rec_out.res.batch_size = batch;
        rec_out.res.mean_ms = mean_ms;
        rec_out.res.median_ms = med_ms;
        rec_out.res.p95_ms = p95_ms;
        rec_out.res.min_ms = *std::min_element(times.begin(), times.end());
        rec_out.res.max_ms = *std::max_element(times.begin(), times.end());
        rec_out.res.std_ms = std::sqrt(var);
        rec_out.res.cv_pct = cv_pct;
        rec_out.res.throughput_ops = ops;
        rec_out.res.throughput_gbps = gbps;
        rec_out.res.raw_ms = std::move(times);
        return true;
    };

    auto commit_record = [&](guomi::BenchLogRecord& rec, bool verified, const char* vmethod,
                             size_t n_checked, size_t n_attempted = 0, size_t n_rt_checked = 0, bool tamper_chk = false) {
        rec.verified = verified;
        rec.verify_method = vmethod;
        rec.n_checked = n_checked;
        rec.n_attempted = (n_attempted > 0) ? n_attempted : rec.batch_size;
        rec.n_roundtrip_checked = n_rt_checked;
        rec.checked_runs = 1;
        rec.tamper_checked = tamper_chk;
        if (!guomi::append_bench_jsonl(rec)) {
            all_ok = false;
        }
    };

    // 1. SM3 Full-Message Padded E2E (1024B x 65536 = 64 MiB, full 65,536/65,536 CPU reference verification!)
    {
        const size_t N = 65536, L = 1024;
        std::vector<uint8_t> msgs(N * L), dig(N * 32, 0);
        fill_prng_bytes(msgs.data(), msgs.size(), 0x534D334532450001ULL);
        std::vector<size_t> offs(N), lens(N, L);
        for (size_t i = 0; i < N; ++i) offs[i] = i * L;
        guomi::BenchLogRecord rec_sm3;
        if (measure_e2e(rec_sm3, "SM3 Full-Msg Padded E2E (1024B, 64 MiB)", N, N * L, default_runs, true, false, [&]() -> bool {
            return guomi::sm3::hash_messages_batch_cuda(msgs.data(), offs.data(), lens.data(), dig.data(), N);
        }, "T3", "SM3")) {
            size_t ok_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                uint8_t ref[32];
                guomi::sm3::sm3_cpu(msgs.data() + offs[i], lens[i], ref);
                if (std::memcmp(ref, dig.data() + i * 32, 32) == 0) ++ok_cnt;
            }
            bool distinct = (std::memcmp(dig.data(), dig.data() + 32, 32) != 0);
            bool sm3_ok = (ok_cnt == N) && distinct;
            commit_record(rec_sm3, sm3_ok, "cpu_ref_full", ok_cnt, N, 0, false);
            printf("  [E2E Check] SM3 CPU ref match: %zu/%zu full + distinct=%d : %s\n",
                   ok_cnt, N, distinct ? 1 : 0, sm3_ok ? "PASS" : "FAIL");
            require_true(sm3_ok, "SM3 Full-Msg E2E output verification");
        }

        // 1b. SM3-HMAC Shared-Key E2E (1024B x 65536 = 64 MiB, full 65,536/65,536 CPU ref verification!)
        uint8_t hkey[32];
        fill_prng_bytes(hkey, 32, 0x534D33484D414311ULL);
        std::vector<uint8_t> mac_gpu(N * 32, 0), mac_cpu(N * 32, 0);
        guomi::BenchLogRecord rec_hmac_s;
        if (measure_e2e(rec_hmac_s, "SM3-HMAC Shared-Key E2E (1024B, 64 MiB)", N, N * L, default_runs, true, false, [&]() -> bool {
            return guomi::sm3::hmac_messages_batch_cuda(hkey, 32, msgs.data(), offs.data(), lens.data(), mac_gpu.data(), N);
        }, "T3", "SM3")) {
            bool cpu_ok = (guomi::sm3::hmac_messages_batch_cpu(hkey, 32, msgs.data(), offs.data(), lens.data(), mac_cpu.data(), N) == guomi::Status::Ok);
            size_t ok_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (cpu_ok && std::memcmp(mac_cpu.data() + i * 32, mac_gpu.data() + i * 32, 32) == 0) ++ok_cnt;
            }
            bool distinct = (std::memcmp(mac_gpu.data(), mac_gpu.data() + 32, 32) != 0);
            bool hs_ok = (ok_cnt == N) && distinct;
            commit_record(rec_hmac_s, hs_ok, "cpu_ref_full", ok_cnt, N, 0, false);
            printf("  [E2E Check] SM3-HMAC Shared-Key CPU ref match: %zu/%zu full + distinct=%d : %s\n",
                   ok_cnt, N, distinct ? 1 : 0, hs_ok ? "PASS" : "FAIL");
            require_true(hs_ok, "SM3-HMAC Shared-Key E2E output verification");
        }

        // 1c. SM3-HMAC Multi-Key E2E (65,536 distinct 32B keys x 1024B = 64 MiB, full CPU ref verification!)
        std::vector<uint8_t> mkeys(N * 32);
        fill_prng_bytes(mkeys.data(), mkeys.size(), 0x534D33484D414322ULL);
        std::vector<size_t> koffs(N), klens(N, 32);
        for (size_t i = 0; i < N; ++i) koffs[i] = i * 32;
        guomi::BenchLogRecord rec_hmac_m;
        if (measure_e2e(rec_hmac_m, "SM3-HMAC Multi-Key E2E (1024B, 64 MiB)", N, N * L, default_runs, true, false, [&]() -> bool {
            return guomi::sm3::hmac_multi_key_batch_cuda(mkeys.data(), koffs.data(), klens.data(),
                                                         msgs.data(), offs.data(), lens.data(), mac_gpu.data(), N);
        }, "T3", "SM3")) {
            bool cpu_ok = (guomi::sm3::hmac_multi_key_batch_cpu(mkeys.data(), koffs.data(), klens.data(),
                                                                msgs.data(), offs.data(), lens.data(), mac_cpu.data(), N) == guomi::Status::Ok);
            size_t ok_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (cpu_ok && std::memcmp(mac_cpu.data() + i * 32, mac_gpu.data() + i * 32, 32) == 0) ++ok_cnt;
            }
            bool distinct = (std::memcmp(mac_gpu.data(), mac_gpu.data() + 32, 32) != 0);
            bool hm_ok = (ok_cnt == N) && distinct;
            commit_record(rec_hmac_m, hm_ok, "cpu_ref_full", ok_cnt, N, 0, false);
            printf("  [E2E Check] SM3-HMAC Multi-Key CPU ref match: %zu/%zu full + distinct=%d : %s\n",
                   ok_cnt, N, distinct ? 1 : 0, hm_ok ? "PASS" : "FAIL");
            require_true(hm_ok, "SM3-HMAC Multi-Key E2E output verification");
        }
    }

    // 2. SM4-CTR128 & SM4-ECB E2E (64 MiB SplitMix64 payload + 64-block CPU ref + full 64 MiB roundtrip)
    {
        const size_t bytes = 64ULL << 20;
        const size_t total_blocks = bytes / 16;
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        std::vector<uint8_t> in(bytes), out(bytes, 0), dec(bytes, 0);
        fill_prng_bytes(in.data(), bytes, 0x534D344532450002ULL);

        guomi::BenchLogRecord rec_ctr;
        if (measure_e2e(rec_ctr, "SM4-CTR128 E2E (64 MiB, 1-key)", total_blocks, bytes, default_runs, true, false, [&]() -> bool {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            return guomi::sm4::sm4_ctr_crypt_cuda(st, in.data(), out.data(), bytes);
        }, "T3", "SM4")) {
            const size_t ref_blocks = 64;
            std::vector<uint8_t> ref(ref_blocks * 16);
            sm4_ctr128_cpu_ref(key, iv, in.data(), ref.data(), ref.size());
            size_t cpu_ok_blks = 0;
            for (size_t b = 0; b < ref_blocks; ++b) {
                if (std::memcmp(ref.data() + b * 16, out.data() + b * 16, 16) == 0) ++cpu_ok_blks;
            }
            guomi::sm4::Sm4CtrState st_dec;
            guomi::sm4::sm4_ctr_init(st_dec, key, iv, guomi::sm4::CtrMode::CTR128);
            bool ok_dec = guomi::sm4::sm4_ctr_crypt_cuda(st_dec, out.data(), dec.data(), bytes);
            bool eq_pt  = ok_dec && (std::memcmp(in.data(), dec.data(), bytes) == 0);
            bool ctr_ok = (cpu_ok_blks == ref_blocks) && eq_pt;
            commit_record(rec_ctr, ctr_ok, "cpu_ref_sampled+gpu_roundtrip", cpu_ok_blks, ref_blocks, eq_pt ? total_blocks : 0, false);
            printf("  [E2E Check] SM4-CTR128 CPU ref=%zu/%zu blks + 64 MiB roundtrip=%d : %s\n",
                   cpu_ok_blks, ref_blocks, eq_pt ? 1 : 0, ctr_ok ? "PASS" : "FAIL");
            require_true(ctr_ok, "SM4-CTR128 E2E CPU & roundtrip verification");
        }

        guomi::BenchLogRecord rec_ecb;
        if (measure_e2e(rec_ecb, "SM4-ECB E2E (64 MiB, 1-key)", total_blocks, bytes, default_runs, true, false, [&]() -> bool {
            return guomi::sm4::sm4_ecb_crypt_cuda(key, in.data(), out.data(), bytes, false);
        }, "T3", "SM4")) {
            uint32_t rk[32];
            guomi::sm4::sm4_set_key_cpu(key, rk, false);
            const size_t ref_blocks = 64;
            size_t cpu_ok_blks = 0;
            for (size_t i = 0; i < ref_blocks; ++i) {
                size_t blk = (i < 32) ? i : (total_blocks - (ref_blocks - i));
                uint8_t ref[16];
                guomi::sm4::sm4_ecb_block_cpu(in.data() + blk * 16, ref, rk);
                if (std::memcmp(ref, out.data() + blk * 16, 16) == 0) ++cpu_ok_blks;
            }
            bool ok_dec = guomi::sm4::sm4_ecb_crypt_cuda(key, out.data(), dec.data(), bytes, true);
            bool eq_pt  = ok_dec && (std::memcmp(in.data(), dec.data(), bytes) == 0);
            bool ecb_ok = (cpu_ok_blks == ref_blocks) && eq_pt;
            commit_record(rec_ecb, ecb_ok, "cpu_ref_sampled+gpu_roundtrip", cpu_ok_blks, ref_blocks, eq_pt ? total_blocks : 0, false);
            printf("  [E2E Check] SM4-ECB CPU ref=%zu/%zu blks + 64 MiB roundtrip=%d    : %s\n",
                   cpu_ok_blks, ref_blocks, eq_pt ? 1 : 0, ecb_ok ? "PASS" : "FAIL");
            require_true(ecb_ok, "SM4-ECB E2E CPU & roundtrip verification");
        }

        // 2c-2d. SM4-GCM Single-Stream AEAD Encrypt & Decrypt E2E (64 MiB, 1-key, full CPU ref + atomic tamper check!)
        const uint8_t gcm_iv[12] = {0x00,0x00,0x12,0x34,0x56,0x78,0x00,0x00,0x00,0x00,0xab,0xcd};
        const uint8_t gcm_aad[20] = {
            0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xab,0xad,0xda,0xd2
        };
        uint8_t gcm_tag[16] = {0};
        guomi::BenchLogRecord rec_gcm_e, rec_gcm_d;
        bool ok_ge = measure_e2e(rec_gcm_e, "SM4-GCM Encrypt E2E (64 MiB, 1-key)", total_blocks, bytes, default_runs, true, false, [&]() -> bool {
            return guomi::sm4::sm4_gcm_encrypt_cuda(key, gcm_iv, 12, gcm_aad, 20, in.data(), out.data(), bytes, gcm_tag, 16);
        }, "T3", "SM4");
        bool ok_gd = ok_ge && measure_e2e(rec_gcm_d, "SM4-GCM Decrypt E2E (64 MiB, 1-key)", total_blocks, bytes, default_runs, true, false, [&]() -> bool {
            return guomi::sm4::sm4_gcm_decrypt_cuda(key, gcm_iv, 12, gcm_aad, 20, out.data(), dec.data(), bytes, gcm_tag, 16);
        }, "T3", "SM4");
        if (ok_gd) {
            std::vector<uint8_t> cpu_dec(bytes, 0);
            bool cpu_ok = (guomi::sm4::sm4_gcm_decrypt_cpu(key, gcm_iv, 12, gcm_aad, 20, out.data(), cpu_dec.data(), bytes, gcm_tag, 16) == guomi::Status::Ok)
                       && (std::memcmp(in.data(), cpu_dec.data(), bytes) == 0);
            bool gpu_rt = (std::memcmp(in.data(), dec.data(), bytes) == 0);
            uint8_t bad_tag[16];
            std::memcpy(bad_tag, gcm_tag, 16);
            bad_tag[0] ^= 0x01u;
            std::vector<uint8_t> sent(bytes, 0x5Au);
            bool tamper_rej = !guomi::sm4::sm4_gcm_decrypt_cuda(key, gcm_iv, 12, gcm_aad, 20, out.data(), sent.data(), bytes, bad_tag, 16);
            bool sent_clean = tamper_rej;
            for (size_t k : {size_t(0), size_t(17), bytes / 2, bytes - 1}) {
                if (sent[k] != 0x5Au) sent_clean = false;
            }
            bool gcm_ok = cpu_ok && gpu_rt && sent_clean;
            commit_record(rec_gcm_e, gcm_ok, "cpu_ref_full+tamper", cpu_ok ? total_blocks : 0, total_blocks, gpu_rt ? total_blocks : 0, sent_clean);
            commit_record(rec_gcm_d, gcm_ok, "cpu_ref_full+tamper", cpu_ok ? total_blocks : 0, total_blocks, gpu_rt ? total_blocks : 0, sent_clean);
            printf("  [E2E Check] SM4-GCM 64 MiB CPU full=%d + GPU rt=%d + atomic tamper=%d : %s\n",
                   cpu_ok ? 1 : 0, gpu_rt ? 1 : 0, sent_clean ? 1 : 0, gcm_ok ? "PASS" : "FAIL");
            require_true(gcm_ok, "SM4-GCM Single-Stream E2E CPU & atomic tamper verification");
        } else if (ok_ge) {
            commit_record(rec_gcm_e, false, "cpu_ref_full+tamper", 0, total_blocks, 0, false);
        }

        // 2e-2f. SM4-GCM Batch Multi-Key AEAD Encrypt & Decrypt E2E (16,384 distinct keys x 1024B = 16 MiB!)
        {
            const size_t NB = 16384, LB = 1024, AB = 16;
            const size_t b_bytes = NB * LB;
            std::vector<uint8_t> bk(NB * 16), biv(NB * 12), baad(NB * AB), bpt(b_bytes), bct(b_bytes, 0), bdec(b_bytes, 0);
            std::vector<uint8_t> btag(NB * 16, 0), bval(NB, 0);
            std::vector<size_t> bao(NB), bal(NB, AB), bmo(NB), bml(NB, LB);
            fill_prng_bytes(bk.data(),   bk.size(),   0x534D344742450001ULL);
            fill_prng_bytes(biv.data(),  biv.size(),  0x534D344742450002ULL);
            fill_prng_bytes(baad.data(), baad.size(), 0x534D344742450003ULL);
            fill_prng_bytes(bpt.data(),  bpt.size(),  0x534D344742450004ULL);
            for (size_t i = 0; i < NB; ++i) { bao[i] = i * AB; bmo[i] = i * LB; }

            guomi::BenchLogRecord rec_gbe, rec_gbd;
            bool ok_gbe = measure_e2e(rec_gbe, "SM4-GCM Batch Encrypt E2E (1024B, 16 MiB)", NB, b_bytes, default_runs, true, false, [&]() -> bool {
                return guomi::sm4::sm4_gcm_encrypt_batch_cuda(bk.data(), biv.data(), baad.data(), bao.data(), bal.data(),
                                                              bpt.data(), bct.data(), bmo.data(), bml.data(), btag.data(), 16, NB);
            }, "T3", "SM4");
            bool ok_gbd = ok_gbe && measure_e2e(rec_gbd, "SM4-GCM Batch Decrypt E2E (1024B, 16 MiB)", NB, b_bytes, default_runs, true, false, [&]() -> bool {
                return guomi::sm4::sm4_gcm_decrypt_batch_cuda(bk.data(), biv.data(), baad.data(), bao.data(), bal.data(),
                                                              bct.data(), bdec.data(), bmo.data(), bml.data(), btag.data(), 16, bval.data(), NB);
            }, "T3", "SM4");
            if (ok_gbd) {
                std::vector<uint8_t> cpu_ct(b_bytes, 0), cpu_tag(NB * 16, 0);
                bool cpu_ok = (guomi::sm4::sm4_gcm_encrypt_batch_cpu(bk.data(), biv.data(), baad.data(), bao.data(), bal.data(),
                                                                     bpt.data(), cpu_ct.data(), bmo.data(), bml.data(), cpu_tag.data(), 16, NB) == guomi::Status::Ok);
                size_t ok_cnt = 0, rt_cnt = 0;
                for (size_t i = 0; i < NB; ++i) {
                    if (cpu_ok && std::memcmp(bct.data() + i * LB, cpu_ct.data() + i * LB, LB) == 0 &&
                        std::memcmp(btag.data() + i * 16, cpu_tag.data() + i * 16, 16) == 0) ++ok_cnt;
                    if (bval[i] == 1u && std::memcmp(bdec.data() + i * LB, bpt.data() + i * LB, LB) == 0) ++rt_cnt;
                }
                // RUP-safe tamper check on packet 0
                uint8_t t_tag[16], t_val = 1u;
                std::memcpy(t_tag, btag.data(), 16);
                t_tag[0] ^= 0x01u;
                std::vector<uint8_t> t_pt(LB, 0xCCu);
                size_t z0 = 0;
                bool t_call = guomi::sm4::sm4_gcm_decrypt_batch_cuda(bk.data(), biv.data(), baad.data(), &z0, &AB,
                                                                     bct.data(), t_pt.data(), &z0, &LB, t_tag, 16, &t_val, 1);
                bool rup_zero = t_call && (t_val == 0u);
                for (size_t j = 0; j < LB && rup_zero; ++j) if (t_pt[j] != 0u) rup_zero = false;
                bool gb_ok = (ok_cnt == NB) && (rt_cnt == NB) && rup_zero;
                commit_record(rec_gbe, gb_ok, "cpu_ref_full+tamper", ok_cnt, NB, rt_cnt, rup_zero);
                commit_record(rec_gbd, gb_ok, "cpu_ref_full+tamper", ok_cnt, NB, rt_cnt, rup_zero);
                printf("  [E2E Check] SM4-GCM Batch CPU=%zu/%zu + GPU rt=%zu/%zu + RUP tamper=%d : %s\n",
                       ok_cnt, NB, rt_cnt, NB, rup_zero ? 1 : 0, gb_ok ? "PASS" : "FAIL");
                require_true(gb_ok, "SM4-GCM Batch E2E CPU & RUP tamper verification");
            } else if (ok_gbe) {
                commit_record(rec_gbe, false, "cpu_ref_full+tamper", 0, NB, 0, false);
            }
        }
    }

    // 3. SM2 Multi-Key + Distinct Multi-ID Message-Level Sign/Verify E2E (4,096/4,096 UNIQUE keys, IDs, msgs!)
    {
        const size_t N = 4096;
        std::vector<uint8_t> priv(N * 32), pub(N * 64), sig(N * 64), valid(N, 0);
        std::vector<uint8_t> ids; ids.reserve(N * 20);
        std::vector<uint8_t> msgs(N * 64);
        std::vector<size_t> ioff(N), ilen(N), moff(N), mlen(N, 64);

        fill_sm2_privkeys(priv.data(), N, 0x534D324532450003ULL);
        fill_prng_bytes(msgs.data(), msgs.size(), 0x534D324D53470003ULL);
        for (size_t i = 0; i < N; ++i) {
            char id_buf[24];
            int len = snprintf(id_buf, sizeof(id_buf), (i & 1u) ? "uid_%06zu_cn" : "uid_%06zu_guomi", i);
            ioff[i] = ids.size();
            ilen[i] = (size_t)len;
            ids.insert(ids.end(), reinterpret_cast<const uint8_t*>(id_buf), reinterpret_cast<const uint8_t*>(id_buf) + len);
            moff[i] = i * 64;
        }
        size_t uniq_priv = count_unique_fixed(priv.data(), N, 32);
        size_t uniq_ids  = count_unique_var(ids.data(), ioff.data(), ilen.data(), N);
        size_t uniq_msgs = count_unique_fixed(msgs.data(), N, 64);
        printf("  [Input Audit] SM2 distinctness: privkeys=%zu/%zu, IDs=%zu/%zu, msgs=%zu/%zu\n",
               uniq_priv, N, uniq_ids, N, uniq_msgs, N);
        require_true(uniq_priv == N && uniq_ids == N && uniq_msgs == N, "SM2 100% distinct privkeys/IDs/msgs");

        if (require_true(guomi::sm2::pubkey_from_privkey_cuda(priv.data(), pub.data(), N),
                         "SM2 pubkey_from_privkey_cuda")) {
            require_true(count_unique_fixed(pub.data(), N, 64) == N, "SM2 100% distinct pubkeys");

            // 3a. Raw 64-byte (r || s) Sign (includes CSPRNG!) & Verify E2E
            guomi::BenchLogRecord rec_sign, rec_ver;
            bool ok_s = measure_e2e(rec_sign, "SM2 Msg Sign E2E (multi-key/ID, raw 64B)", N, 0, default_runs, true, true, [&]() -> bool {
                return guomi::sm2::sign_messages_batch_cuda(priv.data(), pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), N);
            }, "T3", "SM2");
            bool ok_v = ok_s && measure_e2e(rec_ver, "SM2 Msg Verify E2E (multi-key/ID, raw 64B)", N, 0, default_runs, true, false, [&]() -> bool {
                return guomi::sm2::verify_messages_batch_cuda(pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), valid.data(), N);
            }, "T3", "SM2");
            if (ok_v) {
                size_t pass_cnt = 0;
                for (uint8_t v : valid) pass_cnt += (v != 0);
                uint8_t bad_sig[64], bad_ok = 1;
                std::memcpy(bad_sig, sig.data(), 64);
                bad_sig[0] ^= 0x01u;
                bool ok_tamper_call = guomi::sm2::verify_messages_batch_cuda(
                    pub.data(), ids.data(), &ioff[0], &ilen[0], msgs.data(), &moff[0], &mlen[0], bad_sig, &bad_ok, 1);
                bool sm2_ok = (pass_cnt == N) && ok_tamper_call && (bad_ok == 0);
                commit_record(rec_sign, sm2_ok, "gpu_verify_full+tamper", pass_cnt, N, 0, ok_tamper_call && (bad_ok == 0));
                commit_record(rec_ver,  sm2_ok, "gpu_verify_full+tamper", pass_cnt, N, 0, ok_tamper_call && (bad_ok == 0));
                printf("  [E2E Check] SM2 Raw Verify (multi-ID): %zu / %zu valid + tamper rejected=%d : %s\n",
                       pass_cnt, N, (bad_ok == 0) ? 1 : 0, sm2_ok ? "PASS" : "FAIL");
                require_true(sm2_ok, "SM2 Msg-Level Raw E2E verify count & tamper check");
            } else if (ok_s) {
                commit_record(rec_sign, false, "gpu_verify_full+tamper", 0, N, 0, false);
            }

            // 3b. Full ASN.1 DER Sign+Encode (includes CSPRNG!) & DER-Decode+Verify E2E
            std::vector<uint8_t> der_buf(N * 72, 0);
            std::vector<size_t>  der_len(N, 0);
            std::vector<uint8_t> sig_dec(N * 64, 0), valid_der(N, 0);
            guomi::BenchLogRecord rec_sder, rec_vder;
            bool ok_sd = measure_e2e(rec_sder, "SM2 Msg Sign+DER E2E (multi-key/ID, DER)", N, 0, default_runs, false, true, [&]() -> bool {
                if (!guomi::sm2::sign_messages_batch_cuda(priv.data(), pub.data(),
                        ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), N))
                    return false;
                for (size_t i = 0; i < N; ++i) {
                    size_t dl = 72;
                    if (!guomi::sm2::sig_raw_to_der_cpu(sig.data() + i * 64, der_buf.data() + i * 72, &dl))
                        return false;
                    der_len[i] = dl;
                }
                return true;
            }, "T3", "SM2");
            bool ok_vd = ok_sd && measure_e2e(rec_vder, "SM2 Msg DER+Verify E2E (multi-key/ID, DER)", N, 0, default_runs, false, false, [&]() -> bool {
                for (size_t i = 0; i < N; ++i) {
                    if (!guomi::sm2::sig_der_to_raw_cpu(der_buf.data() + i * 72, der_len[i], sig_dec.data() + i * 64))
                        return false;
                }
                return guomi::sm2::verify_messages_batch_cuda(pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig_dec.data(), valid_der.data(), N);
            }, "T3", "SM2");
            if (ok_vd) {
                size_t pass_cnt = 0;
                bool der_ok_all = true;
                for (size_t i = 0; i < N; ++i) {
                    pass_cnt += (valid_der[i] != 0);
                    if (der_len[i] < 8 || der_len[i] > 72 || der_buf[i * 72] != 0x30u) der_ok_all = false;
                    if (std::memcmp(sig_dec.data() + i * 64, sig.data() + i * 64, 64) != 0) der_ok_all = false;
                }
                uint8_t bad_der[72], bad_raw[64], bad_ok = 1;
                std::memcpy(bad_der, der_buf.data(), der_len[0]);
                bad_der[der_len[0] - 1] ^= 0x01u;
                bool tampered_rejected = false;
                if (!guomi::sm2::sig_der_to_raw_cpu(bad_der, der_len[0], bad_raw)) {
                    tampered_rejected = true;
                } else {
                    bool ok_c = guomi::sm2::verify_messages_batch_cuda(
                        pub.data(), ids.data(), &ioff[0], &ilen[0], msgs.data(), &moff[0], &mlen[0], bad_raw, &bad_ok, 1);
                    tampered_rejected = ok_c && (bad_ok == 0);
                }
                bool der_ok = (pass_cnt == N) && der_ok_all && tampered_rejected;
                commit_record(rec_sder, der_ok, "gpu_verify_full+der_rt+tamper", pass_cnt, N, der_ok_all ? N : 0, tampered_rejected);
                commit_record(rec_vder, der_ok, "gpu_verify_full+der_rt+tamper", pass_cnt, N, der_ok_all ? N : 0, tampered_rejected);
                printf("  [E2E Check] SM2 DER Verify (multi-ID): %zu / %zu valid + DER rt=%d + tamper=%d : %s\n",
                       pass_cnt, N, der_ok_all ? 1 : 0, tampered_rejected ? 1 : 0, der_ok ? "PASS" : "FAIL");
                require_true(der_ok, "SM2 Msg-Level DER E2E verify count & tamper check");
            } else if (ok_sd) {
                commit_record(rec_sder, false, "gpu_verify_full+der_rt+tamper", 0, N, 0, false);
            }
        }
    }

    // 4. SM9 GB/T 38635.2 Full-Protocol E2E (0 MB persistent table, 1,024/1,024 unique IDs/msgs/rA/rB!)
    {
        const size_t N = 1024;
        uint8_t ks[32] = {0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
                          0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4};
        uint8_t ke[32] = {0x00,0x01,0xED,0xEE,0x37,0x78,0xF4,0x41,0xF8,0xDE,0xA3,0xD9,0xFA,0x0A,0xCC,0x4E,
                          0x07,0xEE,0x36,0xC9,0x3F,0x9A,0x08,0x61,0x8A,0xF4,0xAD,0x85,0xCE,0xDE,0x1C,0x22};
        uint8_t ppubs[129], ppube[65];
        require_true(guomi::sm9::sm9_ibs_master_pubkey_cuda(ks, ppubs), "SM9 IBS master pubkey");
        require_true(guomi::sm9::sm9_ibe_master_pubkey_cuda(ke, ppube), "SM9 IBE/KA master pubkey");

        std::vector<uint8_t> idsA(N * 16), idsB(N * 16), msgs(N * 64);
        std::vector<size_t> ioff(N), ilenA(N, 12), ilenB(N, 12), moff(N), mlen(N, 64);
        fill_prng_bytes(msgs.data(), msgs.size(), 0x534D394D53470004ULL);
        for (size_t i = 0; i < N; ++i) {
            snprintf(reinterpret_cast<char*>(idsA.data() + i * 16), 16, "alice_%06zu", i);
            snprintf(reinterpret_cast<char*>(idsB.data() + i * 16), 16, "bob___%06zu", i);
            ioff[i] = i * 16; moff[i] = i * 64;
        }
        std::vector<uint8_t> rA(N * 32), rB(N * 32);
        fill_sm9_scalars(rA.data(), N, 0x534D394B41524101ULL);
        fill_sm9_scalars(rB.data(), N, 0x534D394B41524202ULL);
        size_t u_idA = count_unique_var(idsA.data(), ioff.data(), ilenA.data(), N);
        size_t u_idB = count_unique_var(idsB.data(), ioff.data(), ilenB.data(), N);
        size_t u_msg = count_unique_fixed(msgs.data(), N, 64);
        size_t u_rA  = count_unique_fixed(rA.data(), N, 32);
        size_t u_rB  = count_unique_fixed(rB.data(), N, 32);
        printf("  [Input Audit] SM9 distinctness: idA=%zu/%zu, idB=%zu/%zu, msgs=%zu/%zu, rA=%zu/%zu, rB=%zu/%zu\n",
               u_idA, N, u_idB, N, u_msg, N, u_rA, N, u_rB, N);
        require_true(u_idA == N && u_idB == N && u_msg == N && u_rA == N && u_rB == N, "SM9 100% distinct inputs");

        std::vector<uint8_t> dsA(N * 65), deB(N * 129), h32(N * 32), s65(N * 65), valid(N, 0);
        std::vector<uint8_t> C65(N * 65), Kenc(N * 32, 0), Kdec(N * 32, 0);

        // 4a. SM9-IBS KeyGen + Sign (includes CSPRNG!) + Verify
        guomi::BenchLogRecord rec_ibs_kg, rec_ibs_s, rec_ibs_v;
        bool ok_kg = measure_e2e(rec_ibs_kg, "SM9-IBS KeyGen E2E (0 MB tbl, warm)", N, 0, default_runs, true, false, [&]() -> bool {
            return guomi::sm9::sm9_ibs_keygen_batch_cuda(ks, idsA.data(), ioff.data(), ilenA.data(), dsA.data(), N);
        }, "T3", "SM9");
        bool ok_is = ok_kg && measure_e2e(rec_ibs_s, "SM9-IBS Sign E2E (0 MB tbl, 64B msg)", N, 0, default_runs, true, true, [&]() -> bool {
            return guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsA.data(), msgs.data(), moff.data(), mlen.data(),
                                                       h32.data(), s65.data(), N);
        }, "T3", "SM9");
        bool ok_iv = ok_is && measure_e2e(rec_ibs_v, "SM9-IBS Verify E2E (0 MB tbl, 64B msg)", N, 0, default_runs, true, false, [&]() -> bool {
            return guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, idsA.data(), ioff.data(), ilenA.data(),
                msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), valid.data(), N);
        }, "T3", "SM9");
        if (ok_iv) {
            size_t pass_cnt = 0;
            for (uint8_t v : valid) pass_cnt += (v != 0);
            uint8_t bad_h[32], bad_ok = 1;
            std::memcpy(bad_h, h32.data(), 32);
            bad_h[0] ^= 0x01u;
            size_t z0 = 0, l12 = 12, l64 = 64;
            bool ok_t = guomi::sm9::sm9_ibs_verify_batch_cuda(
                ppubs, idsA.data(), &z0, &l12, msgs.data(), &z0, &l64, bad_h, s65.data(), &bad_ok, 1);
            bool ibs_ok = (pass_cnt == N) && ok_t && (bad_ok == 0);
            commit_record(rec_ibs_kg, ibs_ok, "gpu_verify_full+tamper", pass_cnt, N, 0, ok_t && (bad_ok == 0));
            commit_record(rec_ibs_s,  ibs_ok, "gpu_verify_full+tamper", pass_cnt, N, 0, ok_t && (bad_ok == 0));
            commit_record(rec_ibs_v,  ibs_ok, "gpu_verify_full+tamper", pass_cnt, N, 0, ok_t && (bad_ok == 0));
            printf("  [E2E Check] SM9-IBS Verify: %zu / %zu valid + tamper rejected=%d : %s\n",
                   pass_cnt, N, (bad_ok == 0) ? 1 : 0, ibs_ok ? "PASS" : "FAIL");
            require_true(ibs_ok, "SM9-IBS E2E verify count & tamper check");
        } else {
            if (ok_kg) commit_record(rec_ibs_kg, false, "gpu_verify_full+tamper", 0, N, 0, false);
            if (ok_is) commit_record(rec_ibs_s,  false, "gpu_verify_full+tamper", 0, N, 0, false);
        }

        // 4b. SM9-IBE KEM Encap (includes CSPRNG!) + Decap + ciphertext tamper check
        guomi::BenchLogRecord rec_enc, rec_dec;
        bool ok_enc = measure_e2e(rec_enc, "SM9-IBE KEM Encap E2E (0 MB tbl, 32B)", N, 0, default_runs, true, true, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, idsB.data(), ioff.data(), ilenB.data(),
                                                            32, C65.data(), Kenc.data(), N);
        }, "T3", "SM9");
        bool ok_ikg = require_true(guomi::sm9::sm9_ibe_keygen_batch_cuda(ke, idsB.data(), ioff.data(), ilenB.data(), deB.data(), N),
                                   "SM9-IBE KeyGen");
        bool ok_dec = ok_enc && ok_ikg && measure_e2e(rec_dec, "SM9-IBE KEM Decap E2E (0 MB tbl, 32B)", N, 0, default_runs, true, false, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_decap_batch_cuda(deB.data(), idsB.data(), ioff.data(), ilenB.data(),
                                                            C65.data(), 32, Kdec.data(), N);
        }, "T3", "SM9");
        if (ok_dec) {
            size_t match_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (std::memcmp(Kenc.data() + i * 32, Kdec.data() + i * 32, 32) == 0) ++match_cnt;
            }
            uint8_t bad_C[65], bad_K[32];
            std::memcpy(bad_C, C65.data(), 65);
            bad_C[64] ^= 0x01u;
            bool tamper_rej = !guomi::sm9::sm9_ibe_kem_decap_batch_cuda(
                deB.data(), idsB.data(), &ioff[0], &ilenB[0], bad_C, 32, bad_K, 1);
            bool distinct = (std::memcmp(Kenc.data(), Kenc.data() + 32, 32) != 0);
            bool kem_ok = (match_cnt == N) && distinct && tamper_rej;
            commit_record(rec_enc, kem_ok, "bilateral_agreement+tamper", match_cnt, N, match_cnt, tamper_rej);
            commit_record(rec_dec, kem_ok, "bilateral_agreement+tamper", match_cnt, N, match_cnt, tamper_rej);
            printf("  [E2E Check] SM9-IBE KEM Encap==Decap: %zu / %zu matched (distinct=%d, tamper=%d) : %s\n",
                   match_cnt, N, distinct ? 1 : 0, tamper_rej ? 1 : 0, kem_ok ? "PASS" : "FAIL");
            require_true(kem_ok, "SM9-IBE KEM E2E key agreement & tamper check");
        } else if (ok_enc) {
            commit_record(rec_enc, false, "bilateral_agreement+tamper", 0, N, 0, false);
        }

        // 4c. SM9-KA Bilateral Key Exchange E2E (caller-supplied distinct rA/rB -> includes_csprng=false)
        std::vector<uint8_t> deA_ka(N * 129), deB_ka(N * 129);
        std::vector<uint8_t> RA(N * 65), RB(N * 65), SK_A(N * 32, 0), SK_B(N * 32, 0);
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, idsA.data(), ioff.data(), ilenA.data(), deA_ka.data(), N),
                     "SM9-KA KeyGen A");
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, idsB.data(), ioff.data(), ilenB.data(), deB_ka.data(), N),
                     "SM9-KA KeyGen B");
        guomi::BenchLogRecord rec_ka_ex, rec_ka_init, rec_ka_resp;
        bool ok_ex = measure_e2e(rec_ka_ex, "SM9-KA MsgExch E2E (0 MB tbl, H1+Q+rQ)", N, 0, default_runs, true, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, idsB.data(), ioff.data(), ilenB.data(),
                                                              rA.data(), RA.data(), N);
        }, "T3", "SM9");
        bool ok_exB = require_true(guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, idsA.data(), ioff.data(), ilenA.data(),
                                                                              rB.data(), RB.data(), N),
                                   "SM9-KA MsgExchange B");
        bool ok_init = ok_ex && ok_exB && measure_e2e(rec_ka_init, "SM9-KA SKeyGen Initiator E2E (0 MB tbl)", N, 0, default_runs, true, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(
                true, ppube, deA_ka.data(), rA.data(), RA.data(), RB.data(),
                idsA.data(), ioff.data(), ilenA.data(), idsB.data(), ioff.data(), ilenB.data(),
                32, SK_A.data(), N);
        }, "T3", "SM9");
        bool ok_resp = ok_init && measure_e2e(rec_ka_resp, "SM9-KA SKeyGen Responder E2E (0 MB tbl)", N, 0, default_runs, false, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(
                false, ppube, deB_ka.data(), rB.data(), RB.data(), RA.data(),
                idsB.data(), ioff.data(), ilenB.data(), idsA.data(), ioff.data(), ilenA.data(),
                32, SK_B.data(), N);
        }, "T3", "SM9");
        if (ok_resp) {
            size_t match_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (std::memcmp(SK_A.data() + i * 32, SK_B.data() + i * 32, 32) == 0) ++match_cnt;
            }
            uint8_t bad_RB[65], bad_SK[32];
            std::memcpy(bad_RB, RB.data(), 65);
            bad_RB[64] ^= 0x01u;
            bool tamper_rej = !guomi::sm9::sm9_ka_session_key_batch_cuda(
                true, ppube, deA_ka.data(), rA.data(), RA.data(), bad_RB,
                idsA.data(), &ioff[0], &ilenA[0], idsB.data(), &ioff[0], &ilenB[0], 32, bad_SK, 1);
            bool distinct = (std::memcmp(SK_A.data(), SK_A.data() + 32, 32) != 0);
            bool ka_ok = (match_cnt == N) && distinct && tamper_rej;
            commit_record(rec_ka_ex,   ka_ok, "bilateral_agreement+tamper", match_cnt, N, match_cnt, tamper_rej);
            commit_record(rec_ka_init, ka_ok, "bilateral_agreement+tamper", match_cnt, N, match_cnt, tamper_rej);
            commit_record(rec_ka_resp, ka_ok, "bilateral_agreement+tamper", match_cnt, N, match_cnt, tamper_rej);
            printf("  [E2E Check] SM9-KA Bilateral SK_A==SK_B: %zu / %zu matched (distinct=%d, tamper=%d) : %s\n",
                   match_cnt, N, distinct ? 1 : 0, tamper_rej ? 1 : 0, ka_ok ? "PASS" : "FAIL");
            require_true(ka_ok, "SM9-KA Bilateral E2E session key & tamper check");
        } else {
            if (ok_ex)   commit_record(rec_ka_ex,   false, "bilateral_agreement+tamper", 0, N, 0, false);
            if (ok_init) commit_record(rec_ka_init, false, "bilateral_agreement+tamper", 0, N, 0, false);
        }
    }

    // 5. Single-Item (N=1) Steady Host API Latency Probe — EVERY row verified post-timing BEFORE logging!
    {
        printf("\n--- Single-Item (N=1) Steady Host API Latency (%d warm runs, monotonic steady_clock) ---\n", default_runs);
        const size_t z0 = 0, l1024 = 1024, l64 = 64, l12 = 12;
        std::vector<uint8_t> m1024(1024, 0x33u), out1024(1024, 0u), dig32(32, 0u);
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};

        guomi::BenchLogRecord r_n1;
        if (measure_e2e(r_n1, "N=1 SM3 Full-Msg Padded (1024B)", 1, 1024, default_runs, false, false, [&]() -> bool {
            return guomi::sm3::hash_messages_batch_cuda(m1024.data(), &z0, &l1024, dig32.data(), 1);
        }, "T3_N1", "SM3")) {
            uint8_t ref[32];
            guomi::sm3::sm3_cpu(m1024.data(), l1024, ref);
            bool ok_n1 = (std::memcmp(ref, dig32.data(), 32) == 0);
            commit_record(r_n1, ok_n1, "cpu_ref_full", ok_n1 ? 1 : 0);
            require_true(ok_n1, "N=1 SM3 CPU verification");
        }

        if (measure_e2e(r_n1, "N=1 SM3-HMAC (1024B)", 1, 1024, default_runs, false, false, [&]() -> bool {
            return guomi::sm3::hmac_messages_batch_cuda(key, 16, m1024.data(), &z0, &l1024, dig32.data(), 1);
        }, "T3_N1", "SM3")) {
            uint8_t ref[32];
            guomi::sm3::sm3_hmac_cpu(key, 16, m1024.data(), l1024, ref);
            bool ok_n1 = (std::memcmp(ref, dig32.data(), 32) == 0);
            commit_record(r_n1, ok_n1, "cpu_ref_full", ok_n1 ? 1 : 0);
            require_true(ok_n1, "N=1 SM3-HMAC CPU verification");
        }

        if (measure_e2e(r_n1, "N=1 SM4-CTR128 (1024B)", 1, 1024, default_runs, false, false, [&]() -> bool {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            return guomi::sm4::sm4_ctr_crypt_cuda(st, m1024.data(), out1024.data(), 1024);
        }, "T3_N1", "SM4")) {
            std::vector<uint8_t> ref(1024);
            sm4_ctr128_cpu_ref(key, iv, m1024.data(), ref.data(), 1024);
            bool ok_n1 = (std::memcmp(ref.data(), out1024.data(), 1024) == 0);
            commit_record(r_n1, ok_n1, "cpu_ref_full", ok_n1 ? 64 : 0, 64);
            require_true(ok_n1, "N=1 SM4-CTR128 CPU verification");
        }

        if (measure_e2e(r_n1, "N=1 SM4-ECB (1024B)", 1, 1024, default_runs, false, false, [&]() -> bool {
            return guomi::sm4::sm4_ecb_crypt_cuda(key, m1024.data(), out1024.data(), 1024, false);
        }, "T3_N1", "SM4")) {
            uint32_t rk[32];
            guomi::sm4::sm4_set_key_cpu(key, rk, false);
            size_t ok_blks = 0;
            for (size_t b = 0; b < 64; ++b) {
                uint8_t ref[16];
                guomi::sm4::sm4_ecb_block_cpu(m1024.data() + b * 16, ref, rk);
                if (std::memcmp(ref, out1024.data() + b * 16, 16) == 0) ++ok_blks;
            }
            bool ok_n1 = (ok_blks == 64);
            commit_record(r_n1, ok_n1, "cpu_ref_full", ok_blks, 64);
            require_true(ok_n1, "N=1 SM4-ECB CPU verification");
        }

        {
            uint8_t n1_tag[16] = {0}, n1_ref_tag[16] = {0};
            std::vector<uint8_t> n1_ct(1024, 0u), n1_dec(1024, 0u), n1_ref_ct(1024, 0u);
            guomi::BenchLogRecord r_ge1, r_gd1;
            bool ok_e1 = measure_e2e(r_ge1, "N=1 SM4-GCM Encrypt (1024B)", 1, 1024, default_runs, false, false, [&]() -> bool {
                return guomi::sm4::sm4_gcm_encrypt_cuda(key, iv, 12, key, 16, m1024.data(), n1_ct.data(), 1024, n1_tag, 16);
            }, "T3_N1", "SM4");
            bool ok_d1 = ok_e1 && measure_e2e(r_gd1, "N=1 SM4-GCM Decrypt (1024B)", 1, 1024, default_runs, false, false, [&]() -> bool {
                return guomi::sm4::sm4_gcm_decrypt_cuda(key, iv, 12, key, 16, n1_ct.data(), n1_dec.data(), 1024, n1_tag, 16);
            }, "T3_N1", "SM4");
            if (ok_d1) {
                bool cpu_ok = (guomi::sm4::sm4_gcm_encrypt_cpu(key, iv, 12, key, 16, m1024.data(), n1_ref_ct.data(), 1024, n1_ref_tag, 16) == guomi::Status::Ok);
                bool ok_n1 = cpu_ok && (std::memcmp(n1_ct.data(), n1_ref_ct.data(), 1024) == 0)
                           && (std::memcmp(n1_tag, n1_ref_tag, 16) == 0)
                           && (std::memcmp(n1_dec.data(), m1024.data(), 1024) == 0);
                commit_record(r_ge1, ok_n1, "cpu_ref_full", ok_n1 ? 64 : 0, 64);
                commit_record(r_gd1, ok_n1, "cpu_ref_full", ok_n1 ? 64 : 0, 64);
                require_true(ok_n1, "N=1 SM4-GCM CPU verification");
            } else if (ok_e1) {
                commit_record(r_ge1, false, "cpu_ref_full", 0, 64);
            }
        }

        uint8_t priv[32], pub[64], sig[64], sig_rt[64], der[80], ok2 = 0;
        fill_sm2_privkeys(priv, 1, 0x534D324E31000001ULL);
        require_true(guomi::sm2::pubkey_from_privkey_cuda(priv, pub, 1), "N=1 SM2 pubkey");
        const uint8_t id12[12] = {'a','l','i','c','e','_','0','0','0','0','0','1'};

        guomi::BenchLogRecord r_sm2s, r_sm2v;
        bool ok_s1 = measure_e2e(r_sm2s, "N=1 SM2 Msg Sign (64B, raw)", 1, 0, default_runs, false, true, [&]() -> bool {
            return guomi::sm2::sign_messages_batch_cuda(priv, pub, id12, &z0, &l12, m1024.data(), &z0, &l64, sig, 1);
        }, "T3_N1", "SM2");
        bool ok_v1 = ok_s1 && measure_e2e(r_sm2v, "N=1 SM2 Msg Verify (64B, raw)", 1, 0, default_runs, false, false, [&]() -> bool {
            ok2 = 0;
            return guomi::sm2::verify_messages_batch_cuda(pub, id12, &z0, &l12, m1024.data(), &z0, &l64, sig, &ok2, 1) && ok2 == 1u;
        }, "T3_N1", "SM2");
        if (ok_v1) {
            bool ok_n1 = (ok2 == 1u);
            commit_record(r_sm2s, ok_n1, "gpu_verify_full", ok_n1 ? 1 : 0);
            commit_record(r_sm2v, ok_n1, "gpu_verify_full", ok_n1 ? 1 : 0);
            require_true(ok_n1, "N=1 SM2 raw verify");
        } else if (ok_s1) {
            commit_record(r_sm2s, false, "gpu_verify_full", 0);
        }

        size_t dlen = sizeof(der);
        guomi::BenchLogRecord r_sm2sd, r_sm2vd;
        bool ok_sd1 = measure_e2e(r_sm2sd, "N=1 SM2 Msg Sign+DER (64B)", 1, 0, default_runs, false, true, [&]() -> bool {
            dlen = sizeof(der);
            return guomi::sm2::sign_messages_batch_cuda(priv, pub, id12, &z0, &l12, m1024.data(), &z0, &l64, sig, 1)
                && guomi::sm2::sig_raw_to_der_cpu(sig, der, &dlen);
        }, "T3_N1", "SM2");
        bool ok_vd1 = ok_sd1 && measure_e2e(r_sm2vd, "N=1 SM2 Msg DER+Verify (64B)", 1, 0, default_runs, false, false, [&]() -> bool {
            ok2 = 0;
            return guomi::sm2::sig_der_to_raw_cpu(der, dlen, sig_rt)
                && guomi::sm2::verify_messages_batch_cuda(pub, id12, &z0, &l12, m1024.data(), &z0, &l64, sig_rt, &ok2, 1) && ok2 == 1u;
        }, "T3_N1", "SM2");
        if (ok_vd1) {
            bool ok_n1 = (ok2 == 1u) && (std::memcmp(sig, sig_rt, 64) == 0);
            commit_record(r_sm2sd, ok_n1, "gpu_verify_full+der_rt", ok_n1 ? 1 : 0, 1, ok_n1 ? 1 : 0);
            commit_record(r_sm2vd, ok_n1, "gpu_verify_full+der_rt", ok_n1 ? 1 : 0, 1, ok_n1 ? 1 : 0);
            require_true(ok_n1, "N=1 SM2 DER verify");
        } else if (ok_sd1) {
            commit_record(r_sm2sd, false, "gpu_verify_full+der_rt", 0, 1);
        }

        uint8_t ks[32] = {0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
                          0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4};
        uint8_t ke[32] = {0x00,0x01,0xED,0xEE,0x37,0x78,0xF4,0x41,0xF8,0xDE,0xA3,0xD9,0xFA,0x0A,0xCC,0x4E,
                          0x07,0xEE,0x36,0xC9,0x3F,0x9A,0x08,0x61,0x8A,0xF4,0xAD,0x85,0xCE,0xDE,0x1C,0x22};
        uint8_t ppubs[129], ppube[65], dsA[65], deB[129], h32[32], s65[65], ok9 = 0;
        uint8_t C65[65], K1[32], K2[32], deA_ka[129], deB_ka[129], rA[32], rB[32], RA[65], RB[65], skA[32], skB[32];
        const uint8_t idB12[12] = {'b','o','b','_','_','_','0','0','0','0','0','1'};
        fill_sm9_scalars(rA, 1, 0x534D394E31000001ULL);
        fill_sm9_scalars(rB, 1, 0x534D394E31000002ULL);
        require_true(guomi::sm9::sm9_ibs_master_pubkey_cuda(ks, ppubs), "N=1 SM9 IBS mpk");
        require_true(guomi::sm9::sm9_ibe_master_pubkey_cuda(ke, ppube), "N=1 SM9 IBE mpk");

        guomi::BenchLogRecord r_9kg, r_9s, r_9v;
        bool ok_9kg = measure_e2e(r_9kg, "N=1 SM9-IBS KeyGen", 1, 0, default_runs, false, false, [&]() -> bool {
            return guomi::sm9::sm9_ibs_keygen_batch_cuda(ks, id12, &z0, &l12, dsA, 1);
        }, "T3_N1", "SM9");
        bool ok_9s = ok_9kg && measure_e2e(r_9s, "N=1 SM9-IBS Sign (64B)", 1, 0, default_runs, false, true, [&]() -> bool {
            return guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsA, m1024.data(), &z0, &l64, h32, s65, 1);
        }, "T3_N1", "SM9");
        bool ok_9v = ok_9s && measure_e2e(r_9v, "N=1 SM9-IBS Verify (64B)", 1, 0, default_runs, false, false, [&]() -> bool {
            ok9 = 0;
            return guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, id12, &z0, &l12, m1024.data(), &z0, &l64, h32, s65, &ok9, 1) && ok9 == 1u;
        }, "T3_N1", "SM9");
        if (ok_9v) {
            bool ok_n1 = (ok9 == 1u);
            commit_record(r_9kg, ok_n1, "gpu_verify_full", ok_n1 ? 1 : 0);
            commit_record(r_9s,  ok_n1, "gpu_verify_full", ok_n1 ? 1 : 0);
            commit_record(r_9v,  ok_n1, "gpu_verify_full", ok_n1 ? 1 : 0);
            require_true(ok_n1, "N=1 SM9-IBS verify");
        } else {
            if (ok_9kg) commit_record(r_9kg, false, "gpu_verify_full", 0);
            if (ok_9s)  commit_record(r_9s,  false, "gpu_verify_full", 0);
        }

        require_true(guomi::sm9::sm9_ibe_keygen_batch_cuda(ke, idB12, &z0, &l12, deB, 1), "N=1 SM9 IBE keygen");
        guomi::BenchLogRecord r_9enc, r_9dec;
        bool ok_9e = measure_e2e(r_9enc, "N=1 SM9-IBE KEM Encap (32B)", 1, 0, default_runs, false, true, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, idB12, &z0, &l12, 32, C65, K1, 1);
        }, "T3_N1", "SM9");
        bool ok_9d = ok_9e && measure_e2e(r_9dec, "N=1 SM9-IBE KEM Decap (32B)", 1, 0, default_runs, false, false, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_decap_batch_cuda(deB, idB12, &z0, &l12, C65, 32, K2, 1);
        }, "T3_N1", "SM9");
        if (ok_9d) {
            bool ok_n1 = (std::memcmp(K1, K2, 32) == 0);
            commit_record(r_9enc, ok_n1, "bilateral_agreement", ok_n1 ? 1 : 0, 1, ok_n1 ? 1 : 0);
            commit_record(r_9dec, ok_n1, "bilateral_agreement", ok_n1 ? 1 : 0, 1, ok_n1 ? 1 : 0);
            require_true(ok_n1, "N=1 SM9-IBE KEM key agreement");
        } else if (ok_9e) {
            commit_record(r_9enc, false, "bilateral_agreement", 0, 1);
        }

        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, id12,  &z0, &l12, deA_ka, 1), "N=1 SM9 KA keygen A");
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, idB12, &z0, &l12, deB_ka, 1), "N=1 SM9 KA keygen B");
        guomi::BenchLogRecord r_9ka_ex, r_9ka_i, r_9ka_r;
        bool ok_9kx = measure_e2e(r_9ka_ex, "N=1 SM9-KA MsgExch", 1, 0, default_runs, false, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, idB12, &z0, &l12, rA, RA, 1);
        }, "T3_N1", "SM9");
        require_true(guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, id12, &z0, &l12, rB, RB, 1), "N=1 SM9 KA MsgExch B");
        bool ok_9ki = ok_9kx && measure_e2e(r_9ka_i, "N=1 SM9-KA SKeyGen Initiator", 1, 0, default_runs, false, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(true, ppube, deA_ka, rA, RA, RB,
                id12, &z0, &l12, idB12, &z0, &l12, 32, skA, 1);
        }, "T3_N1", "SM9");
        bool ok_9kr = ok_9ki && measure_e2e(r_9ka_r, "N=1 SM9-KA SKeyGen Responder", 1, 0, default_runs, false, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(false, ppube, deB_ka, rB, RB, RA,
                idB12, &z0, &l12, id12, &z0, &l12, 32, skB, 1);
        }, "T3_N1", "SM9");
        if (ok_9kr) {
            bool ok_n1 = (std::memcmp(skA, skB, 32) == 0);
            commit_record(r_9ka_ex, ok_n1, "bilateral_agreement", ok_n1 ? 1 : 0, 1, ok_n1 ? 1 : 0);
            commit_record(r_9ka_i,  ok_n1, "bilateral_agreement", ok_n1 ? 1 : 0, 1, ok_n1 ? 1 : 0);
            commit_record(r_9ka_r,  ok_n1, "bilateral_agreement", ok_n1 ? 1 : 0, 1, ok_n1 ? 1 : 0);
            require_true(ok_n1, "N=1 SM9-KA bilateral key agreement");
        } else {
            if (ok_9kx) commit_record(r_9ka_ex, false, "bilateral_agreement", 0, 1);
            if (ok_9ki) commit_record(r_9ka_i,  false, "bilateral_agreement", 0, 1);
        }
    }

    if (!all_ok || guomi::bench_jsonl_had_error()) {
        fprintf(stderr, "\nSOME TIER-3 E2E VERIFICATION OR LOGGING CHECKS FAILED!\n");
        return 1;
    }
    printf("\nALL TIER-3 E2E VERIFICATION CHECKS PASSED!\n");
    return 0;
}
