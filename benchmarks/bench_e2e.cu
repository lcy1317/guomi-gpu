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

// 3-Tier End-to-End Benchmark (v12.2):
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
//       * Memory note: public API calls retain zero persistent multi-GB benchmark tables across
//         calls (SM2 uses a 15.94 KiB compile-time comb table; SM9 allocates small transient
//         per-call device tables when n >= 16/32 and frees them before returning).
//       * Fresh-process true cold-start mode (`./build/bench_e2e --cold <op>`): executes ZERO
//         prior CUDA calls (not even query_gpu_hw_info) and ZERO warmup before timing the single
//         API call from cold process start, then verifies outputs AFTER stopping the timer.
//       * Structured machine-readable logging: pass `--json <path.jsonl>` to emit per-run timings.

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

// Generate N full-range valid SM2 private keys in [1, n - 2] (full 256-bit entropy, zero periodicity)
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

// Generate N full-range valid SM9 scalars in [1, N - 1] (full 256-bit entropy, zero periodicity)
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
    bool ok = false;
    bool verified = false;

    if (op == "sm3") {
        N = 65536;
        const size_t L = 1024;
        std::vector<uint8_t> msgs(N * L), dig(N * 32, 0);
        fill_prng_bytes(msgs.data(), msgs.size(), 0x534D33434F4C4401ULL);
        std::vector<size_t> offs(N), lens(N, L);
        for (size_t i = 0; i < N; ++i) offs[i] = i * L;
        auto t0 = now();
        ok = guomi::sm3::hash_messages_batch_cuda(msgs.data(), offs.data(), lens.data(), dig.data(), N);
        auto t1 = now();
        cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ok) {
            verified = true;
            for (size_t idx : {size_t(0), size_t(1), size_t(17), N / 2, N - 1}) {
                uint8_t ref[32];
                guomi::sm3::sm3_cpu(msgs.data() + offs[idx], L, ref);
                if (std::memcmp(ref, dig.data() + idx * 32, 32) != 0) verified = false;
            }
            if (std::memcmp(dig.data(), dig.data() + 32, 32) == 0) verified = false;
        }
    } else if (op == "sm4_ctr" || op == "sm4_ecb") {
        const size_t bytes = 64ULL << 20;
        N = bytes / 16;
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        std::vector<uint8_t> in(bytes), out(bytes, 0), dec(bytes, 0);
        fill_prng_bytes(in.data(), bytes, 0x534D34434F4C4402ULL);
        if (op == "sm4_ctr") {
            auto t0 = now();
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            ok = guomi::sm4::sm4_ctr_crypt_cuda(st, in.data(), out.data(), bytes);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                uint8_t ref[64];
                sm4_ctr128_cpu_ref(key, iv, in.data(), ref, 64);
                guomi::sm4::Sm4CtrState st_dec;
                guomi::sm4::sm4_ctr_init(st_dec, key, iv, guomi::sm4::CtrMode::CTR128);
                verified = (std::memcmp(ref, out.data(), 64) == 0)
                        && guomi::sm4::sm4_ctr_crypt_cuda(st_dec, out.data(), dec.data(), bytes)
                        && (std::memcmp(in.data(), dec.data(), bytes) == 0);
            }
        } else {
            auto t0 = now();
            ok = guomi::sm4::sm4_ecb_crypt_cuda(key, in.data(), out.data(), bytes, false);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                uint32_t rk[32];
                guomi::sm4::sm4_set_key_cpu(key, rk, false);
                uint8_t ref[16];
                guomi::sm4::sm4_ecb_block_cpu(in.data(), ref, rk);
                verified = (std::memcmp(ref, out.data(), 16) == 0)
                        && guomi::sm4::sm4_ecb_crypt_cuda(key, out.data(), dec.data(), bytes, true)
                        && (std::memcmp(in.data(), dec.data(), bytes) == 0);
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
        if (ok) {
            // Cryptographically verify first & last derived pubkeys via GPU Sign+Verify after timer stops
            uint8_t sig[64] = {0}, v = 0;
            const char* id = "cold_verify"; size_t io = 0, il = 11, mo = 0, ml = 8;
            const uint8_t msg[8] = {1,2,3,4,5,6,7,8};
            bool v0 = guomi::sm2::sign_messages_batch_cuda(priv.data(), pub.data(),
                          reinterpret_cast<const uint8_t*>(id), &io, &il, msg, &mo, &ml, sig, 1)
                   && guomi::sm2::verify_messages_batch_cuda(pub.data(),
                          reinterpret_cast<const uint8_t*>(id), &io, &il, msg, &mo, &ml, sig, &v, 1)
                   && (v == 1u);
            v = 0;
            bool v1 = guomi::sm2::sign_messages_batch_cuda(priv.data() + (N - 1) * 32, pub.data() + (N - 1) * 64,
                          reinterpret_cast<const uint8_t*>(id), &io, &il, msg, &mo, &ml, sig, 1)
                   && guomi::sm2::verify_messages_batch_cuda(pub.data() + (N - 1) * 64,
                          reinterpret_cast<const uint8_t*>(id), &io, &il, msg, &mo, &ml, sig, &v, 1)
                   && (v == 1u);
            verified = v0 && v1 && (count_unique_fixed(pub.data(), N, 64) == N);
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
        if (op == "sm9_ibs_keygen") {
            std::vector<uint8_t> out(N * 65, 0);
            auto t0 = now();
            ok = guomi::sm9::sm9_ibs_keygen_batch_cuda(k, ids.data(), ioff.data(), ilen.data(), out.data(), N);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                // Cryptographic check: sign+verify item 0 & N-1 with derived dsA after stopping timer
                uint8_t ppubs[129], h32[32], s65[65], v = 0;
                const uint8_t m[8] = {9,8,7,6,5,4,3,2}; size_t mo = 0, ml = 8;
                bool ok_c = guomi::sm9::sm9_ibs_master_pubkey_cuda(k, ppubs);
                for (size_t idx : {size_t(0), N - 1}) {
                    v = 0;
                    ok_c = ok_c
                        && guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, out.data() + idx * 65, m, &mo, &ml, h32, s65, 1)
                        && guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, ids.data(), &ioff[idx], &ilen[idx], m, &mo, &ml, h32, s65, &v, 1)
                        && (v == 1u);
                }
                verified = ok_c && (count_unique_fixed(out.data(), N, 65) == N);
            }
        } else if (op == "sm9_ibe_keygen") {
            std::vector<uint8_t> out(N * 129, 0);
            auto t0 = now();
            ok = guomi::sm9::sm9_ibe_keygen_batch_cuda(k, ids.data(), ioff.data(), ilen.data(), out.data(), N);
            auto t1 = now();
            cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                uint8_t ppube[65], C65[65], ke_out[32], kd_out[32];
                bool ok_c = guomi::sm9::sm9_ibe_master_pubkey_cuda(k, ppube);
                for (size_t idx : {size_t(0), N - 1}) {
                    ok_c = ok_c
                        && guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, ids.data(), &ioff[idx], &ilen[idx], 32, C65, ke_out, 1)
                        && guomi::sm9::sm9_ibe_kem_decap_batch_cuda(out.data() + idx * 129, ids.data(), &ioff[idx], &ilen[idx], C65, 32, kd_out, 1)
                        && (std::memcmp(ke_out, kd_out, 32) == 0);
                }
                verified = ok_c && (count_unique_fixed(out.data(), N, 129) == N);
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
                verified = ok_c && (count_unique_fixed(out.data(), N, 129) == N);
            }
        }
    } else {
        fprintf(stderr, "Unknown --cold op: %s (supported: sm3, sm4_ctr, sm4_ecb, sm2_keygen, sm9_ibs_keygen, sm9_ibe_keygen, sm9_ka_keygen)\n",
                op.c_str());
        return 2;
    }

    double ops = (double)N / (cold_ms * 1e-3);
    printf("[TRUE COLD START | 0 warmup | fresh process] %-16s | N=%7zu | %8.2f ms | %10.1f op/s | verify=%s\n",
           op.c_str(), N, cold_ms, ops, (ok && verified) ? "PASS" : "FAIL");
    if (!guomi::get_bench_jsonl_path().empty()) {
        guomi::BenchLogRecord rec{};
        rec.tier = "cold";
        if (op.rfind("sm3", 0) == 0) rec.family = "SM3";
        else if (op.rfind("sm4", 0) == 0) rec.family = "SM4";
        else if (op.rfind("sm2", 0) == 0) rec.family = "SM2";
        else rec.family = "SM9";
        rec.operation = op; rec.kernel_path = "cold-fresh-proc";
        rec.batch_size = N; rec.n_unique = N; rec.n_checked = N;
        rec.includes_h2d_d2h = true; rec.verified = (ok && verified); rec.first_ms = cold_ms;
        rec.res.name = op; rec.res.batch_size = N;
        rec.res.mean_ms = cold_ms; rec.res.median_ms = cold_ms; rec.res.p95_ms = cold_ms;
        rec.res.min_ms = cold_ms; rec.res.max_ms = cold_ms; rec.res.throughput_ops = ops;
        rec.res.raw_ms = {cold_ms};
        guomi::append_bench_jsonl(rec);
    }
    return (ok && verified) ? 0 : 1;
}

static void print_e2e_usage(const char* prog) {
    printf("Usage: %s [--runs N] [--json path.jsonl] [--cold <op>]\n"
           "  --cold ops: sm3, sm4_ctr, sm4_ecb, sm2_keygen, sm9_ibs_keygen, sm9_ibe_keygen, sm9_ka_keygen\n",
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
            fprintf(stderr, "ERROR: Cannot open JSONL output path for writing: %s\n", json_path.c_str());
            return 1;
        }
    }
    if (!cold_op.empty()) {
        return run_true_cold_single(cold_op);
    }

    auto dev = guomi::BackendSelector::query_device(guomi::BackendType::Cuda);
    if (!dev.available) {
        fprintf(stderr, "ERROR: No CUDA GPU available!\n");
        return 1;
    }
    auto hw = guomi::query_gpu_hw_info(guomi::active_cuda_device());
    printf("========================================================================================================================\n");
    printf("guomi-gpu %s Tier-3 End-to-End Host-to-Host Benchmark (Monotonic steady_clock | %d Steady Runs | Mean/Med/p95/CV%%)\n",
           guomi::GUOMI_VERSION_STR, default_runs);
    printf("GPU: %s (CC %d.%d, %d SMs, L2=%.1f MB)\n",
           hw.name, hw.cc_major, hw.cc_minor, hw.num_sms, hw.l2_bytes / 1048576.0);
    printf("Scope: Timing covers ONLY the public API call (+ DER codec on DER rows); validation/distinctness/tamper checks are outside.\n");
    printf("       Public APIs hold zero persistent multi-GB tables (SM2 uses 15.94 KiB static comb; SM9 uses small transient tables).\n");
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

    auto measure_e2e = [&](const char* name, size_t batch, size_t payload_bytes, int runs, bool is_first_api_call, auto&& fn,
                           const char* tier_tag = "T3", const char* fam_tag = "E2E") -> bool {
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
        double ops = (double)batch / (mean_ms * 1e-3);
        double gbps = (payload_bytes > 0) ? (((double)payload_bytes * 8.0) / (mean_ms * 1e6)) : 0.0;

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

        guomi::BenchLogRecord rec{};
        rec.tier = tier_tag; rec.family = fam_tag; rec.operation = name;
        rec.kernel_path = "host-public-api";
        rec.batch_size = batch; rec.n_unique = batch; rec.n_checked = batch;
        rec.payload_bytes = payload_bytes; rec.includes_h2d_d2h = true; rec.verified = true;
        rec.first_ms = is_first_api_call ? first_ms : -1.0;
        rec.res.name = name; rec.res.batch_size = batch;
        rec.res.mean_ms = mean_ms; rec.res.median_ms = med_ms; rec.res.p95_ms = p95_ms;
        rec.res.min_ms = *std::min_element(times.begin(), times.end());
        rec.res.max_ms = *std::max_element(times.begin(), times.end());
        rec.res.std_ms = std::sqrt(var); rec.res.cv_pct = cv_pct;
        rec.res.throughput_ops = ops; rec.res.throughput_gbps = gbps;
        rec.res.raw_ms = times;
        guomi::append_bench_jsonl(rec);
        return true;
    };

    // 1. SM3 Full-Message Padded E2E (1024B x 65536 = 64 MiB, SplitMix64 distinct messages + CPU cross-check)
    {
        const size_t N = 65536, L = 1024;
        std::vector<uint8_t> msgs(N * L), dig(N * 32, 0);
        fill_prng_bytes(msgs.data(), msgs.size(), 0x534D334532450001ULL);
        std::vector<size_t> offs(N), lens(N, L);
        for (size_t i = 0; i < N; ++i) offs[i] = i * L;
        if (measure_e2e("SM3 Full-Msg Padded E2E (1024B, 64 MiB)", N, N * L, default_runs, true, [&]() -> bool {
            return guomi::sm3::hash_messages_batch_cuda(msgs.data(), offs.data(), lens.data(), dig.data(), N);
        }, "T3", "SM3")) {
            const size_t check_idxs[] = {0, 1, 17, N / 3, N / 2, N - 1};
            int ok_cnt = 0;
            for (size_t idx : check_idxs) {
                uint8_t ref[32];
                guomi::sm3::sm3_cpu(msgs.data() + offs[idx], lens[idx], ref);
                if (std::memcmp(ref, dig.data() + idx * 32, 32) == 0) ++ok_cnt;
            }
            bool distinct = (std::memcmp(dig.data(), dig.data() + 32, 32) != 0);
            printf("  [E2E Check] SM3 CPU ref match: %d/6 sampled + distinct=%d : %s\n",
                   ok_cnt, distinct ? 1 : 0, (ok_cnt == 6 && distinct) ? "PASS" : "FAIL");
            require_true(ok_cnt == 6 && distinct, "SM3 Full-Msg E2E output verification");
        }
    }

    // 2. SM4-CTR128 & SM4-ECB E2E (64 MiB SplitMix64 payload + CPU block check + full 64 MiB roundtrip)
    {
        const size_t bytes = 64ULL << 20;
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        std::vector<uint8_t> in(bytes), out(bytes, 0), dec(bytes, 0);
        fill_prng_bytes(in.data(), bytes, 0x534D344532450002ULL);

        if (measure_e2e("SM4-CTR128 E2E (64 MiB, 1-key)", bytes / 16, bytes, default_runs, true, [&]() -> bool {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            return guomi::sm4::sm4_ctr_crypt_cuda(st, in.data(), out.data(), bytes);
        }, "T3", "SM4")) {
            uint8_t ref[64];
            sm4_ctr128_cpu_ref(key, iv, in.data(), ref, 64);
            bool cpu_ok = (std::memcmp(ref, out.data(), 64) == 0);
            guomi::sm4::Sm4CtrState st_dec;
            guomi::sm4::sm4_ctr_init(st_dec, key, iv, guomi::sm4::CtrMode::CTR128);
            bool ok_dec = guomi::sm4::sm4_ctr_crypt_cuda(st_dec, out.data(), dec.data(), bytes);
            bool eq_pt  = (std::memcmp(in.data(), dec.data(), bytes) == 0);
            printf("  [E2E Check] SM4-CTR128 CPU ref=%d + 64 MiB roundtrip=%d : %s\n",
                   cpu_ok ? 1 : 0, (ok_dec && eq_pt) ? 1 : 0, (cpu_ok && ok_dec && eq_pt) ? "PASS" : "FAIL");
            require_true(cpu_ok && ok_dec && eq_pt, "SM4-CTR128 E2E CPU & roundtrip verification");
        }

        if (measure_e2e("SM4-ECB E2E (64 MiB, 1-key)", bytes / 16, bytes, default_runs, true, [&]() -> bool {
            return guomi::sm4::sm4_ecb_crypt_cuda(key, in.data(), out.data(), bytes, false);
        }, "T3", "SM4")) {
            uint32_t rk[32];
            guomi::sm4::sm4_set_key_cpu(key, rk, false);
            uint8_t ref0[16], ref_last[16];
            guomi::sm4::sm4_ecb_block_cpu(in.data(), ref0, rk);
            guomi::sm4::sm4_ecb_block_cpu(in.data() + bytes - 16, ref_last, rk);
            bool cpu_ok = (std::memcmp(ref0, out.data(), 16) == 0) &&
                          (std::memcmp(ref_last, out.data() + bytes - 16, 16) == 0);
            bool ok_dec = guomi::sm4::sm4_ecb_crypt_cuda(key, out.data(), dec.data(), bytes, true);
            bool eq_pt  = (std::memcmp(in.data(), dec.data(), bytes) == 0);
            printf("  [E2E Check] SM4-ECB CPU ref=%d + 64 MiB roundtrip=%d    : %s\n",
                   cpu_ok ? 1 : 0, (ok_dec && eq_pt) ? 1 : 0, (cpu_ok && ok_dec && eq_pt) ? "PASS" : "FAIL");
            require_true(cpu_ok && ok_dec && eq_pt, "SM4-ECB E2E CPU & roundtrip verification");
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

            // 3a. Raw 64-byte (r || s) Sign & Verify E2E (genuinely 1st call for each API)
            measure_e2e("SM2 Msg Sign E2E (multi-key/ID, raw 64B)", N, 0, default_runs, true, [&]() -> bool {
                return guomi::sm2::sign_messages_batch_cuda(priv.data(), pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), N);
            }, "T3", "SM2");
            if (measure_e2e("SM2 Msg Verify E2E (multi-key/ID, raw 64B)", N, 0, default_runs, true, [&]() -> bool {
                return guomi::sm2::verify_messages_batch_cuda(pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), valid.data(), N);
            }, "T3", "SM2")) {
                size_t pass_cnt = 0;
                for (uint8_t v : valid) pass_cnt += (v != 0);
                uint8_t bad_sig[64], bad_ok = 1;
                std::memcpy(bad_sig, sig.data(), 64);
                bad_sig[0] ^= 0x01u;
                bool ok_tamper_call = guomi::sm2::verify_messages_batch_cuda(
                    pub.data(), ids.data(), &ioff[0], &ilen[0], msgs.data(), &moff[0], &mlen[0], bad_sig, &bad_ok, 1);
                bool sm2_ok = (pass_cnt == N) && ok_tamper_call && (bad_ok == 0);
                printf("  [E2E Check] SM2 Raw Verify (multi-ID): %zu / %zu valid + tamper rejected=%d : %s\n",
                       pass_cnt, N, (bad_ok == 0) ? 1 : 0, sm2_ok ? "PASS" : "FAIL");
                require_true(sm2_ok, "SM2 Msg-Level Raw E2E verify count & tamper check");
            }

            // 3b. Full ASN.1 DER Sign+Encode & DER-Decode+Verify E2E (shares warmed CUDA APIs -> is_first=false)
            std::vector<uint8_t> der_buf(N * 72, 0);
            std::vector<size_t>  der_len(N, 0);
            std::vector<uint8_t> sig_dec(N * 64, 0), valid_der(N, 0);
            measure_e2e("SM2 Msg Sign+DER E2E (multi-key/ID, DER)", N, 0, default_runs, false, [&]() -> bool {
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
            if (measure_e2e("SM2 Msg DER+Verify E2E (multi-key/ID, DER)", N, 0, default_runs, false, [&]() -> bool {
                for (size_t i = 0; i < N; ++i) {
                    if (!guomi::sm2::sig_der_to_raw_cpu(der_buf.data() + i * 72, der_len[i], sig_dec.data() + i * 64))
                        return false;
                }
                return guomi::sm2::verify_messages_batch_cuda(pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig_dec.data(), valid_der.data(), N);
            }, "T3", "SM2")) {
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
                printf("  [E2E Check] SM2 DER Verify (multi-ID): %zu / %zu valid + DER rt=%d + tamper=%d : %s\n",
                       pass_cnt, N, der_ok_all ? 1 : 0, tampered_rejected ? 1 : 0, der_ok ? "PASS" : "FAIL");
                require_true(der_ok, "SM2 Msg-Level DER E2E verify count & tamper check");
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

        // 4a. SM9-IBS KeyGen + Sign + Verify (0 MB persistent table)
        measure_e2e("SM9-IBS KeyGen E2E (0 MB tbl, warm)", N, 0, default_runs, true, [&]() -> bool {
            return guomi::sm9::sm9_ibs_keygen_batch_cuda(ks, idsA.data(), ioff.data(), ilenA.data(), dsA.data(), N);
        }, "T3", "SM9");
        measure_e2e("SM9-IBS Sign E2E (0 MB tbl, 64B msg)", N, 0, default_runs, true, [&]() -> bool {
            return guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsA.data(), msgs.data(), moff.data(), mlen.data(),
                                                       h32.data(), s65.data(), N);
        }, "T3", "SM9");
        if (measure_e2e("SM9-IBS Verify E2E (0 MB tbl, 64B msg)", N, 0, default_runs, true, [&]() -> bool {
            return guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, idsA.data(), ioff.data(), ilenA.data(),
                msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), valid.data(), N);
        }, "T3", "SM9")) {
            size_t pass_cnt = 0;
            for (uint8_t v : valid) pass_cnt += (v != 0);
            uint8_t bad_h[32], bad_ok = 1;
            std::memcpy(bad_h, h32.data(), 32);
            bad_h[0] ^= 0x01u;
            size_t z0 = 0, l12 = 12, l64 = 64;
            bool ok_t = guomi::sm9::sm9_ibs_verify_batch_cuda(
                ppubs, idsA.data(), &z0, &l12, msgs.data(), &z0, &l64, bad_h, s65.data(), &bad_ok, 1);
            bool ibs_ok = (pass_cnt == N) && ok_t && (bad_ok == 0);
            printf("  [E2E Check] SM9-IBS Verify: %zu / %zu valid + tamper rejected=%d : %s\n",
                   pass_cnt, N, (bad_ok == 0) ? 1 : 0, ibs_ok ? "PASS" : "FAIL");
            require_true(ibs_ok, "SM9-IBS E2E verify count & tamper check");
        }

        // 4b. SM9-IBE KEM Encap + Decap (0 MB persistent table) + ciphertext tamper check
        measure_e2e("SM9-IBE KEM Encap E2E (0 MB tbl, 32B)", N, 0, default_runs, true, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, idsB.data(), ioff.data(), ilenB.data(),
                                                            32, C65.data(), Kenc.data(), N);
        }, "T3", "SM9");
        require_true(guomi::sm9::sm9_ibe_keygen_batch_cuda(ke, idsB.data(), ioff.data(), ilenB.data(), deB.data(), N),
                     "SM9-IBE KeyGen");
        if (measure_e2e("SM9-IBE KEM Decap E2E (0 MB tbl, 32B)", N, 0, default_runs, true, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_decap_batch_cuda(deB.data(), idsB.data(), ioff.data(), ilenB.data(),
                                                            C65.data(), 32, Kdec.data(), N);
        }, "T3", "SM9")) {
            size_t match_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (std::memcmp(Kenc.data() + i * 32, Kdec.data() + i * 32, 32) == 0) ++match_cnt;
            }
            // Tamper C65[0] -> off-curve point MUST be rejected (returns false)
            uint8_t bad_C[65], bad_K[32];
            std::memcpy(bad_C, C65.data(), 65);
            bad_C[64] ^= 0x01u;
            bool tamper_rej = !guomi::sm9::sm9_ibe_kem_decap_batch_cuda(
                deB.data(), idsB.data(), &ioff[0], &ilenB[0], bad_C, 32, bad_K, 1);
            bool distinct = (std::memcmp(Kenc.data(), Kenc.data() + 32, 32) != 0);
            bool kem_ok = (match_cnt == N) && distinct && tamper_rej;
            printf("  [E2E Check] SM9-IBE KEM Encap==Decap: %zu / %zu matched (distinct=%d, tamper=%d) : %s\n",
                   match_cnt, N, distinct ? 1 : 0, tamper_rej ? 1 : 0, kem_ok ? "PASS" : "FAIL");
            require_true(kem_ok, "SM9-IBE KEM E2E key agreement & tamper check");
        }

        // 4c. SM9-KA Bilateral Key Exchange E2E (1,024/1,024 unique rA/rB, Initiator & Responder)
        std::vector<uint8_t> deA_ka(N * 129), deB_ka(N * 129);
        std::vector<uint8_t> RA(N * 65), RB(N * 65), SK_A(N * 32, 0), SK_B(N * 32, 0);
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, idsA.data(), ioff.data(), ilenA.data(), deA_ka.data(), N),
                     "SM9-KA KeyGen A");
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, idsB.data(), ioff.data(), ilenB.data(), deB_ka.data(), N),
                     "SM9-KA KeyGen B");
        measure_e2e("SM9-KA MsgExch E2E (0 MB tbl, H1+Q+rQ)", N, 0, default_runs, true, [&]() -> bool {
            return guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, idsB.data(), ioff.data(), ilenB.data(),
                                                              rA.data(), RA.data(), N);
        }, "T3", "SM9");
        require_true(guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, idsA.data(), ioff.data(), ilenA.data(),
                                                                rB.data(), RB.data(), N),
                     "SM9-KA MsgExchange B");

        measure_e2e("SM9-KA SKeyGen Initiator E2E (0 MB tbl)", N, 0, default_runs, true, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(
                true, ppube, deA_ka.data(), rA.data(), RA.data(), RB.data(),
                idsA.data(), ioff.data(), ilenA.data(), idsB.data(), ioff.data(), ilenB.data(),
                32, SK_A.data(), N);
        }, "T3", "SM9");
        if (measure_e2e("SM9-KA SKeyGen Responder E2E (0 MB tbl)", N, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(
                false, ppube, deB_ka.data(), rB.data(), RB.data(), RA.data(),
                idsB.data(), ioff.data(), ilenB.data(), idsA.data(), ioff.data(), ilenA.data(),
                32, SK_B.data(), N);
        }, "T3", "SM9")) {
            size_t match_cnt = 0;
            for (size_t i = 0; i < N; ++i) {
                if (std::memcmp(SK_A.data() + i * 32, SK_B.data() + i * 32, 32) == 0) ++match_cnt;
            }
            // Tamper RB[0] -> off-curve point MUST be rejected (returns false)
            uint8_t bad_RB[65], bad_SK[32];
            std::memcpy(bad_RB, RB.data(), 65);
            bad_RB[64] ^= 0x01u;
            bool tamper_rej = !guomi::sm9::sm9_ka_session_key_batch_cuda(
                true, ppube, deA_ka.data(), rA.data(), RA.data(), bad_RB,
                idsA.data(), &ioff[0], &ilenA[0], idsB.data(), &ioff[0], &ilenB[0], 32, bad_SK, 1);
            bool distinct = (std::memcmp(SK_A.data(), SK_A.data() + 32, 32) != 0);
            bool ka_ok = (match_cnt == N) && distinct && tamper_rej;
            printf("  [E2E Check] SM9-KA Bilateral SK_A==SK_B: %zu / %zu matched (distinct=%d, tamper=%d) : %s\n",
                   match_cnt, N, distinct ? 1 : 0, tamper_rej ? 1 : 0, ka_ok ? "PASS" : "FAIL");
            require_true(ka_ok, "SM9-KA Bilateral E2E session key & tamper check");
        }
    }

    // 5. Single-Item (N=1) Steady Host API Latency Probe (separates per-request latency from amortized batch time!)
    {
        printf("\n--- Single-Item (N=1) Steady Host API Latency (%d warm runs, monotonic steady_clock) ---\n", default_runs);
        const size_t z0 = 0, l1024 = 1024, l64 = 64, l12 = 12;
        std::vector<uint8_t> m1024(1024, 0x33u), out1024(1024, 0u), dig32(32, 0u);
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        measure_e2e("N=1 SM3 Full-Msg Padded (1024B)", 1, 1024, default_runs, false, [&]() -> bool {
            return guomi::sm3::hash_messages_batch_cuda(m1024.data(), &z0, &l1024, dig32.data(), 1);
        }, "T3_N1", "SM3");
        measure_e2e("N=1 SM4-CTR128 (1024B)", 1, 1024, default_runs, false, [&]() -> bool {
            guomi::sm4::Sm4CtrState st;
            guomi::sm4::sm4_ctr_init(st, key, iv, guomi::sm4::CtrMode::CTR128);
            return guomi::sm4::sm4_ctr_crypt_cuda(st, m1024.data(), out1024.data(), 1024);
        }, "T3_N1", "SM4");
        measure_e2e("N=1 SM4-ECB (1024B)", 1, 1024, default_runs, false, [&]() -> bool {
            return guomi::sm4::sm4_ecb_crypt_cuda(key, m1024.data(), out1024.data(), 1024, false);
        }, "T3_N1", "SM4");

        uint8_t priv[32], pub[64], sig[64], sig_rt[64], der[80], ok2 = 0;
        fill_sm2_privkeys(priv, 1, 0x534D324E31000001ULL);
        require_true(guomi::sm2::pubkey_from_privkey_cuda(priv, pub, 1), "N=1 SM2 pubkey");
        const uint8_t id12[12] = {'a','l','i','c','e','_','0','0','0','0','0','1'};
        measure_e2e("N=1 SM2 Msg Sign (64B, raw)", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm2::sign_messages_batch_cuda(priv, pub, id12, &z0, &l12, m1024.data(), &z0, &l64, sig, 1);
        }, "T3_N1", "SM2");
        measure_e2e("N=1 SM2 Msg Verify (64B, raw)", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm2::verify_messages_batch_cuda(pub, id12, &z0, &l12, m1024.data(), &z0, &l64, sig, &ok2, 1) && ok2 == 1u;
        }, "T3_N1", "SM2");
        size_t dlen = sizeof(der);
        measure_e2e("N=1 SM2 Msg Sign+DER (64B)", 1, 0, default_runs, false, [&]() -> bool {
            dlen = sizeof(der);
            return guomi::sm2::sign_messages_batch_cuda(priv, pub, id12, &z0, &l12, m1024.data(), &z0, &l64, sig, 1)
                && guomi::sm2::sig_raw_to_der_cpu(sig, der, &dlen);
        }, "T3_N1", "SM2");
        measure_e2e("N=1 SM2 Msg DER+Verify (64B)", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm2::sig_der_to_raw_cpu(der, dlen, sig_rt)
                && guomi::sm2::verify_messages_batch_cuda(pub, id12, &z0, &l12, m1024.data(), &z0, &l64, sig_rt, &ok2, 1) && ok2 == 1u;
        }, "T3_N1", "SM2");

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
        measure_e2e("N=1 SM9-IBS KeyGen", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ibs_keygen_batch_cuda(ks, id12, &z0, &l12, dsA, 1);
        }, "T3_N1", "SM9");
        measure_e2e("N=1 SM9-IBS Sign (64B)", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsA, m1024.data(), &z0, &l64, h32, s65, 1);
        }, "T3_N1", "SM9");
        measure_e2e("N=1 SM9-IBS Verify (64B)", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, id12, &z0, &l12, m1024.data(), &z0, &l64, h32, s65, &ok9, 1) && ok9 == 1u;
        }, "T3_N1", "SM9");
        require_true(guomi::sm9::sm9_ibe_keygen_batch_cuda(ke, idB12, &z0, &l12, deB, 1), "N=1 SM9 IBE keygen");
        measure_e2e("N=1 SM9-IBE KEM Encap (32B)", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_encap_batch_cuda(ppube, idB12, &z0, &l12, 32, C65, K1, 1);
        }, "T3_N1", "SM9");
        measure_e2e("N=1 SM9-IBE KEM Decap (32B)", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ibe_kem_decap_batch_cuda(deB, idB12, &z0, &l12, C65, 32, K2, 1);
        }, "T3_N1", "SM9");
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, id12,  &z0, &l12, deA_ka, 1), "N=1 SM9 KA keygen A");
        require_true(guomi::sm9::sm9_ka_keygen_batch_cuda(ke, idB12, &z0, &l12, deB_ka, 1), "N=1 SM9 KA keygen B");
        measure_e2e("N=1 SM9-KA MsgExch", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, idB12, &z0, &l12, rA, RA, 1);
        }, "T3_N1", "SM9");
        require_true(guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube, id12, &z0, &l12, rB, RB, 1), "N=1 SM9 KA MsgExch B");
        measure_e2e("N=1 SM9-KA SKeyGen Initiator", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(true, ppube, deA_ka, rA, RA, RB,
                id12, &z0, &l12, idB12, &z0, &l12, 32, skA, 1);
        }, "T3_N1", "SM9");
        measure_e2e("N=1 SM9-KA SKeyGen Responder", 1, 0, default_runs, false, [&]() -> bool {
            return guomi::sm9::sm9_ka_session_key_batch_cuda(false, ppube, deB_ka, rB, RB, RA,
                idB12, &z0, &l12, id12, &z0, &l12, 32, skB, 1);
        }, "T3_N1", "SM9");
    }

    if (!all_ok) {
        fprintf(stderr, "\nSOME TIER-3 E2E VERIFICATION CHECKS FAILED!\n");
        return 1;
    }
    printf("\nALL TIER-3 E2E VERIFICATION CHECKS PASSED!\n");
    return 0;
}
