// Reproducible Host-vs-GPU Crossover & Batch-Latency Sweep Benchmark (OpenSMX v13.1)
// Build with: cmake -B build -DGUOMI_BUILD_CROSSOVER_BENCH=ON && cmake --build build --target bench_crossover
//
// Modes:
//   --mode paired_sm3 [--threads 8] [--reps 11] [--proc 1] [--csv out.csv] [--append] [--no-header]
//       Randomized paired trials on identical 1 KiB messages comparing:
//         - OpenSSL EVP_sm3 (1 thread, reused EVP_MD_CTX)
//         - OpenSSL EVP_sm3 (T threads via OpenMP, T >= 2, reused per-thread EVP_MD_CTX)
//         - OpenSMX sm3::hash_messages_batch_cuda (full host-to-host public API)
//       Every single trial verifies all N output digests against sm3_cpu.
//   --mode batch_sweep [--reps 31] [--csv out.csv] [--raw-csv raw.csv] [--append] [--no-header]
//       Host-to-host batch latency sweep (median, p95, amortized us/item) with per-call
//       post-timing verification for:
//         - SM2 64B message signing & verification (N = 1, 8, 32, 64, 256, 1024, 4096)
//         - SM9-IBS 64B signing & verification (N = 1, 8, 15, 16, 17, 31, 32, 33, 64, 256, 1024)

#include "guomi_gpu/guomi_all.h"
#include <openssl/evp.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <sys/stat.h>
#endif

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FATAL: %s failed at line %d\n", #x, __LINE__); std::exit(1); } } while (0)
#define CHECK_IO(expr, label) do { \
    if (!(expr)) { \
        int _err = errno; \
        std::fprintf(stderr, "ERROR: CSV I/O failure (%s): %s\n", (label), std::strerror(_err)); \
        std::exit(1); \
    } \
} while (0)

using Bytes = std::vector<unsigned char>;
using Clock = std::chrono::steady_clock;

static double percentile_nearest_rank(std::vector<double> v, double p) {
    CHECK(!v.empty());
    std::sort(v.begin(), v.end());
    size_t idx = (size_t)std::ceil(p * (double)v.size());
    if (idx == 0) idx = 1;
    if (idx > v.size()) idx = v.size();
    return v[idx - 1];
}

static double median_val(std::vector<double> v) {
    CHECK(!v.empty());
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void flush_checked(FILE* fp, const char* label) {
    CHECK_IO(std::fflush(fp) == 0 && std::ferror(fp) == 0, label);
}

static int run_paired_sm3(int threads, int reps, int proc_id, bool write_header, FILE* csv_fp) {
    if (threads < 2) {
        std::fprintf(stderr, "ERROR: paired_sm3 requires --threads >= 2 (to compare against 1-thread EVP1).\n");
        return 1;
    }
    std::mt19937_64 rng(2026121700ULL + (uint64_t)proc_id);
    EVP_MD* md = EVP_MD_fetch(nullptr, "SM3", nullptr);
    CHECK(md != nullptr);
    std::vector<EVP_MD_CTX*> ctx(threads, nullptr);
    for (int t = 0; t < threads; ++t) {
        ctx[t] = EVP_MD_CTX_new();
        CHECK(ctx[t] != nullptr);
    }
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(threads)
    {
        CHECK(omp_get_num_threads() == threads);
    }

    auto dev = guomi::BackendSelector::query_device(guomi::BackendSelector::primary_gpu_backend());
    CHECK(dev.available);

    if (write_header) {
        CHECK_IO(std::fprintf(csv_fp, "gpu,threads,process,batch,rep,position,method,us\n") >= 0, "paired header");
        flush_checked(csv_fp, "paired header flush");
    }
    std::array<int, 13> sizes = {1, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    std::shuffle(sizes.begin(), sizes.end(), rng);

    const char* method_names[3] = {"EVP1", "EVPT", "GPU"};
    char evpt_lbl[32];
    std::snprintf(evpt_lbl, sizeof(evpt_lbl), "EVP%d", threads);
    method_names[1] = evpt_lbl;

    for (int n : sizes) {
        Bytes in((size_t)n * 1024u), out((size_t)n * 32u), ref((size_t)n * 32u);
        for (auto& b : in) b = static_cast<unsigned char>(rng());
        std::vector<size_t> offsets((size_t)n), lengths((size_t)n, 1024u);
        for (int i = 0; i < n; ++i) {
            offsets[i] = (size_t)i * 1024u;
            guomi::sm3::sm3_cpu(in.data() + offsets[i], 1024u, ref.data() + (size_t)i * 32u);
        }

        auto digest_one = [&](int i, int worker) {
            EVP_MD_CTX* c = ctx[worker];
            unsigned int len = 0;
            CHECK(EVP_DigestInit_ex(c, md, nullptr) == 1 &&
                  EVP_DigestUpdate(c, in.data() + (size_t)i * 1024u, 1024u) == 1 &&
                  EVP_DigestFinal_ex(c, out.data() + (size_t)i * 32u, &len) == 1 && len == 32u);
        };

        for (int rep = -3; rep < reps; ++rep) {
            std::array<int, 3> order = {0, 1, 2};
            std::shuffle(order.begin(), order.end(), rng);
            for (int pos = 0; pos < 3; ++pos) {
                int m = order[pos];
                std::fill(out.begin(), out.end(), 0x5Au);
                auto t0 = Clock::now();
                if (m == 0) {
                    for (int i = 0; i < n; ++i) digest_one(i, 0);
                } else if (m == 1) {
                    #pragma omp parallel for schedule(static) num_threads(threads)
                    for (int i = 0; i < n; ++i) digest_one(i, omp_get_thread_num());
                } else {
                    CHECK(guomi::sm3::hash_messages_batch_cuda(in.data(), offsets.data(), lengths.data(), out.data(), (size_t)n));
                }
                double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                CHECK(out == ref);
                if (rep >= 0) {
                    CHECK_IO(std::fprintf(csv_fp, "\"%s\",%d,%d,%d,%d,%d,%s,%.3f\n",
                                          dev.name.c_str(), threads, proc_id, n, rep, pos, method_names[m], us) >= 0,
                             "paired row");
                }
            }
        }
        flush_checked(csv_fp, "paired batch flush");
    }

    for (auto* c : ctx) EVP_MD_CTX_free(c);
    EVP_MD_free(md);
    return 0;
}

static int run_batch_sweep(int reps, bool write_header, FILE* csv_fp, FILE* raw_fp) {
    auto dev = guomi::BackendSelector::query_device(guomi::BackendSelector::primary_gpu_backend());
    CHECK(dev.available);
    std::mt19937_64 rng(2026121799ULL);

    if (write_header) {
        CHECK_IO(std::fprintf(csv_fp, "gpu,operation,batch_units,reps,median_us,p95_nearest_rank_us,mean_us,amortized_median_us\n") >= 0,
                 "sweep header");
        flush_checked(csv_fp, "sweep header flush");
        if (raw_fp) {
            CHECK_IO(std::fprintf(raw_fp, "gpu,operation,batch_units,rep,us\n") >= 0, "raw sweep header");
            flush_checked(raw_fp, "raw sweep header flush");
        }
    }

    auto emit = [&](const char* op, size_t n, const std::vector<double>& us_list) {
        if (raw_fp) {
            for (size_t r = 0; r < us_list.size(); ++r) {
                CHECK_IO(std::fprintf(raw_fp, "\"%s\",%s,%zu,%zu,%.6f\n",
                                      dev.name.c_str(), op, n, r, us_list[r]) >= 0,
                         "raw sweep row");
            }
            flush_checked(raw_fp, "raw sweep flush");
        }
        double med = median_val(us_list);
        double p95 = percentile_nearest_rank(us_list, 0.95);
        double sum = 0.0; for (double v : us_list) sum += v;
        double mean = sum / (double)us_list.size();
        CHECK_IO(std::fprintf(csv_fp, "\"%s\",%s,%zu,%zu,%.3f,%.3f,%.3f,%.4f\n",
                              dev.name.c_str(), op, n, us_list.size(), med, p95, mean, med / (double)n) >= 0,
                 "sweep row");
        flush_checked(csv_fp, "sweep flush");
    };

    // 1. SM2 64B message Sign & Verify batch sweep (N = 1, 8, 32, 64, 256, 1024, 4096)
    {
        const size_t MAX_N = 4096;
        static const uint8_t NM1[32] = {
            0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
            0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B, 0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x22
        };
        Bytes priv(MAX_N * 32), pub(MAX_N * 64), sig(MAX_N * 64), valid(MAX_N), msgs(MAX_N * 64), ids(MAX_N * 16);
        std::vector<size_t> ioff(MAX_N), ilen(MAX_N, 12), moff(MAX_N), mlen(MAX_N, 64);
        auto is_zero32 = [](const uint8_t p[32]) {
            uint8_t nz = 0;
            for (int j = 0; j < 32; ++j) nz |= p[j];
            return nz == 0u;
        };
        for (size_t i = 0; i < MAX_N; ++i) {
            uint8_t* k = priv.data() + i * 32;
            do {
                for (int w = 0; w < 4; ++w) { uint64_t v = rng(); std::memcpy(k + w * 8, &v, 8); }
            } while (std::memcmp(k, NM1, 32) >= 0 || is_zero32(k));
            std::snprintf(reinterpret_cast<char*>(ids.data() + i * 16), 16, "uid_%08zu", i);
            ioff[i] = i * 16; moff[i] = i * 64;
            for (size_t j = 0; j < 64; ++j) msgs[i * 64 + j] = (uint8_t)rng();
        }
        CHECK(guomi::sm2::pubkey_from_privkey_cuda(priv.data(), pub.data(), MAX_N));

        const std::vector<size_t> ns = {1, 8, 32, 64, 256, 1024, 4096};
        for (size_t n : ns) {
            for (int w = 0; w < 3; ++w) {
                CHECK(guomi::sm2::sign_messages_batch_cuda(priv.data(), pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), n));
            }
            std::vector<double> sign_us(reps), ver_us(reps);
            for (int r = 0; r < reps; ++r) {
                auto t0 = Clock::now();
                CHECK(guomi::sm2::sign_messages_batch_cuda(priv.data(), pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), n));
                sign_us[r] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                // Per-call verification strictly outside the timed window
                std::fill(valid.begin(), valid.begin() + n, 0u);
                CHECK(guomi::sm2::verify_messages_batch_cuda(pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), valid.data(), n));
                for (size_t i = 0; i < n; ++i) CHECK(valid[i] == 1u);
            }
            emit("sm2_sign", n, sign_us);

            for (int w = 0; w < 3; ++w) {
                CHECK(guomi::sm2::verify_messages_batch_cuda(pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), valid.data(), n));
            }
            for (int r = 0; r < reps; ++r) {
                std::fill(valid.begin(), valid.begin() + n, 0u);
                auto t0 = Clock::now();
                CHECK(guomi::sm2::verify_messages_batch_cuda(pub.data(),
                    ids.data(), ioff.data(), ilen.data(), msgs.data(), moff.data(), mlen.data(), sig.data(), valid.data(), n));
                ver_us[r] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                for (size_t i = 0; i < n; ++i) CHECK(valid[i] == 1u);
            }
            emit("sm2_verify", n, ver_us);
        }
    }

    // 2. SM9-IBS 64B Sign & Verify batch sweep (including GT n=16 and P2 n=32 threshold boundaries)
    {
        const size_t MAX_N = 1024;
        uint8_t ks[32] = {0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
                          0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4};
        uint8_t ppubs[129];
        CHECK(guomi::sm9::sm9_ibs_master_pubkey_cuda(ks, ppubs));
        Bytes ids(MAX_N * 16), msgs(MAX_N * 64), dsa(MAX_N * 65), h32(MAX_N * 32), s65(MAX_N * 65), valid(MAX_N);
        std::vector<size_t> ioff(MAX_N), ilen(MAX_N, 12), moff(MAX_N), mlen(MAX_N, 64);
        for (size_t i = 0; i < MAX_N; ++i) {
            std::snprintf(reinterpret_cast<char*>(ids.data() + i * 16), 16, "alice_%06zu", i);
            ioff[i] = i * 16; moff[i] = i * 64;
            for (size_t j = 0; j < 64; ++j) msgs[i * 64 + j] = (uint8_t)rng();
        }
        CHECK(guomi::sm9::sm9_ibs_keygen_batch_cuda(ks, ids.data(), ioff.data(), ilen.data(), dsa.data(), MAX_N));

        const std::vector<size_t> ns = {1, 8, 15, 16, 17, 31, 32, 33, 64, 256, 1024};
        for (size_t n : ns) {
            for (int w = 0; w < 2; ++w) {
                CHECK(guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsa.data(), msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), n));
            }
            std::vector<double> sign_us(reps), ver_us(reps);
            for (int r = 0; r < reps; ++r) {
                auto t0 = Clock::now();
                CHECK(guomi::sm9::sm9_ibs_sign_batch_cuda(ppubs, dsa.data(), msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), n));
                sign_us[r] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                // Per-call verification strictly outside the timed window
                std::fill(valid.begin(), valid.begin() + n, 0u);
                CHECK(guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, ids.data(), ioff.data(), ilen.data(),
                    msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), valid.data(), n));
                for (size_t i = 0; i < n; ++i) CHECK(valid[i] == 1u);
            }
            emit("sm9_ibs_sign", n, sign_us);

            for (int w = 0; w < 2; ++w) {
                CHECK(guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, ids.data(), ioff.data(), ilen.data(),
                    msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), valid.data(), n));
            }
            for (int r = 0; r < reps; ++r) {
                std::fill(valid.begin(), valid.begin() + n, 0u);
                auto t0 = Clock::now();
                CHECK(guomi::sm9::sm9_ibs_verify_batch_cuda(ppubs, ids.data(), ioff.data(), ilen.data(),
                    msgs.data(), moff.data(), mlen.data(), h32.data(), s65.data(), valid.data(), n));
                ver_us[r] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                for (size_t i = 0; i < n; ++i) CHECK(valid[i] == 1u);
            }
            emit("sm9_ibs_verify", n, ver_us);
        }
    }
    return 0;
}

static bool parse_pos_int(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (!end || *end != '\0' || v <= 0 || v > 1000000L) return false;
    out = (int)v;
    return true;
}

static bool same_output_path(const std::string& p1, const std::string& p2) {
    if (p1.empty() || p2.empty()) return false;
    if (p1 == p2) return true;
    std::error_code ec1, ec2;
    auto c1 = std::filesystem::weakly_canonical(std::filesystem::path(p1), ec1);
    auto c2 = std::filesystem::weakly_canonical(std::filesystem::path(p2), ec2);
    if (!ec1 && !ec2 && c1 == c2) return true;
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    struct stat st1 {}, st2 {};
    if (::stat(p1.c_str(), &st1) == 0 && ::stat(p2.c_str(), &st2) == 0) {
        if (st1.st_dev == st2.st_dev && st1.st_ino == st2.st_ino) return true;
    }
#endif
    return false;
}

static void print_usage(const char* prog) {
    std::printf("Usage: %s --mode paired_sm3|batch_sweep [--threads 8] [--reps 11] [--proc 1] [--csv out.csv] [--raw-csv raw.csv] [--append] [--no-header]\n", prog);
}

int main(int argc, char** argv) {
    std::string mode = "paired_sm3";
    int threads = 8;
    int reps = 11;
    int proc_id = 1;
    bool append = false;
    bool no_header = false;
    std::string csv_path;
    std::string raw_csv_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a.rfind("--mode=", 0) == 0) mode = a.substr(7);
        else if (a == "--threads" && i + 1 < argc) {
            if (!parse_pos_int(argv[++i], threads)) { std::fprintf(stderr, "Invalid --threads\n"); return 1; }
        } else if (a.rfind("--threads=", 0) == 0) {
            if (!parse_pos_int(a.substr(10), threads)) { std::fprintf(stderr, "Invalid --threads\n"); return 1; }
        } else if (a == "--reps" && i + 1 < argc) {
            if (!parse_pos_int(argv[++i], reps)) { std::fprintf(stderr, "Invalid --reps\n"); return 1; }
        } else if (a.rfind("--reps=", 0) == 0) {
            if (!parse_pos_int(a.substr(7), reps)) { std::fprintf(stderr, "Invalid --reps\n"); return 1; }
        } else if (a == "--proc" && i + 1 < argc) {
            if (!parse_pos_int(argv[++i], proc_id)) { std::fprintf(stderr, "Invalid --proc\n"); return 1; }
        } else if (a.rfind("--proc=", 0) == 0) {
            if (!parse_pos_int(a.substr(7), proc_id)) { std::fprintf(stderr, "Invalid --proc\n"); return 1; }
        } else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a.rfind("--csv=", 0) == 0) csv_path = a.substr(6);
        else if (a == "--raw-csv" && i + 1 < argc) raw_csv_path = argv[++i];
        else if (a.rfind("--raw-csv=", 0) == 0) raw_csv_path = a.substr(10);
        else if (a == "--append") append = true;
        else if (a == "--no-header") no_header = true;
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
    if (mode != "paired_sm3" && mode != "batch_sweep") {
        std::fprintf(stderr, "Invalid --mode '%s' (expected 'paired_sm3' or 'batch_sweep')\n", mode.c_str());
        return 1;
    }
    if (mode == "paired_sm3" && !raw_csv_path.empty()) {
        std::fprintf(stderr, "ERROR: --raw-csv is only supported with --mode batch_sweep (paired_sm3 already writes raw per-trial rows to --csv).\n");
        return 1;
    }
    if (!csv_path.empty() && !raw_csv_path.empty() && same_output_path(csv_path, raw_csv_path)) {
        std::fprintf(stderr, "ERROR: --csv and --raw-csv must not resolve to the same output file ('%s' vs '%s').\n",
                     csv_path.c_str(), raw_csv_path.c_str());
        return 1;
    }

    FILE* fp = stdout;
    if (!csv_path.empty()) {
        fp = std::fopen(csv_path.c_str(), append ? "a" : "w");
        if (!fp) {
            std::fprintf(stderr, "ERROR: Cannot open CSV output path '%s': %s\n", csv_path.c_str(), std::strerror(errno));
            return 1;
        }
    }
    FILE* raw_fp = nullptr;
    if (!raw_csv_path.empty()) {
        raw_fp = std::fopen(raw_csv_path.c_str(), append ? "a" : "w");
        if (!raw_fp) {
            std::fprintf(stderr, "ERROR: Cannot open raw CSV output path '%s': %s\n", raw_csv_path.c_str(), std::strerror(errno));
            if (fp != stdout) std::fclose(fp);
            return 1;
        }
    }
    bool write_header = !no_header;
    int rc = (mode == "batch_sweep") ? run_batch_sweep(reps, write_header, fp, raw_fp)
                                     : run_paired_sm3(threads, reps, proc_id, write_header, fp);
    if (raw_fp) {
        if (std::fflush(raw_fp) != 0 || std::ferror(raw_fp) != 0 || std::fclose(raw_fp) != 0) {
            std::fprintf(stderr, "ERROR: Failed flushing/closing raw CSV output '%s': %s\n",
                         raw_csv_path.c_str(), std::strerror(errno));
            rc = 1;
        }
    }
    if (fp != stdout) {
        if (std::fflush(fp) != 0 || std::ferror(fp) != 0 || std::fclose(fp) != 0) {
            std::fprintf(stderr, "ERROR: Failed flushing/closing CSV output '%s': %s\n",
                         csv_path.c_str(), std::strerror(errno));
            rc = 1;
        }
    } else if (std::fflush(stdout) != 0 || std::ferror(stdout) != 0) {
        std::fprintf(stderr, "ERROR: Failed flushing stdout CSV output: %s\n", std::strerror(errno));
        rc = 1;
    }
    return rc;
}
