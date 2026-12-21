// Paired GpuWorkspace vs legacy synchronous API benchmark (single-stream & multi-stream).
// Uses exclusively installed public runtime headers (<guomi_gpu/sm3.h>, <guomi_gpu/sm4.h>, <guomi_gpu/sm9.h>).
#include <guomi_gpu/backend.h>
#include <guomi_gpu/sm3.h>
#ifdef GUOMI_ENABLE_SM4
#include <guomi_gpu/sm4.h>
#endif
#include <guomi_gpu/sm9.h>
#include <guomi_gpu/status.h>
#include <guomi_gpu/workspace.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace guomi;
using Clock = std::chrono::steady_clock;

static double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

enum class BenchOp { Sm3_1KB, Sm4Gcm_1M, Sm9IbsVerify };

struct Workload {
    BenchOp op;
    size_t n;
    std::vector<uint8_t> msgs, ids, ppubs, h, s, expected;
    std::vector<size_t> moff, mlen, ioff, ilen;
    uint8_t gcm_key[16]{};
    uint8_t gcm_iv[12]{};
    uint8_t gcm_aad[20]{};

    explicit Workload(BenchOp which, uint8_t key_tag = 1u)
        : op(which),
          n(which == BenchOp::Sm9IbsVerify ? 64u : (which == BenchOp::Sm4Gcm_1M ? 1u : 1024u)),
          msgs(which == BenchOp::Sm4Gcm_1M ? (1ULL << 20) : (n * (which == BenchOp::Sm9IbsVerify ? 48u : 1024u))),
          ids(n * 12u),
          ppubs(129u),
          h(n * 32u),
          s(n * 65u),
          expected(which == BenchOp::Sm4Gcm_1M ? ((1ULL << 20) + 16u) : (n * (which == BenchOp::Sm9IbsVerify ? 1u : 32u)), 1u),
          moff(n),
          mlen(n, which == BenchOp::Sm9IbsVerify ? 48u : (which == BenchOp::Sm4Gcm_1M ? (1ULL << 20) : 1024u)),
          ioff(n),
          ilen(n, 12u) {
        if (op == BenchOp::Sm4Gcm_1M) {
#ifdef GUOMI_ENABLE_SM4
            for (int i = 0; i < 16; ++i) gcm_key[i] = (uint8_t)(0x10u * key_tag + i);
            for (int i = 0; i < 12; ++i) gcm_iv[i]  = (uint8_t)(0xA0u + i);
            for (int i = 0; i < 20; ++i) gcm_aad[i] = (uint8_t)(0xC0u + i);
            for (size_t i = 0; i < msgs.size(); ++i) msgs[i] = (uint8_t)((i * 37u + 13u + key_tag) & 0xFFu);
            if (sm4::sm4_gcm_encrypt_cpu(gcm_key, gcm_iv, 12u, gcm_aad, 20u,
                                         msgs.data(), expected.data(), msgs.size(),
                                         expected.data() + msgs.size(), 16u) != Status::Ok) {
                std::fprintf(stderr, "ERROR: Failed computing SM4-GCM CPU reference\n");
                std::exit(1);
            }
#endif
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            moff[i] = i * mlen[i];
            ioff[i] = i * 12u;
            for (size_t j = 0; j < mlen[i]; ++j) {
                msgs[moff[i] + j] = (uint8_t)((29u * j + i + (i / 251u) * 7u + (j / 251u)) % 251u);
            }
            msgs[moff[i]] = (uint8_t)(i & 0xFFu);
            msgs[moff[i] + 1] = (uint8_t)((i >> 8) & 0xFFu);
            for (size_t j = 0; j < 12u; ++j) ids[ioff[i] + j] = (uint8_t)((i + j) % 251u);
        }
        if (op == BenchOp::Sm3_1KB) {
            if (sm3::hash_messages_batch_cpu(msgs.data(), moff.data(), mlen.data(), expected.data(), n) != Status::Ok) {
                std::fprintf(stderr, "ERROR: Failed computing SM3 CPU reference\n");
                std::exit(1);
            }
            return;
        }
        // Deterministic public benchmark fixtures only (not for cryptographic use)
        std::vector<uint8_t> ks(32, 0u), dsa(n * 65), r(n * 32);
        ks[30] = 0x13u;
        ks[31] = key_tag;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < 32; ++j) {
                r[i * 32 + j] = (j == 0) ? 0x17u : (uint8_t)((i * 31u + j * 83u + 9u) % 251u);
            }
        }
        if (!sm9::sm9_ibs_master_pubkey_cuda(ks.data(), ppubs.data()) ||
            !sm9::sm9_ibs_keygen_batch_cuda(ks.data(), ids.data(), ioff.data(), ilen.data(), dsa.data(), n) ||
            !sm9::sm9_ibs_sign_batch_cuda(ppubs.data(), dsa.data(), msgs.data(), moff.data(), mlen.data(),
                                          h.data(), s.data(), n, r.data())) {
            std::fprintf(stderr, "ERROR: Failed preparing SM9 benchmark fixture\n");
            std::exit(1);
        }
    }

    bool execute(GpuWorkspace& ws, bool use_workspace, std::vector<uint8_t>& out) const {
        if (op == BenchOp::Sm9IbsVerify) {
            if (use_workspace) {
                return sm9::ibs_verify_batch(ws, ppubs.data(), ids.data(), ioff.data(), ilen.data(),
                                             msgs.data(), moff.data(), mlen.data(),
                                             h.data(), s.data(), out.data(), n) == Status::Ok;
            }
            return sm9::sm9_ibs_verify_batch_cuda(ppubs.data(), ids.data(), ioff.data(), ilen.data(),
                                                  msgs.data(), moff.data(), mlen.data(),
                                                  h.data(), s.data(), out.data(), n);
        }
        if (op == BenchOp::Sm4Gcm_1M) {
#ifdef GUOMI_ENABLE_SM4
            if (use_workspace) {
                return sm4::gcm_encrypt(ws, gcm_key, gcm_iv, 12u, gcm_aad, 20u,
                                        msgs.data(), out.data(), msgs.size(),
                                        out.data() + msgs.size(), 16u) == Status::Ok;
            }
            return sm4::sm4_gcm_encrypt_cuda(gcm_key, gcm_iv, 12u, gcm_aad, 20u,
                                             msgs.data(), out.data(), msgs.size(),
                                             out.data() + msgs.size(), 16u);
#else
            return false;
#endif
        }
        if (use_workspace) {
            return sm3::hash_messages_batch(ws, msgs.data(), moff.data(), mlen.data(), out.data(), n) == Status::Ok;
        }
        return sm3::hash_messages_batch_cuda(msgs.data(), moff.data(), mlen.data(), out.data(), n);
    }
};

struct WindowResult {
    double wall_us = 0.0;
    size_t ws_allocs = 0;
    size_t mpk_hits = 0;
    size_t mpk_misses = 0;
};

static WindowResult run_window(const Workload& w, int threads, bool use_ws, int warmup, int reps) {
    std::mutex mu;
    std::condition_variable cv;
    int ready = 0, done = 0;
    bool go = false, release = false;

    std::vector<std::thread> workers;
    std::vector<Clock::time_point> ends((size_t)threads);
    std::vector<size_t> allocs((size_t)threads), hits((size_t)threads), misses((size_t)threads);

    for (int j = 0; j < threads; ++j) {
        workers.emplace_back([&, j]() {
            GpuWorkspace ws;
            std::vector<uint8_t> out(w.expected.size());
            for (int k = 0; k < warmup; ++k) {
                if (!w.execute(ws, use_ws, out) || out != w.expected) {
                    std::fprintf(stderr, "ERROR: Warmup verification failed\n");
                    std::exit(1);
                }
            }
            auto before = ws.stats();
            {
                std::unique_lock<std::mutex> lk(mu);
                ++ready;
                cv.notify_all();
                cv.wait(lk, [&]() { return go; });
            }
            for (int k = 0; k < reps; ++k) {
                if (!w.execute(ws, use_ws, out) || out != w.expected) {
                    std::fprintf(stderr, "ERROR: Timed iteration verification failed\n");
                    std::exit(1);
                }
            }
            ends[j] = Clock::now();
            auto after = ws.stats();
            allocs[j] = after.alloc_count - before.alloc_count;
            hits[j] = after.sm9_mpk_cache_hits - before.sm9_mpk_cache_hits;
            misses[j] = after.sm9_mpk_cache_misses - before.sm9_mpk_cache_misses;
            {
                std::unique_lock<std::mutex> lk(mu);
                ++done;
                cv.notify_all();
                cv.wait(lk, [&]() { return release; });
            }
        });
    }

    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&]() { return ready == threads; });
    auto t0 = Clock::now();
    go = true;
    cv.notify_all();
    cv.wait(lk, [&]() { return done == threads; });
    auto t1 = *std::max_element(ends.begin(), ends.end());
    release = true;
    cv.notify_all();
    lk.unlock();
    for (auto& th : workers) th.join();

    WindowResult res{};
    res.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    for (int j = 0; j < threads; ++j) {
        res.ws_allocs += allocs[j];
        res.mpk_hits += hits[j];
        res.mpk_misses += misses[j];
    }
    return res;
}

static void verify_mpk_cache_controls() {
    Workload a(BenchOp::Sm9IbsVerify, 1u), b(BenchOp::Sm9IbsVerify, 2u);
    GpuWorkspace ws;
    std::vector<uint8_t> out(64);
    for (Workload* p : {&a, &b, &a, &b}) {
        if (!p->execute(ws, true, out) || out != p->expected) {
            std::fprintf(stderr, "ERROR: SM9 A/B/A/B MPK cache switch control failed\n");
            std::exit(1);
        }
        p->msgs[0] ^= 0x01u;
        for (bool use_ws : {true, false}) {
            if (!p->execute(ws, use_ws, out) || out[0] != 0u ||
                std::count(out.begin(), out.end(), (uint8_t)1u) != 63) {
                std::fprintf(stderr, "ERROR: SM9 single-item tamper rejection control failed\n");
                std::exit(1);
            }
        }
        p->msgs[0] ^= 0x01u;
    }
#ifdef GUOMI_ENABLE_SM4
    Workload ga(BenchOp::Sm4Gcm_1M, 1u), gb(BenchOp::Sm4Gcm_1M, 2u);
    std::vector<uint8_t> gout(ga.expected.size());
    for (Workload* p : {&ga, &gb, &ga, &gb}) {
        if (!p->execute(ws, true, gout) || gout != p->expected) {
            std::fprintf(stderr, "ERROR: SM4-GCM A/B/A/B key cache switch control failed\n");
            std::exit(1);
        }
    }
#endif
}

int main(int argc, char** argv) {
    int blocks = 8;
    int threads_multi = 4;
    int warmup = 4;
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--blocks" && i + 1 < argc) blocks = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads_multi = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--blocks N] [--threads K] [--warmup W] [--csv path.csv]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }
    if (blocks < 1) blocks = 1;
    if (threads_multi < 2) threads_multi = 2;

    auto dev = BackendSelector::query_device(
        BackendSelector::is_available(BackendType::Cuda) ? BackendType::Cuda : BackendType::Cann);
    if (!dev.available) {
        std::fprintf(stderr, "ERROR: No CUDA/CANN accelerator available for bench_workspace.\n");
        return 1;
    }

    verify_mpk_cache_controls();

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path, std::ios::out | std::ios::trunc);
        if (!csv) {
            std::fprintf(stderr, "ERROR: Cannot open CSV output '%s'\n", csv_path.c_str());
            return 1;
        }
        csv << "version,gpu,op,batch,threads,reps,block,position,api,wall_us,ws_allocs,mpk_hits,mpk_misses\n";
    }

    std::printf("==================================================================================\n");
    std::printf("OpenSMX v%d.%d.%d Paired GpuWorkspace vs Legacy Benchmark | GPU: %s\n",
                OPENSMX_VERSION_MAJOR, OPENSMX_VERSION_MINOR, OPENSMX_VERSION_PATCH, dev.name.c_str());
    std::printf("Protocol: %d interleaved blocks, %d warmup runs, full output verified every call\n",
                blocks, warmup);
    std::printf("==================================================================================\n");

    std::vector<BenchOp> ops = {BenchOp::Sm3_1KB,
#ifdef GUOMI_ENABLE_SM4
                                BenchOp::Sm4Gcm_1M,
#endif
                                BenchOp::Sm9IbsVerify};
    for (BenchOp which : ops) {
        Workload w(which);
        const char* op_name = (which == BenchOp::Sm9IbsVerify) ? "sm9_ibs_verify"
                            : (which == BenchOp::Sm4Gcm_1M)    ? "sm4_gcm_1m"
                                                                : "sm3_1kb";
        const int reps = (which == BenchOp::Sm9IbsVerify) ? 10
                       : (which == BenchOp::Sm4Gcm_1M)    ? 40
                                                           : 120;

        for (int thr : {1, threads_multi}) {
            std::vector<double> leg_list, ws_list, ratios;
            size_t tot_allocs = 0, tot_hits = 0, tot_misses = 0;

            for (int blk = 0; blk < blocks; ++blk) {
                bool ws_first = ((blk & 1) == 1);
                WindowResult r_leg{}, r_ws{};
                if (ws_first) {
                    r_ws  = run_window(w, thr, true,  warmup, reps);
                    r_leg = run_window(w, thr, false, warmup, reps);
                } else {
                    r_leg = run_window(w, thr, false, warmup, reps);
                    r_ws  = run_window(w, thr, true,  warmup, reps);
                }
                leg_list.push_back(r_leg.wall_us);
                ws_list.push_back(r_ws.wall_us);
                ratios.push_back(r_leg.wall_us / r_ws.wall_us);
                tot_allocs += r_ws.ws_allocs;
                tot_hits += r_ws.mpk_hits;
                tot_misses += r_ws.mpk_misses;

                if (csv) {
                    if (ws_first) {
                        csv << OPENSMX_VERSION_STRING << ",\"" << dev.name << "\"," << op_name << ","
                            << w.n << "," << thr << "," << reps << "," << blk << ",0,workspace,"
                            << r_ws.wall_us << "," << r_ws.ws_allocs << "," << r_ws.mpk_hits << "," << r_ws.mpk_misses << "\n";
                        csv << OPENSMX_VERSION_STRING << ",\"" << dev.name << "\"," << op_name << ","
                            << w.n << "," << thr << "," << reps << "," << blk << ",1,legacy,"
                            << r_leg.wall_us << ",0,0,0\n";
                    } else {
                        csv << OPENSMX_VERSION_STRING << ",\"" << dev.name << "\"," << op_name << ","
                            << w.n << "," << thr << "," << reps << "," << blk << ",0,legacy,"
                            << r_leg.wall_us << ",0,0,0\n";
                        csv << OPENSMX_VERSION_STRING << ",\"" << dev.name << "\"," << op_name << ","
                            << w.n << "," << thr << "," << reps << "," << blk << ",1,workspace,"
                            << r_ws.wall_us << "," << r_ws.ws_allocs << "," << r_ws.mpk_hits << "," << r_ws.mpk_misses << "\n";
                    }
                }
            }

            double med_leg = median_val(leg_list);
            double med_ws  = median_val(ws_list);
            double med_ratio = median_val(ratios);
            if (thr == 1) {
                std::printf("  %-15s (1-stream, N=%4zu) | Legacy: %9.1f us/batch | Workspace: %9.1f us/batch | Paired: %.3fx (allocs=%zu, mpk_hits=%zu)\n",
                            op_name, w.n, med_leg / reps, med_ws / reps, med_ratio, tot_allocs, tot_hits);
            } else {
                double ops_leg = (double)(thr * reps * w.n) / (med_leg * 1e-6);
                double ops_ws  = (double)(thr * reps * w.n) / (med_ws * 1e-6);
                std::printf("  %-15s (%d-stream, N=%4zu) | Legacy: %11.0f op/s | Workspace: %11.0f op/s | Paired: %.3fx (allocs=%zu, mpk_hits=%zu)\n",
                            op_name, thr, w.n, ops_leg, ops_ws, med_ratio, tot_allocs, tot_hits);
            }
        }
    }

    if (csv) {
        csv.flush();
        if (!csv.good()) {
            std::fprintf(stderr, "ERROR: Failed writing CSV '%s'\n", csv_path.c_str());
            return 1;
        }
        std::printf("\n[bench_workspace] Wrote paired window records to %s\n", csv_path.c_str());
    }
    return 0;
}
