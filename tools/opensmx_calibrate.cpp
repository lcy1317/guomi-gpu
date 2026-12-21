#include "guomi_gpu/dispatcher.h"
#include "guomi_gpu/workspace.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --out <path.json>            Write calibrated JSON profile\n"
        "  --in <path.json>             Load existing JSON profile before updating\n"
        "  --import-paired-sm3 <csv>    Import paired CPU/GPU SM3 CSV (e.g. v13_1_paired_sm3_5060ti.csv)\n"
        "  --ops <list>                 Comma-separated live ops: sm3,sm3_hmac,sm4_ctr,sm4_ecb,sm4_gcm (default: enabled ops)\n"
        "  --no-live                    Skip live GPU calibration (use with --in / --import-paired-sm3)\n"
        "  --msg-bytes <N>              SM3 representative message length in bytes (default: 1024)\n"
        "  --reps <N>                   Paired repetitions per batch point (default: 5)\n"
        "  --budget-us <F>              Latency budget in microseconds for batch recommendation (default: 1000)\n"
        "  --queue-wait-us <F>          Queue wait overhead in microseconds (default: 0)\n"
        "  -h, --help                   Show this help message\n",
        prog);
}

int main(int argc, char** argv) {
    using namespace guomi;

    std::string in_path, out_path, csv_path, ops_arg;
    bool no_live = false;
    size_t msg_bytes = 1024;
    int reps = 5;
    double budget_us = 1000.0;
    double queue_wait_us = 0.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--in" && i + 1 < argc) {
            in_path = argv[++i];
        } else if (a == "--import-paired-sm3" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (a == "--ops" && i + 1 < argc) {
            ops_arg = argv[++i];
        } else if (a == "--no-live") {
            no_live = true;
        } else if (a == "--msg-bytes" && i + 1 < argc) {
            msg_bytes = (size_t)std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (a == "--budget-us" && i + 1 < argc) {
            budget_us = std::atof(argv[++i]);
        } else if (a == "--queue-wait-us" && i + 1 < argc) {
            queue_wait_us = std::atof(argv[++i]);
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    DynamicDispatcher disp;
    if (!in_path.empty()) {
        Status st = disp.load_profile(in_path);
        if (st != Status::Ok) {
            std::fprintf(stderr, "ERROR: Failed to load profile '%s': %s\n", in_path.c_str(), status_string(st));
            return 1;
        }
    }
    if (!csv_path.empty()) {
        Status st = disp.import_paired_sm3_csv(csv_path, msg_bytes);
        if (st != Status::Ok) {
            std::fprintf(stderr, "ERROR: Failed to import paired SM3 CSV '%s': %s\n", csv_path.c_str(), status_string(st));
            return 1;
        }
        std::printf("[opensmx_calibrate] Imported paired SM3 CSV: %s\n", csv_path.c_str());
    }

    if (!no_live && (BackendSelector::is_available(BackendType::Cuda) ||
                     BackendSelector::is_available(BackendType::Cann))) {
        bool do_sm3 = ops_arg.empty();
        bool do_hmac = ops_arg.empty();
        bool do_ctr = ops_arg.empty();
        bool do_ecb = ops_arg.empty();
        bool do_gcm = ops_arg.empty();
        if (!ops_arg.empty()) {
            std::string cur;
            for (size_t p = 0; p <= ops_arg.size(); ++p) {
                if (p == ops_arg.size() || ops_arg[p] == ',') {
                    OpKind k{};
                    if (parse_op_kind(cur, k)) {
                        if (k == OpKind::Sm3Hash) do_sm3 = true;
                        else if (k == OpKind::Sm3Hmac) do_hmac = true;
                        else if (k == OpKind::Sm4Ctr) do_ctr = true;
                        else if (k == OpKind::Sm4Ecb) do_ecb = true;
                        else if (k == OpKind::Sm4Gcm) do_gcm = true;
                    } else if (!cur.empty()) {
                        std::fprintf(stderr, "ERROR: Unknown op '%s'\n", cur.c_str());
                        return 1;
                    }
                    cur.clear();
                } else {
                    cur += ops_arg[p];
                }
            }
        }
        (void)do_sm3;
        (void)do_hmac;
        (void)do_ctr;
        (void)do_ecb;
        (void)do_gcm;
        GpuWorkspace ws;
#ifdef GUOMI_ENABLE_SM3
        if (do_sm3 && (csv_path.empty() || !ops_arg.empty())) {
            std::printf("[opensmx_calibrate] Running live SM3 calibration (msg=%zu B, reps=%d)...\n", msg_bytes, reps);
            Status st = disp.calibrate_sm3(ws, msg_bytes, reps);
            if (st != Status::Ok) {
                std::fprintf(stderr, "ERROR: SM3 calibration failed: %s\n", status_string(st));
                return 1;
            }
        }
        if (do_hmac) {
            std::printf("[opensmx_calibrate] Running live SM3-HMAC calibration (msg=%zu B, reps=%d)...\n", msg_bytes, reps);
            Status st = disp.calibrate_sm3_hmac(ws, msg_bytes, reps);
            if (st != Status::Ok) {
                std::fprintf(stderr, "ERROR: SM3-HMAC calibration failed: %s\n", status_string(st));
                return 1;
            }
        }
#endif
#ifdef GUOMI_ENABLE_SM4
        if (do_ctr) {
            std::printf("[opensmx_calibrate] Running live SM4-CTR calibration (reps=%d)...\n", reps);
            Status st = disp.calibrate_sm4(ws, OpKind::Sm4Ctr, reps);
            if (st != Status::Ok) {
                std::fprintf(stderr, "ERROR: SM4-CTR calibration failed: %s\n", status_string(st));
                return 1;
            }
        }
        if (do_ecb) {
            std::printf("[opensmx_calibrate] Running live SM4-ECB calibration (reps=%d)...\n", reps);
            Status st = disp.calibrate_sm4(ws, OpKind::Sm4Ecb, reps);
            if (st != Status::Ok) {
                std::fprintf(stderr, "ERROR: SM4-ECB calibration failed: %s\n", status_string(st));
                return 1;
            }
        }
        if (do_gcm) {
            std::printf("[opensmx_calibrate] Running live SM4-GCM calibration (reps=%d)...\n", reps);
            Status st = disp.calibrate_sm4(ws, OpKind::Sm4Gcm, reps);
            if (st != Status::Ok) {
                std::fprintf(stderr, "ERROR: SM4-GCM calibration failed: %s\n", status_string(st));
                return 1;
            }
        }
#endif
    } else if (!no_live) {
        std::fprintf(stderr,
                     "ERROR: Live GPU calibration requested, but no CUDA device is available "
                     "(pass --no-live with --in or --import-paired-sm3 for offline profile operations).\n");
        return 1;
    }

    const auto& prof = disp.profile();
    if (prof.ops.empty()) {
        std::fprintf(stderr, "ERROR: Calibration profile contains zero operation curves; refusing to succeed.\n");
        return 1;
    }
    std::printf("\n=== OpenSMX v%d.%d.%d Per-Machine Calibration Summary ===\n",
                OPENSMX_VERSION_MAJOR, OPENSMX_VERSION_MINOR, OPENSMX_VERSION_PATCH);
    std::printf("GPU: %s (CC %s, %d SMs) | CPU threads: %d\n",
                prof.gpu_name.c_str(), prof.compute_cap.c_str(), prof.sm_count, prof.cpu_threads);
    for (const auto& c : prof.ops) {
        size_t rec = disp.recommend_max_batch(c.op, budget_us, queue_wait_us, c.cpu_backend);
        std::printf("\nOp: %-10s | cpu=%-14s | gpu=%-14s | crossover=%zu | ref=%zuB | max_batch(p95<=%.0fus, wait=%.0fus)=%zu\n",
                    op_kind_name(c.op),
                    c.cpu_backend.empty() ? "unknown" : c.cpu_backend.c_str(),
                    c.gpu_path.empty() ? "unknown" : c.gpu_path.c_str(),
                    c.crossover_batch, c.msg_bytes_ref, budget_us, queue_wait_us, rec);
        std::printf("  %-10s %12s %12s %12s %12s %10s\n",
                    "batch", "cpu_p50(us)", "cpu_p95(us)", "gpu_p50(us)", "gpu_p95(us)", "winner");
        for (const auto& pt : c.points) {
            const char* w = (pt.gpu_p50_us <= pt.cpu_p50_us) ? "GPU" : "CPU";
            std::printf("  %-10zu %12.2f %12.2f %12.2f %12.2f %10s\n",
                        pt.batch, pt.cpu_p50_us, pt.cpu_p95_us, pt.gpu_p50_us, pt.gpu_p95_us, w);
        }
    }

    if (!out_path.empty()) {
        Status st = disp.save_profile(out_path);
        if (st != Status::Ok) {
            std::fprintf(stderr, "ERROR: Failed to save profile '%s': %s\n", out_path.c_str(), status_string(st));
            return 1;
        }
        std::printf("\n[opensmx_calibrate] Saved calibration profile to %s\n", out_path.c_str());
    }
    return 0;
}
