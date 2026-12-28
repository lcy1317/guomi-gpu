#include "guomi_gpu/guomi_all.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    printf("Usage: %s [--algo all|sm2|sm3|sm4|sm9] [--backend auto|cuda|kuda] [--runs N] [N]\n", prog);
}

int main(int argc, char** argv) {
    std::string algo_arg = "all";
    int runs = 0; // 0 => per-algorithm default

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--algo" && i + 1 < argc) {
            algo_arg = argv[++i];
        } else if (arg.rfind("--algo=", 0) == 0) {
            algo_arg = arg.substr(7);
        } else if (arg == "--backend" && i + 1 < argc) {
            setenv("GUOMI_GPU_BACKEND", argv[++i], 1);
        } else if (arg.rfind("--backend=", 0) == 0) {
            setenv("GUOMI_GPU_BACKEND", arg.substr(10).c_str(), 1);
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::atoi(argv[++i]);
        } else if (arg.rfind("--runs=", 0) == 0) {
            runs = std::atoi(arg.substr(7).c_str());
        } else if (arg[0] != '-') {
            runs = std::atoi(arg.c_str());
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    std::vector<guomi::AlgorithmType> selected;
    if (algo_arg == "all") {
        for (const auto& d : guomi::AlgorithmRegistry::all()) selected.push_back(d.type);
    } else {
        guomi::AlgorithmType a;
        if (!guomi::AlgorithmRegistry::parse_name(algo_arg, a)) {
            fprintf(stderr, "Unknown algorithm: %s (expected all|sm2|sm3|sm4|sm9)\n", algo_arg.c_str());
            return 1;
        }
        selected.push_back(a);
    }

    auto be = guomi::BackendSelector::select_best();
    auto dev = guomi::BackendSelector::query_device(be);
    if (!dev.available || be == guomi::BackendType::Cpu) {
        fprintf(stderr, "ERROR: No GPU backend (CUDA/KUDA) available!\n");
        return 1;
    }
    printf("===========================================================================\n");
    printf("guomi-gpu Unified Benchmark Suite (SM2 | SM3 | SM4 | SM9) [Backend: %s]\n",
           guomi::BackendSelector::backend_name(be));
    printf("GPU: %s (CC %d.%d, %d SMs, L2=%.1f MB, PersistL2=%.1f MB)\n",
           dev.name.c_str(), dev.compute_major, dev.compute_minor, dev.sm_count,
           dev.l2_cache_bytes / 1048576.0, dev.persisting_l2_max_bytes / 1048576.0);
    printf("===========================================================================\n");

    for (auto algo : selected) {
        const auto& desc = guomi::AlgorithmRegistry::describe(algo);
        printf("\n--- [%s] %s (%s) ---\n", desc.id, desc.standard, desc.description);
        if (!guomi::AlgorithmRegistry::verify(algo, true)) {
            fprintf(stderr, "ERROR: %s (%s) standard verification FAILED!\n", desc.id, desc.standard);
            return 1;
        }
        guomi::AlgorithmRegistry::benchmark(algo, runs);
    }
    return 0;
}
