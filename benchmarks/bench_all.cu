#include "guomi_gpu/guomi_all.h"
#include "core/bench_utils.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    printf("Usage: %s [--algo all|sm2|sm3|sm4|sm9] [--runs N] [--json path.jsonl] [N]\n", prog);
}

int main(int argc, char** argv) {
    std::string algo_arg = "all";
    std::string json_path;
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
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::atoi(argv[++i]);
        } else if (arg.rfind("--runs=", 0) == 0) {
            runs = std::atoi(arg.substr(7).c_str());
        } else if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg.rfind("--json=", 0) == 0) {
            json_path = arg.substr(7);
        } else if (arg[0] != '-') {
            runs = std::atoi(arg.c_str());
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
    if (!json_path.empty()) {
        guomi::set_bench_jsonl_path(json_path, true);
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

    auto dev = guomi::BackendSelector::query_device(guomi::BackendType::Cuda);
    if (!dev.available) {
        fprintf(stderr, "ERROR: No CUDA GPU available!\n");
        return 1;
    }
    printf("===========================================================================\n");
    printf("guomi-gpu Unified Benchmark Suite (SM2 | SM3 | SM4 | SM9)\n");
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
