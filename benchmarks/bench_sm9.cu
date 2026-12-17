#include "guomi_gpu/sm9.h"
#include "core/bench_utils.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int runs = 10;
    if (argc > 1) {
        char* end = nullptr;
        long v = std::strtol(argv[1], &end, 10);
        if (!end || *end != '\0' || v <= 0 || v > 1000000L) {
            fprintf(stderr, "ERROR: Invalid runs argument '%s' (must be positive integer)\n", argv[1]);
            return 1;
        }
        runs = (int)v;
    }
    if (!guomi::validate_bench_jsonl_env(false)) return 1;
    auto dev = guomi::BackendSelector::query_device(guomi::BackendType::Cuda);
    if (!dev.available) {
        fprintf(stderr, "ERROR: No CUDA GPU available!\n");
        return 1;
    }
    printf("===========================================================================\n");
    printf("guomi-gpu SM9 Benchmark | GPU: %s (CC %d.%d, %d SMs, L2=%.1f MiB, PersistL2=%.1f MiB)\n",
           dev.name.c_str(), dev.compute_major, dev.compute_minor, dev.sm_count,
           dev.l2_cache_bytes / 1048576.0, dev.persisting_l2_max_bytes / 1048576.0);
    printf("===========================================================================\n");

    if (!guomi::sm9::verify_cuda(true)) {
        fprintf(stderr, "ERROR: SM9 GB/T 38635.2 standard verification FAILED!\n");
        return 1;
    }
    guomi::sm9::run_benchmark(runs);
    return guomi::bench_jsonl_had_error() ? 1 : 0;
}
