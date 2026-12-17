#include "guomi_gpu/sm4.h"
#include "core/bench_utils.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int runs = 20;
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
    printf("guomi-gpu SM4 Benchmark | GPU: %s (CC %d.%d, %d SMs, L2=%.1f MiB)\n",
           dev.name.c_str(), dev.compute_major, dev.compute_minor, dev.sm_count,
           dev.l2_cache_bytes / 1048576.0);
    printf("===========================================================================\n");

    if (!guomi::sm4::verify_cuda(true)) {
        fprintf(stderr, "ERROR: SM4 GB/T 32907 standard verification FAILED!\n");
        return 1;
    }
    printf("\n=== SM4 CUDA Benchmarks on %s ===\n", dev.name.c_str());
    guomi::sm4::run_benchmark(runs);
    return guomi::bench_jsonl_had_error() ? 1 : 0;
}
