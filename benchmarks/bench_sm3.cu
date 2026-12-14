#include "guomi_gpu/sm3.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int runs = (argc > 1) ? std::atoi(argv[1]) : 20;
    if (runs <= 0) runs = 20;
    auto dev = guomi::BackendSelector::query_device(guomi::BackendType::Cuda);
    if (!dev.available) {
        fprintf(stderr, "ERROR: No CUDA GPU available!\n");
        return 1;
    }
    printf("===========================================================================\n");
    printf("guomi-gpu SM3 Benchmark | GPU: %s (CC %d.%d, %d SMs, L2=%.1f MB)\n",
           dev.name.c_str(), dev.compute_major, dev.compute_minor, dev.sm_count,
           dev.l2_cache_bytes / 1048576.0);
    printf("===========================================================================\n");

    if (!guomi::sm3::verify_cuda(true)) {
        fprintf(stderr, "ERROR: SM3 GM/T 0004-2012 standard verification FAILED!\n");
        return 1;
    }
    printf("\n=== SM3 CUDA Benchmarks on %s ===\n", dev.name.c_str());
    guomi::sm3::run_benchmark(runs);
    return 0;
}
