#include "guomi_gpu/sm4.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int runs = (argc > 1) ? std::atoi(argv[1]) : 20;
    if (runs <= 0) runs = 20;
    auto be = guomi::BackendSelector::select_best();
    auto dev = guomi::BackendSelector::query_device(be);
    if (!dev.available || be == guomi::BackendType::Cpu) {
        fprintf(stderr, "ERROR: No GPU backend available!\n");
        return 1;
    }
    printf("===========================================================================\n");
    printf("guomi-gpu SM4 Benchmark [%s] | GPU: %s (CC %d.%d, %d SMs, L2=%.1f MB)\n",
           guomi::BackendSelector::backend_name(be),
           dev.name.c_str(), dev.compute_major, dev.compute_minor, dev.sm_count,
           dev.l2_cache_bytes / 1048576.0);
    printf("===========================================================================\n");

    if (!guomi::sm4::verify_cuda(true)) {
        fprintf(stderr, "ERROR: SM4 GM/T 0002-2016 standard verification FAILED!\n");
        return 1;
    }
    printf("\n=== SM4 %s Benchmarks on %s ===\n",
           be == guomi::BackendType::Kuda ? "KUDA" : "CUDA", dev.name.c_str());
    guomi::sm4::run_benchmark(runs);
    return 0;
}
