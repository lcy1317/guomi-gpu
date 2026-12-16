#include "guomi_gpu/sm9.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int runs = (argc > 1) ? std::atoi(argv[1]) : 10;
    if (runs <= 0) runs = 10;
    auto be = guomi::BackendSelector::select_best();
    auto dev = guomi::BackendSelector::query_device(be);
    if (!dev.available || be == guomi::BackendType::Cpu) {
        fprintf(stderr, "ERROR: No GPU backend available!\n");
        return 1;
    }
    printf("===========================================================================\n");
    printf("guomi-gpu SM9 Benchmark [%s] | GPU: %s (CC %d.%d, %d SMs, L2=%.1f MB, PersistL2=%.1f MB)\n",
           guomi::BackendSelector::backend_name(be),
           dev.name.c_str(), dev.compute_major, dev.compute_minor, dev.sm_count,
           dev.l2_cache_bytes / 1048576.0, dev.persisting_l2_max_bytes / 1048576.0);
    printf("===========================================================================\n");

    if (!guomi::sm9::verify_cuda(true)) {
        fprintf(stderr, "ERROR: SM9 GM/T 0044-2016 standard verification FAILED!\n");
        return 1;
    }
    guomi::sm9::run_benchmark(runs);
    return 0;
}
