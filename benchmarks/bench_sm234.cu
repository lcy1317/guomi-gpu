#include "guomi_gpu/backend.h"
#include "guomi_gpu/guomi_all.h"
#include <cstdio>

int main() {
    auto dev = guomi::BackendSelector::query_device(guomi::BackendType::Cuda);
    printf("===========================================================================\n");
    printf("guomi-gpu SM2 / SM3 / SM4 Suite | GPU: %s (CC %d.%d, %d SMs, L2=%.1f MB)\n",
           dev.name.c_str(), dev.compute_major, dev.compute_minor, dev.sm_count,
           dev.l2_cache_bytes / 1048576.0);
    printf("===========================================================================\n");

    bool ok3 = guomi::sm3::verify_sm3_cuda(true);
    bool ok4 = guomi::sm4::verify_sm4_cuda(true);
    bool ok2 = guomi::sm2::verify_sm2_cuda(true);
    if (!ok3 || !ok4 || !ok2) {
        fprintf(stderr, "ERROR: Standard GM/T verification FAILED!\n");
        return 1;
    }

    printf("\n=== SM3 CUDA Benchmarks on RTX 5060 Ti (Baseline firefrogliu: 350.27 Gbps) ===\n");
    guomi::sm3::run_sm3_benchmark(20);

    printf("\n=== SM4 CUDA Benchmarks on RTX 5060 Ti (Baselines: BESTICSP 54.87 Gbps, caixianzhang 934.89 Gbps) ===\n");
    guomi::sm4::run_sm4_benchmark(20);

    guomi::sm2::run_sm2_benchmark(15);
    return 0;
}
