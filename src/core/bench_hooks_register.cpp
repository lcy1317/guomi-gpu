#include "guomi_gpu/backend.h"
#ifdef GUOMI_ENABLE_CUDA
#ifdef GUOMI_ENABLE_SM2
#include "guomi_gpu/sm2.h"
#endif
#ifdef GUOMI_ENABLE_SM3
#include "guomi_gpu/sm3.h"
#endif
#ifdef GUOMI_ENABLE_SM4
#include "guomi_gpu/sm4.h"
#endif
#ifdef GUOMI_ENABLE_SM9
#include "guomi_gpu/sm9.h"
#endif
#endif

namespace guomi {

// Automatically registers verification and benchmark driver hooks when opensmx_bench_drivers is linked.
void register_builtin_bench_hooks() {
#ifdef GUOMI_ENABLE_CUDA
#ifdef GUOMI_ENABLE_SM2
    AlgorithmRegistry::register_hooks(AlgorithmType::Sm2, &sm2::verify_sm2_cuda, &sm2::run_sm2_benchmark);
#endif
#ifdef GUOMI_ENABLE_SM3
    AlgorithmRegistry::register_hooks(AlgorithmType::Sm3, &sm3::verify_sm3_cuda, &sm3::run_sm3_benchmark);
#endif
#ifdef GUOMI_ENABLE_SM4
    AlgorithmRegistry::register_hooks(AlgorithmType::Sm4, &sm4::verify_sm4_cuda, &sm4::run_sm4_benchmark);
#endif
#ifdef GUOMI_ENABLE_SM9
    AlgorithmRegistry::register_hooks(AlgorithmType::Sm9, &sm9::verify_sm9_standard_vectors, &sm9::run_sm9_full_benchmark);
#endif
#endif
}

namespace {
struct BenchHookAutoRegistrar {
    BenchHookAutoRegistrar() { register_builtin_bench_hooks(); }
};
static BenchHookAutoRegistrar g_bench_hook_registrar;
} // namespace

} // namespace guomi
