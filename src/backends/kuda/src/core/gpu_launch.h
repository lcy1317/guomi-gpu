#pragma once
/*
 * gpu_launch.h - Zero-overhead dual-mode kernel launch & namespace bridge.
 *
 * Three compilation modes for each algorithm module (SM2 / SM3 / SM4 / SM9):
 *   1. Default (native CUDA .cu):
 *        GUOMI_LAUNCH / GUOMI_LAUNCH_T expand directly to native `fn<<<...>>>(...)`
 *        inside `namespace guomi::cuda_impl` (zero runtime overhead, identical SASS).
 *   2. GUOMI_KUDA_DEVICE_ONLY (offline `nvcc -fatbin` / `kudacc`):
 *        Compiles ONLY __device__ / __constant__ / __global__ kernels with clean
 *        short `extern "C"` names (< 64 chars) into standalone .fatbin / .cubin modules.
 *   3. GUOMI_KUDA_HOST_ONLY (plain g++, ZERO <cuda_runtime.h>, ZERO libcudart):
 *        Compiles ONLY host orchestration inside `namespace guomi::kuda_impl`;
 *        every GUOMI_LAUNCH / GUOMI_LAUNCH_T resolves & caches CUfunction once
 *        via kuModuleGetFunction and dispatches type-safely via kuLaunchKernel.
 */

#ifdef GUOMI_KUDA_HOST_ONLY
    #include "backends/kuda/kuda_compat.h"
    #include "backends/kuda/kuda_runtime.h"

    #define GUOMI_IMPL_NS_BEGIN namespace guomi { namespace kuda_impl {
    #define GUOMI_IMPL_NS_END   } }

    #define GUOMI_LAUNCH(MOD, FN, GRID, BLOCK, SMEM, STREAM, ...) do { \
        static ::CUfunction _ku_fn_cache = nullptr; \
        if (!_ku_fn_cache) _ku_fn_cache = ::guomi::kuda_rt::get_function(::guomi::kuda_rt::MOD, #FN); \
        ::guomi::kuda_rt::TypedLauncher<decltype(&FN)>::call( \
            _ku_fn_cache, ::guomi::kuda_rt::Dim3(GRID), ::guomi::kuda_rt::Dim3(BLOCK), \
            static_cast<size_t>(SMEM), static_cast<::CUstream>(STREAM), ##__VA_ARGS__); \
    } while (0)

    #define GUOMI_LAUNCH_T(MOD, CUDA_EXPR, KU_SYM, GRID, BLOCK, SMEM, STREAM, ...) \
        GUOMI_LAUNCH(MOD, KU_SYM, GRID, BLOCK, SMEM, STREAM, ##__VA_ARGS__)

    #define GUOMI_SET_FUNC_CARVEOUT(MOD, FN, VAL) do { \
        ::CUfunction _f = ::guomi::kuda_rt::get_function(::guomi::kuda_rt::MOD, #FN); \
        if (_f) (void)::kuFuncSetAttribute(_f, KU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, (VAL)); \
    } while (0)

    #define GUOMI_BACKEND_TAG "KUDA"

#elif defined(GUOMI_KUDA_DEVICE_ONLY)
    #define GUOMI_KERNEL extern "C" __global__
    #define GUOMI_IMPL_NS_BEGIN namespace guomi { namespace device_only {
    #define GUOMI_IMPL_NS_END   } }

#else
    /* Native CUDA compilation (100% identical to original <<<>>> launches). */
    #define GUOMI_KERNEL extern "C" __global__
    #define GUOMI_IMPL_NS_BEGIN namespace guomi { namespace cuda_impl {
    #define GUOMI_IMPL_NS_END   } }

    #define GUOMI_UNPACK(...) __VA_ARGS__

    #define GUOMI_LAUNCH(MOD, FN, GRID, BLOCK, SMEM, STREAM, ...) \
        FN<<<(GRID), (BLOCK), (SMEM), (STREAM)>>>(__VA_ARGS__)

    #define GUOMI_LAUNCH_T(MOD, CUDA_EXPR, KU_SYM, GRID, BLOCK, SMEM, STREAM, ...) \
        GUOMI_UNPACK CUDA_EXPR<<<(GRID), (BLOCK), (SMEM), (STREAM)>>>(__VA_ARGS__)

    #define GUOMI_SET_FUNC_CARVEOUT(MOD, FN, VAL) \
        (void)cudaFuncSetAttribute(FN, cudaFuncAttributePreferredSharedMemoryCarveout, (VAL))

    #define GUOMI_BACKEND_TAG "CUDA"
#endif
