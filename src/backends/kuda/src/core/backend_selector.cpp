#include "guomi_gpu/backend.h"
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <algorithm>
#ifdef GUOMI_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace guomi {

extern bool opencl_backend_available();
extern bool kuda_backend_available();
#ifdef GUOMI_ENABLE_KUDA
extern DeviceInfo kuda_query_device();
#endif

const char* BackendSelector::backend_name(BackendType type) {
    switch (type) {
        case BackendType::Auto:   return "auto";
        case BackendType::Cuda:   return "cuda";
        case BackendType::OpenCL: return "opencl";
        case BackendType::Kuda:   return "kuda";
        case BackendType::Cpu:    return "cpu";
        default:                  return "unknown";
    }
}

BackendType BackendSelector::parse_env_or_default(BackendType requested) {
    if (requested != BackendType::Auto) return requested;
    const char* env = std::getenv("GUOMI_GPU_BACKEND");
    if (!env || !env[0]) return BackendType::Auto;
    std::string s(env);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    if (s == "cuda")   return BackendType::Cuda;
    if (s == "opencl") return BackendType::OpenCL;
    if (s == "kuda")   return BackendType::Kuda;
    if (s == "cpu")    return BackendType::Cpu;
    return BackendType::Auto;
}

bool BackendSelector::is_available(BackendType type) {
    switch (type) {
        case BackendType::Cuda: {
#ifdef GUOMI_ENABLE_CUDA
            int count = 0;
            return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
#else
            return false;
#endif
        }
        case BackendType::OpenCL:
            return opencl_backend_available();
        case BackendType::Kuda:
            return kuda_backend_available();
        case BackendType::Cpu:
            return true;
        default:
            return false;
    }
}

BackendType BackendSelector::select_best(BackendType requested, size_t batch_size) {
    BackendType pref = parse_env_or_default(requested);
    if (pref != BackendType::Auto) {
        return is_available(pref) ? pref : BackendType::Cpu;
    }
    // GAPS-style heterogeneous threshold: very small sporadic batches take CPU fast path
    if (batch_size > 0 && batch_size < 16) {
        return BackendType::Cpu;
    }
    if (is_available(BackendType::Cuda))   return BackendType::Cuda;
    if (is_available(BackendType::Kuda))   return BackendType::Kuda;
    if (is_available(BackendType::OpenCL)) return BackendType::OpenCL;
    return BackendType::Cpu;
}

DeviceInfo BackendSelector::query_device(BackendType type) {
    DeviceInfo info;
    info.backend = type;
    if (type == BackendType::Cuda) {
#ifdef GUOMI_ENABLE_CUDA
        int count = 0;
        if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= count) dev = 0;
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
                info.available = true;
                info.name = p.name;
                info.compute_major = p.major;
                info.compute_minor = p.minor;
                info.sm_count = p.multiProcessorCount;
                info.max_threads_per_sm = p.maxThreadsPerMultiProcessor;
                info.l2_cache_bytes = p.l2CacheSize;
                info.persisting_l2_max_bytes = p.persistingL2CacheMaxSize;
                info.global_mem_bytes = p.totalGlobalMem;
            }
        }
#endif
    } else if (type == BackendType::OpenCL) {
        info.name = "OpenCL Backend [待完成]";
        info.available = opencl_backend_available();
    } else if (type == BackendType::Kuda) {
#ifdef GUOMI_ENABLE_KUDA
        info = kuda_query_device();
#else
        info.name = "KUDA Cross-Hardware Backend [未启用]";
        info.available = kuda_backend_available();
#endif
    } else if (type == BackendType::Cpu) {
        info.name = "CPU Reference Fallback";
        info.available = true;
    }
    return info;
}

std::vector<DeviceInfo> BackendSelector::enumerate_all() {
    return {
        query_device(BackendType::Cuda),
        query_device(BackendType::Kuda),
        query_device(BackendType::OpenCL),
        query_device(BackendType::Cpu)
    };
}

} // namespace guomi
