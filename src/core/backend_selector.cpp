#include "guomi_gpu/backend.h"
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <algorithm>
#ifdef GUOMI_ENABLE_CUDA
#include <cuda_runtime.h>
#endif
#ifdef GUOMI_ENABLE_CANN
#include "backends/cann/cann_runtime.h"
#endif

namespace guomi {

extern bool opencl_backend_available();
extern bool kuda_backend_available();
#ifndef GUOMI_ENABLE_CANN
static inline bool cann_backend_available() { return false; }
#else
extern bool cann_backend_available();
#endif

const char* BackendSelector::backend_name(BackendType type) {
    switch (type) {
        case BackendType::Auto:   return "auto";
        case BackendType::Cuda:   return "cuda";
        case BackendType::OpenCL: return "opencl";
        case BackendType::Kuda:   return "kuda";
        case BackendType::Cpu:    return "cpu";
        case BackendType::Cann:   return "cann";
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
    if (s == "cann" || s == "ascend") return BackendType::Cann;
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
            cudaError_t err = cudaGetDeviceCount(&count);
            if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
            return count > 0;
#else
            return false;
#endif
        }
        case BackendType::Cann:
            return cann_backend_available();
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
    (void)batch_size; // Host-vs-GPU batch crossover depends on host CPU, PCIe, and algorithm; do not hardcode a universal threshold.
    BackendType pref = parse_env_or_default(requested);
    if (pref != BackendType::Auto) {
        return is_available(pref) ? pref : BackendType::Cpu;
    }
    if (is_available(BackendType::Cuda))   return BackendType::Cuda;
    if (is_available(BackendType::Cann))   return BackendType::Cann;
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
        cudaError_t cerr = cudaGetDeviceCount(&count);
        if (cerr != cudaSuccess) {
            (void)cudaGetLastError();
        } else if (count > 0) {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= count) {
                (void)cudaGetLastError();
                dev = 0;
            }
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
            } else {
                (void)cudaGetLastError();
            }
        }
#endif
    } else if (type == BackendType::Cann) {
#ifdef GUOMI_ENABLE_CANN
        return cann::query_device();
#else
        info.name = "Ascend CANN Backend [Disabled]";
        info.available = false;
#endif
    } else if (type == BackendType::OpenCL) {
        info.name = "OpenCL Backend [Planned]";
        info.available = opencl_backend_available();
    } else if (type == BackendType::Kuda) {
        info.name = "KUDA Cross-Hardware Backend [Planned]";
        info.available = kuda_backend_available();
    } else if (type == BackendType::Cpu) {
        info.name = "CPU Reference Helpers (SM3, SM4 block/CTR init, SM2 ZA/DER)";
        info.available = true;
    }
    return info;
}

std::vector<DeviceInfo> BackendSelector::enumerate_all() {
    return {
        query_device(BackendType::Cuda),
        query_device(BackendType::Cann),
        query_device(BackendType::Kuda),
        query_device(BackendType::OpenCL),
        query_device(BackendType::Cpu)
    };
}

} // namespace guomi
