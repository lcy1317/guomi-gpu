#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "guomi_gpu/backend.h"

namespace guomi {

#define GUOMI_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[guomi-gpu] CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

struct GpuHwInfo {
    int num_sms = 36;
    int cc_major = 0;
    int cc_minor = 0;
    size_t vram_bytes = 0;
    size_t l2_bytes = 32ULL << 20;
    char name[256] = "Unknown GPU";
};

inline GpuHwInfo query_gpu_hw_info(int dev = 0) {
    GpuHwInfo info{};
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        info.num_sms    = prop.multiProcessorCount;
        info.cc_major   = prop.major;
        info.cc_minor   = prop.minor;
        info.vram_bytes = prop.totalGlobalMem;
        info.l2_bytes   = (size_t)prop.l2CacheSize;
        snprintf(info.name, sizeof(info.name), "%s", prop.name);
    }
    return info;
}

inline void configure_l2_persisting_window(cudaStream_t stream, void* ptr, size_t bytes) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return;
    if (prop.persistingL2CacheMaxSize <= 0) return;
    size_t limit = std::min((size_t)prop.persistingL2CacheMaxSize, bytes);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit);
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = std::min(bytes, (size_t)prop.accessPolicyMaxWindowSize);
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

inline void reset_l2_persisting_window(cudaStream_t stream) {
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    cudaCtxResetPersistingL2Cache();
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
}

template<typename Fn>
inline BenchResult run_cuda_benchmark(const char* name, size_t batch_size, double total_bytes,
                                      Fn&& fn, int warmup = 5, int runs = 20, cudaStream_t stream = 0) {
    for (int w = 0; w < warmup; ++w) fn();
    GUOMI_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t st, ed;
    GUOMI_CUDA_CHECK(cudaEventCreate(&st));
    GUOMI_CUDA_CHECK(cudaEventCreate(&ed));

    std::vector<double> ms_list;
    ms_list.reserve(runs);
    for (int r = 0; r < runs; ++r) {
        GUOMI_CUDA_CHECK(cudaEventRecord(st, stream));
        fn();
        GUOMI_CUDA_CHECK(cudaEventRecord(ed, stream));
        GUOMI_CUDA_CHECK(cudaEventSynchronize(ed));
        float ms = 0.0f;
        GUOMI_CUDA_CHECK(cudaEventElapsedTime(&ms, st, ed));
        ms_list.push_back((double)ms);
    }

    GUOMI_CUDA_CHECK(cudaEventDestroy(st));
    GUOMI_CUDA_CHECK(cudaEventDestroy(ed));

    double sum = 0.0;
    for (double v : ms_list) sum += v;
    double mean = sum / ms_list.size();
    double var = 0.0;
    for (double v : ms_list) var += (v - mean) * (v - mean);
    double sd = std::sqrt(var / ms_list.size());
    double cv = (mean > 0.0) ? (sd / mean * 100.0) : 0.0;
    double mn = *std::min_element(ms_list.begin(), ms_list.end());
    double mx = *std::max_element(ms_list.begin(), ms_list.end());

    BenchResult res;
    res.name = name;
    res.batch_size = batch_size;
    res.mean_ms = mean;
    res.min_ms = mn;
    res.max_ms = mx;
    res.std_ms = sd;
    res.cv_pct = cv;
    res.throughput_ops = (mean > 0.0) ? (double)batch_size / (mean * 1e-3) : 0.0;
    res.throughput_gbps = (total_bytes > 0.0 && mean > 0.0) ? (total_bytes * 8.0) / (mean * 1e6) : 0.0;
    return res;
}

} // namespace guomi
