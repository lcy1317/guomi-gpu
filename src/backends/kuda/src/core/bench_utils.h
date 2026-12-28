#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cerrno>
#ifdef GUOMI_KUDA_HOST_ONLY
#include "backends/kuda/kuda_compat.h"
#else
#include <cuda_runtime.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#include <sys/random.h>
#endif
#include "guomi_gpu/backend.h"

namespace guomi {

// Fatal check macro for standalone benchmarks and test harnesses only.
#define GUOMI_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[guomi-gpu] CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// Non-fatal check macros for public library APIs: return false cleanly after RAII cleanup.
#define GUOMI_CUDA_TRY(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[guomi-gpu] CUDA API error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        return false; \
    } \
} while (0)

// RAII device buffer for public library APIs (prevents leaks on early error return; supports secret zeroization).
template<typename T>
struct CudaBuffer {
    T* ptr = nullptr;
    size_t bytes = 0;
    bool secret = false;

    CudaBuffer() = default;
    explicit CudaBuffer(bool is_secret) : secret(is_secret) {}
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;
    CudaBuffer(CudaBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes), secret(o.secret) {
        o.ptr = nullptr; o.bytes = 0;
    }
    ~CudaBuffer() { reset(); }

    cudaError_t alloc(size_t count) {
        reset();
        if (count == 0) return cudaSuccess;
        if (count > SIZE_MAX / sizeof(T)) return cudaErrorMemoryAllocation;
        size_t req = count * sizeof(T);
        cudaError_t err = cudaMalloc(&ptr, req);
        if (err == cudaSuccess) bytes = req;
        else { ptr = nullptr; bytes = 0; }
        return err;
    }

    void reset() {
        if (ptr) {
            if (secret && bytes > 0) {
                (void)cudaMemset(ptr, 0, bytes);
                (void)cudaDeviceSynchronize();
            }
            (void)cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    T* get() const { return ptr; }
    explicit operator bool() const { return ptr != nullptr; }
};

inline void secure_zero(void* p, size_t len) {
    if (!p || len == 0) return;
#if defined(__linux__) && defined(__GLIBC__)
    explicit_bzero(p, len);
#else
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t i = 0; i < len; ++i) vp[i] = 0u;
#endif
}

// Unbiased OS CSPRNG reader using getrandom(2) with EINTR/short-read handling (unbuffered fallback to /dev/urandom).
inline bool fill_csprng_bytes(uint8_t* dst, size_t len) {
    if (len == 0) return true;
    if (!dst) return false;
#if defined(__linux__)
    size_t got = 0;
    while (got < len) {
        ssize_t r = ::getrandom(dst + got, len - got, 0);
        if (r > 0) {
            got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    if (got == len) return true;
    int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    while (got < len) {
        ssize_t r = ::read(fd, dst + got, len - got);
        if (r > 0) {
            got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            ::close(fd);
            return false;
        }
    }
    ::close(fd);
    return true;
#else
    FILE* fp = std::fopen("/dev/urandom", "rb");
    if (!fp) return false;
    size_t n = std::fread(dst, 1, len, fp);
    std::fclose(fp);
    return n == len;
#endif
}

struct GpuHwInfo {
    int num_sms = 36;
    int cc_major = 0;
    int cc_minor = 0;
    size_t vram_bytes = 0;
    size_t l2_bytes = 32ULL << 20;
    char name[256] = "Unknown GPU";
};

inline int active_cuda_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return dev;
}

inline GpuHwInfo query_gpu_hw_info(int dev = -1) {
    GpuHwInfo info{};
    if (dev < 0) dev = active_cuda_device();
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
    int dev = active_cuda_device();
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { (void)cudaGetLastError(); return; }
    if (prop.persistingL2CacheMaxSize <= 0) return;
    size_t limit = std::min((size_t)prop.persistingL2CacheMaxSize, bytes);
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = std::min(bytes, (size_t)prop.accessPolicyMaxWindowSize);
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

inline void reset_l2_persisting_window(cudaStream_t stream) {
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess)
        (void)cudaGetLastError();
    if (cudaCtxResetPersistingL2Cache() != cudaSuccess)
        (void)cudaGetLastError();
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) != cudaSuccess)
        (void)cudaGetLastError();
}

template<typename Fn>
inline BenchResult run_cuda_benchmark(const char* name, size_t batch_size, double total_bytes,
                                      Fn&& fn, int warmup = 5, int runs = 20, cudaStream_t stream = 0) {
    if (warmup < 0) warmup = 0;
    if (runs <= 0) runs = 1;
    for (int w = 0; w < warmup; ++w) {
        fn();
        GUOMI_CUDA_CHECK(cudaGetLastError());
    }
    GUOMI_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t st, ed;
    GUOMI_CUDA_CHECK(cudaEventCreate(&st));
    GUOMI_CUDA_CHECK(cudaEventCreate(&ed));

    std::vector<double> ms_list;
    ms_list.reserve((size_t)runs);
    for (int r = 0; r < runs; ++r) {
        GUOMI_CUDA_CHECK(cudaEventRecord(st, stream));
        fn();
        GUOMI_CUDA_CHECK(cudaGetLastError());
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
    double mean = sum / (double)ms_list.size();
    double var = 0.0;
    for (double v : ms_list) var += (v - mean) * (v - mean);
    double denom = (ms_list.size() > 1) ? (double)(ms_list.size() - 1) : 1.0;
    double sd = std::sqrt(var / denom);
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
