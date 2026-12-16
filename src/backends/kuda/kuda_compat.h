#pragma once
/*
 * kuda_compat.h - Pure C++ host-side CUDA-Runtime-to-KUDA Driver API adapter.
 *
 * Included ONLY when compiling host orchestration files under GUOMI_KUDA_HOST_ONLY
 * (compiled by plain g++ with ZERO <cuda_runtime.h> and ZERO libcudart dependency).
 * Maps memory, stream, event, device-query, and error APIs 1-to-1 onto EwokOS libkuda
 * (kuda.h: kuMemAlloc, kuMemcpyHtoD/DtoH/DtoD, kuMemsetD8, kuEvent*, kuStream*, ...).
 */
#include <kuda.h>
#include "backends/kuda/kuda_runtime.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef __CUDACC__
struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
    operator ::guomi::kuda_rt::Dim3() const { return ::guomi::kuda_rt::Dim3(x, y, z); }
};

struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(4) uchar4 { uint8_t x, y, z, w; };
struct alignas(16) ulonglong2 { unsigned long long x, y; };

inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}
inline uint2 make_uint2(uint32_t x, uint32_t y) {
    return uint2{x, y};
}
#endif

using cudaError_t  = CUresult;
using cudaStream_t = CUstream;
using cudaEvent_t  = CUevent;

static constexpr cudaError_t cudaSuccess                 = KUDA_SUCCESS;
static constexpr cudaError_t cudaErrorMemoryAllocation   = KUDA_ERROR_OUT_OF_MEMORY;
static constexpr cudaError_t cudaErrorInvalidValue       = KUDA_ERROR_INVALID_VALUE;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost     = 0,
    cudaMemcpyHostToDevice   = 1,
    cudaMemcpyDeviceToHost   = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault        = 4
};

enum cudaLimit {
    cudaLimitPersistingL2CacheSize = 0x06
};

enum cudaAccessProperty {
    cudaAccessPropertyNormal     = 0,
    cudaAccessPropertyStreaming  = 1,
    cudaAccessPropertyPersisting = 2
};

enum cudaStreamAttrID {
    cudaStreamAttributeAccessPolicyWindow = 1
};

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    cudaFuncAttributePreferredSharedMemoryCarveout = KU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
};

struct cudaAccessPolicyWindow {
    void* base_ptr;
    size_t num_bytes;
    float hitRatio;
    cudaAccessProperty hitProp;
    cudaAccessProperty missProp;
};

union cudaStreamAttrValue {
    cudaAccessPolicyWindow accessPolicyWindow;
};

struct cudaDeviceProp {
    char   name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int    regsPerBlock;
    int    warpSize;
    int    maxThreadsPerBlock;
    int    maxThreadsDim[3];
    int    maxGridSize[3];
    int    clockRate;
    size_t totalConstMem;
    int    major;
    int    minor;
    int    multiProcessorCount;
    int    l2CacheSize;
    int    persistingL2CacheMaxSize;
    int    accessPolicyMaxWindowSize;
    int    maxThreadsPerMultiProcessor;
    size_t sharedMemPerMultiprocessor;
    int    memoryBusWidth;
    int    memoryClockRate;
};

inline const char* cudaGetErrorString(cudaError_t e) {
    return ::guomi::kuda_rt::error_string(e);
}

inline cudaError_t cudaGetLastError() {
    return ::guomi::kuda_rt::last_error();
}

inline cudaError_t cudaGetDeviceCount(int* count) {
    if (!::guomi::kuda_rt::ensure_init()) {
        if (count) *count = 0;
        return KUDA_ERROR_NO_DEVICE;
    }
    return kuDeviceGetCount(count);
}

inline cudaError_t cudaGetDevice(int* dev) {
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    if (dev) *dev = (int)::guomi::kuda_rt::device();
    return KUDA_SUCCESS;
}

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev_idx) {
    if (!prop) return KUDA_ERROR_INVALID_VALUE;
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    std::memset(prop, 0, sizeof(*prop));
    CUdevice dev = 0;
    CUresult r = kuDeviceGet(&dev, dev_idx);
    if (r != KUDA_SUCCESS) return r;
    (void)kuDeviceGetName(prop->name, (int)sizeof(prop->name), dev);
    (void)kuDeviceTotalMem(&prop->totalGlobalMem, dev);
    (void)kuDeviceComputeCapability(&prop->major, &prop->minor, dev);
    int v = 0;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == KUDA_SUCCESS) prop->multiProcessorCount = v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev) == KUDA_SUCCESS) prop->l2CacheSize = v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev) == KUDA_SUCCESS) prop->maxThreadsPerMultiProcessor = v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev) == KUDA_SUCCESS) prop->maxThreadsPerBlock = v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev) == KUDA_SUCCESS) prop->sharedMemPerBlock = (size_t)v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev) == KUDA_SUCCESS) prop->sharedMemPerMultiprocessor = (size_t)v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_WARP_SIZE, dev) == KUDA_SUCCESS) prop->warpSize = v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev) == KUDA_SUCCESS) prop->clockRate = v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev) == KUDA_SUCCESS) prop->memoryClockRate = v;
    if (kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev) == KUDA_SUCCESS) prop->memoryBusWidth = v;
    prop->persistingL2CacheMaxSize = 0;
    prop->accessPolicyMaxWindowSize = 0;
    return KUDA_SUCCESS;
}

template<typename T>
inline cudaError_t cudaMalloc(T** ptr, size_t bytes) {
    if (!ptr) return KUDA_ERROR_INVALID_VALUE;
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    if (bytes == 0) { *ptr = nullptr; return KUDA_SUCCESS; }
    CUdeviceptr dptr = 0;
    CUresult r = kuMemAlloc(&dptr, bytes);
    if (r == KUDA_SUCCESS) *ptr = reinterpret_cast<T*>(static_cast<uintptr_t>(dptr));
    else *ptr = nullptr;
    return r;
}

inline cudaError_t cudaFree(void* ptr) {
    if (!ptr) return KUDA_SUCCESS;
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    return kuMemFree(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)));
}

inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    return kuMemGetInfo(free_b, total_b);
}

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    if (count == 0) return KUDA_SUCCESS;
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    switch (kind) {
        case cudaMemcpyHostToDevice:
            return kuMemcpyHtoD(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dst)), src, count);
        case cudaMemcpyDeviceToHost:
            return kuMemcpyDtoH(dst, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(src)), count);
        case cudaMemcpyDeviceToDevice:
            return kuMemcpyDtoD(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dst)),
                                static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(src)), count);
        case cudaMemcpyHostToHost:
            std::memcpy(dst, src, count);
            return KUDA_SUCCESS;
        default:
            return KUDA_ERROR_INVALID_VALUE;
    }
}

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = nullptr) {
    (void)stream;
    return cudaMemcpy(dst, src, count, kind);
}

inline cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
    if (count == 0) return KUDA_SUCCESS;
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    return kuMemsetD8(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(devPtr)),
                      static_cast<unsigned char>(value & 0xFF), count);
}

inline cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = nullptr) {
    (void)stream;
    return cudaMemset(devPtr, value, count);
}

inline cudaError_t cudaDeviceSynchronize() {
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    return kuCtxSynchronize();
}

inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    return kuStreamCreate(s, KU_STREAM_DEFAULT);
}

inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (!s) return KUDA_SUCCESS;
    return kuStreamDestroy(s);
}

inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    return kuStreamSynchronize(s);
}

inline cudaError_t cudaEventCreate(cudaEvent_t* ev) {
    if (!::guomi::kuda_rt::ensure_init()) return KUDA_ERROR_NO_DEVICE;
    return kuEventCreate(ev, KU_EVENT_DEFAULT);
}

inline cudaError_t cudaEventDestroy(cudaEvent_t ev) {
    if (!ev) return KUDA_SUCCESS;
    return kuEventDestroy(ev);
}

inline cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t s = nullptr) {
    return kuEventRecord(ev, s);
}

inline cudaError_t cudaEventSynchronize(cudaEvent_t ev) {
    return kuEventSynchronize(ev);
}

inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t st, cudaEvent_t ed) {
    return kuEventElapsedTime(ms, st, ed);
}

inline cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return KUDA_SUCCESS; }
inline cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*) { return KUDA_SUCCESS; }
inline cudaError_t cudaCtxResetPersistingL2Cache() { return KUDA_SUCCESS; }
inline cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return KUDA_SUCCESS; }
