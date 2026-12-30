// Private host services for the Linux NVIDIA KUDA backend. The driver
// supplies the pinned memory and asynchronous operations absent in libkuda.
// Keep every entry point private to the OpenSMX adapter, so a caller's
// own CUDA runtime cannot accidentally resolve to one of these functions.
#include "host.h"
#include <cuda.h>
#include <cstring>

namespace opensmx_kuda {

static thread_local cudaError_t last_error = cudaSuccess;

cudaError_t record(cudaError_t error) {
    // A busy stream is a normal result of GpuWorkspace::query_ready().
    // Polling must not poison the error check after the next kernel launch.
    if (error != cudaSuccess && error != cudaErrorNotReady) last_error = error;
    return error;
}

} // namespace opensmx_kuda

namespace {
using opensmx_kuda::record;

// Driver and runtime error numbers match for the calls below.
cudaError_t result(CUresult rc) {
    return record(static_cast<cudaError_t>(rc));
}

template<class Function, class... Args>
cudaError_t call(Function fn, Args... args) {
    const opensmx_kuda::ScopedContext context;
    if (context.status != cudaSuccess) return record(context.status);
    return result(fn(args...));
}

// SM2 caches a context ID lookup and invokes it outside the driver wrapper.
// Keep the scratch allocation keyed to the actual KUDA context.
CUresult CUDAAPI context_id(CUcontext ctx, unsigned long long* id) {
    const opensmx_kuda::ScopedContext context;
    if (context.status != cudaSuccess) return static_cast<CUresult>(context.status);
    return cuCtxGetId(ctx, id);
}

CUdeviceptr device_ptr(const void* p) {
    return reinterpret_cast<CUdeviceptr>(p);
}

cudaError_t copy(void* dst, const void* src, size_t size, cudaMemcpyKind kind,
                 bool async, cudaStream_t stream) {
    if (!size) return cudaSuccess;
    if (!dst || !src) return record(cudaErrorInvalidValue);
    switch (kind) {
    case cudaMemcpyHostToDevice:
        return async ? call(cuMemcpyHtoDAsync, device_ptr(dst), src, size, stream)
                     : call(cuMemcpyHtoD, device_ptr(dst), src, size);
    case cudaMemcpyDeviceToHost:
        return async ? call(cuMemcpyDtoHAsync, dst, device_ptr(src), size, stream)
                     : call(cuMemcpyDtoH, dst, device_ptr(src), size);
    case cudaMemcpyDeviceToDevice:
        return async ? call(cuMemcpyDtoDAsync, device_ptr(dst), device_ptr(src), size, stream)
                     : call(cuMemcpyDtoD, device_ptr(dst), device_ptr(src), size);
    case cudaMemcpyDefault:
        return async ? call(cuMemcpyAsync, device_ptr(dst), device_ptr(src), size, stream)
                     : call(cuMemcpy, device_ptr(dst), device_ptr(src), size);
    case cudaMemcpyHostToHost:
        if (async) {
            const auto err = call(cuStreamSynchronize, stream);
            if (err != cudaSuccess) return err;
        }
        std::memcpy(dst, src, size);
        return cudaSuccess;
    default:
        return record(cudaErrorInvalidMemcpyDirection);
    }
}
} // namespace

extern "C" {

cudaError_t osmx_cudaGetLastError() {
    const auto saved = opensmx_kuda::last_error;
    opensmx_kuda::last_error = cudaSuccess;
    return saved;
}

const char* osmx_cudaGetErrorString(cudaError_t error) {
    const char* message = nullptr;
    if (cuGetErrorString(static_cast<CUresult>(error), &message) == CUDA_SUCCESS && message)
        return message;
    return "Unknown KUDA host error";
}

cudaError_t osmx_cudaGetDeviceCount(int* count) {
    if (!count) return record(cudaErrorInvalidValue);
    *count = 0;
    return call(cuDeviceGetCount, count);
}

cudaError_t osmx_cudaGetDevice(int* device) {
    return call(cuCtxGetDevice, device);
}

cudaError_t osmx_cudaSetDevice(int device) {
    // KUDA selects one device per process. A worker may attach to that
    // device, but cannot change it while other threads own live workspaces.
    CUdevice selected = -1;
    const auto err = call(cuCtxGetDevice, &selected);
    if (err != cudaSuccess) return err;
    return selected == device ? cudaSuccess : record(cudaErrorInvalidDevice);
}

cudaError_t osmx_cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
    return call(cuDeviceGetAttribute, value, static_cast<CUdevice_attribute>(attr), device);
}

cudaError_t osmx_cudaGetDeviceProperties(cudaDeviceProp* p, int device) {
    if (!p) return record(cudaErrorInvalidValue);
    *p = {};
    const auto err = call(cuDeviceGetName, p->name, sizeof p->name, device);
    if (err != cudaSuccess) return err;
    CUresult rc = cuDeviceTotalMem(&p->totalGlobalMem, device);
    // Populate the fields used by the v15 selector, dispatch and benchmarks.
    auto get = [&](int& field, CUdevice_attribute attr) {
        if (rc == CUDA_SUCCESS) rc = cuDeviceGetAttribute(&field, attr, device);
    };
    get(p->major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    get(p->minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    get(p->multiProcessorCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    get(p->maxThreadsPerMultiProcessor, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
    get(p->l2CacheSize, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
    get(p->persistingL2CacheMaxSize, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE);
    get(p->accessPolicyMaxWindowSize, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE);
    return result(rc);
}

cudaError_t osmx_cudaGetDriverEntryPointByVersion(const char* symbol, void** ptr,
        unsigned version, unsigned long long flags, cudaDriverEntryPointQueryResult* status) {
    CUdriverProcAddressQueryResult query{};
    const auto err = call(cuGetProcAddress, symbol, ptr, version, flags, &query);
    if (err == cudaSuccess && *ptr && !std::strcmp(symbol, "cuCtxGetId"))
        *ptr = reinterpret_cast<void*>(&context_id);
    if (err == cudaSuccess && status) *status = static_cast<cudaDriverEntryPointQueryResult>(query);
    return err;
}

cudaError_t osmx_cudaDeviceSetLimit(cudaLimit limit, size_t value) {
    return call(cuCtxSetLimit, static_cast<CUlimit>(limit), value);
}

cudaError_t osmx_cudaCtxResetPersistingL2Cache() {
    return call(cuCtxResetPersistingL2Cache);
}

cudaError_t osmx_cudaDeviceSynchronize() {
    return call(cuCtxSynchronize);
}

cudaError_t osmx_cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    return call(cuMemGetInfo, free_bytes, total_bytes);
}

cudaError_t osmx_cudaMalloc(void** out, size_t size) {
    if (!out) return record(cudaErrorInvalidValue);
    CUdeviceptr ptr = 0;
    const auto err = call(cuMemAlloc, &ptr, size);
    *out = err == cudaSuccess ? reinterpret_cast<void*>(ptr) : nullptr;
    return err;
}

cudaError_t osmx_cudaFree(void* ptr) {
    return ptr ? call(cuMemFree, device_ptr(ptr)) : cudaSuccess;
}

cudaError_t osmx_cudaHostAlloc(void** out, size_t size, unsigned flags) {
    return call(cuMemHostAlloc, out, size, flags);
}

cudaError_t osmx_cudaFreeHost(void* ptr) {
    return ptr ? call(cuMemFreeHost, ptr) : cudaSuccess;
}

cudaError_t osmx_cudaHostRegister(void* ptr, size_t size, unsigned flags) {
    return call(cuMemHostRegister, ptr, size, flags);
}

cudaError_t osmx_cudaHostUnregister(void* ptr) {
    return call(cuMemHostUnregister, ptr);
}

cudaError_t osmx_cudaPointerGetAttributes(cudaPointerAttributes* out, const void* ptr) {
    if (!out || !ptr) return record(cudaErrorInvalidValue);
    *out = {};
    // The plural driver query returns zero attributes for ordinary pageable
    // pointers. The staging code must distinguish those from registered ones.
    unsigned type = 0, managed = 0;
    CUdeviceptr gpu = 0;
    CUpointer_attribute attrs[] = {
        CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_IS_MANAGED,
        CU_POINTER_ATTRIBUTE_DEVICE_POINTER, CU_POINTER_ATTRIBUTE_HOST_POINTER,
        CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL
    };
    void* fields[] = {&type, &managed, &gpu, &out->hostPointer, &out->device};
    const auto err = call(cuPointerGetAttributes, sizeof attrs / sizeof *attrs,
                          attrs, fields, device_ptr(ptr));
    if (err != cudaSuccess) return err;
    out->type = managed ? cudaMemoryTypeManaged : static_cast<cudaMemoryType>(type);
    out->devicePointer = reinterpret_cast<void*>(gpu);
    if (out->type == cudaMemoryTypeUnregistered) out->hostPointer = const_cast<void*>(ptr);
    return cudaSuccess;
}

cudaError_t osmx_cudaMemcpy(void* dst, const void* src, size_t size, cudaMemcpyKind kind) {
    return copy(dst, src, size, kind, false, nullptr);
}

cudaError_t osmx_cudaMemcpyAsync(void* dst, const void* src, size_t size, cudaMemcpyKind kind,
                                 cudaStream_t stream) {
    return copy(dst, src, size, kind, true, stream);
}

cudaError_t osmx_cudaMemset(void* ptr, int value, size_t size) {
    return size ? call(cuMemsetD8, device_ptr(ptr), static_cast<unsigned char>(value), size)
                : cudaSuccess;
}

cudaError_t osmx_cudaMemsetAsync(void* ptr, int value, size_t size, cudaStream_t stream) {
    return size ? call(cuMemsetD8Async, device_ptr(ptr), static_cast<unsigned char>(value), size, stream)
                : cudaSuccess;
}

cudaError_t osmx_cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned flags) {
    return call(cuStreamCreate, stream, flags);
}

cudaError_t osmx_cudaStreamDestroy(cudaStream_t stream) {
    return call(cuStreamDestroy, stream);
}

cudaError_t osmx_cudaStreamGetFlags(cudaStream_t stream, unsigned* flags) {
    return call(cuStreamGetFlags, stream, flags);
}

cudaError_t osmx_cudaStreamQuery(cudaStream_t stream) {
    return call(cuStreamQuery, stream);
}

cudaError_t osmx_cudaStreamSynchronize(cudaStream_t stream) {
    return call(cuStreamSynchronize, stream);
}

cudaError_t osmx_cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags) {
    return call(cuStreamWaitEvent, stream, event, flags);
}

cudaError_t osmx_cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* status) {
    if (!status) return record(cudaErrorInvalidValue);
    CUstreamCaptureStatus capture{};
    const auto err = call(cuStreamIsCapturing, stream, &capture);
    if (err == cudaSuccess) *status = static_cast<cudaStreamCaptureStatus>(capture);
    return err;
}

cudaError_t osmx_cudaStreamSetAttribute(cudaStream_t stream, cudaStreamAttrID id,
                                        const cudaStreamAttrValue* attr) {
    if (!attr) return record(cudaErrorInvalidValue);
    if (id != cudaStreamAttributeAccessPolicyWindow) return record(cudaErrorNotSupported);
    const auto& in = attr->accessPolicyWindow;
    CUstreamAttrValue value{};
    auto& window = value.accessPolicyWindow;
    window.base_ptr = in.base_ptr;
    window.num_bytes = in.num_bytes;
    window.hitRatio = in.hitRatio;
    window.hitProp = static_cast<CUaccessProperty>(in.hitProp);
    window.missProp = static_cast<CUaccessProperty>(in.missProp);
    return call(cuStreamSetAttribute, stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &value);
}

cudaError_t osmx_cudaEventCreate(cudaEvent_t* event) {
    return call(cuEventCreate, event, CU_EVENT_DEFAULT);
}

cudaError_t osmx_cudaEventCreateWithFlags(cudaEvent_t* event, unsigned flags) {
    return call(cuEventCreate, event, flags);
}

cudaError_t osmx_cudaEventDestroy(cudaEvent_t event) {
    return call(cuEventDestroy, event);
}

cudaError_t osmx_cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    return call(cuEventRecord, event, stream);
}

cudaError_t osmx_cudaEventSynchronize(cudaEvent_t event) {
    return call(cuEventSynchronize, event);
}

cudaError_t osmx_cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    return call(cuEventElapsedTime, ms, start, end);
}

} // extern "C"
