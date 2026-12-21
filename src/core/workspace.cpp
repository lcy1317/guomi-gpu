#include "core/workspace_internal.h"
#include <algorithm>
#include <cstdlib>
#include <new>

namespace guomi {

static inline void host_secure_zero_bytes(void* p, size_t len) noexcept {
    if (!p || len == 0) return;
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t i = 0; i < len; ++i) vp[i] = 0u;
}

Status GpuWorkspace::Impl::ensure_dev_arena(size_t total_bytes) {
#ifdef GUOMI_ENABLE_CUDA
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (need == 0) return Status::Ok;
    if (dev_ptr && dev_cap >= need) {
        stats.reuse_hits++;
        return Status::Ok;
    }
    // Synchronize this workspace's stream before releasing old device arena so no in-flight work reads freed memory.
    if (dev_ptr) {
        (void)cudaStreamSynchronize(stream);
        (void)cudaFree(dev_ptr);
        dev_ptr = nullptr;
        dev_cap = 0;
        dev_used = 0;
    }
    size_t alloc_sz = std::max(need, size_t(4096));
    cudaError_t err = cudaMalloc(&dev_ptr, alloc_sz);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        update_device_watermark();
        last_st = cuda_err_to_status(err);
        return last_st;
    }
    dev_cap = alloc_sz;
    dev_used = 0;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#elif defined(GUOMI_ENABLE_CANN)
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (need == 0) return Status::Ok;
    if (dev_ptr && dev_cap >= need) {
        stats.reuse_hits++;
        return Status::Ok;
    }
    if (dev_ptr) {
        (void)aclrtSynchronizeStream(stream);
        (void)aclrtFree(dev_ptr);
        dev_ptr = nullptr;
        dev_cap = 0;
        dev_used = 0;
    }
    size_t alloc_sz = std::max(need, size_t(4096));
    void* raw = nullptr;
    aclError err = aclrtMalloc(&raw, alloc_sz, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        update_device_watermark();
        last_st = cann::err_to_status(err);
        return last_st;
    }
    dev_ptr = reinterpret_cast<uint8_t*>(raw);
    dev_cap = alloc_sz;
    dev_used = 0;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#else
    (void)total_bytes;
    last_st = Status::NotAvailable;
    return last_st;
#endif
}

Status GpuWorkspace::Impl::ensure_secret_arena(size_t total_bytes) {
#ifdef GUOMI_ENABLE_CUDA
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (need == 0) return Status::Ok;
    if (secret_ptr && secret_cap >= need) {
        stats.reuse_hits++;
        return Status::Ok;
    }
    if (secret_ptr) {
        (void)cudaMemsetAsync(secret_ptr, 0, secret_cap, stream);
        (void)cudaStreamSynchronize(stream);
        (void)cudaFree(secret_ptr);
        secret_ptr = nullptr;
        secret_cap = 0;
        secret_used = 0;
    }
    size_t alloc_sz = std::max(need, size_t(4096));
    cudaError_t err = cudaMalloc(&secret_ptr, alloc_sz);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        update_device_watermark();
        last_st = cuda_err_to_status(err);
        return last_st;
    }
    secret_cap = alloc_sz;
    secret_used = 0;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#elif defined(GUOMI_ENABLE_CANN)
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (need == 0) return Status::Ok;
    if (secret_ptr && secret_cap >= need) {
        stats.reuse_hits++;
        return Status::Ok;
    }
    if (secret_ptr) {
        (void)aclrtMemsetAsync(secret_ptr, secret_cap, 0, secret_cap, stream);
        (void)aclrtSynchronizeStream(stream);
        (void)aclrtFree(secret_ptr);
        secret_ptr = nullptr;
        secret_cap = 0;
        secret_used = 0;
    }
    size_t alloc_sz = std::max(need, size_t(4096));
    void* raw = nullptr;
    aclError err = aclrtMalloc(&raw, alloc_sz, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        update_device_watermark();
        last_st = cann::err_to_status(err);
        return last_st;
    }
    secret_ptr = reinterpret_cast<uint8_t*>(raw);
    secret_cap = alloc_sz;
    secret_used = 0;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#else
    (void)total_bytes;
    last_st = Status::NotAvailable;
    return last_st;
#endif
}

Status GpuWorkspace::Impl::ensure_host_arena(size_t total_bytes) {
#ifdef GUOMI_ENABLE_CUDA
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (need == 0) return Status::Ok;
    if (host_ptr && host_cap >= need) {
        stats.reuse_hits++;
        return Status::Ok;
    }
    if (host_ptr) {
        (void)cudaStreamSynchronize(stream);
        host_secure_zero_bytes(host_ptr, host_cap);
        (void)cudaFreeHost(host_ptr);
        host_ptr = nullptr;
        host_cap = 0;
        host_used = 0;
    }
    size_t alloc_sz = std::max(need, size_t(4096));
    cudaError_t err = cudaHostAlloc(&host_ptr, alloc_sz, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        update_host_watermark();
        last_st = cuda_err_to_status(err);
        return last_st;
    }
    host_cap = alloc_sz;
    host_used = 0;
    stats.alloc_count++;
    update_host_watermark();
    return Status::Ok;
#elif defined(GUOMI_ENABLE_CANN)
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (need == 0) return Status::Ok;
    if (host_ptr && host_cap >= need) {
        stats.reuse_hits++;
        return Status::Ok;
    }
    if (host_ptr) {
        (void)aclrtSynchronizeStream(stream);
        host_secure_zero_bytes(host_ptr, host_cap);
        (void)aclrtFreeHost(host_ptr);
        host_ptr = nullptr;
        host_cap = 0;
        host_used = 0;
    }
    size_t alloc_sz = std::max(need, size_t(4096));
    void* raw = nullptr;
    aclError err = aclrtMallocHost(&raw, alloc_sz);
    if (err != ACL_SUCCESS) {
        update_host_watermark();
        last_st = cann::err_to_status(err);
        return last_st;
    }
    host_ptr = reinterpret_cast<uint8_t*>(raw);
    host_cap = alloc_sz;
    host_used = 0;
    stats.alloc_count++;
    update_host_watermark();
    return Status::Ok;
#else
    (void)total_bytes;
    last_st = Status::NotAvailable;
    return last_st;
#endif
}

Status GpuWorkspace::Impl::ensure_sm9_ibs_slab(size_t total_bytes) {
#ifdef GUOMI_ENABLE_CUDA
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (sm9_ibs_dev && sm9_ibs_cap >= need) return Status::Ok;
    if (sm9_ibs_dev) {
        (void)cudaStreamSynchronize(stream);
        (void)cudaFree(sm9_ibs_dev);
        sm9_ibs_dev = nullptr;
        sm9_ibs_cap = 0;
        sm9_ibs_valid = false;
    }
    cudaError_t err = cudaMalloc(&sm9_ibs_dev, need);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        update_device_watermark();
        last_st = cuda_err_to_status(err);
        return last_st;
    }
    sm9_ibs_cap = need;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#elif defined(GUOMI_ENABLE_CANN)
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (sm9_ibs_dev && sm9_ibs_cap >= need) return Status::Ok;
    if (sm9_ibs_dev) {
        (void)aclrtSynchronizeStream(stream);
        (void)aclrtFree(sm9_ibs_dev);
        sm9_ibs_dev = nullptr;
        sm9_ibs_cap = 0;
        sm9_ibs_valid = false;
    }
    void* raw = nullptr;
    aclError err = aclrtMalloc(&raw, need, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        update_device_watermark();
        last_st = cann::err_to_status(err);
        return last_st;
    }
    sm9_ibs_dev = reinterpret_cast<uint8_t*>(raw);
    sm9_ibs_cap = need;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#else
    (void)total_bytes;
    last_st = Status::NotAvailable;
    return last_st;
#endif
}

Status GpuWorkspace::Impl::ensure_sm9_ibe_slab(size_t total_bytes) {
#ifdef GUOMI_ENABLE_CUDA
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (sm9_ibe_dev && sm9_ibe_cap >= need) return Status::Ok;
    if (sm9_ibe_dev) {
        (void)cudaStreamSynchronize(stream);
        (void)cudaFree(sm9_ibe_dev);
        sm9_ibe_dev = nullptr;
        sm9_ibe_cap = 0;
        sm9_ibe_valid = false;
    }
    cudaError_t err = cudaMalloc(&sm9_ibe_dev, need);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        update_device_watermark();
        last_st = cuda_err_to_status(err);
        return last_st;
    }
    sm9_ibe_cap = need;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#elif defined(GUOMI_ENABLE_CANN)
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (sm9_ibe_dev && sm9_ibe_cap >= need) return Status::Ok;
    if (sm9_ibe_dev) {
        (void)aclrtSynchronizeStream(stream);
        (void)aclrtFree(sm9_ibe_dev);
        sm9_ibe_dev = nullptr;
        sm9_ibe_cap = 0;
        sm9_ibe_valid = false;
    }
    void* raw = nullptr;
    aclError err = aclrtMalloc(&raw, need, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        update_device_watermark();
        last_st = cann::err_to_status(err);
        return last_st;
    }
    sm9_ibe_dev = reinterpret_cast<uint8_t*>(raw);
    sm9_ibe_cap = need;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#else
    (void)total_bytes;
    last_st = Status::NotAvailable;
    return last_st;
#endif
}

Status GpuWorkspace::Impl::ensure_sm4_gcm_slab(size_t total_bytes) {
#ifdef GUOMI_ENABLE_CUDA
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (sm4_gcm_dev && sm4_gcm_cap >= need) return Status::Ok;
    if (sm4_gcm_dev) {
        (void)cudaMemsetAsync(sm4_gcm_dev, 0, sm4_gcm_cap, stream);
        (void)cudaStreamSynchronize(stream);
        (void)cudaFree(sm4_gcm_dev);
        sm4_gcm_dev = nullptr;
        sm4_gcm_cap = 0;
        sm4_gcm_valid = false;
    }
    cudaError_t err = cudaMalloc(&sm4_gcm_dev, need);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        update_device_watermark();
        last_st = cuda_err_to_status(err);
        return last_st;
    }
    sm4_gcm_cap = need;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#elif defined(GUOMI_ENABLE_CANN)
    if (!valid) { last_st = Status::NotAvailable; return last_st; }
    size_t need = align256(total_bytes);
    if (sm4_gcm_dev && sm4_gcm_cap >= need) return Status::Ok;
    if (sm4_gcm_dev) {
        (void)aclrtMemsetAsync(sm4_gcm_dev, sm4_gcm_cap, 0, sm4_gcm_cap, stream);
        (void)aclrtSynchronizeStream(stream);
        (void)aclrtFree(sm4_gcm_dev);
        sm4_gcm_dev = nullptr;
        sm4_gcm_cap = 0;
        sm4_gcm_valid = false;
    }
    void* raw = nullptr;
    aclError err = aclrtMalloc(&raw, need, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        update_device_watermark();
        last_st = cann::err_to_status(err);
        return last_st;
    }
    sm4_gcm_dev = reinterpret_cast<uint8_t*>(raw);
    sm4_gcm_cap = need;
    stats.alloc_count++;
    update_device_watermark();
    return Status::Ok;
#else
    (void)total_bytes;
    last_st = Status::NotAvailable;
    return last_st;
#endif
}

void GpuWorkspace::Impl::scrub_secret_async() noexcept {
#ifdef GUOMI_ENABLE_CUDA
    if (valid && secret_ptr && secret_used > 0) {
        (void)cudaMemsetAsync(secret_ptr, 0, secret_used, stream);
    }
#elif defined(GUOMI_ENABLE_CANN)
    if (valid && secret_ptr && secret_used > 0) {
        (void)aclrtMemsetAsync(secret_ptr, secret_cap, 0, secret_used, stream);
    }
#endif
    secret_used = 0;
}

void GpuWorkspace::Impl::invalidate_sm9_caches() noexcept {
    sm9_ibs_valid = false;
    sm9_ibs_has_gt = false;
    sm9_ibs_has_p2 = false;
    std::memset(sm9_ibs_key, 0, sizeof(sm9_ibs_key));
    sm9_ibe_valid = false;
    sm9_ibe_has_gt = false;
    sm9_ibe_has_p1 = false;
    std::memset(sm9_ibe_key, 0, sizeof(sm9_ibe_key));
}

void GpuWorkspace::Impl::invalidate_sm4_gcm_cache() noexcept {
#ifdef GUOMI_ENABLE_CUDA
    if (valid && sm4_gcm_dev && sm4_gcm_cap > 0) {
        (void)cudaMemsetAsync(sm4_gcm_dev, 0, sm4_gcm_cap, stream);
    }
#elif defined(GUOMI_ENABLE_CANN)
    if (valid && sm4_gcm_dev && sm4_gcm_cap > 0) {
        (void)aclrtMemsetAsync(sm4_gcm_dev, sm4_gcm_cap, 0, sm4_gcm_cap, stream);
    }
#endif
    sm4_gcm_valid = false;
    host_secure_zero_bytes(sm4_gcm_key, sizeof(sm4_gcm_key));
    host_secure_zero_bytes(sm4_gcm_umask, sizeof(sm4_gcm_umask));
}

void GpuWorkspace::Impl::release_all() noexcept {
#ifdef GUOMI_ENABLE_CUDA
    if (valid) {
        if (secret_ptr && secret_cap > 0) {
            (void)cudaMemsetAsync(secret_ptr, 0, secret_cap, stream);
        }
        if (sm4_gcm_dev && sm4_gcm_cap > 0) {
            (void)cudaMemsetAsync(sm4_gcm_dev, 0, sm4_gcm_cap, stream);
        }
        (void)cudaStreamSynchronize(stream);
        if (dev_ptr)     { (void)cudaFree(dev_ptr);     dev_ptr = nullptr; }
        if (secret_ptr)  { (void)cudaFree(secret_ptr);  secret_ptr = nullptr; }
        if (sm9_ibs_dev) { (void)cudaFree(sm9_ibs_dev); sm9_ibs_dev = nullptr; }
        if (sm9_ibe_dev) { (void)cudaFree(sm9_ibe_dev); sm9_ibe_dev = nullptr; }
        if (sm4_gcm_dev) { (void)cudaFree(sm4_gcm_dev); sm4_gcm_dev = nullptr; }
        if (host_ptr) {
            host_secure_zero_bytes(host_ptr, host_cap);
            (void)cudaFreeHost(host_ptr);
            host_ptr = nullptr;
        }
    }
#elif defined(GUOMI_ENABLE_CANN)
    if (valid) {
        if (secret_ptr && secret_cap > 0) {
            (void)aclrtMemsetAsync(secret_ptr, secret_cap, 0, secret_cap, stream);
        }
        if (sm4_gcm_dev && sm4_gcm_cap > 0) {
            (void)aclrtMemsetAsync(sm4_gcm_dev, sm4_gcm_cap, 0, sm4_gcm_cap, stream);
        }
        (void)aclrtSynchronizeStream(stream);
        if (dev_ptr)     { (void)aclrtFree(dev_ptr);     dev_ptr = nullptr; }
        if (secret_ptr)  { (void)aclrtFree(secret_ptr);  secret_ptr = nullptr; }
        if (sm9_ibs_dev) { (void)aclrtFree(sm9_ibs_dev); sm9_ibs_dev = nullptr; }
        if (sm9_ibe_dev) { (void)aclrtFree(sm9_ibe_dev); sm9_ibe_dev = nullptr; }
        if (sm4_gcm_dev) { (void)aclrtFree(sm4_gcm_dev); sm4_gcm_dev = nullptr; }
        if (host_ptr) {
            host_secure_zero_bytes(host_ptr, host_cap);
            (void)aclrtFreeHost(host_ptr);
            host_ptr = nullptr;
        }
    }
#endif
    dev_cap = dev_used = 0;
    secret_cap = secret_used = 0;
    host_cap = host_used = 0;
    sm9_ibs_cap = sm9_ibe_cap = sm4_gcm_cap = 0;
    invalidate_sm9_caches();
    sm4_gcm_valid = false;
    host_secure_zero_bytes(sm4_gcm_key, sizeof(sm4_gcm_key));
    host_secure_zero_bytes(sm4_gcm_umask, sizeof(sm4_gcm_umask));
    update_device_watermark();
    update_host_watermark();
}

GpuWorkspace::GpuWorkspace(void* external_cuda_stream) {
    impl_ = new (std::nothrow) Impl();
    if (!impl_) return;
#ifdef GUOMI_ENABLE_CUDA
    int count = 0;
    cudaError_t derr = cudaGetDeviceCount(&count);
    if (derr != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        impl_->valid = false;
        impl_->last_st = Status::NotAvailable;
        return;
    }
    if (external_cuda_stream != nullptr) {
        impl_->stream = reinterpret_cast<cudaStream_t>(external_cuda_stream);
        impl_->owns_stream = false;
        impl_->valid = true;
        impl_->last_st = Status::Ok;
    } else {
        cudaError_t serr = cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking);
        if (serr != cudaSuccess) {
            (void)cudaGetLastError();
            impl_->valid = false;
            impl_->last_st = cuda_err_to_status(serr);
            return;
        }
        impl_->owns_stream = true;
        impl_->valid = true;
        impl_->last_st = Status::Ok;
    }
#elif defined(GUOMI_ENABLE_CANN)
    if (!cann::ensure_init()) {
        impl_->valid = false;
        impl_->last_st = Status::NotAvailable;
        return;
    }
    if (external_cuda_stream != nullptr) {
        impl_->stream = reinterpret_cast<aclrtStream>(external_cuda_stream);
        impl_->owns_stream = false;
        impl_->valid = true;
        impl_->last_st = Status::Ok;
    } else {
        aclError serr = aclrtCreateStream(&impl_->stream);
        if (serr != ACL_SUCCESS) {
            impl_->valid = false;
            impl_->last_st = cann::err_to_status(serr);
            return;
        }
        impl_->owns_stream = true;
        impl_->valid = true;
        impl_->last_st = Status::Ok;
    }
#else
    (void)external_cuda_stream;
    impl_->valid = false;
    impl_->last_st = Status::NotAvailable;
#endif
}

GpuWorkspace::~GpuWorkspace() {
    if (!impl_) return;
    impl_->release_all();
#ifdef GUOMI_ENABLE_CUDA
    if (impl_->valid && impl_->owns_stream && impl_->stream != nullptr) {
        (void)cudaStreamDestroy(impl_->stream);
        impl_->stream = nullptr;
    }
#elif defined(GUOMI_ENABLE_CANN)
    if (impl_->valid && impl_->owns_stream && impl_->stream != nullptr) {
        (void)aclrtDestroyStream(impl_->stream);
        impl_->stream = nullptr;
    }
#endif
    delete impl_;
    impl_ = nullptr;
}

GpuWorkspace::GpuWorkspace(GpuWorkspace&& other) noexcept : impl_(other.impl_) {
    other.impl_ = nullptr;
}

GpuWorkspace& GpuWorkspace::operator=(GpuWorkspace&& other) noexcept {
    if (this != &other) {
        this->~GpuWorkspace();
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

bool GpuWorkspace::is_valid() const noexcept {
    return impl_ && impl_->valid;
}

Status GpuWorkspace::last_status() const noexcept {
    return impl_ ? impl_->last_st : Status::OutOfMemory;
}

void* GpuWorkspace::native_stream() const noexcept {
    return (impl_ && impl_->valid) ? reinterpret_cast<void*>(impl_->stream) : nullptr;
}

bool GpuWorkspace::owns_stream() const noexcept {
    return impl_ && impl_->owns_stream;
}

Status GpuWorkspace::synchronize() {
#ifdef GUOMI_ENABLE_CUDA
    if (!impl_ || !impl_->valid) return Status::NotAvailable;
    cudaError_t err = cudaStreamSynchronize(impl_->stream);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        impl_->last_st = cuda_err_to_status(err);
        return impl_->last_st;
    }
    impl_->last_st = Status::Ok;
    return Status::Ok;
#elif defined(GUOMI_ENABLE_CANN)
    if (!impl_ || !impl_->valid) return Status::NotAvailable;
    aclError err = aclrtSynchronizeStream(impl_->stream);
    if (err != ACL_SUCCESS) {
        impl_->last_st = cann::err_to_status(err);
        return impl_->last_st;
    }
    impl_->last_st = Status::Ok;
    return Status::Ok;
#else
    return Status::NotAvailable;
#endif
}

Status GpuWorkspace::query_ready() const {
#ifdef GUOMI_ENABLE_CUDA
    if (!impl_ || !impl_->valid) return Status::NotAvailable;
    cudaError_t err = cudaStreamQuery(impl_->stream);
    if (err == cudaSuccess) return Status::Ok;
    if (err == cudaErrorNotReady) return Status::Busy;
    (void)cudaGetLastError();
    return cuda_err_to_status(err);
#elif defined(GUOMI_ENABLE_CANN)
    if (!impl_ || !impl_->valid) return Status::NotAvailable;
    aclrtStreamStatus st = ACL_STREAM_STATUS_COMPLETE;
    aclError err = aclrtStreamQuery(impl_->stream, &st);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    return (st == ACL_STREAM_STATUS_COMPLETE) ? Status::Ok : Status::Busy;
#else
    return Status::NotAvailable;
#endif
}

void GpuWorkspace::reset_buffers() {
    if (!impl_) return;
    impl_->scrub_secret_async();
    impl_->dev_used = 0;
    impl_->host_used = 0;
    impl_->invalidate_sm9_caches();
    impl_->invalidate_sm4_gcm_cache();
}

void GpuWorkspace::release() {
    if (!impl_) return;
    impl_->release_all();
}

WorkspaceStats GpuWorkspace::stats() const noexcept {
    return impl_ ? impl_->stats : WorkspaceStats{};
}

} // namespace guomi
