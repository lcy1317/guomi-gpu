#include "core/workspace_internal.h"
#include <algorithm>
#include <new>
#include <utility>

namespace guomi {
namespace {

void host_secure_zero_bytes(void* p, size_t len) noexcept {
    if (!p || len == 0) return;
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t i = 0; i < len; ++i) vp[i] = 0u;
}

enum class Memory { Device, Secret, Host };

#ifdef GUOMI_HAS_CUDA_RUNTIME
// MACA supplies these runtime entry points through its CUDA bridge.
Status checked(cudaError_t err) noexcept {
    if (err != cudaSuccess) (void)cudaGetLastError();
    return cuda_err_to_status(err);
}

Status sync_stream(cudaStream_t stream) noexcept {
    return checked(cudaStreamSynchronize(stream));
}

void scrub_device(uint8_t* ptr, size_t bytes, cudaStream_t stream) noexcept {
    if (ptr && bytes) (void)cudaMemsetAsync(ptr, 0, bytes, stream);
}

Status allocate(void** out, size_t bytes, Memory kind) noexcept {
    return checked(kind == Memory::Host ? cudaHostAlloc(out, bytes, cudaHostAllocDefault)
                                        : cudaMalloc(out, bytes));
}

void free_device(uint8_t* ptr) noexcept { (void)cudaFree(ptr); }
void free_host(uint8_t* ptr) noexcept { (void)cudaFreeHost(ptr); }

#elif defined(GUOMI_ENABLE_CANN)
Status sync_stream(aclrtStream stream) noexcept {
    return cann::err_to_status(aclrtSynchronizeStream(stream));
}

// On 910B2 a device copy is substantially faster than a large async
// memset. Share only immutable zeros within the original ACL context.
struct CannZeroPage {
    static constexpr size_t capacity = 8u << 20;
    aclrtContext context = nullptr;
    void* data = nullptr;

    CannZeroPage() noexcept {
        if (aclrtGetCurrentContext(&context) != ACL_SUCCESS || !context) return;
        void* p = nullptr;
        if (aclrtMalloc(&p, capacity, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return;
        if (aclrtMemset(p, capacity, 0, capacity) == ACL_SUCCESS) data = p;
        else (void)aclrtFree(p);
    }

    ~CannZeroPage() {
        aclrtContext current = nullptr;
        if (data && aclrtGetCurrentContext(&current) == ACL_SUCCESS && current == context)
            (void)aclrtFree(data);
    }
};

void scrub_device(uint8_t* ptr, size_t bytes, aclrtStream stream) noexcept {
    if (!ptr || !bytes) return;
    if (bytes >= 256u * 1024u) {
        static const CannZeroPage zeros;
        aclrtContext current = nullptr;
        if (zeros.data && aclrtGetCurrentContext(&current) == ACL_SUCCESS && current == zeros.context) {
            while (bytes > 0) {
                const auto n = std::min(bytes, CannZeroPage::capacity);
                if (aclrtMemcpyAsync(ptr, n, zeros.data, n, ACL_MEMCPY_DEVICE_TO_DEVICE, stream) != ACL_SUCCESS)
                    break;
                ptr += n;
                bytes -= n;
            }
        }
    }
    if (bytes && aclrtMemsetAsync(ptr, bytes, 0, bytes, stream) != ACL_SUCCESS) {
        (void)aclrtSynchronizeStream(stream);
        (void)aclrtMemset(ptr, bytes, 0, bytes);
    }
}

Status allocate(void** out, size_t bytes, Memory kind) noexcept {
    return cann::err_to_status(kind == Memory::Host ? aclrtMallocHost(out, bytes)
                                                    : aclrtMalloc(out, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
}

void free_device(uint8_t* ptr) noexcept { (void)aclrtFree(ptr); }
void free_host(uint8_t* ptr) noexcept { (void)aclrtFreeHost(ptr); }
#endif

// Arenas track a bump offset and reuse count. Fixed cache slabs have neither.
Status reserve_buffer(GpuWorkspace::Impl& ws, size_t total_bytes, Memory kind,
                      uint8_t*& ptr, size_t& cap, size_t* used = nullptr) {
#ifdef GUOMI_HAS_ACCELERATOR
    if (!ws.valid) return ws.last_st = Status::NotAvailable;
    if (total_bytes > SIZE_MAX - 255u) return ws.last_st = Status::Overflow;
    const size_t need = GpuWorkspace::Impl::align256(total_bytes);
    if (!need) return Status::Ok;
    if (ptr && cap >= need) {
        if (used) ++ws.stats.reuse_hits;
        return Status::Ok;
    }

    if (ptr) {
        if (kind == Memory::Secret) scrub_device(ptr, cap, ws.stream);
        const auto status = sync_stream(ws.stream);
        if (status != Status::Ok) return ws.last_st = status;
        if (kind == Memory::Host) {
            host_secure_zero_bytes(ptr, cap);
            free_host(ptr);
        } else {
            free_device(ptr);
        }
        ptr = nullptr;
        cap = 0;
        if (used) *used = 0;
    }
    const size_t bytes = used ? std::max(need, size_t(4096)) : need;
    void* raw = nullptr;
    const auto status = allocate(&raw, bytes, kind);
    if (status == Status::Ok) {
        ptr = static_cast<uint8_t*>(raw);
        cap = bytes;
        if (used) *used = 0;
        ++ws.stats.alloc_count;
    } else {
        ws.last_st = status;
    }
    if (kind == Memory::Host) ws.update_host_watermark();
    else ws.update_device_watermark();
    return status;
#else
    (void)total_bytes; (void)kind; (void)ptr; (void)cap; (void)used;
    return ws.last_st = Status::NotAvailable;
#endif
}

} // namespace

Status GpuWorkspace::Impl::ensure_dev_arena(size_t total_bytes) {
    return reserve_buffer(*this, total_bytes, Memory::Device, dev_ptr, dev_cap, &dev_used);
}

Status GpuWorkspace::Impl::ensure_secret_arena(size_t total_bytes) {
    return reserve_buffer(*this, total_bytes, Memory::Secret, secret_ptr, secret_cap, &secret_used);
}

Status GpuWorkspace::Impl::ensure_host_arena(size_t total_bytes) {
    return reserve_buffer(*this, total_bytes, Memory::Host, host_ptr, host_cap, &host_used);
}

Status GpuWorkspace::Impl::ensure_sm9_ibs_slab(size_t total_bytes) {
    if (total_bytes > sm9_ibs_cap) sm9_ibs_valid = sm9_ibs_has_gt = sm9_ibs_has_p2 = false;
    return reserve_buffer(*this, total_bytes, Memory::Device, sm9_ibs_dev, sm9_ibs_cap);
}

Status GpuWorkspace::Impl::ensure_sm9_ibe_slab(size_t total_bytes) {
    if (total_bytes > sm9_ibe_cap) sm9_ibe_valid = sm9_ibe_has_gt = sm9_ibe_has_p1 = false;
    return reserve_buffer(*this, total_bytes, Memory::Device, sm9_ibe_dev, sm9_ibe_cap);
}

Status GpuWorkspace::Impl::ensure_sm4_gcm_slab(size_t total_bytes) {
    if (total_bytes > sm4_gcm_cap) sm4_gcm_valid = false;
    return reserve_buffer(*this, total_bytes, Memory::Secret, sm4_gcm_dev, sm4_gcm_cap);
}

void GpuWorkspace::Impl::scrub_secret_async() noexcept {
#ifdef GUOMI_HAS_ACCELERATOR
    if (valid) scrub_device(secret_ptr, secret_used, stream);
#endif
    secret_used = 0;
}

void GpuWorkspace::Impl::invalidate_sm9_caches() noexcept {
    sm9_ibs_valid = sm9_ibs_has_gt = sm9_ibs_has_p2 = false;
    std::memset(sm9_ibs_key, 0, sizeof(sm9_ibs_key));
    sm9_ibe_valid = sm9_ibe_has_gt = sm9_ibe_has_p1 = false;
    std::memset(sm9_ibe_key, 0, sizeof(sm9_ibe_key));
}

void GpuWorkspace::Impl::invalidate_sm4_gcm_cache() noexcept {
#ifdef GUOMI_HAS_ACCELERATOR
    if (valid) scrub_device(sm4_gcm_dev, sm4_gcm_cap, stream);
#endif
    sm4_gcm_valid = false;
    host_secure_zero_bytes(sm4_gcm_key, sizeof(sm4_gcm_key));
    host_secure_zero_bytes(sm4_gcm_umask, sizeof(sm4_gcm_umask));
}

void GpuWorkspace::Impl::release_all() noexcept {
#ifdef GUOMI_HAS_ACCELERATOR
    if (valid) {
        scrub_device(secret_ptr, secret_cap, stream);
        scrub_device(sm4_gcm_dev, sm4_gcm_cap, stream);
        (void)sync_stream(stream);
        if (dev_ptr)     { free_device(dev_ptr);     dev_ptr = nullptr; }
        if (secret_ptr)  { free_device(secret_ptr);  secret_ptr = nullptr; }
        if (sm9_ibs_dev) { free_device(sm9_ibs_dev); sm9_ibs_dev = nullptr; }
        if (sm9_ibe_dev) { free_device(sm9_ibe_dev); sm9_ibe_dev = nullptr; }
        if (sm4_gcm_dev) { free_device(sm4_gcm_dev); sm4_gcm_dev = nullptr; }
        if (host_ptr) {
            host_secure_zero_bytes(host_ptr, host_cap);
            free_host(host_ptr);
            host_ptr = nullptr;
        }
    }
#endif
    dev_cap = dev_used = 0;
    secret_cap = secret_used = 0;
    host_cap = host_used = 0;
    sm9_ibs_cap = sm9_ibe_cap = sm4_gcm_cap = 0;
    invalidate_sm9_caches();
    invalidate_sm4_gcm_cache();
    update_device_watermark();
    update_host_watermark();
}

GpuWorkspace::GpuWorkspace(void* external_stream) {
    impl_ = new (std::nothrow) Impl();
    if (!impl_) return;
#ifdef GUOMI_HAS_CUDA_RUNTIME
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        impl_->last_st = Status::NotAvailable;
        return;
    }
#elif defined(GUOMI_ENABLE_CANN)
    if (!cann::ensure_init()) {
        impl_->last_st = Status::NotAvailable;
        return;
    }
#else
    (void)external_stream;
    impl_->last_st = Status::NotAvailable;
#endif
#ifdef GUOMI_HAS_ACCELERATOR
    if (external_stream) {
        impl_->stream = static_cast<decltype(impl_->stream)>(external_stream);
    } else {
#ifdef GUOMI_HAS_CUDA_RUNTIME
        impl_->last_st = checked(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
#else
        impl_->last_st = cann::err_to_status(aclrtCreateStream(&impl_->stream));
#endif
        if (impl_->last_st != Status::Ok) return;
        impl_->owns_stream = true;
    }
    impl_->valid = true;
#endif
}

GpuWorkspace::~GpuWorkspace() {
    if (!impl_) return;
    impl_->release_all();
#ifdef GUOMI_HAS_ACCELERATOR
    if (impl_->owns_stream && impl_->stream) {
#ifdef GUOMI_HAS_CUDA_RUNTIME
        (void)cudaStreamDestroy(impl_->stream);
#else
        (void)aclrtDestroyStream(impl_->stream);
#endif
    }
#endif
    delete impl_;
}

GpuWorkspace::GpuWorkspace(GpuWorkspace&& other) noexcept : impl_(other.impl_) {
    other.impl_ = nullptr;
}

GpuWorkspace& GpuWorkspace::operator=(GpuWorkspace&& other) noexcept {
    if (this != &other) {
        GpuWorkspace incoming(std::move(other));
        std::swap(impl_, incoming.impl_);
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
#ifdef GUOMI_HAS_ACCELERATOR
    if (!impl_ || !impl_->valid) return Status::NotAvailable;
    impl_->last_st = sync_stream(impl_->stream);
    return impl_->last_st;
#else
    return Status::NotAvailable;
#endif
}

Status GpuWorkspace::query_ready() const {
    if (!impl_ || !impl_->valid) return Status::NotAvailable;
#ifdef GUOMI_HAS_CUDA_RUNTIME
    cudaError_t err = cudaStreamQuery(impl_->stream);
    if (err == cudaErrorNotReady) return Status::Busy;
    return checked(err);
#elif defined(GUOMI_ENABLE_CANN)
    aclrtStreamStatus st = ACL_STREAM_STATUS_COMPLETE;
    aclError err = aclrtStreamQuery(impl_->stream, &st);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    return st == ACL_STREAM_STATUS_COMPLETE ? Status::Ok : Status::Busy;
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
