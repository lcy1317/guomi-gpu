#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "guomi_gpu/workspace.h"
#include "core/backend_features.h"

#ifdef GUOMI_HAS_CUDA_RUNTIME
#include <cuda_runtime.h>
#elif defined(GUOMI_ENABLE_CANN)
#include "backends/cann/cann_runtime.h"
#endif

namespace guomi {

struct GpuWorkspace::Impl {
#ifdef GUOMI_HAS_CUDA_RUNTIME
    cudaStream_t stream = nullptr;
#elif defined(GUOMI_ENABLE_CANN)
    aclrtStream stream = nullptr;
#else
    void* stream = nullptr;
#endif
    bool owns_stream = false;
    bool valid       = false;
    Status last_st   = Status::Ok;

    // Grow-only reusable 256-byte aligned arenas
    uint8_t* dev_ptr        = nullptr;
    size_t   dev_cap        = 0;
    size_t   dev_used       = 0;

    uint8_t* secret_ptr     = nullptr;
    size_t   secret_cap     = 0;
    size_t   secret_used    = 0;

    uint8_t* host_ptr       = nullptr;
    size_t   host_cap       = 0;
    size_t   host_used      = 0;

    // Persistent SM9 master-public-key table caches (stored as raw device slabs so core has zero SM9 coupling)
    uint8_t  sm9_ibs_key[129] = {};
    uint8_t* sm9_ibs_dev      = nullptr;
    size_t   sm9_ibs_cap      = 0;
    bool     sm9_ibs_valid    = false;
#ifdef GUOMI_ENABLE_CANN
    // Only short-lived standalone wrappers restore validated public tables.
    bool reuse_public_tables  = false;
#endif
    // CANN may populate independent parts of a master-key slab on demand.
    bool     sm9_ibs_has_gt   = false;
    bool     sm9_ibs_has_p2   = false;

    uint8_t  sm9_ibe_key[65]  = {};
    uint8_t* sm9_ibe_dev      = nullptr;
    size_t   sm9_ibe_cap      = 0;
    bool     sm9_ibe_valid    = false;
    bool     sm9_ibe_has_gt   = false;
    bool     sm9_ibe_has_p1   = false;

    // Persistent SM4-GCM per-key GHASH power & byte-table cache (~76 KiB; zero SM4 coupling)
    uint8_t  sm4_gcm_key[16]        = {};
    uint32_t sm4_gcm_umask[32][32]  = {};
    uint8_t* sm4_gcm_dev            = nullptr;
    size_t   sm4_gcm_cap            = 0;
    bool     sm4_gcm_valid          = false;

    WorkspaceStats stats{};

    static inline size_t align256(size_t n) noexcept {
        return (n + 255u) & ~size_t(255u);
    }

    void update_device_watermark() noexcept {
        size_t cur = dev_cap + secret_cap + sm9_ibs_cap + sm9_ibe_cap + sm4_gcm_cap;
        stats.current_device_bytes = cur;
        if (cur > stats.peak_device_bytes) stats.peak_device_bytes = cur;
    }

    void update_host_watermark() noexcept {
        stats.current_host_bytes = host_cap;
        if (host_cap > stats.peak_host_bytes) stats.peak_host_bytes = host_cap;
    }

    Status ensure_dev_arena(size_t total_bytes);
    Status ensure_secret_arena(size_t total_bytes);
    Status ensure_host_arena(size_t total_bytes);
    Status ensure_sm9_ibs_slab(size_t total_bytes);
    Status ensure_sm9_ibe_slab(size_t total_bytes);
    Status ensure_sm4_gcm_slab(size_t total_bytes);

    void begin_dev_frame() noexcept    { dev_used = 0; }
    void begin_secret_frame() noexcept { secret_used = 0; }
    void begin_host_frame() noexcept   { host_used = 0; }

    template <typename T>
    T* bump_dev(size_t count) noexcept {
        if (count == 0 || count > (dev_cap - dev_used) / sizeof(T)) return nullptr;
        size_t bytes = align256(count * sizeof(T));
        T* p = reinterpret_cast<T*>(dev_ptr + dev_used);
        dev_used += bytes;
        return p;
    }

    template <typename T>
    T* bump_secret(size_t count) noexcept {
        if (count == 0 || count > (secret_cap - secret_used) / sizeof(T)) return nullptr;
        size_t bytes = align256(count * sizeof(T));
        T* p = reinterpret_cast<T*>(secret_ptr + secret_used);
        secret_used += bytes;
        return p;
    }

    template <typename T>
    T* bump_host(size_t count) noexcept {
        if (count == 0 || count > (host_cap - host_used) / sizeof(T)) return nullptr;
        size_t bytes = align256(count * sizeof(T));
        T* p = reinterpret_cast<T*>(host_ptr + host_used);
        host_used += bytes;
        return p;
    }

    void scrub_secret_async() noexcept;
    void invalidate_sm9_caches() noexcept;
    void invalidate_sm4_gcm_cache() noexcept;
    void release_all() noexcept;
};

#ifdef GUOMI_HAS_CUDA_RUNTIME
inline Status cuda_err_to_status(cudaError_t err) noexcept {
    if (err == cudaSuccess) return Status::Ok;
    if (err == cudaErrorMemoryAllocation) return Status::OutOfMemory;
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) return Status::NotAvailable;
    return Status::CudaRuntime;
}
#endif

} // namespace guomi
