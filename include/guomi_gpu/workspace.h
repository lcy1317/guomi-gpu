#pragma once
#include <cstddef>
#include <cstdint>
#include "guomi_gpu/status.h"

namespace guomi {

struct WorkspaceStats {
    size_t peak_device_bytes    = 0;
    size_t current_device_bytes = 0;
    size_t peak_host_bytes      = 0;
    size_t current_host_bytes   = 0;
    size_t alloc_count          = 0;
    size_t reuse_hits           = 0;
    size_t sm9_mpk_cache_hits   = 0;
    size_t sm9_mpk_cache_misses = 0;
};

// Reusable per-stream GPU execution workspace (non-copyable, movable, PIMPL-isolated).
//
// Design properties:
//   - Compiles cleanly in pure C++17 translation units without <cuda_runtime.h>.
//   - Owns a dedicated non-blocking CUDA stream by default (or wraps a caller-supplied
//     cudaStream_t without taking ownership).
//   - Pools grow-only device and pinned-host staging buffers across calls to avoid
//     repeated cudaMalloc/cudaFree overhead and global cudaDeviceSynchronize() stalls.
//   - Caches SM9 master-public-key precomputed device tables (P_pub_s / P_pub_e) across
//     repeated IBS verification or IBE encapsulation batches under the same master key.
//   - Thread safety: independent threads may execute concurrently on distinct GpuWorkspace
//     instances; a single GpuWorkspace instance must not be shared concurrently without locking.
//   - Failure recovery: after any failed call, the workspace remains valid and reusable.
class GpuWorkspace {
public:
    struct Impl;

    explicit GpuWorkspace(void* external_cuda_stream = nullptr);
    ~GpuWorkspace();

    GpuWorkspace(const GpuWorkspace&) = delete;
    GpuWorkspace& operator=(const GpuWorkspace&) = delete;
    GpuWorkspace(GpuWorkspace&& other) noexcept;
    GpuWorkspace& operator=(GpuWorkspace&& other) noexcept;

    bool is_valid() const noexcept;
    Status last_status() const noexcept;

    // Underlying cudaStream_t cast as void* (nullptr in CPU-only builds or invalid workspace).
    void* native_stream() const noexcept;
    bool owns_stream() const noexcept;

    // Synchronize ONLY this workspace's stream (never calls global cudaDeviceSynchronize()).
    Status synchronize();

    // Non-blocking completion poll: Status::Ok when idle/complete, Status::Busy if work is pending.
    Status query_ready() const;

    // Clear cached SM9 master-key tables and best-effort wipe secret device arenas without freeing pools.
    void reset_buffers();

    // Synchronize stream, best-effort wipe secret arenas, and free all pooled device/host buffers.
    void release();

    WorkspaceStats stats() const noexcept;

    // Internal accessor used by OpenSMX CUDA backend translation units.
    Impl* impl() noexcept { return impl_; }
    const Impl* impl() const noexcept { return impl_; }

private:
    Impl* impl_ = nullptr;
};

} // namespace guomi
