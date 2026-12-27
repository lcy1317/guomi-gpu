#pragma once
#include "core/bench_utils.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
#include "core/cuda_host_area.h"
#include "core/cuda_transfer_team.h"

namespace guomi::cuda_detail {

class HostTransfer {
    static constexpr size_t part_bytes = 512u << 10;
    static constexpr size_t slots = 6;
    static constexpr size_t helpers = 3;
    static_assert(helpers < slots && slots * part_bytes <= sizeof(HostArea::data));

    HostArea* area = nullptr;
    cudaEvent_t ready[slots]{};
    size_t seq = 0;
    bool registered = false, wiping = false, sync_failed = false;
    bool acquired = false, upload_only = false;
    cuda_team::Team team;

    cudaError_t record(size_t slot, cudaStream_t stream) {
        const auto err = cudaEventRecord(ready[slot], stream);
        if (err != cudaSuccess && cudaStreamSynchronize(stream) != cudaSuccess)
            sync_failed = true;
        return err;
    }
public:
    HostTransfer() = default;
    HostTransfer(const HostTransfer&) = delete;
    HostTransfer& operator=(const HostTransfer&) = delete;

    // Once both SM3 streams have drained, scrub the entire area in
    // parallel with the digest download. Always join before releasing it.
    void begin_scrub() {
        if (active() && upload_only && !wiping) {
            constexpr size_t stride = (sizeof area->data / helpers) & ~size_t(63);
            for (size_t i = 0; i < helpers; ++i) {
                const size_t off = i * stride;
                team.start(i, area->data + off, nullptr,
                           i + 1 == helpers ? sizeof area->data - off : stride);
            }
            wiping = true;
        }
    }
    ~HostTransfer() {
        if (!area) return;
        team.finish_all();
        for (auto e : ready) if (e) {
            if (cudaEventSynchronize(e) != cudaSuccess) sync_failed = true;
            (void)cudaEventDestroy(e);
        }
        // A failed event may report a prior asynchronous error. If the
        // context also fails to drain, do not lend its slots to a new call.
        const bool drained = !sync_failed || cudaDeviceSynchronize() == cudaSuccess;
        if (!wiping) team.divide(area->data, nullptr, sizeof area->data);
        if (registered && !area->in_executable()) (void)cudaHostUnregister(area->data);
        if (drained) area->busy.clear(std::memory_order_release);
    }

    bool active() const { return acquired; }

    // Resource pressure, existing caller registrations and unsupported
    // platforms leave the transfer inactive. Callers keep their normal path.
    cudaError_t init(const void* src, size_t bytes, const void* dst = nullptr) {
        if (bytes < (32u << 20) || !__builtin_cpu_supports("avx2")) return cudaSuccess;
        cudaPointerAttributes attr{};
        for (auto p : {src, dst}) if (p) {
            const auto e = cudaPointerGetAttributes(&attr, p);
            if (e != cudaSuccess || attr.type != cudaMemoryTypeUnregistered) return e;
        }
        if (!team.claim(helpers)) return cudaSuccess;
        area = HostArea::claim();
        if (!area) return cudaSuccess;
        auto err = area->ensure_registered(registered);
        for (auto& e : ready)
            if (err == cudaSuccess) err = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            if (err != cudaErrorMemoryAllocation && err != cudaErrorHostMemoryAlreadyRegistered &&
                err != cudaErrorNotSupported && err != cudaErrorInvalidValue) return err;
            (void)cudaGetLastError();
            return cudaSuccess;
        }
        upload_only = dst == nullptr;
        acquired = true;
        return cudaSuccess;
    }

    // Upload a packed batch once, alternating between two device buffers.
    // A chunk holds whole messages and may end with a short DMA. Each stream
    // consumes its own buffer before the next upload to that buffer. CPU
    // workers may already be staging the next chunk in independent slots.
    template<class Launch>
    cudaError_t upload_chunks(uint8_t* dst, const uint8_t* src, size_t bytes,
                              size_t chunk, cudaStream_t other, Launch launch) {
        if (!active() || !upload_only || seq || wiping || !chunk || !bytes)
            return cudaErrorInvalidValue;
        const size_t per = 1 + (chunk - 1) / part_bytes;
        const size_t total = bytes / chunk * per + (bytes % chunk + part_bytes - 1) / part_bytes;
        struct Span { size_t index, local, size; };
        auto span = [&](size_t i) {
            const size_t index = i / per, local = i % per * part_bytes;
            return Span{index, local, std::min({part_bytes, chunk - local, bytes - index * chunk - local})};
        };
        auto start = [&](size_t i) {
            const size_t slot = i % slots;
            if (i >= slots) {
                const auto e = cudaEventSynchronize(ready[slot]);
                if (e != cudaSuccess) return e;
            }
            const auto x = span(i);
            team.start(i % helpers, area->data + slot * part_bytes,
                       src + x.index * chunk + x.local, x.size);
            return cudaSuccess;
        };
        cudaError_t err = cudaSuccess;
        for (size_t i = 0; i < std::min(total, helpers) && err == cudaSuccess; ++i)
            err = start(i);
        for (size_t i = 0; i < total && err == cudaSuccess; ++i) {
            const auto x = span(i);
            const size_t slot = i % slots;
            auto stream = (x.index & 1u) ? other : nullptr;
            team.finish(i % helpers);
            err = cudaMemcpyAsync(dst + (x.index & 1u) * chunk + x.local,
                                  area->data + slot * part_bytes, x.size, cudaMemcpyHostToDevice, stream);
            if (err == cudaSuccess) err = record(slot, stream);
            if (err == cudaSuccess && i + helpers < total) err = start(i + helpers);
            if (err == cudaSuccess && ((i + 1) % per == 0 || i + 1 == total))
                err = launch(x.index, stream);
        }
        if (err != cudaSuccess) team.finish_all();
        else seq = total;
        return err;
    }

    // While the caller submits DMA for a completed slot, other workers
    // fill independent slots. The sequence spans alternating CUDA streams.
    cudaError_t send(void* destination, const uint8_t* src, size_t bytes, cudaStream_t stream) {
        if (!active()) return cudaMemcpyAsync(destination, src, bytes, cudaMemcpyHostToDevice, stream);
        auto* dst = static_cast<uint8_t*>(destination);
        const size_t count = bytes / part_bytes + (bytes % part_bytes != 0);
        auto start = [&](size_t j) {
            const size_t slot = (seq + j) % slots, off = j * part_bytes;
            if (seq + j >= slots) {
                const auto e = cudaEventSynchronize(ready[slot]);
                if (e != cudaSuccess) return e;
            }
            team.start(j % helpers, area->data + slot * part_bytes, src + off,
                       std::min(part_bytes, bytes - off));
            return cudaSuccess;
        };
        cudaError_t err = cudaSuccess;
        for (size_t i = 0; i < std::min(count, helpers) && err == cudaSuccess; ++i)
            err = start(i);
        for (size_t j = 0; j < count && err == cudaSuccess; ++j) {
            const size_t slot = (seq + j) % slots, off = j * part_bytes;
            team.finish(j % helpers);
            err = cudaMemcpyAsync(dst + off, area->data + slot * part_bytes,
                                  std::min(part_bytes, bytes - off), cudaMemcpyHostToDevice, stream);
            if (err == cudaSuccess) err = record(slot, stream);
            if (err == cudaSuccess && j + helpers < count) err = start(j + helpers);
        }
        if (err != cudaSuccess) team.finish_all();
        else seq += count;
        return err;
    }

    // The caller has completed all uploads and transforms, including
    // authentication for GCM. Wait for each CPU reader before reusing its slot.
    cudaError_t receive(uint8_t* dst, const void* source, size_t bytes, cudaStream_t stream) {
        const auto* src = static_cast<const uint8_t*>(source);
        const size_t count = bytes / part_bytes + (bytes % part_bytes != 0);
        auto queue = [&](size_t j) {
            const size_t slot = j % slots, off = j * part_bytes;
            const auto e = cudaMemcpyAsync(area->data + slot * part_bytes, src + off,
                                           std::min(bytes - off, part_bytes), cudaMemcpyDeviceToHost, stream);
            return e == cudaSuccess ? record(slot, stream) : e;
        };
        cudaError_t err = cudaSuccess;
        for (size_t i = 0; i < std::min(count, slots) && err == cudaSuccess; ++i)
            err = queue(i);
        for (size_t i = 0; i < count && err == cudaSuccess; ++i) {
            if (i >= helpers) {
                team.finish(i % helpers);
                const size_t next = i - helpers + slots;
                if (next < count && (err = queue(next)) != cudaSuccess) break;
            }
            const size_t slot = i % slots, off = i * part_bytes;
            err = cudaEventSynchronize(ready[slot]);
            if (err == cudaSuccess)
                team.start(i % helpers, dst + off, area->data + slot * part_bytes,
                           std::min(bytes - off, part_bytes));
        }
        team.finish_all();
        return err;
    }
};

} // namespace guomi::cuda_detail
#else
namespace guomi::cuda_detail {
struct HostTransfer {
    void begin_scrub() {}
    template<class Launch>
    cudaError_t upload_chunks(uint8_t*, const uint8_t*, size_t, size_t, cudaStream_t, Launch) {
        return cudaErrorNotSupported;
    }
    bool active() const { return false; }
    cudaError_t init(const void*, size_t, const void* = nullptr) { return cudaSuccess; }
    cudaError_t send(void* dst, const uint8_t* src, size_t n, cudaStream_t stream) {
        return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream);
    }
    cudaError_t receive(uint8_t* dst, const void* src, size_t n, cudaStream_t stream) {
        return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, stream);
    }
};
} // namespace guomi::cuda_detail
#endif
