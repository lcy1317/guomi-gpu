#pragma once
#include "core/bench_utils.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
#include <atomic>
#include <condition_variable>
#include <immintrin.h>
#include <link.h>
#include <mutex>
#include <optional>
#include <new>
#include <system_error>
#include <thread>

namespace guomi::cuda_detail {

__attribute__((target("avx2")))
inline void stream_copy(uint8_t* dst, const uint8_t* src, size_t n) {
    // Stream complete cache lines only, even for unaligned caller views.
    const size_t head = std::min(n, (size_t(0) - reinterpret_cast<uintptr_t>(dst)) & 63u);
    if (head) std::memcpy(dst, src, head);
    size_t off = head;
    for (; n - off >= 256; off += 256) {
        __m256i v[8];
        for (int j = 0; j < 8; ++j)
            v[j] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + j * 32));
        for (int j = 0; j < 8; ++j)
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + j * 32), v[j]);
    }
    if (off < n) std::memcpy(dst + off, src + off, n - off);
    _mm_sfence();
}

// One helper per call, shared by all of its upload streams. The helper
// touches only ordinary CPU addresses and never needs a CUDA context.
class UploadWorker {
    enum State { Idle, Copy, Stop };
    std::atomic<State> state{Idle};
    std::mutex gate;
    std::condition_variable changed;
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t bytes = 0;
    std::thread worker;

    State wait(State old) {
        for (int i = 0; i < 2048; ++i) {
            const State now = state.load(std::memory_order_acquire);
            if (now != old) return now;
            _mm_pause();
        }
        std::unique_lock<std::mutex> lock(gate);
        changed.wait(lock, [&] { return state.load(std::memory_order_acquire) != old; });
        return state.load(std::memory_order_acquire);
    }
    void publish(State next) {
        // Publish under the predicate mutex to avoid a lost wakeup.
        { std::lock_guard<std::mutex> lock(gate); state.store(next, std::memory_order_release); }
        changed.notify_one();
    }
public:
    UploadWorker() : worker([this] {
        while (wait(Idle) == Copy) {
            if (src) stream_copy(dst, src, bytes);
            else secure_zero(dst, bytes);
            publish(Idle);
        }
    }) {}
    ~UploadWorker() { publish(Stop); worker.join(); }

    void start(uint8_t* d, const uint8_t* s, size_t n) {
        dst = d;
        src = s;
        bytes = n;
        publish(Copy);
    }
    void finish() { (void)wait(Copy); }

    void copy(uint8_t* d, const uint8_t* s, size_t n) {
        const size_t half = (n / 2) & ~size_t(63);
        start(d + half, s + half, n - half);
        stream_copy(d, s, half);
        finish();
    }
};

// CPU ownership keeps the addresses valid across CUDA device resets.
// Only executable-backed pages may stay registered between calls. For
// dlopen modules deregister while the calling context is still live.
struct HostArea {
    alignas(4096) uint8_t data[3u << 20];
    std::atomic_flag busy = ATOMIC_FLAG_INIT;

    static HostArea* claim() {
        static HostArea pool[2];
        for (auto& area : pool)
            if (!area.busy.test_and_set(std::memory_order_acquire)) return &area;
        return nullptr;
    }
    bool in_executable() const {
        static const bool main_image = dl_iterate_phdr([](dl_phdr_info* image, size_t, void* p) {
            if (image->dlpi_name && *image->dlpi_name) return 0;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            for (unsigned i = 0; i < image->dlpi_phnum; ++i) {
                const auto& ph = image->dlpi_phdr[i];
                const uintptr_t base = image->dlpi_addr + ph.p_vaddr;
                if (ph.p_type == PT_LOAD && addr >= base && addr - base < ph.p_memsz) return 1;
            }
            return 0;
        }, const_cast<HostArea*>(this)) == 1;
        return main_image;
    }
};

class HostTransfer {
    static constexpr size_t up_bytes = 1u << 20, up_slots = 3;
    static constexpr size_t down_bytes = 512u << 10, down_slots = 3;
    static constexpr size_t part_bytes = 512u << 10, part_slots = 4;
    static_assert(part_slots * part_bytes <= sizeof(HostArea::data));
    HostArea* area = nullptr;
    cudaEvent_t ready[part_slots]{};
    bool upload_only = false;
    size_t seq = 0;
    bool registered = false, wiping = false, sync_failed = false;
    std::optional<UploadWorker> worker;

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

    // After synchronizing all streams, overlap the scrub with SM3 digest
    // download. The destructor joins the worker even on copy failure.
    void begin_scrub() {
        if (active() && upload_only && !wiping) {
            worker->start(area->data, nullptr, sizeof area->data);
            wiping = true;
        }
    }
    ~HostTransfer() {
        if (!area) return;
        if (wiping) worker->finish();
        worker.reset();
        for (auto e : ready) if (e) {
            if (cudaEventSynchronize(e) != cudaSuccess) sync_failed = true;
            (void)cudaEventDestroy(e);
        }
        // A failed event may report a prior asynchronous error. If the
        // context also fails to drain, do not lend its slots to a new call.
        const bool drained = !sync_failed || cudaDeviceSynchronize() == cudaSuccess;
        if (!wiping) secure_zero(area->data, sizeof area->data);
        if (registered && !area->in_executable()) (void)cudaHostUnregister(area->data);
        if (drained) area->busy.clear(std::memory_order_release);
    }

    bool active() const { return worker.has_value(); }

    // Resource pressure, existing caller registrations and unsupported
    // platforms leave the transfer inactive. Callers keep their normal path.
    cudaError_t init(const void* src, size_t bytes, const void* dst = nullptr) {
        if (bytes < (32u << 20) || !__builtin_cpu_supports("avx2")) return cudaSuccess;
        cudaPointerAttributes attr{};
        for (auto p : {src, dst}) if (p) {
            const auto e = cudaPointerGetAttributes(&attr, p);
            if (e != cudaSuccess || attr.type != cudaMemoryTypeUnregistered) return e;
        }
        area = HostArea::claim();
        if (!area) return cudaSuccess;
        // Query anew on every lease. A reset can remove the registration,
        // and a different runtime context must recognize the same host span.
        auto err = cudaPointerGetAttributes(&attr, area->data);
        if (err != cudaSuccess) return err;
        if (attr.type == cudaMemoryTypeUnregistered) {
            err = cudaHostRegister(area->data, sizeof area->data, cudaHostRegisterPortable);
            registered = err == cudaSuccess;
        } else if (attr.type != cudaMemoryTypeHost || attr.hostPointer != area->data) {
            return cudaSuccess;
        }
        upload_only = dst == nullptr;
        const size_t events = upload_only ? part_slots : std::max(up_slots, down_slots);
        for (size_t i = 0; i < events && err == cudaSuccess; ++i)
            err = cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            if (err != cudaErrorMemoryAllocation && err != cudaErrorHostMemoryAlreadyRegistered &&
                err != cudaErrorNotSupported && err != cudaErrorInvalidValue) return err;
            (void)cudaGetLastError();
            return cudaSuccess;
        }
        try { worker.emplace(); }
        catch (const std::system_error&) {}
        catch (const std::bad_alloc&) {}
        return cudaSuccess;
    }

    // SM3 has no digest download through this ring. Each CPU fills one
    // complete 512 KiB slot, so DMA of the first may start before the
    // second is ready. The slot counter spans alternating CUDA streams.
    cudaError_t send_pairwise(uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t stream) {
        auto submit = [&](size_t slot, size_t pos, size_t n) {
            auto e = cudaMemcpyAsync(dst + pos, area->data + slot * part_bytes, n,
                                     cudaMemcpyHostToDevice, stream);
            return e == cudaSuccess ? record(slot, stream) : e;
        };
        for (size_t off = 0; off < bytes; ) {
            const size_t s0 = seq % part_slots, s1 = (seq + 1) % part_slots;
            const size_t n0 = std::min(bytes - off, part_bytes);
            const size_t n1 = std::min(bytes - off - n0, part_bytes);
            if (seq >= part_slots) {
                const auto e = cudaEventSynchronize(ready[s0]);
                if (e != cudaSuccess) return e;
            }
            if (n1 && seq + 1 >= part_slots) {
                const auto e = cudaEventSynchronize(ready[s1]);
                if (e != cudaSuccess) return e;
            }
            if (n1) worker->start(area->data + s1 * part_bytes, src + off + n0, n1);
            stream_copy(area->data + s0 * part_bytes, src + off, n0);
            auto e = submit(s0, off, n0);
            if (n1) {
                // Drain the helper even after a failed enqueue.
                worker->finish();
                if (e == cudaSuccess) e = submit(s1, off + n0, n1);
            }
            if (e != cudaSuccess) return e;
            off += n0 + n1;
            seq += n1 ? 2 : 1;
        }
        return cudaSuccess;
    }

    // The caller owns stream ordering. Each event guards a single host
    // slot, including when consecutive sends alternate between streams.
    cudaError_t send(void* destination, const uint8_t* src, size_t bytes, cudaStream_t stream) {
        if (!active()) return cudaMemcpyAsync(destination, src, bytes, cudaMemcpyHostToDevice, stream);
        auto* dst = static_cast<uint8_t*>(destination);
        if (upload_only) return send_pairwise(dst, src, bytes, stream);
        for (size_t off = 0; off < bytes; ++seq) {
            const size_t slot = seq % up_slots;
            const size_t n = std::min(bytes - off, up_bytes);
            uint8_t* p = area->data + slot * up_bytes;
            if (seq >= up_slots) {
                const auto e = cudaEventSynchronize(ready[slot]);
                if (e != cudaSuccess) return e;
            }
            worker->copy(p, src + off, n);
            auto e = cudaMemcpyAsync(dst + off, p, n, cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = record(slot, stream);
            if (e != cudaSuccess) return e;
            off += n;
        }
        return cudaSuccess;
    }

    // Only after all uploads and kernels have completed, and after
    // authentication for GCM. Drain each slot before reusing its storage.
    cudaError_t receive(uint8_t* dst, const void* source, size_t bytes, cudaStream_t stream) {
        const auto* src = static_cast<const uint8_t*>(source);
        size_t next = 0;
        for (size_t off = 0; off < bytes; ) {
            while (next < bytes && next - off < down_slots * down_bytes) {
                const size_t slot = (next / down_bytes) % down_slots;
                const size_t n = std::min(bytes - next, down_bytes);
                auto e = cudaMemcpyAsync(area->data + slot * down_bytes, src + next,
                                         n, cudaMemcpyDeviceToHost, stream);
                if (e == cudaSuccess) e = record(slot, stream);
                if (e != cudaSuccess) return e;
                next += n;
            }
            const size_t slot = (off / down_bytes) % down_slots;
            const auto e = cudaEventSynchronize(ready[slot]);
            if (e != cudaSuccess) return e;
            const size_t n = std::min(bytes - off, down_bytes);
            stream_copy(dst + off, area->data + slot * down_bytes, n);
            off += n;
        }
        return cudaSuccess;
    }
};

} // namespace guomi::cuda_detail
#else
namespace guomi::cuda_detail {
struct HostTransfer {
    void begin_scrub() {}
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
