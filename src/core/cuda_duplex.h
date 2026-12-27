#pragma once
#include "core/cuda_host_transfer.h"

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
#include "core/cuda_host_area.h"
#include "core/cuda_transfer_team.h"
#endif

namespace guomi::cuda_detail {

// Only for disjoint, dense buffers on an owned stream. The transform must
// produce independently releasable output for every chunk. Batch GCM verifies
// each packet on device. Single-message GCM decryption cannot use this path.
template<class Transform>
static cudaError_t duplex_chunks(const uint8_t* src, uint8_t* dst, void* d_src, void* d_dst,
                                  size_t bytes, size_t unit, size_t chunk,
                                  cudaStream_t stream, Transform transform, bool& used) {
    used = false;
#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
    constexpr size_t slots = 3, slice = 512u << 10;
    static_assert(2 * slots * slice <= sizeof(HostArea::data));
    if (!unit || !chunk || bytes < chunk || bytes % unit || chunk % unit ||
        !__builtin_cpu_supports("avx2")) return cudaSuccess;

    for (const void* p : {static_cast<const void*>(src), static_cast<const void*>(dst)}) {
        cudaPointerAttributes attr{};
        const auto e = cudaPointerGetAttributes(&attr, p);
        if (e != cudaSuccess || attr.type != cudaMemoryTypeUnregistered) return e;
    }
    cuda_team::Team team;
    if (!team.claim(3)) return cudaSuccess;
    HostArea* area = HostArea::claim();
    if (!area) return cudaSuccess;
    bool registered = false;
    auto err = area->ensure_registered(registered);

    cudaStream_t upload = nullptr, output = nullptr;
    cudaEvent_t sent[slots]{}, ready[slots]{}, transformed = nullptr;
    auto make = [&](cudaEvent_t& e) {
        if (err == cudaSuccess) err = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    };
    if (err == cudaSuccess) err = cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking);
    if (err == cudaSuccess) err = cudaStreamCreateWithFlags(&output, cudaStreamNonBlocking);
    make(transformed);
    for (auto& e : sent) make(e);
    for (auto& e : ready) make(e);

    bool drained = true;
    auto merge = [&](cudaError_t e) { if (err == cudaSuccess) err = e; };
    if (err == cudaSuccess) {
        used = true;
        // The CPU may read the input only after earlier workspace operations.
        err = cudaStreamSynchronize(stream);
        auto* up = area->data;
        auto* down = up + slots * slice;
        // A compute chunk consists of one or more DMA slices. The last slice
        // of every chunk may be short when a message does not divide 512 KiB.
        const size_t per = 1 + (chunk - 1) / slice;
        const size_t total = bytes / chunk * per + (bytes % chunk + slice - 1) / slice;
        struct Span { size_t offset, size, slot; };
        auto span = [&](size_t i) {
            const size_t local = i % per * slice;
            const size_t offset = i / per * chunk + local;
            return Span{offset, std::min({slice, chunk - local, bytes - offset}), i % slots};
        };
        auto drain = [&](Span x) {
            err = cudaEventSynchronize(ready[x.slot]);
            if (err == cudaSuccess) team.divide(dst + x.offset, down + x.slot * slice, x.size, cuda_team::Team::Streaming);
        };
        // While uploading chunk k+1, download chunk k on a separate stream.
        // A wait captures the most recent record, so the event can be reused.
        for (size_t i = 0; i < total + per && err == cudaSuccess; ++i) {
            if (i < total) {
                const auto x = span(i);
                if (i >= slots) err = cudaEventSynchronize(sent[x.slot]);
                if (err != cudaSuccess) break;
                team.divide(up + x.slot * slice, src + x.offset, x.size, cuda_team::Team::Cached);
                err = cudaMemcpyAsync(static_cast<uint8_t*>(d_src) + x.offset, up + x.slot * slice,
                                      x.size, cudaMemcpyHostToDevice, upload);
                if (err == cudaSuccess) err = cudaEventRecord(sent[x.slot], upload);
            }
            if (i >= per && err == cudaSuccess) {
                const size_t j = i - per;
                const auto x = span(j);
                if (j >= slots) drain(span(j - slots));
                if (err == cudaSuccess)
                    err = cudaMemcpyAsync(down + x.slot * slice, static_cast<uint8_t*>(d_dst) + x.offset,
                                          x.size, cudaMemcpyDeviceToHost, output);
                if (err == cudaSuccess) err = cudaEventRecord(ready[x.slot], output);
            }
            if (i < total && ((i + 1) % per == 0 || i + 1 == total) && err == cudaSuccess) {
                const size_t k = i / per, start = k * chunk;
                const size_t n = std::min(bytes - start, chunk);
                err = cudaStreamWaitEvent(stream, sent[i % slots], 0);
                if (err == cudaSuccess) err = transform(start / unit, n / unit, k);
                if (err == cudaSuccess) err = cudaEventRecord(transformed, stream);
                if (err == cudaSuccess) err = cudaStreamWaitEvent(output, transformed, 0);
            }
        }
        for (size_t j = total - std::min(total, slots); j < total && err == cudaSuccess; ++j)
            drain(span(j));
        // Drain every stream before wiping the shared pages, even on failure.
        for (auto s : {upload, stream, output}) {
            const auto result = cudaStreamSynchronize(s);
            if (result != cudaSuccess) drained = false;
            merge(result);
        }
        team.divide(area->data, nullptr, sizeof area->data);
    } else if (err == cudaErrorMemoryAllocation || err == cudaErrorHostMemoryAlreadyRegistered ||
               err == cudaErrorNotSupported || err == cudaErrorInvalidValue) {
        (void)cudaGetLastError();
        err = cudaSuccess;
    }

    for (auto e : ready) if (e) merge(cudaEventDestroy(e));
    for (auto e : sent) if (e) merge(cudaEventDestroy(e));
    if (transformed) merge(cudaEventDestroy(transformed));
    if (upload) merge(cudaStreamDestroy(upload));
    if (output) merge(cudaStreamDestroy(output));
    if (registered && !area->in_executable()) merge(cudaHostUnregister(area->data));
    if (drained) area->busy.clear(std::memory_order_release);
    return err;
#else
    return cudaSuccess;
#endif
}

} // namespace guomi::cuda_detail
