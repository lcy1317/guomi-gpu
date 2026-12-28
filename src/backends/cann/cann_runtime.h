#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <vector>
#include "guomi_gpu/backend.h"
#include "guomi_gpu/status.h"

#ifdef GUOMI_ENABLE_CANN
#include <acl/acl.h>
#include <acl/acl_rt.h>
#endif

namespace guomi {
namespace cann {

bool ensure_init() noexcept;
bool backend_available() noexcept;
DeviceInfo query_device() noexcept;
int aiv_core_count() noexcept;
int aic_core_count() noexcept;

#ifdef GUOMI_ENABLE_CANN

inline Status err_to_status(aclError err) noexcept {
    if (err == ACL_SUCCESS) return Status::Ok;
    if (err == ACL_ERROR_RT_MEMORY_ALLOCATION) return Status::OutOfMemory;
    return Status::CudaRuntime;
}

#define GUOMI_CANN_CHECK(call) do { \
    aclError _e = (call); \
    if (_e != ACL_SUCCESS) { \
        std::fprintf(stderr, "[guomi-gpu] CANN ACL error %d at %s:%d\n", (int)_e, __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

#define GUOMI_CANN_TRY(call) do { \
    aclError _e = (call); \
    if (_e != ACL_SUCCESS) { \
        std::fprintf(stderr, "[guomi-gpu] CANN ACL API error %d at %s:%d\n", (int)_e, __FILE__, __LINE__); \
        return false; \
    } \
} while (0)

// RAII HBM device buffer with optional secure zeroization on release.
template <typename T>
struct CannBuffer {
    T* ptr = nullptr;
    size_t bytes = 0;
    bool secret = false;

    CannBuffer() = default;
    explicit CannBuffer(bool is_secret) : secret(is_secret) {}
    CannBuffer(const CannBuffer&) = delete;
    CannBuffer& operator=(const CannBuffer&) = delete;
    CannBuffer(CannBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes), secret(o.secret) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    ~CannBuffer() { reset(); }

    aclError alloc(size_t count) {
        reset();
        if (count == 0) return ACL_SUCCESS;
        if (!ensure_init()) return ACL_ERROR_FAILURE;
        if (count > SIZE_MAX / sizeof(T)) return ACL_ERROR_RT_MEMORY_ALLOCATION;
        size_t req = count * sizeof(T);
        // Align allocation up to 64 bytes (Ascend DMA 32B block friendly)
        size_t alloc_sz = (req + 63u) & ~size_t(63u);
        void* raw = nullptr;
        aclError err = aclrtMalloc(&raw, alloc_sz, ACL_MEM_MALLOC_HUGE_FIRST);
        if (err == ACL_SUCCESS) {
            ptr = reinterpret_cast<T*>(raw);
            bytes = alloc_sz;
        } else {
            ptr = nullptr;
            bytes = 0;
        }
        return err;
    }

    void reset() {
        if (ptr) {
            if (secret && bytes > 0) {
                (void)aclrtMemset(ptr, bytes, 0, bytes);
                (void)aclrtSynchronizeDevice();
            }
            (void)aclrtFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    T* get() const { return ptr; }
    uint8_t* raw() const { return reinterpret_cast<uint8_t*>(ptr); }
    explicit operator bool() const { return ptr != nullptr; }
};

template <typename Fn>
inline BenchResult run_cann_benchmark(const char* name, size_t batch_size, double total_bytes,
                                      Fn&& fn, int warmup = 5, int runs = 20, aclrtStream stream = nullptr) {
    ensure_init();
    if (warmup < 0) warmup = 0;
    if (runs <= 0) runs = 1;
    bool created_stream = false;
    if (!stream) {
        GUOMI_CANN_CHECK(aclrtCreateStream(&stream));
        created_stream = true;
    }
    for (int w = 0; w < warmup; ++w) {
        fn(stream);
    }
    GUOMI_CANN_CHECK(aclrtSynchronizeStream(stream));

    aclrtEvent st = nullptr, ed = nullptr;
    GUOMI_CANN_CHECK(aclrtCreateEvent(&st));
    GUOMI_CANN_CHECK(aclrtCreateEvent(&ed));

    std::vector<double> ms_list;
    ms_list.reserve((size_t)runs);
    for (int r = 0; r < runs; ++r) {
        GUOMI_CANN_CHECK(aclrtRecordEvent(st, stream));
        fn(stream);
        GUOMI_CANN_CHECK(aclrtRecordEvent(ed, stream));
        GUOMI_CANN_CHECK(aclrtSynchronizeEvent(ed));
        float ms = 0.0f;
        GUOMI_CANN_CHECK(aclrtEventElapsedTime(&ms, st, ed));
        ms_list.push_back((double)ms);
    }

    (void)aclrtDestroyEvent(st);
    (void)aclrtDestroyEvent(ed);
    if (created_stream) {
        (void)aclrtDestroyStream(stream);
    }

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
    std::vector<double> sorted = ms_list;
    std::sort(sorted.begin(), sorted.end());
    size_t n = sorted.size();
    double med = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    size_t p95_idx = (size_t)std::ceil(0.95 * (double)n);
    if (p95_idx == 0) p95_idx = 1;
    if (p95_idx > n) p95_idx = n;
    double p95 = sorted[p95_idx - 1];

    BenchResult res;
    res.name = name;
    res.batch_size = batch_size;
    res.mean_ms = mean;
    res.median_ms = med;
    res.p95_ms = p95;
    res.min_ms = mn;
    res.max_ms = mx;
    res.std_ms = sd;
    res.cv_pct = cv;
    res.throughput_ops = (mean > 0.0) ? (double)batch_size / (mean * 1e-3) : 0.0;
    res.throughput_gbps = (total_bytes > 0.0 && mean > 0.0) ? (total_bytes * 8.0) / (mean * 1e6) : 0.0;
    res.raw_ms = std::move(ms_list);
    return res;
}

#endif // GUOMI_ENABLE_CANN

} // namespace cann
} // namespace guomi
