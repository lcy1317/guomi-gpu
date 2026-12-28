#pragma once
#include "backend_features.h"

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <cerrno>
#ifdef GUOMI_HAS_CUDA_RUNTIME
#include <cuda_runtime.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#include <sys/random.h>
#endif
#include "guomi_gpu/backend.h"

namespace guomi {

static constexpr const char* GUOMI_VERSION_STR = "v15.0";

#ifdef GUOMI_HAS_CUDA_RUNTIME
// Fatal check macro for standalone benchmarks and test harnesses only.
#define GUOMI_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[guomi-gpu] CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// Non-fatal check macros for public library APIs: return false cleanly after RAII cleanup.
#define GUOMI_CUDA_TRY(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[guomi-gpu] CUDA API error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        return false; \
    } \
} while (0)

// RAII device buffer for public library APIs (prevents leaks on early error return; supports secret zeroization).
template<typename T>
struct CudaBuffer {
    T* ptr = nullptr;
    size_t bytes = 0;
    bool secret = false;

    CudaBuffer() = default;
    explicit CudaBuffer(bool is_secret) : secret(is_secret) {}
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;
    CudaBuffer(CudaBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes), secret(o.secret) {
        o.ptr = nullptr; o.bytes = 0;
    }
    ~CudaBuffer() { reset(); }

    cudaError_t alloc(size_t count) {
        reset();
        if (count == 0) return cudaSuccess;
        if (count > SIZE_MAX / sizeof(T)) return cudaErrorMemoryAllocation;
        size_t req = count * sizeof(T);
        cudaError_t err = cudaMalloc(&ptr, req);
        if (err == cudaSuccess) {
            bytes = req;
        } else {
            (void)cudaGetLastError(); // clear sticky error after handled allocation failure
            ptr = nullptr;
            bytes = 0;
        }
        return err;
    }

    void reset() {
        if (ptr) {
            if (secret && bytes > 0) {
                (void)cudaMemset(ptr, 0, bytes);
                (void)cudaDeviceSynchronize();
            }
            (void)cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    T* get() const { return ptr; }
    explicit operator bool() const { return ptr != nullptr; }
};
#endif // GUOMI_HAS_CUDA_RUNTIME

inline void secure_zero(void* p, size_t len) {
    if (!p || len == 0) return;
#if defined(__linux__) && defined(__GLIBC__)
    explicit_bzero(p, len);
#else
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t i = 0; i < len; ++i) vp[i] = 0u;
#endif
}

// RAII guard for stack-allocated host secret structs/arrays: guarantees wipe on EVERY exit path.
struct SecureZeroGuard {
    void* ptr = nullptr;
    size_t len = 0;
    SecureZeroGuard(void* p, size_t n) noexcept : ptr(p), len(n) {}
    SecureZeroGuard(const SecureZeroGuard&) = delete;
    SecureZeroGuard& operator=(const SecureZeroGuard&) = delete;
    ~SecureZeroGuard() { secure_zero(ptr, len); }
};

// RAII heap byte buffer for host secret scalars/nonces: wipes contents unconditionally on destruction.
struct SecureByteVector {
    std::vector<uint8_t> buf;
    SecureByteVector() = default;
    explicit SecureByteVector(size_t n) : buf(n, 0u) {}
    SecureByteVector(const SecureByteVector&) = delete;
    SecureByteVector& operator=(const SecureByteVector&) = delete;
    ~SecureByteVector() { wipe(); }
    void wipe() noexcept {
        if (!buf.empty()) secure_zero(buf.data(), buf.size());
    }
    uint8_t* data() noexcept { return buf.data(); }
    const uint8_t* data() const noexcept { return buf.data(); }
    size_t size() const noexcept { return buf.size(); }
    bool empty() const noexcept { return buf.empty(); }
};

// Unbiased OS CSPRNG reader using getrandom(2) with EINTR/short-read handling (unbuffered fallback to /dev/urandom).
inline bool fill_csprng_bytes(uint8_t* dst, size_t len) {
    if (len == 0) return true;
    if (!dst) return false;
#if defined(__linux__)
    size_t got = 0;
    while (got < len) {
        ssize_t r = ::getrandom(dst + got, len - got, 0);
        if (r > 0) {
            got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    if (got == len) return true;
    int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    while (got < len) {
        ssize_t r = ::read(fd, dst + got, len - got);
        if (r > 0) {
            got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            ::close(fd);
            return false;
        }
    }
    ::close(fd);
    return true;
#else
    FILE* fp = std::fopen("/dev/urandom", "rb");
    if (!fp) return false;
    size_t n = std::fread(dst, 1, len, fp);
    std::fclose(fp);
    return n == len;
#endif
}

struct GpuHwInfo {
    int num_sms = 36;
    int cc_major = 0;
    int cc_minor = 0;
    size_t vram_bytes = 0;
    size_t l2_bytes = 32ULL << 20;
    char name[256] = "Unknown GPU";
};

inline int active_cuda_device() {
#ifdef GUOMI_HAS_CUDA_RUNTIME
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return dev;
#else
    return 0;
#endif
}

inline GpuHwInfo query_gpu_hw_info(int dev = -1) {
    GpuHwInfo info{};
#ifdef GUOMI_HAS_CUDA_RUNTIME
    if (dev < 0) dev = active_cuda_device();
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        info.num_sms    = prop.multiProcessorCount;
        info.cc_major   = prop.major;
        info.cc_minor   = prop.minor;
        info.vram_bytes = prop.totalGlobalMem;
        info.l2_bytes   = (size_t)prop.l2CacheSize;
        snprintf(info.name, sizeof(info.name), "%s", prop.name);
    } else {
        (void)cudaGetLastError();
    }
#else
    (void)dev;
    auto best = BackendSelector::select_best();
    auto d = BackendSelector::query_device(best);
    if (d.available) {
        info.num_sms    = d.sm_count;
        info.cc_major   = d.compute_major;
        info.cc_minor   = d.compute_minor;
        info.vram_bytes = d.global_mem_bytes;
        info.l2_bytes   = (size_t)d.l2_cache_bytes;
        snprintf(info.name, sizeof(info.name), "%s", d.name.c_str());
    }
#endif
    return info;
}

#ifdef GUOMI_HAS_CUDA_RUNTIME
inline void configure_l2_persisting_window(cudaStream_t stream, void* ptr, size_t bytes) {
#ifdef GUOMI_ENABLE_MACA
    (void)stream; (void)ptr; (void)bytes;
    return;
#else
    int dev = active_cuda_device();
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { (void)cudaGetLastError(); return; }
    if (prop.persistingL2CacheMaxSize <= 0) return;
    size_t limit = std::min((size_t)prop.persistingL2CacheMaxSize, bytes);
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = std::min(bytes, (size_t)prop.accessPolicyMaxWindowSize);
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void)cudaGetLastError();
    }
#endif
}

inline void reset_l2_persisting_window(cudaStream_t stream) {
#ifdef GUOMI_ENABLE_MACA
    (void)stream;
    return;
#else
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess)
        (void)cudaGetLastError();
    if (cudaCtxResetPersistingL2Cache() != cudaSuccess)
        (void)cudaGetLastError();
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) != cudaSuccess)
        (void)cudaGetLastError();
#endif
}
#endif // GUOMI_HAS_CUDA_RUNTIME

// Compute median and nearest-rank p95 from a non-empty vector of timings (milliseconds).
inline void compute_percentiles(const std::vector<double>& samples, double& median_out, double& p95_out) {
    if (samples.empty()) { median_out = 0.0; p95_out = 0.0; return; }
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    size_t n = sorted.size();
    if (n % 2 == 1) median_out = sorted[n / 2];
    else            median_out = 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    size_t p95_idx = (size_t)std::ceil(0.95 * (double)n);
    if (p95_idx == 0) p95_idx = 1;
    if (p95_idx > n)  p95_idx = n;
    p95_out = sorted[p95_idx - 1];
}

// Optional structured JSONL benchmark output path (controlled via --json <path> or GUOMI_BENCH_JSONL env).
inline std::string& bench_jsonl_path_storage() {
    static std::string path;
    return path;
}

inline bool& bench_jsonl_error_storage() {
    static bool failed = false;
    return failed;
}

inline bool bench_jsonl_had_error() {
    return bench_jsonl_error_storage();
}

inline void reset_bench_jsonl_error() {
    bench_jsonl_error_storage() = false;
}

inline bool set_bench_jsonl_path(const std::string& path, bool truncate = true) {
    if (path.empty()) {
        bench_jsonl_path_storage().clear();
        return true;
    }
    const char* mode = truncate ? "w" : "a";
    FILE* fp = std::fopen(path.c_str(), mode);
    if (!fp) {
        int err = errno;
        std::fprintf(stderr, "ERROR: Cannot open JSONL output path '%s': %s\n", path.c_str(), std::strerror(err));
        bench_jsonl_error_storage() = true;
        return false;
    }
    if (std::fclose(fp) != 0) {
        int err = errno;
        std::fprintf(stderr, "ERROR: Failed closing JSONL output path '%s': %s\n", path.c_str(), std::strerror(err));
        bench_jsonl_error_storage() = true;
        return false;
    }
    bench_jsonl_path_storage() = path;
    return true;
}

inline std::string get_bench_jsonl_path() {
    if (!bench_jsonl_path_storage().empty()) return bench_jsonl_path_storage();
    const char* env = std::getenv("GUOMI_BENCH_JSONL");
    return (env && env[0]) ? std::string(env) : std::string();
}

// Validate GUOMI_BENCH_JSONL when --json was not supplied, failing fast on unwritable paths.
inline bool validate_bench_jsonl_env(bool truncate = false) {
    if (!bench_jsonl_path_storage().empty()) return true;
    const char* env = std::getenv("GUOMI_BENCH_JSONL");
    if (!env || !env[0]) return true;
    return set_bench_jsonl_path(std::string(env), truncate);
}

inline std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
            out += buf;
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

struct BenchLogRecord {
    std::string tier;          // "T1", "T2", "T3", "T3_N1", "cold"
    std::string family;        // "SM2", "SM3", "SM4", "SM9 Core", "SM9 Schemes", "SM9"
    std::string operation;
    std::string kernel_path;   // e.g., "w=26", "w26+J12", "GT26J", "BS32", "0-BC-32KB", "host-public-api"
    std::string verify_method = "none"; // exact check method: e.g. "cpu_ref_full", "cpu_ref_sampled", "cpu_ref_sampled+gpu_roundtrip", "gpu_verify_full+tamper"
    size_t batch_size = 0;
    size_t n_unique = 0;
    size_t n_checked = 0;            // items matched by primary verify_method (never inflated above actual checked count)
    size_t n_attempted = 0;          // items attempted by primary verify_method (explicit denominator for n_checked)
    size_t n_roundtrip_checked = 0;  // items checked by same-library roundtrip (distinct from independent CPU reference)
    size_t checked_runs = 1;         // number of timed runs whose outputs were checked (1 = final retained batch)
    size_t payload_bytes = 0;
    double table_mb = 0.0;
    double precomp_ms = 0.0;
    bool includes_h2d_d2h = false;
    bool includes_csprng = false;
    bool tamper_checked = false;
    bool verified = false;     // defaults to false; caller sets true ONLY after post-timing checks pass
    int pid = 0;
    double first_ms = -1.0;    // >= 0 when recorded (T3/cold)
    BenchResult res;
};

inline bool append_bench_jsonl(const BenchLogRecord& rec) {
    std::string path = get_bench_jsonl_path();
    if (path.empty()) return true;
    FILE* fp = std::fopen(path.c_str(), "a");
    if (!fp) {
        int err = errno;
        std::fprintf(stderr, "ERROR: Failed to open JSONL output '%s': %s\n", path.c_str(), std::strerror(err));
        bench_jsonl_error_storage() = true;
        return false;
    }
    GpuHwInfo hw = query_gpu_hw_info();
    int proc_pid = rec.pid;
#if defined(__linux__)
    if (proc_pid == 0) proc_pid = static_cast<int>(::getpid());
#endif
    bool write_ok = true;
    if (std::fprintf(fp,
            "{\"version\":\"%s\",\"pid\":%d,\"gpu\":\"%s\",\"cc\":\"%d.%d\",\"sm_count\":%d,\"vram_mib\":%.1f,"
            "\"tier\":\"%s\",\"family\":\"%s\",\"operation\":\"%s\",\"kernel_path\":\"%s\","
            "\"batch_size\":%zu,\"n_unique\":%zu,\"n_checked\":%zu,\"n_attempted\":%zu,\"n_roundtrip_checked\":%zu,\"payload_bytes\":%zu,"
            "\"table_mb\":%.2f,\"precomp_ms\":%.3f,\"includes_h2d_d2h\":%s,\"includes_csprng\":%s,"
            "\"verify_method\":\"%s\",\"tamper_checked\":%s,\"verified\":%s,"
            "\"runs\":%zu,\"checked_runs\":%zu,\"mean_ms\":%.6f,\"median_ms\":%.6f,\"p95_ms\":%.6f,"
            "\"min_ms\":%.6f,\"max_ms\":%.6f,\"cv_pct\":%.4f,\"throughput_ops\":%.3f,\"throughput_gbps\":%.4f",
            GUOMI_VERSION_STR, proc_pid,
            json_escape_str(hw.name).c_str(), hw.cc_major, hw.cc_minor, hw.num_sms,
            (double)hw.vram_bytes / 1048576.0,
            json_escape_str(rec.tier).c_str(),
            json_escape_str(rec.family).c_str(),
            json_escape_str(rec.operation).c_str(),
            json_escape_str(rec.kernel_path).c_str(),
            rec.batch_size, rec.n_unique, rec.n_checked,
            (rec.n_attempted > 0 ? rec.n_attempted : rec.n_checked),
            rec.n_roundtrip_checked, rec.payload_bytes,
            rec.table_mb, rec.precomp_ms,
            rec.includes_h2d_d2h ? "true" : "false",
            rec.includes_csprng ? "true" : "false",
            json_escape_str(rec.verify_method).c_str(),
            rec.tamper_checked ? "true" : "false",
            rec.verified ? "true" : "false",
            rec.res.raw_ms.size(), rec.checked_runs,
            rec.res.mean_ms, rec.res.median_ms, rec.res.p95_ms,
            rec.res.min_ms, rec.res.max_ms, rec.res.cv_pct,
            rec.res.throughput_ops, rec.res.throughput_gbps) < 0) {
        write_ok = false;
    }
    if (write_ok && rec.first_ms >= 0.0) {
        if (std::fprintf(fp, ",\"first_ms\":%.6f", rec.first_ms) < 0) write_ok = false;
    }
    if (write_ok && std::fprintf(fp, ",\"raw_ms\":[") < 0) write_ok = false;
    for (size_t i = 0; write_ok && i < rec.res.raw_ms.size(); ++i) {
        if (std::fprintf(fp, "%s%.6f", (i ? "," : ""), rec.res.raw_ms[i]) < 0) write_ok = false;
    }
    if (write_ok && std::fprintf(fp, "]}\n") < 0) write_ok = false;
    if (std::fflush(fp) != 0) write_ok = false;
    if (std::ferror(fp) != 0) write_ok = false;
    int err = errno;
    if (std::fclose(fp) != 0) {
        if (write_ok) err = errno;
        write_ok = false;
    }
    if (!write_ok) {
        std::fprintf(stderr, "ERROR: Failed writing JSONL record to '%s': %s\n", path.c_str(), std::strerror(err));
        bench_jsonl_error_storage() = true;
        return false;
    }
    return true;
}

#ifdef GUOMI_HAS_CUDA_RUNTIME
template<typename Fn>
inline BenchResult run_cuda_benchmark(const char* name, size_t batch_size, double total_bytes,
                                      Fn&& fn, int warmup = 5, int runs = 20, cudaStream_t stream = 0) {
    if (warmup < 0) warmup = 0;
    if (runs <= 0) runs = 1;
    for (int w = 0; w < warmup; ++w) {
        fn();
        GUOMI_CUDA_CHECK(cudaGetLastError());
    }
    GUOMI_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t st, ed;
    GUOMI_CUDA_CHECK(cudaEventCreate(&st));
    GUOMI_CUDA_CHECK(cudaEventCreate(&ed));

    std::vector<double> ms_list;
    ms_list.reserve((size_t)runs);
    for (int r = 0; r < runs; ++r) {
        GUOMI_CUDA_CHECK(cudaEventRecord(st, stream));
        fn();
        GUOMI_CUDA_CHECK(cudaGetLastError());
        GUOMI_CUDA_CHECK(cudaEventRecord(ed, stream));
        GUOMI_CUDA_CHECK(cudaEventSynchronize(ed));
        float ms = 0.0f;
        GUOMI_CUDA_CHECK(cudaEventElapsedTime(&ms, st, ed));
        ms_list.push_back((double)ms);
    }

    GUOMI_CUDA_CHECK(cudaEventDestroy(st));
    GUOMI_CUDA_CHECK(cudaEventDestroy(ed));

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
    double med = 0.0, p95 = 0.0;
    compute_percentiles(ms_list, med, p95);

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
#endif // GUOMI_HAS_CUDA_RUNTIME

} // namespace guomi
