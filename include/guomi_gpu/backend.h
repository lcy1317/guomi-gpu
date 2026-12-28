#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace guomi {

enum class BackendType : int {
    Auto   = 0,
    Cuda   = 1,
    OpenCL = 2,  // [Planned]
    Kuda   = 3,  // Separate compatibility build
    Cpu    = 4,  // Host reference helpers (SM3, SM4 block/CTR init, SM2 ZA/DER)
    Cann   = 5,  // Huawei Ascend CANN
    Maca   = 6   // MetaX MACA
};

enum class AlgorithmType : int {
    Sm2 = 0,  // GB/T 32918.2-2016 / GM/T 0003-2012 (Elliptic Curve Digital Signature)
    Sm3 = 1,  // GB/T 32905-2016 / GM/T 0004-2012 (Cryptographic Hash Algorithm)
    Sm4 = 2,  // GB/T 32907-2016 / GB/T 17964-2021 (Block Cipher & CTR/ECB Modes)
    Sm9 = 3   // GB/T 38635.2-2020 / GM/T 0044-2016 (Identity-Based Cryptographic Algorithms)
};

struct AlgorithmDescriptor {
    AlgorithmType type = AlgorithmType::Sm2;
    const char* id = "";
    const char* standard = "";
    const char* description = "";
    int default_bench_runs = 10;
};

struct DeviceInfo {
    BackendType backend = BackendType::Cpu;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    int sm_count = 0;
    int max_threads_per_sm = 0;
    int l2_cache_bytes = 0;
    int persisting_l2_max_bytes = 0;
    size_t global_mem_bytes = 0;
    bool available = false;
};

struct BenchResult {
    std::string name;
    size_t batch_size = 0;
    double mean_ms = 0.0;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double std_ms = 0.0;
    double cv_pct = 0.0;
    double throughput_ops = 0.0;   // ops/s
    double throughput_gbps = 0.0;  // Gbps (for symmetric / hash)
    std::vector<double> raw_ms;    // Per-run elapsed milliseconds
};

class BackendSelector {
public:
    static BackendType parse_env_or_default(BackendType requested = BackendType::Auto);
    static BackendType select_best(BackendType requested = BackendType::Auto, size_t batch_size = 0);
    // The build's accelerator ID, independent of device availability. CPU-only
    // builds keep the legacy CUDA ID and report it as unavailable.
    static BackendType primary_gpu_backend() noexcept;
    static bool is_gpu_backend(BackendType type) noexcept;
    static bool is_available(BackendType type);
    static DeviceInfo query_device(BackendType type);
    static const char* backend_name(BackendType type);
    static std::vector<DeviceInfo> enumerate_all();
};

class AlgorithmRegistry {
public:
    using VerifyHookFn = bool (*)(bool verbose);
    using BenchHookFn  = void (*)(int runs);

    static const std::vector<AlgorithmDescriptor>& all();
    static const AlgorithmDescriptor& describe(AlgorithmType algo);
    static bool parse_name(const std::string& name, AlgorithmType& out);
    static bool verify(AlgorithmType algo, bool verbose = true);
    static void benchmark(AlgorithmType algo, int runs = 0);

    // Optional hook registration used by benchmark/compliance driver modules so runtime-only
    // algorithm components (OpenSMX::sm2/sm3/sm4/sm9) never pull benchmark symbols.
    static void register_hooks(AlgorithmType algo, VerifyHookFn verify_fn, BenchHookFn bench_fn);
};

} // namespace guomi
