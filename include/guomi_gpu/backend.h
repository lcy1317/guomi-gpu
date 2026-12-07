#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace guomi {

enum class BackendType : int {
    Auto   = 0,
    Cuda   = 1,
    OpenCL = 2,  // [待完成]
    Kuda   = 3,  // [待完成]
    Cpu    = 4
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
    double min_ms = 0.0;
    double max_ms = 0.0;
    double std_ms = 0.0;
    double cv_pct = 0.0;
    double throughput_ops = 0.0;   // ops/s
    double throughput_gbps = 0.0;  // Gbps (for symmetric / hash)
};

class BackendSelector {
public:
    static BackendType parse_env_or_default(BackendType requested = BackendType::Auto);
    static BackendType select_best(BackendType requested = BackendType::Auto, size_t batch_size = 0);
    static bool is_available(BackendType type);
    static DeviceInfo query_device(BackendType type);
    static const char* backend_name(BackendType type);
    static std::vector<DeviceInfo> enumerate_all();
};

} // namespace guomi
