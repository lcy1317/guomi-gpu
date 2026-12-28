#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "guomi_gpu/backend.h"
#include "guomi_gpu/status.h"
#include "guomi_gpu/workspace.h"

namespace guomi {

namespace sm4 {
struct Sm4CtrState;
}

enum class OpKind : int32_t {
    Sm3Hash      = 0,
    Sm4Ctr       = 1,
    Sm4Ecb       = 2,
    Sm2Sign      = 3,
    Sm2Verify    = 4,
    Sm9IbsSign   = 5,
    Sm9IbsVerify = 6,
    Sm9IbeEncap  = 7,
    Sm9IbeDecap  = 8,
    Sm3Hmac      = 9,
    Sm4Gcm       = 10
};

const char* op_kind_name(OpKind op) noexcept;
bool parse_op_kind(const std::string& name, OpKind& out) noexcept;

struct CalibrationPoint {
    size_t batch      = 0;
    double cpu_p50_us = 0.0;
    double cpu_p95_us = 0.0; // Observed CPU nearest-rank p95 (never substituted with cpu_p50_us)
    double gpu_p50_us = 0.0;
    double gpu_p95_us = 0.0;
};

struct OpCalibration {
    OpKind op = OpKind::Sm3Hash;
    size_t crossover_batch = 0; // First batch size where GPU median <= CPU median (0 = none/unknown)
    size_t msg_bytes_ref   = 0; // Representative message/block payload size in bytes
    std::string cpu_backend;    // Execution path tag, e.g. "builtin_cpu_1t", "external_evp8"
    std::string gpu_path;       // "workspace_cuda", "workspace_maca", "workspace_cann", or a custom path
    int cpu_threads        = 1;
    std::vector<CalibrationPoint> points;
};

struct CalibrationProfile {
    int schema_version = 1;
    std::string gpu_name;
    std::string compute_cap;
    std::string host_label;
    int sm_count = 0;
    int cpu_threads = 1;
    std::vector<OpCalibration> ops;

    Status load_json(const std::string& path);
    Status save_json(const std::string& path) const;
    Status import_paired_sm3_csv(const std::string& csv_path, size_t msg_bytes = 1024);

    // When cpu_backend is non-empty, returns only an entry matching both (op, cpu_backend).
    // When cpu_backend is empty, prefers "builtin_cpu_1t" if present, else the first entry for op.
    const OpCalibration* find(OpKind op, const std::string& cpu_backend = "") const noexcept;
    void upsert(const OpCalibration& cal);
};

struct DispatchConstraints {
    double max_p95_us              = 0.0; // 0 = no explicit tail-latency cap
    double estimated_queue_wait_us = 0.0; // Caller-estimated batch formation / queue wait
    BackendType force_backend      = BackendType::Auto;
    std::string expected_cpu_backend;     // Optional CPU path filter (auto-set to "builtin_cpu_1t" by built-in executors)
};

struct DispatchDecision {
    BackendType backend     = BackendType::Cpu;
    bool meets_budget       = true;
    double estimated_p50_us = 0.0;
    double estimated_p95_us = 0.0;
    size_t threshold_batch  = 0;
    std::string reason;
};

// Per-machine calibrated CPU/GPU dynamic dispatcher.
// Separates execution-path provenance ("builtin_cpu_1t" vs external baselines such as "external_evp8"),
// evaluates tail-latency budgets strictly against recorded P95 latencies, and executes SM3/SM4 directly
// on the chosen backend (reusing GpuWorkspace when routed to an accelerator).
class DynamicDispatcher {
public:
    DynamicDispatcher();
    explicit DynamicDispatcher(const CalibrationProfile& profile);

    Status load_profile(const std::string& json_path);
    Status save_profile(const std::string& json_path) const;
    Status import_paired_sm3_csv(const std::string& csv_path, size_t msg_bytes = 1024);

    void set_profile(const CalibrationProfile& profile);
    const CalibrationProfile& profile() const noexcept { return profile_; }

    // Select CPU or the configured accelerator for a given workload and optional P95 latency budget.
    DispatchDecision select(OpKind op, size_t batch_size, size_t total_payload_bytes = 0,
                            const DispatchConstraints& constraints = {}) const;

    // Return the largest calibrated batch size whose (gpu_p95_us + queue_wait_us) <= max_p95_us
    // and where GPU median <= CPU median (0 if none satisfies the budget).
    size_t recommend_max_batch(OpKind op, double max_p95_us, double queue_wait_us = 0.0,
                               const std::string& cpu_backend = "") const;

    // Record paired P50/P95 for builtin_cpu_1t and the configured accelerator workspace.
    Status calibrate_sm3(GpuWorkspace& ws, size_t msg_bytes = 1024, int reps = 5,
                         OpCalibration* out = nullptr);
    Status calibrate_sm3_hmac(GpuWorkspace& ws, size_t msg_bytes = 1024, int reps = 5,
                              OpCalibration* out = nullptr);
    Status calibrate_sm4(GpuWorkspace& ws, OpKind mode = OpKind::Sm4Ctr, int reps = 5,
                         OpCalibration* out = nullptr);

    // Built-in dynamic execution helpers (automatically constrain CPU calibration matching to "builtin_cpu_1t").
    Status sm3_hash_batch(GpuWorkspace* ws,
                          const uint8_t* msgs, const size_t* offsets, const size_t* lengths,
                          uint8_t* digests32_out, size_t n_msgs,
                          const DispatchConstraints& constraints = {},
                          DispatchDecision* decision_out = nullptr) const;

    Status sm3_hmac_batch(GpuWorkspace* ws,
                          const uint8_t* key, size_t key_len,
                          const uint8_t* msgs, const size_t* offsets, const size_t* lengths,
                          uint8_t* macs32_out, size_t n_msgs,
                          const DispatchConstraints& constraints = {},
                          DispatchDecision* decision_out = nullptr) const;

    Status sm4_ctr_crypt(GpuWorkspace* ws,
                         sm4::Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                         size_t len_bytes, bool allow_ctr32_wrap = false,
                         const DispatchConstraints& constraints = {},
                         DispatchDecision* decision_out = nullptr) const;

    Status sm4_ecb_crypt(GpuWorkspace* ws,
                         const uint8_t key[16], const uint8_t* in, uint8_t* out,
                         size_t len_bytes, bool decrypt = false,
                         const DispatchConstraints& constraints = {},
                         DispatchDecision* decision_out = nullptr) const;

    Status sm4_gcm_encrypt(GpuWorkspace* ws,
                           const uint8_t key[16], const uint8_t* iv, size_t iv_len,
                           const uint8_t* aad, size_t aad_len,
                           const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                           uint8_t* tag_out, size_t tag_len = 16,
                           const DispatchConstraints& constraints = {},
                           DispatchDecision* decision_out = nullptr) const;

    Status sm4_gcm_decrypt(GpuWorkspace* ws,
                           const uint8_t key[16], const uint8_t* iv, size_t iv_len,
                           const uint8_t* aad, size_t aad_len,
                           const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                           const uint8_t* tag, size_t tag_len = 16,
                           const DispatchConstraints& constraints = {},
                           DispatchDecision* decision_out = nullptr) const;

    // Generic callback router for operations where the caller supplies a custom CPU fallback
    // (e.g., 8-thread OpenSSL EVP SM3, OpenSSL SM2, or GmSSL SM9).
    template <typename CpuFn, typename GpuFn>
    Status dispatch_custom(OpKind op, size_t batch_size, size_t total_payload_bytes,
                           const DispatchConstraints& constraints,
                           CpuFn&& cpu_fn, GpuFn&& gpu_fn,
                           DispatchDecision* decision_out = nullptr) const {
        DispatchDecision dec = select(op, batch_size, total_payload_bytes, constraints);
        if (decision_out) *decision_out = dec;
        if (BackendSelector::is_gpu_backend(dec.backend)) {
            return gpu_fn();
        }
        return cpu_fn();
    }

private:
    static const char* workspace_path() noexcept;
    CalibrationProfile profile_;
};

} // namespace guomi
