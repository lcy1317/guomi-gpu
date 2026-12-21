#include "guomi_gpu/dispatcher.h"
#include "guomi_gpu/sm4.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace guomi {

namespace {

void sm4_med_p95(std::vector<double> v, double& med, double& p95) {
    if (v.empty()) { med = 0.0; p95 = 0.0; return; }
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    med = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    size_t idx = (size_t)std::ceil(0.95 * (double)n);
    if (idx == 0) idx = 1;
    if (idx > n) idx = n;
    p95 = v[idx - 1];
}

} // namespace

Status DynamicDispatcher::calibrate_sm4(GpuWorkspace& ws, OpKind mode, int reps,
                                        OpCalibration* out) {
    if (mode != OpKind::Sm4Ctr && mode != OpKind::Sm4Ecb && mode != OpKind::Sm4Gcm) return Status::InvalidArg;
    const auto accel = BackendSelector::select_best();
    const auto device = (accel == BackendType::Cpu) ? DeviceInfo{} : BackendSelector::query_device(accel);
    if (!device.available) return Status::NotAvailable;
    if (!profile_.ops.empty() && profile_.gpu_name != device.name) return Status::InvalidArg;
    if (reps < 3) reps = 3;

    // Batch sizes measured in 16-byte SM4 blocks (256 B up to 4 MiB)
    const size_t block_counts[] = {16, 64, 256, 1024, 4096, 16384, 65536, 262144};
    const size_t max_bytes = 262144u * 16u;
    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t iv[16]  = {0x00,0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88,0x99,0xaa,0xbb,0xcc,0xdd,0xee,0x00};

    std::vector<uint8_t> pt(max_bytes), ct_cpu(max_bytes), ct_gpu(max_bytes);
    for (size_t i = 0; i < max_bytes; ++i) pt[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);

    // Warm up workspace at max_bytes so steady-state timing has zero per-call cudaMalloc noise
    uint8_t tag_cpu[16] = {0}, tag_gpu[16] = {0};
    if (mode == OpKind::Sm4Ctr) {
        sm4::Sm4CtrState wst{};
        sm4::sm4_ctr_init(wst, key, iv, sm4::CtrMode::CTR128);
        Status s = sm4::ctr_crypt(ws, wst, pt.data(), ct_gpu.data(), max_bytes);
        if (s != Status::Ok) return s;
    } else if (mode == OpKind::Sm4Ecb) {
        Status s = sm4::ecb_crypt(ws, key, pt.data(), ct_gpu.data(), max_bytes, false);
        if (s != Status::Ok) return s;
    } else {
        Status s = sm4::gcm_encrypt(ws, key, iv, 12u, nullptr, 0u, pt.data(), ct_gpu.data(), max_bytes, tag_gpu, 16u);
        if (s != Status::Ok) return s;
    }

    OpCalibration cal{};
    cal.op = mode;
    cal.msg_bytes_ref = 16;
    cal.crossover_batch = 0;
    cal.cpu_backend = "builtin_cpu_1t";
    cal.gpu_path = (accel == BackendType::Cann) ? "workspace_cann" : "workspace_cuda";
    cal.cpu_threads = 1;

    bool verified_once = false;
    for (size_t nb : block_counts) {
        const size_t bytes = nb * 16u;
        auto run_cpu = [&]() -> Status {
            if (mode == OpKind::Sm4Ctr) {
                sm4::Sm4CtrState st{};
                sm4::sm4_ctr_init(st, key, iv, sm4::CtrMode::CTR128);
                return sm4::sm4_ctr_crypt_cpu(st, pt.data(), ct_cpu.data(), bytes);
            }
            if (mode == OpKind::Sm4Ecb) {
                return sm4::sm4_ecb_crypt_cpu(key, pt.data(), ct_cpu.data(), bytes, false);
            }
            return sm4::sm4_gcm_encrypt_cpu(key, iv, 12u, nullptr, 0u, pt.data(), ct_cpu.data(), bytes, tag_cpu, 16u);
        };
        auto run_gpu = [&]() -> Status {
            if (mode == OpKind::Sm4Ctr) {
                sm4::Sm4CtrState st{};
                sm4::sm4_ctr_init(st, key, iv, sm4::CtrMode::CTR128);
                return sm4::ctr_crypt(ws, st, pt.data(), ct_gpu.data(), bytes);
            }
            if (mode == OpKind::Sm4Ecb) {
                return sm4::ecb_crypt(ws, key, pt.data(), ct_gpu.data(), bytes, false);
            }
            return sm4::gcm_encrypt(ws, key, iv, 12u, nullptr, 0u, pt.data(), ct_gpu.data(), bytes, tag_gpu, 16u);
        };

        Status cs = run_cpu();
        if (cs != Status::Ok) return cs;
        Status gs = run_gpu();
        if (gs != Status::Ok) return gs;
        if (!verified_once) {
            if (std::memcmp(ct_cpu.data(), ct_gpu.data(), bytes) != 0) return Status::VerifyFailed;
            if (mode == OpKind::Sm4Gcm && std::memcmp(tag_cpu, tag_gpu, 16u) != 0) return Status::VerifyFailed;
            verified_once = true;
        }

        std::vector<double> cpu_us, gpu_us;
        cpu_us.reserve((size_t)reps);
        gpu_us.reserve((size_t)reps);
        for (int r = 0; r < reps; ++r) {
            if ((r & 1) == 0) {
                auto t0 = std::chrono::steady_clock::now();
                cs = run_cpu();
                auto t1 = std::chrono::steady_clock::now();
                gs = run_gpu();
                auto t2 = std::chrono::steady_clock::now();
                if (cs != Status::Ok) return cs;
                if (gs != Status::Ok) return gs;
                cpu_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                gpu_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            } else {
                auto t0 = std::chrono::steady_clock::now();
                gs = run_gpu();
                auto t1 = std::chrono::steady_clock::now();
                cs = run_cpu();
                auto t2 = std::chrono::steady_clock::now();
                if (gs != Status::Ok) return gs;
                if (cs != Status::Ok) return cs;
                gpu_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                cpu_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            }
        }
        CalibrationPoint pt_rec{};
        pt_rec.batch = nb;
        sm4_med_p95(cpu_us, pt_rec.cpu_p50_us, pt_rec.cpu_p95_us);
        sm4_med_p95(gpu_us, pt_rec.gpu_p50_us, pt_rec.gpu_p95_us);
        cal.points.push_back(pt_rec);
    }

    profile_.upsert(cal);
    if (out) {
        const OpCalibration* stored = profile_.find(mode, "builtin_cpu_1t");
        if (stored) *out = *stored;
    }
    return Status::Ok;
}

Status DynamicDispatcher::sm4_ctr_crypt(GpuWorkspace* ws,
                                        sm4::Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                                        size_t len_bytes, bool allow_ctr32_wrap,
                                        const DispatchConstraints& constraints,
                                        DispatchDecision* decision_out) const {
    DispatchConstraints eff = constraints;
    eff.expected_cpu_backend = "builtin_cpu_1t";
    if (len_bytes == 0) {
        if (decision_out) *decision_out = select(OpKind::Sm4Ctr, 0, 0, eff);
        return Status::Ok;
    }
    if (!in || !out) return Status::InvalidArg;
    size_t n_blocks = (len_bytes + 15u) / 16u;
    DispatchDecision dec = select(OpKind::Sm4Ctr, n_blocks, len_bytes, eff);
    if (decision_out) *decision_out = dec;

    if (dec.backend == BackendType::Cuda || dec.backend == BackendType::Cann) {
        if (ws) return sm4::ctr_crypt(*ws, st, in, out, len_bytes, allow_ctr32_wrap);
        GpuWorkspace tmp;
        return sm4::ctr_crypt(tmp, st, in, out, len_bytes, allow_ctr32_wrap);
    }
    return sm4::sm4_ctr_crypt_cpu(st, in, out, len_bytes, allow_ctr32_wrap);
}

Status DynamicDispatcher::sm4_ecb_crypt(GpuWorkspace* ws,
                                        const uint8_t key[16], const uint8_t* in, uint8_t* out,
                                        size_t len_bytes, bool decrypt,
                                        const DispatchConstraints& constraints,
                                        DispatchDecision* decision_out) const {
    DispatchConstraints eff = constraints;
    eff.expected_cpu_backend = "builtin_cpu_1t";
    if (len_bytes == 0) {
        if (decision_out) *decision_out = select(OpKind::Sm4Ecb, 0, 0, eff);
        return Status::Ok;
    }
    if (!key || !in || !out || (len_bytes % 16u) != 0) return Status::InvalidArg;
    size_t n_blocks = len_bytes / 16u;
    DispatchDecision dec = select(OpKind::Sm4Ecb, n_blocks, len_bytes, eff);
    if (decision_out) *decision_out = dec;

    if (dec.backend == BackendType::Cuda || dec.backend == BackendType::Cann) {
        if (ws) return sm4::ecb_crypt(*ws, key, in, out, len_bytes, decrypt);
        GpuWorkspace tmp;
        return sm4::ecb_crypt(tmp, key, in, out, len_bytes, decrypt);
    }
    return sm4::sm4_ecb_crypt_cpu(key, in, out, len_bytes, decrypt);
}

Status DynamicDispatcher::sm4_gcm_encrypt(GpuWorkspace* ws,
                                          const uint8_t key[16], const uint8_t* iv, size_t iv_len,
                                          const uint8_t* aad, size_t aad_len,
                                          const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                                          uint8_t* tag_out, size_t tag_len,
                                          const DispatchConstraints& constraints,
                                          DispatchDecision* decision_out) const {
    DispatchConstraints eff = constraints;
    eff.expected_cpu_backend = "builtin_cpu_1t";
    size_t n_blocks = (len_bytes + 15u) / 16u + (aad_len + 15u) / 16u;
    DispatchDecision dec = select(OpKind::Sm4Gcm, n_blocks, len_bytes + aad_len, eff);
    if (decision_out) *decision_out = dec;

    if (dec.backend == BackendType::Cuda || dec.backend == BackendType::Cann) {
        if (ws) return sm4::gcm_encrypt(*ws, key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len);
        GpuWorkspace tmp;
        return sm4::gcm_encrypt(tmp, key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len);
    }
    return sm4::sm4_gcm_encrypt_cpu(key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len);
}

Status DynamicDispatcher::sm4_gcm_decrypt(GpuWorkspace* ws,
                                          const uint8_t key[16], const uint8_t* iv, size_t iv_len,
                                          const uint8_t* aad, size_t aad_len,
                                          const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                                          const uint8_t* tag, size_t tag_len,
                                          const DispatchConstraints& constraints,
                                          DispatchDecision* decision_out) const {
    DispatchConstraints eff = constraints;
    eff.expected_cpu_backend = "builtin_cpu_1t";
    size_t n_blocks = (len_bytes + 15u) / 16u + (aad_len + 15u) / 16u;
    DispatchDecision dec = select(OpKind::Sm4Gcm, n_blocks, len_bytes + aad_len, eff);
    if (decision_out) *decision_out = dec;

    if (dec.backend == BackendType::Cuda || dec.backend == BackendType::Cann) {
        if (ws) return sm4::gcm_decrypt(*ws, key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes, tag, tag_len);
        GpuWorkspace tmp;
        return sm4::gcm_decrypt(tmp, key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes, tag, tag_len);
    }
    return sm4::sm4_gcm_decrypt_cpu(key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes, tag, tag_len);
}

} // namespace guomi
