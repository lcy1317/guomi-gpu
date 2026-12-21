#include "guomi_gpu/dispatcher.h"
#include "guomi_gpu/sm3.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace guomi {

namespace {

void sm3_med_p95(std::vector<double> v, double& med, double& p95) {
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

Status DynamicDispatcher::calibrate_sm3(GpuWorkspace& ws, size_t msg_bytes, int reps,
                                        OpCalibration* out) {
    const auto accel = BackendSelector::select_best();
    const auto device = (accel == BackendType::Cpu) ? DeviceInfo{} : BackendSelector::query_device(accel);
    if (!device.available) return Status::NotAvailable;
    if (!profile_.ops.empty() && profile_.gpu_name != device.name) return Status::InvalidArg;
    if (msg_bytes == 0) msg_bytes = 1024;
    if (reps < 3) reps = 3;

    const size_t batches[] = {1, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384};
    const size_t max_n = 16384;
    std::vector<uint8_t> msgs(max_n * msg_bytes);
    std::vector<size_t> offsets(max_n), lengths(max_n, msg_bytes);
    uint64_t seed = 0x517cc1b727220a95ULL;
    for (size_t i = 0; i < msgs.size(); i += 8) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        size_t take = std::min<size_t>(8, msgs.size() - i);
        std::memcpy(msgs.data() + i, &seed, take);
    }
    for (size_t i = 0; i < max_n; ++i) offsets[i] = i * msg_bytes;

    std::vector<uint8_t> d_cpu(max_n * 32), d_gpu(max_n * 32);

    // Warm up workspace at max batch so steady-state calibration has zero per-call cudaMalloc noise
    Status wst = sm3::hash_messages_batch(ws, msgs.data(), offsets.data(), lengths.data(), d_gpu.data(), max_n);
    if (wst != Status::Ok) return wst;

    OpCalibration cal{};
    cal.op = OpKind::Sm3Hash;
    cal.msg_bytes_ref = msg_bytes;
    cal.crossover_batch = 0;
    cal.cpu_backend = "builtin_cpu_1t";
    cal.gpu_path = (accel == BackendType::Cann) ? "workspace_cann" : "workspace_cuda";
    cal.cpu_threads = 1;

    bool verified_once = false;
    for (size_t b : batches) {
        // Warmup both paths for this batch
        sm3::hash_messages_batch_cpu(msgs.data(), offsets.data(), lengths.data(), d_cpu.data(), b);
        Status gs = sm3::hash_messages_batch(ws, msgs.data(), offsets.data(), lengths.data(), d_gpu.data(), b);
        if (gs != Status::Ok) return gs;
        if (!verified_once) {
            if (std::memcmp(d_cpu.data(), d_gpu.data(), b * 32) != 0) return Status::VerifyFailed;
            verified_once = true;
        }

        std::vector<double> cpu_us, gpu_us;
        cpu_us.reserve((size_t)reps);
        gpu_us.reserve((size_t)reps);
        for (int r = 0; r < reps; ++r) {
            if ((r & 1) == 0) {
                auto t0 = std::chrono::steady_clock::now();
                sm3::hash_messages_batch_cpu(msgs.data(), offsets.data(), lengths.data(), d_cpu.data(), b);
                auto t1 = std::chrono::steady_clock::now();
                gs = sm3::hash_messages_batch(ws, msgs.data(), offsets.data(), lengths.data(), d_gpu.data(), b);
                auto t2 = std::chrono::steady_clock::now();
                if (gs != Status::Ok) return gs;
                cpu_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                gpu_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            } else {
                auto t0 = std::chrono::steady_clock::now();
                gs = sm3::hash_messages_batch(ws, msgs.data(), offsets.data(), lengths.data(), d_gpu.data(), b);
                auto t1 = std::chrono::steady_clock::now();
                if (gs != Status::Ok) return gs;
                sm3::hash_messages_batch_cpu(msgs.data(), offsets.data(), lengths.data(), d_cpu.data(), b);
                auto t2 = std::chrono::steady_clock::now();
                gpu_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                cpu_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            }
        }
        CalibrationPoint pt{};
        pt.batch = b;
        sm3_med_p95(cpu_us, pt.cpu_p50_us, pt.cpu_p95_us);
        sm3_med_p95(gpu_us, pt.gpu_p50_us, pt.gpu_p95_us);
        cal.points.push_back(pt);
    }

    profile_.upsert(cal);
    if (out) {
        const OpCalibration* stored = profile_.find(OpKind::Sm3Hash, "builtin_cpu_1t");
        if (stored) *out = *stored;
    }
    return Status::Ok;
}

Status DynamicDispatcher::sm3_hash_batch(GpuWorkspace* ws,
                                         const uint8_t* msgs, const size_t* offsets, const size_t* lengths,
                                         uint8_t* digests32_out, size_t n_msgs,
                                         const DispatchConstraints& constraints,
                                         DispatchDecision* decision_out) const {
    DispatchConstraints eff = constraints;
    eff.expected_cpu_backend = "builtin_cpu_1t";
    if (n_msgs == 0) {
        if (decision_out) {
            *decision_out = select(OpKind::Sm3Hash, 0, 0, eff);
        }
        return Status::Ok;
    }
    if (!offsets || !lengths || !digests32_out) return Status::InvalidArg;

    size_t total_bytes = 0;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (lengths[i] > 0 && !msgs) return Status::InvalidArg;
        if (lengths[i] > SIZE_MAX - total_bytes) return Status::Overflow;
        total_bytes += lengths[i];
    }

    DispatchDecision dec = select(OpKind::Sm3Hash, n_msgs, total_bytes, eff);
    if (decision_out) *decision_out = dec;

    if (dec.backend == BackendType::Cuda || dec.backend == BackendType::Cann) {
        if (ws) {
            return sm3::hash_messages_batch(*ws, msgs, offsets, lengths, digests32_out, n_msgs);
        }
        GpuWorkspace tmp;
        return sm3::hash_messages_batch(tmp, msgs, offsets, lengths, digests32_out, n_msgs);
    }
    return sm3::hash_messages_batch_cpu(msgs, offsets, lengths, digests32_out, n_msgs);
}

Status DynamicDispatcher::calibrate_sm3_hmac(GpuWorkspace& ws, size_t msg_bytes, int reps,
                                             OpCalibration* out) {
    const auto accel = BackendSelector::select_best();
    const auto device = (accel == BackendType::Cpu) ? DeviceInfo{} : BackendSelector::query_device(accel);
    if (!device.available) return Status::NotAvailable;
    if (!profile_.ops.empty() && profile_.gpu_name != device.name) return Status::InvalidArg;
    if (msg_bytes == 0) msg_bytes = 1024;
    if (reps < 3) reps = 3;

    const size_t batches[] = {1, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384};
    const size_t max_n = 16384;
    const uint8_t key[32] = {
        0x1e,0x22,0x5c,0xaf,0xb9,0x03,0x39,0xbb,0xa1,0xb2,0x40,0x76,0xd4,0x20,0x6c,0x3e,
        0x79,0xc3,0x55,0x80,0x5d,0x85,0x16,0x82,0xbc,0x81,0x8b,0xaa,0x4f,0x5a,0x77,0x79
    };
    std::vector<uint8_t> msgs(max_n * msg_bytes);
    std::vector<size_t> offsets(max_n), lengths(max_n, msg_bytes);
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < msgs.size(); i += 8) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        size_t take = std::min<size_t>(8, msgs.size() - i);
        std::memcpy(msgs.data() + i, &seed, take);
    }
    for (size_t i = 0; i < max_n; ++i) offsets[i] = i * msg_bytes;
    std::vector<uint8_t> m_cpu(max_n * 32), m_gpu(max_n * 32);

    Status wst = sm3::hmac_messages_batch(ws, key, sizeof(key), msgs.data(), offsets.data(), lengths.data(), m_gpu.data(), max_n);
    if (wst != Status::Ok) return wst;

    OpCalibration cal{};
    cal.op = OpKind::Sm3Hmac;
    cal.msg_bytes_ref = msg_bytes;
    cal.crossover_batch = 0;
    cal.cpu_backend = "builtin_cpu_1t";
    cal.gpu_path = (accel == BackendType::Cann) ? "workspace_cann" : "workspace_cuda";
    cal.cpu_threads = 1;

    bool verified_once = false;
    for (size_t b : batches) {
        Status cs = sm3::hmac_messages_batch_cpu(key, sizeof(key), msgs.data(), offsets.data(), lengths.data(), m_cpu.data(), b);
        if (cs != Status::Ok) return cs;
        Status gs = sm3::hmac_messages_batch(ws, key, sizeof(key), msgs.data(), offsets.data(), lengths.data(), m_gpu.data(), b);
        if (gs != Status::Ok) return gs;
        if (!verified_once) {
            if (std::memcmp(m_cpu.data(), m_gpu.data(), b * 32u) != 0) return Status::VerifyFailed;
            verified_once = true;
        }
        std::vector<double> cpu_us, gpu_us;
        cpu_us.reserve((size_t)reps); gpu_us.reserve((size_t)reps);
        for (int r = 0; r < reps; ++r) {
            if ((r & 1) == 0) {
                auto t0 = std::chrono::steady_clock::now();
                cs = sm3::hmac_messages_batch_cpu(key, sizeof(key), msgs.data(), offsets.data(), lengths.data(), m_cpu.data(), b);
                auto t1 = std::chrono::steady_clock::now();
                gs = sm3::hmac_messages_batch(ws, key, sizeof(key), msgs.data(), offsets.data(), lengths.data(), m_gpu.data(), b);
                auto t2 = std::chrono::steady_clock::now();
                if (cs != Status::Ok) return cs;
                if (gs != Status::Ok) return gs;
                cpu_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                gpu_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            } else {
                auto t0 = std::chrono::steady_clock::now();
                gs = sm3::hmac_messages_batch(ws, key, sizeof(key), msgs.data(), offsets.data(), lengths.data(), m_gpu.data(), b);
                auto t1 = std::chrono::steady_clock::now();
                cs = sm3::hmac_messages_batch_cpu(key, sizeof(key), msgs.data(), offsets.data(), lengths.data(), m_cpu.data(), b);
                auto t2 = std::chrono::steady_clock::now();
                if (gs != Status::Ok) return gs;
                if (cs != Status::Ok) return cs;
                gpu_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                cpu_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            }
        }
        CalibrationPoint pt{};
        pt.batch = b;
        sm3_med_p95(cpu_us, pt.cpu_p50_us, pt.cpu_p95_us);
        sm3_med_p95(gpu_us, pt.gpu_p50_us, pt.gpu_p95_us);
        cal.points.push_back(pt);
    }

    profile_.upsert(cal);
    if (out) {
        const OpCalibration* stored = profile_.find(OpKind::Sm3Hmac, "builtin_cpu_1t");
        if (stored) *out = *stored;
    }
    return Status::Ok;
}

Status DynamicDispatcher::sm3_hmac_batch(GpuWorkspace* ws,
                                         const uint8_t* key, size_t key_len,
                                         const uint8_t* msgs, const size_t* offsets, const size_t* lengths,
                                         uint8_t* macs32_out, size_t n_msgs,
                                         const DispatchConstraints& constraints,
                                         DispatchDecision* decision_out) const {
    DispatchConstraints eff = constraints;
    eff.expected_cpu_backend = "builtin_cpu_1t";
    if (key_len > 0 && !key) return Status::InvalidArg;
    if (key_len >= (1ULL << 61)) return Status::Overflow;
    if (n_msgs == 0) {
        if (decision_out) *decision_out = select(OpKind::Sm3Hmac, 0, 0, eff);
        return Status::Ok;
    }
    if (!offsets || !lengths || !macs32_out) return Status::InvalidArg;

    size_t total_bytes = 0;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (lengths[i] > 0 && !msgs) return Status::InvalidArg;
        if (lengths[i] > SIZE_MAX - total_bytes) return Status::Overflow;
        total_bytes += lengths[i];
    }

    DispatchDecision dec = select(OpKind::Sm3Hmac, n_msgs, total_bytes, eff);
    if (decision_out) *decision_out = dec;

    if (dec.backend == BackendType::Cuda || dec.backend == BackendType::Cann) {
        if (ws) return sm3::hmac_messages_batch(*ws, key, key_len, msgs, offsets, lengths, macs32_out, n_msgs);
        GpuWorkspace tmp;
        return sm3::hmac_messages_batch(tmp, key, key_len, msgs, offsets, lengths, macs32_out, n_msgs);
    }
    return sm3::hmac_messages_batch_cpu(key, key_len, msgs, offsets, lengths, macs32_out, n_msgs);
}

} // namespace guomi
