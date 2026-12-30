#include "guomi_gpu/opensmx_c.h"
#include "guomi_gpu/backend.h"
#include "guomi_gpu/dispatcher.h"
#include "guomi_gpu/status.h"
#include "guomi_gpu/workspace.h"

#ifdef GUOMI_ENABLE_SM3
#include "guomi_gpu/sm3.h"
#endif
#ifdef GUOMI_ENABLE_SM4
#include "guomi_gpu/sm4.h"
#endif
#ifdef GUOMI_ENABLE_SM2
#include "guomi_gpu/sm2.h"
#endif
#ifdef GUOMI_ENABLE_SM9
#include "guomi_gpu/sm9.h"
#endif

#include <cstdio>
#include <cstring>
#include <new>

struct opensmx_workspace_t {
    guomi::GpuWorkspace ws;
    opensmx_workspace_t() : ws() {}
    explicit opensmx_workspace_t(void* stream) : ws(stream) {}
};

struct opensmx_dispatcher_t {
    guomi::DynamicDispatcher disp;
};

namespace {

inline opensmx_status_t to_c_status(guomi::Status st) noexcept {
    return static_cast<opensmx_status_t>(static_cast<int32_t>(st));
}

inline guomi::BackendType from_c_backend(opensmx_backend_t b) noexcept {
    switch (b) {
        case OPENSMX_BACKEND_CUDA:   return guomi::BackendType::Cuda;
        case OPENSMX_BACKEND_OPENCL: return guomi::BackendType::OpenCL;
        case OPENSMX_BACKEND_KUDA:   return guomi::BackendType::Kuda;
        case OPENSMX_BACKEND_CPU:    return guomi::BackendType::Cpu;
        case OPENSMX_BACKEND_CANN:   return guomi::BackendType::Cann;
        case OPENSMX_BACKEND_MACA:   return guomi::BackendType::Maca;
        default:                     return guomi::BackendType::Auto;
    }
}

inline opensmx_backend_t to_c_backend(guomi::BackendType b) noexcept {
    switch (b) {
        case guomi::BackendType::Cuda:   return OPENSMX_BACKEND_CUDA;
        case guomi::BackendType::OpenCL: return OPENSMX_BACKEND_OPENCL;
        case guomi::BackendType::Kuda:   return OPENSMX_BACKEND_KUDA;
        case guomi::BackendType::Cpu:    return OPENSMX_BACKEND_CPU;
        case guomi::BackendType::Cann:   return OPENSMX_BACKEND_CANN;
        case guomi::BackendType::Maca:   return OPENSMX_BACKEND_MACA;
        default:                         return OPENSMX_BACKEND_AUTO;
    }
}

inline bool from_c_op(opensmx_op_kind_t op, guomi::OpKind& out) noexcept {
    switch (op) {
        case OPENSMX_OP_SM3_HASH:       out = guomi::OpKind::Sm3Hash;      return true;
        case OPENSMX_OP_SM4_CTR:        out = guomi::OpKind::Sm4Ctr;       return true;
        case OPENSMX_OP_SM4_ECB:        out = guomi::OpKind::Sm4Ecb;       return true;
        case OPENSMX_OP_SM2_SIGN:       out = guomi::OpKind::Sm2Sign;      return true;
        case OPENSMX_OP_SM2_VERIFY:     out = guomi::OpKind::Sm2Verify;    return true;
        case OPENSMX_OP_SM9_IBS_SIGN:   out = guomi::OpKind::Sm9IbsSign;   return true;
        case OPENSMX_OP_SM9_IBS_VERIFY: out = guomi::OpKind::Sm9IbsVerify; return true;
        case OPENSMX_OP_SM9_IBE_ENCAP:  out = guomi::OpKind::Sm9IbeEncap;  return true;
        case OPENSMX_OP_SM9_IBE_DECAP:  out = guomi::OpKind::Sm9IbeDecap;  return true;
        case OPENSMX_OP_SM3_HMAC:       out = guomi::OpKind::Sm3Hmac;      return true;
        case OPENSMX_OP_SM4_GCM:        out = guomi::OpKind::Sm4Gcm;       return true;
    }
    return false;
}

inline guomi::DispatchConstraints from_c_constraints(const opensmx_dispatch_constraints_t* c) noexcept {
    guomi::DispatchConstraints out{};
    if (c) {
        out.max_p95_us = c->max_p95_us;
        out.estimated_queue_wait_us = c->estimated_queue_wait_us;
        out.force_backend = from_c_backend(c->force_backend);
    }
    return out;
}

inline void to_c_decision(const guomi::DispatchDecision& src, opensmx_dispatch_decision_t* dst) noexcept {
    if (!dst) return;
    std::memset(dst, 0, sizeof(*dst));
    dst->backend = to_c_backend(src.backend);
    dst->meets_budget = src.meets_budget ? 1 : 0;
    dst->estimated_p50_us = src.estimated_p50_us;
    dst->estimated_p95_us = src.estimated_p95_us;
    dst->threshold_batch = src.threshold_batch;
    std::snprintf(dst->reason, sizeof(dst->reason), "%s", src.reason.c_str());
}

#ifdef GUOMI_ENABLE_SM4
inline void sm4_state_from_c(const opensmx_sm4_ctr_state_t& c, guomi::sm4::Sm4CtrState& cpp) noexcept {
    std::memcpy(cpp.key, c.key, 16);
    std::memcpy(cpp.ctr, c.ctr, 16);
    std::memcpy(cpp.ks_buf, c.ks_buf, 16);
    cpp.ks_used = c.ks_used;
    cpp.blocks_processed = c.blocks_processed;
    cpp.mode = (c.mode == OPENSMX_SM4_CTR32) ? guomi::sm4::CtrMode::CTR32 : guomi::sm4::CtrMode::CTR128;
    cpp.ctr128_wrapped = (c.ctr128_wrapped != 0);
}

inline void sm4_state_to_c(const guomi::sm4::Sm4CtrState& cpp, opensmx_sm4_ctr_state_t& c) noexcept {
    std::memset(&c, 0, sizeof(c));
    std::memcpy(c.key, cpp.key, 16);
    std::memcpy(c.ctr, cpp.ctr, 16);
    std::memcpy(c.ks_buf, cpp.ks_buf, 16);
    c.ks_used = cpp.ks_used;
    c.blocks_processed = cpp.blocks_processed;
    c.mode = (cpp.mode == guomi::sm4::CtrMode::CTR32) ? OPENSMX_SM4_CTR32 : OPENSMX_SM4_CTR128;
    c.ctr128_wrapped = cpp.ctr128_wrapped ? 1u : 0u;
}
#endif

#define OPENSMX_C_GUARD_BEGIN try {
#define OPENSMX_C_GUARD_END \
    } catch (const std::bad_alloc&) { \
        return OPENSMX_ERR_OUT_OF_MEMORY; \
    } catch (...) { \
        return OPENSMX_ERR_CUDA_RUNTIME; \
    }

} // namespace

extern "C" {

/* -------------------------------------------------------------------------- */
/* Version, capability & device discovery                                     */
/* -------------------------------------------------------------------------- */

int32_t opensmx_abi_version(void) {
    return OPENSMX_C_ABI_VERSION;
}

const char* opensmx_version_string(void) {
    return OPENSMX_VERSION_STRING;
}

const char* opensmx_status_string(opensmx_status_t status) {
    return guomi::status_string(static_cast<guomi::Status>(static_cast<int32_t>(status)));
}

int32_t opensmx_has_component(const char* component_name) {
    if (!component_name) return 0;
    if (std::strcmp(component_name, "core") == 0) return 1;
    if (std::strcmp(component_name, "c_api") == 0) return 1;
#ifdef GUOMI_ENABLE_CUDA
    if (std::strcmp(component_name, "cuda") == 0) return 1;
#elif defined(GUOMI_ENABLE_KUDA)
    if (std::strcmp(component_name, "kuda") == 0) return 1;
#elif defined(GUOMI_ENABLE_CANN)
    if (std::strcmp(component_name, "cann") == 0) return 1;
#elif defined(GUOMI_ENABLE_MACA)
    if (std::strcmp(component_name, "maca") == 0) return 1;
#endif
#ifdef GUOMI_ENABLE_SM2
    if (std::strcmp(component_name, "sm2") == 0) return 1;
#endif
#ifdef GUOMI_ENABLE_SM3
    if (std::strcmp(component_name, "sm3") == 0) return 1;
#endif
#ifdef GUOMI_ENABLE_SM4
    if (std::strcmp(component_name, "sm4") == 0) return 1;
#endif
#ifdef GUOMI_ENABLE_SM9
    if (std::strcmp(component_name, "sm9") == 0) return 1;
#endif
    return 0;
}

opensmx_status_t opensmx_query_cuda_device(opensmx_device_info_t* out_info) {
    if (!out_info) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    std::memset(out_info, 0, sizeof(*out_info));
    auto dev = guomi::BackendSelector::query_device(guomi::BackendSelector::primary_gpu_backend());
    std::snprintf(out_info->name, sizeof(out_info->name), "%s", dev.name.c_str());
    out_info->compute_major = dev.compute_major;
    out_info->compute_minor = dev.compute_minor;
    out_info->sm_count = dev.sm_count;
    out_info->l2_cache_bytes = dev.l2_cache_bytes;
    out_info->global_mem_bytes = (uint64_t)dev.global_mem_bytes;
    out_info->available = dev.available ? 1 : 0;
    return OPENSMX_OK;
    OPENSMX_C_GUARD_END
}

/* -------------------------------------------------------------------------- */
/* Reusable GPU Workspace & Asynchronous Stream Execution                     */
/* -------------------------------------------------------------------------- */

opensmx_status_t opensmx_workspace_create(opensmx_workspace_t** out_ws) {
    if (!out_ws) return OPENSMX_ERR_INVALID_ARG;
    *out_ws = nullptr;
    OPENSMX_C_GUARD_BEGIN
    auto* p = new opensmx_workspace_t();
    *out_ws = p;
    return OPENSMX_OK;
    OPENSMX_C_GUARD_END
}

opensmx_status_t opensmx_workspace_create_with_stream(void* cuda_stream, opensmx_workspace_t** out_ws) {
    if (!out_ws) return OPENSMX_ERR_INVALID_ARG;
    *out_ws = nullptr;
    OPENSMX_C_GUARD_BEGIN
    auto* p = new opensmx_workspace_t(cuda_stream);
    *out_ws = p;
    return OPENSMX_OK;
    OPENSMX_C_GUARD_END
}

void opensmx_workspace_destroy(opensmx_workspace_t* ws) {
    delete ws;
}

opensmx_status_t opensmx_workspace_sync(opensmx_workspace_t* ws) {
    if (!ws) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(ws->ws.synchronize());
    OPENSMX_C_GUARD_END
}

opensmx_status_t opensmx_workspace_query_ready(const opensmx_workspace_t* ws) {
    if (!ws) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(ws->ws.query_ready());
    OPENSMX_C_GUARD_END
}

void opensmx_workspace_reset(opensmx_workspace_t* ws) {
    if (ws) ws->ws.reset_buffers();
}

void opensmx_workspace_release(opensmx_workspace_t* ws) {
    if (ws) ws->ws.release();
}

opensmx_status_t opensmx_workspace_get_stats(const opensmx_workspace_t* ws,
                                             opensmx_workspace_stats_t* out_stats) {
    if (!ws || !out_stats) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    auto s = ws->ws.stats();
    out_stats->peak_device_bytes = s.peak_device_bytes;
    out_stats->current_device_bytes = s.current_device_bytes;
    out_stats->peak_host_bytes = s.peak_host_bytes;
    out_stats->current_host_bytes = s.current_host_bytes;
    out_stats->alloc_count = s.alloc_count;
    out_stats->reuse_hits = s.reuse_hits;
    out_stats->sm9_mpk_cache_hits = s.sm9_mpk_cache_hits;
    out_stats->sm9_mpk_cache_misses = s.sm9_mpk_cache_misses;
    return OPENSMX_OK;
    OPENSMX_C_GUARD_END
}

/* -------------------------------------------------------------------------- */
/* Per-Machine Calibrated CPU/GPU Dynamic Dispatcher                          */
/* -------------------------------------------------------------------------- */

opensmx_status_t opensmx_dispatcher_create(opensmx_dispatcher_t** out_disp) {
    if (!out_disp) return OPENSMX_ERR_INVALID_ARG;
    *out_disp = nullptr;
    OPENSMX_C_GUARD_BEGIN
    *out_disp = new opensmx_dispatcher_t();
    return OPENSMX_OK;
    OPENSMX_C_GUARD_END
}

void opensmx_dispatcher_destroy(opensmx_dispatcher_t* disp) {
    delete disp;
}

opensmx_status_t opensmx_dispatcher_load_json(opensmx_dispatcher_t* disp, const char* path) {
    if (!disp || !path) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(disp->disp.load_profile(path));
    OPENSMX_C_GUARD_END
}

opensmx_status_t opensmx_dispatcher_save_json(const opensmx_dispatcher_t* disp, const char* path) {
    if (!disp || !path) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(disp->disp.save_profile(path));
    OPENSMX_C_GUARD_END
}

opensmx_status_t opensmx_dispatcher_import_paired_sm3_csv(opensmx_dispatcher_t* disp,
                                                          const char* csv_path,
                                                          size_t msg_bytes) {
    if (!disp || !csv_path) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(disp->disp.import_paired_sm3_csv(csv_path, msg_bytes));
    OPENSMX_C_GUARD_END
}

opensmx_status_t opensmx_dispatcher_calibrate_sm3(opensmx_dispatcher_t* disp,
                                                  opensmx_workspace_t* ws,
                                                  size_t msg_bytes,
                                                  int32_t reps) {
    if (!disp || !ws) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM3
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(disp->disp.calibrate_sm3(ws->ws, msg_bytes, reps));
    OPENSMX_C_GUARD_END
#else
    (void)msg_bytes; (void)reps;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_dispatcher_calibrate_sm3_hmac(opensmx_dispatcher_t* disp,
                                                       opensmx_workspace_t* ws,
                                                       size_t msg_bytes,
                                                       int32_t reps) {
    if (!disp || !ws) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM3
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(disp->disp.calibrate_sm3_hmac(ws->ws, msg_bytes, reps));
    OPENSMX_C_GUARD_END
#else
    (void)msg_bytes; (void)reps;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_dispatcher_calibrate_sm4(opensmx_dispatcher_t* disp,
                                                  opensmx_workspace_t* ws,
                                                  opensmx_op_kind_t mode,
                                                  int32_t reps) {
    if (!disp || !ws) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    guomi::OpKind k{};
    if (!from_c_op(mode, k)) return OPENSMX_ERR_INVALID_ARG;
    return to_c_status(disp->disp.calibrate_sm4(ws->ws, k, reps));
    OPENSMX_C_GUARD_END
#else
    (void)mode; (void)reps;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_dispatcher_select(const opensmx_dispatcher_t* disp,
                                           opensmx_op_kind_t op,
                                           size_t batch_size,
                                           size_t total_payload_bytes,
                                           const opensmx_dispatch_constraints_t* constraints,
                                           opensmx_dispatch_decision_t* out_decision) {
    if (!disp || !out_decision) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    guomi::OpKind k{};
    if (!from_c_op(op, k)) return OPENSMX_ERR_INVALID_ARG;
    auto dec = disp->disp.select(k, batch_size, total_payload_bytes, from_c_constraints(constraints));
    to_c_decision(dec, out_decision);
    return OPENSMX_OK;
    OPENSMX_C_GUARD_END
}

size_t opensmx_dispatcher_recommend_max_batch(const opensmx_dispatcher_t* disp,
                                              opensmx_op_kind_t op,
                                              double max_p95_us,
                                              double queue_wait_us) {
    if (!disp) return 0;
    try {
        guomi::OpKind k{};
        if (!from_c_op(op, k)) return 0;
        return disp->disp.recommend_max_batch(k, max_p95_us, queue_wait_us);
    } catch (...) {
        return 0;
    }
}

opensmx_status_t opensmx_dispatcher_sm3_hash_batch(const opensmx_dispatcher_t* disp,
                                                   opensmx_workspace_t* ws,
                                                   const uint8_t* msgs,
                                                   const size_t* offsets,
                                                   const size_t* lengths,
                                                   uint8_t* digests32_out,
                                                   size_t n_msgs,
                                                   const opensmx_dispatch_constraints_t* constraints,
                                                   opensmx_dispatch_decision_t* out_decision) {
    if (!disp) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM3
    OPENSMX_C_GUARD_BEGIN
    guomi::DispatchDecision dec{};
    guomi::Status st = disp->disp.sm3_hash_batch(ws ? &ws->ws : nullptr,
                                                 msgs, offsets, lengths, digests32_out, n_msgs,
                                                 from_c_constraints(constraints),
                                                 out_decision ? &dec : nullptr);
    if (out_decision) to_c_decision(dec, out_decision);
    return to_c_status(st);
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)msgs; (void)offsets; (void)lengths; (void)digests32_out;
    (void)n_msgs; (void)constraints; (void)out_decision;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_dispatcher_sm3_hmac_batch(const opensmx_dispatcher_t* disp,
                                                   opensmx_workspace_t* ws,
                                                   const uint8_t* key,
                                                   size_t key_len,
                                                   const uint8_t* msgs,
                                                   const size_t* offsets,
                                                   const size_t* lengths,
                                                   uint8_t* macs32_out,
                                                   size_t n_msgs,
                                                   const opensmx_dispatch_constraints_t* constraints,
                                                   opensmx_dispatch_decision_t* out_decision) {
    if (!disp) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM3
    OPENSMX_C_GUARD_BEGIN
    guomi::DispatchDecision dec{};
    guomi::Status st = disp->disp.sm3_hmac_batch(ws ? &ws->ws : nullptr,
                                                 key, key_len, msgs, offsets, lengths, macs32_out, n_msgs,
                                                 from_c_constraints(constraints),
                                                 out_decision ? &dec : nullptr);
    if (out_decision) to_c_decision(dec, out_decision);
    return to_c_status(st);
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)key_len; (void)msgs; (void)offsets; (void)lengths; (void)macs32_out;
    (void)n_msgs; (void)constraints; (void)out_decision;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_dispatcher_sm4_ctr_crypt(const opensmx_dispatcher_t* disp,
                                                  opensmx_workspace_t* ws,
                                                  opensmx_sm4_ctr_state_t* state,
                                                  const uint8_t* in,
                                                  uint8_t* out,
                                                  size_t len_bytes,
                                                  int32_t allow_ctr32_wrap,
                                                  const opensmx_dispatch_constraints_t* constraints,
                                                  opensmx_dispatch_decision_t* out_decision) {
    if (!disp || !state) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    guomi::sm4::Sm4CtrState cpp_st{};
    sm4_state_from_c(*state, cpp_st);
    guomi::DispatchDecision dec{};
    guomi::Status st = disp->disp.sm4_ctr_crypt(ws ? &ws->ws : nullptr,
                                                cpp_st, in, out, len_bytes, allow_ctr32_wrap != 0,
                                                from_c_constraints(constraints),
                                                out_decision ? &dec : nullptr);
    if (st == guomi::Status::Ok) sm4_state_to_c(cpp_st, *state);
    if (out_decision) to_c_decision(dec, out_decision);
    return to_c_status(st);
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)in; (void)out; (void)len_bytes; (void)allow_ctr32_wrap;
    (void)constraints; (void)out_decision;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_dispatcher_sm4_ecb_crypt(const opensmx_dispatcher_t* disp,
                                                  opensmx_workspace_t* ws,
                                                  const uint8_t key[16],
                                                  const uint8_t* in,
                                                  uint8_t* out,
                                                  size_t len_bytes,
                                                  int32_t decrypt,
                                                  const opensmx_dispatch_constraints_t* constraints,
                                                  opensmx_dispatch_decision_t* out_decision) {
    if (!disp) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    guomi::DispatchDecision dec{};
    guomi::Status st = disp->disp.sm4_ecb_crypt(ws ? &ws->ws : nullptr,
                                                key, in, out, len_bytes, decrypt != 0,
                                                from_c_constraints(constraints),
                                                out_decision ? &dec : nullptr);
    if (out_decision) to_c_decision(dec, out_decision);
    return to_c_status(st);
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)in; (void)out; (void)len_bytes; (void)decrypt;
    (void)constraints; (void)out_decision;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_dispatcher_sm4_gcm_encrypt(const opensmx_dispatcher_t* disp,
                                                    opensmx_workspace_t* ws,
                                                    const uint8_t key[16],
                                                    const uint8_t* iv,
                                                    size_t iv_len,
                                                    const uint8_t* aad,
                                                    size_t aad_len,
                                                    const uint8_t* pt,
                                                    uint8_t* ct_out,
                                                    size_t len_bytes,
                                                    uint8_t* tag_out,
                                                    size_t tag_len,
                                                    const opensmx_dispatch_constraints_t* constraints,
                                                    opensmx_dispatch_decision_t* out_decision) {
    if (!disp) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    guomi::DispatchDecision dec{};
    guomi::Status st = disp->disp.sm4_gcm_encrypt(ws ? &ws->ws : nullptr,
                                                  key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes,
                                                  tag_out, tag_len,
                                                  from_c_constraints(constraints),
                                                  out_decision ? &dec : nullptr);
    if (out_decision) to_c_decision(dec, out_decision);
    return to_c_status(st);
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)iv; (void)iv_len; (void)aad; (void)aad_len; (void)pt; (void)ct_out;
    (void)len_bytes; (void)tag_out; (void)tag_len; (void)constraints; (void)out_decision;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_dispatcher_sm4_gcm_decrypt(const opensmx_dispatcher_t* disp,
                                                    opensmx_workspace_t* ws,
                                                    const uint8_t key[16],
                                                    const uint8_t* iv,
                                                    size_t iv_len,
                                                    const uint8_t* aad,
                                                    size_t aad_len,
                                                    const uint8_t* ct,
                                                    uint8_t* pt_out,
                                                    size_t len_bytes,
                                                    const uint8_t* tag,
                                                    size_t tag_len,
                                                    const opensmx_dispatch_constraints_t* constraints,
                                                    opensmx_dispatch_decision_t* out_decision) {
    if (!disp) return OPENSMX_ERR_INVALID_ARG;
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    guomi::DispatchDecision dec{};
    guomi::Status st = disp->disp.sm4_gcm_decrypt(ws ? &ws->ws : nullptr,
                                                  key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes,
                                                  tag, tag_len,
                                                  from_c_constraints(constraints),
                                                  out_decision ? &dec : nullptr);
    if (out_decision) to_c_decision(dec, out_decision);
    return to_c_status(st);
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)iv; (void)iv_len; (void)aad; (void)aad_len; (void)ct; (void)pt_out;
    (void)len_bytes; (void)tag; (void)tag_len; (void)constraints; (void)out_decision;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

/* -------------------------------------------------------------------------- */
/* SM3 (GB/T 32905)                                                           */
/* -------------------------------------------------------------------------- */

opensmx_status_t opensmx_sm3_cpu(const uint8_t* msg, size_t len, uint8_t digest32_out[32]) {
#ifdef GUOMI_ENABLE_SM3
    if (!digest32_out || (len > 0 && !msg)) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    guomi::sm3::sm3_cpu(msg, len, digest32_out);
    return OPENSMX_OK;
    OPENSMX_C_GUARD_END
#else
    (void)msg; (void)len; (void)digest32_out;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm3_hash_batch(opensmx_workspace_t* ws,
                                        const uint8_t* msgs,
                                        const size_t* offsets,
                                        const size_t* lengths,
                                        uint8_t* digests32_out,
                                        size_t n_msgs) {
#ifdef GUOMI_ENABLE_SM3
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm3::hash_messages_batch(ws->ws, msgs, offsets, lengths, digests32_out, n_msgs));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm3::hash_messages_batch(tmp, msgs, offsets, lengths, digests32_out, n_msgs));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)msgs; (void)offsets; (void)lengths; (void)digests32_out; (void)n_msgs;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm3_hash_batch_async(opensmx_workspace_t* ws,
                                              const uint8_t* msgs,
                                              const size_t* offsets,
                                              const size_t* lengths,
                                              uint8_t* digests32_out,
                                              size_t n_msgs) {
#ifdef GUOMI_ENABLE_SM3
    if (!ws) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm3::hash_messages_batch_async(ws->ws, msgs, offsets, lengths, digests32_out, n_msgs));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)msgs; (void)offsets; (void)lengths; (void)digests32_out; (void)n_msgs;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm3_hmac_cpu(const uint8_t* key,
                                      size_t key_len,
                                      const uint8_t* msg,
                                      size_t msg_len,
                                      uint8_t mac32_out[32]) {
#ifdef GUOMI_ENABLE_SM3
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm3::sm3_hmac_cpu(key, key_len, msg, msg_len, mac32_out));
    OPENSMX_C_GUARD_END
#else
    (void)key; (void)key_len; (void)msg; (void)msg_len; (void)mac32_out;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm3_hmac_batch(opensmx_workspace_t* ws,
                                        const uint8_t* key,
                                        size_t key_len,
                                        const uint8_t* msgs,
                                        const size_t* offsets,
                                        const size_t* lengths,
                                        uint8_t* macs32_out,
                                        size_t n_msgs) {
#ifdef GUOMI_ENABLE_SM3
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm3::hmac_messages_batch(ws->ws, key, key_len, msgs, offsets, lengths, macs32_out, n_msgs));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm3::hmac_messages_batch(tmp, key, key_len, msgs, offsets, lengths, macs32_out, n_msgs));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)key_len; (void)msgs; (void)offsets; (void)lengths; (void)macs32_out; (void)n_msgs;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm3_hmac_batch_async(opensmx_workspace_t* ws,
                                              const uint8_t* key,
                                              size_t key_len,
                                              const uint8_t* msgs,
                                              const size_t* offsets,
                                              const size_t* lengths,
                                              uint8_t* macs32_out,
                                              size_t n_msgs) {
#ifdef GUOMI_ENABLE_SM3
    if (!ws) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm3::hmac_messages_batch_async(ws->ws, key, key_len, msgs, offsets, lengths, macs32_out, n_msgs));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)key_len; (void)msgs; (void)offsets; (void)lengths; (void)macs32_out; (void)n_msgs;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm3_hmac_multi_key_batch(opensmx_workspace_t* ws,
                                                  const uint8_t* keys,
                                                  const size_t* key_offsets,
                                                  const size_t* key_lengths,
                                                  const uint8_t* msgs,
                                                  const size_t* msg_offsets,
                                                  const size_t* msg_lengths,
                                                  uint8_t* macs32_out,
                                                  size_t n_msgs) {
#ifdef GUOMI_ENABLE_SM3
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm3::hmac_multi_key_batch(ws->ws, keys, key_offsets, key_lengths,
                                                            msgs, msg_offsets, msg_lengths, macs32_out, n_msgs));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm3::hmac_multi_key_batch(tmp, keys, key_offsets, key_lengths,
                                                        msgs, msg_offsets, msg_lengths, macs32_out, n_msgs));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)keys; (void)key_offsets; (void)key_lengths; (void)msgs;
    (void)msg_offsets; (void)msg_lengths; (void)macs32_out; (void)n_msgs;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm3_hmac_multi_key_batch_async(opensmx_workspace_t* ws,
                                                        const uint8_t* keys,
                                                        const size_t* key_offsets,
                                                        const size_t* key_lengths,
                                                        const uint8_t* msgs,
                                                        const size_t* msg_offsets,
                                                        const size_t* msg_lengths,
                                                        uint8_t* macs32_out,
                                                        size_t n_msgs) {
#ifdef GUOMI_ENABLE_SM3
    if (!ws) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm3::hmac_multi_key_batch_async(ws->ws, keys, key_offsets, key_lengths,
                                                              msgs, msg_offsets, msg_lengths, macs32_out, n_msgs));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)keys; (void)key_offsets; (void)key_lengths; (void)msgs;
    (void)msg_offsets; (void)msg_lengths; (void)macs32_out; (void)n_msgs;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

/* -------------------------------------------------------------------------- */
/* SM4 (GB/T 32907 / GB/T 17964)                                              */
/* -------------------------------------------------------------------------- */

opensmx_status_t opensmx_sm4_ctr_init(opensmx_sm4_ctr_state_t* state,
                                      const uint8_t key[16],
                                      const uint8_t iv[16],
                                      opensmx_ctr_mode_t mode) {
#ifdef GUOMI_ENABLE_SM4
    if (!state || !key || !iv) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    guomi::sm4::Sm4CtrState cpp_st{};
    auto m = (mode == OPENSMX_SM4_CTR32) ? guomi::sm4::CtrMode::CTR32 : guomi::sm4::CtrMode::CTR128;
    guomi::sm4::sm4_ctr_init(cpp_st, key, iv, m);
    sm4_state_to_c(cpp_st, *state);
    return OPENSMX_OK;
    OPENSMX_C_GUARD_END
#else
    (void)state; (void)key; (void)iv; (void)mode;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_ctr_crypt(opensmx_workspace_t* ws,
                                       opensmx_sm4_ctr_state_t* state,
                                       const uint8_t* in,
                                       uint8_t* out,
                                       size_t len_bytes,
                                       int32_t allow_ctr32_wrap) {
#ifdef GUOMI_ENABLE_SM4
    if (!state) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    guomi::sm4::Sm4CtrState cpp_st{};
    sm4_state_from_c(*state, cpp_st);
    guomi::Status st;
    if (ws) {
        st = guomi::sm4::ctr_crypt(ws->ws, cpp_st, in, out, len_bytes, allow_ctr32_wrap != 0);
    } else {
        guomi::GpuWorkspace tmp;
        st = guomi::sm4::ctr_crypt(tmp, cpp_st, in, out, len_bytes, allow_ctr32_wrap != 0);
    }
    if (st == guomi::Status::Ok) sm4_state_to_c(cpp_st, *state);
    return to_c_status(st);
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)state; (void)in; (void)out; (void)len_bytes; (void)allow_ctr32_wrap;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_ecb_crypt(opensmx_workspace_t* ws,
                                       const uint8_t key[16],
                                       const uint8_t* in,
                                       uint8_t* out,
                                       size_t len_bytes,
                                       int32_t decrypt) {
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm4::ecb_crypt(ws->ws, key, in, out, len_bytes, decrypt != 0));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm4::ecb_crypt(tmp, key, in, out, len_bytes, decrypt != 0));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)in; (void)out; (void)len_bytes; (void)decrypt;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_ecb_crypt_async(opensmx_workspace_t* ws,
                                             const uint8_t key[16],
                                             const uint8_t* in,
                                             uint8_t* out,
                                             size_t len_bytes,
                                             int32_t decrypt) {
#ifdef GUOMI_ENABLE_SM4
    if (!ws) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm4::ecb_crypt_async(ws->ws, key, in, out, len_bytes, decrypt != 0));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)in; (void)out; (void)len_bytes; (void)decrypt;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_gcm_encrypt_cpu(const uint8_t key[16],
                                             const uint8_t* iv,
                                             size_t iv_len,
                                             const uint8_t* aad,
                                             size_t aad_len,
                                             const uint8_t* pt,
                                             uint8_t* ct_out,
                                             size_t len_bytes,
                                             uint8_t* tag_out,
                                             size_t tag_len) {
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm4::sm4_gcm_encrypt_cpu(key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len));
    OPENSMX_C_GUARD_END
#else
    (void)key; (void)iv; (void)iv_len; (void)aad; (void)aad_len; (void)pt; (void)ct_out; (void)len_bytes; (void)tag_out; (void)tag_len;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_gcm_decrypt_cpu(const uint8_t key[16],
                                             const uint8_t* iv,
                                             size_t iv_len,
                                             const uint8_t* aad,
                                             size_t aad_len,
                                             const uint8_t* ct,
                                             uint8_t* pt_out,
                                             size_t len_bytes,
                                             const uint8_t* tag,
                                             size_t tag_len) {
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm4::sm4_gcm_decrypt_cpu(key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes, tag, tag_len));
    OPENSMX_C_GUARD_END
#else
    (void)key; (void)iv; (void)iv_len; (void)aad; (void)aad_len; (void)ct; (void)pt_out; (void)len_bytes; (void)tag; (void)tag_len;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_gcm_encrypt(opensmx_workspace_t* ws,
                                         const uint8_t key[16],
                                         const uint8_t* iv,
                                         size_t iv_len,
                                         const uint8_t* aad,
                                         size_t aad_len,
                                         const uint8_t* pt,
                                         uint8_t* ct_out,
                                         size_t len_bytes,
                                         uint8_t* tag_out,
                                         size_t tag_len) {
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm4::gcm_encrypt(ws->ws, key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm4::gcm_encrypt(tmp, key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)iv; (void)iv_len; (void)aad; (void)aad_len; (void)pt; (void)ct_out; (void)len_bytes; (void)tag_out; (void)tag_len;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_gcm_decrypt(opensmx_workspace_t* ws,
                                         const uint8_t key[16],
                                         const uint8_t* iv,
                                         size_t iv_len,
                                         const uint8_t* aad,
                                         size_t aad_len,
                                         const uint8_t* ct,
                                         uint8_t* pt_out,
                                         size_t len_bytes,
                                         const uint8_t* tag,
                                         size_t tag_len) {
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm4::gcm_decrypt(ws->ws, key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes, tag, tag_len));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm4::gcm_decrypt(tmp, key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes, tag, tag_len));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)key; (void)iv; (void)iv_len; (void)aad; (void)aad_len; (void)ct; (void)pt_out; (void)len_bytes; (void)tag; (void)tag_len;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_gcm_encrypt_batch(opensmx_workspace_t* ws,
                                               const uint8_t* keys16,
                                               const uint8_t* ivs12,
                                               const uint8_t* aads,
                                               const size_t* aad_offsets,
                                               const size_t* aad_lengths,
                                               const uint8_t* pts,
                                               uint8_t* cts_out,
                                               const size_t* msg_offsets,
                                               const size_t* msg_lengths,
                                               uint8_t* tags_out,
                                               size_t tag_len,
                                               size_t n_msgs) {
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm4::gcm_encrypt_batch(ws->ws, keys16, ivs12, aads, aad_offsets, aad_lengths,
                                                         pts, cts_out, msg_offsets, msg_lengths, tags_out, tag_len, n_msgs));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm4::gcm_encrypt_batch(tmp, keys16, ivs12, aads, aad_offsets, aad_lengths,
                                                     pts, cts_out, msg_offsets, msg_lengths, tags_out, tag_len, n_msgs));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)keys16; (void)ivs12; (void)aads; (void)aad_offsets; (void)aad_lengths;
    (void)pts; (void)cts_out; (void)msg_offsets; (void)msg_lengths; (void)tags_out; (void)tag_len; (void)n_msgs;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm4_gcm_decrypt_batch(opensmx_workspace_t* ws,
                                               const uint8_t* keys16,
                                               const uint8_t* ivs12,
                                               const uint8_t* aads,
                                               const size_t* aad_offsets,
                                               const size_t* aad_lengths,
                                               const uint8_t* cts,
                                               uint8_t* pts_out,
                                               const size_t* msg_offsets,
                                               const size_t* msg_lengths,
                                               const uint8_t* tags,
                                               size_t tag_len,
                                               uint8_t* valid_out,
                                               size_t n_msgs) {
#ifdef GUOMI_ENABLE_SM4
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm4::gcm_decrypt_batch(ws->ws, keys16, ivs12, aads, aad_offsets, aad_lengths,
                                                         cts, pts_out, msg_offsets, msg_lengths, tags, tag_len, valid_out, n_msgs));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm4::gcm_decrypt_batch(tmp, keys16, ivs12, aads, aad_offsets, aad_lengths,
                                                     cts, pts_out, msg_offsets, msg_lengths, tags, tag_len, valid_out, n_msgs));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)keys16; (void)ivs12; (void)aads; (void)aad_offsets; (void)aad_lengths;
    (void)cts; (void)pts_out; (void)msg_offsets; (void)msg_lengths; (void)tags; (void)tag_len; (void)valid_out; (void)n_msgs;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

/* -------------------------------------------------------------------------- */
/* SM2 (GB/T 32918.2 / ITU-T X.690 DER)                                       */
/* -------------------------------------------------------------------------- */

opensmx_status_t opensmx_sm2_compute_za_cpu(const uint8_t pubkey64[64],
                                            const uint8_t* id, size_t id_len,
                                            uint8_t za32_out[32]) {
#ifdef GUOMI_ENABLE_SM2
    OPENSMX_C_GUARD_BEGIN
    return guomi::sm2::compute_za_cpu_checked(pubkey64, id, id_len, za32_out)
           ? OPENSMX_OK : OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_END
#else
    (void)pubkey64; (void)id; (void)id_len; (void)za32_out;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm2_compute_msg_digest_cpu(const uint8_t pubkey64[64],
                                                    const uint8_t* id, size_t id_len,
                                                    const uint8_t* msg, size_t msg_len,
                                                    uint8_t digest32_out[32]) {
#ifdef GUOMI_ENABLE_SM2
    OPENSMX_C_GUARD_BEGIN
    return guomi::sm2::compute_msg_digest_cpu_checked(pubkey64, id, id_len, msg, msg_len, digest32_out)
           ? OPENSMX_OK : OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_END
#else
    (void)pubkey64; (void)id; (void)id_len; (void)msg; (void)msg_len; (void)digest32_out;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm2_sig_raw_to_der_cpu(const uint8_t sig64[64],
                                                uint8_t* der_out,
                                                size_t* der_len_io) {
#ifdef GUOMI_ENABLE_SM2
    OPENSMX_C_GUARD_BEGIN
    return guomi::sm2::sig_raw_to_der_cpu(sig64, der_out, der_len_io)
           ? OPENSMX_OK : OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_END
#else
    (void)sig64; (void)der_out; (void)der_len_io;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm2_sig_der_to_raw_cpu(const uint8_t* der,
                                                size_t der_len,
                                                uint8_t sig64_out[64]) {
#ifdef GUOMI_ENABLE_SM2
    OPENSMX_C_GUARD_BEGIN
    return guomi::sm2::sig_der_to_raw_cpu(der, der_len, sig64_out)
           ? OPENSMX_OK : OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_END
#else
    (void)der; (void)der_len; (void)sig64_out;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm2_pubkey_from_privkey(opensmx_workspace_t* ws,
                                                 const uint8_t* privkeys32,
                                                 uint8_t* pubkeys64_out,
                                                 size_t n) {
#ifdef GUOMI_ENABLE_SM2
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm2::pubkey_from_privkey(ws->ws, privkeys32, pubkeys64_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm2::pubkey_from_privkey(tmp, privkeys32, pubkeys64_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)privkeys32; (void)pubkeys64_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm2_sign_messages_batch(opensmx_workspace_t* ws,
                                                 const uint8_t* privkeys32,
                                                 const uint8_t* pubkeys64,
                                                 const uint8_t* ids,
                                                 const size_t* id_offsets,
                                                 const size_t* id_lengths,
                                                 const uint8_t* msgs,
                                                 const size_t* msg_offsets,
                                                 const size_t* msg_lengths,
                                                 uint8_t* sigs64_out,
                                                 size_t n) {
#ifdef GUOMI_ENABLE_SM2
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm2::sign_messages_batch(ws->ws, privkeys32, pubkeys64,
                                                           ids, id_offsets, id_lengths,
                                                           msgs, msg_offsets, msg_lengths,
                                                           sigs64_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm2::sign_messages_batch(tmp, privkeys32, pubkeys64,
                                                       ids, id_offsets, id_lengths,
                                                       msgs, msg_offsets, msg_lengths,
                                                       sigs64_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)privkeys32; (void)pubkeys64; (void)ids; (void)id_offsets; (void)id_lengths;
    (void)msgs; (void)msg_offsets; (void)msg_lengths; (void)sigs64_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm2_verify_messages_batch(opensmx_workspace_t* ws,
                                                   const uint8_t* pubkeys64,
                                                   const uint8_t* ids,
                                                   const size_t* id_offsets,
                                                   const size_t* id_lengths,
                                                   const uint8_t* msgs,
                                                   const size_t* msg_offsets,
                                                   const size_t* msg_lengths,
                                                   const uint8_t* sigs64,
                                                   uint8_t* valid_out,
                                                   size_t n) {
#ifdef GUOMI_ENABLE_SM2
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm2::verify_messages_batch(ws->ws, pubkeys64,
                                                             ids, id_offsets, id_lengths,
                                                             msgs, msg_offsets, msg_lengths,
                                                             sigs64, valid_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm2::verify_messages_batch(tmp, pubkeys64,
                                                         ids, id_offsets, id_lengths,
                                                         msgs, msg_offsets, msg_lengths,
                                                         sigs64, valid_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)pubkeys64; (void)ids; (void)id_offsets; (void)id_lengths;
    (void)msgs; (void)msg_offsets; (void)msg_lengths; (void)sigs64; (void)valid_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm2_verify_messages_batch_async(opensmx_workspace_t* ws,
                                                         const uint8_t* pubkeys64,
                                                         const uint8_t* ids,
                                                         const size_t* id_offsets,
                                                         const size_t* id_lengths,
                                                         const uint8_t* msgs,
                                                         const size_t* msg_offsets,
                                                         const size_t* msg_lengths,
                                                         const uint8_t* sigs64,
                                                         uint8_t* valid_out,
                                                         size_t n) {
#ifdef GUOMI_ENABLE_SM2
    if (!ws) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm2::verify_messages_batch_async(ws->ws, pubkeys64,
                                                               ids, id_offsets, id_lengths,
                                                               msgs, msg_offsets, msg_lengths,
                                                               sigs64, valid_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)pubkeys64; (void)ids; (void)id_offsets; (void)id_lengths;
    (void)msgs; (void)msg_offsets; (void)msg_lengths; (void)sigs64; (void)valid_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm2_verify_der_messages_batch(opensmx_workspace_t* ws,
                                                       const uint8_t* pubkeys64,
                                                       const uint8_t* ids,
                                                       const size_t* id_offsets,
                                                       const size_t* id_lengths,
                                                       const uint8_t* msgs,
                                                       const size_t* msg_offsets,
                                                       const size_t* msg_lengths,
                                                       const uint8_t* ders,
                                                       const size_t* der_offsets,
                                                       const size_t* der_lengths,
                                                       uint8_t* status_codes_out,
                                                       size_t n) {
#ifdef GUOMI_ENABLE_SM2
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm2::verify_der_messages_batch(ws->ws, pubkeys64,
                                                                 ids, id_offsets, id_lengths,
                                                                 msgs, msg_offsets, msg_lengths,
                                                                 ders, der_offsets, der_lengths,
                                                                 status_codes_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm2::verify_der_messages_batch(tmp, pubkeys64,
                                                             ids, id_offsets, id_lengths,
                                                             msgs, msg_offsets, msg_lengths,
                                                             ders, der_offsets, der_lengths,
                                                             status_codes_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)pubkeys64; (void)ids; (void)id_offsets; (void)id_lengths;
    (void)msgs; (void)msg_offsets; (void)msg_lengths; (void)ders; (void)der_offsets;
    (void)der_lengths; (void)status_codes_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

/* -------------------------------------------------------------------------- */
/* SM9 (GB/T 38635.2)                                                         */
/* -------------------------------------------------------------------------- */

opensmx_status_t opensmx_sm9_h1_batch(opensmx_workspace_t* ws,
                                      const uint8_t* ids,
                                      const size_t* id_offsets,
                                      const size_t* id_lengths,
                                      uint8_t hid,
                                      uint8_t* h1_32_out,
                                      size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm9::h1_batch(ws->ws, ids, id_offsets, id_lengths, hid, h1_32_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm9::h1_batch(tmp, ids, id_offsets, id_lengths, hid, h1_32_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)ids; (void)id_offsets; (void)id_lengths; (void)hid; (void)h1_32_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibs_master_pubkey(const uint8_t ks32[32],
                                               uint8_t ppubs129_out[129]) {
#ifdef GUOMI_ENABLE_SM9
    if (!ks32 || !ppubs129_out) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    if (!guomi::BackendSelector::is_available(guomi::BackendSelector::primary_gpu_backend())) return OPENSMX_ERR_NOT_AVAILABLE;
    return guomi::sm9::sm9_ibs_master_pubkey_cuda(ks32, ppubs129_out) ? OPENSMX_OK : OPENSMX_ERR_CUDA_RUNTIME;
    OPENSMX_C_GUARD_END
#else
    (void)ks32; (void)ppubs129_out;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibs_keygen_batch(const uint8_t ks32[32],
                                              const uint8_t* ids,
                                              const size_t* id_offsets,
                                              const size_t* id_lengths,
                                              uint8_t* dsa65_out,
                                              size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (n == 0) return OPENSMX_OK;
    if (!ks32 || !id_offsets || !id_lengths || !dsa65_out) return OPENSMX_ERR_INVALID_ARG;
    if (!guomi::BackendSelector::is_available(guomi::BackendSelector::primary_gpu_backend())) return OPENSMX_ERR_NOT_AVAILABLE;
    return guomi::sm9::sm9_ibs_keygen_batch_cuda(ks32, ids, id_offsets, id_lengths, dsa65_out, n)
           ? OPENSMX_OK : OPENSMX_ERR_CUDA_RUNTIME;
    OPENSMX_C_GUARD_END
#else
    (void)ks32; (void)ids; (void)id_offsets; (void)id_lengths; (void)dsa65_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibs_sign_batch(opensmx_workspace_t* ws,
                                            const uint8_t ppubs129[129],
                                            const uint8_t* dsa65_list,
                                            const uint8_t* msgs,
                                            const size_t* msg_offsets,
                                            const size_t* msg_lengths,
                                            uint8_t* h32_out,
                                            uint8_t* s65_out,
                                            size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm9::ibs_sign_batch(ws->ws, ppubs129, dsa65_list,
                                                      msgs, msg_offsets, msg_lengths,
                                                      h32_out, s65_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm9::ibs_sign_batch(tmp, ppubs129, dsa65_list,
                                                  msgs, msg_offsets, msg_lengths,
                                                  h32_out, s65_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)ppubs129; (void)dsa65_list; (void)msgs; (void)msg_offsets; (void)msg_lengths;
    (void)h32_out; (void)s65_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibs_verify_batch(opensmx_workspace_t* ws,
                                              const uint8_t ppubs129[129],
                                              const uint8_t* ids,
                                              const size_t* id_offsets,
                                              const size_t* id_lengths,
                                              const uint8_t* msgs,
                                              const size_t* msg_offsets,
                                              const size_t* msg_lengths,
                                              const uint8_t* h32_list,
                                              const uint8_t* s65_list,
                                              uint8_t* valid_out,
                                              size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm9::ibs_verify_batch(ws->ws, ppubs129,
                                                        ids, id_offsets, id_lengths,
                                                        msgs, msg_offsets, msg_lengths,
                                                        h32_list, s65_list, valid_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm9::ibs_verify_batch(tmp, ppubs129,
                                                    ids, id_offsets, id_lengths,
                                                    msgs, msg_offsets, msg_lengths,
                                                    h32_list, s65_list, valid_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)ppubs129; (void)ids; (void)id_offsets; (void)id_lengths;
    (void)msgs; (void)msg_offsets; (void)msg_lengths; (void)h32_list; (void)s65_list;
    (void)valid_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibs_verify_batch_async(opensmx_workspace_t* ws,
                                                    const uint8_t ppubs129[129],
                                                    const uint8_t* ids,
                                                    const size_t* id_offsets,
                                                    const size_t* id_lengths,
                                                    const uint8_t* msgs,
                                                    const size_t* msg_offsets,
                                                    const size_t* msg_lengths,
                                                    const uint8_t* h32_list,
                                                    const uint8_t* s65_list,
                                                    uint8_t* valid_out,
                                                    size_t n) {
#ifdef GUOMI_ENABLE_SM9
    if (!ws) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    return to_c_status(guomi::sm9::ibs_verify_batch_async(ws->ws, ppubs129,
                                                          ids, id_offsets, id_lengths,
                                                          msgs, msg_offsets, msg_lengths,
                                                          h32_list, s65_list, valid_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)ppubs129; (void)ids; (void)id_offsets; (void)id_lengths;
    (void)msgs; (void)msg_offsets; (void)msg_lengths; (void)h32_list; (void)s65_list;
    (void)valid_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibe_master_pubkey(const uint8_t ke32[32],
                                               uint8_t ppube65_out[65]) {
#ifdef GUOMI_ENABLE_SM9
    if (!ke32 || !ppube65_out) return OPENSMX_ERR_INVALID_ARG;
    OPENSMX_C_GUARD_BEGIN
    if (!guomi::BackendSelector::is_available(guomi::BackendSelector::primary_gpu_backend())) return OPENSMX_ERR_NOT_AVAILABLE;
    return guomi::sm9::sm9_ibe_master_pubkey_cuda(ke32, ppube65_out) ? OPENSMX_OK : OPENSMX_ERR_CUDA_RUNTIME;
    OPENSMX_C_GUARD_END
#else
    (void)ke32; (void)ppube65_out;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibe_keygen_batch(const uint8_t ke32[32],
                                              const uint8_t* ids,
                                              const size_t* id_offsets,
                                              const size_t* id_lengths,
                                              uint8_t* deb129_out,
                                              size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (n == 0) return OPENSMX_OK;
    if (!ke32 || !id_offsets || !id_lengths || !deb129_out) return OPENSMX_ERR_INVALID_ARG;
    if (!guomi::BackendSelector::is_available(guomi::BackendSelector::primary_gpu_backend())) return OPENSMX_ERR_NOT_AVAILABLE;
    return guomi::sm9::sm9_ibe_keygen_batch_cuda(ke32, ids, id_offsets, id_lengths, deb129_out, n)
           ? OPENSMX_OK : OPENSMX_ERR_CUDA_RUNTIME;
    OPENSMX_C_GUARD_END
#else
    (void)ke32; (void)ids; (void)id_offsets; (void)id_lengths; (void)deb129_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibe_kem_encap_batch(opensmx_workspace_t* ws,
                                                 const uint8_t ppube65[65],
                                                 const uint8_t* ids,
                                                 const size_t* id_offsets,
                                                 const size_t* id_lengths,
                                                 size_t klen,
                                                 uint8_t* c65_out,
                                                 uint8_t* key_out,
                                                 size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm9::ibe_kem_encap_batch(ws->ws, ppube65, ids, id_offsets, id_lengths,
                                                           klen, c65_out, key_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm9::ibe_kem_encap_batch(tmp, ppube65, ids, id_offsets, id_lengths,
                                                       klen, c65_out, key_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)ppube65; (void)ids; (void)id_offsets; (void)id_lengths;
    (void)klen; (void)c65_out; (void)key_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ibe_kem_decap_batch(opensmx_workspace_t* ws,
                                                 const uint8_t* deb129_list,
                                                 const uint8_t* ids,
                                                 const size_t* id_offsets,
                                                 const size_t* id_lengths,
                                                 const uint8_t* c65_list,
                                                 size_t klen,
                                                 uint8_t* key_out,
                                                 size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (ws) {
        return to_c_status(guomi::sm9::ibe_kem_decap_batch(ws->ws, deb129_list, ids, id_offsets, id_lengths,
                                                           c65_list, klen, key_out, n));
    }
    guomi::GpuWorkspace tmp;
    return to_c_status(guomi::sm9::ibe_kem_decap_batch(tmp, deb129_list, ids, id_offsets, id_lengths,
                                                       c65_list, klen, key_out, n));
    OPENSMX_C_GUARD_END
#else
    (void)ws; (void)deb129_list; (void)ids; (void)id_offsets; (void)id_lengths;
    (void)c65_list; (void)klen; (void)key_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ka_keygen_batch(const uint8_t ke32[32],
                                             const uint8_t* ids,
                                             const size_t* id_offsets,
                                             const size_t* id_lengths,
                                             uint8_t* de129_out,
                                             size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (n == 0) return OPENSMX_OK;
    if (!ke32 || !id_offsets || !id_lengths || !de129_out) return OPENSMX_ERR_INVALID_ARG;
    if (!guomi::BackendSelector::is_available(guomi::BackendSelector::primary_gpu_backend())) return OPENSMX_ERR_NOT_AVAILABLE;
    return guomi::sm9::sm9_ka_keygen_batch_cuda(ke32, ids, id_offsets, id_lengths, de129_out, n)
           ? OPENSMX_OK : OPENSMX_ERR_CUDA_RUNTIME;
    OPENSMX_C_GUARD_END
#else
    (void)ke32; (void)ids; (void)id_offsets; (void)id_lengths; (void)de129_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ka_msg_exchange_batch(const uint8_t ppube65[65],
                                                   const uint8_t* peer_ids,
                                                   const size_t* peer_id_offsets,
                                                   const size_t* peer_id_lengths,
                                                   const uint8_t* r32_list,
                                                   uint8_t* r_pt65_out,
                                                   size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (n == 0) return OPENSMX_OK;
    if (!ppube65 || !peer_id_offsets || !peer_id_lengths || !r32_list || !r_pt65_out) {
        return OPENSMX_ERR_INVALID_ARG;
    }
    if (!guomi::BackendSelector::is_available(guomi::BackendSelector::primary_gpu_backend())) return OPENSMX_ERR_NOT_AVAILABLE;
    return guomi::sm9::sm9_ka_msg_exchange_batch_cuda(ppube65, peer_ids, peer_id_offsets, peer_id_lengths,
                                                     r32_list, r_pt65_out, n)
           ? OPENSMX_OK : OPENSMX_ERR_CUDA_RUNTIME;
    OPENSMX_C_GUARD_END
#else
    (void)ppube65; (void)peer_ids; (void)peer_id_offsets; (void)peer_id_lengths;
    (void)r32_list; (void)r_pt65_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

opensmx_status_t opensmx_sm9_ka_session_key_batch(int32_t is_initiator,
                                                  const uint8_t ppube65[65],
                                                  const uint8_t* self_de129_list,
                                                  const uint8_t* self_r32_list,
                                                  const uint8_t* self_R65_list,
                                                  const uint8_t* peer_R65_list,
                                                  const uint8_t* self_ids,
                                                  const size_t* self_id_offsets,
                                                  const size_t* self_id_lengths,
                                                  const uint8_t* peer_ids,
                                                  const size_t* peer_id_offsets,
                                                  const size_t* peer_id_lengths,
                                                  size_t klen,
                                                  uint8_t* sk_out,
                                                  size_t n) {
#ifdef GUOMI_ENABLE_SM9
    OPENSMX_C_GUARD_BEGIN
    if (n == 0) return OPENSMX_OK;
    if (!ppube65 || !self_de129_list || !self_r32_list || !self_R65_list || !peer_R65_list ||
        !self_id_offsets || !self_id_lengths || !peer_id_offsets || !peer_id_lengths ||
        klen == 0 || !sk_out) {
        return OPENSMX_ERR_INVALID_ARG;
    }
    if (!guomi::BackendSelector::is_available(guomi::BackendSelector::primary_gpu_backend())) return OPENSMX_ERR_NOT_AVAILABLE;
    return guomi::sm9::sm9_ka_session_key_batch_cuda(is_initiator != 0, ppube65,
                                                     self_de129_list, self_r32_list,
                                                     self_R65_list, peer_R65_list,
                                                     self_ids, self_id_offsets, self_id_lengths,
                                                     peer_ids, peer_id_offsets, peer_id_lengths,
                                                     klen, sk_out, n)
           ? OPENSMX_OK : OPENSMX_ERR_CUDA_RUNTIME;
    OPENSMX_C_GUARD_END
#else
    (void)is_initiator; (void)ppube65; (void)self_de129_list; (void)self_r32_list;
    (void)self_R65_list; (void)peer_R65_list; (void)self_ids; (void)self_id_offsets;
    (void)self_id_lengths; (void)peer_ids; (void)peer_id_offsets; (void)peer_id_lengths;
    (void)klen; (void)sk_out; (void)n;
    return OPENSMX_ERR_NOT_SUPPORTED;
#endif
}

} /* extern "C" */
