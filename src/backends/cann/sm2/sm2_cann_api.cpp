#include "guomi_gpu/sm2.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include "backends/cann/cann_runtime.h"
#include "backends/cann/sm2/sm2_cann_internal.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace guomi {
namespace sm2 {

// Lazy-initialized 32 MiB L2-resident w=16 fixed-base table for SM2 generator G
const void* sm2_cann_get_w16_table() {
    static std::once_flag once;
    static void* d_tbl = nullptr;
    std::call_once(once, []() {
        if (!cann::ensure_init()) return;
        void* p = nullptr;
        if (aclrtMalloc(&p, SM2_CANN_TBL_BYTES, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return;
        aclrtStream s = nullptr;
        if (aclrtCreateStream(&s) != ACL_SUCCESS) { aclrtFree(p); return; }
        launch_sm2_build_w16_table(p, s);
        if (aclrtSynchronizeStream(s) != ACL_SUCCESS) {
            aclrtDestroyStream(s); aclrtFree(p); return;
        }
        aclrtDestroyStream(s);
        d_tbl = p;
    });
    return d_tbl;
}

static bool sm2_sample_csprng_scalars(uint8_t* dst, size_t count) {
    static const uint8_t SM2_N_BE[32] = {
        0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
        0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x23
    };
    auto valid_scalar = [&](const uint8_t s[32]) -> bool {
        uint8_t nz = 0;
        for (int i = 0; i < 32; ++i) nz |= s[i];
        if (nz == 0u) return false;
        return std::memcmp(s, SM2_N_BE, 32) < 0;
    };
    if (!fill_csprng_bytes(dst, count * 32u)) return false;
    for (size_t i = 0; i < count; ++i) {
        uint8_t* s = dst + i * 32u;
        int guard = 0;
        while (!valid_scalar(s)) {
            if (++guard > 32 || !fill_csprng_bytes(s, 32u)) return false;
        }
    }
    return true;
}

static Status sm2_span_end_status(const size_t* offs, const size_t* lens, size_t n,
                                  const uint8_t* buf, size_t max_single_len, size_t& out_bytes) {
    out_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        if (max_single_len > 0 && lens[i] > max_single_len) return Status::InvalidArg;
        if (lens[i] > 0) {
            if (!buf) return Status::InvalidArg;
            if (offs[i] > SIZE_MAX - lens[i]) return Status::Overflow;
            size_t e = offs[i] + lens[i];
            if (e > out_bytes) out_bytes = e;
        }
    }
    return Status::Ok;
}

static bool sm2_span_end_checked(const size_t* offs, const size_t* lens, size_t n,
                                 const uint8_t* buf, size_t max_single_len, size_t& out_bytes) {
    return sm2_span_end_status(offs, lens, n, buf, max_single_len, out_bytes) == Status::Ok;
}

static size_t sm2_l2_ws_bytes(uint32_t cores, uint32_t slots) {
    return (size_t)cores * (size_t)slots * (size_t)SM2_CANN_FP_ELEMS * sizeof(int32_t);
}

static uint32_t sm2_active_cores() {
    uint32_t c = (uint32_t)cann::aiv_core_count();
    return (c > 0u) ? c : 48u;
}

// ============================================================================
// Standalone Host-Callable SM2 APIs (*_cuda names kept for OpenSMX ABI compat)
// ============================================================================
bool pubkey_from_privkey_cuda(const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n) {
    if (n == 0) return true;
    if (!privkeys32 || !pubkeys64_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    const void* tbl = sm2_cann_get_w16_table();
    if (!tbl) return false;
    uint32_t cores = sm2_active_cores();
    uint32_t blk = (n / 512u == 0u) ? 1u : (uint32_t)std::min<size_t>(n / 512u, cores);

    cann::CannBuffer<uint8_t> d_priv(true), d_pub, d_l2;
    cann::CannBuffer<int32_t> d_err;
    if (d_priv.alloc(n * 32u) != ACL_SUCCESS || d_pub.alloc(n * 64u) != ACL_SUCCESS ||
        d_err.alloc((size_t)blk * 16u) != ACL_SUCCESS ||
        d_l2.alloc(sm2_l2_ws_bytes(blk, SM2_CANN_L2_SLOTS_FIX)) != ACL_SUCCESS) return false;

    aclrtStream s = nullptr;
    if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    bool ok = false;
    if (aclrtMemsetAsync(d_err.get(), (size_t)blk * 16u * sizeof(int32_t), 0,
                         (size_t)blk * 16u * sizeof(int32_t), s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_priv.get(), n * 32u, privkeys32, n * 32u, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS) {
        launch_sm2_pubkey_api_cann(d_priv.get(), d_pub.get(), d_err.get(), tbl, d_l2.get(), n, cores, s);
        std::vector<int32_t> h_err((size_t)blk * 16u, 0);
        if (aclrtMemcpyAsync(h_err.data(), h_err.size() * sizeof(int32_t), d_err.get(),
                             h_err.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, s) == ACL_SUCCESS &&
            aclrtSynchronizeStream(s) == ACL_SUCCESS) {
            bool any_err = false;
            for (uint32_t b = 0; b < blk; ++b) if (h_err[(size_t)b * 16u] != 0) any_err = true;
            if (!any_err &&
                aclrtMemcpy(pubkeys64_out, n * 64u, d_pub.get(), n * 64u, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
                ok = true;
            }
        }
    }
    aclrtDestroyStream(s);
    return ok;
}

static bool sm2_sign_device_digests(const uint8_t* privkeys32, const uint8_t* d_dgst,
                                    uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32) {
    if (n > SIZE_MAX / 64u) return false;
    const void* tbl = sm2_cann_get_w16_table();
    if (!tbl) return false;
    uint32_t cores = sm2_active_cores();
    uint32_t blk = (n / 512u == 0u) ? 1u : (uint32_t)std::min<size_t>(n / 512u, cores);

    SecureByteVector h_k(n * 32u);
    if (optional_k32) std::memcpy(h_k.data(), optional_k32, n * 32u);
    else if (!sm2_sample_csprng_scalars(h_k.data(), n)) return false;

    cann::CannBuffer<uint8_t> d_priv(true), d_k(true), d_sig, d_retry, d_l2;
    if (d_priv.alloc(n * 32u) != ACL_SUCCESS || d_k.alloc(n * 32u) != ACL_SUCCESS ||
        d_sig.alloc(n * 64u) != ACL_SUCCESS || d_retry.alloc(n) != ACL_SUCCESS ||
        d_l2.alloc(sm2_l2_ws_bytes(blk, SM2_CANN_L2_SLOTS_FIX)) != ACL_SUCCESS) return false;

    aclrtStream s = nullptr;
    if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    std::vector<uint8_t> h_retry(n, 1u);
    bool all_ok = false;
    if (aclrtMemcpyAsync(d_priv.get(), n * 32u, privkeys32, n * 32u, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_retry.get(), n, h_retry.data(), n, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            if (aclrtMemcpyAsync(d_k.get(), n * 32u, h_k.data(), n * 32u, ACL_MEMCPY_HOST_TO_DEVICE, s) != ACL_SUCCESS) break;
            launch_sm2_sign_api_cann(d_priv.get(), d_dgst, d_k.get(), d_sig.get(), d_retry.get(),
                                     tbl, d_l2.get(), n, cores, s);
            if (aclrtMemcpyAsync(h_retry.data(), n, d_retry.get(), n, ACL_MEMCPY_DEVICE_TO_HOST, s) != ACL_SUCCESS ||
                aclrtSynchronizeStream(s) != ACL_SUCCESS) break;
            bool any_retry = false, hard_err = false;
            for (size_t i = 0; i < n; ++i) {
                if (h_retry[i] == 2u) { hard_err = true; break; }
                if (h_retry[i] != 0u) {
                    any_retry = true;
                    if (optional_k32) break;
                    if (!sm2_sample_csprng_scalars(h_k.data() + i * 32u, 1)) { hard_err = true; break; }
                }
            }
            if (hard_err) break;
            if (!any_retry) { all_ok = true; break; }
            if (optional_k32) break;
        }
        if (all_ok) {
            if (aclrtMemcpy(sigs64_out, n * 64u, d_sig.get(), n * 64u, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
                all_ok = false;
        }
    }
    aclrtDestroyStream(s);
    h_k.wipe();
    return all_ok;
}

bool sign_digests_batch_cuda(const uint8_t* privkeys32, const uint8_t* digests32,
                             uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32) {
    if (n == 0) return true;
    if (!privkeys32 || !digests32 || !sigs64_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    if (!cann::ensure_init()) return false;
    cann::CannBuffer<uint8_t> d_dgst;
    if (d_dgst.alloc(n * 32u) != ACL_SUCCESS) return false;
    if (aclrtMemcpy(d_dgst.get(), n * 32u, digests32, n * 32u, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) return false;
    return sm2_sign_device_digests(privkeys32, d_dgst.get(), sigs64_out, n, optional_k32);
}

bool verify_digests_batch_cuda(const uint8_t* pubkeys64, const uint8_t* digests32,
                               const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    if (!pubkeys64 || !digests32 || !sigs64 || !valid_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    const void* tbl = sm2_cann_get_w16_table();
    if (!tbl) return false;
    uint32_t cores = sm2_active_cores();
    uint32_t blk = (n / 512u == 0u) ? 1u : (uint32_t)std::min<size_t>(n / 512u, cores);

    cann::CannBuffer<uint8_t> d_pub, d_dgst, d_sig, d_ok, d_l2;
    if (d_pub.alloc(n * 64u) != ACL_SUCCESS || d_dgst.alloc(n * 32u) != ACL_SUCCESS ||
        d_sig.alloc(n * 64u) != ACL_SUCCESS || d_ok.alloc(n) != ACL_SUCCESS ||
        d_l2.alloc(sm2_l2_ws_bytes(blk, SM2_CANN_L2_SLOTS_UNK)) != ACL_SUCCESS) return false;

    aclrtStream s = nullptr;
    if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    bool ok = false;
    if (aclrtMemcpyAsync(d_pub.get(),  n * 64u, pubkeys64, n * 64u, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_dgst.get(), n * 32u, digests32, n * 32u, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_sig.get(),  n * 64u, sigs64,    n * 64u, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS) {
        launch_sm2_verify_api_cann(d_pub.get(), d_dgst.get(), d_sig.get(), d_ok.get(), tbl, d_l2.get(), n, cores, s);
        if (aclrtMemcpyAsync(valid_out, n, d_ok.get(), n, ACL_MEMCPY_DEVICE_TO_HOST, s) == ACL_SUCCESS &&
            aclrtSynchronizeStream(s) == ACL_SUCCESS) {
            ok = true;
        }
    }
    aclrtDestroyStream(s);
    return ok;
}

bool sign_messages_batch_cuda(const uint8_t* privkeys32, const uint8_t* pubkeys64,
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              uint8_t* sigs64_out, size_t n) {
    if (n == 0) return true;
    if (!privkeys32 || !pubkeys64 || !sigs64_out || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths) return false;
    if (n > SIZE_MAX / 64u || n > SIZE_MAX / sizeof(size_t)) return false;
    size_t id_bytes = 0, msg_bytes = 0;
    if (!sm2_span_end_checked(id_offsets, id_lengths, n, ids, 8191u, id_bytes)) return false;
    if (!sm2_span_end_checked(msg_offsets, msg_lengths, n, msgs, (1ULL << 61) - 64u, msg_bytes)) return false;
    if (!cann::ensure_init()) return false;

    cann::CannBuffer<uint8_t> d_pub, d_ids, d_msgs, d_dgst;
    cann::CannBuffer<size_t> d_ioff, d_ilen, d_moff, d_mlen;
    if (d_pub.alloc(n * 64u) != ACL_SUCCESS || d_dgst.alloc(n * 32u) != ACL_SUCCESS ||
        d_ioff.alloc(n) != ACL_SUCCESS || d_ilen.alloc(n) != ACL_SUCCESS ||
        d_moff.alloc(n) != ACL_SUCCESS || d_mlen.alloc(n) != ACL_SUCCESS) return false;
    if (id_bytes > 0 && d_ids.alloc(id_bytes) != ACL_SUCCESS) return false;
    if (msg_bytes > 0 && d_msgs.alloc(msg_bytes) != ACL_SUCCESS) return false;

    aclrtStream s = nullptr;
    if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    bool prep_ok =
        aclrtMemcpyAsync(d_pub.get(),  n * 64u, pubkeys64, n * 64u, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        (id_bytes == 0 || aclrtMemcpyAsync(d_ids.get(), id_bytes, ids, id_bytes, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS) &&
        (msg_bytes == 0 || aclrtMemcpyAsync(d_msgs.get(), msg_bytes, msgs, msg_bytes, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS) &&
        aclrtMemcpyAsync(d_ioff.get(), n * sizeof(size_t), id_offsets,  n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_ilen.get(), n * sizeof(size_t), id_lengths,  n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_moff.get(), n * sizeof(size_t), msg_offsets, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_mlen.get(), n * sizeof(size_t), msg_lengths, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS;
    if (prep_ok) {
        launch_sm2_msg_digest_cann(d_pub.get(), d_ids.get(), d_ioff.get(), d_ilen.get(),
                                   d_msgs.get(), d_moff.get(), d_mlen.get(), d_dgst.get(),
                                   n, sm2_active_cores(), s);
        prep_ok = (aclrtSynchronizeStream(s) == ACL_SUCCESS);
    }
    aclrtDestroyStream(s);
    if (!prep_ok) return false;
    return sm2_sign_device_digests(privkeys32, d_dgst.get(), sigs64_out, n, nullptr);
}

bool verify_messages_batch_cuda(const uint8_t* pubkeys64,
                                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    if (!pubkeys64 || !sigs64 || !valid_out || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths) return false;
    if (n > SIZE_MAX / 64u || n > SIZE_MAX / sizeof(size_t)) return false;
    size_t id_bytes = 0, msg_bytes = 0;
    if (!sm2_span_end_checked(id_offsets, id_lengths, n, ids, 8191u, id_bytes)) return false;
    if (!sm2_span_end_checked(msg_offsets, msg_lengths, n, msgs, (1ULL << 61) - 64u, msg_bytes)) return false;
    const void* tbl = sm2_cann_get_w16_table();
    if (!tbl) return false;
    uint32_t cores = sm2_active_cores();
    uint32_t blk = (n / 512u == 0u) ? 1u : (uint32_t)std::min<size_t>(n / 512u, cores);

    cann::CannBuffer<uint8_t> d_pub, d_ids, d_msgs, d_dgst, d_sig, d_ok, d_l2;
    cann::CannBuffer<size_t> d_ioff, d_ilen, d_moff, d_mlen;
    if (d_pub.alloc(n * 64u) != ACL_SUCCESS || d_sig.alloc(n * 64u) != ACL_SUCCESS ||
        d_dgst.alloc(n * 32u) != ACL_SUCCESS || d_ok.alloc(n) != ACL_SUCCESS ||
        d_ioff.alloc(n) != ACL_SUCCESS || d_ilen.alloc(n) != ACL_SUCCESS ||
        d_moff.alloc(n) != ACL_SUCCESS || d_mlen.alloc(n) != ACL_SUCCESS ||
        d_l2.alloc(sm2_l2_ws_bytes(blk, SM2_CANN_L2_SLOTS_UNK)) != ACL_SUCCESS) return false;
    if (id_bytes > 0 && d_ids.alloc(id_bytes) != ACL_SUCCESS) return false;
    if (msg_bytes > 0 && d_msgs.alloc(msg_bytes) != ACL_SUCCESS) return false;

    aclrtStream s = nullptr;
    if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    bool ok = false;
    if (aclrtMemcpyAsync(d_pub.get(),  n * 64u, pubkeys64, n * 64u, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_sig.get(),  n * 64u, sigs64,    n * 64u, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        (id_bytes == 0 || aclrtMemcpyAsync(d_ids.get(), id_bytes, ids, id_bytes, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS) &&
        (msg_bytes == 0 || aclrtMemcpyAsync(d_msgs.get(), msg_bytes, msgs, msg_bytes, ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS) &&
        aclrtMemcpyAsync(d_ioff.get(), n * sizeof(size_t), id_offsets,  n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_ilen.get(), n * sizeof(size_t), id_lengths,  n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_moff.get(), n * sizeof(size_t), msg_offsets, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS &&
        aclrtMemcpyAsync(d_mlen.get(), n * sizeof(size_t), msg_lengths, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, s) == ACL_SUCCESS) {
        launch_sm2_msg_digest_cann(d_pub.get(), d_ids.get(), d_ioff.get(), d_ilen.get(),
                                   d_msgs.get(), d_moff.get(), d_mlen.get(), d_dgst.get(), n, cores, s);
        launch_sm2_verify_api_cann(d_pub.get(), d_dgst.get(), d_sig.get(), d_ok.get(), tbl, d_l2.get(), n, cores, s);
        if (aclrtMemcpyAsync(valid_out, n, d_ok.get(), n, ACL_MEMCPY_DEVICE_TO_HOST, s) == ACL_SUCCESS &&
            aclrtSynchronizeStream(s) == ACL_SUCCESS) {
            ok = true;
        }
    }
    aclrtDestroyStream(s);
    return ok;
}

// ============================================================================
// v13.1 Reusable-Workspace & Async Stream SM2 APIs (Zero Per-Call Malloc!)
// ============================================================================
Status pubkey_from_privkey(GpuWorkspace& ws, const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!privkeys32 || !pubkeys64_out) return Status::InvalidArg;
    if (n > SIZE_MAX / 64u) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    const void* tbl = sm2_cann_get_w16_table();
    if (!tbl) return Status::NotAvailable;

    auto* impl = ws.impl();
    aclrtStream stream = impl->stream;
    uint32_t cores = sm2_active_cores();
    uint32_t blk = (n / 512u == 0u) ? 1u : (uint32_t)std::min<size_t>(n / 512u, cores);
    size_t l2_bytes = sm2_l2_ws_bytes(blk, SM2_CANN_L2_SLOTS_FIX);

    Status ast = impl->ensure_secret_arena(GpuWorkspace::Impl::align256(n * 32u));
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_dev_arena(GpuWorkspace::Impl::align256(n * 64u)
                               + GpuWorkspace::Impl::align256((size_t)blk * 16u * sizeof(int32_t))
                               + GpuWorkspace::Impl::align256(l2_bytes));
    if (ast != Status::Ok) return ast;

    impl->begin_secret_frame();
    impl->begin_dev_frame();
    uint8_t* d_priv = impl->bump_secret<uint8_t>(n * 32u);
    uint8_t* d_pub  = impl->bump_dev<uint8_t>(n * 64u);
    int32_t* d_err  = impl->bump_dev<int32_t>((size_t)blk * 16u);
    uint8_t* d_l2   = impl->bump_dev<uint8_t>(l2_bytes);

    aclError err = aclrtMemsetAsync(d_err, (size_t)blk * 16u * sizeof(int32_t), 0,
                                    (size_t)blk * 16u * sizeof(int32_t), stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_priv, n * 32u, privkeys32, n * 32u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) {
        impl->scrub_secret_async();
        impl->last_st = cann::err_to_status(err);
        return impl->last_st;
    }

    launch_sm2_pubkey_api_cann(d_priv, d_pub, d_err, tbl, d_l2, n, cores, stream);
    std::vector<int32_t> h_err((size_t)blk * 16u, 0);
    err = aclrtMemcpyAsync(h_err.data(), h_err.size() * sizeof(int32_t), d_err,
                           h_err.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
    impl->scrub_secret_async();
    if (err != ACL_SUCCESS) {
        impl->last_st = cann::err_to_status(err);
        return impl->last_st;
    }
    for (uint32_t b = 0; b < blk; ++b) {
        if (h_err[(size_t)b * 16u] != 0) {
            impl->last_st = Status::InvalidArg;
            return Status::InvalidArg;
        }
    }
    err = aclrtMemcpyAsync(pubkeys64_out, n * 64u, d_pub, n * 64u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
    impl->last_st = cann::err_to_status(err);
    return impl->last_st;
}

Status sign_messages_batch(GpuWorkspace& ws,
                           const uint8_t* privkeys32, const uint8_t* pubkeys64,
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                           uint8_t* sigs64_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!privkeys32 || !pubkeys64 || !sigs64_out || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths)
        return Status::InvalidArg;
    if (n > SIZE_MAX / 64u || n > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    const void* tbl = sm2_cann_get_w16_table();
    if (!tbl) return Status::NotAvailable;

    size_t id_bytes = 0, msg_bytes = 0;
    Status sst = sm2_span_end_status(id_offsets, id_lengths, n, ids, 8191u, id_bytes);
    if (sst != Status::Ok) return sst;
    sst = sm2_span_end_status(msg_offsets, msg_lengths, n, msgs, (1ULL << 61) - 64u, msg_bytes);
    if (sst != Status::Ok) return sst;

    SecureByteVector h_k(n * 32u);
    if (!sm2_sample_csprng_scalars(h_k.data(), n)) return Status::RngFailed;

    auto* impl = ws.impl();
    aclrtStream stream = impl->stream;
    uint32_t cores = sm2_active_cores();
    uint32_t blk = (n / 512u == 0u) ? 1u : (uint32_t)std::min<size_t>(n / 512u, cores);
    size_t l2_bytes = sm2_l2_ws_bytes(blk, SM2_CANN_L2_SLOTS_FIX);
    const size_t off_bytes = n * sizeof(size_t);
    const size_t dev_need = GpuWorkspace::Impl::align256(n * 64u) * 2u
                          + GpuWorkspace::Impl::align256(n * 32u)
                          + GpuWorkspace::Impl::align256(n)
                          + GpuWorkspace::Impl::align256(id_bytes)
                          + GpuWorkspace::Impl::align256(msg_bytes)
                          + GpuWorkspace::Impl::align256(off_bytes) * 4u
                          + GpuWorkspace::Impl::align256(l2_bytes);
    const size_t sec_need = GpuWorkspace::Impl::align256(n * 32u) * 2u;

    Status ast = impl->ensure_dev_arena(dev_need);
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_secret_arena(sec_need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_pub   = impl->bump_dev<uint8_t>(n * 64u);
    uint8_t* d_sig   = impl->bump_dev<uint8_t>(n * 64u);
    uint8_t* d_dgst  = impl->bump_dev<uint8_t>(n * 32u);
    uint8_t* d_retry = impl->bump_dev<uint8_t>(n);
    uint8_t* d_ids   = (id_bytes > 0)  ? impl->bump_dev<uint8_t>(id_bytes)  : nullptr;
    uint8_t* d_msgs  = (msg_bytes > 0) ? impl->bump_dev<uint8_t>(msg_bytes) : nullptr;
    size_t*  d_ioff  = impl->bump_dev<size_t>(n);
    size_t*  d_ilen  = impl->bump_dev<size_t>(n);
    size_t*  d_moff  = impl->bump_dev<size_t>(n);
    size_t*  d_mlen  = impl->bump_dev<size_t>(n);
    uint8_t* d_l2    = impl->bump_dev<uint8_t>(l2_bytes);
    uint8_t* d_priv  = impl->bump_secret<uint8_t>(n * 32u);
    uint8_t* d_k     = impl->bump_secret<uint8_t>(n * 32u);

    auto fail_acl = [&](aclError e) -> Status {
        impl->scrub_secret_async();
        h_k.wipe();
        impl->last_st = cann::err_to_status(e);
        return impl->last_st;
    };

    std::vector<uint8_t> h_retry(n, 1u);
    aclError err = aclrtMemcpyAsync(d_pub, n * 64u, pubkeys64, n * 64u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS && id_bytes > 0)  err = aclrtMemcpyAsync(d_ids,  id_bytes,  ids,  id_bytes,  ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS && msg_bytes > 0) err = aclrtMemcpyAsync(d_msgs, msg_bytes, msgs, msg_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_ioff, off_bytes, id_offsets,  off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_ilen, off_bytes, id_lengths,  off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_moff, off_bytes, msg_offsets, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_mlen, off_bytes, msg_lengths, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_priv, n * 32u,   privkeys32,  n * 32u,   ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_retry, n, h_retry.data(), n, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return fail_acl(err);

    launch_sm2_msg_digest_cann(d_pub, d_ids, d_ioff, d_ilen, d_msgs, d_moff, d_mlen, d_dgst, n, cores, stream);

    Status res_st = Status::VerifyFailed;
    for (int attempt = 0; attempt < 8; ++attempt) {
        err = aclrtMemcpyAsync(d_k, n * 32u, h_k.data(), n * 32u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
        launch_sm2_sign_api_cann(d_priv, d_dgst, d_k, d_sig, d_retry, tbl, d_l2, n, cores, stream);
        err = aclrtMemcpyAsync(h_retry.data(), n, d_retry, n, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return fail_acl(err);

        bool any_retry = false, hard_err = false, rng_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_retry[i] == 2u) { hard_err = true; break; }
            if (h_retry[i] != 0u) {
                any_retry = true;
                if (!sm2_sample_csprng_scalars(h_k.data() + i * 32u, 1)) { rng_err = true; break; }
            }
        }
        if (hard_err) { res_st = Status::InvalidArg; break; }
        if (rng_err)  { res_st = Status::RngFailed;  break; }
        if (!any_retry) { res_st = Status::Ok; break; }
    }
    if (res_st == Status::Ok) {
        err = aclrtMemcpyAsync(sigs64_out, n * 64u, d_sig, n * 64u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
    }
    impl->scrub_secret_async();
    h_k.wipe();
    impl->last_st = res_st;
    return res_st;
}

Status verify_messages_batch_async(GpuWorkspace& ws,
                                   const uint8_t* pubkeys64,
                                   const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                   const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                   const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!pubkeys64 || !sigs64 || !valid_out || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths)
        return Status::InvalidArg;
    if (n > SIZE_MAX / 64u || n > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    const void* tbl = sm2_cann_get_w16_table();
    if (!tbl) return Status::NotAvailable;

    size_t id_bytes = 0, msg_bytes = 0;
    Status sst = sm2_span_end_status(id_offsets, id_lengths, n, ids, 8191u, id_bytes);
    if (sst != Status::Ok) return sst;
    sst = sm2_span_end_status(msg_offsets, msg_lengths, n, msgs, (1ULL << 61) - 64u, msg_bytes);
    if (sst != Status::Ok) return sst;

    auto* impl = ws.impl();
    uint32_t cores = sm2_active_cores();
    uint32_t blk = (n / 512u == 0u) ? 1u : (uint32_t)std::min<size_t>(n / 512u, cores);
    size_t l2_bytes = sm2_l2_ws_bytes(blk, SM2_CANN_L2_SLOTS_UNK);
    const size_t off_bytes = n * sizeof(size_t);
    const size_t need = GpuWorkspace::Impl::align256(n * 64u) * 2u
                      + GpuWorkspace::Impl::align256(n * 32u)
                      + GpuWorkspace::Impl::align256(n)
                      + GpuWorkspace::Impl::align256(id_bytes)
                      + GpuWorkspace::Impl::align256(msg_bytes)
                      + GpuWorkspace::Impl::align256(off_bytes) * 4u
                      + GpuWorkspace::Impl::align256(l2_bytes);
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_pub  = impl->bump_dev<uint8_t>(n * 64u);
    uint8_t* d_sig  = impl->bump_dev<uint8_t>(n * 64u);
    uint8_t* d_dgst = impl->bump_dev<uint8_t>(n * 32u);
    uint8_t* d_ok   = impl->bump_dev<uint8_t>(n);
    uint8_t* d_ids  = (id_bytes > 0)  ? impl->bump_dev<uint8_t>(id_bytes)  : nullptr;
    uint8_t* d_msgs = (msg_bytes > 0) ? impl->bump_dev<uint8_t>(msg_bytes) : nullptr;
    size_t*  d_ioff = impl->bump_dev<size_t>(n);
    size_t*  d_ilen = impl->bump_dev<size_t>(n);
    size_t*  d_moff = impl->bump_dev<size_t>(n);
    size_t*  d_mlen = impl->bump_dev<size_t>(n);
    uint8_t* d_l2   = impl->bump_dev<uint8_t>(l2_bytes);

    aclrtStream stream = impl->stream;
    aclError err = aclrtMemcpyAsync(d_pub, n * 64u, pubkeys64, n * 64u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_sig, n * 64u, sigs64, n * 64u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS && id_bytes > 0)  err = aclrtMemcpyAsync(d_ids,  id_bytes,  ids,  id_bytes,  ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS && msg_bytes > 0) err = aclrtMemcpyAsync(d_msgs, msg_bytes, msgs, msg_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_ioff, off_bytes, id_offsets,  off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_ilen, off_bytes, id_lengths,  off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_moff, off_bytes, msg_offsets, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_mlen, off_bytes, msg_lengths, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }

    launch_sm2_msg_digest_cann(d_pub, d_ids, d_ioff, d_ilen, d_msgs, d_moff, d_mlen, d_dgst, n, cores, stream);
    launch_sm2_verify_api_cann(d_pub, d_dgst, d_sig, d_ok, tbl, d_l2, n, cores, stream);

    err = aclrtMemcpyAsync(valid_out, n, d_ok, n, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    impl->last_st = cann::err_to_status(err);
    return impl->last_st;
}

Status verify_messages_batch(GpuWorkspace& ws,
                             const uint8_t* pubkeys64,
                             const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                             const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                             const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    Status st = verify_messages_batch_async(ws, pubkeys64, ids, id_offsets, id_lengths,
                                            msgs, msg_offsets, msg_lengths, sigs64, valid_out, n);
    if (st != Status::Ok || n == 0) return st;
    return ws.synchronize();
}

Status verify_der_messages_batch(GpuWorkspace& ws,
                                 const uint8_t* pubkeys64,
                                 const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                 const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                 const uint8_t* ders, const size_t* der_offsets, const size_t* der_lengths,
                                 uint8_t* status_codes_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!pubkeys64 || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths ||
        !der_offsets || !der_lengths || !status_codes_out) {
        return Status::InvalidArg;
    }
    if (n > SIZE_MAX / 64u || n > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;

    size_t der_span = 0;
    Status dst = sm2_span_end_status(der_offsets, der_lengths, n, ders, 256u, der_span);
    if (dst != Status::Ok) return dst;
    (void)der_span;

    auto* impl = ws.impl();
    const size_t host_need = GpuWorkspace::Impl::align256(n * 64u) + GpuWorkspace::Impl::align256(n);
    Status hst = impl->ensure_host_arena(host_need);
    if (hst != Status::Ok) return hst;
    impl->begin_host_frame();
    uint8_t* h_raw64 = impl->bump_host<uint8_t>(n * 64u);
    uint8_t* h_der_ok = impl->bump_host<uint8_t>(n);

    size_t n_der_valid = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* dp = (der_lengths[i] > 0) ? (ders + der_offsets[i]) : nullptr;
        if (dp && sig_der_to_raw_cpu(dp, der_lengths[i], h_raw64 + i * 64u)) {
            h_der_ok[i] = 1u;
            ++n_der_valid;
        } else {
            h_der_ok[i] = 0u;
            std::memset(h_raw64 + i * 64u, 0, 64u);
        }
    }

    if (n_der_valid == 0) {
        std::memset(status_codes_out, static_cast<int>(VerifyCode::InvalidDer), n);
        return Status::Ok;
    }

    Status vst = verify_messages_batch(ws, pubkeys64, ids, id_offsets, id_lengths,
                                       msgs, msg_offsets, msg_lengths, h_raw64, status_codes_out, n);
    if (vst != Status::Ok) return vst;

    for (size_t i = 0; i < n; ++i) {
        if (!h_der_ok[i]) {
            status_codes_out[i] = static_cast<uint8_t>(VerifyCode::InvalidDer);
        } else {
            status_codes_out[i] = status_codes_out[i]
                ? static_cast<uint8_t>(VerifyCode::Valid)
                : static_cast<uint8_t>(VerifyCode::InvalidSig);
        }
    }
    return Status::Ok;
}

} // namespace sm2
} // namespace guomi
