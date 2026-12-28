#include "guomi_gpu/sm3.h"
#include "backends/cann/sm3/sm3_cann_internal.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include "core/arena_size.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm3 {

namespace {

bool validate_batch_args(const uint8_t* msgs, const size_t* offsets, const size_t* lengths,
                         uint8_t* digests32_out, size_t n_msgs,
                         size_t& max_end_out, bool& uniform_contig_out, size_t& uniform_len_out) {
    max_end_out = 0;
    uniform_contig_out = (n_msgs > 0);
    uniform_len_out = 0;
    if (n_msgs == 0) return true;
    if (!offsets || !lengths || !digests32_out || n_msgs > SIZE_MAX / 32u) return false;
    uniform_len_out = lengths[0];
    for (size_t i = 0; i < n_msgs; ++i) {
        size_t len = lengths[i];
        size_t off = offsets[i];
        if (len > 0) {
            if (!msgs) return false;
            if (off > SIZE_MAX - len) return false;
            if (off + len > max_end_out) max_end_out = off + len;
        }
        if (uniform_contig_out) {
            if (len != uniform_len_out || off != i * uniform_len_out) {
                uniform_contig_out = false;
            }
        }
    }
    return true;
}

} // namespace

bool hash_messages_batch_cuda(const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    if (n_msgs == 0) return true;
    size_t max_end = 0, ulen = 0;
    bool uniform_contig = false;
    if (!validate_batch_args(msgs, offsets, lengths, digests32_out, n_msgs, max_end, uniform_contig, ulen)) {
        return false;
    }
    if (!cann::ensure_init()) return false;

    const int n_cores = cann::aiv_core_count();
    cann::CannBuffer<uint8_t> d_msgs, d_dig;
    if (max_end > 0 && d_msgs.alloc(max_end) != ACL_SUCCESS) return false;
    if (d_dig.alloc(n_msgs * 32u) != ACL_SUCCESS) return false;

    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return false;
    bool ok = true;
    if (max_end > 0) {
        if (aclrtMemcpyAsync(d_msgs.get(), d_msgs.bytes, msgs, max_end, ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
    }
    if (ok && uniform_contig && (ulen % 64u == 0) && ulen > 0 && n_msgs >= 256u) {
        uint32_t blks = 1u, sl = 64u;
        size_t ws_bytes = cann_impl::sm3_l2_ws_bytes(n_msgs, n_cores, blks, sl);
        cann::CannBuffer<uint8_t> d_ws;
        if (d_ws.alloc(ws_bytes) != ACL_SUCCESS) {
            ok = false;
        } else {
            cann_impl::launch_sm3_uniform_msg(d_msgs.get(), d_dig.get(), d_ws.get(), (uint64_t)n_msgs, (uint64_t)ulen, n_cores, stream);
            if (aclrtMemcpyAsync(digests32_out, n_msgs * 32u, d_dig.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) ok = false;
            if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
            (void)aclrtDestroyStream(stream);
            return ok;
        }
    } else if (ok) {
        cann::CannBuffer<uint64_t> d_offs, d_lens;
        std::vector<uint64_t> h_offs(n_msgs), h_lens(n_msgs);
        for (size_t i = 0; i < n_msgs; ++i) {
            h_offs[i] = (uint64_t)offsets[i];
            h_lens[i] = (uint64_t)lengths[i];
        }
        if (d_offs.alloc(n_msgs) != ACL_SUCCESS || d_lens.alloc(n_msgs) != ACL_SUCCESS) {
            ok = false;
        } else {
            if (aclrtMemcpyAsync(d_offs.get(), d_offs.bytes, h_offs.data(), n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
            if (ok && aclrtMemcpyAsync(d_lens.get(), d_lens.bytes, h_lens.data(), n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
            if (ok) {
                cann_impl::launch_sm3_var_msg(d_msgs.get(), d_offs.get(), d_lens.get(), d_dig.get(), (uint64_t)n_msgs, n_cores, stream);
            }
        }
        if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
        if (ok && aclrtMemcpy(digests32_out, n_msgs * 32u, d_dig.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) ok = false;
        (void)aclrtDestroyStream(stream);
        return ok;
    }
    if (ok && aclrtMemcpyAsync(digests32_out, n_msgs * 32u, d_dig.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) ok = false;
    if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
    (void)aclrtDestroyStream(stream);
    return ok;
}

Status hash_messages_batch_async(GpuWorkspace& ws, const uint8_t* msgs, const size_t* offsets,
                                 const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    if (n_msgs == 0) return Status::Ok;
    size_t max_end = 0, ulen = 0;
    bool uniform_contig = false;
    if (!validate_batch_args(msgs, offsets, lengths, digests32_out, n_msgs, max_end, uniform_contig, ulen)) {
        return Status::InvalidArg;
    }
    if (!ws.is_valid()) return Status::NotAvailable;

    auto* impl = ws.impl();
    const int n_cores = cann::aiv_core_count();
    const bool use_uniform = uniform_contig && (ulen % 64u == 0) && ulen > 0 && n_msgs >= 256u;
    uint32_t ws_blks = 1u, ws_sl = 64u;
    size_t ws_bytes = use_uniform ? cann_impl::sm3_l2_ws_bytes(n_msgs, n_cores, ws_blks, ws_sl) : 0u;
    const size_t dev_need = aligned_arena_bytes({max_end, n_msgs * 32u,
        use_uniform ? ws_bytes : n_msgs * 16u, 2048u});
    Status st = impl->ensure_dev_arena(dev_need);
    if (st != Status::Ok) return st;

    impl->begin_dev_frame();
    uint8_t* d_msgs = (max_end > 0) ? impl->bump_dev<uint8_t>(max_end) : nullptr;
    uint8_t* d_dig  = impl->bump_dev<uint8_t>(n_msgs * 32u);
    uint8_t* d_ws   = use_uniform ? impl->bump_dev<uint8_t>(ws_bytes) : nullptr;

    aclrtStream stream = impl->stream;
    if (max_end > 0) {
        aclError err = aclrtMemcpyAsync(d_msgs, max_end, msgs, max_end, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
    }

    if (use_uniform) {
        cann_impl::launch_sm3_uniform_msg(d_msgs, d_dig, d_ws, (uint64_t)n_msgs, (uint64_t)ulen, n_cores, stream);
    } else {
        size_t host_need = n_msgs * 16u + 512u;
        st = impl->ensure_host_arena(host_need);
        if (st != Status::Ok) return st;
        impl->begin_host_frame();
        uint64_t* h_offs = impl->bump_host<uint64_t>(n_msgs);
        uint64_t* h_lens = impl->bump_host<uint64_t>(n_msgs);
        for (size_t i = 0; i < n_msgs; ++i) {
            h_offs[i] = (uint64_t)offsets[i];
            h_lens[i] = (uint64_t)lengths[i];
        }
        uint64_t* d_offs = impl->bump_dev<uint64_t>(n_msgs);
        uint64_t* d_lens = impl->bump_dev<uint64_t>(n_msgs);
        aclError err = aclrtMemcpyAsync(d_offs, n_msgs * sizeof(uint64_t), h_offs, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtMemcpyAsync(d_lens, n_msgs * sizeof(uint64_t), h_lens, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        cann_impl::launch_sm3_var_msg(d_msgs, d_offs, d_lens, d_dig, (uint64_t)n_msgs, n_cores, stream);
    }

    aclError err = aclrtMemcpyAsync(digests32_out, n_msgs * 32u, d_dig, n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    return Status::Ok;
}

Status hash_messages_batch(GpuWorkspace& ws, const uint8_t* msgs, const size_t* offsets,
                           const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    Status st = hash_messages_batch_async(ws, msgs, offsets, lengths, digests32_out, n_msgs);
    if (st != Status::Ok) return st;
    return ws.synchronize();
}

namespace {

bool validate_hmac_msg_args(const uint8_t* msgs, const size_t* offsets, const size_t* lengths,
                            uint8_t* macs32_out, size_t n_msgs,
                            size_t& max_end_out, bool& uniform_contig_out, size_t& uniform_len_out,
                            Status& st_out) {
    max_end_out = 0;
    uniform_contig_out = (n_msgs > 0);
    uniform_len_out = 0;
    st_out = Status::Ok;
    if (n_msgs == 0) return true;
    if (!offsets || !lengths || !macs32_out) { st_out = Status::InvalidArg; return false; }
    if (n_msgs > SIZE_MAX / 32u || n_msgs > SIZE_MAX / sizeof(size_t)) { st_out = Status::Overflow; return false; }
    uniform_len_out = lengths[0];
    for (size_t i = 0; i < n_msgs; ++i) {
        size_t len = lengths[i];
        size_t off = offsets[i];
        if (len >= ((1ULL << 61) - 64ULL)) { st_out = Status::Overflow; return false; }
        if (len > 0) {
            if (!msgs) { st_out = Status::InvalidArg; return false; }
            if (off > SIZE_MAX - len) { st_out = Status::Overflow; return false; }
            if (off + len > max_end_out) max_end_out = off + len;
        }
        if (uniform_contig_out) {
            if (len != uniform_len_out || off != i * uniform_len_out) uniform_contig_out = false;
        }
    }
    return true;
}

bool validate_hmac_key_args(const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                            size_t n_msgs,
                            size_t& max_kend_out, bool& uniform_kcontig_out, size_t& uniform_klen_out,
                            Status& st_out) {
    max_kend_out = 0;
    uniform_kcontig_out = (n_msgs > 0);
    uniform_klen_out = 0;
    st_out = Status::Ok;
    if (n_msgs == 0) return true;
    if (!key_offsets || !key_lengths) { st_out = Status::InvalidArg; return false; }
    uniform_klen_out = key_lengths[0];
    for (size_t i = 0; i < n_msgs; ++i) {
        size_t len = key_lengths[i];
        size_t off = key_offsets[i];
        if (len >= (1ULL << 61)) { st_out = Status::Overflow; return false; }
        if (len > 0) {
            if (!keys) { st_out = Status::InvalidArg; return false; }
            if (off > SIZE_MAX - len) { st_out = Status::Overflow; return false; }
            if (off + len > max_kend_out) max_kend_out = off + len;
        }
        if (uniform_kcontig_out) {
            if (len != uniform_klen_out || off != i * uniform_klen_out) uniform_kcontig_out = false;
        }
    }
    return true;
}

} // namespace

bool hmac_messages_batch_cuda(const uint8_t* key, size_t key_len,
                              const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* macs32_out, size_t n_msgs) {
    if (key_len > 0 && !key) return false;
    if (key_len >= (1ULL << 61)) return false;
    if (n_msgs == 0) return true;
    size_t max_end = 0, ulen = 0;
    bool uniform_contig = false;
    Status vst = Status::Ok;
    if (!validate_hmac_msg_args(msgs, offsets, lengths, macs32_out, n_msgs, max_end, uniform_contig, ulen, vst)) {
        return false;
    }
    if (!cann::ensure_init()) return false;

    Sm3HmacKeyState kst{};
    SecureZeroGuard kst_guard(&kst, sizeof(kst));
    if (sm3_hmac_init_key(kst, key, key_len) != Status::Ok) return false;

    const int n_cores = cann::aiv_core_count();
    cann::CannBuffer<uint8_t> d_msgs, d_macs;
    if (max_end > 0 && d_msgs.alloc(max_end) != ACL_SUCCESS) return false;
    if (d_macs.alloc(n_msgs * 32u) != ACL_SUCCESS) return false;

    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return false;
    bool ok = true;
    if (max_end > 0) {
        if (aclrtMemcpyAsync(d_msgs.get(), d_msgs.bytes, msgs, max_end, ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
    }
    if (ok && uniform_contig && (ulen % 64u == 0) && ulen > 0 && n_msgs >= 256u) {
        uint32_t blks = 1u, sl = 64u;
        size_t ws_bytes = cann_impl::sm3_l2_ws_bytes(n_msgs, n_cores, blks, sl);
        cann::CannBuffer<uint8_t> d_ws;
        if (d_ws.alloc(ws_bytes) != ACL_SUCCESS) {
            ok = false;
        } else {
            cann_impl::launch_sm3_hmac_shared_uniform(d_msgs.get(), d_macs.get(), d_ws.get(),
                                                      (uint64_t)n_msgs, (uint64_t)ulen,
                                                      kst.ipad_iv, kst.opad_iv, n_cores, stream);
            if (aclrtMemcpyAsync(macs32_out, n_msgs * 32u, d_macs.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) ok = false;
            if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
            (void)aclrtDestroyStream(stream);
            return ok;
        }
    } else if (ok) {
        cann::CannBuffer<uint64_t> d_offs, d_lens;
        std::vector<uint64_t> h_offs(n_msgs), h_lens(n_msgs);
        for (size_t i = 0; i < n_msgs; ++i) {
            h_offs[i] = (uint64_t)offsets[i];
            h_lens[i] = (uint64_t)lengths[i];
        }
        if (d_offs.alloc(n_msgs) != ACL_SUCCESS || d_lens.alloc(n_msgs) != ACL_SUCCESS) {
            ok = false;
        } else {
            if (aclrtMemcpyAsync(d_offs.get(), d_offs.bytes, h_offs.data(), n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
            if (ok && aclrtMemcpyAsync(d_lens.get(), d_lens.bytes, h_lens.data(), n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
            if (ok) {
                cann_impl::launch_sm3_hmac_var(nullptr, nullptr, nullptr,
                                               d_msgs.get(), d_offs.get(), d_lens.get(),
                                               d_macs.get(), (uint64_t)n_msgs, 1u,
                                               kst.ipad_iv, kst.opad_iv, n_cores, stream);
            }
        }
        if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
        if (ok && aclrtMemcpy(macs32_out, n_msgs * 32u, d_macs.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) ok = false;
        (void)aclrtDestroyStream(stream);
        return ok;
    }
    if (ok && aclrtMemcpyAsync(macs32_out, n_msgs * 32u, d_macs.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) ok = false;
    if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
    (void)aclrtDestroyStream(stream);
    return ok;
}

bool hmac_multi_key_batch_cuda(const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                               const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                               uint8_t* macs32_out, size_t n_msgs) {
    if (n_msgs == 0) return true;
    size_t max_mend = 0, umlen = 0, max_kend = 0, uklen = 0;
    bool u_mcontig = false, u_kcontig = false;
    Status vst = Status::Ok;
    if (!validate_hmac_key_args(keys, key_offsets, key_lengths, n_msgs, max_kend, u_kcontig, uklen, vst)) return false;
    if (!validate_hmac_msg_args(msgs, msg_offsets, msg_lengths, macs32_out, n_msgs, max_mend, u_mcontig, umlen, vst)) return false;
    if (!cann::ensure_init()) return false;

    const int n_cores = cann::aiv_core_count();
    cann::CannBuffer<uint8_t> d_keys(true), d_msgs, d_macs;
    if (max_kend > 0 && d_keys.alloc(max_kend) != ACL_SUCCESS) return false;
    if (max_mend > 0 && d_msgs.alloc(max_mend) != ACL_SUCCESS) return false;
    if (d_macs.alloc(n_msgs * 32u) != ACL_SUCCESS) return false;

    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return false;
    bool ok = true;
    if (max_kend > 0) {
        if (aclrtMemcpyAsync(d_keys.get(), d_keys.bytes, keys, max_kend, ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
    }
    if (ok && max_mend > 0) {
        if (aclrtMemcpyAsync(d_msgs.get(), d_msgs.bytes, msgs, max_mend, ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
    }
    const bool use_uniform = u_kcontig && u_mcontig && uklen > 0 && uklen <= 64u && (uklen % 4u == 0)
                          && umlen > 0 && (umlen % 64u == 0) && n_msgs >= 256u;
    if (ok && use_uniform) {
        uint32_t blks = 1u, sl = 64u;
        size_t ws_bytes = cann_impl::sm3_l2_ws_bytes(n_msgs, n_cores, blks, sl);
        cann::CannBuffer<uint8_t> d_ws(true);
        if (d_ws.alloc(ws_bytes) != ACL_SUCCESS) {
            ok = false;
        } else {
            cann_impl::launch_sm3_hmac_multikey_uniform(d_keys.get(), d_msgs.get(), d_macs.get(), d_ws.get(),
                                                        (uint64_t)n_msgs, (uint64_t)uklen, (uint64_t)umlen, n_cores, stream);
            if (aclrtMemcpyAsync(macs32_out, n_msgs * 32u, d_macs.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) ok = false;
            if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
            (void)aclrtDestroyStream(stream);
            return ok;
        }
    } else if (ok) {
        cann::CannBuffer<uint64_t> d_koffs, d_klens, d_moffs, d_mlens;
        std::vector<uint64_t> h_ko(n_msgs), h_kl(n_msgs), h_mo(n_msgs), h_ml(n_msgs);
        for (size_t i = 0; i < n_msgs; ++i) {
            h_ko[i] = (uint64_t)key_offsets[i]; h_kl[i] = (uint64_t)key_lengths[i];
            h_mo[i] = (uint64_t)msg_offsets[i]; h_ml[i] = (uint64_t)msg_lengths[i];
        }
        if (d_koffs.alloc(n_msgs) != ACL_SUCCESS || d_klens.alloc(n_msgs) != ACL_SUCCESS ||
            d_moffs.alloc(n_msgs) != ACL_SUCCESS || d_mlens.alloc(n_msgs) != ACL_SUCCESS) {
            ok = false;
        } else {
            if (aclrtMemcpyAsync(d_koffs.get(), d_koffs.bytes, h_ko.data(), n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
            if (ok && aclrtMemcpyAsync(d_klens.get(), d_klens.bytes, h_kl.data(), n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
            if (ok && aclrtMemcpyAsync(d_moffs.get(), d_moffs.bytes, h_mo.data(), n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
            if (ok && aclrtMemcpyAsync(d_mlens.get(), d_mlens.bytes, h_ml.data(), n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
            if (ok) {
                uint32_t dummy[8] = {0};
                cann_impl::launch_sm3_hmac_var(d_keys.get(), d_koffs.get(), d_klens.get(),
                                               d_msgs.get(), d_moffs.get(), d_mlens.get(),
                                               d_macs.get(), (uint64_t)n_msgs, 0u, dummy, dummy, n_cores, stream);
            }
        }
        if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
        if (ok && aclrtMemcpy(macs32_out, n_msgs * 32u, d_macs.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) ok = false;
        (void)aclrtDestroyStream(stream);
        return ok;
    }
    if (ok && aclrtMemcpyAsync(macs32_out, n_msgs * 32u, d_macs.get(), n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) ok = false;
    if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
    (void)aclrtDestroyStream(stream);
    return ok;
}

Status hmac_messages_batch_async(GpuWorkspace& ws, const uint8_t* key, size_t key_len,
                                 const uint8_t* msgs, const size_t* offsets, const size_t* lengths,
                                 uint8_t* macs32_out, size_t n_msgs) {
    if (key_len > 0 && !key) return Status::InvalidArg;
    if (key_len >= (1ULL << 61)) return Status::Overflow;
    if (n_msgs == 0) return Status::Ok;
    size_t max_end = 0, ulen = 0;
    bool uniform_contig = false;
    Status vst = Status::Ok;
    if (!validate_hmac_msg_args(msgs, offsets, lengths, macs32_out, n_msgs, max_end, uniform_contig, ulen, vst)) {
        return vst;
    }
    if (!ws.is_valid()) return Status::NotAvailable;

    Sm3HmacKeyState kst{};
    SecureZeroGuard kst_guard(&kst, sizeof(kst));
    Status krc = sm3_hmac_init_key(kst, key, key_len);
    if (krc != Status::Ok) return krc;

    auto* impl = ws.impl();
    const int n_cores = cann::aiv_core_count();
    const bool use_uniform = uniform_contig && (ulen % 64u == 0) && ulen > 0 && n_msgs >= 256u;
    uint32_t ws_blks = 1u, ws_sl = 64u;
    size_t ws_bytes = use_uniform ? cann_impl::sm3_l2_ws_bytes(n_msgs, n_cores, ws_blks, ws_sl) : 0u;
    const size_t dev_need = aligned_arena_bytes({max_end, n_msgs * 32u,
        use_uniform ? ws_bytes : n_msgs * 16u, 2048u});
    Status st = impl->ensure_dev_arena(dev_need);
    if (st != Status::Ok) return st;

    impl->begin_dev_frame();
    uint8_t* d_msgs = (max_end > 0) ? impl->bump_dev<uint8_t>(max_end) : nullptr;
    uint8_t* d_macs = impl->bump_dev<uint8_t>(n_msgs * 32u);
    uint8_t* d_ws   = use_uniform ? impl->bump_dev<uint8_t>(ws_bytes) : nullptr;

    aclrtStream stream = impl->stream;
    if (max_end > 0) {
        aclError err = aclrtMemcpyAsync(d_msgs, max_end, msgs, max_end, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
    }

    if (use_uniform) {
        cann_impl::launch_sm3_hmac_shared_uniform(d_msgs, d_macs, d_ws, (uint64_t)n_msgs, (uint64_t)ulen,
                                                  kst.ipad_iv, kst.opad_iv, n_cores, stream);
    } else {
        st = impl->ensure_host_arena(n_msgs * 16u + 512u);
        if (st != Status::Ok) return st;
        impl->begin_host_frame();
        uint64_t* h_offs = impl->bump_host<uint64_t>(n_msgs);
        uint64_t* h_lens = impl->bump_host<uint64_t>(n_msgs);
        for (size_t i = 0; i < n_msgs; ++i) {
            h_offs[i] = (uint64_t)offsets[i];
            h_lens[i] = (uint64_t)lengths[i];
        }
        uint64_t* d_offs = impl->bump_dev<uint64_t>(n_msgs);
        uint64_t* d_lens = impl->bump_dev<uint64_t>(n_msgs);
        aclError err = aclrtMemcpyAsync(d_offs, n_msgs * sizeof(uint64_t), h_offs, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtMemcpyAsync(d_lens, n_msgs * sizeof(uint64_t), h_lens, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        cann_impl::launch_sm3_hmac_var(nullptr, nullptr, nullptr, d_msgs, d_offs, d_lens, d_macs,
                                       (uint64_t)n_msgs, 1u, kst.ipad_iv, kst.opad_iv, n_cores, stream);
    }

    aclError err = aclrtMemcpyAsync(macs32_out, n_msgs * 32u, d_macs, n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    return Status::Ok;
}

Status hmac_messages_batch(GpuWorkspace& ws, const uint8_t* key, size_t key_len,
                           const uint8_t* msgs, const size_t* offsets, const size_t* lengths,
                           uint8_t* macs32_out, size_t n_msgs) {
    Status st = hmac_messages_batch_async(ws, key, key_len, msgs, offsets, lengths, macs32_out, n_msgs);
    if (st != Status::Ok) return st;
    return ws.synchronize();
}

Status hmac_multi_key_batch_async(GpuWorkspace& ws,
                                  const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                                  const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                  uint8_t* macs32_out, size_t n_msgs) {
    if (n_msgs == 0) return Status::Ok;
    size_t max_mend = 0, umlen = 0, max_kend = 0, uklen = 0;
    bool u_mcontig = false, u_kcontig = false;
    Status vst = Status::Ok;
    if (!validate_hmac_key_args(keys, key_offsets, key_lengths, n_msgs, max_kend, u_kcontig, uklen, vst)) return vst;
    if (!validate_hmac_msg_args(msgs, msg_offsets, msg_lengths, macs32_out, n_msgs, max_mend, u_mcontig, umlen, vst)) return vst;
    if (!ws.is_valid()) return Status::NotAvailable;

    auto* impl = ws.impl();
    const int n_cores = cann::aiv_core_count();
    const bool use_uniform = u_kcontig && u_mcontig && uklen > 0 && uklen <= 64u && (uklen % 4u == 0)
                          && umlen > 0 && (umlen % 64u == 0) && n_msgs >= 256u;
    uint32_t ws_blks = 1u, ws_sl = 64u;
    size_t ws_bytes = use_uniform ? cann_impl::sm3_l2_ws_bytes(n_msgs, n_cores, ws_blks, ws_sl) : 0u;
    const size_t dev_need = aligned_arena_bytes({max_mend, n_msgs * 32u,
        use_uniform ? 0u : n_msgs * 32u, 2048u});
    const size_t sec_need = aligned_arena_bytes({max_kend, use_uniform ? ws_bytes : 0u, 1024u});
    Status st = impl->ensure_dev_arena(dev_need);
    if (st != Status::Ok) return st;
    st = impl->ensure_secret_arena(sec_need);
    if (st != Status::Ok) return st;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_keys = (max_kend > 0) ? impl->bump_secret<uint8_t>(max_kend) : nullptr;
    uint8_t* d_ws   = use_uniform ? impl->bump_secret<uint8_t>(ws_bytes) : nullptr;
    uint8_t* d_msgs = (max_mend > 0) ? impl->bump_dev<uint8_t>(max_mend) : nullptr;
    uint8_t* d_macs = impl->bump_dev<uint8_t>(n_msgs * 32u);

    aclrtStream stream = impl->stream;
    if (max_kend > 0) {
        aclError err = aclrtMemcpyAsync(d_keys, max_kend, keys, max_kend, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
    }
    if (max_mend > 0) {
        aclError err = aclrtMemcpyAsync(d_msgs, max_mend, msgs, max_mend, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
    }

    if (use_uniform) {
        cann_impl::launch_sm3_hmac_multikey_uniform(d_keys, d_msgs, d_macs, d_ws,
                                                    (uint64_t)n_msgs, (uint64_t)uklen, (uint64_t)umlen, n_cores, stream);
    } else {
        st = impl->ensure_host_arena(n_msgs * 32u + 1024u);
        if (st != Status::Ok) return st;
        impl->begin_host_frame();
        uint64_t* h_ko = impl->bump_host<uint64_t>(n_msgs);
        uint64_t* h_kl = impl->bump_host<uint64_t>(n_msgs);
        uint64_t* h_mo = impl->bump_host<uint64_t>(n_msgs);
        uint64_t* h_ml = impl->bump_host<uint64_t>(n_msgs);
        for (size_t i = 0; i < n_msgs; ++i) {
            h_ko[i] = (uint64_t)key_offsets[i]; h_kl[i] = (uint64_t)key_lengths[i];
            h_mo[i] = (uint64_t)msg_offsets[i]; h_ml[i] = (uint64_t)msg_lengths[i];
        }
        uint64_t* d_ko = impl->bump_dev<uint64_t>(n_msgs);
        uint64_t* d_kl = impl->bump_dev<uint64_t>(n_msgs);
        uint64_t* d_mo = impl->bump_dev<uint64_t>(n_msgs);
        uint64_t* d_ml = impl->bump_dev<uint64_t>(n_msgs);
        aclError err = aclrtMemcpyAsync(d_ko, n_msgs * sizeof(uint64_t), h_ko, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtMemcpyAsync(d_kl, n_msgs * sizeof(uint64_t), h_kl, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtMemcpyAsync(d_mo, n_msgs * sizeof(uint64_t), h_mo, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtMemcpyAsync(d_ml, n_msgs * sizeof(uint64_t), h_ml, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        uint32_t dummy[8] = {0};
        cann_impl::launch_sm3_hmac_var(d_keys, d_ko, d_kl, d_msgs, d_mo, d_ml, d_macs,
                                       (uint64_t)n_msgs, 0u, dummy, dummy, n_cores, stream);
    }

    aclError err = aclrtMemcpyAsync(macs32_out, n_msgs * 32u, d_macs, n_msgs * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    impl->scrub_secret_async();
    return Status::Ok;
}

Status hmac_multi_key_batch(GpuWorkspace& ws,
                            const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                            const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                            uint8_t* macs32_out, size_t n_msgs) {
    Status st = hmac_multi_key_batch_async(ws, keys, key_offsets, key_lengths, msgs, msg_offsets, msg_lengths, macs32_out, n_msgs);
    if (st != Status::Ok) return st;
    return ws.synchronize();
}

} // namespace sm3
} // namespace guomi
