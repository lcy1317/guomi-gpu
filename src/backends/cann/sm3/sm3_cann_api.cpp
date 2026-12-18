#include "guomi_gpu/sm3.h"
#include "backends/cann/sm3/sm3_cann_internal.h"
#include "core/workspace_internal.h"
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
    if (!offsets || !lengths || !digests32_out) return false;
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
    size_t dev_need = max_end + n_msgs * 32u + (use_uniform ? ws_bytes : n_msgs * 16u) + 2048u;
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

} // namespace sm3
} // namespace guomi
