#include "guomi_gpu/sm9.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include "core/arena_size.h"
#include "backends/cann/cann_runtime.h"
#include "backends/cann/sm9/sm9_cann_internal.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace guomi {
namespace sm9 {

namespace {

static const uint8_t SM9_N_BE[32] = {
    0xB6,0x40,0x00,0x00,0x02,0xA3,0xA6,0xF1, 0xD6,0x03,0xAB,0x4F,0xF5,0x8E,0xC7,0x44,
    0x49,0xF2,0x93,0x4B,0x18,0xEA,0x8B,0xEE, 0xE5,0x6E,0xE1,0x9C,0xD6,0x9E,0xCF,0x25
};

static bool sm9_scalar_is_valid_host(const uint8_t s[32]) {
    uint8_t nz = 0;
    for (int i = 0; i < 32; ++i) nz |= s[i];
    if (nz == 0) return false;
    return std::memcmp(s, SM9_N_BE, 32) < 0;
}

static bool sm9_sample_csprng_scalar(uint8_t out32[32]) {
    for (int tries = 0; tries < 256; ++tries) {
        if (!fill_csprng_bytes(out32, 32)) return false;
        if (sm9_scalar_is_valid_host(out32)) return true;
    }
    return false;
}

static bool sm9_sample_csprng_scalars(uint8_t* dst, size_t n) {
    if (n == 0) return true;
    if (!fill_csprng_bytes(dst, n * 32u)) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!sm9_scalar_is_valid_host(dst + i * 32u)) {
            if (!sm9_sample_csprng_scalar(dst + i * 32u)) return false;
        }
    }
    return true;
}

static bool sm9_checked_span_end(const size_t* offs, const size_t* lens, size_t n, size_t& out_end) {
    out_end = 0;
    if (n == 0) return true;
    if (!offs || !lens) return false;
    for (size_t i = 0; i < n; ++i) {
        if (lens[i] > (size_t)INT_MAX) return false;
        if (offs[i] > std::numeric_limits<size_t>::max() - lens[i]) return false;
        size_t end = offs[i] + lens[i];
        if (end > out_end) out_end = end;
    }
    return true;
}

static uint32_t sm9_cores() {
    uint32_t c = (uint32_t)cann::aiv_core_count();
    return c ? c : 48u;
}

static size_t sm9_ibs_total_slab_bytes() noexcept {
    return GpuWorkspace::Impl::align256(SM9_IBS_CACHE_SLAB_BYTES)
         + GpuWorkspace::Impl::align256(129u)
         + GpuWorkspace::Impl::align256(64u);
}

static size_t sm9_ibe_total_slab_bytes() noexcept {
    return GpuWorkspace::Impl::align256(SM9_IBE_CACHE_SLAB_BYTES)
         + GpuWorkspace::Impl::align256(65u)
         + GpuWorkspace::Impl::align256(64u);
}

// Standalone calls create fresh streams and arenas. Keep one validated public
// precomputation per scheme per thread, never device pointers, private inputs,
// random scalars or operation outputs. Explicit workspaces own their own cache.
template<size_t KeyBytes, size_t TableBytes>
struct PublicTable {
    std::unique_ptr<uint8_t[]> bytes;
    uint8_t key[KeyBytes]{};
    bool has_base = false;

    bool restore(const uint8_t* mpk, bool need_base, uint8_t* slab) const {
        return bytes && (!need_base || has_base) && std::memcmp(key, mpk, KeyBytes) == 0 &&
               aclrtMemcpy(slab, TableBytes, bytes.get(), TableBytes,
                           ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    }

    void save(const uint8_t* mpk, bool built_base, const uint8_t* slab) {
        if (!bytes) bytes.reset(new (std::nothrow) uint8_t[TableBytes]);
        if (!bytes) return;
        if (aclrtMemcpy(bytes.get(), TableBytes, slab, TableBytes,
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            bytes.reset();  // A partial transfer must invalidate the old key.
            return;
        }
        std::memcpy(key, mpk, KeyBytes);
        has_base = built_base;
    }
};

static Status sm9_prepare_ibs_cache_cann(GpuWorkspace::Impl* impl, const uint8_t ppubs129[129],
                                         bool need_p2, uint8_t*& slab_out) {
    Status sst = impl->ensure_sm9_ibs_slab(sm9_ibs_total_slab_bytes());
    if (sst != Status::Ok) return sst;
    uint8_t* slab = impl->sm9_ibs_dev;
    uint8_t* d_mpk = slab + GpuWorkspace::Impl::align256(SM9_IBS_CACHE_SLAB_BYTES);
    int32_t* d_ok  = reinterpret_cast<int32_t*>(d_mpk + GpuWorkspace::Impl::align256(129u));
    slab_out = slab;

    bool key_match = impl->sm9_ibs_valid && (std::memcmp(impl->sm9_ibs_key, ppubs129, 129) == 0);
    if (key_match && impl->sm9_ibs_has_gt && (!need_p2 || impl->sm9_ibs_has_p2)) {
        impl->stats.sm9_mpk_cache_hits++;
        return Status::Ok;
    }

    static thread_local PublicTable<129, SM9_IBS_CACHE_SLAB_BYTES> table;
    if (impl->reuse_public_tables && table.restore(ppubs129, need_p2, slab)) {
        std::memcpy(impl->sm9_ibs_key, ppubs129, 129);
        impl->sm9_ibs_valid = impl->sm9_ibs_has_gt = true;
        impl->sm9_ibs_has_p2 = table.has_base;
        impl->stats.sm9_mpk_cache_hits++;
        return Status::Ok;
    }

    impl->stats.sm9_mpk_cache_misses++;
    aclrtStream stream = impl->stream;
    impl->sm9_ibs_valid  = false;
    impl->sm9_ibs_has_gt = false;
    impl->sm9_ibs_has_p2 = false;

    // Zero unused table slots and padding before any public snapshot.
    aclError err = ACL_SUCCESS;
    if (impl->reuse_public_tables)
        err = aclrtMemsetAsync(slab, SM9_IBS_CACHE_SLAB_BYTES, 0, SM9_IBS_CACHE_SLAB_BYTES, stream);
    if (err == ACL_SUCCESS) err = aclrtMemsetAsync(d_ok, 64u, 0, 64u, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_mpk, 129u, ppubs129, 129u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }
    int build_p2 = need_p2 ? 1 : 0;
    launch_sm9_ibs_prep_mpk_cache_cann(d_mpk, slab, d_ok, build_p2, stream);
    int32_t h_ok = 0;
    err = aclrtMemcpyAsync(&h_ok, sizeof(h_ok), d_ok, sizeof(h_ok), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }
    if (!h_ok) { impl->last_st = Status::InvalidArg; return Status::InvalidArg; }

    if (impl->reuse_public_tables) table.save(ppubs129, need_p2, slab);
    std::memcpy(impl->sm9_ibs_key, ppubs129, 129);
    impl->sm9_ibs_valid  = true;
    impl->sm9_ibs_has_gt = true;
    impl->sm9_ibs_has_p2 = need_p2;
    return Status::Ok;
}

static Status sm9_prepare_ibe_cache_cann(GpuWorkspace::Impl* impl, const uint8_t ppube65[65],
                                         bool need_p1, uint8_t*& slab_out) {
    Status sst = impl->ensure_sm9_ibe_slab(sm9_ibe_total_slab_bytes());
    if (sst != Status::Ok) return sst;
    uint8_t* slab = impl->sm9_ibe_dev;
    uint8_t* d_mpk = slab + GpuWorkspace::Impl::align256(SM9_IBE_CACHE_SLAB_BYTES);
    int32_t* d_ok  = reinterpret_cast<int32_t*>(d_mpk + GpuWorkspace::Impl::align256(65u));
    slab_out = slab;

    bool key_match = impl->sm9_ibe_valid && (std::memcmp(impl->sm9_ibe_key, ppube65, 65) == 0);
    if (key_match && impl->sm9_ibe_has_gt && (!need_p1 || impl->sm9_ibe_has_p1)) {
        impl->stats.sm9_mpk_cache_hits++;
        return Status::Ok;
    }

    static thread_local PublicTable<65, SM9_IBE_CACHE_SLAB_BYTES> table;
    if (impl->reuse_public_tables && table.restore(ppube65, need_p1, slab)) {
        std::memcpy(impl->sm9_ibe_key, ppube65, 65);
        impl->sm9_ibe_valid = impl->sm9_ibe_has_gt = true;
        impl->sm9_ibe_has_p1 = table.has_base;
        impl->stats.sm9_mpk_cache_hits++;
        return Status::Ok;
    }

    impl->stats.sm9_mpk_cache_misses++;
    aclrtStream stream = impl->stream;
    impl->sm9_ibe_valid  = false;
    impl->sm9_ibe_has_gt = false;
    impl->sm9_ibe_has_p1 = false;

    // Zero unused table slots and padding before any public snapshot.
    aclError err = ACL_SUCCESS;
    if (impl->reuse_public_tables)
        err = aclrtMemsetAsync(slab, SM9_IBE_CACHE_SLAB_BYTES, 0, SM9_IBE_CACHE_SLAB_BYTES, stream);
    if (err == ACL_SUCCESS) err = aclrtMemsetAsync(d_ok, 64u, 0, 64u, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_mpk, 65u, ppube65, 65u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }
    int build_p1 = need_p1 ? 1 : 0;
    launch_sm9_ibe_prep_mpk_cache_cann(d_mpk, slab, d_ok, build_p1, stream);
    int32_t h_ok = 0;
    err = aclrtMemcpyAsync(&h_ok, sizeof(h_ok), d_ok, sizeof(h_ok), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }
    if (!h_ok) { impl->last_st = Status::InvalidArg; return Status::InvalidArg; }

    if (impl->reuse_public_tables) table.save(ppube65, need_p1, slab);
    std::memcpy(impl->sm9_ibe_key, ppube65, 65);
    impl->sm9_ibe_valid  = true;
    impl->sm9_ibe_has_gt = true;
    impl->sm9_ibe_has_p1 = need_p1;
    return Status::Ok;
}

} // anonymous namespace

// ============================================================================
// Reusable-Workspace SM9 APIs (Typed Status, Cached MPK Slabs, Zero Per-Batch Allocs)
// ============================================================================
Status h1_batch(GpuWorkspace& ws,
                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                uint8_t hid, uint8_t* h1_32_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!id_offsets || !id_lengths || !h1_32_out) return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 32u || n > std::numeric_limits<size_t>::max() / sizeof(size_t))
        return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return Status::Overflow;
    if (id_bytes > 0 && !ids) return Status::InvalidArg;

    auto* impl = ws.impl();
    const size_t off_bytes = n * sizeof(size_t);
    const size_t need = aligned_arena_bytes({id_bytes, off_bytes, off_bytes, n * 32u});
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_ids = id_bytes ? impl->bump_dev<uint8_t>(id_bytes) : nullptr;
    size_t*  d_off = impl->bump_dev<size_t>(n);
    size_t*  d_len = impl->bump_dev<size_t>(n);
    uint8_t* d_out = impl->bump_dev<uint8_t>(n * 32u);
    aclrtStream stream = impl->stream;

    aclError err = ACL_SUCCESS;
    if (id_bytes) err = aclrtMemcpyAsync(d_ids, id_bytes, ids, id_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_off, off_bytes, id_offsets, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_len, off_bytes, id_lengths, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }

    launch_sm9_h1_api_cann(d_ids, d_off, d_len, hid, d_out, (uint64_t)n, sm9_cores(), stream);
    err = aclrtMemcpyAsync(h1_32_out, n * 32u, d_out, n * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }
    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status ibs_sign_batch(GpuWorkspace& ws, const uint8_t ppubs129[129], const uint8_t* dsa65_list,
                      const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                      uint8_t* h32_out, uint8_t* s65_out, size_t n,
                      const uint8_t* optional_r32) {
    if (n == 0) return Status::Ok;
    if (!ppubs129 || !dsa65_list || !msg_offsets || !msg_lengths || !h32_out || !s65_out) return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 65u || n > std::numeric_limits<size_t>::max() / sizeof(size_t))
        return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t msg_bytes = 0;
    if (!sm9_checked_span_end(msg_offsets, msg_lengths, n, msg_bytes)) return Status::Overflow;
    if (msg_bytes > 0 && !msgs) return Status::InvalidArg;

    auto* impl = ws.impl();
    uint8_t* slab = nullptr;
    Status cst = sm9_prepare_ibs_cache_cann(impl, ppubs129, false, slab);
    if (cst != Status::Ok) return cst;

    SecureByteVector h_r(n * 32u);
    if (optional_r32) std::memcpy(h_r.data(), optional_r32, n * 32u);
    else if (!sm9_sample_csprng_scalars(h_r.data(), n)) return Status::RngFailed;

    const size_t off_bytes = n * sizeof(size_t);
    const size_t dev_need = aligned_arena_bytes({msg_bytes, off_bytes, off_bytes, n * 32u, n * 65u, n});
    const size_t sec_need = aligned_arena_bytes({n * 65u, n * 32u});
    Status ast = impl->ensure_dev_arena(dev_need);
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_secret_arena(sec_need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_msgs = msg_bytes ? impl->bump_dev<uint8_t>(msg_bytes) : nullptr;
    size_t*  d_off  = impl->bump_dev<size_t>(n);
    size_t*  d_len  = impl->bump_dev<size_t>(n);
    uint8_t* d_h    = impl->bump_dev<uint8_t>(n * 32u);
    uint8_t* d_s    = impl->bump_dev<uint8_t>(n * 65u);
    uint8_t* d_ret  = impl->bump_dev<uint8_t>(n);
    uint8_t* d_dsa  = impl->bump_secret<uint8_t>(n * 65u);
    uint8_t* d_r    = impl->bump_secret<uint8_t>(n * 32u);
    aclrtStream stream = impl->stream;

    auto fail_acl = [&](aclError e) -> Status {
        impl->scrub_secret_async(); h_r.wipe();
        impl->last_st = cann::err_to_status(e); return impl->last_st;
    };

    aclError err = ACL_SUCCESS;
    if (msg_bytes) err = aclrtMemcpyAsync(d_msgs, msg_bytes, msgs, msg_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_dsa, n * 65u, dsa65_list, n * 65u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_off, off_bytes, msg_offsets, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_len, off_bytes, msg_lengths, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemsetAsync(d_ret, n, 1, n, stream);
    if (err != ACL_SUCCESS) return fail_acl(err);

    std::vector<uint8_t> h_ret(n, 1u);
    Status res_st = Status::VerifyFailed;
    int max_attempts = optional_r32 ? 1 : 8;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        err = aclrtMemcpyAsync(d_r, n * 32u, h_r.data(), n * 32u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
        launch_sm9_ibs_sign_api_cann(slab, d_dsa, d_msgs, d_off, d_len, d_r, d_h, d_s, d_ret, (uint64_t)n, sm9_cores(), stream);
        err = aclrtMemcpyAsync(h_ret.data(), n, d_ret, n, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
        bool any_retry = false, hard_err = false, rng_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_ret[i] == 2u) { hard_err = true; break; }
            if (h_ret[i] != 0u) {
                any_retry = true;
                if (optional_r32) { hard_err = true; break; }
                if (!sm9_sample_csprng_scalar(h_r.data() + i * 32u)) { rng_err = true; break; }
            }
        }
        if (hard_err) { res_st = Status::InvalidArg; break; }
        if (rng_err)  { res_st = Status::RngFailed;  break; }
        if (!any_retry) { res_st = Status::Ok; break; }
    }
    if (res_st == Status::Ok) {
        err = aclrtMemcpyAsync(h32_out, n * 32u, d_h, n * 32u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(s65_out, n * 65u, d_s, n * 65u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
    }
    impl->scrub_secret_async();
    h_r.wipe();
    impl->last_st = res_st;
    return res_st;
}

Status ibs_verify_batch_async(GpuWorkspace& ws, const uint8_t ppubs129[129],
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              const uint8_t* h32_list, const uint8_t* s65_list,
                              uint8_t* valid_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!ppubs129 || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths || !h32_list || !s65_list || !valid_out)
        return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 65u || n > std::numeric_limits<size_t>::max() / sizeof(size_t))
        return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t id_bytes = 0, msg_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes) ||
        !sm9_checked_span_end(msg_offsets, msg_lengths, n, msg_bytes)) return Status::Overflow;
    if ((id_bytes > 0 && !ids) || (msg_bytes > 0 && !msgs)) return Status::InvalidArg;

    auto* impl = ws.impl();
    uint8_t* slab = nullptr;
    Status cst = sm9_prepare_ibs_cache_cann(impl, ppubs129, true, slab);
    if (cst != Status::Ok) return cst;

    const size_t off_bytes = n * sizeof(size_t);
    const size_t need = aligned_arena_bytes({
        id_bytes, msg_bytes, off_bytes, off_bytes, off_bytes, off_bytes, n * 32u, n * 65u, n});
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_ids  = id_bytes  ? impl->bump_dev<uint8_t>(id_bytes)  : nullptr;
    uint8_t* d_msgs = msg_bytes ? impl->bump_dev<uint8_t>(msg_bytes) : nullptr;
    size_t*  d_ioff = impl->bump_dev<size_t>(n);
    size_t*  d_ilen = impl->bump_dev<size_t>(n);
    size_t*  d_moff = impl->bump_dev<size_t>(n);
    size_t*  d_mlen = impl->bump_dev<size_t>(n);
    uint8_t* d_h    = impl->bump_dev<uint8_t>(n * 32u);
    uint8_t* d_s    = impl->bump_dev<uint8_t>(n * 65u);
    uint8_t* d_v    = impl->bump_dev<uint8_t>(n);
    aclrtStream stream = impl->stream;

    aclError err = ACL_SUCCESS;
    if (id_bytes)  err = aclrtMemcpyAsync(d_ids,  id_bytes,  ids,  id_bytes,  ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS && msg_bytes) err = aclrtMemcpyAsync(d_msgs, msg_bytes, msgs, msg_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_ioff, off_bytes, id_offsets,  off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_ilen, off_bytes, id_lengths,  off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_moff, off_bytes, msg_offsets, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_mlen, off_bytes, msg_lengths, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_h,    n * 32u,   h32_list,    n * 32u,   ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_s,    n * 65u,   s65_list,    n * 65u,   ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }

    launch_sm9_ibs_verify_api_cann(slab, d_ids, d_ioff, d_ilen, d_msgs, d_moff, d_mlen, d_h, d_s, d_v, (uint64_t)n, sm9_cores(), stream);
    err = aclrtMemcpyAsync(valid_out, n, d_v, n, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err != ACL_SUCCESS) { impl->last_st = cann::err_to_status(err); return impl->last_st; }
    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status ibs_verify_batch(GpuWorkspace& ws, const uint8_t ppubs129[129],
                        const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                        const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                        const uint8_t* h32_list, const uint8_t* s65_list,
                        uint8_t* valid_out, size_t n) {
    Status st = ibs_verify_batch_async(ws, ppubs129, ids, id_offsets, id_lengths,
                                       msgs, msg_offsets, msg_lengths, h32_list, s65_list, valid_out, n);
    if (st != Status::Ok || n == 0) return st;
    return ws.synchronize();
}

Status ibe_kem_encap_batch(GpuWorkspace& ws, const uint8_t ppube65[65],
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           size_t klen, uint8_t* c65_out, uint8_t* key_out, size_t n,
                           const uint8_t* optional_r32) {
    if (n == 0) return Status::Ok;
    if (!ppube65 || !id_offsets || !id_lengths || !c65_out || !key_out || klen == 0 || klen > (size_t)INT_MAX)
        return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 65u || n > std::numeric_limits<size_t>::max() / klen ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return Status::Overflow;
    if (id_bytes > 0 && !ids) return Status::InvalidArg;

    auto* impl = ws.impl();
    uint8_t* slab = nullptr;
    Status cst = sm9_prepare_ibe_cache_cann(impl, ppube65, true, slab);
    if (cst != Status::Ok) return cst;

    SecureByteVector h_r(n * 32u);
    if (optional_r32) std::memcpy(h_r.data(), optional_r32, n * 32u);
    else if (!sm9_sample_csprng_scalars(h_r.data(), n)) return Status::RngFailed;

    const size_t off_bytes = n * sizeof(size_t);
    const size_t dev_need = aligned_arena_bytes({id_bytes, off_bytes, off_bytes, n * 65u, n});
    const size_t sec_need = aligned_arena_bytes({n * 32u, n * klen});
    Status ast = impl->ensure_dev_arena(dev_need);
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_secret_arena(sec_need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_ids = id_bytes ? impl->bump_dev<uint8_t>(id_bytes) : nullptr;
    size_t*  d_off = impl->bump_dev<size_t>(n);
    size_t*  d_len = impl->bump_dev<size_t>(n);
    uint8_t* d_c   = impl->bump_dev<uint8_t>(n * 65u);
    uint8_t* d_ret = impl->bump_dev<uint8_t>(n);
    uint8_t* d_r   = impl->bump_secret<uint8_t>(n * 32u);
    uint8_t* d_k   = impl->bump_secret<uint8_t>(n * klen);
    aclrtStream stream = impl->stream;

    auto fail_acl = [&](aclError e) -> Status {
        impl->scrub_secret_async(); h_r.wipe();
        impl->last_st = cann::err_to_status(e); return impl->last_st;
    };

    aclError err = ACL_SUCCESS;
    if (id_bytes) err = aclrtMemcpyAsync(d_ids, id_bytes, ids, id_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_off, off_bytes, id_offsets, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_len, off_bytes, id_lengths, off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemsetAsync(d_ret, n, 1, n, stream);
    if (err != ACL_SUCCESS) return fail_acl(err);

    std::vector<uint8_t> h_ret(n, 1u);
    Status res_st = Status::VerifyFailed;
    int max_attempts = optional_r32 ? 1 : 8;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        err = aclrtMemcpyAsync(d_r, n * 32u, h_r.data(), n * 32u, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
        launch_sm9_ibe_encap_api_cann(slab, d_ids, d_off, d_len, d_r, (uint64_t)klen, d_c, d_k, d_ret, (uint64_t)n, sm9_cores(), stream);
        err = aclrtMemcpyAsync(h_ret.data(), n, d_ret, n, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
        bool any_retry = false, hard_err = false, rng_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_ret[i] == 2u) { hard_err = true; break; }
            if (h_ret[i] != 0u) {
                any_retry = true;
                if (optional_r32) { hard_err = true; break; }
                if (!sm9_sample_csprng_scalar(h_r.data() + i * 32u)) { rng_err = true; break; }
            }
        }
        if (hard_err) { res_st = Status::InvalidArg; break; }
        if (rng_err)  { res_st = Status::RngFailed;  break; }
        if (!any_retry) { res_st = Status::Ok; break; }
    }
    if (res_st == Status::Ok) {
        err = aclrtMemcpyAsync(c65_out, n * 65u, d_c, n * 65u, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(key_out, n * klen, d_k, n * klen, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
    }
    impl->scrub_secret_async();
    h_r.wipe();
    impl->last_st = res_st;
    return res_st;
}

Status ibe_kem_decap_batch(GpuWorkspace& ws, const uint8_t* deb129_list,
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           const uint8_t* c65_list, size_t klen, uint8_t* key_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!deb129_list || !id_offsets || !id_lengths || !c65_list || !key_out || klen == 0 || klen > (size_t)INT_MAX)
        return Status::InvalidArg;
    if (n > std::numeric_limits<size_t>::max() / 129u || n > std::numeric_limits<size_t>::max() / klen ||
        n > std::numeric_limits<size_t>::max() / sizeof(size_t)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return Status::Overflow;
    if (id_bytes > 0 && !ids) return Status::InvalidArg;

    auto* impl = ws.impl();
    const size_t off_bytes = n * sizeof(size_t);
    const size_t dev_need = aligned_arena_bytes({id_bytes, off_bytes, off_bytes, n * 65u, n});
    const size_t sec_need = aligned_arena_bytes({n * 129u, n * klen});
    Status ast = impl->ensure_dev_arena(dev_need);
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_secret_arena(sec_need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_ids = id_bytes ? impl->bump_dev<uint8_t>(id_bytes) : nullptr;
    size_t*  d_off = impl->bump_dev<size_t>(n);
    size_t*  d_len = impl->bump_dev<size_t>(n);
    uint8_t* d_c   = impl->bump_dev<uint8_t>(n * 65u);
    uint8_t* d_ok  = impl->bump_dev<uint8_t>(n);
    uint8_t* d_de  = impl->bump_secret<uint8_t>(n * 129u);
    uint8_t* d_k   = impl->bump_secret<uint8_t>(n * klen);
    aclrtStream stream = impl->stream;

    auto fail_acl = [&](aclError e) -> Status {
        impl->scrub_secret_async(); impl->last_st = cann::err_to_status(e); return impl->last_st;
    };

    aclError err = ACL_SUCCESS;
    if (id_bytes) err = aclrtMemcpyAsync(d_ids, id_bytes, ids, id_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_de,  n * 129u,  deb129_list, n * 129u,  ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_off, off_bytes, id_offsets,  off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_len, off_bytes, id_lengths,  off_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err == ACL_SUCCESS) err = aclrtMemcpyAsync(d_c,   n * 65u,   c65_list,    n * 65u,   ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return fail_acl(err);

    launch_sm9_ibe_decap_api_cann(d_de, d_ids, d_off, d_len, d_c, (uint64_t)klen, d_k, d_ok, (uint64_t)n, sm9_cores(), stream);
    std::vector<uint8_t> h_ok(n, 0u);
    err = aclrtMemcpyAsync(h_ok.data(), n, d_ok, n, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) return fail_acl(err);

    bool all_ok = true;
    for (uint8_t v : h_ok) if (!v) all_ok = false;
    Status res_st = all_ok ? Status::Ok : Status::VerifyFailed;
    if (all_ok) {
        err = aclrtMemcpyAsync(key_out, n * klen, d_k, n * klen, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err == ACL_SUCCESS) err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return fail_acl(err);
    }
    impl->scrub_secret_async();
    impl->last_st = res_st;
    return res_st;
}

// ============================================================================
// Legacy Stateless SM9 Public APIs (sm9_*_cuda)
// ============================================================================
bool sm9_h1_batch_cuda(const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                       uint8_t hid, uint8_t* h1_32_out, size_t n) {
    if (n == 0) return true;
    GpuWorkspace ws(0);
    if (!ws.is_valid()) return false;
    return h1_batch(ws, ids, id_offsets, id_lengths, hid, h1_32_out, n) == Status::Ok;
}

bool sm9_ibs_master_pubkey_cuda(const uint8_t ks32[32], uint8_t ppubs129_out[129]) {
    if (!ks32 || !ppubs129_out || !sm9_scalar_is_valid_host(ks32)) return false;
    if (!cann::ensure_init()) return false;
    aclrtStream s = nullptr; if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    cann::CannBuffer<uint8_t> d_ks, d_out; cann::CannBuffer<int32_t> d_ok;
    bool res = false;
    if (d_ks.alloc(32) == ACL_SUCCESS && d_out.alloc(129) == ACL_SUCCESS && d_ok.alloc(16) == ACL_SUCCESS) {
        if (aclrtMemcpy(d_ks.get(), 32, ks32, 32, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) {
            launch_sm9_ibs_mpk_api_cann(d_ks.get(), d_out.get(), d_ok.get(), s);
            if (aclrtSynchronizeStream(s) == ACL_SUCCESS) {
                int32_t h_ok = 0;
                if (aclrtMemcpy(&h_ok, 4, d_ok.get(), 4, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS && h_ok) {
                    res = (aclrtMemcpy(ppubs129_out, 129, d_out.get(), 129, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                }
            }
        }
        aclrtMemset(d_ks.get(), 32, 0, 32);
    }
    aclrtDestroyStream(s);
    return res;
}

bool sm9_ibe_master_pubkey_cuda(const uint8_t ke32[32], uint8_t ppube65_out[65]) {
    if (!ke32 || !ppube65_out || !sm9_scalar_is_valid_host(ke32)) return false;
    if (!cann::ensure_init()) return false;
    aclrtStream s = nullptr; if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    cann::CannBuffer<uint8_t> d_ke, d_out; cann::CannBuffer<int32_t> d_ok;
    bool res = false;
    if (d_ke.alloc(32) == ACL_SUCCESS && d_out.alloc(65) == ACL_SUCCESS && d_ok.alloc(16) == ACL_SUCCESS) {
        if (aclrtMemcpy(d_ke.get(), 32, ke32, 32, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) {
            launch_sm9_ibe_mpk_api_cann(d_ke.get(), d_out.get(), d_ok.get(), s);
            if (aclrtSynchronizeStream(s) == ACL_SUCCESS) {
                int32_t h_ok = 0;
                if (aclrtMemcpy(&h_ok, 4, d_ok.get(), 4, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS && h_ok) {
                    res = (aclrtMemcpy(ppube65_out, 65, d_out.get(), 65, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                }
            }
        }
        aclrtMemset(d_ke.get(), 32, 0, 32);
    }
    aclrtDestroyStream(s);
    return res;
}

bool sm9_ibs_keygen_batch_cuda(const uint8_t ks32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* dsa65_out, size_t n) {
    if (n == 0) return true;
    if (!ks32 || !id_offsets || !id_lengths || !dsa65_out || !sm9_scalar_is_valid_host(ks32)) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !ids) return false;
    if (!cann::ensure_init()) return false;

    uint32_t cores = sm9_cores();
    aclrtStream s = nullptr; if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    cann::CannBuffer<uint8_t> d_ks, d_ids, d_out;
    cann::CannBuffer<size_t>  d_off, d_len;
    cann::CannBuffer<int32_t> d_err;
    bool res = false;
    if (d_ks.alloc(32) == ACL_SUCCESS && (!id_bytes || d_ids.alloc(id_bytes) == ACL_SUCCESS) &&
        d_off.alloc(n) == ACL_SUCCESS && d_len.alloc(n) == ACL_SUCCESS &&
        d_out.alloc(n * 65u) == ACL_SUCCESS && d_err.alloc((size_t)cores * 16u) == ACL_SUCCESS) {
        bool cp = (aclrtMemcpy(d_ks.get(), 32, ks32, 32, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (!id_bytes || aclrtMemcpy(d_ids.get(), id_bytes, ids, id_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_off.get(), n * sizeof(size_t), id_offsets, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_len.get(), n * sizeof(size_t), id_lengths, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemset(d_err.get(), (size_t)cores * 64u, 0, (size_t)cores * 64u) == ACL_SUCCESS);
        if (cp) {
            launch_sm9_ibs_keygen_api_cann(d_ks.get(), d_ids.get(), d_off.get(), d_len.get(), d_out.get(), d_err.get(), (uint64_t)n, cores, s);
            if (aclrtSynchronizeStream(s) == ACL_SUCCESS) {
                std::vector<int32_t> h_err((size_t)cores * 16u, 0);
                if (aclrtMemcpy(h_err.data(), h_err.size() * 4u, d_err.get(), h_err.size() * 4u, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
                    int32_t any_err = 0; for (uint32_t b = 0; b < cores; ++b) any_err |= h_err[b * 16u];
                    if (!any_err) res = (aclrtMemcpy(dsa65_out, n * 65u, d_out.get(), n * 65u, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                }
            }
        }
        aclrtMemset(d_ks.get(), 32, 0, 32);
        aclrtMemset(d_out.get(), n * 65u, 0, n * 65u);
    }
    aclrtDestroyStream(s);
    return res;
}

static bool sm9_g2_keygen_impl(const uint8_t ke32[32], uint8_t hid,
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* de129_out, size_t n) {
    if (n == 0) return true;
    if (!ke32 || !id_offsets || !id_lengths || !de129_out || !sm9_scalar_is_valid_host(ke32)) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(id_offsets, id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !ids) return false;
    if (!cann::ensure_init()) return false;

    uint32_t cores = sm9_cores();
    aclrtStream s = nullptr; if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    cann::CannBuffer<uint8_t> d_ke, d_ids, d_out;
    cann::CannBuffer<size_t>  d_off, d_len;
    cann::CannBuffer<int32_t> d_err;
    bool res = false;
    if (d_ke.alloc(32) == ACL_SUCCESS && (!id_bytes || d_ids.alloc(id_bytes) == ACL_SUCCESS) &&
        d_off.alloc(n) == ACL_SUCCESS && d_len.alloc(n) == ACL_SUCCESS &&
        d_out.alloc(n * 129u) == ACL_SUCCESS && d_err.alloc((size_t)cores * 16u) == ACL_SUCCESS) {
        bool cp = (aclrtMemcpy(d_ke.get(), 32, ke32, 32, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (!id_bytes || aclrtMemcpy(d_ids.get(), id_bytes, ids, id_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_off.get(), n * sizeof(size_t), id_offsets, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_len.get(), n * sizeof(size_t), id_lengths, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemset(d_err.get(), (size_t)cores * 64u, 0, (size_t)cores * 64u) == ACL_SUCCESS);
        if (cp) {
            launch_sm9_ibe_keygen_api_cann(d_ke.get(), hid, d_ids.get(), d_off.get(), d_len.get(), d_out.get(), d_err.get(), (uint64_t)n, cores, s);
            if (aclrtSynchronizeStream(s) == ACL_SUCCESS) {
                std::vector<int32_t> h_err((size_t)cores * 16u, 0);
                if (aclrtMemcpy(h_err.data(), h_err.size() * 4u, d_err.get(), h_err.size() * 4u, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
                    int32_t any_err = 0; for (uint32_t b = 0; b < cores; ++b) any_err |= h_err[b * 16u];
                    if (!any_err) res = (aclrtMemcpy(de129_out, n * 129u, d_out.get(), n * 129u, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                }
            }
        }
        aclrtMemset(d_ke.get(), 32, 0, 32);
        aclrtMemset(d_out.get(), n * 129u, 0, n * 129u);
    }
    aclrtDestroyStream(s);
    return res;
}

bool sm9_ibe_keygen_batch_cuda(const uint8_t ke32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* deb129_out, size_t n) {
    return sm9_g2_keygen_impl(ke32, HID_ENC, ids, id_offsets, id_lengths, deb129_out, n);
}

bool sm9_ka_keygen_batch_cuda(const uint8_t ke32[32],
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              uint8_t* de129_out, size_t n) {
    return sm9_g2_keygen_impl(ke32, HID_EXCH, ids, id_offsets, id_lengths, de129_out, n);
}

bool sm9_ibs_sign_batch_cuda(const uint8_t ppubs129[129], const uint8_t* dsa65_list,
                             const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                             uint8_t* h32_out, uint8_t* s65_out, size_t n,
                             const uint8_t* optional_r32) {
    if (n == 0) return true;
    GpuWorkspace ws(0);
    if (!ws.is_valid()) return false;
    ws.impl()->reuse_public_tables = true;
    return ibs_sign_batch(ws, ppubs129, dsa65_list, msgs, msg_offsets, msg_lengths, h32_out, s65_out, n, optional_r32) == Status::Ok;
}

bool sm9_ibs_verify_batch_cuda(const uint8_t ppubs129[129],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                               const uint8_t* h32_list, const uint8_t* s65_list,
                               uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    GpuWorkspace ws(0);
    if (!ws.is_valid()) return false;
    ws.impl()->reuse_public_tables = true;
    return ibs_verify_batch(ws, ppubs129, ids, id_offsets, id_lengths, msgs, msg_offsets, msg_lengths, h32_list, s65_list, valid_out, n) == Status::Ok;
}

bool sm9_ibe_kem_encap_batch_cuda(const uint8_t ppube65[65],
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  size_t klen, uint8_t* c65_out, uint8_t* key_out, size_t n,
                                  const uint8_t* optional_r32) {
    if (n == 0) return true;
    GpuWorkspace ws(0);
    if (!ws.is_valid()) return false;
    ws.impl()->reuse_public_tables = true;
    return ibe_kem_encap_batch(ws, ppube65, ids, id_offsets, id_lengths, klen, c65_out, key_out, n, optional_r32) == Status::Ok;
}

bool sm9_ibe_kem_decap_batch_cuda(const uint8_t* deb129_list,
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  const uint8_t* c65_list, size_t klen, uint8_t* key_out, size_t n) {
    if (n == 0) return true;
    GpuWorkspace ws(0);
    if (!ws.is_valid()) return false;
    return ibe_kem_decap_batch(ws, deb129_list, ids, id_offsets, id_lengths, c65_list, klen, key_out, n) == Status::Ok;
}

bool sm9_ka_msg_exchange_batch_cuda(const uint8_t ppube65[65],
                                    const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                    const uint8_t* r32_list, uint8_t* r_pt65_out, size_t n) {
    if (n == 0) return true;
    if (!ppube65 || !peer_id_offsets || !peer_id_lengths || !r32_list || !r_pt65_out) return false;
    size_t id_bytes = 0;
    if (!sm9_checked_span_end(peer_id_offsets, peer_id_lengths, n, id_bytes)) return false;
    if (id_bytes > 0 && !peer_ids) return false;
    if (!cann::ensure_init()) return false;

    uint32_t cores = sm9_cores();
    aclrtStream s = nullptr; if (aclrtCreateStream(&s) != ACL_SUCCESS) return false;
    cann::CannBuffer<uint8_t> d_mpk, d_ids, d_r, d_out, d_ok;
    cann::CannBuffer<size_t> d_off, d_len;
    bool res = false;
    if (d_mpk.alloc(65) == ACL_SUCCESS && (!id_bytes || d_ids.alloc(id_bytes) == ACL_SUCCESS) &&
        d_off.alloc(n) == ACL_SUCCESS && d_len.alloc(n) == ACL_SUCCESS &&
        d_r.alloc(n * 32u) == ACL_SUCCESS && d_out.alloc(n * 65u) == ACL_SUCCESS && d_ok.alloc(n) == ACL_SUCCESS) {
        bool cp = (aclrtMemcpy(d_mpk.get(), 65, ppube65, 65, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (!id_bytes || aclrtMemcpy(d_ids.get(), id_bytes, peer_ids, id_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_off.get(), n * sizeof(size_t), peer_id_offsets, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_len.get(), n * sizeof(size_t), peer_id_lengths, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_r.get(), n * 32u, r32_list, n * 32u, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        if (cp) {
            launch_sm9_ka_msgexch_api_cann(d_mpk.get(), nullptr, d_ids.get(), d_off.get(), d_len.get(), d_r.get(), d_out.get(), d_ok.get(), (uint64_t)n, cores, s);
            if (aclrtSynchronizeStream(s) == ACL_SUCCESS) {
                std::vector<uint8_t> h_ok(n, 0u);
                if (aclrtMemcpy(h_ok.data(), n, d_ok.get(), n, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
                    bool all_ok = true; for (uint8_t v : h_ok) if (!v) all_ok = false;
                    if (all_ok) res = (aclrtMemcpy(r_pt65_out, n * 65u, d_out.get(), n * 65u, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                }
            }
        }
        aclrtMemset(d_r.get(), n * 32u, 0, n * 32u);
    }
    aclrtDestroyStream(s);
    return res;
}

bool sm9_ka_session_key_batch_cuda(bool is_initiator, const uint8_t ppube65[65],
                                   const uint8_t* self_de129_list, const uint8_t* self_r32_list,
                                   const uint8_t* self_R65_list, const uint8_t* peer_R65_list,
                                   const uint8_t* self_ids, const size_t* self_id_offsets, const size_t* self_id_lengths,
                                   const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                   size_t klen, uint8_t* sk_out, size_t n) {
    if (n == 0) return true;
    if (!ppube65 || !self_de129_list || !self_r32_list || !self_R65_list || !peer_R65_list ||
        !self_id_offsets || !self_id_lengths || !peer_id_offsets || !peer_id_lengths || !sk_out || klen == 0 || klen > (size_t)INT_MAX)
        return false;
    size_t sid_bytes = 0, pid_bytes = 0;
    if (!sm9_checked_span_end(self_id_offsets, self_id_lengths, n, sid_bytes) ||
        !sm9_checked_span_end(peer_id_offsets, peer_id_lengths, n, pid_bytes)) return false;
    if ((sid_bytes > 0 && !self_ids) || (pid_bytes > 0 && !peer_ids)) return false;
    if (!cann::ensure_init()) return false;

    GpuWorkspace ws(0);
    if (!ws.is_valid()) return false;
    ws.impl()->reuse_public_tables = true;
    uint8_t* slab = nullptr;
    if (sm9_prepare_ibe_cache_cann(ws.impl(), ppube65, false, slab) != Status::Ok) return false;

    uint32_t cores = sm9_cores();
    aclrtStream s = ws.impl()->stream;
    cann::CannBuffer<uint8_t> d_de, d_r, d_sR, d_pR, d_sids, d_pids, d_sk, d_ok;
    cann::CannBuffer<size_t> d_soff, d_slen, d_poff, d_plen;
    bool res = false;
    if (d_de.alloc(n * 129u) == ACL_SUCCESS && d_r.alloc(n * 32u) == ACL_SUCCESS &&
        d_sR.alloc(n * 65u) == ACL_SUCCESS && d_pR.alloc(n * 65u) == ACL_SUCCESS &&
        (!sid_bytes || d_sids.alloc(sid_bytes) == ACL_SUCCESS) &&
        (!pid_bytes || d_pids.alloc(pid_bytes) == ACL_SUCCESS) &&
        d_soff.alloc(n) == ACL_SUCCESS && d_slen.alloc(n) == ACL_SUCCESS &&
        d_poff.alloc(n) == ACL_SUCCESS && d_plen.alloc(n) == ACL_SUCCESS &&
        d_sk.alloc(n * klen) == ACL_SUCCESS && d_ok.alloc(n) == ACL_SUCCESS) {
        bool cp = (aclrtMemcpy(d_de.get(), n * 129u, self_de129_list, n * 129u, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_r.get(),  n * 32u,  self_r32_list,  n * 32u,  ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_sR.get(), n * 65u,  self_R65_list,  n * 65u,  ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_pR.get(), n * 65u,  peer_R65_list,  n * 65u,  ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (!sid_bytes || aclrtMemcpy(d_sids.get(), sid_bytes, self_ids, sid_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (!pid_bytes || aclrtMemcpy(d_pids.get(), pid_bytes, peer_ids, pid_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_soff.get(), n * sizeof(size_t), self_id_offsets, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_slen.get(), n * sizeof(size_t), self_id_lengths, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_poff.get(), n * sizeof(size_t), peer_id_offsets, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  (aclrtMemcpy(d_plen.get(), n * sizeof(size_t), peer_id_lengths, n * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        if (cp) {
            launch_sm9_ka_sesskey_api_cann(is_initiator ? 1 : 0, slab, d_de.get(), d_r.get(), d_sR.get(), d_pR.get(),
                d_sids.get(), d_soff.get(), d_slen.get(), d_pids.get(), d_poff.get(), d_plen.get(),
                (uint64_t)klen, d_sk.get(), d_ok.get(), (uint64_t)n, cores, s);
            if (aclrtSynchronizeStream(s) == ACL_SUCCESS) {
                std::vector<uint8_t> h_ok(n, 0u);
                if (aclrtMemcpy(h_ok.data(), n, d_ok.get(), n, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
                    bool all_ok = true; for (uint8_t v : h_ok) if (!v) all_ok = false;
                    if (all_ok) res = (aclrtMemcpy(sk_out, n * klen, d_sk.get(), n * klen, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                }
            }
        }
        aclrtMemset(d_de.get(), n * 129u, 0, n * 129u);
        aclrtMemset(d_r.get(), n * 32u, 0, n * 32u);
        aclrtMemset(d_sk.get(), n * klen, 0, n * klen);
    }
    return res;
}

} // namespace sm9
} // namespace guomi
