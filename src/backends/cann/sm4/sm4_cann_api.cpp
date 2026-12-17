#include "guomi_gpu/sm4.h"
#include "backends/cann/sm4/sm4_cann_internal.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include <algorithm>
#include <cstring>
#include <mutex>

namespace guomi {
namespace sm4 {

namespace cann_impl {

const void* get_sm4_device_tables() {
    static std::once_flag once;
    static void* d_tables = nullptr;
    std::call_once(once, []() {
        if (!cann::ensure_init()) return;
        static const uint8_t SBOX[256] = {
            0xd6,0x90,0xe9,0xfe,0xcc,0xe1,0x3d,0xb7,0x16,0xb6,0x14,0xc2,0x28,0xfb,0x2c,0x05,
            0x2b,0x67,0x9a,0x76,0x2a,0xbe,0x04,0xc3,0xaa,0x44,0x13,0x26,0x49,0x86,0x06,0x99,
            0x9c,0x42,0x50,0xf4,0x91,0xef,0x98,0x7a,0x33,0x54,0x0b,0x43,0xed,0xcf,0xac,0x62,
            0xe4,0xb3,0x1c,0xa9,0xc9,0x08,0xe8,0x95,0x80,0xdf,0x94,0xfa,0x75,0x8f,0x3f,0xa6,
            0x47,0x07,0xa7,0xfc,0xf3,0x73,0x17,0xba,0x83,0x59,0x3c,0x19,0xe6,0x85,0x4f,0xa8,
            0x68,0x6b,0x81,0xb2,0x71,0x64,0xda,0x8b,0xf8,0xeb,0x0f,0x4b,0x70,0x56,0x9d,0x35,
            0x1e,0x24,0x0e,0x5e,0x63,0x58,0xd1,0xa2,0x25,0x22,0x7c,0x3b,0x01,0x21,0x78,0x87,
            0xd4,0x00,0x46,0x57,0x9f,0xd3,0x27,0x52,0x4c,0x36,0x02,0xe7,0xa0,0xc4,0xc8,0x9e,
            0xea,0xbf,0x8a,0xd2,0x40,0xc7,0x38,0xb5,0xa3,0xf7,0xf2,0xce,0xf9,0x61,0x15,0xa1,
            0xe0,0xae,0x5d,0xa4,0x9b,0x34,0x1a,0x55,0xad,0x93,0x32,0x30,0xf5,0x8c,0xb1,0xe3,
            0x1d,0xf6,0xe2,0x2e,0x82,0x66,0xca,0x60,0xc0,0x29,0x23,0xab,0x0d,0x53,0x4e,0x6f,
            0xd5,0xdb,0x37,0x45,0xde,0xfd,0x8e,0x2f,0x03,0xff,0x6a,0x72,0x6d,0x6c,0x5b,0x51,
            0x8d,0x1b,0xaf,0x92,0xbb,0xdd,0xbc,0x7f,0x11,0xd9,0x5c,0x41,0x1f,0x10,0x5a,0xd8,
            0x0a,0xc1,0x31,0x88,0xa5,0xcd,0x7b,0xbd,0x2d,0x74,0xd0,0x12,0xb8,0xe5,0xb4,0xb0,
            0x89,0x69,0x97,0x4a,0x0c,0x96,0x77,0x7e,0x65,0xb9,0xf1,0x09,0xc5,0x6e,0xc6,0x84,
            0x18,0xf0,0x7d,0xec,0x3a,0xdc,0x4d,0x20,0x79,0xee,0x5f,0x3e,0xd7,0xcb,0x39,0x48
        };
        auto rotl = [](uint32_t x, int n) { return (x << n) | (x >> (32 - n)); };
        auto L1 = [&](uint32_t b) { return b ^ rotl(b, 2) ^ rotl(b, 10) ^ rotl(b, 18) ^ rotl(b, 24); };
        uint32_t tabs[4 * 256];
        for (int i = 0; i < 256; ++i) {
            uint32_t s = SBOX[i];
            tabs[0 * 256 + i] = L1(s << 24);
            tabs[1 * 256 + i] = L1(s << 16);
            tabs[2 * 256 + i] = L1(s << 8);
            tabs[3 * 256 + i] = L1(s);
        }
        if (aclrtMalloc(&d_tables, sizeof(tabs), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) {
            if (aclrtMemcpy(d_tables, sizeof(tabs), tabs, sizeof(tabs), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
                (void)aclrtFree(d_tables);
                d_tables = nullptr;
            }
        }
    });
    return d_tables;
}

} // namespace cann_impl

namespace {

inline uint32_t load_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

inline void store_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)v;
}

inline void ctr_add_host(uint8_t ctr[16], uint64_t inc, CtrMode mode, bool& wrapped128) {
    if (inc == 0) return;
    if (mode == CtrMode::CTR32) {
        uint32_t v = load_be32(ctr + 12);
        store_be32(ctr + 12, v + (uint32_t)inc);
        return;
    }
    uint64_t lo = ((uint64_t)load_be32(ctr + 8) << 32) | (uint64_t)load_be32(ctr + 12);
    uint64_t hi = ((uint64_t)load_be32(ctr + 0) << 32) | (uint64_t)load_be32(ctr + 4);
    uint64_t new_lo = lo + inc;
    uint64_t carry = (new_lo < lo) ? 1ULL : 0ULL;
    uint64_t new_hi = hi + carry;
    if (new_hi < hi) wrapped128 = true;
    store_be32(ctr + 0,  (uint32_t)(new_hi >> 32));
    store_be32(ctr + 4,  (uint32_t)(new_hi));
    store_be32(ctr + 8,  (uint32_t)(new_lo >> 32));
    store_be32(ctr + 12, (uint32_t)(new_lo));
}

bool ctr_check_budget(const Sm4CtrState& st, uint64_t need_blocks, bool allow_ctr32_wrap) {
    if (need_blocks == 0) return true;
    if (st.mode == CtrMode::CTR32 && !allow_ctr32_wrap) {
        constexpr uint64_t MAX_CTR32 = 1ULL << 32;
        if (st.blocks_processed >= MAX_CTR32 || need_blocks > MAX_CTR32 - st.blocks_processed) {
            return false;
        }
    }
    if (st.mode == CtrMode::CTR128) {
        if (st.ctr128_wrapped) return false;
        // Check if adding need_blocks wraps past 2^128
        uint64_t hi = ((uint64_t)load_be32(st.ctr + 0) << 32) | (uint64_t)load_be32(st.ctr + 4);
        uint64_t lo = ((uint64_t)load_be32(st.ctr + 8) << 32) | (uint64_t)load_be32(st.ctr + 12);
        if (hi == UINT64_MAX && need_blocks > (UINT64_MAX - lo) + 1ULL) {
            return false;
        }
        if (hi == UINT64_MAX && lo > 0 && need_blocks > (UINT64_MAX - lo) + 1ULL) return false;
        // Note: if hi==UINT64_MAX and lo==0, remaining is 2^64 blocks; any uint64_t < 2^64 fits.
        // If hi==UINT64_MAX and lo > 0, remaining blocks = (UINT64_MAX - lo) + 1.
        if (hi == UINT64_MAX && lo != 0 && (need_blocks - 1ULL) > (UINT64_MAX - lo)) {
            return false;
        }
    }
    return true;
}

} // namespace

bool sm4_ecb_crypt_cuda(const uint8_t key[16], const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool decrypt) {
    if (len_bytes == 0) return true;
    if (!key || !in || !out || (len_bytes % 16u) != 0) return false;
    if (!cann::ensure_init()) return false;
    const void* d_tab = cann_impl::get_sm4_device_tables();
    if (!d_tab) return false;

    uint32_t rk[32];
    SecureZeroGuard rk_guard(rk, sizeof(rk));
    sm4_set_key_cpu(key, rk, decrypt);

    const uint64_t n_blocks = len_bytes / 16u;
    cann::CannBuffer<uint32_t> d_rk(true);
    cann::CannBuffer<uint8_t> d_in, d_out;
    if (d_rk.alloc(32) != ACL_SUCCESS) return false;
    if (d_in.alloc(len_bytes) != ACL_SUCCESS) return false;
    if (d_out.alloc(len_bytes) != ACL_SUCCESS) return false;

    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return false;
    bool ok = true;
    if (aclrtMemcpyAsync(d_rk.get(), d_rk.bytes, rk, sizeof(rk), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
    if (ok && aclrtMemcpyAsync(d_in.get(), d_in.bytes, in, len_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
    if (ok) {
        cann_impl::launch_sm4_ecb(d_in.get(), d_out.get(), d_rk.get(), d_tab,
                                  n_blocks, cann::aiv_core_count(), stream);
        if (aclrtMemcpyAsync(out, len_bytes, d_out.get(), len_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) ok = false;
    }
    if (ok && aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
    (void)aclrtDestroyStream(stream);
    return ok;
}

bool sm4_ctr_crypt_cuda(Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool allow_ctr32_wrap) {
    if (len_bytes == 0) return true;
    if (!in || !out) return false;
    if (st.ks_used > 16u) return false;

    // Atomic contract: compute required new blocks and validate BEFORE mutating st or out!
    const size_t avail_ks = 16u - st.ks_used;
    const size_t head_bytes = std::min(len_bytes, avail_ks);
    const size_t rem_after_head = len_bytes - head_bytes;
    const uint64_t full_blocks = rem_after_head / 16u;
    const size_t tail_bytes = rem_after_head % 16u;
    const uint64_t need_blocks = full_blocks + (tail_bytes ? 1ULL : 0ULL);

    if (!ctr_check_budget(st, need_blocks, allow_ctr32_wrap)) return false;

    // Small payload (< 256 blocks): CPU is sub-microsecond and avoids H2D/D2H roundtrip
    if (need_blocks < 256ULL) {
        return sm4_ctr_crypt_cpu(st, in, out, len_bytes, allow_ctr32_wrap) == Status::Ok;
    }

    if (!cann::ensure_init()) return false;
    const void* d_tab = cann_impl::get_sm4_device_tables();
    if (!d_tab) return false;

    uint32_t rk[32];
    SecureZeroGuard rk_guard(rk, sizeof(rk));
    sm4_set_key_cpu(st.key, rk, false);

    // Prepare NPU execution on full_blocks BEFORE mutating out/st (supports in-place in==out safely!)
    const size_t npu_bytes = (size_t)full_blocks * 16u;
    cann::CannBuffer<uint32_t> d_rk(true);
    cann::CannBuffer<uint8_t> d_in, d_out;
    if (d_rk.alloc(32) != ACL_SUCCESS) return false;
    if (d_in.alloc(npu_bytes) != ACL_SUCCESS) return false;
    if (d_out.alloc(npu_bytes) != ACL_SUCCESS) return false;

    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return false;

    uint32_t iv0 = load_be32(st.ctr + 0);
    uint32_t iv1 = load_be32(st.ctr + 4);
    uint32_t iv2 = load_be32(st.ctr + 8);
    uint32_t iv3 = load_be32(st.ctr + 12);

    bool ok = true;
    if (aclrtMemcpyAsync(d_rk.get(), d_rk.bytes, rk, sizeof(rk), ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
    if (ok && aclrtMemcpyAsync(d_in.get(), d_in.bytes, in + head_bytes, npu_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) ok = false;
    if (ok) {
        cann_impl::launch_sm4_ctr(d_in.get(), d_out.get(), d_rk.get(), d_tab,
                                  iv0, iv1, iv2, iv3,
                                  (st.mode == CtrMode::CTR32) ? 1u : 0u,
                                  full_blocks, cann::aiv_core_count(), stream);
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) ok = false;
    }
    if (!ok) {
        (void)aclrtDestroyStream(stream);
        return false;
    }

    // Now safe to write out and commit state transitions (handle tail BEFORE writing out in case in==out!)
    uint8_t tail_in[16] = {};
    if (tail_bytes > 0) {
        std::memcpy(tail_in, in + head_bytes + npu_bytes, tail_bytes);
    }
    for (size_t i = 0; i < head_bytes; ++i) {
        out[i] = in[i] ^ st.ks_buf[st.ks_used + i];
    }
    if (aclrtMemcpy(out + head_bytes, npu_bytes, d_out.get(), npu_bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        (void)aclrtDestroyStream(stream);
        return false;
    }
    (void)aclrtDestroyStream(stream);

    st.ks_used += (uint32_t)head_bytes;
    ctr_add_host(st.ctr, full_blocks, st.mode, st.ctr128_wrapped);
    st.blocks_processed += full_blocks;
    if (tail_bytes > 0) {
        sm4_ecb_block_cpu(st.ctr, st.ks_buf, rk);
        ctr_add_host(st.ctr, 1ULL, st.mode, st.ctr128_wrapped);
        st.blocks_processed += 1ULL;
        for (size_t i = 0; i < tail_bytes; ++i) {
            out[head_bytes + npu_bytes + i] = tail_in[i] ^ st.ks_buf[i];
        }
        st.ks_used = (uint32_t)tail_bytes;
    }
    return true;
}

Status ecb_crypt_async(GpuWorkspace& ws, const uint8_t key[16], const uint8_t* in, uint8_t* out,
                       size_t len_bytes, bool decrypt) {
    if (len_bytes == 0) return Status::Ok;
    if (!key || !in || !out || (len_bytes % 16u) != 0) return Status::InvalidArg;
    if (!ws.is_valid()) return Status::NotAvailable;
    const void* d_tab = cann_impl::get_sm4_device_tables();
    if (!d_tab) return Status::NotAvailable;

    auto* impl = ws.impl();
    Status st = impl->ensure_dev_arena(len_bytes * 2u + 512u);
    if (st != Status::Ok) return st;
    st = impl->ensure_secret_arena(256u);
    if (st != Status::Ok) return st;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_in  = impl->bump_dev<uint8_t>(len_bytes);
    uint8_t* d_out = impl->bump_dev<uint8_t>(len_bytes);
    uint32_t* d_rk = impl->bump_secret<uint32_t>(32);

    uint32_t rk[32];
    SecureZeroGuard rk_guard(rk, sizeof(rk));
    sm4_set_key_cpu(key, rk, decrypt);

    aclrtStream stream = impl->stream;
    aclError err = aclrtMemcpyAsync(d_rk, 32 * sizeof(uint32_t), rk, sizeof(rk), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    err = aclrtMemcpyAsync(d_in, len_bytes, in, len_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);

    cann_impl::launch_sm4_ecb(d_in, d_out, d_rk, d_tab, len_bytes / 16u, cann::aiv_core_count(), stream);
    err = aclrtMemcpyAsync(out, len_bytes, d_out, len_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    impl->scrub_secret_async();
    return Status::Ok;
}

Status ecb_crypt(GpuWorkspace& ws, const uint8_t key[16], const uint8_t* in, uint8_t* out,
                 size_t len_bytes, bool decrypt) {
    Status st = ecb_crypt_async(ws, key, in, out, len_bytes, decrypt);
    if (st != Status::Ok) return st;
    return ws.synchronize();
}

Status ctr_crypt(GpuWorkspace& ws, Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                 size_t len_bytes, bool allow_ctr32_wrap) {
    if (len_bytes == 0) return Status::Ok;
    if (!in || !out || st.ks_used > 16u) return Status::InvalidArg;
    if (!ws.is_valid()) return Status::NotAvailable;

    const size_t avail_ks = 16u - st.ks_used;
    const size_t head_bytes = std::min(len_bytes, avail_ks);
    const size_t rem_after_head = len_bytes - head_bytes;
    const uint64_t full_blocks = rem_after_head / 16u;
    const size_t tail_bytes = rem_after_head % 16u;
    const uint64_t need_blocks = full_blocks + (tail_bytes ? 1ULL : 0ULL);

    if (!ctr_check_budget(st, need_blocks, allow_ctr32_wrap)) return Status::Overflow;
    if (full_blocks == 0ULL) {
        return sm4_ctr_crypt_cpu(st, in, out, len_bytes, allow_ctr32_wrap);
    }

    const void* d_tab = cann_impl::get_sm4_device_tables();
    if (!d_tab) return Status::NotAvailable;

    const size_t npu_bytes = (size_t)full_blocks * 16u;
    auto* impl = ws.impl();
    Status wst = impl->ensure_dev_arena(npu_bytes * 2u + 512u);
    if (wst != Status::Ok) return wst;
    wst = impl->ensure_secret_arena(256u);
    if (wst != Status::Ok) return wst;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_in  = impl->bump_dev<uint8_t>(npu_bytes);
    uint8_t* d_out = impl->bump_dev<uint8_t>(npu_bytes);
    uint32_t* d_rk = impl->bump_secret<uint32_t>(32);

    uint32_t rk[32];
    SecureZeroGuard rk_guard(rk, sizeof(rk));
    sm4_set_key_cpu(st.key, rk, false);

    uint8_t tail_in[16] = {};
    if (tail_bytes > 0) std::memcpy(tail_in, in + head_bytes + npu_bytes, tail_bytes);

    uint32_t iv0 = load_be32(st.ctr + 0);
    uint32_t iv1 = load_be32(st.ctr + 4);
    uint32_t iv2 = load_be32(st.ctr + 8);
    uint32_t iv3 = load_be32(st.ctr + 12);

    aclrtStream stream = impl->stream;
    aclError err = aclrtMemcpyAsync(d_rk, 32 * sizeof(uint32_t), rk, sizeof(rk), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    err = aclrtMemcpyAsync(d_in, npu_bytes, in + head_bytes, npu_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    cann_impl::launch_sm4_ctr(d_in, d_out, d_rk, d_tab, iv0, iv1, iv2, iv3,
                              (st.mode == CtrMode::CTR32) ? 1u : 0u,
                              full_blocks, cann::aiv_core_count(), stream);
    impl->scrub_secret_async();
    err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);

    for (size_t i = 0; i < head_bytes; ++i) out[i] = in[i] ^ st.ks_buf[st.ks_used + i];
    err = aclrtMemcpy(out + head_bytes, npu_bytes, d_out, npu_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);

    st.ks_used += (uint32_t)head_bytes;
    ctr_add_host(st.ctr, full_blocks, st.mode, st.ctr128_wrapped);
    st.blocks_processed += full_blocks;
    if (tail_bytes > 0) {
        sm4_ecb_block_cpu(st.ctr, st.ks_buf, rk);
        ctr_add_host(st.ctr, 1ULL, st.mode, st.ctr128_wrapped);
        st.blocks_processed += 1ULL;
        for (size_t i = 0; i < tail_bytes; ++i) out[head_bytes + npu_bytes + i] = tail_in[i] ^ st.ks_buf[i];
        st.ks_used = (uint32_t)tail_bytes;
    }
    return Status::Ok;
}

} // namespace sm4
} // namespace guomi
