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
        auto L2 = [&](uint32_t b) { return b ^ rotl(b, 13) ^ rotl(b, 23); };
        uint32_t tabs[8 * 256];
        for (int i = 0; i < 256; ++i) {
            uint32_t s = SBOX[i];
            tabs[0 * 256 + i] = L1(s << 24);
            tabs[1 * 256 + i] = L1(s << 16);
            tabs[2 * 256 + i] = L1(s << 8);
            tabs[3 * 256 + i] = L1(s);
            tabs[4 * 256 + i] = L2(s << 24);
            tabs[5 * 256 + i] = L2(s << 16);
            tabs[6 * 256 + i] = L2(s << 8);
            tabs[7 * 256 + i] = L2(s);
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

// ============================================================================
// v13.2 SM4-GCM (AEAD) Host Helpers & Ascend CANN Single-Stream + Batch APIs
// ============================================================================
namespace {

static constexpr uint64_t CANN_GCM_MAX_PAYLOAD_BYTES = ((1ULL << 32) - 2ULL) * 16ULL;

inline bool cann_gcm_valid_tag_len(size_t tag_len) {
    return tag_len >= 4u && tag_len <= 16u;
}

inline uint32_t bswap32_h(uint32_t x) {
    return ((x & 0x000000FFu) << 24) | ((x & 0x0000FF00u) << 8) |
           ((x & 0x00FF0000u) >> 8)  | ((x & 0xFF000000u) >> 24);
}

inline void gf128_mul_be_host(const uint32_t X[4], const uint32_t Y[4], uint32_t out[4]) {
    uint32_t Z[4] = {0u, 0u, 0u, 0u};
    uint32_t V[4] = {Y[0], Y[1], Y[2], Y[3]};
    for (int i = 0; i < 128; ++i) {
        if ((X[i >> 5] >> (31 - (i & 31))) & 1u) {
            Z[0] ^= V[0]; Z[1] ^= V[1]; Z[2] ^= V[2]; Z[3] ^= V[3];
        }
        uint32_t lsb = V[3] & 1u;
        V[3] = (V[3] >> 1) | (V[2] << 31);
        V[2] = (V[2] >> 1) | (V[1] << 31);
        V[1] = (V[1] >> 1) | (V[0] << 31);
        V[0] = (V[0] >> 1) ^ (lsb ? 0xE1000000u : 0u);
    }
    out[0] = Z[0]; out[1] = Z[1]; out[2] = Z[2]; out[3] = Z[3];
}

inline void gf128_pow_be_host(const uint32_t H[4], uint64_t exp, uint32_t out[4]) {
    uint32_t res[4] = {0x80000000u, 0u, 0u, 0u}; // 1 in GF(2^128)
    uint32_t base[4] = {H[0], H[1], H[2], H[3]};
    while (exp > 0ULL) {
        if (exp & 1ULL) {
            uint32_t tmp[4];
            gf128_mul_be_host(res, base, tmp);
            std::memcpy(res, tmp, sizeof(res));
        }
        exp >>= 1;
        if (exp > 0ULL) {
            uint32_t tmp[4];
            gf128_mul_be_host(base, base, tmp);
            std::memcpy(base, tmp, sizeof(base));
        }
    }
    std::memcpy(out, res, sizeof(res));
}

// Build 64 KiB raw-LE byte table: tab[byte_pos 0..15][word 0..3][byte_val 0..255]
// Maps byte_val at GM byte offset byte_pos directly to raw-LE u32 words of gf_mul(block, K_be)!
void build_ghash_raw_byte_table(const uint32_t K_be[4], uint32_t* tab_out) {
    for (int b = 0; b < 16; ++b) {
        uint32_t basis[8][4];
        for (int bit = 0; bit < 8; ++bit) {
            uint8_t blk[16] = {0};
            blk[b] = (uint8_t)(1u << bit);
            uint32_t x_be[4] = {load_be32(blk), load_be32(blk + 4), load_be32(blk + 8), load_be32(blk + 12)};
            uint32_t p_be[4];
            gf128_mul_be_host(x_be, K_be, p_be);
            basis[bit][0] = bswap32_h(p_be[0]);
            basis[bit][1] = bswap32_h(p_be[1]);
            basis[bit][2] = bswap32_h(p_be[2]);
            basis[bit][3] = bswap32_h(p_be[3]);
        }
        uint32_t* tb0 = tab_out + b * 1024 + 0;
        uint32_t* tb1 = tab_out + b * 1024 + 256;
        uint32_t* tb2 = tab_out + b * 1024 + 512;
        uint32_t* tb3 = tab_out + b * 1024 + 768;
        tb0[0] = tb1[0] = tb2[0] = tb3[0] = 0u;
        for (int bit = 0; bit < 8; ++bit) {
            int step = 1 << bit;
            uint32_t r0 = basis[bit][0], r1 = basis[bit][1], r2 = basis[bit][2], r3 = basis[bit][3];
            for (int v = 0; v < step; ++v) {
                tb0[step + v] = tb0[v] ^ r0;
                tb1[step + v] = tb1[v] ^ r1;
                tb2[step + v] = tb2[v] ^ r2;
                tb3[step + v] = tb3[v] ^ r3;
            }
        }
    }
}

void ghash_absorb_bytes_host(uint32_t Y_be[4], const uint32_t H_be[4], const uint8_t* data, size_t len) {
    size_t pos = 0;
    while (pos + 16u <= len) {
        Y_be[0] ^= load_be32(data + pos + 0);
        Y_be[1] ^= load_be32(data + pos + 4);
        Y_be[2] ^= load_be32(data + pos + 8);
        Y_be[3] ^= load_be32(data + pos + 12);
        uint32_t tmp[4];
        gf128_mul_be_host(Y_be, H_be, tmp);
        std::memcpy(Y_be, tmp, sizeof(tmp));
        pos += 16u;
    }
    if (pos < len) {
        uint8_t pad[16] = {0};
        std::memcpy(pad, data + pos, len - pos);
        Y_be[0] ^= load_be32(pad + 0); Y_be[1] ^= load_be32(pad + 4);
        Y_be[2] ^= load_be32(pad + 8); Y_be[3] ^= load_be32(pad + 12);
        uint32_t tmp[4];
        gf128_mul_be_host(Y_be, H_be, tmp);
        std::memcpy(Y_be, tmp, sizeof(tmp));
    }
}

void gcm_derive_j0_host(const uint32_t H_be[4], const uint8_t* iv, size_t iv_len, uint8_t j0[16]) {
    if (iv_len == 12u) {
        std::memcpy(j0, iv, 12u);
        j0[12] = 0; j0[13] = 0; j0[14] = 0; j0[15] = 1;
    } else {
        uint32_t Y[4] = {0u, 0u, 0u, 0u};
        ghash_absorb_bytes_host(Y, H_be, iv, iv_len);
        uint64_t iv_bits = (uint64_t)iv_len << 3;
        Y[2] ^= (uint32_t)(iv_bits >> 32);
        Y[3] ^= (uint32_t)iv_bits;
        uint32_t tmp[4];
        gf128_mul_be_host(Y, H_be, tmp);
        for (int w = 0; w < 4; ++w) store_be32(j0 + 4 * w, tmp[w]);
    }
}

// Persistent per-key cache in GpuWorkspace::Impl::sm4_gcm_dev:
// Layout: [0..64KB) = tab_hl (H^2048), [64KB..128KB) = tab_h1 (H^1), [128KB..128KB+128B) = rk[32]
// Host cache stores H_be[4] in sm4_gcm_umask[0][0..3] and rk[32] in sm4_gcm_umask[1][0..31]!
static constexpr size_t CANN_GCM_CACHE_BYTES = 2u * cann_impl::SM4_GHASH_TAB_BYTES + 256u;

Status ensure_cann_gcm_key_cache(GpuWorkspace::Impl* impl, const uint8_t key[16],
                                 uint32_t rk_out[32], uint32_t H_be_out[4],
                                 uint8_t*& d_tab_hl, uint8_t*& d_tab_h1, uint32_t*& d_rk) {
    if (impl->sm4_gcm_valid && impl->sm4_gcm_dev && impl->sm4_gcm_cap >= CANN_GCM_CACHE_BYTES &&
        std::memcmp(impl->sm4_gcm_key, key, 16u) == 0) {
        for (int i = 0; i < 4; ++i) H_be_out[i] = impl->sm4_gcm_umask[0][i];
        for (int i = 0; i < 32; ++i) rk_out[i] = impl->sm4_gcm_umask[1][i];
        d_tab_hl = impl->sm4_gcm_dev;
        d_tab_h1 = impl->sm4_gcm_dev + cann_impl::SM4_GHASH_TAB_BYTES;
        d_rk     = reinterpret_cast<uint32_t*>(impl->sm4_gcm_dev + 2u * cann_impl::SM4_GHASH_TAB_BYTES);
        return Status::Ok;
    }
    Status st = impl->ensure_sm4_gcm_slab(CANN_GCM_CACHE_BYTES);
    if (st != Status::Ok) return st;

    sm4_set_key_cpu(key, rk_out, false);
    uint8_t zero16[16] = {0}, h_bytes[16] = {0};
    sm4_ecb_block_cpu(zero16, h_bytes, rk_out);
    for (int i = 0; i < 4; ++i) H_be_out[i] = load_be32(h_bytes + 4 * i);

    uint32_t HL_be[4];
    gf128_pow_be_host(H_be_out, cann_impl::SM4_GHASH_VEC_L, HL_be);

    std::vector<uint32_t> h_tabs(2u * 16384u);
    build_ghash_raw_byte_table(HL_be, h_tabs.data());
    build_ghash_raw_byte_table(H_be_out, h_tabs.data() + 16384u);

    d_tab_hl = impl->sm4_gcm_dev;
    d_tab_h1 = impl->sm4_gcm_dev + cann_impl::SM4_GHASH_TAB_BYTES;
    d_rk     = reinterpret_cast<uint32_t*>(impl->sm4_gcm_dev + 2u * cann_impl::SM4_GHASH_TAB_BYTES);

    aclError err = aclrtMemcpyAsync(d_tab_hl, 2u * cann_impl::SM4_GHASH_TAB_BYTES,
                                    h_tabs.data(), 2u * cann_impl::SM4_GHASH_TAB_BYTES,
                                    ACL_MEMCPY_HOST_TO_DEVICE, impl->stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    err = aclrtMemcpyAsync(d_rk, 32u * sizeof(uint32_t), rk_out, 32u * sizeof(uint32_t),
                           ACL_MEMCPY_HOST_TO_DEVICE, impl->stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);

    std::memcpy(impl->sm4_gcm_key, key, 16u);
    for (int i = 0; i < 4; ++i) impl->sm4_gcm_umask[0][i] = H_be_out[i];
    for (int i = 0; i < 32; ++i) impl->sm4_gcm_umask[1][i] = rk_out[i];
    impl->sm4_gcm_valid = true;
    return Status::Ok;
}

// The AIV kernel partitions blocks at floor(blocks * b / cores). Every
// nonempty slice therefore uses one of two exponents. Keep weights local
// to this call and combine the partial GHASH values in message order.
void combine_ghash_partials(uint32_t Y[4], const uint32_t H[4],
                            const uint8_t* partials, uint64_t blocks, uint32_t cores) {
    if (!blocks || !cores) return;
    const uint64_t q = blocks / cores;
    uint32_t weights[2][4];
    gf128_pow_be_host(H, q, weights[0]);
    if (blocks % cores) gf128_mul_be_host(weights[0], H, weights[1]);
    uint64_t start = 0;
    for (uint32_t b = 0; b < cores; ++b) {
        const uint64_t end = (blocks * (b + 1ULL)) / cores;
        const uint64_t len = end - start;
        start = end;
        if (!len) continue;
        uint32_t tmp[4];
        gf128_mul_be_host(Y, weights[len - q], tmp);
        const uint8_t* p = partials + size_t(b) * 32u;
        for (int i = 0; i < 4; ++i) Y[i] = tmp[i] ^ load_be32(p + i * 4);
    }
    secure_zero(weights, sizeof(weights));
}

Status gcm_single_core_cann(GpuWorkspace& ws, const uint8_t key[16],
                            const uint8_t* iv, size_t iv_len,
                            const uint8_t* aad, size_t aad_len,
                            const uint8_t* in, uint8_t* out, size_t len_bytes,
                            uint8_t* tag_io, size_t tag_len, bool is_decrypt) {
    if (!key || !iv || iv_len == 0u || !tag_io || !cann_gcm_valid_tag_len(tag_len)) return Status::InvalidArg;
    if (aad_len > 0u && !aad) return Status::InvalidArg;
    if (len_bytes > 0u && (!in || !out)) return Status::InvalidArg;
    if (iv_len >= (1ULL << 61) || aad_len >= (1ULL << 61) || len_bytes > CANN_GCM_MAX_PAYLOAD_BYTES) return Status::Overflow;

    // Small payload (< 64 KiB): CPU is faster than H2D/D2H roundtrip and preserves exact semantics
    if (len_bytes < 65536u) {
        if (!is_decrypt) {
            return sm4_gcm_encrypt_cpu(key, iv, iv_len, aad, aad_len, in, out, len_bytes, tag_io, tag_len);
        }
        return sm4_gcm_decrypt_cpu(key, iv, iv_len, aad, aad_len, in, out, len_bytes, tag_io, tag_len);
    }

    if (!ws.is_valid()) return Status::NotAvailable;
    const void* d_tab = cann_impl::get_sm4_device_tables();
    if (!d_tab) return Status::NotAvailable;

    auto* impl = ws.impl();
    uint32_t rk[32], H_be[4];
    SecureZeroGuard rk_g(rk, sizeof(rk));
    SecureZeroGuard h_g(H_be, sizeof(H_be));
    uint8_t* d_tab_hl = nullptr;
    uint8_t* d_tab_h1 = nullptr;
    uint32_t* d_rk = nullptr;
    Status st = ensure_cann_gcm_key_cache(impl, key, rk, H_be, d_tab_hl, d_tab_h1, d_rk);
    if (st != Status::Ok) return st;

    uint8_t j0[16], j0_enc[16];
    SecureZeroGuard j0_g(j0, sizeof(j0));
    SecureZeroGuard j0e_g(j0_enc, sizeof(j0_enc));
    gcm_derive_j0_host(H_be, iv, iv_len, j0);
    sm4_ecb_block_cpu(j0, j0_enc, rk);

    const uint64_t full_blocks = len_bytes / 16u;
    const size_t full_bytes = (size_t)full_blocks * 16u;
    const size_t tail_bytes = len_bytes - full_bytes;

    const uint32_t n_cores = (uint32_t)cann::aiv_core_count();
    const uint32_t ghash_cores = (full_blocks >= (uint64_t)cann_impl::SM4_GHASH_VEC_L * n_cores)
                                 ? n_cores
                                 : (uint32_t)std::max<uint64_t>(1ULL, std::min<uint64_t>(n_cores, (full_blocks + 255ULL) / 256ULL));

    st = impl->ensure_dev_arena(full_bytes * 2u + (size_t)ghash_cores * 32u + 1024u);
    if (st != Status::Ok) return st;
    impl->begin_dev_frame();
    uint8_t* d_in      = impl->bump_dev<uint8_t>(full_bytes);
    uint8_t* d_out     = impl->bump_dev<uint8_t>(full_bytes);
    uint8_t* d_partial = impl->bump_dev<uint8_t>((size_t)ghash_cores * 32u);

    uint32_t iv0 = load_be32(j0 + 0), iv1 = load_be32(j0 + 4);
    uint32_t iv2 = load_be32(j0 + 8), iv3 = load_be32(j0 + 12) + 1u; // CTR32 starts at inc32(J0)

    // Save tail bytes BEFORE writing output (safe for in-place in==out!)
    uint8_t tail_in[16] = {0}, tail_ct[16] = {0};
    if (tail_bytes > 0u) std::memcpy(tail_in, in + full_bytes, tail_bytes);

    aclrtStream stream = impl->stream;
    aclError err = aclrtMemcpyAsync(d_in, full_bytes, in, full_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);

    if (!is_decrypt) {
        // Encrypt: SM4-CTR(d_in -> d_out), then Vector GHASH(d_out -> d_partial)
        cann_impl::launch_sm4_ctr(d_in, d_out, d_rk, d_tab, iv0, iv1, iv2, iv3, 1u, full_blocks, (int)n_cores, stream);
        cann_impl::launch_sm4_ghash_vec(d_out, d_tab_hl, d_tab_h1, d_partial, full_blocks, ghash_cores, stream);
        std::vector<uint8_t> h_partial((size_t)ghash_cores * 32u);
        err = aclrtMemcpyAsync(h_partial.data(), h_partial.size(), d_partial, h_partial.size(), ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtMemcpyAsync(out, full_bytes, d_out, full_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);

        // Encrypt partial tail block on CPU
        if (tail_bytes > 0u) {
            uint8_t tctr[16], ks[16];
            std::memcpy(tctr, j0, 12u);
            store_be32(tctr + 12, load_be32(j0 + 12) + 1u + (uint32_t)full_blocks);
            sm4_ecb_block_cpu(tctr, ks, rk);
            for (size_t i = 0; i < tail_bytes; ++i) {
                tail_ct[i] = tail_in[i] ^ ks[i];
                out[full_bytes + i] = tail_ct[i];
            }
        }
        // Combine AAD + ghash_cores partials + tail_ct + len block
        uint32_t Y[4] = {0u, 0u, 0u, 0u};
        ghash_absorb_bytes_host(Y, H_be, aad, aad_len);
        combine_ghash_partials(Y, H_be, h_partial.data(), full_blocks, ghash_cores);
        if (tail_bytes > 0u) ghash_absorb_bytes_host(Y, H_be, tail_ct, tail_bytes);
        uint64_t abits = (uint64_t)aad_len << 3, cbits = (uint64_t)len_bytes << 3;
        Y[0] ^= (uint32_t)(abits >> 32); Y[1] ^= (uint32_t)abits;
        Y[2] ^= (uint32_t)(cbits >> 32); Y[3] ^= (uint32_t)cbits;
        uint32_t fin[4];
        gf128_mul_be_host(Y, H_be, fin);
        uint8_t full_tag[16];
        for (int w = 0; w < 4; ++w) store_be32(full_tag + 4 * w, fin[w]);
        for (size_t i = 0; i < tag_len; ++i) tag_io[i] = full_tag[i] ^ j0_enc[i];
        return Status::Ok;
    } else {
        // Atomic Decrypt: Vector GHASH(d_in -> d_partial) FIRST! Verify tag BEFORE touching out!
        cann_impl::launch_sm4_ghash_vec(d_in, d_tab_hl, d_tab_h1, d_partial, full_blocks, ghash_cores, stream);
        std::vector<uint8_t> h_partial((size_t)ghash_cores * 32u);
        err = aclrtMemcpyAsync(h_partial.data(), h_partial.size(), d_partial, h_partial.size(), ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);

        uint32_t Y[4] = {0u, 0u, 0u, 0u};
        ghash_absorb_bytes_host(Y, H_be, aad, aad_len);
        combine_ghash_partials(Y, H_be, h_partial.data(), full_blocks, ghash_cores);
        if (tail_bytes > 0u) ghash_absorb_bytes_host(Y, H_be, tail_in, tail_bytes);
        uint64_t abits = (uint64_t)aad_len << 3, cbits = (uint64_t)len_bytes << 3;
        Y[0] ^= (uint32_t)(abits >> 32); Y[1] ^= (uint32_t)abits;
        Y[2] ^= (uint32_t)(cbits >> 32); Y[3] ^= (uint32_t)cbits;
        uint32_t fin[4];
        gf128_mul_be_host(Y, H_be, fin);
        uint8_t full_tag[16];
        for (int w = 0; w < 4; ++w) store_be32(full_tag + 4 * w, fin[w]);
        uint32_t diff = 0u;
        for (size_t i = 0; i < tag_len; ++i) diff |= (uint32_t)((full_tag[i] ^ j0_enc[i]) ^ tag_io[i]);
        if (diff != 0u) return Status::VerifyFailed;

        // Tag verified! Now run SM4-CTR decryption and copy plaintext out
        cann_impl::launch_sm4_ctr(d_in, d_out, d_rk, d_tab, iv0, iv1, iv2, iv3, 1u, full_blocks, (int)n_cores, stream);
        err = aclrtMemcpyAsync(out, full_bytes, d_out, full_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        err = aclrtSynchronizeStream(stream);
        if (err != ACL_SUCCESS) return cann::err_to_status(err);
        if (tail_bytes > 0u) {
            uint8_t tctr[16], ks[16];
            std::memcpy(tctr, j0, 12u);
            store_be32(tctr + 12, load_be32(j0 + 12) + 1u + (uint32_t)full_blocks);
            sm4_ecb_block_cpu(tctr, ks, rk);
            for (size_t i = 0; i < tail_bytes; ++i) out[full_bytes + i] = tail_in[i] ^ ks[i];
        }
        return Status::Ok;
    }
}

Status gcm_batch_core_cann(GpuWorkspace& ws,
                           const uint8_t* keys16, const uint8_t* ivs12,
                           const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                           const uint8_t* in_buf, uint8_t* out_buf,
                           const size_t* msg_offsets, const size_t* msg_lengths,
                           uint8_t* tags_io, size_t tag_len, uint8_t* valid_out,
                           size_t n_msgs, bool is_decrypt) {
    if (!cann_gcm_valid_tag_len(tag_len)) return Status::InvalidArg;
    if (n_msgs == 0u) return Status::Ok;
    if (!keys16 || !ivs12 || !aad_offsets || !aad_lengths || !msg_offsets || !msg_lengths || !tags_io)
        return Status::InvalidArg;
    if (is_decrypt && !valid_out) return Status::InvalidArg;
    // IV, up to 16 tag bytes, one validity byte, four uint64_t metadata
    // arrays and alignment slack. This bound also covers both other arenas.
    constexpr size_t meta_per_msg = 12u + 16u + 1u + 4u * sizeof(uint64_t);
    constexpr size_t limit = SIZE_MAX - 4096u - 255u;
    if (n_msgs > limit / meta_per_msg) return Status::Overflow;

    size_t max_aad = 0, max_msg = 0;
    bool u_aad = true, u_msg = true;
    size_t u_alen = aad_lengths[0], u_mlen = msg_lengths[0];
    for (size_t i = 0; i < n_msgs; ++i) {
        if (aad_lengths[i] >= (1ULL << 61) || msg_lengths[i] > CANN_GCM_MAX_PAYLOAD_BYTES) return Status::Overflow;
        if (aad_lengths[i] > 0u) {
            if (!aads) return Status::InvalidArg;
            if (aad_offsets[i] > SIZE_MAX - aad_lengths[i]) return Status::Overflow;
            if (aad_offsets[i] + aad_lengths[i] > max_aad) max_aad = aad_offsets[i] + aad_lengths[i];
        }
        if (msg_lengths[i] > 0u) {
            if (!in_buf || !out_buf) return Status::InvalidArg;
            if (msg_offsets[i] > SIZE_MAX - msg_lengths[i]) return Status::Overflow;
            if (msg_offsets[i] + msg_lengths[i] > max_msg) max_msg = msg_offsets[i] + msg_lengths[i];
        }
        if (u_aad && (aad_lengths[i] != u_alen || (u_alen > 0u && aad_offsets[i] != i * u_alen))) u_aad = false;
        if (u_msg && (msg_lengths[i] != u_mlen || (u_mlen > 0u && msg_offsets[i] != i * u_mlen))) u_msg = false;
    }

    const size_t available = limit - n_msgs * meta_per_msg;
    if (max_aad > available || max_msg > (available - max_aad) / 2u) return Status::Overflow;

    if (!ws.is_valid()) return Status::NotAvailable;
    const void* d_tab = cann_impl::get_sm4_device_tables();
    if (!d_tab) return Status::NotAvailable;

    auto* impl = ws.impl();
    const int n_cores = cann::aiv_core_count();
    const bool use_uniform = u_aad && u_msg && (u_alen % 16u == 0u) && (u_mlen % 16u == 0u) && n_msgs >= 256u;

    size_t keys_bytes = n_msgs * 16u;
    size_t ivs_bytes  = n_msgs * 12u;
    size_t tags_bytes = n_msgs * tag_len;
    size_t dev_need = ivs_bytes + max_aad + max_msg * 2u + tags_bytes + (is_decrypt ? n_msgs : 0u) +
                      (use_uniform ? 0u : n_msgs * 32u) + 4096u;
    Status st = impl->ensure_dev_arena(dev_need);
    if (st != Status::Ok) return st;
    st = impl->ensure_secret_arena(keys_bytes + 512u);
    if (st != Status::Ok) return st;

    if (!use_uniform) {
        st = impl->ensure_host_arena(n_msgs * 32u + 1024u);
        if (st != Status::Ok) return st;
    }

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_keys = impl->bump_secret<uint8_t>(keys_bytes);
    uint8_t* d_ivs  = impl->bump_dev<uint8_t>(ivs_bytes);
    uint8_t* d_aad  = max_aad ? impl->bump_dev<uint8_t>(max_aad) : nullptr;
    uint8_t* d_in   = max_msg ? impl->bump_dev<uint8_t>(max_msg) : nullptr;
    uint8_t* d_out  = max_msg ? impl->bump_dev<uint8_t>(max_msg) : nullptr;
    uint8_t* d_tags = impl->bump_dev<uint8_t>(tags_bytes);
    uint8_t* d_val  = is_decrypt ? impl->bump_dev<uint8_t>(n_msgs) : nullptr;

    aclrtStream stream = impl->stream;
    auto fail = [&](aclError e) {
        impl->scrub_secret_async();
        aclrtSynchronizeStream(stream);
        return cann::err_to_status(e);
    };
    aclError err = aclrtMemcpyAsync(d_keys, keys_bytes, keys16, keys_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return fail(err);
    err = aclrtMemcpyAsync(d_ivs, ivs_bytes, ivs12, ivs_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return fail(err);
    if (max_aad) {
        err = aclrtMemcpyAsync(d_aad, max_aad, aads, max_aad, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail(err);
    }
    if (max_msg) {
        err = aclrtMemcpyAsync(d_in, max_msg, in_buf, max_msg, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail(err);
    }
    if (max_msg && !u_msg) {
        // A variable layout can contain holes. Do not expose stale arena bytes.
        err = aclrtMemsetAsync(d_out, max_msg, 0, max_msg, stream);
        if (err != ACL_SUCCESS) return fail(err);
    }
    if (is_decrypt) {
        err = aclrtMemcpyAsync(d_tags, tags_bytes, tags_io, tags_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail(err);
    }

    if (use_uniform) {
        cann_impl::launch_sm4_gcm_batch_uniform(d_keys, d_ivs, d_aad, d_in, d_out, d_tags, d_val, d_tab,
                                                (uint64_t)n_msgs, (uint64_t)u_alen, (uint64_t)u_mlen,
                                                (uint32_t)tag_len, is_decrypt ? 1u : 0u, n_cores, stream);
    } else {
        impl->begin_host_frame();
        uint64_t* h_ao = impl->bump_host<uint64_t>(n_msgs);
        uint64_t* h_al = impl->bump_host<uint64_t>(n_msgs);
        uint64_t* h_mo = impl->bump_host<uint64_t>(n_msgs);
        uint64_t* h_ml = impl->bump_host<uint64_t>(n_msgs);
        for (size_t i = 0; i < n_msgs; ++i) {
            h_ao[i] = (uint64_t)aad_offsets[i]; h_al[i] = (uint64_t)aad_lengths[i];
            h_mo[i] = (uint64_t)msg_offsets[i]; h_ml[i] = (uint64_t)msg_lengths[i];
        }
        uint64_t* d_ao = impl->bump_dev<uint64_t>(n_msgs);
        uint64_t* d_al = impl->bump_dev<uint64_t>(n_msgs);
        uint64_t* d_mo = impl->bump_dev<uint64_t>(n_msgs);
        uint64_t* d_ml = impl->bump_dev<uint64_t>(n_msgs);
        err = aclrtMemcpyAsync(d_ao, n_msgs * sizeof(uint64_t), h_ao, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail(err);
        err = aclrtMemcpyAsync(d_al, n_msgs * sizeof(uint64_t), h_al, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail(err);
        err = aclrtMemcpyAsync(d_mo, n_msgs * sizeof(uint64_t), h_mo, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail(err);
        err = aclrtMemcpyAsync(d_ml, n_msgs * sizeof(uint64_t), h_ml, n_msgs * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (err != ACL_SUCCESS) return fail(err);
        cann_impl::launch_sm4_gcm_batch_var(d_keys, d_ivs, d_aad, d_ao, d_al, d_in, d_out, d_mo, d_ml,
                                            d_tags, d_val, d_tab, (uint64_t)n_msgs, (uint32_t)tag_len,
                                            is_decrypt ? 1u : 0u, n_cores, stream);
    }

    if (max_msg) {
        err = aclrtMemcpyAsync(out_buf, max_msg, d_out, max_msg, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err != ACL_SUCCESS) return fail(err);
    }
    if (!is_decrypt) {
        err = aclrtMemcpyAsync(tags_io, tags_bytes, d_tags, tags_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err != ACL_SUCCESS) return fail(err);
    } else {
        err = aclrtMemcpyAsync(valid_out, n_msgs, d_val, n_msgs, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (err != ACL_SUCCESS) return fail(err);
    }
    impl->scrub_secret_async();
    err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) return cann::err_to_status(err);
    return Status::Ok;
}

} // namespace

bool sm4_gcm_encrypt_cuda(const uint8_t key[16], const uint8_t* iv, size_t iv_len,
                          const uint8_t* aad, size_t aad_len,
                          const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                          uint8_t* tag_out, size_t tag_len) {
    GpuWorkspace ws;
    return gcm_encrypt(ws, key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len) == Status::Ok;
}

bool sm4_gcm_decrypt_cuda(const uint8_t key[16], const uint8_t* iv, size_t iv_len,
                          const uint8_t* aad, size_t aad_len,
                          const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                          const uint8_t* tag, size_t tag_len) {
    GpuWorkspace ws;
    return gcm_decrypt(ws, key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes, tag, tag_len) == Status::Ok;
}

Status gcm_encrypt(GpuWorkspace& ws, const uint8_t key[16], const uint8_t* iv, size_t iv_len,
                   const uint8_t* aad, size_t aad_len,
                   const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                   uint8_t* tag_out, size_t tag_len) {
    return gcm_single_core_cann(ws, key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len, false);
}

Status gcm_decrypt(GpuWorkspace& ws, const uint8_t key[16], const uint8_t* iv, size_t iv_len,
                   const uint8_t* aad, size_t aad_len,
                   const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                   const uint8_t* tag, size_t tag_len) {
    return gcm_single_core_cann(ws, key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes,
                                const_cast<uint8_t*>(tag), tag_len, true);
}

bool sm4_gcm_encrypt_batch_cuda(const uint8_t* keys16, const uint8_t* ivs12,
                                const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                const uint8_t* pts, uint8_t* cts_out,
                                const size_t* msg_offsets, const size_t* msg_lengths,
                                uint8_t* tags_out, size_t tag_len, size_t n_msgs) {
    if (n_msgs == 0u) return true;
    GpuWorkspace ws;
    return gcm_encrypt_batch(ws, keys16, ivs12, aads, aad_offsets, aad_lengths,
                             pts, cts_out, msg_offsets, msg_lengths, tags_out, tag_len, n_msgs) == Status::Ok;
}

bool sm4_gcm_decrypt_batch_cuda(const uint8_t* keys16, const uint8_t* ivs12,
                                const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                const uint8_t* cts, uint8_t* pts_out,
                                const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* tags, size_t tag_len, uint8_t* valid_out, size_t n_msgs) {
    if (n_msgs == 0u) return true;
    GpuWorkspace ws;
    return gcm_decrypt_batch(ws, keys16, ivs12, aads, aad_offsets, aad_lengths,
                             cts, pts_out, msg_offsets, msg_lengths, tags, tag_len, valid_out, n_msgs) == Status::Ok;
}

Status gcm_encrypt_batch(GpuWorkspace& ws,
                         const uint8_t* keys16, const uint8_t* ivs12,
                         const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                         const uint8_t* pts, uint8_t* cts_out,
                         const size_t* msg_offsets, const size_t* msg_lengths,
                         uint8_t* tags_out, size_t tag_len, size_t n_msgs) {
    return gcm_batch_core_cann(ws, keys16, ivs12, aads, aad_offsets, aad_lengths,
                               pts, cts_out, msg_offsets, msg_lengths, tags_out, tag_len, nullptr, n_msgs, false);
}

Status gcm_decrypt_batch(GpuWorkspace& ws,
                         const uint8_t* keys16, const uint8_t* ivs12,
                         const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                         const uint8_t* cts, uint8_t* pts_out,
                         const size_t* msg_offsets, const size_t* msg_lengths,
                         const uint8_t* tags, size_t tag_len, uint8_t* valid_out, size_t n_msgs) {
    return gcm_batch_core_cann(ws, keys16, ivs12, aads, aad_offsets, aad_lengths,
                               cts, pts_out, msg_offsets, msg_lengths, const_cast<uint8_t*>(tags), tag_len, valid_out, n_msgs, true);
}

} // namespace sm4
} // namespace guomi
