#include "guomi_gpu/sm4.h"
#include <algorithm>
#include <cstring>

namespace guomi {
namespace sm4 {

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
static const uint32_t FK[4] = {0xa3b1bac6u, 0x56aa3350u, 0x677d9197u, 0xb27022dcu};
static const uint32_t CK[32] = {
    0x00070e15u,0x1c232a31u,0x383f464du,0x545b6269u,0x70777e85u,0x8c939aa1u,0xa8afb6bdu,0xc4cbd2d9u,
    0xe0e7eef5u,0xfc030a11u,0x181f262du,0x343b4249u,0x50575e65u,0x6c737a81u,0x888f969du,0xa4abb2b9u,
    0xc0c7ced5u,0xdce3eaf1u,0xf8ff060du,0x141b2229u,0x30373e45u,0x4c535a61u,0x686f767du,0x848b9299u,
    0xa0a7aeb5u,0xbcc3cad1u,0xd8dfe6edu,0xf4fb0209u,0x10171e25u,0x2c333a41u,0x484f565du,0x646b7279u
};

static inline uint32_t rotl32(uint32_t x, int n) {
    uint32_t s = (uint32_t)n & 31u;
    return s ? ((x << s) | (x >> (32u - s))) : x;
}
static inline uint32_t tau(uint32_t a) {
    return ((uint32_t)SBOX[(a >> 24) & 0xff] << 24) | ((uint32_t)SBOX[(a >> 16) & 0xff] << 16) |
           ((uint32_t)SBOX[(a >> 8)  & 0xff] << 8)  | ((uint32_t)SBOX[a & 0xff]);
}
static inline uint32_t L1(uint32_t b) { return b ^ rotl32(b, 2) ^ rotl32(b, 10) ^ rotl32(b, 18) ^ rotl32(b, 24); }
static inline uint32_t L2(uint32_t b) { return b ^ rotl32(b, 13) ^ rotl32(b, 23); }

static inline void cpu_secure_zero(void* p, size_t len) {
    if (!p || len == 0) return;
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t i = 0; i < len; ++i) vp[i] = 0u;
}

void sm4_set_key_cpu(const uint8_t key[16], uint32_t rk[32], bool decrypt) {
    if (!key || !rk) return;
    uint32_t K[4];
    for (int i = 0; i < 4; ++i) {
        K[i] = (((uint32_t)key[4*i] << 24) | ((uint32_t)key[4*i+1] << 16) |
                ((uint32_t)key[4*i+2] << 8) | key[4*i+3]) ^ FK[i];
    }
    uint32_t tmp[32];
    for (int r = 0; r < 32; ++r) {
        uint32_t v = K[0] ^ L2(tau(K[1] ^ K[2] ^ K[3] ^ CK[r]));
        tmp[r] = v;
        K[0] = K[1]; K[1] = K[2]; K[2] = K[3]; K[3] = v;
    }
    for (int r = 0; r < 32; ++r) rk[r] = decrypt ? tmp[31 - r] : tmp[r];
    cpu_secure_zero(K, sizeof(K));
    cpu_secure_zero(tmp, sizeof(tmp));
}

void sm4_ecb_block_cpu(const uint8_t in[16], uint8_t out[16], const uint32_t rk[32]) {
    if (!in || !out || !rk) return;
    uint32_t x0 = ((uint32_t)in[0]<<24)|((uint32_t)in[1]<<16)|((uint32_t)in[2]<<8)|in[3];
    uint32_t x1 = ((uint32_t)in[4]<<24)|((uint32_t)in[5]<<16)|((uint32_t)in[6]<<8)|in[7];
    uint32_t x2 = ((uint32_t)in[8]<<24)|((uint32_t)in[9]<<16)|((uint32_t)in[10]<<8)|in[11];
    uint32_t x3 = ((uint32_t)in[12]<<24)|((uint32_t)in[13]<<16)|((uint32_t)in[14]<<8)|in[15];
    for (int r = 0; r < 32; r += 4) {
        x0 ^= L1(tau(x1 ^ x2 ^ x3 ^ rk[r]));
        x1 ^= L1(tau(x2 ^ x3 ^ x0 ^ rk[r+1]));
        x2 ^= L1(tau(x3 ^ x0 ^ x1 ^ rk[r+2]));
        x3 ^= L1(tau(x0 ^ x1 ^ x2 ^ rk[r+3]));
    }
    uint32_t y[4] = {x3, x2, x1, x0};
    for (int i = 0; i < 4; ++i) {
        out[4*i]   = (uint8_t)(y[i] >> 24); out[4*i+1] = (uint8_t)(y[i] >> 16);
        out[4*i+2] = (uint8_t)(y[i] >> 8);  out[4*i+3] = (uint8_t)(y[i]);
    }
}

void sm4_ctr_init(Sm4CtrState& st, const uint8_t key[16], const uint8_t iv[16], CtrMode mode) {
    if (!key || !iv) {
        cpu_secure_zero(&st, sizeof(st));
        st.ks_used = 17;
        return;
    }
    std::memcpy(st.key, key, 16);
    std::memcpy(st.ctr, iv, 16);
    std::memset(st.ks_buf, 0, 16);
    st.ks_used = 16;
    st.blocks_processed = 0;
    st.mode = mode;
    st.ctr128_wrapped = false;
}

static inline void ctr_read_u128_cpu(const uint8_t ctr[16], uint64_t& hi, uint64_t& lo) {
    hi = 0; lo = 0;
    for (int i = 0; i < 8; ++i) hi = (hi << 8) | (uint64_t)ctr[i];
    for (int i = 8; i < 16; ++i) lo = (lo << 8) | (uint64_t)ctr[i];
}

static inline bool ctr_add_blocks_cpu(uint8_t ctr[16], uint64_t delta, CtrMode mode) {
    if (mode == CtrMode::CTR32) {
        uint32_t c3 = ((uint32_t)ctr[12]<<24)|((uint32_t)ctr[13]<<16)|((uint32_t)ctr[14]<<8)|ctr[15];
        c3 += (uint32_t)delta;
        ctr[12] = (uint8_t)(c3 >> 24); ctr[13] = (uint8_t)(c3 >> 16);
        ctr[14] = (uint8_t)(c3 >> 8);  ctr[15] = (uint8_t)c3;
        return false;
    }
    uint64_t hi, lo;
    ctr_read_u128_cpu(ctr, hi, lo);
    uint64_t new_lo = lo + delta;
    uint64_t carry = (new_lo < lo) ? 1ULL : 0ULL;
    uint64_t new_hi = hi + carry;
    bool wrapped = (carry && new_hi < hi);
    for (int i = 7; i >= 0; --i) { ctr[i] = (uint8_t)(new_hi & 0xFFu); new_hi >>= 8; }
    for (int i = 15; i >= 8; --i) { ctr[i] = (uint8_t)(new_lo & 0xFFu); new_lo >>= 8; }
    return wrapped;
}

Status sm4_ctr_crypt_cpu(Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                         size_t len_bytes, bool allow_ctr32_wrap) {
    if (len_bytes == 0) return Status::Ok;
    if (!in || !out || st.ks_used > 16) return Status::InvalidArg;

    const size_t avail_buf = (size_t)(16u - st.ks_used);
    const size_t take = std::min(len_bytes, avail_buf);
    const size_t rem_after_buf = (len_bytes > avail_buf) ? (len_bytes - avail_buf) : 0u;
    const uint64_t full_blocks = (uint64_t)(rem_after_buf / 16u);
    const size_t tail = rem_after_buf % 16u;
    const uint64_t need_blocks = full_blocks + (tail ? 1ULL : 0ULL);

    if (need_blocks > 0) {
        if (st.mode == CtrMode::CTR32) {
            if (!allow_ctr32_wrap) {
                if (st.blocks_processed >= (1ULL << 32) || need_blocks > ((1ULL << 32) - st.blocks_processed))
                    return Status::Overflow;
            }
        } else {
            if (st.ctr128_wrapped) return Status::Overflow;
            uint64_t hi, lo;
            ctr_read_u128_cpu(st.ctr, hi, lo);
            if (hi == UINT64_MAX && (need_blocks - 1ULL) > (UINT64_MAX - lo))
                return Status::Overflow;
        }
    }

    Sm4CtrState next_st = st;
    uint32_t rk[32] = {};
    sm4_set_key_cpu(next_st.key, rk, false);

    size_t pos = 0;
    if (take > 0) {
        for (size_t i = 0; i < take; ++i) out[i] = in[i] ^ next_st.ks_buf[next_st.ks_used + i];
        next_st.ks_used += (uint32_t)take;
        pos = take;
    }

    uint8_t ks[16] = {};
    for (uint64_t b = 0; b < full_blocks; ++b) {
        sm4_ecb_block_cpu(next_st.ctr, ks, rk);
        if (ctr_add_blocks_cpu(next_st.ctr, 1ULL, next_st.mode)) next_st.ctr128_wrapped = true;
        next_st.blocks_processed += 1ULL;
        for (int j = 0; j < 16; ++j) out[pos + j] = in[pos + j] ^ ks[j];
        pos += 16u;
    }

    if (tail > 0) {
        sm4_ecb_block_cpu(next_st.ctr, next_st.ks_buf, rk);
        if (ctr_add_blocks_cpu(next_st.ctr, 1ULL, next_st.mode)) next_st.ctr128_wrapped = true;
        next_st.blocks_processed += 1ULL;
        for (size_t j = 0; j < tail; ++j) out[pos + j] = in[pos + j] ^ next_st.ks_buf[j];
        next_st.ks_used = (uint32_t)tail;
    }

    st = next_st;
    cpu_secure_zero(&next_st, sizeof(next_st));
    cpu_secure_zero(rk, sizeof(rk));
    cpu_secure_zero(ks, sizeof(ks));
    return Status::Ok;
}

Status sm4_ecb_crypt_cpu(const uint8_t key[16], const uint8_t* in, uint8_t* out,
                         size_t len_bytes, bool decrypt) {
    if (len_bytes == 0) return Status::Ok;
    if (!key || !in || !out || (len_bytes % 16u) != 0) return Status::InvalidArg;
    uint32_t rk[32] = {};
    sm4_set_key_cpu(key, rk, decrypt);
    uint8_t blk[16] = {};
    for (size_t pos = 0; pos < len_bytes; pos += 16u) {
        std::memcpy(blk, in + pos, 16u);
        sm4_ecb_block_cpu(blk, out + pos, rk);
    }
    cpu_secure_zero(rk, sizeof(rk));
    cpu_secure_zero(blk, sizeof(blk));
    return Status::Ok;
}

#if !defined(GUOMI_ENABLE_CUDA) && !defined(GUOMI_ENABLE_MACA)
bool sm4_ctr_crypt_cuda(Sm4CtrState&, const uint8_t*, uint8_t*, size_t len_bytes, bool) {
    return len_bytes == 0;
}
bool sm4_ecb_crypt_cuda(const uint8_t[16], const uint8_t*, uint8_t*, size_t len_bytes, bool) {
    return len_bytes == 0;
}
Status ctr_crypt(GpuWorkspace&, Sm4CtrState&, const uint8_t*, uint8_t*, size_t len_bytes, bool) {
    return len_bytes == 0 ? Status::Ok : Status::NotAvailable;
}
Status ecb_crypt_async(GpuWorkspace&, const uint8_t[16], const uint8_t*, uint8_t*, size_t len_bytes, bool) {
    return len_bytes == 0 ? Status::Ok : Status::NotAvailable;
}
Status ecb_crypt(GpuWorkspace&, const uint8_t[16], const uint8_t*, uint8_t*, size_t len_bytes, bool) {
    return len_bytes == 0 ? Status::Ok : Status::NotAvailable;
}
#endif

} // namespace sm4
} // namespace guomi
