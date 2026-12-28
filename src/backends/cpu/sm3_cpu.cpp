#include "core/backend_features.h"
#include "guomi_gpu/sm3.h"
#include <cstdint>
#include <cstring>

namespace guomi {
namespace sm3 {

static inline uint32_t rotl32(uint32_t x, int n) {
    uint32_t s = (uint32_t)n & 31u;
    return s ? ((x << s) | (x >> (32u - s))) : x;
}
static inline uint32_t get_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static inline void put_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v);
}

static void sm3_compress_cpu(uint32_t V[8], const uint8_t blk[64]) {
    uint32_t W[68], W1[64];
    for (int i = 0; i < 16; ++i) W[i] = get_be32(blk + 4 * i);
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W[j - 16] ^ W[j - 9] ^ rotl32(W[j - 3], 15);
        W[j] = (x ^ rotl32(x, 15) ^ rotl32(x, 23)) ^ rotl32(W[j - 13], 7) ^ W[j - 6];
    }
    for (int j = 0; j < 64; ++j) W1[j] = W[j] ^ W[j + 4];

    uint32_t A = V[0], B = V[1], C = V[2], D = V[3];
    uint32_t E = V[4], F = V[5], G = V[6], H = V[7];
    for (int j = 0; j < 64; ++j) {
        uint32_t T = (j < 16) ? rotl32(0x79cc4519u, j) : rotl32(0x7a879d8au, j & 31);
        uint32_t SS1 = rotl32(rotl32(A, 12) + E + T, 7);
        uint32_t SS2 = SS1 ^ rotl32(A, 12);
        uint32_t TT1 = ((j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C))) + D + SS2 + W1[j];
        uint32_t TT2 = ((j < 16) ? (E ^ F ^ G) : ((E & F) | (~E & G))) + H + SS1 + W[j];
        D = C; C = rotl32(B, 9); B = A; A = TT1;
        H = G; G = rotl32(F, 19); F = E; E = TT2 ^ rotl32(TT2, 9) ^ rotl32(TT2, 17);
    }
    V[0] ^= A; V[1] ^= B; V[2] ^= C; V[3] ^= D;
    V[4] ^= E; V[5] ^= F; V[6] ^= G; V[7] ^= H;
}

void sm3_cpu(const uint8_t* msg, size_t len, uint8_t out[32]) {
    if (!out || (len > 0 && !msg)) return;
    uint32_t V[8] = {
        0x7380166fu, 0x4914b2b9u, 0x172442d7u, 0xda8a0600u,
        0xa96f30bcu, 0x163138aau, 0xe38dee4du, 0xb0fb0e4eu
    };
    size_t pos = 0;
    while (len - pos >= 64) {
        sm3_compress_cpu(V, msg + pos);
        pos += 64;
    }
    uint8_t pad[128] = {0};
    size_t rem = len - pos;
    if (rem) std::memcpy(pad, msg + pos, rem);
    pad[rem] = 0x80;
    size_t pad_len = (rem < 56) ? 64 : 128;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) pad[pad_len - 1 - i] = (uint8_t)(bitlen >> (8 * i));
    for (size_t off = 0; off < pad_len; off += 64) sm3_compress_cpu(V, pad + off);
    for (int i = 0; i < 8; ++i) put_be32(out + 4 * i, V[i]);
}

Status hash_messages_batch_cpu(const uint8_t* msgs, const size_t* offsets,
                               const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    if (n_msgs == 0) return Status::Ok;
    if (!offsets || !lengths || !digests32_out) return Status::InvalidArg;
    if (n_msgs > SIZE_MAX / 32u || n_msgs > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (lengths[i] >= (1ULL << 61)) return Status::Overflow;
        if (lengths[i] > 0) {
            if (!msgs) return Status::InvalidArg;
            if (offsets[i] > SIZE_MAX - lengths[i]) return Status::Overflow;
        }
    }
    for (size_t i = 0; i < n_msgs; ++i) {
        const uint8_t* p = (lengths[i] > 0) ? (msgs + offsets[i]) : nullptr;
        sm3_cpu(p, lengths[i], digests32_out + i * 32u);
    }
    return Status::Ok;
}

static inline void sm3_cpu_secure_zero(void* p, size_t len) {
    if (!p || len == 0) return;
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t i = 0; i < len; ++i) vp[i] = 0u;
}

static void sm3_cpu_from_iv(const uint32_t init_iv[8], uint64_t prefix_bytes,
                            const uint8_t* msg, size_t len, uint8_t out[32]) {
    uint32_t V[8];
    for (int i = 0; i < 8; ++i) V[i] = init_iv[i];
    size_t pos = 0;
    while (len - pos >= 64) {
        sm3_compress_cpu(V, msg + pos);
        pos += 64;
    }
    uint8_t pad[128] = {0};
    size_t rem = len - pos;
    if (rem) std::memcpy(pad, msg + pos, rem);
    pad[rem] = 0x80;
    size_t pad_len = (rem < 56) ? 64 : 128;
    uint64_t bitlen = (prefix_bytes + (uint64_t)len) * 8ULL;
    for (int i = 0; i < 8; ++i) pad[pad_len - 1 - i] = (uint8_t)(bitlen >> (8 * i));
    for (size_t off = 0; off < pad_len; off += 64) sm3_compress_cpu(V, pad + off);
    for (int i = 0; i < 8; ++i) put_be32(out + 4 * i, V[i]);
    sm3_cpu_secure_zero(V, sizeof(V));
    sm3_cpu_secure_zero(pad, sizeof(pad));
}

Status sm3_hmac_init_key(Sm3HmacKeyState& st, const uint8_t* key, size_t key_len) {
    if (key_len > 0 && !key) return Status::InvalidArg;
    if (key_len >= (1ULL << 61)) return Status::Overflow;

    uint8_t k0[64] = {0};
    if (key_len > 64u) {
        sm3_cpu(key, key_len, k0);
    } else if (key_len > 0) {
        std::memcpy(k0, key, key_len);
    }

    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; ++i) {
        ipad[i] = (uint8_t)(k0[i] ^ 0x36u);
        opad[i] = (uint8_t)(k0[i] ^ 0x5cu);
    }
    static constexpr uint32_t SM3_IV0[8] = {
        0x7380166fu, 0x4914b2b9u, 0x172442d7u, 0xda8a0600u,
        0xa96f30bcu, 0x163138aau, 0xe38dee4du, 0xb0fb0e4eu
    };
    for (int i = 0; i < 8; ++i) {
        st.ipad_iv[i] = SM3_IV0[i];
        st.opad_iv[i] = SM3_IV0[i];
    }
    sm3_compress_cpu(st.ipad_iv, ipad);
    sm3_compress_cpu(st.opad_iv, opad);

    sm3_cpu_secure_zero(k0, sizeof(k0));
    sm3_cpu_secure_zero(ipad, sizeof(ipad));
    sm3_cpu_secure_zero(opad, sizeof(opad));
    return Status::Ok;
}

static void sm3_hmac_with_state_cpu(const Sm3HmacKeyState& st, const uint8_t* msg,
                                    size_t msg_len, uint8_t mac32_out[32]) {
    uint8_t inner_hash[32] = {0};
    sm3_cpu_from_iv(st.ipad_iv, 64ULL, msg, msg_len, inner_hash);
    sm3_cpu_from_iv(st.opad_iv, 64ULL, inner_hash, 32u, mac32_out);
    sm3_cpu_secure_zero(inner_hash, sizeof(inner_hash));
}

Status sm3_hmac_cpu(const uint8_t* key, size_t key_len,
                    const uint8_t* msg, size_t msg_len,
                    uint8_t mac32_out[32]) {
    if (!mac32_out || (key_len > 0 && !key) || (msg_len > 0 && !msg)) return Status::InvalidArg;
    if (key_len >= (1ULL << 61) || msg_len >= ((1ULL << 61) - 64ULL)) return Status::Overflow;
    Sm3HmacKeyState st{};
    Status ist = sm3_hmac_init_key(st, key, key_len);
    if (ist != Status::Ok) return ist;
    sm3_hmac_with_state_cpu(st, msg, msg_len, mac32_out);
    sm3_cpu_secure_zero(&st, sizeof(st));
    return Status::Ok;
}

Status hmac_messages_batch_cpu(const uint8_t* key, size_t key_len,
                               const uint8_t* msgs, const size_t* offsets,
                               const size_t* lengths, uint8_t* macs32_out, size_t n_msgs) {
    if (key_len > 0 && !key) return Status::InvalidArg;
    if (key_len >= (1ULL << 61)) return Status::Overflow;
    if (n_msgs == 0) return Status::Ok;
    if (!offsets || !lengths || !macs32_out) return Status::InvalidArg;
    if (n_msgs > SIZE_MAX / 32u || n_msgs > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (lengths[i] >= ((1ULL << 61) - 64ULL)) return Status::Overflow;
        if (lengths[i] > 0) {
            if (!msgs) return Status::InvalidArg;
            if (offsets[i] > SIZE_MAX - lengths[i]) return Status::Overflow;
        }
    }
    Sm3HmacKeyState st{};
    Status ist = sm3_hmac_init_key(st, key, key_len);
    if (ist != Status::Ok) return ist;
    for (size_t i = 0; i < n_msgs; ++i) {
        const uint8_t* p = (lengths[i] > 0) ? (msgs + offsets[i]) : nullptr;
        sm3_hmac_with_state_cpu(st, p, lengths[i], macs32_out + i * 32u);
    }
    sm3_cpu_secure_zero(&st, sizeof(st));
    return Status::Ok;
}

Status hmac_multi_key_batch_cpu(const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                uint8_t* macs32_out, size_t n_msgs) {
    if (n_msgs == 0) return Status::Ok;
    if (!key_offsets || !key_lengths || !msg_offsets || !msg_lengths || !macs32_out) return Status::InvalidArg;
    if (n_msgs > SIZE_MAX / 32u || n_msgs > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (key_lengths[i] >= (1ULL << 61) || msg_lengths[i] >= ((1ULL << 61) - 64ULL)) return Status::Overflow;
        if (key_lengths[i] > 0) {
            if (!keys) return Status::InvalidArg;
            if (key_offsets[i] > SIZE_MAX - key_lengths[i]) return Status::Overflow;
        }
        if (msg_lengths[i] > 0) {
            if (!msgs) return Status::InvalidArg;
            if (msg_offsets[i] > SIZE_MAX - msg_lengths[i]) return Status::Overflow;
        }
    }
    for (size_t i = 0; i < n_msgs; ++i) {
        const uint8_t* k = (key_lengths[i] > 0) ? (keys + key_offsets[i]) : nullptr;
        const uint8_t* m = (msg_lengths[i] > 0) ? (msgs + msg_offsets[i]) : nullptr;
        Status st = sm3_hmac_cpu(k, key_lengths[i], m, msg_lengths[i], macs32_out + i * 32u);
        if (st != Status::Ok) return st;
    }
    return Status::Ok;
}

#ifndef GUOMI_HAS_ACCELERATOR
bool hash_messages_batch_cuda(const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0;
}
Status hash_messages_batch_async(GpuWorkspace&, const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0 ? Status::Ok : Status::NotAvailable;
}
Status hash_messages_batch(GpuWorkspace&, const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0 ? Status::Ok : Status::NotAvailable;
}
bool hmac_messages_batch_cuda(const uint8_t*, size_t, const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0;
}
bool hmac_multi_key_batch_cuda(const uint8_t*, const size_t*, const size_t*,
                               const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0;
}
Status hmac_messages_batch_async(GpuWorkspace&, const uint8_t*, size_t,
                                 const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0 ? Status::Ok : Status::NotAvailable;
}
Status hmac_messages_batch(GpuWorkspace&, const uint8_t*, size_t,
                           const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0 ? Status::Ok : Status::NotAvailable;
}
Status hmac_multi_key_batch_async(GpuWorkspace&, const uint8_t*, const size_t*, const size_t*,
                                  const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0 ? Status::Ok : Status::NotAvailable;
}
Status hmac_multi_key_batch(GpuWorkspace&, const uint8_t*, const size_t*, const size_t*,
                            const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n_msgs) {
    return n_msgs == 0 ? Status::Ok : Status::NotAvailable;
}
#endif

} // namespace sm3
} // namespace guomi
