#include "guomi_gpu/sm3.h"
#include "guomi_gpu/sm4.h"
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
    if (rem) memcpy(pad, msg + pos, rem);
    pad[rem] = 0x80;
    size_t pad_len = (rem < 56) ? 64 : 128;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) pad[pad_len - 1 - i] = (uint8_t)(bitlen >> (8 * i));
    for (size_t off = 0; off < pad_len; off += 64) sm3_compress_cpu(V, pad + off);
    for (int i = 0; i < 8; ++i) put_be32(out + 4 * i, V[i]);
}

} // namespace sm3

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

} // namespace sm4
} // namespace guomi
