#include "sm3_host_avx2.h"
#if defined(OPENSMX_HOST_ASSIST)
#include "core/bench_utils.h"
#include <immintrin.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2")
#endif
namespace guomi::sm3::detail {
namespace {
using Vec = uint32_t __attribute__((vector_size(32)));
constexpr uint32_t iv[] = {0x7380166fu, 0x4914b2b9u, 0x172442d7u, 0xda8a0600u,
                           0xa96f30bcu, 0x163138aau, 0xe38dee4du, 0xb0fb0e4eu};
inline Vec splat(uint32_t x) {
    return (Vec)_mm256_set1_epi32(static_cast<int>(x));
}

template <unsigned Bits> inline Vec rotl(Vec x) {
    if constexpr (Bits == 8)
        return (Vec)_mm256_shuffle_epi8((__m256i)x,
                                        _mm256_setr_epi8(3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14,
                                                         3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14));
    else
        return (x << Bits) | (x >> (32 - Bits));
}
inline __m256i reverse_words(__m256i x) {
    return _mm256_shuffle_epi8(x, _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2,
                                                   1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
}

// Transpose eight rows of eight 32-bit words, preserving lane order.
inline void transpose(__m256i* x) {
    __m256i p[8], q[8];
    for (int i = 0; i < 8; i += 2) {
        p[i] = _mm256_unpacklo_epi32(x[i], x[i + 1]);
        p[i + 1] = _mm256_unpackhi_epi32(x[i], x[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        q[i] = _mm256_unpacklo_epi64(p[i], p[i + 2]);
        q[i + 1] = _mm256_unpackhi_epi64(p[i], p[i + 2]);
        q[i + 2] = _mm256_unpacklo_epi64(p[i + 1], p[i + 3]);
        q[i + 3] = _mm256_unpackhi_epi64(p[i + 1], p[i + 3]);
    }
    for (int i = 0; i < 4; ++i) {
        x[i] = _mm256_permute2x128_si256(q[i], q[i + 4], 0x20);
        x[i + 4] = _mm256_permute2x128_si256(q[i], q[i + 4], 0x31);
    }
}
inline void read_words(Vec* w, const uint8_t* base, size_t stride) {
    __m256i x[8];
    for (int i = 0; i < 8; ++i)
        x[i] = reverse_words(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + i * stride)));
    transpose(x);
    for (int i = 0; i < 8; ++i)
        w[i] = (Vec)x[i];
}

constexpr uint32_t round_constant(unsigned j) {
    const uint32_t t = j < 16 ? 0x79cc4519u : 0x7a879d8au;
    return (t << (j & 31)) | (t >> ((32 - j) & 31));
}
struct Scratch {
    Vec w[68], digest[8], outer[8];
};

__attribute__((noinline)) void compress(Vec* state, Vec* w) {
    Vec a = state[0], b = state[1], c = state[2], d = state[3];
    Vec e = state[4], f = state[5], g = state[6], h = state[7];
#pragma GCC unroll 64
    for (unsigned j = 0; j < 64; ++j) {
        if (j >= 12) {
            const Vec t = w[j - 12] ^ w[j - 5] ^ rotl<15>(w[j + 1]);
            w[j + 4] = t ^ rotl<15>(t ^ rotl<8>(t)) ^ rotl<7>(w[j - 9]) ^ w[j - 2];
        }
        const Vec ar = rotl<12>(a);
        const Vec ss1 = rotl<7>(ar + e + splat(round_constant(j)));
        const Vec ff = j < 16 ? (a ^ b ^ c) : ((a & b) | (c & (a ^ b)));
        const Vec gg = j < 16 ? (e ^ f ^ g) : (g ^ (e & (f ^ g)));
        const Vec t1 = (ff + d) + ((ss1 ^ ar) + (w[j] ^ w[j + 4]));
        const Vec t2 = (gg + h) + (ss1 + w[j]);
        d = c;
        c = rotl<9>(b);
        b = a;
        a = t1;
        h = g;
        g = rotl<19>(f);
        f = e;
        e = t2 ^ rotl<9>(t2 ^ rotl<8>(t2));
    }
    state[0] ^= a;
    state[1] ^= b;
    state[2] ^= c;
    state[3] ^= d;
    state[4] ^= e;
    state[5] ^= f;
    state[6] ^= g;
    state[7] ^= h;
}
inline void set_iv(Vec* state, const uint32_t* words) {
    for (int j = 0; j < 8; ++j)
        state[j] = splat(words[j]);
}
inline void key_block(Vec* state, Vec* w, const uint8_t* keys, uint32_t pad) {
    set_iv(state, iv);
    read_words(w, keys, 32);
    for (int j = 0; j < 8; ++j) {
        w[j] ^= splat(pad);
        w[j + 8] = splat(pad);
    }
    compress(state, w);
}
} // namespace

void sm3_host_eight(const uint8_t* msgs, size_t len, uint8_t* out, const Sm3HmacKeyState* shared,
                    const uint8_t* keys) noexcept {
    Scratch s;
    Vec* w = s.w;
    if (keys)
        key_block(s.digest, w, keys, 0x36363636u);
    else
        set_iv(s.digest, shared ? shared->ipad_iv : iv);
    for (size_t off = 0; off < len; off += 64) {
        read_words(w, msgs + off, len);
        read_words(w + 8, msgs + off + 32, len);
        compress(s.digest, w);
    }
    const bool mac = shared || keys;
    const uint64_t bits = (len + (mac ? 64u : 0u)) * 8ULL;
    w[0] = splat(0x80000000u);
    for (int i = 1; i < 14; ++i)
        w[i] = Vec{};
    w[14] = splat(bits >> 32);
    w[15] = splat(static_cast<uint32_t>(bits));
    compress(s.digest, w);
    if (mac) {
        if (keys)
            key_block(s.outer, w, keys, 0x5c5c5c5cu);
        else
            set_iv(s.outer, shared->opad_iv);
        for (int j = 0; j < 8; ++j)
            w[j] = s.digest[j];
        w[8] = splat(0x80000000u);
        for (int j = 9; j < 15; ++j)
            w[j] = Vec{};
        w[15] = splat(96u * 8u);
        compress(s.outer, w);
    }
    __m256i x[8];
    for (int j = 0; j < 8; ++j)
        x[j] = reverse_words((__m256i)(mac ? s.outer[j] : s.digest[j]));
    transpose(x);
    for (int j = 0; j < 8; ++j)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 32 * j), x[j]);
    secure_zero(&s, sizeof s);
    secure_zero(x, sizeof x);
}
} // namespace guomi::sm3::detail
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
#endif
