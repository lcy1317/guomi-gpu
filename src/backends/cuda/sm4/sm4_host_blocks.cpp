#include "sm4_host_blocks.h"
#ifdef OPENSMX_SM4_HOST_BATCH
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace guomi::sm4::host {
using V = __m256i;
#define SM4_VEC __attribute__((target("avx2,gfni,pclmul,vpclmulqdq")))
#define SM4_INLINE SM4_VEC __attribute__((always_inline)) static inline

// A pair of byte-wise affine transforms with the GFNI field inverse
// implements the standard SM4 S-box. Each constant contains 8 binary rows.
SM4_INLINE V tau(V x) {
    x = _mm256_gf2p8affine_epi64_epi8(x, _mm256_set1_epi64x(0x669b0d608a162e14ull), 1);
    return _mm256_gf2p8affineinv_epi64_epi8(x, _mm256_set1_epi64x(0x598edb70229ca40eull), 0xd3);
}
SM4_INLINE V rot8(V x) {
    return _mm256_shuffle_epi8(x, _mm256_setr_epi8(3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14, 3, 0,
                                                   1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14));
}
SM4_INLINE V rot16(V x) {
    return _mm256_shuffle_epi8(x, _mm256_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3,
                                                   0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13));
}
SM4_INLINE V rot24(V x) {
    return _mm256_shuffle_epi8(x, _mm256_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12, 1, 2,
                                                   3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12));
}
SM4_INLINE V round_fn(V x) {
    V s = tau(x);
    V y = s ^ rot8(s) ^ rot16(s);
    return (s ^ rot24(s)) ^ (_mm256_slli_epi32(y, 2) ^ _mm256_srli_epi32(y, 30));
}
SM4_INLINE V bswap(V x) {
    return _mm256_shuffle_epi8(x, _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2,
                                                   1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
}
SM4_INLINE void transpose(V& a, V& b, V& c, V& d) {
    V ab0 = _mm256_unpacklo_epi32(a, b), ab1 = _mm256_unpackhi_epi32(a, b);
    V cd0 = _mm256_unpacklo_epi32(c, d), cd1 = _mm256_unpackhi_epi32(c, d);
    a = _mm256_unpacklo_epi64(ab0, cd0);
    b = _mm256_unpackhi_epi64(ab0, cd0);
    c = _mm256_unpacklo_epi64(ab1, cd1);
    d = _mm256_unpackhi_epi64(ab1, cd1);
}
SM4_INLINE V load(const uint8_t* p) {
    return _mm256_loadu_si256(reinterpret_cast<const V*>(p));
}
SM4_INLINE void store(uint8_t* p, V x) {
    _mm256_storeu_si256(reinterpret_cast<V*>(p), x);
}
struct Words {
    V a, b, c, d;
};
SM4_INLINE Words read(const uint8_t* p) {
    Words t{bswap(load(p)), bswap(load(p + 32)), bswap(load(p + 64)), bswap(load(p + 96))};
    transpose(t.a, t.b, t.c, t.d);
    return t;
}
SM4_INLINE void reverse(Words& x) {
    transpose(x.d, x.c, x.b, x.a);
    x = {bswap(x.d), bswap(x.c), bswap(x.b), bswap(x.a)};
}
SM4_INLINE void step(Words& t, V key) {
    V e = t.a ^ round_fn((t.b ^ t.c) ^ (t.d ^ key));
    t = {t.b, t.c, t.d, e};
}

template <bool Ctr, int N, bool Streaming = false>
SM4_VEC void blocks(const uint32_t* rk, Counter ctr, const uint8_t* in, uint8_t* out, size_t bytes) {
    const auto inc = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    for (size_t off = 0; off < bytes; off += 128 * N) {
        Words x[N];
#pragma GCC unroll 8
        for (int j = 0; j < N; ++j) {
            if constexpr (Ctr)
                x[j] = {_mm256_set1_epi32(ctr.a), _mm256_set1_epi32(ctr.b), _mm256_set1_epi32(ctr.c),
                        _mm256_add_epi32(inc, _mm256_set1_epi32(ctr.d + off / 16 + j * 8))};
            else
                x[j] = read(in + off + 128 * j);
        }
#pragma GCC unroll 4
        for (int r = 0; r < 32; ++r) {
            V k = _mm256_set1_epi32(rk[r]);
#pragma GCC unroll 8
            for (int j = 0; j < N; ++j)
                step(x[j], k);
        }
#pragma GCC unroll 8
        for (int j = 0; j < N; ++j) {
            reverse(x[j]);
            size_t i = off + 128 * j;
            if constexpr (Ctr) {
                x[j].a ^= load(in + i);
                x[j].b ^= load(in + i + 32);
                x[j].c ^= load(in + i + 64);
                x[j].d ^= load(in + i + 96);
            }
            if constexpr (Streaming) {
                V v[] = {x[j].a, x[j].b, x[j].c, x[j].d};
                for (int z = 0; z < 4; ++z) {
                    auto* p = reinterpret_cast<__m128i*>(out + i + 32 * z);
                    _mm_stream_si128(p, _mm256_castsi256_si128(v[z]));
                    _mm_stream_si128(p + 1, _mm256_extracti128_si256(v[z], 1));
                }
                continue;
            }
            store(out + i, x[j].a);
            store(out + i + 32, x[j].b);
            store(out + i + 64, x[j].c);
            store(out + i + 96, x[j].d);
        }
    }
}

// Multiply GHASH elements with bit 0 as the constant coefficient.
// The two carry-less folds use the low terms of x^128+x^7+x^2+x+1.
using X = __m128i;
SM4_INLINE X reduce(X lo, X hi) {
    const X p = _mm_set_epi64x(0, 0x87);
    X t = _mm_clmulepi64_si128(hi, p, 0x01);
    return lo ^ _mm_clmulepi64_si128(hi, p, 0) ^ _mm_slli_si128(t, 8) ^ _mm_clmulepi64_si128(t, p, 0x01);
}
SM4_INLINE X mul(X x, X y) {
    X m = _mm_clmulepi64_si128(x, y, 1) ^ _mm_clmulepi64_si128(x, y, 16);
    return reduce(_mm_clmulepi64_si128(x, y, 0) ^ _mm_slli_si128(m, 8),
                  _mm_clmulepi64_si128(x, y, 17) ^ _mm_srli_si128(m, 8));
}
SM4_INLINE X reflect(X x) {
    return _mm_gf2p8affine_epi64_epi8(x, _mm_set1_epi64x(0x8040201008040201ull), 0);
}
SM4_INLINE X fold(V x) {
    return _mm256_castsi256_si128(x) ^ _mm256_extracti128_si256(x, 1);
}
SM4_VEC static void expand(const uint8_t* h, uint8_t* powers) {
    X b = reflect(_mm_loadu_si128(reinterpret_cast<const X*>(h))), a = b;
    for (int i = 7; i >= 0; --i) {
        _mm_storeu_si128(reinterpret_cast<X*>(powers + i * 16), a);
        a = mul(a, b);
    }
}
SM4_VEC static void digest(const uint8_t* src, size_t bytes, const uint8_t* powers, Tag& out,
                           X acc = _mm_setzero_si128()) {
    for (size_t i = 0; i < bytes; i += 128) {
        V lo = {}, mid = {}, hi = {};
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            V a = _mm256_gf2p8affine_epi64_epi8(load(src + i + j * 32),
                                                _mm256_set1_epi64x(0x8040201008040201ull), 0);
            V b = load(powers + j * 32);
            if (!j) a ^= _mm256_zextsi128_si256(acc);
            lo ^= _mm256_clmulepi64_epi128(a, b, 0);
            mid ^= _mm256_clmulepi64_epi128(a, b, 1) ^ _mm256_clmulepi64_epi128(a, b, 16);
            hi ^= _mm256_clmulepi64_epi128(a, b, 17);
        }
        X m = fold(mid);
        acc = reduce(fold(lo) ^ _mm_slli_si128(m, 8), fold(hi) ^ _mm_srli_si128(m, 8));
    }
    _mm_storeu_si128(reinterpret_cast<X*>(out.bytes), reflect(acc));
}

// Expand eight independent keys together. Round keys, H and E(J0) are
// local to one worker and discarded after these eight records.
struct Schedules {
    Words counter;
    uint32_t key[32][8];
    uint8_t h[128], mask[128];
};
SM4_VEC static void schedule(Schedules& s, const uint8_t* keys, const uint8_t* ivs) {
    Words k = read(keys);
    k.a ^= _mm256_set1_epi32(0xa3b1bac6);
    k.b ^= _mm256_set1_epi32(0x56aa3350);
    k.c ^= _mm256_set1_epi32(0x677d9197);
    k.d ^= _mm256_set1_epi32(0xb27022dc);
    uint8_t iv[128] = {};
    for (int i = 0; i < 8; ++i) {
        std::memcpy(iv + 16 * i, ivs + 12 * i, 12);
        iv[16 * i + 15] = 1;
    }
    Words hash{}, mask = read(iv);
    s.counter = mask;
    V c = _mm256_set1_epi32(0x00070e15);
    for (int i = 0; i < 32; ++i) {
        V a = tau((k.b ^ k.c) ^ (k.d ^ c));
        V t = (k.a ^ a) ^ (_mm256_slli_epi32(a, 13) ^ _mm256_srli_epi32(a, 19)) ^
              (_mm256_slli_epi32(a, 23) ^ _mm256_srli_epi32(a, 9));
        k = {k.b, k.c, k.d, t};
        c = _mm256_add_epi8(c, _mm256_set1_epi8(28));
        _mm256_storeu_si256(reinterpret_cast<V*>(s.key[i]), t);
        step(hash, t);
        step(mask, t);
    }
    reverse(hash);
    reverse(mask);
    std::memcpy(s.h, &hash, 128);
    std::memcpy(s.mask, &mask, 128);
}

SM4_INLINE X square_packet(X x) {
    return reduce(_mm_clmulepi64_si128(x, x, 0), _mm_clmulepi64_si128(x, x, 17));
}

// The GHASH powers of each new packet are independent. Squaring in
// characteristic two eliminates the cross terms of a general product.
SM4_INLINE void packet_powers(const uint8_t* hash, uint8_t* powers) {
    const X a = reflect(_mm_loadu_si128(reinterpret_cast<const X*>(hash)));
    const X b = square_packet(a);
    const X c = mul(a, b);
    const X d = square_packet(b);
    const X e = mul(a, d);
    const X f = square_packet(c);
    const X g = mul(c, d);
    const X h = square_packet(d);
    auto* out = reinterpret_cast<X*>(powers);
    _mm_storeu_si128(out, h);
    _mm_storeu_si128(out + 1, g);
    _mm_storeu_si128(out + 2, f);
    _mm_storeu_si128(out + 3, e);
    _mm_storeu_si128(out + 4, d);
    _mm_storeu_si128(out + 5, c);
    _mm_storeu_si128(out + 6, b);
    _mm_storeu_si128(out + 7, a);
}

SM4_VEC static X aad_prefix(const uint8_t* data, size_t n, X h) {
    X y = {};
    while (n >= 16) {
        y = mul(y ^ reflect(_mm_loadu_si128(reinterpret_cast<const X*>(data))), h);
        n -= 16;
        data += 16;
    }
    if (n) {
        uint8_t tmp[16] = {};
        std::memcpy(tmp, data, n);
        y = mul(y ^ reflect(_mm_loadu_si128(reinterpret_cast<const X*>(tmp))), h);
    }
    return y;
}
static uint32_t be32(const uint8_t* p) {
    uint32_t x;
    std::memcpy(&x, p, 4);
    return __builtin_bswap32(x);
}
static void payload(const uint32_t* rk, const uint8_t* iv, const uint8_t* in, uint8_t* out, size_t n) {
    Counter ctr{be32(iv), be32(iv + 4), be32(iv + 8), 2};
    size_t p = n / 384 * 384;
    if (p) blocks<true, 3>(rk, ctr, in, out, p);
    ctr.d += uint32_t(p / 16);
    if (n - p == 256)
        blocks<true, 2>(rk, ctr, in + p, out + p, 256);
    else if (n > p)
        blocks<true, 1>(rk, ctr, in + p, out + p, 128);
}

// Adjacent vector lanes share the packet offset and carry independent keys.
SM4_INLINE void xor_pair(V stream, const uint8_t* in, uint8_t* out, size_t stride) {
    const X a = _mm_loadu_si128(reinterpret_cast<const X*>(in));
    const X b = _mm_loadu_si128(reinterpret_cast<const X*>(in + stride));
    _mm_storeu_si128(reinterpret_cast<X*>(out), a ^ _mm256_castsi256_si128(stream));
    _mm_storeu_si128(reinterpret_cast<X*>(out + stride), b ^ _mm256_extracti128_si256(stream, 1));
}
template <int ILP>
SM4_VEC static void parallel_payload(const Schedules& s, const uint8_t* in, uint8_t* out, size_t stride,
                                     size_t start, size_t end) {
    for (size_t pos = start; pos < end; pos += ILP * 16u) {
        Words x[ILP];
#pragma GCC unroll 4
        for (int j = 0; j < ILP; ++j)
            x[j] = {s.counter.a, s.counter.b, s.counter.c, _mm256_set1_epi32(2 + pos / 16 + j)};
#pragma GCC unroll 4
        for (int r = 0; r < 32; ++r) {
            const V k = _mm256_loadu_si256(reinterpret_cast<const V*>(s.key[r]));
#pragma GCC unroll 4
            for (int j = 0; j < ILP; ++j)
                step(x[j], k);
        }
#pragma GCC unroll 4
        for (int j = 0; j < ILP; ++j) {
            reverse(x[j]);
            const size_t off = pos + j * 16u;
            xor_pair(x[j].a, in + off, out + off, stride);
            xor_pair(x[j].b, in + off + 2 * stride, out + off + 2 * stride, stride);
            xor_pair(x[j].c, in + off + 4 * stride, out + off + 4 * stride, stride);
            xor_pair(x[j].d, in + off + 6 * stride, out + off + 6 * stride, stride);
        }
    }
}
SM4_VEC static void eight(const Schedules& s, const uint8_t* in, uint8_t* out, size_t n) {
    const size_t a = n / (3 * 16) * (3 * 16);
    parallel_payload<3>(s, in, out, n, 0, a);
    if (a < n) parallel_payload<1>(s, in, out, n, a, n);
}

SM4_VEC static void packet_group(Packets& job, size_t base) {
    Schedules s;
    schedule(s, job.keys + 16 * base, job.ivs + 12 * base);
    bool all_ok = true;
    alignas(32) uint8_t powers[128];
    const size_t n = job.stride, tlen = job.tag_len;
    if (!job.valid) eight(s, job.input + base * n, job.output + base * n, n);
    for (size_t j = 0; j < 8; ++j) {
        const size_t i = base + j;
        const auto* in = job.input + i * n;
        auto* out = job.output + i * n;

        packet_powers(s.h + 16 * j, powers);
        const auto h = _mm_loadu_si128(reinterpret_cast<const X*>(powers + 112));
        const size_t alen = job.lengths[i];
        X y = aad_prefix(alen ? job.aad + job.offsets[i] : nullptr, alen, h);

        Tag hash;
        digest(job.valid ? in : out, n, powers, hash, y);
        const auto lens = _mm_set_epi64x(__builtin_bswap64(n * 8), __builtin_bswap64(alen * 8));
        y = mul(reflect(_mm_loadu_si128(reinterpret_cast<const X*>(hash.bytes)) ^ lens), h);
        const X mask = _mm_loadu_si128(reinterpret_cast<const X*>(s.mask + 16 * j));
        _mm_storeu_si128(reinterpret_cast<X*>(hash.bytes), reflect(y) ^ mask);
        if (job.valid) {
            uint8_t diff = 0;
            for (size_t j = 0; j < tlen; ++j)
                diff |= hash.bytes[j] ^ job.tags[i * tlen + j];
            job.valid[i] = diff == 0;
            if (diff) {
                std::memset(out, 0, n);
                all_ok = false;
            }
        } else {
            std::memcpy(job.tag_out + i * tlen, hash.bytes, tlen);
        }
        secure_zero(&hash, sizeof hash);
    }
    if (job.valid) {
        if (all_ok)
            eight(s, job.input + base * n, job.output + base * n, n);
        else {
            uint32_t rk[32];
            for (size_t j = 0; j < 8; ++j)
                if (job.valid[base + j]) {
                    for (int r = 0; r < 32; ++r)
                        rk[r] = s.key[r][(j >> 1) + 4 * (j & 1)];
                    const size_t i = base + j;
                    payload(rk, job.ivs + 12 * i, job.input + i * n, job.output + i * n, n);
                }
            secure_zero(rk, sizeof rk);
        }
    }
    secure_zero(&s, sizeof s);
    secure_zero(powers, sizeof powers);
}

void Packets::run(void* p, size_t index) noexcept {
    auto& job = *static_cast<Packets*>(p);
    constexpr size_t group = 32;
    const size_t base = group * index;
    for (size_t i = base; i < std::min(base + group, job.count); i += 8)
        packet_group(job, job.first + i);
}
static bool intersects(const void* x, size_t nx, const void* y, size_t ny) {
    if (!nx || !ny) return false;
    uintptr_t a = reinterpret_cast<uintptr_t>(x), b = reinterpret_cast<uintptr_t>(y);
    return a > b ? a - b < ny : b - a < nx;
}
size_t Packets::split(size_t n, size_t unit, size_t aad_bytes, const uint8_t* k, const uint8_t* iv,
                      const uint8_t* ad, const size_t* off, const size_t* len, const size_t* mo,
                      const size_t* ml, const uint8_t* in, uint8_t* out, const uint8_t* auth, uint8_t* result,
                      size_t tlen, uint8_t* bitmap) {
    if (unit % 128 || unit < 256 || unit > 16384) return n;
    size_t bytes = n * unit;
    auto unsafe = [&](const void* dst, size_t size) {
        return intersects(dst, size, k, n * 16) || intersects(dst, size, iv, n * 12) ||
               intersects(dst, size, ad, aad_bytes) || intersects(dst, size, off, n * sizeof(size_t)) ||
               intersects(dst, size, mo, n * sizeof(size_t)) || intersects(dst, size, ml, n * sizeof(size_t)) ||
               intersects(dst, size, len, n * sizeof(size_t)) || intersects(dst, size, in, bytes) ||
               (bitmap && intersects(dst, size, auth, n * tlen));
    };
    auto* aux = bitmap ? bitmap : result;
    size_t capacity = bitmap ? n : n * tlen;
    if (unsafe(out, bytes) || unsafe(aux, capacity) || intersects(out, bytes, aux, capacity)) return n;
    const unsigned workers = team.claim();
    if (!workers) return n;
    // Account for key expansion and authentication on both processors.
    count = (n * workers / (workers + 4u)) & ~size_t(7);
    first = n - count;
    keys = k;
    ivs = iv;
    aad = ad;
    offsets = off;
    lengths = len;
    input = in;
    output = out;
    tags = auth;
    tag_out = result;
    valid = bitmap;
    stride = unit;
    tag_len = tlen;
    team.start((count + 31) / 32, run, this);
    return first;
}

void Suffix::run(void* ptr, size_t i) noexcept {
    auto& s = *static_cast<Suffix*>(ptr);
    const size_t pos = i * chunk;
    auto ctr = s.first;
    ctr.d += uint32_t(pos / 16);
    const auto* in = s.src + pos;
    auto* out = s.dst + pos;
    // Avoid cache allocation for write-only output. Sealing reads the
    // ciphertext immediately for GHASH, so keep those stores cached.
    if ((s.mode == Mode::Ecb || s.mode == Mode::Ctr) && !(reinterpret_cast<uintptr_t>(out) & 15)) {
        if (s.mode == Mode::Ecb)
            blocks<false, 3, true>(s.keys, ctr, in, out, chunk);
        else
            blocks<true, 3, true>(s.keys, ctr, in, out, chunk);
        _mm_sfence();
    } else if (s.mode == Mode::Ecb)
        blocks<false, 3>(s.keys, ctr, in, out, chunk);
    else if (s.mode != Mode::Authenticate)
        blocks<true, 3>(s.keys, ctr, in, out, chunk);
    if (s.mode == Mode::Seal || s.mode == Mode::Authenticate)
        digest(s.mode == Mode::Seal ? out : in, chunk, s.powers, s.hashes[i]);
}

bool supported() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("gfni") &&
           __builtin_cpu_supports("vpclmulqdq") && __builtin_cpu_supports("pclmul");
}
size_t Suffix::prepare(const uint8_t* in, uint8_t* out, size_t bytes, const uint32_t* rk, Counter ctr, Mode op,
                       const uint8_t* h) {
    if (bytes < (32u << 20)) return bytes;
    const unsigned n = team.claim();
    if (!n) return bytes;
    // The CUDA prefix is weighted by throughput including PCIe copies.
    // CTR waits for device completion before the first host write.
    const unsigned weight = op == Mode::Ctr ? 2u : 3u;
    const size_t chunks = bytes / chunk;
    const size_t count = (chunks * n) / (weight + n);
    if (!count) return bytes;
    if (h) {
        hashes.reset(new (std::nothrow) Tag[count]);
        if (!hashes) return bytes;
        expand(h, powers);
    }
    size_t gpu = bytes - count * chunk;
    parts = count;
    first = ctr;
    first.d += uint32_t(gpu / 16);
    src = in + gpu;
    dst = out + gpu;
    keys = rk;
    return gpu;
}

Suffix::~Suffix() {
    finish();
    if (hashes) {
        secure_zero(hashes.get(), parts * sizeof(Tag));
        secure_zero(powers, sizeof powers);
    }
    secure_zero(&first, sizeof first);
}
} // namespace guomi::sm4::host
#endif
