#pragma once
#include <cstddef>
#include <cstdint>
#if defined(OPENSMX_HOST_ASSIST) && !defined(__CUDA_ARCH__)
#include "core/cuda_host_batch.h"
#include <memory>
#define OPENSMX_SM4_HOST_BATCH
#endif

namespace guomi::sm4::host {
#ifdef OPENSMX_SM4_HOST_BATCH
bool supported();
#else
inline bool supported() {
    return false;
}
#endif
struct Counter {
    uint32_t a, b, c, d;
};
enum class Mode { Ecb, Ctr, Seal, Authenticate };
struct Tag {
    uint8_t bytes[16];
};
struct Suffix {
    static constexpr size_t chunk = 192u << 10;
    size_t parts = 0;
#ifdef OPENSMX_SM4_HOST_BATCH
    cuda_detail::HostBatch team;
    std::unique_ptr<Tag[]> hashes;
    alignas(32) uint8_t powers[128];
    const uint32_t* keys = nullptr;
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    Counter first{};
    Mode mode{};
    static void run(void*, size_t) noexcept;
    size_t prepare(const uint8_t* input, uint8_t* output, size_t bytes, const uint32_t* rk, Counter ctr,
                   Mode op, const uint8_t* h = nullptr);
    void start(Mode op) {
        if (parts) {
            mode = op;
            team.start(parts, run, this);
        }
    }
    void finish() { team.join(); }
    const uint8_t* hash(size_t i) const { return hashes[i].bytes; }
    ~Suffix();
#else
    size_t prepare(const uint8_t*, uint8_t*, size_t n, const uint32_t*, Counter, Mode,
                   const uint8_t* = nullptr) {
        return n;
    }
    void start(Mode) {}
    void finish() {}
    const uint8_t* hash(size_t) const { return nullptr; }
#endif
};

// The CUDA prefix and the CPU ranges own disjoint, whole records.
struct Packets {
#ifdef OPENSMX_SM4_HOST_BATCH
    cuda_detail::HostBatch team;
    const uint8_t *keys, *ivs, *aad, *input, *tags;
    const size_t *offsets, *lengths;
    uint8_t *output, *tag_out, *valid;
    size_t stride, tag_len, first, count;
    static void run(void*, size_t) noexcept;
    size_t split(size_t n, size_t unit, size_t aad_bytes, const uint8_t* k, const uint8_t* iv,
                 const uint8_t* ad, const size_t* off, const size_t* len, const size_t* mo, const size_t* ml,
                 const uint8_t* in, uint8_t* out, const uint8_t* auth, uint8_t* result, size_t tlen,
                 uint8_t* bitmap);
    ~Packets() { team.join(); }
#else
    template <class... Args> size_t split(size_t n, Args...) { return n; }
#endif
};
} // namespace guomi::sm4::host
