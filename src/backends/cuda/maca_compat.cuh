#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// ============================================================================
// MetaX MACA (xcore1002 / wave64) Device Compatibility & Native Primitives
// - Cleanly isolates CUDA PTX intrinsics from MACA LLVM native lowering
// - Enforces 64-bit active masks and explicit width=32 sub-warp shuffles
// ============================================================================

#if defined(__MACACC__)
    #define OPENSMX_IS_MACA_DEVICE 1
    using opensmx_mask_t = uint64_t;
    static constexpr opensmx_mask_t OPENSMX_FULL_MASK = 0xFFFFFFFFFFFFFFFFULL;
#else
    #define OPENSMX_IS_MACA_DEVICE 0
    using opensmx_mask_t = unsigned;
    static constexpr opensmx_mask_t OPENSMX_FULL_MASK = 0xFFFFFFFFu;
#endif

__device__ __forceinline__ opensmx_mask_t opensmx_activemask() {
#if defined(__MACACC__)
    return static_cast<uint64_t>(__activemask());
#else
    return __activemask();
#endif
}

template <typename T>
__device__ __forceinline__ T opensmx_shfl_sync_w32(T val, int src_lane) {
#if defined(__MACACC__)
    return __shfl_sync(0xFFFFFFFFFFFFFFFFULL, val, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, val, src_lane);
#endif
}

template <typename T>
__device__ __forceinline__ T opensmx_shfl_xor_sync_w32(T val, int lane_mask) {
#if defined(__MACACC__)
    return __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, val, lane_mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, val, lane_mask);
#endif
}

template <int LUT>
__device__ __forceinline__ uint32_t opensmx_lop3(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__MACACC__)
    // Exact minimal-instruction expressions lowering natively to xor_xor_b32 / and_or_b32 on xcore1002
    if constexpr (LUT == 0x96) return a ^ b ^ c;
    else if constexpr (LUT == 0xCA) return (a & b) | (~a & c);
    else if constexpr (LUT == 0xE8) return (a & b) | (c & (a | b));
    else if constexpr (LUT == 0x60) return a & (b ^ c);
    else if constexpr (LUT == 0x6A) return (a & b) ^ c;
    else if constexpr (LUT == 0x69) return ~(a ^ b ^ c);
    else if constexpr (LUT == 0xF6) return a | (b ^ c);
    else if constexpr (LUT == 0x50) return a & ~c;
    else if constexpr (LUT == 0xC9) return (a & b) | ~(a | (b ^ c));
    else if constexpr (LUT == 0x8E) return (b & c) | (~a & (b ^ c));
    else if constexpr (LUT == 0xEA) return (a & b) | c;
    else if constexpr (LUT == 0x26) return (b ^ c) & ~(a & b);
    else {
        uint32_t r = 0u;
        if constexpr ((LUT & 0x01) != 0) r |= (~a & ~b & ~c);
        if constexpr ((LUT & 0x02) != 0) r |= (~a & ~b &  c);
        if constexpr ((LUT & 0x04) != 0) r |= (~a &  b & ~c);
        if constexpr ((LUT & 0x08) != 0) r |= (~a &  b &  c);
        if constexpr ((LUT & 0x10) != 0) r |= ( a & ~b & ~c);
        if constexpr ((LUT & 0x20) != 0) r |= ( a & ~b &  c);
        if constexpr ((LUT & 0x40) != 0) r |= ( a &  b & ~c);
        if constexpr ((LUT & 0x80) != 0) r |= ( a &  b &  c);
        return r;
    }
#else
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
#endif
}

__device__ __forceinline__ void opensmx_prefetch_l1(const void* p) {
#if defined(__MACACC__)
    (void)p;
#else
    asm volatile("prefetch.global.L1 [%0];\n\t" :: "l"(p));
#endif
}

__device__ __forceinline__ uint4 opensmx_ld_global_nc_u4(const uint4* p) {
#if defined(__MACACC__)
    return __ldcs(p);
#else
    return __ldcs(p);
#endif
}

__device__ __forceinline__ void opensmx_st_global_cs_u4(uint4* p, const uint4& v) {
    __stcs(p, v);
}

#if defined(__MACACC__)
#include <type_traits>
struct OpenSMX_I128;

struct OpenSMX_U128 {
    uint64_t lo, hi;
    __host__ __device__ __forceinline__ constexpr OpenSMX_U128() : lo(0), hi(0) {}
    __host__ __device__ __forceinline__ constexpr OpenSMX_U128(uint64_t l, uint64_t h) : lo(l), hi(h) {}
    template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
    __host__ __device__ __forceinline__ constexpr OpenSMX_U128(T v)
        : lo((uint64_t)v), hi((std::is_signed<T>::value && v < 0) ? ~0ULL : 0ULL) {}
    __host__ __device__ __forceinline__ OpenSMX_U128(const OpenSMX_I128& v);

    __host__ __device__ __forceinline__ explicit operator uint64_t() const { return lo; }
    __host__ __device__ __forceinline__ explicit operator int64_t() const { return (int64_t)lo; }
    __host__ __device__ __forceinline__ explicit operator uint32_t() const { return (uint32_t)lo; }
    __host__ __device__ __forceinline__ explicit operator int() const { return (int)lo; }
    __host__ __device__ __forceinline__ explicit operator bool() const { return (lo | hi) != 0ULL; }

    __host__ __device__ __forceinline__ static OpenSMX_U128 mul64(uint64_t a, uint64_t b) {
        uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
        uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
        uint64_t p00 = (uint64_t)a0 * b0;
        uint64_t p01 = (uint64_t)a0 * b1;
        uint64_t p10 = (uint64_t)a1 * b0;
        uint64_t p11 = (uint64_t)a1 * b1;
        uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
        uint64_t rlo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
        uint64_t rhi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
        return OpenSMX_U128(rlo, rhi);
    }

    __host__ __device__ __forceinline__ OpenSMX_U128 operator+(const OpenSMX_U128& o) const {
        uint64_t rlo = lo + o.lo;
        return OpenSMX_U128(rlo, hi + o.hi + (rlo < lo ? 1ULL : 0ULL));
    }
    __host__ __device__ __forceinline__ OpenSMX_U128 operator-(const OpenSMX_U128& o) const {
        uint64_t rlo = lo - o.lo;
        return OpenSMX_U128(rlo, hi - o.hi - (lo < o.lo ? 1ULL : 0ULL));
    }
    __host__ __device__ __forceinline__ OpenSMX_U128& operator+=(const OpenSMX_U128& o) { *this = *this + o; return *this; }
    __host__ __device__ __forceinline__ OpenSMX_U128& operator-=(const OpenSMX_U128& o) { *this = *this - o; return *this; }
    __host__ __device__ __forceinline__ OpenSMX_U128 operator-() const {
        return OpenSMX_U128(0ULL, 0ULL) - *this;
    }
    __host__ __device__ __forceinline__ OpenSMX_U128 operator*(const OpenSMX_U128& o) const {
        OpenSMX_U128 m = mul64(lo, o.lo);
        return OpenSMX_U128(m.lo, m.hi + lo * o.hi + hi * o.lo);
    }
    __host__ __device__ __forceinline__ OpenSMX_U128 operator|(const OpenSMX_U128& o) const {
        return OpenSMX_U128(lo | o.lo, hi | o.hi);
    }
    __host__ __device__ __forceinline__ OpenSMX_U128 operator&(const OpenSMX_U128& o) const {
        return OpenSMX_U128(lo & o.lo, hi & o.hi);
    }
    __host__ __device__ __forceinline__ OpenSMX_U128 operator<<(int s) const {
        if (s <= 0) return *this;
        if (s >= 128) return OpenSMX_U128(0ULL, 0ULL);
        if (s >= 64) return OpenSMX_U128(0ULL, lo << (s - 64));
        return OpenSMX_U128(lo << s, (hi << s) | (lo >> (64 - s)));
    }
    __host__ __device__ __forceinline__ OpenSMX_U128 operator>>(int s) const {
        if (s <= 0) return *this;
        if (s >= 128) return OpenSMX_U128(0ULL, 0ULL);
        if (s >= 64) return OpenSMX_U128(hi >> (s - 64), 0ULL);
        return OpenSMX_U128((lo >> s) | (hi << (64 - s)), hi >> s);
    }
    __host__ __device__ __forceinline__ bool operator==(const OpenSMX_U128& o) const { return lo == o.lo && hi == o.hi; }
    __host__ __device__ __forceinline__ bool operator!=(const OpenSMX_U128& o) const { return !(*this == o); }
    __host__ __device__ __forceinline__ bool operator<(const OpenSMX_U128& o) const {
        return (hi != o.hi) ? (hi < o.hi) : (lo < o.lo);
    }
    __host__ __device__ __forceinline__ bool operator>(const OpenSMX_U128& o) const { return o < *this; }
    __host__ __device__ __forceinline__ bool operator<=(const OpenSMX_U128& o) const { return !(o < *this); }
    __host__ __device__ __forceinline__ bool operator>=(const OpenSMX_U128& o) const { return !(*this < o); }
};

struct OpenSMX_I128 {
    uint64_t lo, hi;
    __host__ __device__ __forceinline__ constexpr OpenSMX_I128() : lo(0), hi(0) {}
    __host__ __device__ __forceinline__ constexpr OpenSMX_I128(uint64_t l, uint64_t h) : lo(l), hi(h) {}
    template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
    __host__ __device__ __forceinline__ constexpr OpenSMX_I128(T v)
        : lo((uint64_t)v), hi((std::is_signed<T>::value && v < 0) ? ~0ULL : 0ULL) {}
    __host__ __device__ __forceinline__ constexpr OpenSMX_I128(const OpenSMX_U128& v) : lo(v.lo), hi(v.hi) {}

    __host__ __device__ __forceinline__ explicit operator uint64_t() const { return lo; }
    __host__ __device__ __forceinline__ explicit operator int64_t() const { return (int64_t)lo; }
    __host__ __device__ __forceinline__ explicit operator uint32_t() const { return (uint32_t)lo; }
    __host__ __device__ __forceinline__ explicit operator int() const { return (int)lo; }
    __host__ __device__ __forceinline__ explicit operator bool() const { return (lo | hi) != 0ULL; }

    __host__ __device__ __forceinline__ OpenSMX_I128 operator+(const OpenSMX_I128& o) const {
        uint64_t rlo = lo + o.lo;
        return OpenSMX_I128(rlo, hi + o.hi + (rlo < lo ? 1ULL : 0ULL));
    }
    __host__ __device__ __forceinline__ OpenSMX_I128 operator-(const OpenSMX_I128& o) const {
        uint64_t rlo = lo - o.lo;
        return OpenSMX_I128(rlo, hi - o.hi - (lo < o.lo ? 1ULL : 0ULL));
    }
    __host__ __device__ __forceinline__ OpenSMX_I128& operator+=(const OpenSMX_I128& o) { *this = *this + o; return *this; }
    __host__ __device__ __forceinline__ OpenSMX_I128& operator-=(const OpenSMX_I128& o) { *this = *this - o; return *this; }
    __host__ __device__ __forceinline__ OpenSMX_I128 operator-() const {
        return OpenSMX_I128(0ULL, 0ULL) - *this;
    }
    __host__ __device__ __forceinline__ OpenSMX_I128 operator*(const OpenSMX_I128& o) const {
        OpenSMX_U128 m = OpenSMX_U128::mul64(lo, o.lo);
        return OpenSMX_I128(m.lo, m.hi + lo * o.hi + hi * o.lo);
    }
    __host__ __device__ __forceinline__ OpenSMX_I128 operator<<(int s) const {
        if (s <= 0) return *this;
        if (s >= 128) return OpenSMX_I128(0ULL, 0ULL);
        if (s >= 64) return OpenSMX_I128(0ULL, lo << (s - 64));
        return OpenSMX_I128(lo << s, (hi << s) | (lo >> (64 - s)));
    }
    __host__ __device__ __forceinline__ OpenSMX_I128 operator>>(int s) const {
        if (s <= 0) return *this;
        uint64_t sign = (uint64_t)((int64_t)hi >> 63);
        if (s >= 128) return OpenSMX_I128(sign, sign);
        if (s >= 64) return OpenSMX_I128((uint64_t)((int64_t)hi >> (s - 64)), sign);
        return OpenSMX_I128((lo >> s) | (hi << (64 - s)), (uint64_t)((int64_t)hi >> s));
    }
    __host__ __device__ __forceinline__ bool operator==(const OpenSMX_I128& o) const { return lo == o.lo && hi == o.hi; }
    __host__ __device__ __forceinline__ bool operator!=(const OpenSMX_I128& o) const { return !(*this == o); }
    __host__ __device__ __forceinline__ bool operator<(const OpenSMX_I128& o) const {
        return (hi != o.hi) ? ((int64_t)hi < (int64_t)o.hi) : (lo < o.lo);
    }
    __host__ __device__ __forceinline__ bool operator>(const OpenSMX_I128& o) const { return o < *this; }
    __host__ __device__ __forceinline__ bool operator<=(const OpenSMX_I128& o) const { return !(o < *this); }
    __host__ __device__ __forceinline__ bool operator>=(const OpenSMX_I128& o) const { return !(*this < o); }
    __host__ __device__ __forceinline__ bool operator<(int o) const { return *this < OpenSMX_I128(o); }
    __host__ __device__ __forceinline__ bool operator>(int o) const { return OpenSMX_I128(o) < *this; }
    __host__ __device__ __forceinline__ bool operator<=(int o) const { return !(OpenSMX_I128(o) < *this); }
    __host__ __device__ __forceinline__ bool operator>=(int o) const { return !(*this < OpenSMX_I128(o)); }
};

__host__ __device__ __forceinline__ OpenSMX_U128::OpenSMX_U128(const OpenSMX_I128& v) : lo(v.lo), hi(v.hi) {}
template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
__host__ __device__ __forceinline__ OpenSMX_I128 operator*(T a, const OpenSMX_I128& b) { return OpenSMX_I128(a) * b; }
template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
__host__ __device__ __forceinline__ OpenSMX_U128 operator+(T a, const OpenSMX_U128& b) { return OpenSMX_U128(a) + b; }
template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
__host__ __device__ __forceinline__ OpenSMX_U128 operator-(T a, const OpenSMX_U128& b) { return OpenSMX_U128(a) - b; }
template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
__host__ __device__ __forceinline__ OpenSMX_U128 operator*(T a, const OpenSMX_U128& b) { return OpenSMX_U128(a) * b; }
template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
__host__ __device__ __forceinline__ OpenSMX_U128 operator|(T a, const OpenSMX_U128& b) { return OpenSMX_U128(a) | b; }

using opensmx_u128 = OpenSMX_U128;
using opensmx_i128 = OpenSMX_I128;
#else
using opensmx_u128 = unsigned __int128;
using opensmx_i128 = __int128;
#endif
