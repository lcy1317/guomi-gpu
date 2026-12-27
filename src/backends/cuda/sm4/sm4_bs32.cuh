#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Shared bitsliced SM4 round for CTR, ECB and both GCM implementations.
namespace guomi::sm4::detail {

template<int LUT>
__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
}

// Normal-basis GF(4) multiplication. The caller supplies sa = a1 ^ a0.
__device__ __forceinline__ void gf4_mul_lop3(uint32_t& r1, uint32_t& r0,
                                             uint32_t a1, uint32_t a0, uint32_t sa,
                                             uint32_t b1, uint32_t b0) {
    // t = sa & (b1 ^ b0) -> 0xF0 & (0xCC ^ 0xAA) = 0x60; r1 = (a1 & b1) ^ t -> 0x6A
    uint32_t t = lop3<0x60>(sa, b1, b0);
    r1 = lop3<0x6A>(a1, b1, t);
    r0 = lop3<0x6A>(a0, b0, t);
}

template<bool Ctr>
__device__ __forceinline__ void sm4_sbox_bs32_rk(uint32_t b[8], const uint32_t um[8]) {
    uint32_t x0 = b[0], x1 = b[1], x2 = b[2], x3 = b[3];
    uint32_t x4 = b[4], x5 = b[5], x6 = b[6], x7 = b[7];

    // The caller folds each round key into the input affine masks.
    // um layout: [um5, um4^um5, um1, um3^um1, um7^um1, um0^um7^um1, um6^um0, um2]
    uint32_t u5  = lop3<0x96>(x2, x6, um[0]);
    uint32_t u4  = lop3<0x96>(u5, x1, um[1]);
    uint32_t t35 = lop3<0x96>(x3, x5, um[2]);
    uint32_t u1  = t35 ^ x7;
    uint32_t t24 = x2 ^ x4;
    uint32_t u3  = lop3<0x96>(t24, t35, um[3]);
    uint32_t t07 = lop3<0x96>(x0, x7, um[4]);
    uint32_t u7  = lop3<0x96>(u1, t07, x1);
    uint32_t u0  = lop3<0x96>(t07, t24, um[5]);
    uint32_t t36 = x3 ^ x6;
    uint32_t u6  = lop3<0x96>(u0, t36, um[6]);
    uint32_t t13 = lop3<0x96>(x1, x3, um[7]);
    uint32_t u2  = t13 ^ x7;

    // Reuse these terms in the norm and in the output products.
    uint32_t u76 = u7 ^ u6, u54 = u5 ^ u4, u75 = u7 ^ u5, u64 = u6 ^ u4;
    uint32_t u31 = u3 ^ u1, u20 = u2 ^ u0;
    uint32_t s0 = u4 ^ u0, s1 = u5 ^ u1, s2 = u6 ^ u2, s3 = u7 ^ u3;

    // GF(2^8) tower norm d = u_hi * u_lo ^ sq_nu(u_hi ^ u_lo).
    uint32_t p1, p0, q1, q0, t1, t0;
    gf4_mul_lop3(p1, p0, u7, u6, u76, u3, u2);
    gf4_mul_lop3(q1, q0, u5, u4, u54, u1, u0);
    gf4_mul_lop3(t1, t0, u75, u64, u76 ^ u54, u31, u20);
    uint32_t ts0 = t0 ^ s0;
    uint32_t t10 = t1 ^ t0;
    uint32_t d0 = lop3<0x96>(q0, t1, ts0);
    uint32_t d1 = lop3<0x96>(q1, ts0, s1);
    uint32_t d2 = lop3<0x96>(p0, t10, s1 ^ s3);
    uint32_t d3 = lop3<0x96>(p1, ts0, s2);

    // Two LOP3s per output. Truth tables indexed by d3:d2:d1:d0
    // are 0xf650, 0xc9f0, 0x8eca and 0xea26, respectively.
    uint32_t i0 = lop3<0xE8>(lop3<0x56>(d2, d1, d0), d3, d2);
    uint32_t i1 = lop3<0xCA>(d3, lop3<0xC9>(d2, d1, d0), d2);
    uint32_t i2 = lop3<0xE8>(lop3<0x39>(d3, d2, d1), d0, d1);
    uint32_t i3 = lop3<0x78>(lop3<0x26>(d2, d1, d0), d3, d1);

    // Shared by both final GF(16) multiplies.
    uint32_t si_hi = i3 ^ i2, si_lo = i1 ^ i0, si_all = si_hi ^ si_lo;
    uint32_t i31 = i3 ^ i1, i20 = i2 ^ i0;

    // The stand-alone CTR kernel benefits from grouping each partial product before the final XORs.
    if constexpr (Ctr) {
        // Output (v7..v4) = u_lo * d_inv; (v3..v0) = u_hi * d_inv (reusing u31, u20, u75, u64!)
        uint32_t v7, v6, v5, v4, v3, v2, v1;
        {
            gf4_mul_lop3(p1, p0, i3, i2, si_hi, u3, u2);
            gf4_mul_lop3(q1, q0, i1, i0, si_lo, u1, u0);
            gf4_mul_lop3(t1, t0, i31, i20, si_all, u31, u20);
            v7 = p1 ^ t0; v6 = lop3<0x96>(p0, t1, t0);
            v5 = q1 ^ t0; v4 = lop3<0x96>(q0, t1, t0);
        }
        {
            gf4_mul_lop3(p1, p0, i3, i2, si_hi, u7, u6);
            gf4_mul_lop3(q1, q0, i1, i0, si_lo, u5, u4);
            gf4_mul_lop3(t1, t0, i31, i20, si_all, u75, u64);
            v3 = p1 ^ t0; v2 = lop3<0x96>(p0, t1, t0);
            v1 = q1 ^ t0;
        }
        // v0 is only needed in v0 ^ v1. The two copies of t0 cancel.
        uint32_t v01 = lop3<0x96>(q0, q1, t1);

        // b[2] already contains v0 ^ v1 ^ v3 ^ v5. Reuse it in
        // the six-term XOR for b[1] and b[6].
        b[0] = lop3<0x96>(v3, v4, v7);
        b[2] = lop3<0x96>(v01, v3, v5);
        uint32_t v012345 = lop3<0x96>(b[2], v2, v4);
        b[1] = v012345 ^ v7;
        b[3] = v2;
        b[4] = b[0] ^ v5;
        b[5] = lop3<0x96>(v01, v3, v7);
        b[6] = v012345 ^ v6;
        b[7] = v1;
    } else {
        // Keep both tower products in their three GF(4) components.
        // Fold the final XORs into the affine map; its constant is in L.
        uint32_t ap1, ap0, aq1, aq0, at1, at0;
        gf4_mul_lop3(ap1, ap0, i3, i2, si_hi, u3, u2);
        gf4_mul_lop3(aq1, aq0, i1, i0, si_lo, u1, u0);
        gf4_mul_lop3(at1, at0, i31, i20, si_all, u31, u20);
        gf4_mul_lop3(p1, p0, i3, i2, si_hi, u7, u6);
        gf4_mul_lop3(q1, q0, i1, i0, si_lo, u5, u4);
        gf4_mul_lop3(t1, t0, i31, i20, si_all, u75, u64);

        const uint32_t lo = lop3<0x96>(aq0, ap1, at1);
        const uint32_t hi = lop3<0x96>(lop3<0x96>(q0, q1, p1), t1, t0);
        b[0] = lop3<0x96>(lo, p1, t0);
        b[2] = lop3<0x96>(hi, aq1, at0);
        b[3] = lop3<0x96>(p0, t1, t0);
        b[4] = lop3<0x96>(b[0], aq1, at0);
        b[5] = lop3<0x96>(hi, ap1, at0);
        b[7] = q1 ^ t0;
        const uint32_t common = lop3<0x96>(b[2], b[3], aq0);
        b[1] = lop3<0x96>(common, ap1, at1);
        b[6] = common ^ ap0;
    }
}

template<bool Ctr = false>
__device__ __forceinline__ void sm4_round_bs32(
    uint32_t X0[32], const uint32_t X1[32], const uint32_t X2[32], const uint32_t X3[32],
    const uint32_t um[32])
{
    uint32_t t[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        t[i] = lop3<0x96>(X1[i], X2[i], X3[i]);
    }
    sm4_sbox_bs32_rk<Ctr>(t + 0,  um + 0);
    sm4_sbox_bs32_rk<Ctr>(t + 8,  um + 8);
    sm4_sbox_bs32_rk<Ctr>(t + 16, um + 16);
    sm4_sbox_bs32_rk<Ctr>(t + 24, um + 24);
    // L maps the affine constant 0xd3d3d3d3 to 0x4f4f4f4f.
    // The L outputs i and i+8 share three rotated input bits and the same
    // affine flip. Compute their shared XOR once (5 LOP3s per output pair).
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        constexpr uint32_t flip = 0x4Fu;
        const int i = (j & 7) + (j & 8) * 2;
        const uint32_t common = ((flip >> (i & 7)) & 1u)
            ? lop3<0x69>(t[i + 8], t[(i - 2) & 31], t[(i - 10) & 31])
            : lop3<0x96>(t[i + 8], t[(i - 2) & 31], t[(i - 10) & 31]);
        X0[i]     = common ^ lop3<0x96>(X0[i], t[i], t[(i - 18) & 31]);
        X0[i + 8] = common ^ lop3<0x96>(X0[i + 8], t[i + 6], t[(i + 16) & 31]);
    }
}

} // namespace guomi::sm4::detail
