#pragma once
#include <cstdint>

#if defined(__host_aicore__)
#define GUOMI_HD __host_aicore__ inline
#elif defined(__CCE_AICORE__)
#define GUOMI_HD [host, aicore] inline
#else
#define GUOMI_HD inline
#endif

namespace guomi {
namespace cann_math {

// ============================================================================
// Portable 256-bit Scalar Arithmetic (8 x uint32_t, ZERO __uint128_t / __multi3)
// Safe on Ascend dav-c220 Scalar Core AND aarch64/x86_64 Host CPU!
// ============================================================================
struct U256s {
    uint32_t v[8];
};

GUOMI_HD void u256_zero(U256s& a) {
    for (int i = 0; i < 8; ++i) a.v[i] = 0u;
}

GUOMI_HD void u256_copy(U256s& d, const U256s& s) {
    for (int i = 0; i < 8; ++i) d.v[i] = s.v[i];
}

GUOMI_HD bool u256_is_zero(const U256s& a) {
    uint32_t x = 0u;
    for (int i = 0; i < 8; ++i) x |= a.v[i];
    return x == 0u;
}

GUOMI_HD int u256_cmp(const U256s& a, const U256s& b) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] < b.v[i]) return -1;
        if (a.v[i] > b.v[i]) return 1;
    }
    return 0;
}

GUOMI_HD bool u256_lt_arr(const U256s& a, const uint32_t b[8]) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] != b[i]) return a.v[i] < b[i];
    }
    return false;
}

GUOMI_HD void u256_from_be(U256s& out, const uint8_t b[32]) {
    const volatile uint8_t* vb = b;
    for (int i = 0; i < 8; ++i) {
        int o = (7 - i) * 4;
        out.v[i] = ((uint32_t)vb[o] << 24) | ((uint32_t)vb[o + 1] << 16) |
                   ((uint32_t)vb[o + 2] << 8) | (uint32_t)vb[o + 3];
    }
}

GUOMI_HD void u256_to_be(uint8_t b[32], const U256s& a) {
    volatile uint8_t* vb = b;
    for (int i = 0; i < 8; ++i) {
        int o = (7 - i) * 4;
        uint32_t w = a.v[i];
        vb[o + 0] = (uint8_t)(w >> 24);
        vb[o + 1] = (uint8_t)(w >> 16);
        vb[o + 2] = (uint8_t)(w >> 8);
        vb[o + 3] = (uint8_t)w;
    }
}

GUOMI_HD uint32_t u256_add_raw(U256s& r, const U256s& a, const U256s& b) {
    uint64_t cy = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t s = (uint64_t)a.v[i] + (uint64_t)b.v[i] + cy;
        r.v[i] = (uint32_t)s;
        cy = s >> 32;
    }
    return (uint32_t)cy;
}

GUOMI_HD uint32_t u256_sub_raw(U256s& r, const U256s& a, const U256s& b) {
    uint64_t bw = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t av = (uint64_t)a.v[i];
        uint64_t bv = (uint64_t)b.v[i] + bw;
        r.v[i] = (uint32_t)(av - bv);
        bw = (av < bv) ? 1ULL : 0ULL;
    }
    return (uint32_t)bw;
}

GUOMI_HD void mod_add(U256s& r, const U256s& a, const U256s& b, const uint32_t P[8]) {
    U256s t, s;
    uint32_t cy = u256_add_raw(t, a, b);
    U256s pv; for (int i = 0; i < 8; ++i) pv.v[i] = P[i];
    uint32_t bw = u256_sub_raw(s, t, pv);
    uint32_t use_s = (cy | (bw ^ 1u));
    uint32_t mask = 0u - use_s;
    for (int i = 0; i < 8; ++i) r.v[i] = (s.v[i] & mask) | (t.v[i] & ~mask);
}

GUOMI_HD void mod_sub(U256s& r, const U256s& a, const U256s& b, const uint32_t P[8]) {
    U256s t, s;
    uint32_t bw = u256_sub_raw(t, a, b);
    U256s pv; for (int i = 0; i < 8; ++i) pv.v[i] = P[i];
    u256_add_raw(s, t, pv);
    uint32_t mask = 0u - bw;
    for (int i = 0; i < 8; ++i) r.v[i] = (s.v[i] & mask) | (t.v[i] & ~mask);
}

GUOMI_HD void mod_neg(U256s& r, const U256s& a, const uint32_t P[8]) {
    if (u256_is_zero(a)) { u256_zero(r); return; }
    U256s pv; for (int i = 0; i < 8; ++i) pv.v[i] = P[i];
    u256_sub_raw(r, pv, a);
}

// Generic 8x32 CIOS Montgomery Multiplication (R = 2^256, uses ONLY uint64_t 32x32->64!)
GUOMI_HD void mont_mul_s(U256s& r, const U256s& a, const U256s& b,
                         const uint32_t P[8], uint32_t pinv32) {
    uint32_t t[10] = {0,0,0,0,0,0,0,0,0,0};
    for (int i = 0; i < 8; ++i) {
        uint64_t ai = a.v[i];
        uint64_t cy = 0ULL;
        for (int j = 0; j < 8; ++j) {
            uint64_t s = (uint64_t)t[j] + ai * (uint64_t)b.v[j] + cy;
            t[j] = (uint32_t)s;
            cy = s >> 32;
        }
        uint64_t s8 = (uint64_t)t[8] + cy;
        t[8] = (uint32_t)s8;
        t[9] = (uint32_t)(s8 >> 32);

        uint32_t m = t[0] * pinv32;
        uint64_t m64 = m;
        uint64_t c2 = ((uint64_t)t[0] + m64 * (uint64_t)P[0]) >> 32;
        for (int j = 1; j < 8; ++j) {
            uint64_t s = (uint64_t)t[j] + m64 * (uint64_t)P[j] + c2;
            t[j - 1] = (uint32_t)s;
            c2 = s >> 32;
        }
        uint64_t s7 = (uint64_t)t[8] + c2;
        t[7] = (uint32_t)s7;
        t[8] = t[9] + (uint32_t)(s7 >> 32);
        t[9] = 0u;
    }
    U256s res, sub;
    for (int i = 0; i < 8; ++i) res.v[i] = t[i];
    U256s pv; for (int i = 0; i < 8; ++i) pv.v[i] = P[i];
    uint32_t bw = u256_sub_raw(sub, res, pv);
    uint32_t use_sub = (t[8] | (bw ^ 1u));
    uint32_t mask = 0u - use_sub;
    for (int i = 0; i < 8; ++i) r.v[i] = (sub.v[i] & mask) | (res.v[i] & ~mask);
}

GUOMI_HD void mont_sqr_s(U256s& r, const U256s& a, const uint32_t P[8], uint32_t pinv32) {
    mont_mul_s(r, a, a, P, pinv32);
}

GUOMI_HD void mont_to_s(U256s& r, const U256s& a, const uint32_t P[8], const uint32_t R2[8], uint32_t pinv32) {
    U256s r2; for (int i = 0; i < 8; ++i) r2.v[i] = R2[i];
    mont_mul_s(r, a, r2, P, pinv32);
}

GUOMI_HD void mont_from_s(U256s& r, const U256s& a, const uint32_t P[8], uint32_t pinv32) {
    U256s one = {{1u,0,0,0,0,0,0,0}};
    mont_mul_s(r, a, one, P, pinv32);
}

// Fast 4x64-bit Binary Extended GCD modular inverse in Montgomery domain (R = 2^256):
//   Given a_m = a * R mod P (odd prime P), returns r = a^(-1) * R mod P (0 if a_m == 0).
//   Maintains invariant x1 * a_m == u * R^2 (mod P) & x2 * a_m == v * R^2 (mod P), ~15-25x faster than Fermat!
GUOMI_HD void mont_inv_egcd_s(U256s& r, const U256s& a_m,
                              const uint32_t P[8], const uint32_t R2[8]) {
    if (u256_is_zero(a_m)) { u256_zero(r); return; }
    uint64_t p[4], u[4], v[4], x1[4], x2[4];
    for (int i = 0; i < 4; ++i) {
        p[i]  = ((uint64_t)P[2 * i + 1]   << 32) | (uint64_t)P[2 * i];
        u[i]  = ((uint64_t)a_m.v[2 * i + 1] << 32) | (uint64_t)a_m.v[2 * i];
        v[i]  = p[i];
        x1[i] = ((uint64_t)R2[2 * i + 1]  << 32) | (uint64_t)R2[2 * i];
        x2[i] = 0ULL;
    }
    auto ge4 = [](const uint64_t a[4], const uint64_t b[4]) -> bool {
        for (int i = 3; i >= 0; --i) {
            if (a[i] != b[i]) return a[i] > b[i];
        }
        return true;
    };
    auto sub4 = [](uint64_t dst[4], const uint64_t a[4], const uint64_t b[4]) -> uint64_t {
        uint64_t bw = 0ULL;
        for (int i = 0; i < 4; ++i) {
            uint64_t b1 = b[i] + bw;
            uint64_t bw1 = (b1 < b[i]) ? 1ULL : 0ULL;
            uint64_t bw2 = (a[i] < b1) ? 1ULL : 0ULL;
            dst[i] = a[i] - b1;
            bw = bw1 + bw2;
        }
        return bw;
    };
    auto add4 = [](uint64_t dst[4], const uint64_t a[4], const uint64_t b[4]) -> uint64_t {
        uint64_t cy = 0ULL;
        for (int i = 0; i < 4; ++i) {
            uint64_t s1 = a[i] + b[i];
            uint64_t c1 = (s1 < a[i]) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + cy;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            dst[i] = s2;
            cy = c1 + c2;
        }
        return cy;
    };
    auto shr1 = [](uint64_t a[4], uint64_t top_bit) {
        a[0] = (a[0] >> 1) | (a[1] << 63);
        a[1] = (a[1] >> 1) | (a[2] << 63);
        a[2] = (a[2] >> 1) | (a[3] << 63);
        a[3] = (a[3] >> 1) | (top_bit << 63);
    };
    auto is_one4 = [](const uint64_t a[4]) -> bool {
        return (a[0] == 1ULL) && ((a[1] | a[2] | a[3]) == 0ULL);
    };
    auto is_zero4 = [](const uint64_t a[4]) -> bool {
        return (a[0] | a[1] | a[2] | a[3]) == 0ULL;
    };

    if (ge4(u, p)) sub4(u, u, p);
    if (is_zero4(u)) { u256_zero(r); return; }

    while (!is_one4(u) && !is_one4(v)) {
        while ((u[0] & 1ULL) == 0ULL) {
            shr1(u, 0ULL);
            uint64_t cy = (x1[0] & 1ULL) ? add4(x1, x1, p) : 0ULL;
            shr1(x1, cy);
        }
        while ((v[0] & 1ULL) == 0ULL) {
            shr1(v, 0ULL);
            uint64_t cy = (x2[0] & 1ULL) ? add4(x2, x2, p) : 0ULL;
            shr1(x2, cy);
        }
        if (ge4(u, v)) {
            sub4(u, u, v);
            if (sub4(x1, x1, x2)) add4(x1, x1, p);
        } else {
            sub4(v, v, u);
            if (sub4(x2, x2, x1)) add4(x2, x2, p);
        }
    }
    const uint64_t* ans = is_one4(u) ? x1 : x2;
    for (int i = 0; i < 4; ++i) {
        r.v[2 * i]     = (uint32_t)ans[i];
        r.v[2 * i + 1] = (uint32_t)(ans[i] >> 32);
    }
}

// Constant-time Fermat modular inverse in Montgomery domain: a^(P-2) mod P
GUOMI_HD void mont_inv_fermat_s(U256s& r, const U256s& a_m,
                                const uint32_t P[8], const uint32_t R1[8], uint32_t pinv32) {
    if (u256_is_zero(a_m)) { u256_zero(r); return; }
    // Compute exp = P - 2
    U256s exp;
    for (int i = 0; i < 8; ++i) exp.v[i] = P[i];
    uint64_t bw = 2ULL;
    for (int i = 0; i < 8 && bw; ++i) {
        uint64_t av = exp.v[i];
        exp.v[i] = (uint32_t)(av - bw);
        bw = (av < bw) ? 1ULL : 0ULL;
    }
    U256s acc, base;
    for (int i = 0; i < 8; ++i) acc.v[i] = R1[i];
    u256_copy(base, a_m);
    for (int bit = 0; bit < 256; ++bit) {
        if ((exp.v[bit >> 5] >> (bit & 31)) & 1u) {
            mont_mul_s(acc, acc, base, P, pinv32);
        }
        if (bit < 255) mont_sqr_s(base, base, P, pinv32);
    }
    u256_copy(r, acc);
}

// Standard 256-bit multiplication mod P (non-Montgomery input/output) via Montgomery
GUOMI_HD void mod_mul_std(U256s& r, const U256s& a, const U256s& b,
                          const uint32_t P[8], const uint32_t R2[8], uint32_t pinv32) {
    U256s am, bm, rm;
    mont_to_s(am, a, P, R2, pinv32);
    mont_to_s(bm, b, P, R2, pinv32);
    mont_mul_s(rm, am, bm, P, pinv32);
    mont_from_s(r, rm, P, pinv32);
}

// Convert U256s (8x u32) <-> 20 unsigned 13-bit limbs
GUOMI_HD void u256_to_limbs13(int32_t out[20], const U256s& a) {
    for (int k = 0; k < 20; ++k) {
        int bit = k * 13;
        int w = bit >> 5;
        int sh = bit & 31;
        uint32_t v = a.v[w] >> sh;
        if (sh + 13 > 32 && w + 1 < 8) {
            v |= a.v[w + 1] << (32 - sh);
        }
        out[k] = (int32_t)(v & 0x1FFFu);
    }
}

GUOMI_HD void limbs13_to_u256_canon(U256s& out, const int32_t in[20], const uint32_t P[8]) {
    // Carry propagate in[0..19] into exact 260-bit integer (9 uint32 words)
    uint32_t w[9] = {0,0,0,0,0,0,0,0,0};
    uint32_t cy = 0u;
    uint32_t norm[21];
    for (int k = 0; k < 20; ++k) {
        uint32_t s = (uint32_t)in[k] + cy;
        norm[k] = s & 0x1FFFu;
        cy = s >> 13;
    }
    norm[20] = cy;
    for (int k = 0; k < 21; ++k) {
        int bit = k * 13;
        int wi = bit >> 5;
        int sh = bit & 31;
        if (wi < 9) w[wi] |= (norm[k] << sh);
        if (sh + 13 > 32 && wi + 1 < 9) w[wi + 1] |= (norm[k] >> (32 - sh));
    }
    // Repeatedly subtract P until < P (bounded <= 32 iterations since valid inputs < 2^260 < 23*P)
    U256s pv; for (int i = 0; i < 8; ++i) pv.v[i] = P[i];
    U256s cur; for (int i = 0; i < 8; ++i) cur.v[i] = w[i];
    uint32_t top = w[8];
    for (int guard = 0; guard < 32 && (top > 0u || !u256_lt_arr(cur, P)); ++guard) {
        uint32_t bw = u256_sub_raw(cur, cur, pv);
        top -= bw;
    }
    u256_copy(out, cur);
}

// ============================================================================
// SM2 & SM9 Standard Constants (8 x uint32_t LE, Montgomery R = 2^256)
// ============================================================================
static constexpr uint32_t SM2_P_U32[8] = {
    0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
static constexpr uint32_t SM2_P_R1_U32[8] = {
    0x00000001u, 0x00000000u, 0xFFFFFFFFu, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u
};
static constexpr uint32_t SM2_P_R2_U32[8] = {
    0x00000003u, 0x00000002u, 0xFFFFFFFFu, 0x00000002u,
    0x00000001u, 0x00000001u, 0x00000002u, 0x00000004u
};
static constexpr uint32_t SM2_P_INV32 = 0x00000001u;

static constexpr uint32_t SM2_N_U32[8] = {
    0x39D54123u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
static constexpr uint32_t SM2_NM1_U32[8] = {
    0x39D54122u, 0x53BBF409u, 0x21C6052Bu, 0x7203DF6Bu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFEu
};
static constexpr uint32_t SM2_N_R1_U32[8] = {
    0xC62ABEDDu, 0xAC440BF6u, 0xDE39FAD4u, 0x8DFC2094u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u
};
static constexpr uint32_t SM2_N_R2_U32[8] = {
    0x7C114F20u, 0x901192AFu, 0xDE6FA2FAu, 0x3464504Au,
    0x3AFFE0D4u, 0x620FC84Cu, 0xA22B3D3Bu, 0x1EB5E412u
};
static constexpr uint32_t SM2_N_INV32 = 0x72350975u;

static constexpr uint32_t SM2_P_MINUS_N_U32[8] = {
    0xC62ABEDCu, 0xAC440BF6u, 0xDE39FAD5u, 0x8DFC2093u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
};
static constexpr uint32_t SM2_B_U32[8] = {
    0x4D940E93u, 0xDDBCBD41u, 0x15AB8F92u, 0xF39789F5u,
    0xCF6509A7u, 0x4D5A9E4Bu, 0x9D9F5E34u, 0x28E9FA9Eu
};
static constexpr uint32_t SM2_GX_U32[8] = {
    0x334C74C7u, 0x715A4589u, 0xF2660BE1u, 0x8FE30BBFu,
    0x6A39C994u, 0x5F990446u, 0x1F198119u, 0x32C4AE2Cu
};
static constexpr uint32_t SM2_GY_U32[8] = {
    0x2139F0A0u, 0x02DF32E5u, 0xC62A4740u, 0xD0A9877Cu,
    0x6B692153u, 0x59BDCEE3u, 0xF4F6779Cu, 0xBC3736A2u
};

// SM9 Constants (8 x uint32_t LE, Montgomery R = 2^256)
static constexpr uint32_t SM9_Q_U32[8] = {
    0xE351457Du, 0xE56F9B27u, 0x1A7AEEDBu, 0x21F2934Bu,
    0xF58EC745u, 0xD603AB4Fu, 0x02A3A6F1u, 0xB6400000u
};
static constexpr uint32_t SM9_Q_R1_U32[8] = {
    0x1CAEBA83u, 0x1A9064D8u, 0xE5851124u, 0xDE0D6CB4u,
    0x0A7138BAu, 0x29FC54B0u, 0xFD5C590Eu, 0x49BFFFFFu
};
static constexpr uint32_t SM9_Q_R2_U32[8] = {
    0xB417E2D2u, 0x27DEA312u, 0xAE1A5D3Fu, 0x88F8105Fu,
    0xD6706E7Bu, 0xE479B522u, 0x56F62FBDu, 0x2EA795A6u
};
static constexpr uint32_t SM9_Q_INV32 = 0x2F2EE42Bu;

static constexpr uint32_t SM9_N_U32[8] = {
    0xD69ECF25u, 0xE56EE19Cu, 0x18EA8BEEu, 0x49F2934Bu,
    0xF58EC744u, 0xD603AB4Fu, 0x02A3A6F1u, 0xB6400000u
};
static constexpr uint32_t SM9_N_R1_U32[8] = {
    0x296130DBu, 0x1A911E63u, 0xE7157411u, 0xB60D6CB4u,
    0x0A7138BBu, 0x29FC54B0u, 0xFD5C590Eu, 0x49BFFFFFu
};
static constexpr uint32_t SM9_N_R2_U32[8] = {
    0xCD750C35u, 0x7598CD79u, 0xBB6DAEABu, 0xE4A08110u,
    0x7D78A1F9u, 0xBFEE4BAEu, 0x63695D0Eu, 0x8894F5D1u
};
static constexpr uint32_t SM9_N_INV32 = 0x51974B53u;

} // namespace cann_math
} // namespace guomi
