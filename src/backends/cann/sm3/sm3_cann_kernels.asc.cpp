#include "kernel_operator.h"
#include "acl/acl.h"
#include <cstdint>

using namespace AscendC;

namespace {

// ============================================================================
// Ascend 910B2 Optimized SM3 Wide-Vector Engine v2 (48 AIV cores, 256B SIMD)
//   - Zero-copy in-place ROTL(B,9) and ROTL(F,19) -> eliminates 128 DataCopy/block!
//   - Constant-IV single-block 64B mode drops V[8] from UB -> LANES = 1536 (r = 24)!
//   - Multi-block SoA & Uniform-Msg use LANES = 1024 (r = 16) + 1-call strided MTE2 DMA!
//   - Zero-borrow 3-op XOR + ILP-interleaved shifts & Maj/Ch
// ============================================================================

static constexpr uint32_t SM3_LANES = 1024;
static constexpr uint32_t SM3_REPS  = SM3_LANES / 64;   // 16 repeats
static constexpr uint32_t SM3_U16   = SM3_LANES * 2;    // 2048 uint16_t
static constexpr uint32_t SM3_IO_M  = 128;              // 128 msgs x 64B = 8 KB

// 64B single-block kernel: power-of-2 LANES = 1024 (zero tail on 1M batch!) + Constant-IV drops V[8] -> double-buffered IO!
static constexpr uint32_t SM3_64_LANES = 1024;
static constexpr uint32_t SM3_64_REPS  = SM3_64_LANES / 64; // 16 repeats
static constexpr uint32_t SM3_64_U16   = SM3_64_LANES * 2;  // 2048 uint16_t
static constexpr uint32_t SM3_64_IO_M  = 128;               // 8 chunks of 128 = 1024

static constexpr uint32_t SM3_IV[8] = {
    0x7380166fu, 0x4914b2b9u, 0x172442d7u, 0xda8a0600u,
    0xa96f30bcu, 0x163138aau, 0xe38dee4du, 0xb0fb0e4eu
};

__aicore__ inline uint32_t rotl32_s(uint32_t x, uint32_t n) {
    return (n == 0) ? x : ((x << n) | (x >> (32u - n)));
}

__aicore__ inline uint32_t bswap32_s(uint32_t x) {
    return ((x & 0x000000FFu) << 24) |
           ((x & 0x0000FF00u) << 8)  |
           ((x & 0x00FF0000u) >> 8)  |
           ((x & 0xFF000000u) >> 24);
}

template <uint32_t L>
__aicore__ inline void vec_xor3_t(const LocalTensor<uint32_t>& dst,
                                  const LocalTensor<uint32_t>& a,
                                  const LocalTensor<uint32_t>& b,
                                  const LocalTensor<uint32_t>& t0,
                                  const LocalTensor<uint32_t>& t1) {
    constexpr int32_t N16 = (int32_t)(L * 2u);
    auto a16 = a.ReinterpretCast<uint16_t>();
    auto b16 = b.ReinterpretCast<uint16_t>();
    auto t0_16 = t0.ReinterpretCast<uint16_t>();
    auto t1_16 = t1.ReinterpretCast<uint16_t>();
    Or(t0_16, a16, b16, N16);
    And(t1_16, a16, b16, N16);
    Sub(dst.ReinterpretCast<int16_t>(), t0.ReinterpretCast<int16_t>(), t1.ReinterpretCast<int16_t>(), N16);
}

template <uint32_t L>
__aicore__ inline void vec_xor3_bcast_t(const LocalTensor<uint32_t>& dst,
                                        const LocalTensor<uint32_t>& a,
                                        const LocalTensor<uint32_t>& c256,
                                        const LocalTensor<uint32_t>& t0,
                                        const LocalTensor<uint32_t>& t1) {
    constexpr uint8_t REPS = (uint8_t)(L / 64u);
    constexpr int32_t N16 = (int32_t)(L * 2u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    auto a16 = a.ReinterpretCast<uint16_t>();
    auto c16 = c256.ReinterpretCast<uint16_t>();
    auto t0_16 = t0.ReinterpretCast<uint16_t>();
    auto t1_16 = t1.ReinterpretCast<uint16_t>();
    Or(t0_16, a16, c16, (uint64_t)128, REPS, bcast);
    And(t1_16, a16, c16, (uint64_t)128, REPS, bcast);
    Sub(dst.ReinterpretCast<int16_t>(), t0.ReinterpretCast<int16_t>(), t1.ReinterpretCast<int16_t>(), N16);
}

template <uint32_t L>
__aicore__ inline void vec_rotl32_t(const LocalTensor<uint32_t>& dst,
                                    const LocalTensor<uint32_t>& src,
                                    uint32_t k,
                                    const LocalTensor<uint32_t>& tmp) {
    ShiftLeft(tmp, src, k, L);
    ShiftRight(dst, src, 32u - k, L);
    Or(dst.ReinterpretCast<uint16_t>(), dst.ReinterpretCast<uint16_t>(), tmp.ReinterpretCast<uint16_t>(), (int32_t)(L * 2u));
}

// ZERO-COPY in-place rotate left: x = ROTL(x, k) using 1 temp (eliminates DataCopy!)
template <uint32_t L>
__aicore__ inline void vec_rotl32_inplace_t(const LocalTensor<uint32_t>& x,
                                            uint32_t k,
                                            const LocalTensor<uint32_t>& tmp) {
    ShiftLeft(tmp, x, k, L);
    ShiftRight(x, x, 32u - k, L);
    Or(x.ReinterpretCast<uint16_t>(), x.ReinterpretCast<uint16_t>(), tmp.ReinterpretCast<uint16_t>(), (int32_t)(L * 2u));
}

template <uint32_t L>
__aicore__ inline void vec_bswap32_t(const LocalTensor<uint32_t>& x,
                                     const LocalTensor<uint32_t>& s0,
                                     const LocalTensor<uint32_t>& s1,
                                     const LocalTensor<uint32_t>& s2,
                                     const LocalTensor<uint32_t>& s3,
                                     const LocalTensor<uint32_t>& c_ff00,
                                     const LocalTensor<uint32_t>& c_ff0000) {
    constexpr uint8_t REPS = (uint8_t)(L / 64u);
    constexpr int32_t N16 = (int32_t)(L * 2u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    ShiftRight(s0, x, (uint32_t)24, L);
    ShiftLeft(s1, x, (uint32_t)24, L);
    ShiftRight(s2, x, (uint32_t)8, L);
    ShiftLeft(s3, x, (uint32_t)8, L);
    Or(s0.ReinterpretCast<uint16_t>(), s0.ReinterpretCast<uint16_t>(), s1.ReinterpretCast<uint16_t>(), N16);
    And(s2.ReinterpretCast<uint16_t>(), s2.ReinterpretCast<uint16_t>(), c_ff00.ReinterpretCast<uint16_t>(), (uint64_t)128, REPS, bcast);
    And(s3.ReinterpretCast<uint16_t>(), s3.ReinterpretCast<uint16_t>(), c_ff0000.ReinterpretCast<uint16_t>(), (uint64_t)128, REPS, bcast);
    Or(s2.ReinterpretCast<uint16_t>(), s2.ReinterpretCast<uint16_t>(), s3.ReinterpretCast<uint16_t>(), N16);
    Or(x.ReinterpretCast<uint16_t>(), s0.ReinterpretCast<uint16_t>(), s2.ReinterpretCast<uint16_t>(), N16);
}

template <uint32_t L>
__aicore__ inline void sm3_expand_word_t(const LocalTensor<uint32_t>& Wslab, uint32_t k,
                                         const LocalTensor<uint32_t>& s0,
                                         const LocalTensor<uint32_t>& s1,
                                         const LocalTensor<uint32_t>& s2,
                                         const LocalTensor<uint32_t>& s3,
                                         const LocalTensor<uint32_t>& s4) {
    auto wm16 = Wslab[((k - 16u) & 15u) * L];
    auto wm13 = Wslab[((k - 13u) & 15u) * L];
    auto wm9  = Wslab[((k - 9u)  & 15u) * L];
    auto wm6  = Wslab[((k - 6u)  & 15u) * L];
    auto wm3  = Wslab[((k - 3u)  & 15u) * L];

    vec_rotl32_t<L>(s0, wm3, 15u, s1);
    vec_xor3_t<L>(s0, s0, wm16, s1, s2);
    vec_xor3_t<L>(s0, s0, wm9, s1, s2);

    vec_rotl32_t<L>(s1, s0, 15u, s2);
    vec_rotl32_t<L>(s2, s0, 23u, s3);
    vec_xor3_t<L>(s0, s0, s1, s3, s4);
    vec_xor3_t<L>(s0, s0, s2, s3, s4);

    vec_rotl32_t<L>(s1, wm13, 7u, s2);
    vec_xor3_t<L>(s0, s0, s1, s3, s4);
    vec_xor3_t<L>(wm16, s0, wm6, s3, s4);
}

template <uint32_t L>
__aicore__ inline void sm3_round_vec_t(uint32_t r,
                                       const LocalTensor<uint32_t>& A, const LocalTensor<uint32_t>& B,
                                       const LocalTensor<uint32_t>& C, const LocalTensor<uint32_t>& D,
                                       const LocalTensor<uint32_t>& E, const LocalTensor<uint32_t>& F,
                                       const LocalTensor<uint32_t>& G, const LocalTensor<uint32_t>& H,
                                       const LocalTensor<uint32_t>& Wslab,
                                       const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                       const LocalTensor<uint32_t>& s2, const LocalTensor<uint32_t>& s3,
                                       const LocalTensor<uint32_t>& s4) {
    constexpr int32_t N32 = (int32_t)L;
    constexpr int32_t N16 = (int32_t)(L * 2u);
    if (r >= 12u) {
        sm3_expand_word_t<L>(Wslab, r + 4u, s0, s1, s2, s3, s4);
    }
    auto Wr   = Wslab[(r & 15u) * L];
    auto Wrp4 = Wslab[((r + 4u) & 15u) * L];
    uint32_t Tj = (r < 16u) ? rotl32_s(0x79cc4519u, r) : rotl32_s(0x7a879d8au, r & 31u);

    // s0 = ROTL(A, 12); s1 = s0 + E + Tj; s2 = SS1 = ROTL(s1, 7); s0 = SS2 = SS1 ^ a12
    vec_rotl32_t<L>(s0, A, 12u, s1);
    Add(s1.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), E.ReinterpretCast<int32_t>(), N32);
    Adds(s1.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), (int32_t)Tj, N32);
    vec_rotl32_t<L>(s2, s1, 7u, s3);
    vec_xor3_t<L>(s0, s2, s0, s3, s4);

    // D = D + SS2 + (Wr ^ Wrp4) + FF(A,B,C)
    Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), N32);
    vec_xor3_t<L>(s1, Wr, Wrp4, s3, s4);
    Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), N32);
    if (r < 16u) {
        vec_xor3_t<L>(s1, A, B, s3, s4);
        vec_xor3_t<L>(s1, s1, C, s3, s4);
    } else {
        auto A16 = A.ReinterpretCast<uint16_t>(), B16 = B.ReinterpretCast<uint16_t>(), C16 = C.ReinterpretCast<uint16_t>();
        auto s1_16 = s1.ReinterpretCast<uint16_t>(), s3_16 = s3.ReinterpretCast<uint16_t>();
        And(s1_16, A16, B16, N16);
        Or(s3_16, A16, B16, N16);
        And(s3_16, s3_16, C16, N16);
        Or(s1_16, s1_16, s3_16, N16);
    }
    Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), N32);

    // s0 = TT2 = H + SS1 + Wr + GG(E,F,G)
    Add(s0.ReinterpretCast<int32_t>(), H.ReinterpretCast<int32_t>(), s2.ReinterpretCast<int32_t>(), N32);
    Add(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), Wr.ReinterpretCast<int32_t>(), N32);
    if (r < 16u) {
        vec_xor3_t<L>(s1, E, F, s3, s4);
        vec_xor3_t<L>(s1, s1, G, s3, s4);
    } else {
        auto E16 = E.ReinterpretCast<uint16_t>(), F16 = F.ReinterpretCast<uint16_t>(), G16 = G.ReinterpretCast<uint16_t>();
        auto s1_16 = s1.ReinterpretCast<uint16_t>(), s3_16 = s3.ReinterpretCast<uint16_t>();
        And(s1_16, E16, F16, N16);
        Not(s3_16, E16, N16);
        And(s3_16, s3_16, G16, N16);
        Or(s1_16, s1_16, s3_16, N16);
    }
    Add(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), N32);

    // H = P0(TT2) = s0 ^ ROTL(s0, 9) ^ ROTL(s0, 17)
    vec_rotl32_t<L>(s1, s0, 9u, s2);
    vec_rotl32_t<L>(s2, s0, 17u, s3);
    vec_xor3_t<L>(H, s0, s1, s3, s4);
    vec_xor3_t<L>(H, H, s2, s3, s4);

    // ZERO-COPY in-place ROTL(B, 9) and ROTL(F, 19) (interleaved for ILP!)
    ShiftLeft(s0, B, 9u, L);
    ShiftLeft(s1, F, 19u, L);
    ShiftRight(B, B, 23u, L);
    ShiftRight(F, F, 13u, L);
    Or(B.ReinterpretCast<uint16_t>(), B.ReinterpretCast<uint16_t>(), s0.ReinterpretCast<uint16_t>(), N16);
    Or(F.ReinterpretCast<uint16_t>(), F.ReinterpretCast<uint16_t>(), s1.ReinterpretCast<uint16_t>(), N16);
}

template <uint32_t L>
__aicore__ inline void sm3_run64_t(const LocalTensor<uint32_t>& Sslab,
                                   const LocalTensor<uint32_t>& Wslab,
                                   const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                   const LocalTensor<uint32_t>& s2, const LocalTensor<uint32_t>& s3,
                                   const LocalTensor<uint32_t>& s4) {
    auto A = Sslab[0 * L], B = Sslab[1 * L], C = Sslab[2 * L], D = Sslab[3 * L];
    auto E = Sslab[4 * L], F = Sslab[5 * L], G = Sslab[6 * L], H = Sslab[7 * L];
    for (uint32_t r = 0; r < 64u; r += 8u) {
        sm3_round_vec_t<L>(r + 0u, A, B, C, D, E, F, G, H, Wslab, s0, s1, s2, s3, s4);
        sm3_round_vec_t<L>(r + 1u, D, A, B, C, H, E, F, G, Wslab, s0, s1, s2, s3, s4);
        sm3_round_vec_t<L>(r + 2u, C, D, A, B, G, H, E, F, Wslab, s0, s1, s2, s3, s4);
        sm3_round_vec_t<L>(r + 3u, B, C, D, A, F, G, H, E, Wslab, s0, s1, s2, s3, s4);
        sm3_round_vec_t<L>(r + 4u, A, B, C, D, E, F, G, H, Wslab, s0, s1, s2, s3, s4);
        sm3_round_vec_t<L>(r + 5u, D, A, B, C, H, E, F, G, Wslab, s0, s1, s2, s3, s4);
        sm3_round_vec_t<L>(r + 6u, C, D, A, B, G, H, E, F, Wslab, s0, s1, s2, s3, s4);
        sm3_round_vec_t<L>(r + 7u, B, C, D, A, F, G, H, E, Wslab, s0, s1, s2, s3, s4);
    }
}

__aicore__ inline void sm3_compress_1024(const LocalTensor<uint32_t>& Vslab,
                                         const LocalTensor<uint32_t>& Sslab,
                                         const LocalTensor<uint32_t>& Wslab,
                                         const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                         const LocalTensor<uint32_t>& s2, const LocalTensor<uint32_t>& s3,
                                         const LocalTensor<uint32_t>& s4) {
    DataCopy(Sslab, Vslab, 8u * SM3_LANES);
    sm3_run64_t<SM3_LANES>(Sslab, Wslab, s0, s1, s2, s3, s4);
    for (uint32_t i = 0; i < 8u; ++i) {
        vec_xor3_t<SM3_LANES>(Vslab[i * SM3_LANES], Vslab[i * SM3_LANES], Sslab[i * SM3_LANES], s0, s1);
    }
}

__aicore__ inline void sm3_compress_scalar(uint32_t V[8], const uint32_t W_in[16]) {
    uint32_t W[68];
    for (int i = 0; i < 16; ++i) W[i] = W_in[i];
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W[j - 16] ^ W[j - 9] ^ rotl32_s(W[j - 3], 15u);
        uint32_t p1 = x ^ rotl32_s(x, 15u) ^ rotl32_s(x, 23u);
        W[j] = p1 ^ rotl32_s(W[j - 13], 7u) ^ W[j - 6];
    }
    uint32_t A = V[0], B = V[1], C = V[2], D = V[3], E = V[4], F = V[5], G = V[6], H = V[7];
    for (int j = 0; j < 64; ++j) {
        uint32_t T = (j < 16) ? rotl32_s(0x79cc4519u, (uint32_t)j) : rotl32_s(0x7a879d8au, (uint32_t)(j & 31));
        uint32_t a12 = rotl32_s(A, 12u);
        uint32_t SS1 = rotl32_s(a12 + E + T, 7u);
        uint32_t SS2 = SS1 ^ a12;
        uint32_t ff = (j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C));
        uint32_t gg = (j < 16) ? (E ^ F ^ G) : ((E & F) | ((~E) & G));
        uint32_t TT1 = ff + D + SS2 + (W[j] ^ W[j + 4]);
        uint32_t TT2 = gg + H + SS1 + W[j];
        D = C; C = rotl32_s(B, 9u); B = A; A = TT1;
        H = G; G = rotl32_s(F, 19u); F = E; E = TT2 ^ rotl32_s(TT2, 9u) ^ rotl32_s(TT2, 17u);
    }
    V[0] ^= A; V[1] ^= B; V[2] ^= C; V[3] ^= D;
    V[4] ^= E; V[5] ^= F; V[6] ^= G; V[7] ^= H;
}

__aicore__ inline void sm3_hash_one_gm(const __gm__ uint8_t* msg, uint64_t len, __gm__ uint8_t* out32) {
    uint32_t V[8];
    for (int i = 0; i < 8; ++i) V[i] = SM3_IV[i];
    uint64_t pos = 0;
    uint32_t W[16];
    while (pos + 64ULL <= len) {
        for (int i = 0; i < 16; ++i) {
            uint64_t o = pos + (uint64_t)i * 4ULL;
            W[i] = ((uint32_t)msg[o] << 24) | ((uint32_t)msg[o + 1] << 16) |
                   ((uint32_t)msg[o + 2] << 8) | (uint32_t)msg[o + 3];
        }
        sm3_compress_scalar(V, W);
        pos += 64ULL;
    }
    uint8_t tail[128];
    for (int i = 0; i < 128; ++i) tail[i] = 0;
    uint64_t rem = len - pos;
    for (uint64_t i = 0; i < rem; ++i) tail[i] = msg[pos + i];
    tail[rem] = 0x80u;
    uint64_t pad_len = (rem < 56ULL) ? 64ULL : 128ULL;
    uint64_t bit_len = len << 3;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 8ULL + (uint64_t)i] = (uint8_t)(bit_len >> (56 - i * 8));
    }
    for (uint64_t p = 0; p < pad_len; p += 64ULL) {
        for (int i = 0; i < 16; ++i) {
            uint64_t o = p + (uint64_t)i * 4ULL;
            W[i] = ((uint32_t)tail[o] << 24) | ((uint32_t)tail[o + 1] << 16) |
                   ((uint32_t)tail[o + 2] << 8) | (uint32_t)tail[o + 3];
        }
        sm3_compress_scalar(V, W);
    }
    for (int i = 0; i < 8; ++i) {
        out32[4 * i + 0] = (uint8_t)(V[i] >> 24);
        out32[4 * i + 1] = (uint8_t)(V[i] >> 16);
        out32[4 * i + 2] = (uint8_t)(V[i] >> 8);
        out32[4 * i + 3] = (uint8_t)(V[i]);
    }
}

} // namespace

// ============================================================================
// Kernel 1: Tier-1 SM3 64B-Block Batch (1536-lane r=24, Constant-IV drops V[8]!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm3_compress_64b_cann(GM_ADDR in_gm, GM_ADDR out_gm, uint64_t n_msgs) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 96(W) + 48(S) + 30(sc) + 8(io) + 0.5(de) + 4(outIdx) + 2.5(const+IV) = 189 KB < 192 KB
    TBuf<TPosition::VECCALC> wBuf, sBuf, scBuf, deBuf, outIdxBuf, cBuf;
    TQue<TPosition::VECIN, 2>  qIn;
    TQue<TPosition::VECOUT, 2> qOut;
    pipe.InitBuffer(wBuf,      16 * SM3_64_LANES * 4); // 64 KB
    pipe.InitBuffer(sBuf,       8 * SM3_64_LANES * 4); // 32 KB
    pipe.InitBuffer(scBuf,      5 * SM3_64_LANES * 4); // 20 KB
    pipe.InitBuffer(deBuf,     SM3_64_IO_M * 4);       // 512 B
    pipe.InitBuffer(outIdxBuf, SM3_64_IO_M * 8 * 4);   // 4 KB
    pipe.InitBuffer(cBuf,      10 * 256);              // 2.5 KB (ff00, ff0000, IV[0..7])
    pipe.InitBuffer(qIn,  2,   SM3_64_IO_M * 16 * 4);  // 16 KB (2x 8 KB)
    pipe.InitBuffer(qOut, 2,   SM3_64_IO_M * 8 * 4);   // 8 KB (2x 4 KB)

    auto W = wBuf.Get<uint32_t>();
    auto S = sBuf.Get<uint32_t>();
    auto sc = scBuf.Get<uint32_t>();
    auto s0 = sc[0 * SM3_64_LANES], s1 = sc[1 * SM3_64_LANES], s2 = sc[2 * SM3_64_LANES],
         s3 = sc[3 * SM3_64_LANES], s4 = sc[4 * SM3_64_LANES];
    auto idx_de  = deBuf.Get<uint32_t>();
    auto idx_out = outIdxBuf.Get<uint32_t>();
    auto consts  = cBuf.Get<uint32_t>();
    auto c_ff00   = consts[0];
    auto c_ff0000 = consts[64];

    Duplicate(c_ff00,   (uint32_t)0x0000FF00u, 64);
    Duplicate(c_ff0000, (uint32_t)0x00FF0000u, 64);
    for (uint32_t i = 0; i < 8u; ++i) Duplicate(consts[(2u + i) * 64u], SM3_IV[i], 64);
    for (uint32_t j = 0; j < SM3_64_IO_M; ++j) {
        idx_de.SetValue(j, j * 64u);
        for (uint32_t k = 0; k < 8u; ++k) {
            idx_out.SetValue(8u * j + k, k * SM3_64_LANES * 4u + j * 4u);
        }
    }
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gin, gout;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, n_msgs * 16);
    gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, n_msgs * 8);

    uint64_t full_tiles = n_msgs / SM3_64_LANES;
    for (uint64_t ti = blk; ti < full_tiles; ti += bnum) {
        uint64_t base_m = ti * SM3_64_LANES;
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(S[i * SM3_64_LANES], SM3_IV[i], SM3_64_LANES);

        // 8 chunks of 128 msgs = 1024 msgs
        for (uint32_t q = 0; q < 8u; ++q) {
            auto inT = qIn.AllocTensor<uint32_t>();
            DataCopy(inT, gin[(base_m + (uint64_t)q * SM3_64_IO_M) * 16ULL], SM3_64_IO_M * 16u);
            qIn.EnQue(inT);
            inT = qIn.DeQue<uint32_t>();
            for (uint32_t w = 0; w < 16u; ++w) {
                Gather(W[w * SM3_64_LANES + q * SM3_64_IO_M], inT, idx_de, w * 4u, SM3_64_IO_M);
            }
            qIn.FreeTensor(inT);
        }
        for (uint32_t w = 0; w < 16u; ++w) {
            vec_bswap32_t<SM3_64_LANES>(W[w * SM3_64_LANES], s0, s1, s2, s3, c_ff00, c_ff0000);
        }
        sm3_run64_t<SM3_64_LANES>(S, W, s0, s1, s2, s3, s4);
        for (uint32_t i = 0; i < 8u; ++i) {
            vec_xor3_bcast_t<SM3_64_LANES>(S[i * SM3_64_LANES], S[i * SM3_64_LANES], consts[(2u + i) * 64u], s0, s1);
            vec_bswap32_t<SM3_64_LANES>(S[i * SM3_64_LANES], s0, s1, s2, s3, c_ff00, c_ff0000);
        }
        for (uint32_t q = 0; q < 8u; ++q) {
            auto outT = qOut.AllocTensor<uint32_t>();
            Gather(outT, S, idx_out, q * SM3_64_IO_M * 4u, SM3_64_IO_M * 8u);
            qOut.EnQue(outT);
            outT = qOut.DeQue<uint32_t>();
            DataCopy(gout[(base_m + (uint64_t)q * SM3_64_IO_M) * 8ULL], outT, SM3_64_IO_M * 8u);
            qOut.FreeTensor(outT);
        }
    }

    uint64_t rem_start = full_tiles * SM3_64_LANES;
    if (blk == 0 && rem_start < n_msgs) {
        const __gm__ uint32_t* gin_raw = (const __gm__ uint32_t*)in_gm;
        __gm__ uint32_t* gout_raw = (__gm__ uint32_t*)out_gm;
        for (uint64_t m = rem_start; m < n_msgs; ++m) {
            uint32_t Vloc[8], Wloc[16];
            for (int i = 0; i < 8; ++i) Vloc[i] = SM3_IV[i];
            for (int w = 0; w < 16; ++w) Wloc[w] = bswap32_s(gin_raw[m * 16ULL + (uint64_t)w]);
            sm3_compress_scalar(Vloc, Wloc);
            for (int i = 0; i < 8; ++i) gout_raw[m * 8ULL + (uint64_t)i] = bswap32_s(Vloc[i]);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    }
}

// ============================================================================
// Kernel 2: Tier-1 SM3 Multi-Block SoA (1024-lane, ZERO DataCopy per round!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm3_multiblock_soa_cann(GM_ADDR in_gm, GM_ADDR out_gm,
                                                                uint32_t n_streams, uint32_t blocks_per_msg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 64(W) + 32(V) + 32(S) + 20(sc) + 0.5(const) = 148.5 KB < 192 KB
    TBuf<TPosition::VECCALC> wBuf, vBuf, sBuf, scBuf, cBuf;
    pipe.InitBuffer(wBuf,  16 * SM3_LANES * 4);
    pipe.InitBuffer(vBuf,   8 * SM3_LANES * 4);
    pipe.InitBuffer(sBuf,   8 * SM3_LANES * 4);
    pipe.InitBuffer(scBuf,  5 * SM3_LANES * 4);
    pipe.InitBuffer(cBuf,   2 * 256);

    auto W = wBuf.Get<uint32_t>();
    auto V = vBuf.Get<uint32_t>();
    auto S = sBuf.Get<uint32_t>();
    auto sc = scBuf.Get<uint32_t>();
    auto s0 = sc[0 * SM3_LANES], s1 = sc[1 * SM3_LANES], s2 = sc[2 * SM3_LANES],
         s3 = sc[3 * SM3_LANES], s4 = sc[4 * SM3_LANES];
    auto consts = cBuf.Get<uint32_t>();
    auto c_ff00 = consts[0], c_ff0000 = consts[64];
    Duplicate(c_ff00,   (uint32_t)0x0000FF00u, 64);
    Duplicate(c_ff0000, (uint32_t)0x00FF0000u, 64);
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gin, gout;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, (uint64_t)blocks_per_msg * 16ULL * n_streams);
    gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, 8ULL * n_streams);

    uint64_t full_tiles = n_streams / SM3_LANES;
    for (uint64_t ti = blk; ti < full_tiles; ti += bnum) {
        uint64_t base_s = ti * SM3_LANES;
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(V[i * SM3_LANES], SM3_IV[i], SM3_LANES);
        for (uint32_t b = 0; b < blocks_per_msg; ++b) {
            uint64_t blk_off = (uint64_t)b * 16ULL * n_streams + base_s;
            for (uint32_t w = 0; w < 16u; ++w) {
                DataCopy(W[w * SM3_LANES], gin[blk_off + (uint64_t)w * n_streams], SM3_LANES);
            }
            pipe_barrier(PIPE_ALL);
            for (uint32_t w = 0; w < 16u; ++w) {
                vec_bswap32_t<SM3_LANES>(W[w * SM3_LANES], s0, s1, s2, s3, c_ff00, c_ff0000);
            }
            sm3_compress_1024(V, S, W, s0, s1, s2, s3, s4);
        }
        for (uint32_t i = 0; i < 8u; ++i) {
            vec_bswap32_t<SM3_LANES>(V[i * SM3_LANES], s0, s1, s2, s3, c_ff00, c_ff0000);
        }
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < 8u; ++i) {
            DataCopy(gout[(uint64_t)i * n_streams + base_s], V[i * SM3_LANES], SM3_LANES);
        }
        pipe_barrier(PIPE_ALL);
    }

    uint64_t rem_start = full_tiles * SM3_LANES;
    if (blk == 0 && rem_start < n_streams) {
        const __gm__ uint32_t* gin_raw = (const __gm__ uint32_t*)in_gm;
        __gm__ uint32_t* gout_raw = (__gm__ uint32_t*)out_gm;
        for (uint64_t s = rem_start; s < n_streams; ++s) {
            uint32_t Vloc[8], Wloc[16];
            for (int i = 0; i < 8; ++i) Vloc[i] = SM3_IV[i];
            for (uint32_t b = 0; b < blocks_per_msg; ++b) {
                uint64_t bo = (uint64_t)b * 16ULL * n_streams + s;
                for (uint32_t w = 0; w < 16u; ++w) Wloc[w] = bswap32_s(gin_raw[bo + (uint64_t)w * n_streams]);
                sm3_compress_scalar(Vloc, Wloc);
            }
            for (uint32_t i = 0; i < 8u; ++i) gout_raw[(uint64_t)i * n_streams + s] = bswap32_s(Vloc[i]);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    }
}

// ============================================================================
// Kernel 3: Full-Message Uniform-Length SM3 Batch (Strided MTE2 DMA + 1024-lane!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm3_uniform_msg_cann(GM_ADDR msgs_gm, GM_ADDR dig_gm,
                                                             uint64_t n_msgs, uint64_t msg_len) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> wBuf, vBuf, sBuf, scBuf, deBuf, outIdxBuf, cBuf;
    TQue<TPosition::VECIN, 1>  qIn;
    TQue<TPosition::VECOUT, 1> qOut;
    pipe.InitBuffer(wBuf,      16 * SM3_LANES * 4);
    pipe.InitBuffer(vBuf,       8 * SM3_LANES * 4);
    pipe.InitBuffer(sBuf,       8 * SM3_LANES * 4);
    pipe.InitBuffer(scBuf,      5 * SM3_LANES * 4);
    pipe.InitBuffer(deBuf,     SM3_IO_M * 4);
    pipe.InitBuffer(outIdxBuf, SM3_IO_M * 8 * 4);
    pipe.InitBuffer(cBuf,       2 * 256);
    pipe.InitBuffer(qIn,  1,   SM3_IO_M * 16 * 4);
    pipe.InitBuffer(qOut, 1,   SM3_IO_M * 8 * 4);

    auto W = wBuf.Get<uint32_t>();
    auto V = vBuf.Get<uint32_t>();
    auto S = sBuf.Get<uint32_t>();
    auto sc = scBuf.Get<uint32_t>();
    auto s0 = sc[0 * SM3_LANES], s1 = sc[1 * SM3_LANES], s2 = sc[2 * SM3_LANES],
         s3 = sc[3 * SM3_LANES], s4 = sc[4 * SM3_LANES];
    auto idx_de  = deBuf.Get<uint32_t>();
    auto idx_out = outIdxBuf.Get<uint32_t>();
    auto consts  = cBuf.Get<uint32_t>();
    auto c_ff00 = consts[0], c_ff0000 = consts[64];

    Duplicate(c_ff00,   (uint32_t)0x0000FF00u, 64);
    Duplicate(c_ff0000, (uint32_t)0x00FF0000u, 64);
    for (uint32_t j = 0; j < SM3_IO_M; ++j) {
        idx_de.SetValue(j, j * 64u);
        for (uint32_t k = 0; k < 8u; ++k) {
            idx_out.SetValue(8u * j + k, k * SM3_LANES * 4u + j * 4u);
        }
    }
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gmsg, gout;
    gmsg.SetGlobalBuffer((__gm__ uint32_t*)msgs_gm, (n_msgs * msg_len + 3ULL) / 4ULL);
    gout.SetGlobalBuffer((__gm__ uint32_t*)dig_gm, n_msgs * 8ULL);

    uint64_t full_tiles = ((msg_len % 64ULL) == 0ULL && msg_len > 0ULL) ? (n_msgs / SM3_LANES) : 0ULL;
    uint64_t n_data_blks = msg_len / 64ULL;
    uint64_t bit_len = msg_len << 3;
    uint32_t bit_hi = (uint32_t)(bit_len >> 32);
    uint32_t bit_lo = (uint32_t)(bit_len & 0xFFFFFFFFULL);
    uint64_t stride_blks = (msg_len >= 64ULL) ? ((msg_len - 64ULL) / 32ULL) : 0ULL;
    bool can_strided_dma = (stride_blks <= 65535ULL);
    DataCopyParams strided_p((uint16_t)SM3_IO_M, (uint16_t)2u, (uint16_t)stride_blks, (uint16_t)0u);

    for (uint64_t ti = blk; ti < full_tiles; ti += bnum) {
        uint64_t base_m = ti * SM3_LANES;
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(V[i * SM3_LANES], SM3_IV[i], SM3_LANES);

        for (uint64_t b = 0; b < n_data_blks; ++b) {
            for (uint32_t q = 0; q < 8u; ++q) {
                auto inT = qIn.AllocTensor<uint32_t>();
                uint64_t m0 = base_m + (uint64_t)q * SM3_IO_M;
                if (can_strided_dma) {
                    // ONE single strided MTE2 DMA loads 128 x 64B blocks across 128 messages!
                    DataCopy(inT, gmsg[m0 * (n_data_blks * 16ULL) + b * 16ULL], strided_p);
                } else {
                    for (uint32_t j = 0; j < SM3_IO_M; ++j) {
                        DataCopy(inT[j * 16u], gmsg[(m0 + j) * (n_data_blks * 16ULL) + b * 16ULL], 16u);
                    }
                }
                qIn.EnQue(inT);
                inT = qIn.DeQue<uint32_t>();
                for (uint32_t w = 0; w < 16u; ++w) {
                    Gather(W[w * SM3_LANES + q * SM3_IO_M], inT, idx_de, w * 4u, SM3_IO_M);
                }
                qIn.FreeTensor(inT);
            }
            for (uint32_t w = 0; w < 16u; ++w) {
                vec_bswap32_t<SM3_LANES>(W[w * SM3_LANES], s0, s1, s2, s3, c_ff00, c_ff0000);
            }
            sm3_compress_1024(V, S, W, s0, s1, s2, s3, s4);
        }

        // Final GB/T 32905 padding block
        Duplicate(W[0 * SM3_LANES], (uint32_t)0x80000000u, SM3_LANES);
        for (uint32_t w = 1u; w < 14u; ++w) Duplicate(W[w * SM3_LANES], (uint32_t)0u, SM3_LANES);
        Duplicate(W[14u * SM3_LANES], bit_hi, SM3_LANES);
        Duplicate(W[15u * SM3_LANES], bit_lo, SM3_LANES);
        sm3_compress_1024(V, S, W, s0, s1, s2, s3, s4);

        for (uint32_t i = 0; i < 8u; ++i) {
            vec_bswap32_t<SM3_LANES>(V[i * SM3_LANES], s0, s1, s2, s3, c_ff00, c_ff0000);
        }
        for (uint32_t q = 0; q < 8u; ++q) {
            auto outT = qOut.AllocTensor<uint32_t>();
            Gather(outT, V, idx_out, q * SM3_IO_M * 4u, SM3_IO_M * 8u);
            qOut.EnQue(outT);
            outT = qOut.DeQue<uint32_t>();
            DataCopy(gout[(base_m + (uint64_t)q * SM3_IO_M) * 8ULL], outT, SM3_IO_M * 8u);
            qOut.FreeTensor(outT);
        }
    }

    uint64_t rem_start = full_tiles * SM3_LANES;
    if (blk == 0 && rem_start < n_msgs) {
        const __gm__ uint8_t* gmsg_u8 = (const __gm__ uint8_t*)msgs_gm;
        __gm__ uint8_t* gdig_u8 = (__gm__ uint8_t*)dig_gm;
        for (uint64_t m = rem_start; m < n_msgs; ++m) {
            sm3_hash_one_gm(gmsg_u8 + m * msg_len, msg_len, gdig_u8 + m * 32ULL);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    }
}

extern "C" __global__ __aicore__ void k_sm3_var_msg_cann(GM_ADDR msgs_gm, GM_ADDR offs_gm, GM_ADDR lens_gm,
                                                         GM_ADDR dig_gm, uint64_t n_msgs) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    const __gm__ uint8_t* gmsg = (const __gm__ uint8_t*)msgs_gm;
    const __gm__ uint64_t* goffs = (const __gm__ uint64_t*)offs_gm;
    const __gm__ uint64_t* glens = (const __gm__ uint64_t*)lens_gm;
    __gm__ uint8_t* gdig = (__gm__ uint8_t*)dig_gm;
    uint64_t n_pairs = (n_msgs + 1ULL) / 2ULL;
    for (uint64_t p = blk; p < n_pairs; p += bnum) {
        for (uint64_t k = 0; k < 2ULL; ++k) {
            uint64_t m = p * 2ULL + k;
            if (m >= n_msgs) break;
            uint64_t len = glens[m];
            uint64_t off = (len > 0) ? goffs[m] : 0ULL;
            sm3_hash_one_gm(gmsg + off, len, gdig + m * 32ULL);
        }
    }
    GlobalTensor<uint8_t> gdig_t;
    gdig_t.SetGlobalBuffer((__gm__ uint8_t*)dig_gm, n_msgs * 32ULL);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gdig_t);
}

extern "C" __global__ __aicore__ void k_sm3_fill_random_cann(GM_ADDR dst_gm, uint64_t n_u32, uint32_t seed) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    constexpr uint32_t CHUNK = 4096;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, CHUNK * 4);
    auto v = buf.Get<uint32_t>();
    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gdst;
    gdst.SetGlobalBuffer((__gm__ uint32_t*)dst_gm, n_u32);
    uint64_t chunks = n_u32 / CHUNK;
    uint32_t s = seed ^ ((uint32_t)blk * 2654435761u + 0x9E3779B9u);
    for (uint32_t i = 0; i < CHUNK; ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        v.SetValue(i, s);
    }
    pipe_barrier(PIPE_ALL);
    for (uint64_t c = blk; c < chunks; c += bnum) {
        Adds(v.ReinterpretCast<int32_t>(), v.ReinterpretCast<int32_t>(), (int32_t)0x9E3779B9u, (int32_t)CHUNK);
        pipe_barrier(PIPE_ALL);
        DataCopy(gdst[c * CHUNK], v, CHUNK);
        pipe_barrier(PIPE_ALL);
    }
    uint64_t rem = chunks * CHUNK;
    if (blk == 0 && rem < n_u32) {
        __gm__ uint32_t* raw = (__gm__ uint32_t*)dst_gm;
        for (uint64_t i = rem; i < n_u32; ++i) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            raw[i] = s ^ (uint32_t)i;
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gdst);
    }
}

#ifndef __CCE_KT_TEST__
namespace guomi {
namespace sm3 {
namespace cann_impl {

void launch_sm3_compress_64b(const void* d_in64, void* d_out32, uint64_t n_msgs,
                             int n_cores, aclrtStream stream) {
    uint32_t blocks = (n_msgs < (uint64_t)n_cores) ? (uint32_t)(n_msgs ? n_msgs : 1) : (uint32_t)n_cores;
    k_sm3_compress_64b_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_in64), (uint8_t*)d_out32, n_msgs);
}

void launch_sm3_multiblock_soa(const void* d_in_soa, void* d_out_soa,
                               uint32_t n_streams, uint32_t blocks_per_msg,
                               int n_cores, aclrtStream stream) {
    uint32_t blocks = (n_streams < (uint32_t)n_cores) ? (n_streams ? n_streams : 1u) : (uint32_t)n_cores;
    k_sm3_multiblock_soa_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_in_soa), (uint8_t*)d_out_soa, n_streams, blocks_per_msg);
}

void launch_sm3_uniform_msg(const void* d_msgs, void* d_digests32,
                            uint64_t n_msgs, uint64_t msg_len,
                            int n_cores, aclrtStream stream) {
    uint32_t blocks = (n_msgs < (uint64_t)n_cores) ? (uint32_t)(n_msgs ? n_msgs : 1) : (uint32_t)n_cores;
    k_sm3_uniform_msg_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_msgs), (uint8_t*)d_digests32, n_msgs, msg_len);
}

void launch_sm3_var_msg(const void* d_msgs, const void* d_offsets, const void* d_lengths,
                        void* d_digests32, uint64_t n_msgs,
                        int n_cores, aclrtStream stream) {
    uint32_t blocks = (n_msgs < (uint64_t)n_cores) ? (uint32_t)(n_msgs ? n_msgs : 1) : (uint32_t)n_cores;
    k_sm3_var_msg_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_msgs),
        (uint8_t*)const_cast<void*>(d_offsets),
        (uint8_t*)const_cast<void*>(d_lengths),
        (uint8_t*)d_digests32, n_msgs);
}

void launch_sm3_fill_random(void* d_buf, uint64_t n_u32, uint32_t seed, int n_cores, aclrtStream stream) {
    k_sm3_fill_random_cann<<<(uint32_t)n_cores, nullptr, stream>>>((uint8_t*)d_buf, n_u32, seed);
}

} // namespace cann_impl
} // namespace sm3
} // namespace guomi
#endif
