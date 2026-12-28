#include "kernel_operator.h"
#include "acl/acl.h"
#include "backends/cann/sm3/sm3_cann_internal.h"
#include <cstdint>

using namespace AscendC;

namespace {

// ============================================================================
// Ascend 910B2 Ultra-Wide L2-W SM3 Engine v3.2 (48 AIV cores, r=48 = 3072L)
//   - Zero-stall overlapped round r+1 prefetch (wB/wC during GG+P0, wA during ROTL!)
//   - 6-op u16+u32 bswap32 (36% faster, zero mask buffers, only 2 temps!)
//   - 1-instruction 2D strided MTE3 + ping-pong wC/s2 transpose for 64B & Full-Msg!
//   - Compile-time L=3072 template fast path for sm3_run64_l2_t!
//   - Precomputed scalar constant-W final padding block for uniform-msg SM3!
// ============================================================================

static constexpr uint32_t SM3_MAX_L = 3072u; // r = 48 repeats (12 KB/vec)
static constexpr uint32_t SM3_IO_M  = 192u;  // 192 msgs x 16 u32 = 3072 u32 (12 KB, r = 48!)
static constexpr uint32_t SM3_OUT_M = 128u;  // 128 msgs x  8 u32 = 1024 u32 ( 4 KB, r = 16!)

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

__aicore__ inline void xor_2tmp_n(const LocalTensor<uint32_t>& dst,
                                  const LocalTensor<uint32_t>& a,
                                  const LocalTensor<uint32_t>& b,
                                  const LocalTensor<uint32_t>& t0,
                                  const LocalTensor<uint32_t>& t1,
                                  int32_t n16) {
    auto a16 = a.ReinterpretCast<uint16_t>(), b16 = b.ReinterpretCast<uint16_t>();
    Or(t0.ReinterpretCast<uint16_t>(), a16, b16, n16);
    And(t1.ReinterpretCast<uint16_t>(), a16, b16, n16);
    Sub(dst.ReinterpretCast<int16_t>(), t0.ReinterpretCast<int16_t>(), t1.ReinterpretCast<int16_t>(), n16);
}

// 1-temp out-of-place XOR (requires dst != a && dst != b): frees wB for prefetch!
__aicore__ inline void xor_1tmp_out_n(const LocalTensor<uint32_t>& dst,
                                      const LocalTensor<uint32_t>& a,
                                      const LocalTensor<uint32_t>& b,
                                      const LocalTensor<uint32_t>& t0,
                                      int32_t n16) {
    auto a16 = a.ReinterpretCast<uint16_t>(), b16 = b.ReinterpretCast<uint16_t>();
    Or(dst.ReinterpretCast<uint16_t>(), a16, b16, n16);
    And(t0.ReinterpretCast<uint16_t>(), a16, b16, n16);
    Sub(dst.ReinterpretCast<int16_t>(), dst.ReinterpretCast<int16_t>(), t0.ReinterpretCast<int16_t>(), n16);
}

__aicore__ inline void xor_1tmp_inplace_n(const LocalTensor<uint32_t>& dst,
                                          const LocalTensor<uint32_t>& b,
                                          const LocalTensor<uint32_t>& t0,
                                          int32_t n16) {
    auto d16 = dst.ReinterpretCast<uint16_t>(), b16 = b.ReinterpretCast<uint16_t>();
    And(t0.ReinterpretCast<uint16_t>(), d16, b16, n16);
    Or(d16, d16, b16, n16);
    Sub(dst.ReinterpretCast<int16_t>(), dst.ReinterpretCast<int16_t>(), t0.ReinterpretCast<int16_t>(), n16);
}

__aicore__ inline void xor_bcast_inplace_n(const LocalTensor<uint32_t>& dst,
                                           const LocalTensor<uint32_t>& c256,
                                           const LocalTensor<uint32_t>& t0,
                                           uint32_t L) {
    uint8_t reps = (uint8_t)(L / 64u);
    int32_t n16  = (int32_t)(L * 2u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    auto d16 = dst.ReinterpretCast<uint16_t>(), c16 = c256.ReinterpretCast<uint16_t>();
    And(t0.ReinterpretCast<uint16_t>(), d16, c16, (uint64_t)128, reps, bcast);
    Or(d16, d16, c16, (uint64_t)128, reps, bcast);
    Sub(dst.ReinterpretCast<int16_t>(), dst.ReinterpretCast<int16_t>(), t0.ReinterpretCast<int16_t>(), n16);
}

__aicore__ inline void rotl32_n(const LocalTensor<uint32_t>& dst,
                                const LocalTensor<uint32_t>& src,
                                uint32_t k,
                                const LocalTensor<uint32_t>& tmp,
                                uint32_t L) {
    ShiftLeft(tmp, src, k, L);
    ShiftRight(dst, src, 32u - k, L);
    Or(dst.ReinterpretCast<uint16_t>(), dst.ReinterpretCast<uint16_t>(), tmp.ReinterpretCast<uint16_t>(), (int32_t)(L * 2u));
}

// 6-op u16+u32 byte swap (36% faster than 9-op masked bswap, zero mask buffers, only 2 temps!)
__aicore__ inline void bswap32_fast_inplace(const LocalTensor<uint32_t>& x,
                                            const LocalTensor<uint32_t>& t0,
                                            const LocalTensor<uint32_t>& t1,
                                            uint32_t n_u32) {
    int32_t n16 = (int32_t)(n_u32 * 2u);
    auto x16   = x.ReinterpretCast<uint16_t>();
    auto t0_16 = t0.ReinterpretCast<uint16_t>();
    auto t1_16 = t1.ReinterpretCast<uint16_t>();
    ShiftLeft(t0_16, x16, (uint16_t)8, n16);
    ShiftRight(t1_16, x16, (uint16_t)8, n16);
    Or(t0_16, t0_16, t1_16, n16);
    ShiftLeft(t1, t0, (uint32_t)16, n_u32);
    ShiftRight(x, t0, (uint32_t)16, n_u32);
    Or(x16, x16, t1_16, n16);
}

// Out-of-place 6-op bswap32: reads src ONLY in first 2 ops, freeing src immediately for MTE2!
__aicore__ inline void bswap32_fast_out(const LocalTensor<uint32_t>& dst,
                                        const LocalTensor<uint32_t>& src,
                                        const LocalTensor<uint32_t>& t0,
                                        const LocalTensor<uint32_t>& t1,
                                        uint32_t n_u32,
                                        bool signal_v_mte2, event_t v_mte2_ev) {
    int32_t n16 = (int32_t)(n_u32 * 2u);
    auto s16   = src.ReinterpretCast<uint16_t>();
    auto d16   = dst.ReinterpretCast<uint16_t>();
    auto t0_16 = t0.ReinterpretCast<uint16_t>();
    auto t1_16 = t1.ReinterpretCast<uint16_t>();
    ShiftLeft(t0_16, s16, (uint16_t)8, n16);
    ShiftRight(t1_16, s16, (uint16_t)8, n16);
    if (signal_v_mte2) SetFlag<HardEvent::V_MTE2>(v_mte2_ev);
    Or(t0_16, t0_16, t1_16, n16);
    ShiftLeft(t1, t0, (uint32_t)16, n_u32);
    ShiftRight(dst, t0, (uint32_t)16, n_u32);
    Or(d16, d16, t1_16, n16);
}

// Zero-stall overlapped SM3 round using L2-backed W[0..15] ring:
//   - Round r enters with its prefetched inputs ALREADY in flight via EVENT_ID0 (+ ID1 for r>=12)
//   - Round r+1's wB/wC prefetch starts immediately after Add(s0,s0,wC) (overlapped with GG+P0+ROTL!)
//   - Round r+1's wA prefetch starts immediately after P0(TT2) (overlapped with ROTL(B,9)+ROTL(F,19)!)
__aicore__ inline void sm3_round_l2_ovl(uint32_t r,
                                        const LocalTensor<uint32_t>& A, const LocalTensor<uint32_t>& B,
                                        const LocalTensor<uint32_t>& C, const LocalTensor<uint32_t>& D,
                                        const LocalTensor<uint32_t>& E, const LocalTensor<uint32_t>& F,
                                        const LocalTensor<uint32_t>& G, const LocalTensor<uint32_t>& H,
                                        const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                        const LocalTensor<uint32_t>& s2,
                                        const LocalTensor<uint32_t>& wA, const LocalTensor<uint32_t>& wB,
                                        const LocalTensor<uint32_t>& wC, const LocalTensor<uint32_t>& wD,
                                        GlobalTensor<uint32_t>& gW, uint32_t stride_l, uint32_t L) {
    int32_t N32 = (int32_t)L;
    int32_t N16 = (int32_t)(L * 2u);
    if (r >= 12u) {
        uint32_t k = r + 4u;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); // wA = W[k-3] ready!
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); // wB = W[k-16], wC = W[k-9] ready!

        rotl32_n(s0, wA, 15u, s1, L);
        xor_1tmp_inplace_n(s0, wB, s1, N16);
        xor_1tmp_inplace_n(s0, wC, s1, N16);

        // Prefetch wm13, wm6, and Wr while computing P1(s0)!
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        DataCopy(wA, gW[(uint64_t)((k - 13u) & 15u) * stride_l], L);
        DataCopy(wB, gW[(uint64_t)((k - 6u)  & 15u) * stride_l], L);
        DataCopy(wC, gW[(uint64_t)(r & 15u) * stride_l], L);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

        rotl32_n(s1, s0, 15u, s2, L);
        rotl32_n(wD, s0, 23u, s2, L);
        xor_1tmp_inplace_n(s0, s1, s2, N16);
        xor_1tmp_inplace_n(s0, wD, s2, N16);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        rotl32_n(s1, wA, 7u, s2, L);
        xor_1tmp_inplace_n(s0, s1, s2, N16);
        xor_2tmp_n(wD, s0, wB, s1, s2, N16); // wD = W[r+4]!

        // Async store W[r+4] to L2 ring concurrently with compression body!
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        DataCopy(gW[(uint64_t)(k & 15u) * stride_l], wD, L);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    } else {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); // wC = W[r], wD = W[r+4] ready!
    }

    uint32_t Tj = (r < 16u) ? rotl32_s(0x79cc4519u, r) : rotl32_s(0x7a879d8au, r & 31u);

    rotl32_n(s0, A, 12u, s1, L);
    Add(s1.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), E.ReinterpretCast<int32_t>(), N32);
    Adds(s1.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), (int32_t)Tj, N32);
    rotl32_n(s2, s1, 7u, wA, L);
    xor_2tmp_n(s0, s2, s0, wA, wB, N16);

    Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), N32);
    xor_2tmp_n(s1, wC, wD, wA, wB, N16);
    Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), N32);
    if (r < 16u) {
        xor_2tmp_n(s1, A, B, wA, wB, N16);
        xor_1tmp_inplace_n(s1, C, wA, N16);
    } else {
        auto A16 = A.ReinterpretCast<uint16_t>(), B16 = B.ReinterpretCast<uint16_t>(), C16 = C.ReinterpretCast<uint16_t>();
        auto s1_16 = s1.ReinterpretCast<uint16_t>(), wA_16 = wA.ReinterpretCast<uint16_t>();
        And(s1_16, A16, B16, N16);
        Or(wA_16, A16, B16, N16);
        And(wA_16, wA_16, C16, N16);
        Or(s1_16, s1_16, wA_16, N16);
    }
    Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), N32);

    Add(s0.ReinterpretCast<int32_t>(), H.ReinterpretCast<int32_t>(), s2.ReinterpretCast<int32_t>(), N32);
    Add(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), wC.ReinterpretCast<int32_t>(), N32);

    // wB and wC are now 100% DEAD! Launch round r+1's prefetch concurrently with GG + P0 + ROTL!
    if (r < 11u) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(wC, gW[(uint64_t)((r + 1u) & 15u) * stride_l], L);
        DataCopy(wD, gW[(uint64_t)((r + 5u) & 15u) * stride_l], L);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else if (r < 63u) {
        uint32_t kn = r + 5u;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(wB, gW[(uint64_t)((kn - 16u) & 15u) * stride_l], L);
        DataCopy(wC, gW[(uint64_t)((kn - 9u)  & 15u) * stride_l], L);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    // GG + P0 use ONLY wA (never touch wB, wC, wD!)
    if (r < 16u) {
        xor_1tmp_out_n(s1, E, F, wA, N16);
        xor_1tmp_inplace_n(s1, G, wA, N16);
    } else {
        auto E16 = E.ReinterpretCast<uint16_t>(), F16 = F.ReinterpretCast<uint16_t>(), G16 = G.ReinterpretCast<uint16_t>();
        auto s1_16 = s1.ReinterpretCast<uint16_t>(), wA_16 = wA.ReinterpretCast<uint16_t>();
        And(s1_16, E16, F16, N16);
        Not(wA_16, E16, N16);
        And(wA_16, wA_16, G16, N16);
        Or(s1_16, s1_16, wA_16, N16);
    }
    Add(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), N32);

    rotl32_n(s1, s0, 9u, wA, L);
    rotl32_n(s2, s0, 17u, wA, L);
    xor_1tmp_out_n(H, s0, s1, wA, N16);
    xor_1tmp_inplace_n(H, s2, wA, N16);

    // wA is now 100% DEAD! Prefetch round r+1's W[kn-3] concurrently with ROTL(B,9) + ROTL(F,19)!
    if (r >= 11u && r < 63u) {
        uint32_t kn = r + 5u;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        DataCopy(wA, gW[(uint64_t)((kn - 3u) & 15u) * stride_l], L);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    ShiftLeft(s0, B, 9u, L);
    ShiftLeft(s1, F, 19u, L);
    ShiftRight(B, B, 23u, L);
    ShiftRight(F, F, 13u, L);
    Or(B.ReinterpretCast<uint16_t>(), B.ReinterpretCast<uint16_t>(), s0.ReinterpretCast<uint16_t>(), N16);
    Or(F.ReinterpretCast<uint16_t>(), F.ReinterpretCast<uint16_t>(), s1.ReinterpretCast<uint16_t>(), N16);

    if (r >= 12u) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
}

template <uint32_t L_CONST>
__aicore__ inline void sm3_run64_l2_t(const LocalTensor<uint32_t>& S,
                                      const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                      const LocalTensor<uint32_t>& s2,
                                      const LocalTensor<uint32_t>& wA, const LocalTensor<uint32_t>& wB,
                                      const LocalTensor<uint32_t>& wC, const LocalTensor<uint32_t>& wD,
                                      GlobalTensor<uint32_t>& gW, uint32_t stride_l) {
    auto A = S[0 * SM3_MAX_L], B = S[1 * SM3_MAX_L], C = S[2 * SM3_MAX_L], D = S[3 * SM3_MAX_L];
    auto E = S[4 * SM3_MAX_L], F = S[5 * SM3_MAX_L], G = S[6 * SM3_MAX_L], H = S[7 * SM3_MAX_L];
    DataCopy(wC, gW[0], L_CONST);
    DataCopy(wD, gW[(uint64_t)4u * stride_l], L_CONST);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t r = 0; r < 64u; r += 8u) {
        sm3_round_l2_ovl(r + 0u, A, B, C, D, E, F, G, H, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L_CONST);
        sm3_round_l2_ovl(r + 1u, D, A, B, C, H, E, F, G, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L_CONST);
        sm3_round_l2_ovl(r + 2u, C, D, A, B, G, H, E, F, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L_CONST);
        sm3_round_l2_ovl(r + 3u, B, C, D, A, F, G, H, E, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L_CONST);
        sm3_round_l2_ovl(r + 4u, A, B, C, D, E, F, G, H, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L_CONST);
        sm3_round_l2_ovl(r + 5u, D, A, B, C, H, E, F, G, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L_CONST);
        sm3_round_l2_ovl(r + 6u, C, D, A, B, G, H, E, F, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L_CONST);
        sm3_round_l2_ovl(r + 7u, B, C, D, A, F, G, H, E, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L_CONST);
    }
}

__aicore__ inline void sm3_run64_l2_n(const LocalTensor<uint32_t>& S,
                                      const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                      const LocalTensor<uint32_t>& s2,
                                      const LocalTensor<uint32_t>& wA, const LocalTensor<uint32_t>& wB,
                                      const LocalTensor<uint32_t>& wC, const LocalTensor<uint32_t>& wD,
                                      GlobalTensor<uint32_t>& gW, uint32_t stride_l, uint32_t L) {
    if (L == SM3_MAX_L) {
        sm3_run64_l2_t<SM3_MAX_L>(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l);
        return;
    }
    auto A = S[0 * SM3_MAX_L], B = S[1 * SM3_MAX_L], C = S[2 * SM3_MAX_L], D = S[3 * SM3_MAX_L];
    auto E = S[4 * SM3_MAX_L], F = S[5 * SM3_MAX_L], G = S[6 * SM3_MAX_L], H = S[7 * SM3_MAX_L];
    DataCopy(wC, gW[0], L);
    DataCopy(wD, gW[(uint64_t)4u * stride_l], L);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t r = 0; r < 64u; r += 8u) {
        sm3_round_l2_ovl(r + 0u, A, B, C, D, E, F, G, H, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L);
        sm3_round_l2_ovl(r + 1u, D, A, B, C, H, E, F, G, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L);
        sm3_round_l2_ovl(r + 2u, C, D, A, B, G, H, E, F, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L);
        sm3_round_l2_ovl(r + 3u, B, C, D, A, F, G, H, E, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L);
        sm3_round_l2_ovl(r + 4u, A, B, C, D, E, F, G, H, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L);
        sm3_round_l2_ovl(r + 5u, D, A, B, C, H, E, F, G, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L);
        sm3_round_l2_ovl(r + 6u, C, D, A, B, G, H, E, F, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L);
        sm3_round_l2_ovl(r + 7u, B, C, D, A, F, G, H, E, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, L);
    }
}

// Constant-W SM3 round for uniform-length final padding block (ZERO expansion, ZERO L2 W traffic!)
__aicore__ inline void sm3_round_constW_n(uint32_t r, uint32_t Wr_val, uint32_t Wp_val,
                                          const LocalTensor<uint32_t>& A, const LocalTensor<uint32_t>& B,
                                          const LocalTensor<uint32_t>& C, const LocalTensor<uint32_t>& D,
                                          const LocalTensor<uint32_t>& E, const LocalTensor<uint32_t>& F,
                                          const LocalTensor<uint32_t>& G, const LocalTensor<uint32_t>& H,
                                          const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                          const LocalTensor<uint32_t>& s2,
                                          const LocalTensor<uint32_t>& wA, const LocalTensor<uint32_t>& wB,
                                          uint32_t L) {
    int32_t N32 = (int32_t)L;
    int32_t N16 = (int32_t)(L * 2u);
    uint32_t Tj = (r < 16u) ? rotl32_s(0x79cc4519u, r) : rotl32_s(0x7a879d8au, r & 31u);

    rotl32_n(s0, A, 12u, s1, L);
    Add(s1.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), E.ReinterpretCast<int32_t>(), N32);
    Adds(s1.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), (int32_t)Tj, N32);
    rotl32_n(s2, s1, 7u, wA, L);
    xor_2tmp_n(s0, s2, s0, wA, wB, N16);

    Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), N32);
    if (Wp_val != 0u) Adds(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), (int32_t)Wp_val, N32);
    if (r < 16u) {
        xor_2tmp_n(s1, A, B, wA, wB, N16);
        xor_1tmp_inplace_n(s1, C, wA, N16);
    } else {
        auto A16 = A.ReinterpretCast<uint16_t>(), B16 = B.ReinterpretCast<uint16_t>(), C16 = C.ReinterpretCast<uint16_t>();
        auto s1_16 = s1.ReinterpretCast<uint16_t>(), wA_16 = wA.ReinterpretCast<uint16_t>();
        And(s1_16, A16, B16, N16);
        Or(wA_16, A16, B16, N16);
        And(wA_16, wA_16, C16, N16);
        Or(s1_16, s1_16, wA_16, N16);
    }
    Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), N32);

    Add(s0.ReinterpretCast<int32_t>(), H.ReinterpretCast<int32_t>(), s2.ReinterpretCast<int32_t>(), N32);
    if (Wr_val != 0u) Adds(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), (int32_t)Wr_val, N32);
    if (r < 16u) {
        xor_2tmp_n(s1, E, F, wA, wB, N16);
        xor_1tmp_inplace_n(s1, G, wA, N16);
    } else {
        auto E16 = E.ReinterpretCast<uint16_t>(), F16 = F.ReinterpretCast<uint16_t>(), G16 = G.ReinterpretCast<uint16_t>();
        auto s1_16 = s1.ReinterpretCast<uint16_t>(), wA_16 = wA.ReinterpretCast<uint16_t>();
        And(s1_16, E16, F16, N16);
        Not(wA_16, E16, N16);
        And(wA_16, wA_16, G16, N16);
        Or(s1_16, s1_16, wA_16, N16);
    }
    Add(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), s1.ReinterpretCast<int32_t>(), N32);

    rotl32_n(s1, s0, 9u, wA, L);
    rotl32_n(s2, s0, 17u, wB, L);
    xor_2tmp_n(H, s0, s1, wA, wB, N16);
    xor_1tmp_inplace_n(H, s2, wA, N16);

    ShiftLeft(s0, B, 9u, L);
    ShiftLeft(s1, F, 19u, L);
    ShiftRight(B, B, 23u, L);
    ShiftRight(F, F, 13u, L);
    Or(B.ReinterpretCast<uint16_t>(), B.ReinterpretCast<uint16_t>(), s0.ReinterpretCast<uint16_t>(), N16);
    Or(F.ReinterpretCast<uint16_t>(), F.ReinterpretCast<uint16_t>(), s1.ReinterpretCast<uint16_t>(), N16);
}

__aicore__ inline void sm3_run64_constW_n(const LocalTensor<uint32_t>& S,
                                          const uint32_t W_pad[68], const uint32_t Wp_pad[64],
                                          const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                          const LocalTensor<uint32_t>& s2,
                                          const LocalTensor<uint32_t>& wA, const LocalTensor<uint32_t>& wB,
                                          uint32_t L) {
    auto A = S[0 * SM3_MAX_L], B = S[1 * SM3_MAX_L], C = S[2 * SM3_MAX_L], D = S[3 * SM3_MAX_L];
    auto E = S[4 * SM3_MAX_L], F = S[5 * SM3_MAX_L], G = S[6 * SM3_MAX_L], H = S[7 * SM3_MAX_L];
    for (uint32_t r = 0; r < 64u; r += 8u) {
        sm3_round_constW_n(r + 0u, W_pad[r+0], Wp_pad[r+0], A, B, C, D, E, F, G, H, s0, s1, s2, wA, wB, L);
        sm3_round_constW_n(r + 1u, W_pad[r+1], Wp_pad[r+1], D, A, B, C, H, E, F, G, s0, s1, s2, wA, wB, L);
        sm3_round_constW_n(r + 2u, W_pad[r+2], Wp_pad[r+2], C, D, A, B, G, H, E, F, s0, s1, s2, wA, wB, L);
        sm3_round_constW_n(r + 3u, W_pad[r+3], Wp_pad[r+3], B, C, D, A, F, G, H, E, s0, s1, s2, wA, wB, L);
        sm3_round_constW_n(r + 4u, W_pad[r+4], Wp_pad[r+4], A, B, C, D, E, F, G, H, s0, s1, s2, wA, wB, L);
        sm3_round_constW_n(r + 5u, W_pad[r+5], Wp_pad[r+5], D, A, B, C, H, E, F, G, s0, s1, s2, wA, wB, L);
        sm3_round_constW_n(r + 6u, W_pad[r+6], Wp_pad[r+6], C, D, A, B, G, H, E, F, s0, s1, s2, wA, wB, L);
        sm3_round_constW_n(r + 7u, W_pad[r+7], Wp_pad[r+7], B, C, D, A, F, G, H, E, s0, s1, s2, wA, wB, L);
    }
}

// Overlapped Davies-Meyer V ^= S (double-buffered MTE2(gV -> wA/wB) || V(XOR) || MTE3(S -> gV)!)
__aicore__ inline void sm3_dm_xor_l2_n(const LocalTensor<uint32_t>& S,
                                       GlobalTensor<uint32_t>& gV, uint32_t stride_l,
                                       const LocalTensor<uint32_t>& wA, const LocalTensor<uint32_t>& wB,
                                       const LocalTensor<uint32_t>& s0,
                                       uint32_t L, bool save_back_to_gv) {
    int32_t N16 = (int32_t)(L * 2u);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(wA, gV[0], L);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t p = i & 1u, pn = p ^ 1u;
        if (i + 1u < 8u) {
            if (i >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
            DataCopy(pn ? wB : wA, gV[(uint64_t)(i + 1u) * stride_l], L);
            SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
        xor_1tmp_inplace_n(S[i * SM3_MAX_L], p ? wB : wA, s0, N16);
        if (i + 2u < 8u) SetFlag<HardEvent::V_MTE2>(p ? EVENT_ID1 : EVENT_ID0);
        if (save_back_to_gv) {
            SetFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
            DataCopy(gV[(uint64_t)i * stride_l], S[i * SM3_MAX_L], L);
        }
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void sm3_partition_64(uint64_t n_items, uint64_t blk, uint64_t bnum,
                                        uint64_t& core_start, uint64_t& core_end, uint64_t& tail_start) {
    uint64_t total_g = n_items / 64ULL;
    tail_start = total_g * 64ULL;
    uint64_t base_g = total_g / bnum;
    uint64_t rem_g  = total_g % bnum;
    uint64_t g0 = blk * base_g + (blk < rem_g ? blk : rem_g);
    uint64_t gn = base_g + (blk < rem_g ? 1ULL : 0ULL);
    core_start = g0 * 64ULL;
    core_end   = (g0 + gn) * 64ULL;
}

__aicore__ inline void sm3_build_idx_de_192(const LocalTensor<uint32_t>& idx_de) {
    auto id_i = idx_de.ReinterpretCast<int32_t>();
    for (uint32_t m = 0; m < 64u; ++m) idx_de.SetValue(m, m * 64u);
    pipe_barrier(PIPE_ALL);
    Adds(id_i[64],  id_i[0], (int32_t)(64u * 64u), 64);
    Adds(id_i[128], id_i[0], (int32_t)(128u * 64u), 64);
    pipe_barrier(PIPE_V);
    for (uint32_t w = 1u; w < 16u; ++w) {
        Adds(id_i[w * SM3_IO_M], id_i[0], (int32_t)(w * 4u), (int32_t)SM3_IO_M);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void sm3_build_idx_out_128(const LocalTensor<uint32_t>& idx_out) {
    auto io_i = idx_out.ReinterpretCast<int32_t>();
    for (uint32_t j = 0; j < 8u; ++j) {
        for (uint32_t k = 0; k < 8u; ++k) {
            idx_out.SetValue(8u * j + k, k * SM3_MAX_L * 4u + j * 4u);
        }
    }
    pipe_barrier(PIPE_ALL);
    for (uint32_t step = 64u; step < SM3_OUT_M * 8u; step <<= 1) {
        Adds(io_i[step], io_i[0], (int32_t)((step / 8u) * 4u), (int32_t)step);
        pipe_barrier(PIPE_V);
    }
}

// Overlapped ping-pong Gather(r=48) + 6-op bswap + 1-inst 2D strided MTE3 store to gW!
__aicore__ inline void sm3_transpose_bswap_store_192_pp(const LocalTensor<uint32_t>& in_aos,
                                                        const LocalTensor<uint32_t>& soa_out,
                                                        const LocalTensor<uint32_t>& t0,
                                                        const LocalTensor<uint32_t>& t1,
                                                        const LocalTensor<uint32_t>& idx_de,
                                                        GlobalTensor<uint32_t>& gW, uint32_t stride_l,
                                                        uint32_t lane_off, uint32_t cnt,
                                                        bool signal_v_mte2, event_t v_mte2_ev,
                                                        bool signal_mte3_v, event_t mte3_ev) {
    if (cnt == SM3_IO_M) {
        Gather(soa_out, in_aos, idx_de, 0u, SM3_IO_M * 16u);
        if (signal_v_mte2) SetFlag<HardEvent::V_MTE2>(v_mte2_ev);
        bswap32_fast_inplace(soa_out, t0, t1, SM3_IO_M * 16u);
        SetFlag<HardEvent::V_MTE3>(mte3_ev);
        WaitFlag<HardEvent::V_MTE3>(mte3_ev);
        DataCopyParams sp((uint16_t)16u, (uint16_t)(SM3_IO_M / 8u), (uint16_t)0u, (uint16_t)((stride_l - SM3_IO_M) / 8u));
        DataCopy(gW[lane_off], soa_out, sp);
        if (signal_mte3_v) SetFlag<HardEvent::MTE3_V>(mte3_ev);
    } else {
        for (uint32_t w = 0; w < 16u; ++w) {
            Gather(soa_out[w * cnt], in_aos, idx_de[w * SM3_IO_M], 0u, cnt);
        }
        if (signal_v_mte2) SetFlag<HardEvent::V_MTE2>(v_mte2_ev);
        bswap32_fast_inplace(soa_out, t0, t1, cnt * 16u);
        SetFlag<HardEvent::V_MTE3>(mte3_ev);
        WaitFlag<HardEvent::V_MTE3>(mte3_ev);
        DataCopyParams sp((uint16_t)16u, (uint16_t)(cnt / 8u), (uint16_t)0u, (uint16_t)((stride_l - cnt) / 8u));
        DataCopy(gW[lane_off], soa_out, sp);
        if (signal_mte3_v) SetFlag<HardEvent::MTE3_V>(mte3_ev);
    }
}

__aicore__ inline void sm3_store_digests_aos(const LocalTensor<uint32_t>& S,
                                             const LocalTensor<uint32_t>& wA,
                                             const LocalTensor<uint32_t>& wB,
                                             const LocalTensor<uint32_t>& idx_out,
                                             GlobalTensor<uint32_t>& gout,
                                             uint64_t base_m, uint32_t cur_l) {
    uint32_t q = 0u;
    for (uint32_t off = 0u; off < cur_l; off += SM3_OUT_M, ++q) {
        uint32_t cnt = (cur_l - off < SM3_OUT_M) ? (cur_l - off) : SM3_OUT_M;
        uint32_t p = q & 1u;
        if (q >= 2u) WaitFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
        auto outT = p ? wB : wA;
        Gather(outT, S, idx_out, off * 4u, cnt * 8u);
        SetFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
        DataCopy(gout[(base_m + off) * 8ULL], outT, cnt * 8u);
        if (off + 2u * SM3_OUT_M < cur_l) SetFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void sm3_load_uniform_chunk(const LocalTensor<uint32_t>& dst,
                                              GlobalTensor<uint32_t>& gmsg,
                                              uint64_t m0, uint64_t b, uint64_t n_data_blks,
                                              uint32_t cnt, uint64_t stride_blks, bool can_strided_dma) {
    if (can_strided_dma) {
        DataCopyParams sp((uint16_t)cnt, (uint16_t)2u, (uint16_t)stride_blks, (uint16_t)0u);
        DataCopy(dst, gmsg[m0 * (n_data_blks * 16ULL) + b * 16ULL], sp);
    } else {
        for (uint32_t j = 0; j < cnt; ++j) {
            DataCopy(dst[j * 16u], gmsg[(m0 + j) * (n_data_blks * 16ULL) + b * 16ULL], 16u);
        }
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

__aicore__ inline void sm3_hash_from_iv_gm(const uint32_t init_iv[8], uint64_t prefix_bytes,
                                           const __gm__ uint8_t* msg, uint64_t len, __gm__ uint8_t* out32) {
    uint32_t V[8];
    for (int i = 0; i < 8; ++i) V[i] = init_iv[i];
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
    uint64_t bit_len = (prefix_bytes + len) << 3;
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

__aicore__ inline void sm3_hash_one_gm(const __gm__ uint8_t* msg, uint64_t len, __gm__ uint8_t* out32) {
    sm3_hash_from_iv_gm(SM3_IV, 0ULL, msg, len, out32);
}

__aicore__ inline void sm3_hmac_with_ivs_gm(const uint32_t ipad_iv[8], const uint32_t opad_iv[8],
                                            const __gm__ uint8_t* msg, uint64_t len, __gm__ uint8_t* mac32) {
    // Inner hash: SM3(ipad_iv, prefix=64B, msg)
    uint32_t V[8];
    for (int i = 0; i < 8; ++i) V[i] = ipad_iv[i];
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
    uint64_t bit_len = (64ULL + len) << 3;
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
    // Outer hash: SM3(opad_iv, prefix=64B, inner_digest[32B]) -> single compression block!
    W[0] = V[0]; W[1] = V[1]; W[2] = V[2]; W[3] = V[3];
    W[4] = V[4]; W[5] = V[5]; W[6] = V[6]; W[7] = V[7];
    W[8] = 0x80000000u;
    W[9] = 0u; W[10] = 0u; W[11] = 0u; W[12] = 0u; W[13] = 0u; W[14] = 0u; W[15] = 768u;
    for (int i = 0; i < 8; ++i) V[i] = opad_iv[i];
    sm3_compress_scalar(V, W);
    for (int i = 0; i < 8; ++i) {
        mac32[4 * i + 0] = (uint8_t)(V[i] >> 24);
        mac32[4 * i + 1] = (uint8_t)(V[i] >> 16);
        mac32[4 * i + 2] = (uint8_t)(V[i] >> 8);
        mac32[4 * i + 3] = (uint8_t)(V[i]);
    }
}

__aicore__ inline void sm3_hmac_one_gm(const __gm__ uint8_t* key, uint64_t key_len,
                                       const __gm__ uint8_t* msg, uint64_t msg_len,
                                       __gm__ uint8_t* mac32) {
    uint32_t K0[16];
    for (int i = 0; i < 16; ++i) K0[i] = 0u;
    if (key_len > 64ULL) {
        uint32_t V[8];
        for (int i = 0; i < 8; ++i) V[i] = SM3_IV[i];
        uint64_t pos = 0;
        uint32_t W[16];
        while (pos + 64ULL <= key_len) {
            for (int i = 0; i < 16; ++i) {
                uint64_t o = pos + (uint64_t)i * 4ULL;
                W[i] = ((uint32_t)key[o] << 24) | ((uint32_t)key[o + 1] << 16) |
                       ((uint32_t)key[o + 2] << 8) | (uint32_t)key[o + 3];
            }
            sm3_compress_scalar(V, W);
            pos += 64ULL;
        }
        uint8_t tail[128];
        for (int i = 0; i < 128; ++i) tail[i] = 0;
        uint64_t rem = key_len - pos;
        for (uint64_t i = 0; i < rem; ++i) tail[i] = key[pos + i];
        tail[rem] = 0x80u;
        uint64_t pad_len = (rem < 56ULL) ? 64ULL : 128ULL;
        uint64_t bit_len = key_len << 3;
        for (int i = 0; i < 8; ++i) tail[pad_len - 8ULL + (uint64_t)i] = (uint8_t)(bit_len >> (56 - i * 8));
        for (uint64_t p = 0; p < pad_len; p += 64ULL) {
            for (int i = 0; i < 16; ++i) {
                uint64_t o = p + (uint64_t)i * 4ULL;
                W[i] = ((uint32_t)tail[o] << 24) | ((uint32_t)tail[o + 1] << 16) |
                       ((uint32_t)tail[o + 2] << 8) | (uint32_t)tail[o + 3];
            }
            sm3_compress_scalar(V, W);
        }
        for (int i = 0; i < 8; ++i) K0[i] = V[i];
    } else {
        uint8_t kb[64];
        for (int i = 0; i < 64; ++i) kb[i] = 0;
        for (uint64_t i = 0; i < key_len; ++i) kb[i] = key[i];
        for (int i = 0; i < 16; ++i) {
            K0[i] = ((uint32_t)kb[4 * i] << 24) | ((uint32_t)kb[4 * i + 1] << 16) |
                    ((uint32_t)kb[4 * i + 2] << 8) | (uint32_t)kb[4 * i + 3];
        }
    }
    uint32_t ipad_iv[8], opad_iv[8], W[16];
    for (int i = 0; i < 8; ++i) { ipad_iv[i] = SM3_IV[i]; opad_iv[i] = SM3_IV[i]; }
    for (int i = 0; i < 16; ++i) W[i] = K0[i] ^ 0x36363636u;
    sm3_compress_scalar(ipad_iv, W);
    for (int i = 0; i < 16; ++i) W[i] = K0[i] ^ 0x5c5c5c5cu;
    sm3_compress_scalar(opad_iv, W);
    sm3_hmac_with_ivs_gm(ipad_iv, opad_iv, msg, msg_len, mac32);
}

__aicore__ inline void sm3_build_idx_de_key(const LocalTensor<uint32_t>& idx_de, uint32_t kw) {
    auto id_i = idx_de.ReinterpretCast<int32_t>();
    uint32_t stride_b = kw * 4u;
    for (uint32_t m = 0; m < 64u; ++m) idx_de.SetValue(m, m * stride_b);
    pipe_barrier(PIPE_ALL);
    Adds(id_i[64],  id_i[0], (int32_t)(64u * stride_b), 64);
    Adds(id_i[128], id_i[0], (int32_t)(128u * stride_b), 64);
    pipe_barrier(PIPE_V);
    for (uint32_t w = 1u; w < kw; ++w) {
        Adds(id_i[w * SM3_IO_M], id_i[0], (int32_t)(w * 4u), (int32_t)SM3_IO_M);
    }
    pipe_barrier(PIPE_V);
}

} // namespace

// ============================================================================
// Kernel 1: Tier-1 SM3 64B-Block Batch (L2-W r=48, Zero-Stall + 2D MTE3!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm3_compress_64b_cann(GM_ADDR in_gm, GM_ADDR out_gm, GM_ADDR ws_gm,
                                                              uint64_t n_msgs, uint32_t stride_l) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 96(S) + 36(sc) + 48(wio) + 2(IV) + 4(outIdx) = 186 KB < 192 KB!
    TBuf<TPosition::VECCALC> sBuf, scBuf, wioBuf, ivBuf, outIdxBuf;
    pipe.InitBuffer(sBuf,      8 * SM3_MAX_L * 4);
    pipe.InitBuffer(scBuf,     3 * SM3_MAX_L * 4);
    pipe.InitBuffer(wioBuf,    4 * SM3_MAX_L * 4);
    pipe.InitBuffer(ivBuf,     8 * 256);
    pipe.InitBuffer(outIdxBuf, SM3_OUT_M * 8 * 4);

    auto S   = sBuf.Get<uint32_t>();
    auto sc  = scBuf.Get<uint32_t>();
    auto wio = wioBuf.Get<uint32_t>();
    auto s0 = sc[0], s1 = sc[SM3_MAX_L], s2 = sc[2 * SM3_MAX_L];
    auto wA = wio[0], wB = wio[SM3_MAX_L], wC = wio[2 * SM3_MAX_L], wD = wio[3 * SM3_MAX_L];
    auto ivs = ivBuf.Get<uint32_t>();
    auto idx_out = outIdxBuf.Get<uint32_t>();

    for (uint32_t i = 0; i < 8u; ++i) Duplicate(ivs[i * 64u], SM3_IV[i], 64);
    sm3_build_idx_out_128(idx_out);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gin, gout, gW, gIdxDe;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, n_msgs * 16ULL);
    gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, n_msgs * 8ULL);
    uint64_t ws_stride = (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l + 3072ULL;
    uint64_t ws_off = blk * ws_stride;
    gW.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off, 16ULL * stride_l);
    gIdxDe.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l, SM3_IO_M * 16u);
    sm3_build_idx_de_192(wD);
    pipe_barrier(PIPE_ALL);
    DataCopy(gIdxDe, wD, SM3_IO_M * 16u);
    pipe_barrier(PIPE_ALL);

    uint64_t core_start = 0, core_end = 0, tail_start = 0;
    sm3_partition_64(n_msgs, blk, bnum, core_start, core_end, tail_start);

    for (uint64_t base_m = core_start; base_m < core_end; base_m += stride_l) {
        uint32_t cur_l = (uint32_t)((core_end - base_m < stride_l) ? (core_end - base_m) : stride_l);

        // Full 3-stage ping-pong: MTE2(wA/wB) || V(Gather+6op bswap -> wC/s2) || MTE3(1-inst 2D -> gW)!
        DataCopy(wD, gIdxDe, SM3_IO_M * 16u);
        uint32_t first_cnt = (cur_l < SM3_IO_M) ? cur_l : SM3_IO_M;
        DataCopy(wA, gin[base_m * 16ULL], first_cnt * 16u);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t i = 0; i < 8u; ++i) Duplicate(S[i * SM3_MAX_L], SM3_IV[i], cur_l);

        uint32_t q = 0u;
        for (uint32_t off = 0u; off < cur_l; off += SM3_IO_M, ++q) {
            uint32_t cnt = (cur_l - off < SM3_IO_M) ? (cur_l - off) : SM3_IO_M;
            uint32_t p = q & 1u, pn = p ^ 1u;
            uint32_t next_off = off + SM3_IO_M;
            if (next_off < cur_l) {
                uint32_t ncnt = (cur_l - next_off < SM3_IO_M) ? (cur_l - next_off) : SM3_IO_M;
                if (q >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
                DataCopy(pn ? wB : wA, gin[(base_m + next_off) * 16ULL], ncnt * 16u);
                SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
            if (q >= 2u) WaitFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
            sm3_transpose_bswap_store_192_pp(p ? wB : wA, p ? s2 : wC, s0, s1, wD,
                                             gW, stride_l, off, cnt,
                                             (off + 2u * SM3_IO_M < cur_l), p ? EVENT_ID1 : EVENT_ID0,
                                             (off + 2u * SM3_IO_M < cur_l), p ? EVENT_ID3 : EVENT_ID2);
        }
        pipe_barrier(PIPE_ALL);

        sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);

        for (uint32_t i = 0; i < 8u; ++i) {
            xor_bcast_inplace_n(S[i * SM3_MAX_L], ivs[i * 64u], s0, cur_l);
            bswap32_fast_inplace(S[i * SM3_MAX_L], s0, s1, cur_l);
        }
        sm3_store_digests_aos(S, wA, wB, idx_out, gout, base_m, cur_l);
    }

    if (blk == 0 && tail_start < n_msgs) {
        const __gm__ uint32_t* gin_raw = (const __gm__ uint32_t*)in_gm;
        __gm__ uint32_t* gout_raw = (__gm__ uint32_t*)out_gm;
        for (uint64_t m = tail_start; m < n_msgs; ++m) {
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
// Kernel 2: Tier-1 SM3 Multi-Block SoA (L2-W r=48, Zero-Stall + 6-op Bswap!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm3_multiblock_soa_cann(GM_ADDR in_gm, GM_ADDR out_gm, GM_ADDR ws_gm,
                                                                uint32_t n_streams, uint32_t blocks_per_msg,
                                                                uint32_t stride_l) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 96(S) + 36(sc) + 48(wio) = 180.0 KB < 192 KB! (ZERO mask buffers needed!)
    TBuf<TPosition::VECCALC> sBuf, scBuf, wioBuf;
    pipe.InitBuffer(sBuf,   8 * SM3_MAX_L * 4);
    pipe.InitBuffer(scBuf,  3 * SM3_MAX_L * 4);
    pipe.InitBuffer(wioBuf, 4 * SM3_MAX_L * 4);

    auto S   = sBuf.Get<uint32_t>();
    auto sc  = scBuf.Get<uint32_t>();
    auto wio = wioBuf.Get<uint32_t>();
    auto s0 = sc[0], s1 = sc[SM3_MAX_L], s2 = sc[2 * SM3_MAX_L];
    auto wA = wio[0], wB = wio[SM3_MAX_L], wC = wio[2 * SM3_MAX_L], wD = wio[3 * SM3_MAX_L];

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gin, gout, gW, gV;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, (uint64_t)blocks_per_msg * 16ULL * n_streams);
    gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, 8ULL * n_streams);
    uint64_t ws_stride = (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l + 3072ULL;
    uint64_t ws_off = blk * ws_stride;
    gW.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off, 16ULL * stride_l);
    gV.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + 16ULL * stride_l, 8ULL * stride_l);

    uint64_t core_start = 0, core_end = 0, tail_start = 0;
    sm3_partition_64(n_streams, blk, bnum, core_start, core_end, tail_start);

    for (uint64_t base_s = core_start; base_s < core_end; base_s += stride_l) {
        uint32_t cur_l = (uint32_t)((core_end - base_s < stride_l) ? (core_end - base_s) : stride_l);

        for (uint32_t i = 0; i < 8u; ++i) Duplicate(S[i * SM3_MAX_L], SM3_IV[i], cur_l);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < 8u; ++i) DataCopy(gV[(uint64_t)i * stride_l], S[i * SM3_MAX_L], cur_l);
        pipe_barrier(PIPE_ALL);

        for (uint32_t b = 0; b < blocks_per_msg; ++b) {
            uint64_t blk_off = (uint64_t)b * 16ULL * n_streams + base_s;
            // Clean 4-buffer MTE2(wA/wB) || V(6-op bswap -> wC/wD) || MTE3(wC/wD -> gW)!
            DataCopy(wA, gin[blk_off], cur_l);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t w = 0; w < 16u; ++w) {
                uint32_t p = w & 1u, pn = p ^ 1u;
                if (w + 1u < 16u) {
                    if (w >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
                    DataCopy(pn ? wB : wA, gin[blk_off + (uint64_t)(w + 1u) * n_streams], cur_l);
                    SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
                if (w >= 2u) WaitFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
                bswap32_fast_out(p ? wD : wC, p ? wB : wA, s0, s1, cur_l,
                                 (w + 2u < 16u), p ? EVENT_ID1 : EVENT_ID0);
                SetFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
                DataCopy(gW[(uint64_t)w * stride_l], p ? wD : wC, cur_l);
                if (w + 2u < 16u) SetFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
            }
            pipe_barrier(PIPE_ALL);

            sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);
            sm3_dm_xor_l2_n(S, gV, stride_l, wA, wB, s0, cur_l, (b + 1u < blocks_per_msg));
        }

        for (uint32_t i = 0; i < 8u; ++i) {
            bswap32_fast_inplace(S[i * SM3_MAX_L], s0, s1, cur_l);
        }
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < 8u; ++i) {
            DataCopy(gout[(uint64_t)i * n_streams + base_s], S[i * SM3_MAX_L], cur_l);
        }
        pipe_barrier(PIPE_ALL);
    }

    if (blk == 0 && tail_start < n_streams) {
        const __gm__ uint32_t* gin_raw = (const __gm__ uint32_t*)in_gm;
        __gm__ uint32_t* gout_raw = (__gm__ uint32_t*)out_gm;
        for (uint64_t s = tail_start; s < n_streams; ++s) {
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
// Kernel 3: Full-Message Uniform-Length SM3 Batch (L2-W r=48 + Const-W Pad!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm3_uniform_msg_cann(GM_ADDR msgs_gm, GM_ADDR dig_gm, GM_ADDR ws_gm,
                                                             uint64_t n_msgs, uint64_t msg_len, uint32_t stride_l) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 96(S) + 36(sc) + 48(wio) + 4(outIdx) = 184.0 KB < 192 KB!
    TBuf<TPosition::VECCALC> sBuf, scBuf, wioBuf, outIdxBuf;
    pipe.InitBuffer(sBuf,      8 * SM3_MAX_L * 4);
    pipe.InitBuffer(scBuf,     3 * SM3_MAX_L * 4);
    pipe.InitBuffer(wioBuf,    4 * SM3_MAX_L * 4);
    pipe.InitBuffer(outIdxBuf, SM3_OUT_M * 8 * 4);

    auto S   = sBuf.Get<uint32_t>();
    auto sc  = scBuf.Get<uint32_t>();
    auto wio = wioBuf.Get<uint32_t>();
    auto s0 = sc[0], s1 = sc[SM3_MAX_L], s2 = sc[2 * SM3_MAX_L];
    auto wA = wio[0], wB = wio[SM3_MAX_L], wC = wio[2 * SM3_MAX_L], wD = wio[3 * SM3_MAX_L];
    auto idx_out = outIdxBuf.Get<uint32_t>();

    sm3_build_idx_out_128(idx_out);
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gmsg, gout, gW, gV, gIdxDe;
    gmsg.SetGlobalBuffer((__gm__ uint32_t*)msgs_gm, (n_msgs * msg_len + 3ULL) / 4ULL);
    gout.SetGlobalBuffer((__gm__ uint32_t*)dig_gm, n_msgs * 8ULL);
    uint64_t ws_stride = (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l + 3072ULL;
    uint64_t ws_off = blk * ws_stride;
    gW.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off, 16ULL * stride_l);
    gV.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + 16ULL * stride_l, 8ULL * stride_l);
    gIdxDe.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l, SM3_IO_M * 16u);
    sm3_build_idx_de_192(wD);
    pipe_barrier(PIPE_ALL);
    DataCopy(gIdxDe, wD, SM3_IO_M * 16u);
    pipe_barrier(PIPE_ALL);

    uint64_t core_start = 0, core_end = 0, tail_start = 0;
    if ((msg_len % 64ULL) == 0ULL && msg_len > 0ULL && n_msgs >= 64ULL) {
        sm3_partition_64(n_msgs, blk, bnum, core_start, core_end, tail_start);
    }

    uint64_t n_data_blks = msg_len / 64ULL;
    uint64_t bit_len = msg_len << 3;
    uint32_t W_pad[68], Wp_pad[64];
    W_pad[0] = 0x80000000u;
    for (int i = 1; i < 14; ++i) W_pad[i] = 0u;
    W_pad[14] = (uint32_t)(bit_len >> 32);
    W_pad[15] = (uint32_t)(bit_len & 0xFFFFFFFFULL);
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W_pad[j - 16] ^ W_pad[j - 9] ^ rotl32_s(W_pad[j - 3], 15u);
        uint32_t p1 = x ^ rotl32_s(x, 15u) ^ rotl32_s(x, 23u);
        W_pad[j] = p1 ^ rotl32_s(W_pad[j - 13], 7u) ^ W_pad[j - 6];
    }
    for (int j = 0; j < 64; ++j) Wp_pad[j] = W_pad[j] ^ W_pad[j + 4];

    uint64_t stride_blks = (msg_len >= 64ULL) ? ((msg_len - 64ULL) / 32ULL) : 0ULL;
    bool can_strided_dma = (stride_blks <= 65535ULL);

    for (uint64_t base_m = core_start; base_m < core_end; base_m += stride_l) {
        uint32_t cur_l = (uint32_t)((core_end - base_m < stride_l) ? (core_end - base_m) : stride_l);
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(S[i * SM3_MAX_L], SM3_IV[i], cur_l);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < 8u; ++i) DataCopy(gV[(uint64_t)i * stride_l], S[i * SM3_MAX_L], cur_l);
        pipe_barrier(PIPE_ALL);

        for (uint64_t b = 0; b < n_data_blks; ++b) {
            DataCopy(wD, gIdxDe, SM3_IO_M * 16u);
            uint32_t first_cnt = (cur_l < SM3_IO_M) ? cur_l : SM3_IO_M;
            sm3_load_uniform_chunk(wA, gmsg, base_m, b, n_data_blks, first_cnt, stride_blks, can_strided_dma);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            uint32_t q = 0u;
            for (uint32_t off = 0u; off < cur_l; off += SM3_IO_M, ++q) {
                uint32_t cnt = (cur_l - off < SM3_IO_M) ? (cur_l - off) : SM3_IO_M;
                uint32_t p = q & 1u, pn = p ^ 1u;
                uint32_t next_off = off + SM3_IO_M;
                if (next_off < cur_l) {
                    uint32_t ncnt = (cur_l - next_off < SM3_IO_M) ? (cur_l - next_off) : SM3_IO_M;
                    if (q >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
                    sm3_load_uniform_chunk(pn ? wB : wA, gmsg, base_m + next_off, b, n_data_blks, ncnt, stride_blks, can_strided_dma);
                    SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
                if (q >= 2u) WaitFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
                sm3_transpose_bswap_store_192_pp(p ? wB : wA, p ? s2 : wC, s0, s1, wD,
                                                 gW, stride_l, off, cnt,
                                                 (off + 2u * SM3_IO_M < cur_l), p ? EVENT_ID1 : EVENT_ID0,
                                                 (off + 2u * SM3_IO_M < cur_l), p ? EVENT_ID3 : EVENT_ID2);
            }
            pipe_barrier(PIPE_ALL);

            sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);
            sm3_dm_xor_l2_n(S, gV, stride_l, wA, wB, s0, cur_l, true);
        }

        sm3_run64_constW_n(S, W_pad, Wp_pad, s0, s1, s2, wA, wB, cur_l);
        sm3_dm_xor_l2_n(S, gV, stride_l, wA, wB, s0, cur_l, false);

        for (uint32_t i = 0; i < 8u; ++i) {
            bswap32_fast_inplace(S[i * SM3_MAX_L], s0, s1, cur_l);
        }
        sm3_store_digests_aos(S, wA, wB, idx_out, gout, base_m, cur_l);
    }

    if (blk == 0 && tail_start < n_msgs) {
        const __gm__ uint8_t* gmsg_u8 = (const __gm__ uint8_t*)msgs_gm;
        __gm__ uint8_t* gdig_u8 = (__gm__ uint8_t*)dig_gm;
        for (uint64_t m = tail_start; m < n_msgs; ++m) {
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

extern "C" __global__ __aicore__ void k_sm3_hmac_shared_uniform_cann(
    GM_ADDR msgs_gm, GM_ADDR macs_gm, GM_ADDR ws_gm,
    uint64_t n_msgs, uint64_t msg_len, uint32_t stride_l,
    uint32_t ip0, uint32_t ip1, uint32_t ip2, uint32_t ip3,
    uint32_t ip4, uint32_t ip5, uint32_t ip6, uint32_t ip7,
    uint32_t op0, uint32_t op1, uint32_t op2, uint32_t op3,
    uint32_t op4, uint32_t op5, uint32_t op6, uint32_t op7) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 96(S) + 36(sc) + 48(wio) + 2(opad_iv) + 4(outIdx) = 186.0 KB < 192 KB!
    TBuf<TPosition::VECCALC> sBuf, scBuf, wioBuf, ivBuf, outIdxBuf;
    pipe.InitBuffer(sBuf,      8 * SM3_MAX_L * 4);
    pipe.InitBuffer(scBuf,     3 * SM3_MAX_L * 4);
    pipe.InitBuffer(wioBuf,    4 * SM3_MAX_L * 4);
    pipe.InitBuffer(ivBuf,     8 * 256);
    pipe.InitBuffer(outIdxBuf, SM3_OUT_M * 8 * 4);

    auto S   = sBuf.Get<uint32_t>();
    auto sc  = scBuf.Get<uint32_t>();
    auto wio = wioBuf.Get<uint32_t>();
    auto s0 = sc[0], s1 = sc[SM3_MAX_L], s2 = sc[2 * SM3_MAX_L];
    auto wA = wio[0], wB = wio[SM3_MAX_L], wC = wio[2 * SM3_MAX_L], wD = wio[3 * SM3_MAX_L];
    auto opIvs = ivBuf.Get<uint32_t>();
    auto idx_out = outIdxBuf.Get<uint32_t>();

    const uint32_t ipad_iv[8] = {ip0, ip1, ip2, ip3, ip4, ip5, ip6, ip7};
    const uint32_t opad_iv[8] = {op0, op1, op2, op3, op4, op5, op6, op7};
    for (uint32_t i = 0; i < 8u; ++i) Duplicate(opIvs[i * 64u], opad_iv[i], 64);
    sm3_build_idx_out_128(idx_out);
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gmsg, gout, gW, gV, gIdxDe;
    gmsg.SetGlobalBuffer((__gm__ uint32_t*)msgs_gm, (n_msgs * msg_len + 3ULL) / 4ULL);
    gout.SetGlobalBuffer((__gm__ uint32_t*)macs_gm, n_msgs * 8ULL);
    uint64_t ws_stride = (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l + 3072ULL;
    uint64_t ws_off = blk * ws_stride;
    gW.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off, 16ULL * stride_l);
    gV.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + 16ULL * stride_l, 8ULL * stride_l);
    gIdxDe.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l, SM3_IO_M * 16u);
    sm3_build_idx_de_192(wD);
    pipe_barrier(PIPE_ALL);
    DataCopy(gIdxDe, wD, SM3_IO_M * 16u);
    pipe_barrier(PIPE_ALL);

    uint64_t core_start = 0, core_end = 0, tail_start = 0;
    if ((msg_len % 64ULL) == 0ULL && msg_len > 0ULL && n_msgs >= 64ULL) {
        sm3_partition_64(n_msgs, blk, bnum, core_start, core_end, tail_start);
    }

    uint64_t n_data_blks = msg_len / 64ULL;
    uint64_t bit_len_in = (64ULL + msg_len) << 3;
    uint32_t W_pad[68], Wp_pad[64];
    W_pad[0] = 0x80000000u;
    for (int i = 1; i < 14; ++i) W_pad[i] = 0u;
    W_pad[14] = (uint32_t)(bit_len_in >> 32);
    W_pad[15] = (uint32_t)(bit_len_in & 0xFFFFFFFFULL);
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W_pad[j - 16] ^ W_pad[j - 9] ^ rotl32_s(W_pad[j - 3], 15u);
        uint32_t p1 = x ^ rotl32_s(x, 15u) ^ rotl32_s(x, 23u);
        W_pad[j] = p1 ^ rotl32_s(W_pad[j - 13], 7u) ^ W_pad[j - 6];
    }
    for (int j = 0; j < 64; ++j) Wp_pad[j] = W_pad[j] ^ W_pad[j + 4];

    uint64_t stride_blks = (msg_len >= 64ULL) ? ((msg_len - 64ULL) / 32ULL) : 0ULL;
    bool can_strided_dma = (stride_blks <= 65535ULL);

    for (uint64_t base_m = core_start; base_m < core_end; base_m += stride_l) {
        uint32_t cur_l = (uint32_t)((core_end - base_m < stride_l) ? (core_end - base_m) : stride_l);
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(S[i * SM3_MAX_L], ipad_iv[i], cur_l);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < 8u; ++i) DataCopy(gV[(uint64_t)i * stride_l], S[i * SM3_MAX_L], cur_l);
        pipe_barrier(PIPE_ALL);

        for (uint64_t b = 0; b < n_data_blks; ++b) {
            DataCopy(wD, gIdxDe, SM3_IO_M * 16u);
            uint32_t first_cnt = (cur_l < SM3_IO_M) ? cur_l : SM3_IO_M;
            sm3_load_uniform_chunk(wA, gmsg, base_m, b, n_data_blks, first_cnt, stride_blks, can_strided_dma);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            uint32_t q = 0u;
            for (uint32_t off = 0u; off < cur_l; off += SM3_IO_M, ++q) {
                uint32_t cnt = (cur_l - off < SM3_IO_M) ? (cur_l - off) : SM3_IO_M;
                uint32_t p = q & 1u, pn = p ^ 1u;
                uint32_t next_off = off + SM3_IO_M;
                if (next_off < cur_l) {
                    uint32_t ncnt = (cur_l - next_off < SM3_IO_M) ? (cur_l - next_off) : SM3_IO_M;
                    if (q >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
                    sm3_load_uniform_chunk(pn ? wB : wA, gmsg, base_m + next_off, b, n_data_blks, ncnt, stride_blks, can_strided_dma);
                    SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
                if (q >= 2u) WaitFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
                sm3_transpose_bswap_store_192_pp(p ? wB : wA, p ? s2 : wC, s0, s1, wD,
                                                 gW, stride_l, off, cnt,
                                                 (off + 2u * SM3_IO_M < cur_l), p ? EVENT_ID1 : EVENT_ID0,
                                                 (off + 2u * SM3_IO_M < cur_l), p ? EVENT_ID3 : EVENT_ID2);
            }
            pipe_barrier(PIPE_ALL);

            sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);
            sm3_dm_xor_l2_n(S, gV, stride_l, wA, wB, s0, cur_l, true);
        }

        // Inner final padding block -> S[0..7] holds inner digest in host order!
        sm3_run64_constW_n(S, W_pad, Wp_pad, s0, s1, s2, wA, wB, cur_l);
        sm3_dm_xor_l2_n(S, gV, stride_l, wA, wB, s0, cur_l, false);

        // Outer block: W[0..7]=H_in, W[8]=0x80000000, W[9..14]=0, W[15]=768
        for (uint32_t i = 0; i < 8u; ++i) DataCopy(gW[(uint64_t)i * stride_l], S[i * SM3_MAX_L], cur_l);
        Duplicate(wA, 0x80000000u, cur_l);
        Duplicate(wB, 0u, cur_l);
        Duplicate(wC, 768u, cur_l);
        pipe_barrier(PIPE_ALL);
        DataCopy(gW[(uint64_t)8u * stride_l], wA, cur_l);
        for (uint32_t i = 9u; i < 15u; ++i) DataCopy(gW[(uint64_t)i * stride_l], wB, cur_l);
        DataCopy(gW[(uint64_t)15u * stride_l], wC, cur_l);
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(S[i * SM3_MAX_L], opad_iv[i], cur_l);
        pipe_barrier(PIPE_ALL);

        sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);
        for (uint32_t i = 0; i < 8u; ++i) {
            xor_bcast_inplace_n(S[i * SM3_MAX_L], opIvs[i * 64u], s0, cur_l);
            bswap32_fast_inplace(S[i * SM3_MAX_L], s0, s1, cur_l);
        }
        sm3_store_digests_aos(S, wA, wB, idx_out, gout, base_m, cur_l);
    }

    if (blk == 0 && tail_start < n_msgs) {
        const __gm__ uint8_t* gmsg_u8 = (const __gm__ uint8_t*)msgs_gm;
        __gm__ uint8_t* gmac_u8 = (__gm__ uint8_t*)macs_gm;
        for (uint64_t m = tail_start; m < n_msgs; ++m) {
            sm3_hmac_with_ivs_gm(ipad_iv, opad_iv, gmsg_u8 + m * msg_len, msg_len, gmac_u8 + m * 32ULL);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    }
}

extern "C" __global__ __aicore__ void k_sm3_hmac_multikey_uniform_cann(
    GM_ADDR keys_gm, GM_ADDR msgs_gm, GM_ADDR macs_gm, GM_ADDR ws_gm,
    uint64_t n_msgs, uint64_t key_len, uint64_t msg_len, uint32_t stride_l) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 96(S) + 36(sc) + 48(wio) + 2.5(ivs+consts) + 4(outIdx) = 186.5 KB < 192 KB!
    TBuf<TPosition::VECCALC> sBuf, scBuf, wioBuf, ivBuf, outIdxBuf;
    pipe.InitBuffer(sBuf,      8 * SM3_MAX_L * 4);
    pipe.InitBuffer(scBuf,     3 * SM3_MAX_L * 4);
    pipe.InitBuffer(wioBuf,    4 * SM3_MAX_L * 4);
    pipe.InitBuffer(ivBuf,     10 * 256);
    pipe.InitBuffer(outIdxBuf, SM3_OUT_M * 8 * 4);

    auto S   = sBuf.Get<uint32_t>();
    auto sc  = scBuf.Get<uint32_t>();
    auto wio = wioBuf.Get<uint32_t>();
    auto s0 = sc[0], s1 = sc[SM3_MAX_L], s2 = sc[2 * SM3_MAX_L];
    auto wA = wio[0], wB = wio[SM3_MAX_L], wC = wio[2 * SM3_MAX_L], wD = wio[3 * SM3_MAX_L];
    auto ivs = ivBuf.Get<uint32_t>();
    auto c5c = ivs[8 * 64u];
    auto c36 = ivs[9 * 64u];
    auto idx_out = outIdxBuf.Get<uint32_t>();

    for (uint32_t i = 0; i < 8u; ++i) Duplicate(ivs[i * 64u], SM3_IV[i], 64);
    Duplicate(c5c, 0x5c5c5c5cu, 64);
    Duplicate(c36, 0x36363636u, 64);
    sm3_build_idx_out_128(idx_out);
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    uint32_t kw = (uint32_t)(key_len / 4ULL);
    GlobalTensor<uint32_t> gkey, gmsg, gout, gW, gV, gOpadV, gIdxDe;
    gkey.SetGlobalBuffer((__gm__ uint32_t*)keys_gm, (n_msgs * key_len + 3ULL) / 4ULL);
    gmsg.SetGlobalBuffer((__gm__ uint32_t*)msgs_gm, (n_msgs * msg_len + 3ULL) / 4ULL);
    gout.SetGlobalBuffer((__gm__ uint32_t*)macs_gm, n_msgs * 8ULL);
    uint64_t ws_stride = (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l + 3072ULL;
    uint64_t ws_off = blk * ws_stride;
    gW.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off, 16ULL * stride_l);
    gV.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + 16ULL * stride_l, 8ULL * stride_l);
    gOpadV.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + 24ULL * stride_l, 8ULL * stride_l);
    gIdxDe.SetGlobalBuffer((__gm__ uint32_t*)ws_gm + ws_off + (uint64_t)guomi::sm3::cann_impl::SM3_L2_SLOTS * stride_l, SM3_IO_M * 16u);
    sm3_build_idx_de_192(wD);
    pipe_barrier(PIPE_ALL);
    DataCopy(gIdxDe, wD, SM3_IO_M * 16u);
    pipe_barrier(PIPE_ALL);

    uint64_t core_start = 0, core_end = 0, tail_start = 0;
    if ((msg_len % 64ULL) == 0ULL && msg_len > 0ULL && kw >= 1u && kw <= 16u && (key_len % 4ULL) == 0ULL && n_msgs >= 64ULL) {
        sm3_partition_64(n_msgs, blk, bnum, core_start, core_end, tail_start);
    }

    uint64_t n_data_blks = msg_len / 64ULL;
    uint64_t bit_len_in = (64ULL + msg_len) << 3;
    uint32_t W_pad[68], Wp_pad[64];
    W_pad[0] = 0x80000000u;
    for (int i = 1; i < 14; ++i) W_pad[i] = 0u;
    W_pad[14] = (uint32_t)(bit_len_in >> 32);
    W_pad[15] = (uint32_t)(bit_len_in & 0xFFFFFFFFULL);
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W_pad[j - 16] ^ W_pad[j - 9] ^ rotl32_s(W_pad[j - 3], 15u);
        uint32_t p1 = x ^ rotl32_s(x, 15u) ^ rotl32_s(x, 23u);
        W_pad[j] = p1 ^ rotl32_s(W_pad[j - 13], 7u) ^ W_pad[j - 6];
    }
    for (int j = 0; j < 64; ++j) Wp_pad[j] = W_pad[j] ^ W_pad[j + 4];

    uint64_t stride_blks = (msg_len >= 64ULL) ? ((msg_len - 64ULL) / 32ULL) : 0ULL;
    bool can_strided_dma = (stride_blks <= 65535ULL);

    for (uint64_t base_m = core_start; base_m < core_end; base_m += stride_l) {
        uint32_t cur_l = (uint32_t)((core_end - base_m < stride_l) ? (core_end - base_m) : stride_l);

        // Step 1: Load per-message keys -> transpose & bswap -> XOR 0x5c -> gW[0..kw-1]
        sm3_build_idx_de_key(wD, kw);
        for (uint32_t off = 0u; off < cur_l; off += SM3_IO_M) {
            uint32_t cnt = (cur_l - off < SM3_IO_M) ? (cur_l - off) : SM3_IO_M;
            DataCopy(wA, gkey[(base_m + off) * (uint64_t)kw], cnt * kw);
            pipe_barrier(PIPE_ALL);
            for (uint32_t w = 0u; w < kw; ++w) {
                Gather(wC[w * cnt], wA, wD[w * SM3_IO_M], 0u, cnt);
            }
            bswap32_fast_inplace(wC, s0, s1, cnt * kw);
            xor_bcast_inplace_n(wC, c5c, s0, cnt * kw);
            pipe_barrier(PIPE_ALL);
            DataCopyParams sp((uint16_t)kw, (uint16_t)(cnt / 8u), (uint16_t)0u, (uint16_t)((stride_l - cnt) / 8u));
            DataCopy(gW[off], wC, sp);
            pipe_barrier(PIPE_ALL);
        }
        if (kw < 16u) {
            Duplicate(wC, 0x5c5c5c5cu, cur_l);
            pipe_barrier(PIPE_ALL);
            for (uint32_t w = kw; w < 16u; ++w) DataCopy(gW[(uint64_t)w * stride_l], wC, cur_l);
            pipe_barrier(PIPE_ALL);
        }
        // Compute opad_iv = Compress(SM3_IV, K^0x5c) -> store to gOpadV[0..7]
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(S[i * SM3_MAX_L], SM3_IV[i], cur_l);
        pipe_barrier(PIPE_ALL);
        sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);
        for (uint32_t i = 0; i < 8u; ++i) xor_bcast_inplace_n(S[i * SM3_MAX_L], ivs[i * 64u], s0, cur_l);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < 8u; ++i) DataCopy(gOpadV[(uint64_t)i * stride_l], S[i * SM3_MAX_L], cur_l);
        pipe_barrier(PIPE_ALL);

        // Step 2: Reload keys -> transpose & bswap -> XOR 0x36 -> gW[0..kw-1] (sm3_run64_l2_n mutates gW in-place!)
        sm3_build_idx_de_key(wD, kw);
        for (uint32_t off = 0u; off < cur_l; off += SM3_IO_M) {
            uint32_t cnt = (cur_l - off < SM3_IO_M) ? (cur_l - off) : SM3_IO_M;
            DataCopy(wA, gkey[(base_m + off) * (uint64_t)kw], cnt * kw);
            pipe_barrier(PIPE_ALL);
            for (uint32_t w = 0u; w < kw; ++w) {
                Gather(wC[w * cnt], wA, wD[w * SM3_IO_M], 0u, cnt);
            }
            bswap32_fast_inplace(wC, s0, s1, cnt * kw);
            xor_bcast_inplace_n(wC, c36, s0, cnt * kw);
            pipe_barrier(PIPE_ALL);
            DataCopyParams sp((uint16_t)kw, (uint16_t)(cnt / 8u), (uint16_t)0u, (uint16_t)((stride_l - cnt) / 8u));
            DataCopy(gW[off], wC, sp);
            pipe_barrier(PIPE_ALL);
        }
        if (kw < 16u) {
            Duplicate(wC, 0x36363636u, cur_l);
            pipe_barrier(PIPE_ALL);
            for (uint32_t w = kw; w < 16u; ++w) DataCopy(gW[(uint64_t)w * stride_l], wC, cur_l);
            pipe_barrier(PIPE_ALL);
        }
        // Compute ipad_iv = Compress(SM3_IV, K^0x36) -> keep in S & store to gV[0..7]
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(S[i * SM3_MAX_L], SM3_IV[i], cur_l);
        pipe_barrier(PIPE_ALL);
        sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);
        for (uint32_t i = 0; i < 8u; ++i) xor_bcast_inplace_n(S[i * SM3_MAX_L], ivs[i * 64u], s0, cur_l);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < 8u; ++i) DataCopy(gV[(uint64_t)i * stride_l], S[i * SM3_MAX_L], cur_l);
        pipe_barrier(PIPE_ALL);

        // Step 3: Inner message blocks
        for (uint64_t b = 0; b < n_data_blks; ++b) {
            DataCopy(wD, gIdxDe, SM3_IO_M * 16u);
            uint32_t first_cnt = (cur_l < SM3_IO_M) ? cur_l : SM3_IO_M;
            sm3_load_uniform_chunk(wA, gmsg, base_m, b, n_data_blks, first_cnt, stride_blks, can_strided_dma);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            uint32_t q = 0u;
            for (uint32_t off = 0u; off < cur_l; off += SM3_IO_M, ++q) {
                uint32_t cnt = (cur_l - off < SM3_IO_M) ? (cur_l - off) : SM3_IO_M;
                uint32_t p = q & 1u, pn = p ^ 1u;
                uint32_t next_off = off + SM3_IO_M;
                if (next_off < cur_l) {
                    uint32_t ncnt = (cur_l - next_off < SM3_IO_M) ? (cur_l - next_off) : SM3_IO_M;
                    if (q >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
                    sm3_load_uniform_chunk(pn ? wB : wA, gmsg, base_m + next_off, b, n_data_blks, ncnt, stride_blks, can_strided_dma);
                    SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
                if (q >= 2u) WaitFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
                sm3_transpose_bswap_store_192_pp(p ? wB : wA, p ? s2 : wC, s0, s1, wD,
                                                 gW, stride_l, off, cnt,
                                                 (off + 2u * SM3_IO_M < cur_l), p ? EVENT_ID1 : EVENT_ID0,
                                                 (off + 2u * SM3_IO_M < cur_l), p ? EVENT_ID3 : EVENT_ID2);
            }
            pipe_barrier(PIPE_ALL);

            sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);
            sm3_dm_xor_l2_n(S, gV, stride_l, wA, wB, s0, cur_l, true);
        }

        // Step 4: Inner padding block
        sm3_run64_constW_n(S, W_pad, Wp_pad, s0, s1, s2, wA, wB, cur_l);
        sm3_dm_xor_l2_n(S, gV, stride_l, wA, wB, s0, cur_l, false);

        // Step 5: Outer block using gOpadV[0..7]
        for (uint32_t i = 0; i < 8u; ++i) DataCopy(gW[(uint64_t)i * stride_l], S[i * SM3_MAX_L], cur_l);
        Duplicate(wA, 0x80000000u, cur_l);
        Duplicate(wB, 0u, cur_l);
        Duplicate(wC, 768u, cur_l);
        pipe_barrier(PIPE_ALL);
        DataCopy(gW[(uint64_t)8u * stride_l], wA, cur_l);
        for (uint32_t i = 9u; i < 15u; ++i) DataCopy(gW[(uint64_t)i * stride_l], wB, cur_l);
        DataCopy(gW[(uint64_t)15u * stride_l], wC, cur_l);
        for (uint32_t i = 0; i < 8u; ++i) DataCopy(S[i * SM3_MAX_L], gOpadV[(uint64_t)i * stride_l], cur_l);
        pipe_barrier(PIPE_ALL);

        sm3_run64_l2_n(S, s0, s1, s2, wA, wB, wC, wD, gW, stride_l, cur_l);
        sm3_dm_xor_l2_n(S, gOpadV, stride_l, wA, wB, s0, cur_l, false);

        for (uint32_t i = 0; i < 8u; ++i) {
            bswap32_fast_inplace(S[i * SM3_MAX_L], s0, s1, cur_l);
        }
        sm3_store_digests_aos(S, wA, wB, idx_out, gout, base_m, cur_l);
    }

    if (blk == 0 && tail_start < n_msgs) {
        const __gm__ uint8_t* gkey_u8 = (const __gm__ uint8_t*)keys_gm;
        const __gm__ uint8_t* gmsg_u8 = (const __gm__ uint8_t*)msgs_gm;
        __gm__ uint8_t* gmac_u8 = (__gm__ uint8_t*)macs_gm;
        for (uint64_t m = tail_start; m < n_msgs; ++m) {
            sm3_hmac_one_gm(gkey_u8 + m * key_len, key_len, gmsg_u8 + m * msg_len, msg_len, gmac_u8 + m * 32ULL);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    }
}

extern "C" __global__ __aicore__ void k_sm3_hmac_var_cann(
    GM_ADDR keys_gm, GM_ADDR koffs_gm, GM_ADDR klens_gm,
    GM_ADDR msgs_gm, GM_ADDR moffs_gm, GM_ADDR mlens_gm,
    GM_ADDR macs_gm, uint64_t n_msgs, uint32_t shared_key_flag,
    uint32_t ip0, uint32_t ip1, uint32_t ip2, uint32_t ip3,
    uint32_t ip4, uint32_t ip5, uint32_t ip6, uint32_t ip7,
    uint32_t op0, uint32_t op1, uint32_t op2, uint32_t op3,
    uint32_t op4, uint32_t op5, uint32_t op6, uint32_t op7) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    const __gm__ uint8_t* gkeys  = (const __gm__ uint8_t*)keys_gm;
    const __gm__ uint64_t* gkoffs = (const __gm__ uint64_t*)koffs_gm;
    const __gm__ uint64_t* gklens = (const __gm__ uint64_t*)klens_gm;
    const __gm__ uint8_t* gmsgs  = (const __gm__ uint8_t*)msgs_gm;
    const __gm__ uint64_t* gmoffs = (const __gm__ uint64_t*)moffs_gm;
    const __gm__ uint64_t* gmlens = (const __gm__ uint64_t*)mlens_gm;
    __gm__ uint8_t* gmacs = (__gm__ uint8_t*)macs_gm;
    const uint32_t ipad_iv[8] = {ip0, ip1, ip2, ip3, ip4, ip5, ip6, ip7};
    const uint32_t opad_iv[8] = {op0, op1, op2, op3, op4, op5, op6, op7};
    // Process in pairs of 2 messages (2 x 32B = 64B cacheline!) so AIV cores NEVER share a scalar L1D cacheline!
    uint64_t n_pairs = (n_msgs + 1ULL) / 2ULL;
    for (uint64_t p = blk; p < n_pairs; p += bnum) {
        for (uint64_t k = 0ULL; k < 2ULL; ++k) {
            uint64_t m = p * 2ULL + k;
            if (m >= n_msgs) break;
            uint64_t mlen = gmlens[m];
            uint64_t moff = (mlen > 0) ? gmoffs[m] : 0ULL;
            if (shared_key_flag) {
                sm3_hmac_with_ivs_gm(ipad_iv, opad_iv, gmsgs + moff, mlen, gmacs + m * 32ULL);
            } else {
                uint64_t klen = gklens[m];
                uint64_t koff = (klen > 0) ? gkoffs[m] : 0ULL;
                sm3_hmac_one_gm(gkeys + koff, klen, gmsgs + moff, mlen, gmacs + m * 32ULL);
            }
        }
    }
    GlobalTensor<uint8_t> gmac_t;
    gmac_t.SetGlobalBuffer((__gm__ uint8_t*)macs_gm, n_msgs * 32ULL);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gmac_t);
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

void launch_sm3_compress_64b(const void* d_in64, void* d_out32, void* d_l2_ws,
                             uint64_t n_msgs, int n_cores, aclrtStream stream) {
    uint32_t blocks = 1u, stride_l = 64u;
    (void)sm3_l2_ws_bytes(n_msgs, n_cores, blocks, stride_l);
    k_sm3_compress_64b_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_in64), (uint8_t*)d_out32, (uint8_t*)d_l2_ws, n_msgs, stride_l);
}

void launch_sm3_multiblock_soa(const void* d_in_soa, void* d_out_soa, void* d_l2_ws,
                               uint32_t n_streams, uint32_t blocks_per_msg,
                               int n_cores, aclrtStream stream) {
    uint32_t blocks = 1u, stride_l = 64u;
    (void)sm3_l2_ws_bytes(n_streams, n_cores, blocks, stride_l);
    k_sm3_multiblock_soa_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_in_soa), (uint8_t*)d_out_soa, (uint8_t*)d_l2_ws,
        n_streams, blocks_per_msg, stride_l);
}

void launch_sm3_uniform_msg(const void* d_msgs, void* d_digests32, void* d_l2_ws,
                            uint64_t n_msgs, uint64_t msg_len,
                            int n_cores, aclrtStream stream) {
    uint32_t blocks = 1u, stride_l = 64u;
    (void)sm3_l2_ws_bytes(n_msgs, n_cores, blocks, stride_l);
    k_sm3_uniform_msg_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_msgs), (uint8_t*)d_digests32, (uint8_t*)d_l2_ws,
        n_msgs, msg_len, stride_l);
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

void launch_sm3_hmac_shared_uniform(const void* d_msgs, void* d_macs32, void* d_l2_ws,
                                    uint64_t n_msgs, uint64_t msg_len,
                                    const uint32_t ipad_iv[8], const uint32_t opad_iv[8],
                                    int n_cores, aclrtStream stream) {
    uint32_t blocks = 1u, stride_l = 64u;
    (void)sm3_l2_ws_bytes(n_msgs, n_cores, blocks, stride_l);
    k_sm3_hmac_shared_uniform_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_msgs), (uint8_t*)d_macs32, (uint8_t*)d_l2_ws,
        n_msgs, msg_len, stride_l,
        ipad_iv[0], ipad_iv[1], ipad_iv[2], ipad_iv[3], ipad_iv[4], ipad_iv[5], ipad_iv[6], ipad_iv[7],
        opad_iv[0], opad_iv[1], opad_iv[2], opad_iv[3], opad_iv[4], opad_iv[5], opad_iv[6], opad_iv[7]);
}

void launch_sm3_hmac_multikey_uniform(const void* d_keys, const void* d_msgs, void* d_macs32, void* d_l2_ws,
                                      uint64_t n_msgs, uint64_t key_len, uint64_t msg_len,
                                      int n_cores, aclrtStream stream) {
    uint32_t blocks = 1u, stride_l = 64u;
    (void)sm3_l2_ws_bytes(n_msgs, n_cores, blocks, stride_l);
    k_sm3_hmac_multikey_uniform_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_keys), (uint8_t*)const_cast<void*>(d_msgs),
        (uint8_t*)d_macs32, (uint8_t*)d_l2_ws, n_msgs, key_len, msg_len, stride_l);
}

void launch_sm3_hmac_var(const void* d_keys, const void* d_koffs, const void* d_klens,
                         const void* d_msgs, const void* d_moffs, const void* d_mlens,
                         void* d_macs32, uint64_t n_msgs, uint32_t shared_key_flag,
                         const uint32_t ipad_iv[8], const uint32_t opad_iv[8],
                         int n_cores, aclrtStream stream) {
    uint32_t blocks = (n_msgs < (uint64_t)n_cores) ? (uint32_t)(n_msgs ? n_msgs : 1) : (uint32_t)n_cores;
    k_sm3_hmac_var_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_keys), (uint8_t*)const_cast<void*>(d_koffs), (uint8_t*)const_cast<void*>(d_klens),
        (uint8_t*)const_cast<void*>(d_msgs), (uint8_t*)const_cast<void*>(d_moffs), (uint8_t*)const_cast<void*>(d_mlens),
        (uint8_t*)d_macs32, n_msgs, shared_key_flag,
        ipad_iv[0], ipad_iv[1], ipad_iv[2], ipad_iv[3], ipad_iv[4], ipad_iv[5], ipad_iv[6], ipad_iv[7],
        opad_iv[0], opad_iv[1], opad_iv[2], opad_iv[3], opad_iv[4], opad_iv[5], opad_iv[6], opad_iv[7]);
}

void launch_sm3_fill_random(void* d_buf, uint64_t n_u32, uint32_t seed, int n_cores, aclrtStream stream) {
    k_sm3_fill_random_cann<<<(uint32_t)n_cores, nullptr, stream>>>((uint8_t*)d_buf, n_u32, seed);
}

} // namespace cann_impl
} // namespace sm3
} // namespace guomi
#endif
