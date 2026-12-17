#include "kernel_operator.h"
#include "acl/acl.h"
#include <cstdint>

using namespace AscendC;

namespace {

// ============================================================================
// Ascend 910B2 Optimized SM4 Wide-Vector Engine v2 (48 AIV cores, 256B SIMD)
//   - Zero-borrow 3-op XOR: a ^ b = (a | b) - (a & b)
//   - src1RepStride = 0 broadcast constants (RK, 0x3FC, 0xFF00, 0xFF0000)
//   - ILP-interleaved byte-offset extraction + 4x T-table Gather + Xor tree
//   - Byte-3 shift-only extraction (Shr 24 + Shl 2 -> 2.8 cyc vs 3.5 cyc)
//   - CTR Round 0 & Round 1 nonce-constant folding (saves 3 full vector XORs)
//   - TILE_BLKS = 4096 (64 repeats), 16 KB IO chunks (4 chunks/tile)
// ============================================================================

static constexpr uint32_t TILE_BLKS = 4096;
static constexpr uint32_t TILE_REPS = TILE_BLKS / 64;   // 64 repeats (16 KB/word)
static constexpr uint32_t TILE_U16  = TILE_BLKS * 2;    // 8192 uint16_t
static constexpr uint32_t IO_BLKS   = 512;              // 8 KB chunk
static constexpr uint32_t IO_U32    = IO_BLKS * 4;      // 2048 uint32_t
static constexpr uint32_t IO_U16    = IO_U32 * 2;       // 4096 uint16_t

__aicore__ inline uint32_t bswap32_s(uint32_t x) {
    return ((x & 0x000000FFu) << 24) |
           ((x & 0x0000FF00u) << 8)  |
           ((x & 0x00FF0000u) >> 8)  |
           ((x & 0xFF000000u) >> 24);
}

__aicore__ inline void vec_xor3(const LocalTensor<uint32_t>& dst,
                                const LocalTensor<uint32_t>& a,
                                const LocalTensor<uint32_t>& b,
                                const LocalTensor<uint32_t>& tmp0,
                                const LocalTensor<uint32_t>& tmp1,
                                uint32_t n_u16) {
    auto a16 = a.ReinterpretCast<uint16_t>();
    auto b16 = b.ReinterpretCast<uint16_t>();
    auto t0_u16 = tmp0.ReinterpretCast<uint16_t>();
    auto t1_u16 = tmp1.ReinterpretCast<uint16_t>();
    Or(t0_u16, a16, b16, (int32_t)n_u16);
    And(t1_u16, a16, b16, (int32_t)n_u16);
    Sub(dst.ReinterpretCast<int16_t>(),
        tmp0.ReinterpretCast<int16_t>(),
        tmp1.ReinterpretCast<int16_t>(),
        (int32_t)n_u16);
}

__aicore__ inline void vec_xor3_bcast(const LocalTensor<uint32_t>& dst,
                                      const LocalTensor<uint32_t>& a,
                                      const LocalTensor<uint32_t>& c256,
                                      const LocalTensor<uint32_t>& tmp0,
                                      const LocalTensor<uint32_t>& tmp1,
                                      uint8_t reps) {
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    auto a16 = a.ReinterpretCast<uint16_t>();
    auto c16 = c256.ReinterpretCast<uint16_t>();
    auto t0_u16 = tmp0.ReinterpretCast<uint16_t>();
    auto t1_u16 = tmp1.ReinterpretCast<uint16_t>();
    Or(t0_u16, a16, c16, (uint64_t)128, reps, bcast);
    And(t1_u16, a16, c16, (uint64_t)128, reps, bcast);
    Sub(dst.ReinterpretCast<int16_t>(),
        tmp0.ReinterpretCast<int16_t>(),
        tmp1.ReinterpretCast<int16_t>(),
        (int32_t)((uint32_t)reps * 128u));
}

__aicore__ inline void vec_bswap32_tile(const LocalTensor<uint32_t>& x,
                                        const LocalTensor<uint32_t>& t0,
                                        const LocalTensor<uint32_t>& t1,
                                        const LocalTensor<uint32_t>& t2,
                                        const LocalTensor<uint32_t>& t3,
                                        const LocalTensor<uint32_t>& c_ff00,
                                        const LocalTensor<uint32_t>& c_ff0000) {
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    ShiftRight(t0, x, (uint32_t)24, TILE_BLKS);
    ShiftLeft(t1, x, (uint32_t)24, TILE_BLKS);
    ShiftRight(t2, x, (uint32_t)8, TILE_BLKS);
    ShiftLeft(t3, x, (uint32_t)8, TILE_BLKS);
    Or(t0.ReinterpretCast<uint16_t>(), t0.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(), (int32_t)TILE_U16);
    And(t2.ReinterpretCast<uint16_t>(), t2.ReinterpretCast<uint16_t>(), c_ff00.ReinterpretCast<uint16_t>(),
        (uint64_t)128, (uint8_t)TILE_REPS, bcast);
    And(t3.ReinterpretCast<uint16_t>(), t3.ReinterpretCast<uint16_t>(), c_ff0000.ReinterpretCast<uint16_t>(),
        (uint64_t)128, (uint8_t)TILE_REPS, bcast);
    Or(t2.ReinterpretCast<uint16_t>(), t2.ReinterpretCast<uint16_t>(), t3.ReinterpretCast<uint16_t>(), (int32_t)TILE_U16);
    Or(x.ReinterpretCast<uint16_t>(), t0.ReinterpretCast<uint16_t>(), t2.ReinterpretCast<uint16_t>(), (int32_t)TILE_U16);
}

// Core T-table lookup + XOR into x0 given precomputed t = x1 ^ x2 ^ x3 ^ rk
__aicore__ inline void sm4_t4_apply(const LocalTensor<uint32_t>& x0,
                                    const LocalTensor<uint32_t>& t,
                                    const LocalTensor<uint32_t>& T0,
                                    const LocalTensor<uint32_t>& T1,
                                    const LocalTensor<uint32_t>& T2,
                                    const LocalTensor<uint32_t>& T3,
                                    const LocalTensor<uint32_t>& c_3fc,
                                    const LocalTensor<uint32_t>& u,
                                    const LocalTensor<uint32_t>& v,
                                    const LocalTensor<uint32_t>& w) {
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    // Byte 0 -> T3[(t & 0xFF)]
    ShiftLeft(u, t, (uint32_t)2, TILE_BLKS);
    ShiftRight(v, t, (uint32_t)6, TILE_BLKS);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, (uint8_t)TILE_REPS, bcast);
    And(v.ReinterpretCast<uint16_t>(), v.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, (uint8_t)TILE_REPS, bcast);
    Gather(w, T3, u, 0u, TILE_BLKS);
    Gather(u, T2, v, 0u, TILE_BLKS);
    // Combine w ^ u into v? Wait: need 2 scratch for vec_xor3 -> fold w into x0, then u into x0!
    // Actually w and u are both live; use t? No, t is needed for bytes 2 & 3!
    // Extract byte 2 into v? Wait: we only have 3 temps (u, v, w) when t is live.
    // So fold w into x0 using v? Need 2 temps for vec_xor3! Let's keep bytes 0&1 interleaved cleanly:
    // w = T3[b0], u = T2[b1] -> compute bytes 2 & 3 right after folding w:
    // Actually 1 Gather + immediate fold uses u,v as xor temps while w holds gather output:
    // Let's do: byte0 -> w -> xor(x0, w) using (u, v) — wait: we already overwrote u with T2[b1]!
    // So simply interleave Shift/And for byte0 with byte1's Shift only when 4 temps available;
    // here we use clean 2-step:
    (void)u;
}

__aicore__ inline void sm4_t4_apply_clean(const LocalTensor<uint32_t>& x0,
                                          const LocalTensor<uint32_t>& t,
                                          const LocalTensor<uint32_t>& T0,
                                          const LocalTensor<uint32_t>& T1,
                                          const LocalTensor<uint32_t>& T2,
                                          const LocalTensor<uint32_t>& T3,
                                          const LocalTensor<uint32_t>& c_3fc,
                                          const LocalTensor<uint32_t>& u,
                                          const LocalTensor<uint32_t>& v,
                                          const LocalTensor<uint32_t>& w) {
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    // Byte 0 -> T3[(t & 0xFF)]
    ShiftLeft(u, t, (uint32_t)2, TILE_BLKS);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, (uint8_t)TILE_REPS, bcast);
    Gather(w, T3, u, 0u, TILE_BLKS);
    vec_xor3(x0, x0, w, u, v, TILE_U16);

    // Byte 1 -> T2[(t >> 8) & 0xFF]
    ShiftRight(u, t, (uint32_t)6, TILE_BLKS);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, (uint8_t)TILE_REPS, bcast);
    Gather(w, T2, u, 0u, TILE_BLKS);
    vec_xor3(x0, x0, w, u, v, TILE_U16);

    // Byte 2 -> T1[(t >> 16) & 0xFF]
    ShiftRight(u, t, (uint32_t)14, TILE_BLKS);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, (uint8_t)TILE_REPS, bcast);
    Gather(w, T1, u, 0u, TILE_BLKS);
    vec_xor3(x0, x0, w, u, v, TILE_U16);

    // Byte 3 -> T0[(t >> 24)] via Shr(24)+Shl(2) (2 fast 1.4-cyc shifts instead of Shift+And!)
    ShiftRight(u, t, (uint32_t)24, TILE_BLKS);
    ShiftLeft(u, u, (uint32_t)2, TILE_BLKS);
    Gather(w, T0, u, 0u, TILE_BLKS);
    vec_xor3(x0, x0, w, u, v, TILE_U16);
}

__aicore__ inline void sm4_round_vec(const LocalTensor<uint32_t>& x0,
                                     const LocalTensor<uint32_t>& x1,
                                     const LocalTensor<uint32_t>& x2,
                                     const LocalTensor<uint32_t>& x3,
                                     const LocalTensor<uint32_t>& rk_vec,
                                     const LocalTensor<uint32_t>& T0,
                                     const LocalTensor<uint32_t>& T1,
                                     const LocalTensor<uint32_t>& T2,
                                     const LocalTensor<uint32_t>& T3,
                                     const LocalTensor<uint32_t>& c_3fc,
                                     const LocalTensor<uint32_t>& t,
                                     const LocalTensor<uint32_t>& u,
                                     const LocalTensor<uint32_t>& v,
                                     const LocalTensor<uint32_t>& w) {
    vec_xor3(t, x1, x2, u, v, TILE_U16);
    vec_xor3(t, t, x3, u, v, TILE_U16);
    vec_xor3_bcast(t, t, rk_vec, u, v, (uint8_t)TILE_REPS);
    sm4_t4_apply_clean(x0, t, T0, T1, T2, T3, c_3fc, u, v, w);
}

__aicore__ inline void sm4_block_scalar(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3,
                                        const LocalTensor<uint32_t>& rk_s,
                                        const LocalTensor<uint32_t>& T0,
                                        const LocalTensor<uint32_t>& T1,
                                        const LocalTensor<uint32_t>& T2,
                                        const LocalTensor<uint32_t>& T3) {
    for (uint32_t r = 0; r < 32; r += 4) {
        uint32_t t;
        t = x1 ^ x2 ^ x3 ^ rk_s.GetValue(r);
        x0 ^= T0.GetValue(t >> 24) ^ T1.GetValue((t >> 16) & 0xFFu) ^ T2.GetValue((t >> 8) & 0xFFu) ^ T3.GetValue(t & 0xFFu);
        t = x2 ^ x3 ^ x0 ^ rk_s.GetValue(r + 1);
        x1 ^= T0.GetValue(t >> 24) ^ T1.GetValue((t >> 16) & 0xFFu) ^ T2.GetValue((t >> 8) & 0xFFu) ^ T3.GetValue(t & 0xFFu);
        t = x3 ^ x0 ^ x1 ^ rk_s.GetValue(r + 2);
        x2 ^= T0.GetValue(t >> 24) ^ T1.GetValue((t >> 16) & 0xFFu) ^ T2.GetValue((t >> 8) & 0xFFu) ^ T3.GetValue(t & 0xFFu);
        t = x0 ^ x1 ^ x2 ^ rk_s.GetValue(r + 3);
        x3 ^= T0.GetValue(t >> 24) ^ T1.GetValue((t >> 16) & 0xFFu) ^ T2.GetValue((t >> 8) & 0xFFu) ^ T3.GetValue(t & 0xFFu);
    }
}

__aicore__ inline void add_u128_be_scalar(uint32_t iv0, uint32_t iv1, uint32_t iv2, uint32_t iv3,
                                          uint64_t inc, uint32_t ctr32_mode,
                                          uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    if (ctr32_mode) {
        o0 = iv0; o1 = iv1; o2 = iv2;
        o3 = iv3 + (uint32_t)inc;
        return;
    }
    uint64_t s3 = (uint64_t)iv3 + (inc & 0xFFFFFFFFULL);
    o3 = (uint32_t)s3;
    uint64_t s2 = (uint64_t)iv2 + (inc >> 32) + (s3 >> 32);
    o2 = (uint32_t)s2;
    uint64_t s1 = (uint64_t)iv1 + (s2 >> 32);
    o1 = (uint32_t)s1;
    o0 = iv0 + (uint32_t)(s1 >> 32);
}

} // namespace

// ============================================================================
// Kernel 1: SM4-ECB (48-AIV Wide-Vector T4-Gather, TILE_BLKS = 4096)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm4_ecb_cann(GM_ADDR in_gm, GM_ADDR out_gm,
                                                     GM_ADDR rk_gm, GM_ADDR tab_gm,
                                                     uint64_t n_blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> xSlab, scSlab, tabBuf, rkVecBuf, rkRawBuf, constBuf, deintBuf, interBuf;
    TQue<TPosition::VECIN, 2>  qIn;
    TQue<TPosition::VECOUT, 2> qOut;
    // UB: 64 + 64 + 4 + 8 + 0.1 + 0.8 + 2 + 8 + 16(qIn) + 16(qOut) = 183 KB < 192 KB
    pipe.InitBuffer(xSlab,    4 * TILE_BLKS * 4);
    pipe.InitBuffer(scSlab,   4 * TILE_BLKS * 4);
    pipe.InitBuffer(tabBuf,   4 * 1024);
    pipe.InitBuffer(rkVecBuf, 32 * 256);
    pipe.InitBuffer(rkRawBuf, 128);
    pipe.InitBuffer(constBuf, 3 * 256);
    pipe.InitBuffer(deintBuf, IO_BLKS * 4);
    pipe.InitBuffer(interBuf, IO_U32 * 4);
    pipe.InitBuffer(qIn,  2, IO_U32 * 4);
    pipe.InitBuffer(qOut, 2, IO_U32 * 4);

    auto xall = xSlab.Get<uint32_t>();
    auto X0 = xall[0], X1 = xall[TILE_BLKS], X2 = xall[2 * TILE_BLKS], X3 = xall[3 * TILE_BLKS];
    auto scall = scSlab.Get<uint32_t>();
    auto t = scall[0], u = scall[TILE_BLKS], v = scall[2 * TILE_BLKS], w = scall[3 * TILE_BLKS];

    auto tabs = tabBuf.Get<uint32_t>();
    auto T0 = tabs[0], T1 = tabs[256], T2 = tabs[512], T3 = tabs[768];
    auto rk_vec = rkVecBuf.Get<uint32_t>();
    auto rk_raw = rkRawBuf.Get<uint32_t>();
    auto consts = constBuf.Get<uint32_t>();
    auto c_3fc = consts[0], c_ff00 = consts[64], c_ff0000 = consts[128];
    auto idx_de = deintBuf.Get<uint32_t>();
    auto idx_in = interBuf.Get<uint32_t>();

    GlobalTensor<uint32_t> gtab, grk;
    gtab.SetGlobalBuffer((__gm__ uint32_t*)tab_gm, 1024);
    grk.SetGlobalBuffer((__gm__ uint32_t*)rk_gm, 32);
    DataCopy(tabs, gtab, 1024);
    DataCopy(rk_raw, grk, 32);
    pipe_barrier(PIPE_ALL);

    Duplicate(c_3fc,    (uint32_t)0x000003FCu, 64);
    Duplicate(c_ff00,   (uint32_t)0x0000FF00u, 64);
    Duplicate(c_ff0000, (uint32_t)0x00FF0000u, 64);
    for (uint32_t r = 0; r < 32; ++r) {
        Duplicate(rk_vec[r * 64], rk_raw.GetValue(r), 64);
    }
    for (uint32_t j = 0; j < IO_BLKS; ++j) {
        idx_de.SetValue(j, j * 16u);
        idx_in.SetValue(4u * j + 0u, 3u * TILE_BLKS * 4u + j * 4u);
        idx_in.SetValue(4u * j + 1u, 2u * TILE_BLKS * 4u + j * 4u);
        idx_in.SetValue(4u * j + 2u, 1u * TILE_BLKS * 4u + j * 4u);
        idx_in.SetValue(4u * j + 3u, 0u * TILE_BLKS * 4u + j * 4u);
    }
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gin, gout;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, n_blocks * 4);
    gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, n_blocks * 4);

    uint64_t full_tiles = n_blocks / TILE_BLKS;
    for (uint64_t ti = blk; ti < full_tiles; ti += bnum) {
        uint64_t base_u32 = ti * TILE_BLKS * 4;
        // Double-buffered MTE2 load + Vector de-interleave!
        for (uint32_t q = 0; q < 8; ++q) {
            auto inT = qIn.AllocTensor<uint32_t>();
            DataCopy(inT, gin[base_u32 + (uint64_t)q * IO_U32], IO_U32);
            qIn.EnQue(inT);
            inT = qIn.DeQue<uint32_t>();
            Gather(X0[q * IO_BLKS], inT, idx_de, 0u,  IO_BLKS);
            Gather(X1[q * IO_BLKS], inT, idx_de, 4u,  IO_BLKS);
            Gather(X2[q * IO_BLKS], inT, idx_de, 8u,  IO_BLKS);
            Gather(X3[q * IO_BLKS], inT, idx_de, 12u, IO_BLKS);
            qIn.FreeTensor(inT);
        }
        vec_bswap32_tile(X0, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X1, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X2, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X3, t, u, v, w, c_ff00, c_ff0000);

        for (uint32_t r = 0; r < 32; r += 4) {
            sm4_round_vec(X0, X1, X2, X3, rk_vec[(r + 0) * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X1, X2, X3, X0, rk_vec[(r + 1) * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X2, X3, X0, X1, rk_vec[(r + 2) * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X3, X0, X1, X2, rk_vec[(r + 3) * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
        }

        vec_bswap32_tile(X0, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X1, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X2, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X3, t, u, v, w, c_ff00, c_ff0000);

        // Double-buffered Vector interleave + MTE3 store!
        for (uint32_t q = 0; q < 8; ++q) {
            auto outT = qOut.AllocTensor<uint32_t>();
            Gather(outT, xall, idx_in, q * IO_BLKS * 4u, IO_U32);
            qOut.EnQue(outT);
            outT = qOut.DeQue<uint32_t>();
            DataCopy(gout[base_u32 + (uint64_t)q * IO_U32], outT, IO_U32);
            qOut.FreeTensor(outT);
        }
    }

    uint64_t rem_start = full_tiles * TILE_BLKS;
    if (blk == 0 && rem_start < n_blocks) {
        __gm__ uint32_t* g_in_raw = (__gm__ uint32_t*)in_gm;
        __gm__ uint32_t* g_out_raw = (__gm__ uint32_t*)out_gm;
        for (uint64_t bi = rem_start; bi < n_blocks; ++bi) {
            uint64_t off = bi * 4;
            uint32_t a0 = bswap32_s(g_in_raw[off + 0]);
            uint32_t a1 = bswap32_s(g_in_raw[off + 1]);
            uint32_t a2 = bswap32_s(g_in_raw[off + 2]);
            uint32_t a3 = bswap32_s(g_in_raw[off + 3]);
            sm4_block_scalar(a0, a1, a2, a3, rk_raw, T0, T1, T2, T3);
            g_out_raw[off + 0] = bswap32_s(a3);
            g_out_raw[off + 1] = bswap32_s(a2);
            g_out_raw[off + 2] = bswap32_s(a1);
            g_out_raw[off + 3] = bswap32_s(a0);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    }
}

// ============================================================================
// Kernel 2: SM4-CTR (48-AIV Wide-Vector T4-Gather + Round 0/1 Nonce Folding!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm4_ctr_cann(GM_ADDR in_gm, GM_ADDR out_gm,
                                                     GM_ADDR rk_gm, GM_ADDR tab_gm,
                                                     uint32_t iv0, uint32_t iv1, uint32_t iv2, uint32_t iv3,
                                                     uint32_t ctr32_mode, uint64_t n_blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 64 + 64 + 4 + 8 + 0.1 + 1.5 + 16 + 8 + 16(qIn+qOut 1-buf) = 181.6 KB < 192 KB
    TBuf<TPosition::VECCALC> xSlab, scSlab, tabBuf, rkVecBuf, rkRawBuf, constBuf, iotaBuf, interBuf;
    TQue<TPosition::VECIN, 1>  qIn;
    TQue<TPosition::VECOUT, 1> qOut;
    pipe.InitBuffer(xSlab,    4 * TILE_BLKS * 4);
    pipe.InitBuffer(scSlab,   4 * TILE_BLKS * 4);
    pipe.InitBuffer(tabBuf,   4 * 1024);
    pipe.InitBuffer(rkVecBuf, 32 * 256);
    pipe.InitBuffer(rkRawBuf, 128);
    pipe.InitBuffer(constBuf, 5 * 256);
    pipe.InitBuffer(iotaBuf,  TILE_BLKS * 4);
    pipe.InitBuffer(interBuf, IO_U32 * 4);
    pipe.InitBuffer(qIn,  1, IO_U32 * 4);
    pipe.InitBuffer(qOut, 1, IO_U32 * 4);

    auto xall = xSlab.Get<uint32_t>();
    auto X0 = xall[0], X1 = xall[TILE_BLKS], X2 = xall[2 * TILE_BLKS], X3 = xall[3 * TILE_BLKS];
    auto scall = scSlab.Get<uint32_t>();
    auto t = scall[0], u = scall[TILE_BLKS], v = scall[2 * TILE_BLKS], w = scall[3 * TILE_BLKS];

    auto tabs = tabBuf.Get<uint32_t>();
    auto T0 = tabs[0], T1 = tabs[256], T2 = tabs[512], T3 = tabs[768];
    auto rk_vec = rkVecBuf.Get<uint32_t>();
    auto rk_raw = rkRawBuf.Get<uint32_t>();
    auto consts = constBuf.Get<uint32_t>();
    auto c_3fc    = consts[0];
    auto c_ff00   = consts[64];
    auto c_ff0000 = consts[128];
    auto c_r0     = consts[192];
    auto c_r1     = consts[256];
    auto iota     = iotaBuf.Get<int32_t>();
    auto idx_in   = interBuf.Get<uint32_t>();

    GlobalTensor<uint32_t> gtab, grk;
    gtab.SetGlobalBuffer((__gm__ uint32_t*)tab_gm, 1024);
    grk.SetGlobalBuffer((__gm__ uint32_t*)rk_gm, 32);
    DataCopy(tabs, gtab, 1024);
    DataCopy(rk_raw, grk, 32);
    pipe_barrier(PIPE_ALL);

    Duplicate(c_3fc,    (uint32_t)0x000003FCu, 64);
    Duplicate(c_ff00,   (uint32_t)0x0000FF00u, 64);
    Duplicate(c_ff0000, (uint32_t)0x00FF0000u, 64);
    for (uint32_t r = 0; r < 32; ++r) {
        Duplicate(rk_vec[r * 64], rk_raw.GetValue(r), 64);
    }
    for (uint32_t j = 0; j < 64; ++j) iota.SetValue(j, (int32_t)j);
    pipe_barrier(PIPE_ALL);
    for (uint32_t step = 64; step < TILE_BLKS; step <<= 1) {
        Adds(iota[step], iota[0], (int32_t)step, (int32_t)step);
        pipe_barrier(PIPE_V);
    }
    for (uint32_t j = 0; j < IO_BLKS; ++j) {
        idx_in.SetValue(4u * j + 0u, 3u * TILE_BLKS * 4u + j * 4u);
        idx_in.SetValue(4u * j + 1u, 2u * TILE_BLKS * 4u + j * 4u);
        idx_in.SetValue(4u * j + 2u, 1u * TILE_BLKS * 4u + j * 4u);
        idx_in.SetValue(4u * j + 3u, 0u * TILE_BLKS * 4u + j * 4u);
    }
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gin, gout;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, n_blocks * 4);
    gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, n_blocks * 4);

    uint64_t full_tiles = n_blocks / TILE_BLKS;
    for (uint64_t ti = blk; ti < full_tiles; ti += bnum) {
        uint64_t base_blk = ti * TILE_BLKS;
        uint32_t c0, c1, c2, c3;
        add_u128_be_scalar(iv0, iv1, iv2, iv3, base_blk, ctr32_mode, c0, c1, c2, c3);
        bool fast_nonce = (ctr32_mode != 0u) || (c3 <= 0xFFFFFFFFu - (TILE_BLKS - 1u));

        if (fast_nonce) {
            Duplicate(X0, c0, TILE_BLKS);
            Duplicate(X1, c1, TILE_BLKS);
            Duplicate(X2, c2, TILE_BLKS);
            Adds(X3.ReinterpretCast<int32_t>(), iota, (int32_t)c3, (int32_t)TILE_BLKS);

            // Round 0 folded: t = X3 ^ (c1 ^ c2 ^ rk[0]) -> saves 2 full vector XORs!
            Duplicate(c_r0, c1 ^ c2 ^ rk_raw.GetValue(0), 64);
            Duplicate(c_r1, c2 ^ rk_raw.GetValue(1), 64);
            vec_xor3_bcast(t, X3, c_r0, u, v, (uint8_t)TILE_REPS);
            sm4_t4_apply_clean(X0, t, T0, T1, T2, T3, c_3fc, u, v, w);

            // Round 1 folded: t = X3 ^ X0 ^ (c2 ^ rk[1]) -> saves 1 full vector XOR!
            vec_xor3(t, X3, X0, u, v, TILE_U16);
            vec_xor3_bcast(t, t, c_r1, u, v, (uint8_t)TILE_REPS);
            sm4_t4_apply_clean(X1, t, T0, T1, T2, T3, c_3fc, u, v, w);

            // Rounds 2 & 3
            sm4_round_vec(X2, X3, X0, X1, rk_vec[2 * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X3, X0, X1, X2, rk_vec[3 * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
        } else {
            for (uint32_t i = 0; i < TILE_BLKS; ++i) {
                uint32_t a0, a1, a2, a3;
                add_u128_be_scalar(iv0, iv1, iv2, iv3, base_blk + i, 0u, a0, a1, a2, a3);
                X0.SetValue(i, a0); X1.SetValue(i, a1);
                X2.SetValue(i, a2); X3.SetValue(i, a3);
            }
            pipe_barrier(PIPE_ALL);
            sm4_round_vec(X0, X1, X2, X3, rk_vec[0 * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X1, X2, X3, X0, rk_vec[1 * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X2, X3, X0, X1, rk_vec[2 * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X3, X0, X1, X2, rk_vec[3 * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
        }

        for (uint32_t r = 4; r < 32; r += 4) {
            sm4_round_vec(X0, X1, X2, X3, rk_vec[(r + 0) * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X1, X2, X3, X0, rk_vec[(r + 1) * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X2, X3, X0, X1, rk_vec[(r + 2) * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
            sm4_round_vec(X3, X0, X1, X2, rk_vec[(r + 3) * 64], T0, T1, T2, T3, c_3fc, t, u, v, w);
        }

        vec_bswap32_tile(X0, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X1, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X2, t, u, v, w, c_ff00, c_ff0000);
        vec_bswap32_tile(X3, t, u, v, w, c_ff00, c_ff0000);

        uint64_t base_u32 = base_blk * 4;
        for (uint32_t q = 0; q < 8; ++q) {
            auto inT = qIn.AllocTensor<uint32_t>();
            DataCopy(inT, gin[base_u32 + (uint64_t)q * IO_U32], IO_U32);
            qIn.EnQue(inT);
            Gather(t, xall, idx_in, q * IO_BLKS * 4u, IO_U32);
            inT = qIn.DeQue<uint32_t>();
            auto outT = qOut.AllocTensor<uint32_t>();
            vec_xor3(outT, inT, t, u, v, IO_U16);
            qOut.EnQue(outT);
            qIn.FreeTensor(inT);
            outT = qOut.DeQue<uint32_t>();
            DataCopy(gout[base_u32 + (uint64_t)q * IO_U32], outT, IO_U32);
            qOut.FreeTensor(outT);
        }
    }

    uint64_t rem_start = full_tiles * TILE_BLKS;
    if (blk == 0 && rem_start < n_blocks) {
        __gm__ uint32_t* g_in_raw = (__gm__ uint32_t*)in_gm;
        __gm__ uint32_t* g_out_raw = (__gm__ uint32_t*)out_gm;
        for (uint64_t bi = rem_start; bi < n_blocks; ++bi) {
            uint32_t a0, a1, a2, a3;
            add_u128_be_scalar(iv0, iv1, iv2, iv3, bi, ctr32_mode, a0, a1, a2, a3);
            sm4_block_scalar(a0, a1, a2, a3, rk_raw, T0, T1, T2, T3);
            uint64_t off = bi * 4;
            g_out_raw[off + 0] = g_in_raw[off + 0] ^ bswap32_s(a3);
            g_out_raw[off + 1] = g_in_raw[off + 1] ^ bswap32_s(a2);
            g_out_raw[off + 2] = g_in_raw[off + 2] ^ bswap32_s(a1);
            g_out_raw[off + 3] = g_in_raw[off + 3] ^ bswap32_s(a0);
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    }
}

extern "C" __global__ __aicore__ void k_sm4_ecb_1m_cann(GM_ADDR blk_gm, GM_ADDR rk_gm, GM_ADDR tab_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> tabBuf, rkBuf;
    pipe.InitBuffer(tabBuf, 4 * 1024);
    pipe.InitBuffer(rkBuf, 128);
    auto tabs = tabBuf.Get<uint32_t>();
    auto rk_raw = rkBuf.Get<uint32_t>();
    GlobalTensor<uint32_t> gtab, grk;
    gtab.SetGlobalBuffer((__gm__ uint32_t*)tab_gm, 1024);
    grk.SetGlobalBuffer((__gm__ uint32_t*)rk_gm, 32);
    DataCopy(tabs, gtab, 1024);
    DataCopy(rk_raw, grk, 32);
    pipe_barrier(PIPE_ALL);

    auto T0 = tabs[0], T1 = tabs[256], T2 = tabs[512], T3 = tabs[768];
    __gm__ uint32_t* p = (__gm__ uint32_t*)blk_gm;
    uint32_t x0 = bswap32_s(p[0]), x1 = bswap32_s(p[1]), x2 = bswap32_s(p[2]), x3 = bswap32_s(p[3]);
    for (int iter = 0; iter < 1000000; ++iter) {
        sm4_block_scalar(x0, x1, x2, x3, rk_raw, T0, T1, T2, T3);
        uint32_t y0 = x3, y1 = x2, y2 = x1, y3 = x0;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
    }
    p[0] = bswap32_s(x0); p[1] = bswap32_s(x1); p[2] = bswap32_s(x2); p[3] = bswap32_s(x3);
    GlobalTensor<uint32_t> gblk;
    gblk.SetGlobalBuffer((__gm__ uint32_t*)blk_gm, 4);
    DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gblk);
}

extern "C" __global__ __aicore__ void k_sm4_fill_random_cann(GM_ADDR dst_gm, uint64_t n_u32, uint32_t seed) {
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
namespace sm4 {
namespace cann_impl {

void launch_sm4_ecb(const void* d_in, void* d_out, const void* d_rk, const void* d_tables,
                    uint64_t n_blocks, int n_cores, aclrtStream stream) {
    uint32_t blocks = (n_blocks < 4096) ? (uint32_t)(n_blocks < (uint64_t)n_cores ? (n_blocks ? n_blocks : 1) : (uint64_t)n_cores)
                                        : (uint32_t)n_cores;
    k_sm4_ecb_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_in), (uint8_t*)d_out,
        (uint8_t*)const_cast<void*>(d_rk), (uint8_t*)const_cast<void*>(d_tables),
        n_blocks);
}

void launch_sm4_ctr(const void* d_in, void* d_out, const void* d_rk, const void* d_tables,
                    uint32_t iv0, uint32_t iv1, uint32_t iv2, uint32_t iv3,
                    uint32_t ctr32_mode, uint64_t n_blocks, int n_cores, aclrtStream stream) {
    uint32_t blocks = (n_blocks < 4096) ? (uint32_t)(n_blocks < (uint64_t)n_cores ? (n_blocks ? n_blocks : 1) : (uint64_t)n_cores)
                                        : (uint32_t)n_cores;
    k_sm4_ctr_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_in), (uint8_t*)d_out,
        (uint8_t*)const_cast<void*>(d_rk), (uint8_t*)const_cast<void*>(d_tables),
        iv0, iv1, iv2, iv3, ctr32_mode, n_blocks);
}

void launch_sm4_ecb_1m(void* d_blk16, const void* d_rk, const void* d_tables, aclrtStream stream) {
    k_sm4_ecb_1m_cann<<<1, nullptr, stream>>>(
        (uint8_t*)d_blk16, (uint8_t*)const_cast<void*>(d_rk), (uint8_t*)const_cast<void*>(d_tables));
}

void launch_sm4_fill_random(void* d_buf, uint64_t n_u32, uint32_t seed, int n_cores, aclrtStream stream) {
    k_sm4_fill_random_cann<<<(uint32_t)n_cores, nullptr, stream>>>((uint8_t*)d_buf, n_u32, seed);
}

} // namespace cann_impl
} // namespace sm4
} // namespace guomi
#endif
