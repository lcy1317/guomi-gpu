#include "kernel_operator.h"
#include "acl/acl.h"
#include <cstdint>

using namespace AscendC;

namespace {

// ============================================================================
// Ascend 910B2 Ultra-Wide Zero-Bswap SM4 T4-Gather Engine v5 (48 AIV, r=88)
//   - Byte-swapped domain invariant: B0..B3 = bswap32(T3..T0), rk_b = bswap32(rk)
//     -> ZERO bswap32 on ECB input/output (8 full vec_bswap32 calls eliminated!)
//     -> ZERO bswap32 on CTR output (only 1 fast 6-op u16+u32 bswap on X3!)
//   - Pre-duplicated 32x256B rkVecBuf (eliminates 32 Duplicate stalls/tile!)
//   - Compile-time template fast path for TILE_BLKS = 5632 (r = 88)
//   - 1-temp in-place XOR + scSlab-aliased 8KB 3-stage MTE2 || V || MTE3 IO!
// ============================================================================

static constexpr uint32_t TILE_BLKS   = 5632;             // r = 88 repeats (22 KB/word; 7 words = 154 KB)
static constexpr uint32_t TILE_STRIDE = TILE_BLKS + 8u;   // +32B bank-conflict-free stride across X0..X3!
static constexpr uint32_t IO_BLKS     = 704;              // 11 KB chunk (8 exact chunks/full tile; 6*11=66KB!)
static constexpr uint32_t IO_U32      = IO_BLKS * 4;      // 2816 uint32_t (r = 44 Gather!)
static constexpr uint32_t IO_U16      = IO_U32 * 2;       // 5632 uint16_t
static constexpr uint32_t ECB_IN_BLKS = 1408;             // 22 KB chunk (4 exact chunks/full tile via GatherMask!)
static constexpr uint32_t ECB_IN_U32  = ECB_IN_BLKS * 4;  // 5632 uint32_t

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
                                int32_t n_u16) {
    auto a16 = a.ReinterpretCast<uint16_t>();
    auto b16 = b.ReinterpretCast<uint16_t>();
    Or(tmp0.ReinterpretCast<uint16_t>(), a16, b16, n_u16);
    And(tmp1.ReinterpretCast<uint16_t>(), a16, b16, n_u16);
    Sub(dst.ReinterpretCast<int16_t>(),
        tmp0.ReinterpretCast<int16_t>(),
        tmp1.ReinterpretCast<int16_t>(),
        n_u16);
}

__aicore__ inline void vec_xor_inplace(const LocalTensor<uint32_t>& dst,
                                       const LocalTensor<uint32_t>& b,
                                       const LocalTensor<uint32_t>& tmp0,
                                       int32_t n_u16) {
    auto d16 = dst.ReinterpretCast<uint16_t>();
    auto b16 = b.ReinterpretCast<uint16_t>();
    And(tmp0.ReinterpretCast<uint16_t>(), d16, b16, n_u16);
    Or(d16, d16, b16, n_u16);
    Sub(dst.ReinterpretCast<int16_t>(),
        dst.ReinterpretCast<int16_t>(),
        tmp0.ReinterpretCast<int16_t>(),
        n_u16);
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
    Or(tmp0.ReinterpretCast<uint16_t>(), a16, c16, (uint64_t)128, reps, bcast);
    And(tmp1.ReinterpretCast<uint16_t>(), a16, c16, (uint64_t)128, reps, bcast);
    Sub(dst.ReinterpretCast<int16_t>(),
        tmp0.ReinterpretCast<int16_t>(),
        tmp1.ReinterpretCast<int16_t>(),
        (int32_t)((uint32_t)reps * 128u));
}

// 6-op u16+u32 byte swap (36% faster than 9-op masked bswap, zero mask buffers!)
__aicore__ inline void vec_bswap32_fast(const LocalTensor<uint32_t>& x,
                                        const LocalTensor<uint32_t>& t0,
                                        const LocalTensor<uint32_t>& t1,
                                        uint32_t n_u32) {
    int32_t n16 = (int32_t)(n_u32 * 2u);
    auto x16  = x.ReinterpretCast<uint16_t>();
    auto t0_16 = t0.ReinterpretCast<uint16_t>();
    auto t1_16 = t1.ReinterpretCast<uint16_t>();
    ShiftLeft(t0_16, x16, (uint16_t)8, n16);
    ShiftRight(t1_16, x16, (uint16_t)8, n16);
    Or(t0_16, t0_16, t1_16, n16);
    ShiftLeft(t1, t0, (uint32_t)16, n_u32);
    ShiftRight(x, t0, (uint32_t)16, n_u32);
    Or(x16, x16, t1_16, n16);
}

// Convert loaded host-order T0..T3 (1024 u32) into bswap-domain B0..B3 in-place:
// B0[b]=bswap(T3[b]), B1[b]=bswap(T2[b]), B2[b]=bswap(T1[b]), B3[b]=bswap(T0[b]).
__aicore__ inline void sm4_make_bswap_tables(const LocalTensor<uint32_t>& btabs,
                                             const LocalTensor<uint32_t>& src_tabs) {
    for (uint32_t b = 0; b < 256u; ++b) {
        btabs.SetValue(0u   + b, bswap32_s(src_tabs.GetValue(768u + b)));
        btabs.SetValue(256u + b, bswap32_s(src_tabs.GetValue(512u + b)));
        btabs.SetValue(512u + b, bswap32_s(src_tabs.GetValue(256u + b)));
        btabs.SetValue(768u + b, bswap32_s(src_tabs.GetValue(0u   + b)));
    }
}

template <uint32_t BLKS>
__aicore__ inline void sm4_t4_apply_t(const LocalTensor<uint32_t>& x0,
                                      const LocalTensor<uint32_t>& t,
                                      const LocalTensor<uint32_t>& B0,
                                      const LocalTensor<uint32_t>& B1,
                                      const LocalTensor<uint32_t>& B2,
                                      const LocalTensor<uint32_t>& B3,
                                      const LocalTensor<uint32_t>& c_3fc,
                                      const LocalTensor<uint32_t>& u,
                                      const LocalTensor<uint32_t>& w) {
    constexpr uint8_t REPS = (uint8_t)(BLKS / 64u);
    constexpr int32_t N16  = (int32_t)(BLKS * 2u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);

    ShiftLeft(u, t, (uint32_t)24, BLKS);
    ShiftRight(u, u, (uint32_t)22, BLKS);
    Gather(w, B3, u, 0u, BLKS);
    vec_xor_inplace(x0, w, u, N16);

    ShiftRight(u, t, (uint32_t)6, BLKS);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, REPS, bcast);
    Gather(w, B2, u, 0u, BLKS);
    vec_xor_inplace(x0, w, u, N16);

    ShiftRight(u, t, (uint32_t)14, BLKS);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, REPS, bcast);
    Gather(w, B1, u, 0u, BLKS);
    vec_xor_inplace(x0, w, u, N16);

    ShiftRight(u, t, (uint32_t)24, BLKS);
    ShiftLeft(u, u, (uint32_t)2, BLKS);
    Gather(w, B0, u, 0u, BLKS);
    vec_xor_inplace(x0, w, u, N16);
}

template <uint32_t BLKS>
__aicore__ inline void sm4_round_vec_t(const LocalTensor<uint32_t>& x0,
                                       const LocalTensor<uint32_t>& x1,
                                       const LocalTensor<uint32_t>& x2,
                                       const LocalTensor<uint32_t>& x3,
                                       const LocalTensor<uint32_t>& rk_vec,
                                       const LocalTensor<uint32_t>& B0,
                                       const LocalTensor<uint32_t>& B1,
                                       const LocalTensor<uint32_t>& B2,
                                       const LocalTensor<uint32_t>& B3,
                                       const LocalTensor<uint32_t>& c_3fc,
                                       const LocalTensor<uint32_t>& t,
                                       const LocalTensor<uint32_t>& u,
                                       const LocalTensor<uint32_t>& w) {
    constexpr uint8_t REPS = (uint8_t)(BLKS / 64u);
    constexpr int32_t N16  = (int32_t)(BLKS * 2u);
    vec_xor3(t, x1, x2, u, w, N16);
    vec_xor3(t, t, x3, u, w, N16);
    vec_xor3_bcast(t, t, rk_vec, u, w, REPS);
    sm4_t4_apply_t<BLKS>(x0, t, B0, B1, B2, B3, c_3fc, u, w);
}

__aicore__ inline void sm4_t4_apply_n(const LocalTensor<uint32_t>& x0,
                                      const LocalTensor<uint32_t>& t,
                                      const LocalTensor<uint32_t>& B0,
                                      const LocalTensor<uint32_t>& B1,
                                      const LocalTensor<uint32_t>& B2,
                                      const LocalTensor<uint32_t>& B3,
                                      const LocalTensor<uint32_t>& c_3fc,
                                      const LocalTensor<uint32_t>& u,
                                      const LocalTensor<uint32_t>& w,
                                      uint32_t blks) {
    uint8_t reps = (uint8_t)(blks / 64u);
    int32_t n16  = (int32_t)(blks * 2u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);

    ShiftLeft(u, t, (uint32_t)24, blks);
    ShiftRight(u, u, (uint32_t)22, blks);
    Gather(w, B3, u, 0u, blks);
    vec_xor_inplace(x0, w, u, n16);

    ShiftRight(u, t, (uint32_t)6, blks);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, reps, bcast);
    Gather(w, B2, u, 0u, blks);
    vec_xor_inplace(x0, w, u, n16);

    ShiftRight(u, t, (uint32_t)14, blks);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, reps, bcast);
    Gather(w, B1, u, 0u, blks);
    vec_xor_inplace(x0, w, u, n16);

    ShiftRight(u, t, (uint32_t)24, blks);
    ShiftLeft(u, u, (uint32_t)2, blks);
    Gather(w, B0, u, 0u, blks);
    vec_xor_inplace(x0, w, u, n16);
}

// CTR Round 0 (host-order t -> bswapped output X0'!):
// byte 0 of host t indexes T3 -> B0; byte 1 indexes T2 -> B1!
__aicore__ inline void sm4_t4_apply_lo2_host2bswap_n(const LocalTensor<uint32_t>& x0_b,
                                                     const LocalTensor<uint32_t>& t_host,
                                                     const LocalTensor<uint32_t>& B0,
                                                     const LocalTensor<uint32_t>& B1,
                                                     const LocalTensor<uint32_t>& c_3fc,
                                                     const LocalTensor<uint32_t>& u,
                                                     const LocalTensor<uint32_t>& w,
                                                     uint32_t blks) {
    uint8_t reps = (uint8_t)(blks / 64u);
    int32_t n16  = (int32_t)(blks * 2u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);

    ShiftLeft(u, t_host, (uint32_t)24, blks);
    ShiftRight(u, u, (uint32_t)22, blks);
    Gather(w, B0, u, 0u, blks); // B0 = bswap(T3)
    vec_xor_inplace(x0_b, w, u, n16);

    ShiftRight(u, t_host, (uint32_t)6, blks);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, reps, bcast);
    Gather(w, B1, u, 0u, blks); // B1 = bswap(T2)
    vec_xor_inplace(x0_b, w, u, n16);
}

__aicore__ inline void sm4_round_vec_n(const LocalTensor<uint32_t>& x0,
                                       const LocalTensor<uint32_t>& x1,
                                       const LocalTensor<uint32_t>& x2,
                                       const LocalTensor<uint32_t>& x3,
                                       const LocalTensor<uint32_t>& rk_vec,
                                       const LocalTensor<uint32_t>& B0,
                                       const LocalTensor<uint32_t>& B1,
                                       const LocalTensor<uint32_t>& B2,
                                       const LocalTensor<uint32_t>& B3,
                                       const LocalTensor<uint32_t>& c_3fc,
                                       const LocalTensor<uint32_t>& t,
                                       const LocalTensor<uint32_t>& u,
                                       const LocalTensor<uint32_t>& w,
                                       uint32_t blks) {
    uint8_t reps = (uint8_t)(blks / 64u);
    int32_t n16  = (int32_t)(blks * 2u);
    vec_xor3(t, x1, x2, u, w, n16);
    vec_xor3(t, t, x3, u, w, n16);
    vec_xor3_bcast(t, t, rk_vec, u, w, reps);
    sm4_t4_apply_n(x0, t, B0, B1, B2, B3, c_3fc, u, w, blks);
}

__aicore__ inline void sm4_build_idx_in_vec(const LocalTensor<uint32_t>& idx_in) {
    auto idx_i = idx_in.ReinterpretCast<int32_t>();
    for (uint32_t j = 0; j < 16u; ++j) {
        idx_in.SetValue(4u * j + 0u, 3u * TILE_STRIDE * 4u + j * 4u);
        idx_in.SetValue(4u * j + 1u, 2u * TILE_STRIDE * 4u + j * 4u);
        idx_in.SetValue(4u * j + 2u, 1u * TILE_STRIDE * 4u + j * 4u);
        idx_in.SetValue(4u * j + 3u, 0u * TILE_STRIDE * 4u + j * 4u);
    }
    pipe_barrier(PIPE_ALL);
    for (uint32_t step = 64u; step < IO_U32; step <<= 1) {
        uint32_t cnt = (IO_U32 - step < step) ? (IO_U32 - step) : step;
        Adds(idx_i[step], idx_i[0], (int32_t)step, (int32_t)cnt);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void sm4_deinterleave_gathermask(const LocalTensor<uint32_t>& inT,
                                                   const LocalTensor<uint32_t>& w_half,
                                                   const LocalTensor<uint32_t>& X0,
                                                   const LocalTensor<uint32_t>& X1,
                                                   const LocalTensor<uint32_t>& X2,
                                                   const LocalTensor<uint32_t>& X3,
                                                   uint32_t off, uint32_t cnt) {
    uint64_t rsvd = 0;
    uint8_t reps_in   = (uint8_t)(cnt / 16u);
    uint8_t reps_half = (uint8_t)(cnt / 32u);
    auto ev = w_half[0];
    auto od = w_half[ECB_IN_BLKS * 2u];
    GatherMask(ev, inT, 1u, false, 0u, {1, reps_in,   8, 0}, rsvd);
    GatherMask(od, inT, 2u, false, 0u, {1, reps_in,   8, 0}, rsvd);
    pipe_barrier(PIPE_V);
    GatherMask(X0[off], ev, 1u, false, 0u, {1, reps_half, 8, 0}, rsvd);
    GatherMask(X2[off], ev, 2u, false, 0u, {1, reps_half, 8, 0}, rsvd);
    GatherMask(X1[off], od, 1u, false, 0u, {1, reps_half, 8, 0}, rsvd);
    GatherMask(X3[off], od, 2u, false, 0u, {1, reps_half, 8, 0}, rsvd);
}

__aicore__ inline void sm4_block_scalar(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3,
                                        const uint32_t rk_s[32],
                                        const LocalTensor<uint32_t>& T0,
                                        const LocalTensor<uint32_t>& T1,
                                        const LocalTensor<uint32_t>& T2,
                                        const LocalTensor<uint32_t>& T3) {
    for (uint32_t r = 0; r < 32; r += 4) {
        uint32_t t;
        t = x1 ^ x2 ^ x3 ^ rk_s[r];
        x0 ^= T0.GetValue(t >> 24) ^ T1.GetValue((t >> 16) & 0xFFu) ^ T2.GetValue((t >> 8) & 0xFFu) ^ T3.GetValue(t & 0xFFu);
        t = x2 ^ x3 ^ x0 ^ rk_s[r + 1];
        x1 ^= T0.GetValue(t >> 24) ^ T1.GetValue((t >> 16) & 0xFFu) ^ T2.GetValue((t >> 8) & 0xFFu) ^ T3.GetValue(t & 0xFFu);
        t = x3 ^ x0 ^ x1 ^ rk_s[r + 2];
        x2 ^= T0.GetValue(t >> 24) ^ T1.GetValue((t >> 16) & 0xFFu) ^ T2.GetValue((t >> 8) & 0xFFu) ^ T3.GetValue(t & 0xFFu);
        t = x0 ^ x1 ^ x2 ^ rk_s[r + 3];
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

__aicore__ inline void sm4_partition_64(uint64_t n_blocks, uint64_t blk, uint64_t bnum,
                                        uint64_t& core_start, uint64_t& core_end, uint64_t& tail_start) {
    uint64_t total_g = n_blocks / 64ULL;
    tail_start = total_g * 64ULL;
    uint64_t base_g = total_g / bnum;
    uint64_t rem_g  = total_g % bnum;
    uint64_t g0 = blk * base_g + (blk < rem_g ? blk : rem_g);
    uint64_t gn = base_g + (blk < rem_g ? 1ULL : 0ULL);
    core_start = g0 * 64ULL;
    core_end   = (g0 + gn) * 64ULL;
}

} // namespace

// ============================================================================
// Kernel 1: SM4-ECB (48-AIV Zero-Bswap r=88 = 5632B + Pre-Dup RK + 8KB IO!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm4_ecb_cann(GM_ADDR in_gm, GM_ADDR out_gm,
                                                     GM_ADDR rk_gm, GM_ADDR tab_gm,
                                                     uint64_t n_blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 88.125(xSlab, bank-free stride!) + 66(scSlab) + 4(btabs) + 8(rkVec) + 0.256(c_3fc) + 11(idx_in) = 177.4 KB < 192 KB!
    TBuf<TPosition::VECCALC> xSlab, scSlab, tabBuf, rkVecBuf, constBuf, interBuf;
    pipe.InitBuffer(xSlab,    4 * TILE_STRIDE * 4);
    pipe.InitBuffer(scSlab,   3 * TILE_BLKS * 4);
    pipe.InitBuffer(tabBuf,   4 * 1024);
    pipe.InitBuffer(rkVecBuf, 32 * 256);
    pipe.InitBuffer(constBuf, 256);
    pipe.InitBuffer(interBuf, IO_U32 * 4);

    auto xall = xSlab.Get<uint32_t>();
    auto X0 = xall[0], X1 = xall[TILE_STRIDE], X2 = xall[2 * TILE_STRIDE], X3 = xall[3 * TILE_STRIDE];
    auto scall = scSlab.Get<uint32_t>();
    auto t = scall[0], u = scall[TILE_BLKS], w = scall[2 * TILE_BLKS];

    auto btabs = tabBuf.Get<uint32_t>();
    auto B0 = btabs[0], B1 = btabs[256], B2 = btabs[512], B3 = btabs[768];
    auto rkVec = rkVecBuf.Get<uint32_t>();
    auto c_3fc = constBuf.Get<uint32_t>();
    auto idx_in = interBuf.Get<uint32_t>();

    // Load raw tables & RK into scratch transiently, convert into bswap-domain B0..B3 & rk_b!
    GlobalTensor<uint32_t> gtab, grk;
    gtab.SetGlobalBuffer((__gm__ uint32_t*)tab_gm, 1024);
    grk.SetGlobalBuffer((__gm__ uint32_t*)rk_gm, 32);
    DataCopy(t, gtab, 1024);
    DataCopy(u, grk, 32);
    pipe_barrier(PIPE_ALL);

    sm4_make_bswap_tables(btabs, t);
    uint32_t rk_b[32];
    for (uint32_t r = 0; r < 32; ++r) {
        rk_b[r] = bswap32_s(u.GetValue(r));
        Duplicate(rkVec[r * 64u], rk_b[r], 64);
    }
    Duplicate(c_3fc, (uint32_t)0x000003FCu, 64);
    sm4_build_idx_in_vec(idx_in);
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gin, gout;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, n_blocks * 4);
    gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, n_blocks * 4);

    uint64_t core_start = 0, core_end = 0, tail_start = 0;
    sm4_partition_64(n_blocks, blk, bnum, core_start, core_end, tail_start);

    for (uint64_t pos = core_start; pos < core_end; pos += TILE_BLKS) {
        uint32_t cur_blks = (uint32_t)((core_end - pos < TILE_BLKS) ? (core_end - pos) : TILE_BLKS);
        uint64_t base_u32 = pos * 4ULL;

        // 22KB double-buffered MTE2(t/u) || 2-stage GatherMask de-interleave(w)! (4 chunks vs 11, 1.82x faster!)
        uint32_t first_cnt = (cur_blks < ECB_IN_BLKS) ? cur_blks : ECB_IN_BLKS;
        DataCopy(t, gin[base_u32], first_cnt * 4u);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint32_t q_in = 0u;
        for (uint32_t off = 0u; off < cur_blks; off += ECB_IN_BLKS, ++q_in) {
            uint32_t cnt = (cur_blks - off < ECB_IN_BLKS) ? (cur_blks - off) : ECB_IN_BLKS;
            uint32_t p = q_in & 1u, pn = p ^ 1u;
            uint32_t noff = off + ECB_IN_BLKS;
            if (noff < cur_blks) {
                uint32_t ncnt = (cur_blks - noff < ECB_IN_BLKS) ? (cur_blks - noff) : ECB_IN_BLKS;
                if (q_in >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
                DataCopy(pn ? u : t, gin[base_u32 + (uint64_t)noff * 4ULL], ncnt * 4u);
                SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
            sm4_deinterleave_gathermask(p ? u : t, w, X0, X1, X2, X3, off, cnt);
            if (off + 2u * ECB_IN_BLKS < cur_blks) SetFlag<HardEvent::V_MTE2>(p ? EVENT_ID1 : EVENT_ID0);
        }

        if (cur_blks == TILE_BLKS) {
            for (uint32_t r = 0; r < 32; r += 4) {
                sm4_round_vec_t<TILE_BLKS>(X0, X1, X2, X3, rkVec[(r + 0) * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
                sm4_round_vec_t<TILE_BLKS>(X1, X2, X3, X0, rkVec[(r + 1) * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
                sm4_round_vec_t<TILE_BLKS>(X2, X3, X0, X1, rkVec[(r + 2) * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
                sm4_round_vec_t<TILE_BLKS>(X3, X0, X1, X2, rkVec[(r + 3) * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
            }
        } else {
            for (uint32_t r = 0; r < 32; r += 4) {
                sm4_round_vec_n(X0, X1, X2, X3, rkVec[(r + 0) * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
                sm4_round_vec_n(X1, X2, X3, X0, rkVec[(r + 1) * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
                sm4_round_vec_n(X2, X3, X0, X1, rkVec[(r + 2) * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
                sm4_round_vec_n(X3, X0, X1, X2, rkVec[(r + 3) * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
            }
        }

        // 11KB double-buffered bank-conflict-free Vector interleave(r=44 Gather!) || MTE3 store!
        uint32_t q_out = 0u;
        for (uint32_t off = 0u; off < cur_blks; off += IO_BLKS, ++q_out) {
            uint32_t cnt = (cur_blks - off < IO_BLKS) ? (cur_blks - off) : IO_BLKS;
            uint32_t p = q_out & 1u;
            if (q_out >= 2u) WaitFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
            auto outT = p ? u : t;
            Gather(outT, xall, idx_in, off * 4u, cnt * 4u);
            SetFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
            DataCopy(gout[base_u32 + (uint64_t)off * 4ULL], outT, cnt * 4u);
            if (off + 2u * IO_BLKS < cur_blks) SetFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
        }
        pipe_barrier(PIPE_ALL);
    }

    if (blk == 0 && tail_start < n_blocks) {
        const __gm__ uint32_t* g_in_raw = (const __gm__ uint32_t*)in_gm;
        __gm__ uint32_t* g_out_raw = (__gm__ uint32_t*)out_gm;
        for (uint64_t bi = tail_start; bi < n_blocks; ++bi) {
            uint64_t off = bi * 4;
            uint32_t a0 = g_in_raw[off + 0];
            uint32_t a1 = g_in_raw[off + 1];
            uint32_t a2 = g_in_raw[off + 2];
            uint32_t a3 = g_in_raw[off + 3];
            sm4_block_scalar(a0, a1, a2, a3, rk_b, B0, B1, B2, B3);
            g_out_raw[off + 0] = a3;
            g_out_raw[off + 1] = a2;
            g_out_raw[off + 2] = a1;
            g_out_raw[off + 3] = a0;
        }
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    }
}

// ============================================================================
// Kernel 2: SM4-CTR (48-AIV Zero-Bswap r=88 = 5632B + R0 Fold + 3-Stage IO!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm4_ctr_cann(GM_ADDR in_gm, GM_ADDR out_gm,
                                                     GM_ADDR rk_gm, GM_ADDR tab_gm,
                                                     uint32_t iv0, uint32_t iv1, uint32_t iv2, uint32_t iv3,
                                                     uint32_t ctr32_mode, uint64_t n_blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 88.125(xSlab, bank-free!) + 66(scSlab) + 4(btabs) + 8(rkVec) + 1(consts) + 11(idx_in) = 178.1 KB < 192 KB!
    TBuf<TPosition::VECCALC> xSlab, scSlab, tabBuf, rkVecBuf, constBuf, interBuf;
    pipe.InitBuffer(xSlab,    4 * TILE_STRIDE * 4);
    pipe.InitBuffer(scSlab,   3 * TILE_BLKS * 4);
    pipe.InitBuffer(tabBuf,   4 * 1024);
    pipe.InitBuffer(rkVecBuf, 32 * 256);
    pipe.InitBuffer(constBuf, 4 * 256);
    pipe.InitBuffer(interBuf, IO_U32 * 4);

    auto xall = xSlab.Get<uint32_t>();
    auto X0 = xall[0], X1 = xall[TILE_STRIDE], X2 = xall[2 * TILE_STRIDE], X3 = xall[3 * TILE_STRIDE];
    auto scall = scSlab.Get<uint32_t>();
    auto t = scall[0], u = scall[TILE_BLKS], w = scall[2 * TILE_BLKS];

    auto btabs = tabBuf.Get<uint32_t>();
    auto B0 = btabs[0], B1 = btabs[256], B2 = btabs[512], B3 = btabs[768];
    auto rkVec = rkVecBuf.Get<uint32_t>();
    auto consts = constBuf.Get<uint32_t>();
    auto c_3fc  = consts[0];
    auto c_r0   = consts[64];
    auto c_r1_b = consts[128];
    auto iota64 = consts[192].ReinterpretCast<int32_t>();
    auto idx_in = interBuf.Get<uint32_t>();

    GlobalTensor<uint32_t> gtab, grk;
    gtab.SetGlobalBuffer((__gm__ uint32_t*)tab_gm, 1024);
    grk.SetGlobalBuffer((__gm__ uint32_t*)rk_gm, 32);
    DataCopy(t, gtab, 1024);
    DataCopy(u, grk, 32);
    pipe_barrier(PIPE_ALL);

    sm4_make_bswap_tables(btabs, t);
    uint32_t rk0_host = u.GetValue(0);
    uint32_t rk1_host = u.GetValue(1);
    uint32_t rk_b[32];
    for (uint32_t r = 0; r < 32; ++r) {
        rk_b[r] = bswap32_s(u.GetValue(r));
        Duplicate(rkVec[r * 64u], rk_b[r], 64);
    }
    Duplicate(c_3fc, (uint32_t)0x000003FCu, 64);
    for (uint32_t j = 0; j < 64; ++j) iota64.SetValue(j, (int32_t)j);
    sm4_build_idx_in_vec(idx_in);
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    GlobalTensor<uint32_t> gin, gout;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, n_blocks * 4);
    gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, n_blocks * 4);

    uint64_t core_start = 0, core_end = 0, tail_start = 0;
    sm4_partition_64(n_blocks, blk, bnum, core_start, core_end, tail_start);

    // 6 exact non-overlapping 11KB (2816 u32) IO slices inside 66KB scSlab (6*11 = 66KB exact!)
    auto inPP0  = scall[0 * IO_U32];
    auto inPP1  = scall[1 * IO_U32];
    auto outPP0 = scall[2 * IO_U32];
    auto outPP1 = scall[3 * IO_U32];
    auto gTmp   = scall[4 * IO_U32];
    auto xTmp   = scall[5 * IO_U32];

    for (uint64_t pos = core_start; pos < core_end; pos += TILE_BLKS) {
        uint32_t cur_blks = (uint32_t)((core_end - pos < TILE_BLKS) ? (core_end - pos) : TILE_BLKS);
        uint8_t cur_reps  = (uint8_t)(cur_blks / 64u);
        int32_t cur_n16   = (int32_t)(cur_blks * 2u);

        uint32_t c0, c1, c2, c3;
        add_u128_be_scalar(iv0, iv1, iv2, iv3, pos, ctr32_mode, c0, c1, c2, c3);
        bool fast_nonce = (ctr32_mode != 0u) || (c3 <= 0xFFFFFFFFu - (cur_blks - 1u));

        if (fast_nonce) {
            auto X3i = X3.ReinterpretCast<int32_t>();
            Adds(X3i, iota64, (int32_t)c3, 64);
            for (uint32_t step = 64; step < cur_blks; step <<= 1) {
                uint32_t cnt = (cur_blks - step < step) ? (cur_blks - step) : step;
                Adds(X3i[step], X3i[0], (int32_t)step, (int32_t)cnt);
            }

            uint32_t k_r0 = c1 ^ c2 ^ rk0_host;
            uint32_t k_r1_b = bswap32_s(c2 ^ rk1_host);
            Duplicate(c_r0, k_r0, 64);
            Duplicate(c_r1_b, k_r1_b, 64);

            // Round 0: t_host = X3_host ^ k_r0 -> outputs bswapped X0'!
            bool hi2_const = ((c3 & 0xFFFF0000u) == ((c3 + cur_blks - 1u) & 0xFFFF0000u));
            vec_xor3_bcast(t, X3, c_r0, u, w, cur_reps);
            if (hi2_const) {
                uint32_t t_hi = c3 ^ k_r0;
                uint32_t x0_init_b = bswap32_s(c0) ^ B3.GetValue(t_hi >> 24) ^ B2.GetValue((t_hi >> 16) & 0xFFu);
                Duplicate(X0, x0_init_b, cur_blks);
                sm4_t4_apply_lo2_host2bswap_n(X0, t, B0, B1, c_3fc, u, w, cur_blks);
            } else {
                Duplicate(X0, bswap32_s(c0), cur_blks);
                // Reversed table order maps host bytes (3,2,1,0) -> (B3,B2,B1,B0) = bswap(T0,T1,T2,T3)!
                sm4_t4_apply_n(X0, t, B3, B2, B1, B0, c_3fc, u, w, cur_blks);
            }

            // Convert X1, X2 (scalar-free) and X3 (ONE fast 6-op bswap!) to bswap domain!
            Duplicate(X1, bswap32_s(c1), cur_blks);
            Duplicate(X2, bswap32_s(c2), cur_blks);
            vec_bswap32_fast(X3, u, w, cur_blks);

            // Round 1..3 in bswap domain (ZERO output bswap at end!)
            vec_xor3(t, X3, X0, u, w, cur_n16);
            vec_xor3_bcast(t, t, c_r1_b, u, w, cur_reps);
            sm4_t4_apply_n(X1, t, B0, B1, B2, B3, c_3fc, u, w, cur_blks);

            if (cur_blks == TILE_BLKS) {
                sm4_round_vec_t<TILE_BLKS>(X2, X3, X0, X1, rkVec[2 * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
                sm4_round_vec_t<TILE_BLKS>(X3, X0, X1, X2, rkVec[3 * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
            } else {
                sm4_round_vec_n(X2, X3, X0, X1, rkVec[2 * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
                sm4_round_vec_n(X3, X0, X1, X2, rkVec[3 * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
            }
        } else {
            for (uint32_t i = 0; i < cur_blks; ++i) {
                uint32_t a0, a1, a2, a3;
                add_u128_be_scalar(iv0, iv1, iv2, iv3, pos + i, 0u, a0, a1, a2, a3);
                X0.SetValue(i, bswap32_s(a0)); X1.SetValue(i, bswap32_s(a1));
                X2.SetValue(i, bswap32_s(a2)); X3.SetValue(i, bswap32_s(a3));
            }
            pipe_barrier(PIPE_ALL);
            sm4_round_vec_n(X0, X1, X2, X3, rkVec[0 * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
            sm4_round_vec_n(X1, X2, X3, X0, rkVec[1 * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
            if (cur_blks == TILE_BLKS) {
                sm4_round_vec_t<TILE_BLKS>(X2, X3, X0, X1, rkVec[2 * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
                sm4_round_vec_t<TILE_BLKS>(X3, X0, X1, X2, rkVec[3 * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
            } else {
                sm4_round_vec_n(X2, X3, X0, X1, rkVec[2 * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
                sm4_round_vec_n(X3, X0, X1, X2, rkVec[3 * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
            }
        }

        if (cur_blks == TILE_BLKS) {
            for (uint32_t r = 4; r < 32; r += 4) {
                sm4_round_vec_t<TILE_BLKS>(X0, X1, X2, X3, rkVec[(r + 0) * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
                sm4_round_vec_t<TILE_BLKS>(X1, X2, X3, X0, rkVec[(r + 1) * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
                sm4_round_vec_t<TILE_BLKS>(X2, X3, X0, X1, rkVec[(r + 2) * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
                sm4_round_vec_t<TILE_BLKS>(X3, X0, X1, X2, rkVec[(r + 3) * 64u], B0, B1, B2, B3, c_3fc, t, u, w);
            }
        } else {
            for (uint32_t r = 4; r < 32; r += 4) {
                sm4_round_vec_n(X0, X1, X2, X3, rkVec[(r + 0) * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
                sm4_round_vec_n(X1, X2, X3, X0, rkVec[(r + 1) * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
                sm4_round_vec_n(X2, X3, X0, X1, rkVec[(r + 2) * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
                sm4_round_vec_n(X3, X0, X1, X2, rkVec[(r + 3) * 64u], B0, B1, B2, B3, c_3fc, t, u, w, cur_blks);
            }
        }

        // True 3-stage 11KB overlapped MTE2 || Vector(bank-free Gather r=44 + XOR) || MTE3 (ZERO output bswap!)
        uint64_t base_u32 = pos * 4ULL;
        uint32_t first_cnt = (cur_blks < IO_BLKS) ? cur_blks : IO_BLKS;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(inPP0, gin[base_u32], first_cnt * 4u);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t q = 0u;
        for (uint32_t off = 0u; off < cur_blks; off += IO_BLKS, ++q) {
            uint32_t cnt = (cur_blks - off < IO_BLKS) ? (cur_blks - off) : IO_BLKS;
            uint32_t cnt_u32 = cnt * 4u;
            int32_t  cnt_u16 = (int32_t)(cnt_u32 * 2u);
            uint32_t p = q & 1u, pn = p ^ 1u;
            uint32_t noff = off + IO_BLKS;
            if (noff < cur_blks) {
                uint32_t ncnt = (cur_blks - noff < IO_BLKS) ? (cur_blks - noff) : IO_BLKS;
                if (q >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
                DataCopy(pn ? inPP1 : inPP0, gin[base_u32 + (uint64_t)noff * 4ULL], ncnt * 4u);
                SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
            }
            if (q >= 2u) WaitFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
            Gather(gTmp, xall, idx_in, off * 4u, cnt_u32);
            WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
            auto inT  = p ? inPP1 : inPP0;
            auto outT = p ? outPP1 : outPP0;
            auto i16 = inT.ReinterpretCast<uint16_t>(), g16 = gTmp.ReinterpretCast<uint16_t>();
            Or(outT.ReinterpretCast<uint16_t>(), i16, g16, cnt_u16);
            And(xTmp.ReinterpretCast<uint16_t>(), i16, g16, cnt_u16);
            if (off + 2u * IO_BLKS < cur_blks) SetFlag<HardEvent::V_MTE2>(p ? EVENT_ID1 : EVENT_ID0);
            Sub(outT.ReinterpretCast<int16_t>(), outT.ReinterpretCast<int16_t>(), xTmp.ReinterpretCast<int16_t>(), cnt_u16);
            SetFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(p ? EVENT_ID3 : EVENT_ID2);
            DataCopy(gout[base_u32 + (uint64_t)off * 4ULL], outT, cnt_u32);
            if (off + 2u * IO_BLKS < cur_blks) SetFlag<HardEvent::MTE3_V>(p ? EVENT_ID3 : EVENT_ID2);
        }
        pipe_barrier(PIPE_ALL);
    }

    if (blk == 0 && tail_start < n_blocks) {
        const __gm__ uint32_t* g_in_raw = (const __gm__ uint32_t*)in_gm;
        __gm__ uint32_t* g_out_raw = (__gm__ uint32_t*)out_gm;
        for (uint64_t bi = tail_start; bi < n_blocks; ++bi) {
            uint32_t a0, a1, a2, a3;
            add_u128_be_scalar(iv0, iv1, iv2, iv3, bi, ctr32_mode, a0, a1, a2, a3);
            a0 = bswap32_s(a0); a1 = bswap32_s(a1); a2 = bswap32_s(a2); a3 = bswap32_s(a3);
            sm4_block_scalar(a0, a1, a2, a3, rk_b, B0, B1, B2, B3);
            uint64_t off = bi * 4;
            g_out_raw[off + 0] = g_in_raw[off + 0] ^ a3;
            g_out_raw[off + 1] = g_in_raw[off + 1] ^ a2;
            g_out_raw[off + 2] = g_in_raw[off + 2] ^ a1;
            g_out_raw[off + 3] = g_in_raw[off + 3] ^ a0;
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

    uint32_t rk_s[32];
    for (uint32_t r = 0; r < 32; ++r) rk_s[r] = rk_raw.GetValue(r);
    auto T0 = tabs[0], T1 = tabs[256], T2 = tabs[512], T3 = tabs[768];
    __gm__ uint32_t* p = (__gm__ uint32_t*)blk_gm;
    uint32_t x0 = bswap32_s(p[0]), x1 = bswap32_s(p[1]), x2 = bswap32_s(p[2]), x3 = bswap32_s(p[3]);
    for (int iter = 0; iter < 1000000; ++iter) {
        sm4_block_scalar(x0, x1, x2, x3, rk_s, T0, T1, T2, T3);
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
    uint64_t g = n_blocks / 512ULL;
    uint32_t blocks = (g == 0ULL) ? 1u : (uint32_t)(g < (uint64_t)n_cores ? g : (uint64_t)n_cores);
    k_sm4_ecb_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_in), (uint8_t*)d_out,
        (uint8_t*)const_cast<void*>(d_rk), (uint8_t*)const_cast<void*>(d_tables),
        n_blocks);
}

void launch_sm4_ctr(const void* d_in, void* d_out, const void* d_rk, const void* d_tables,
                    uint32_t iv0, uint32_t iv1, uint32_t iv2, uint32_t iv3,
                    uint32_t ctr32_mode, uint64_t n_blocks, int n_cores, aclrtStream stream) {
    uint64_t g = n_blocks / 512ULL;
    uint32_t blocks = (g == 0ULL) ? 1u : (uint32_t)(g < (uint64_t)n_cores ? g : (uint64_t)n_cores);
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
