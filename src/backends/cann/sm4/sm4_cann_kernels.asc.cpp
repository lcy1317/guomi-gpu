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
static constexpr uint32_t GHASH_L       = 2048;           // r = 32 repeats for 48-AIV vector 8-bit Gather GHASH!
static constexpr uint32_t GHASH_IN_BLKS = 512;            // 8 KB double-buffered MTE2 chunk (4 chunks / tile!)
static constexpr uint32_t GB_L          = 256;            // r = 4 repeats for multi-key batched SM4-GCM (100% UB!)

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

// ============================================================================
// v13.2 Kernel 3: 48-AIV Strided Vector 8-bit Gather GHASH (L=2048, Zero-Bswap!)
// ============================================================================
namespace {

__aicore__ inline void ghash_deinterleave_512(const LocalTensor<uint32_t>& inT,
                                              const LocalTensor<uint32_t>& w_half,
                                              const LocalTensor<uint32_t>& X0,
                                              const LocalTensor<uint32_t>& X1,
                                              const LocalTensor<uint32_t>& X2,
                                              const LocalTensor<uint32_t>& X3,
                                              uint32_t off) {
    uint64_t rsvd = 0;
    auto ev = w_half[0];
    auto od = w_half[GHASH_IN_BLKS * 2u];
    GatherMask(ev, inT, 1u, false, 0u, {1, (uint8_t)(GHASH_IN_BLKS / 16u), 8, 0}, rsvd);
    GatherMask(od, inT, 2u, false, 0u, {1, (uint8_t)(GHASH_IN_BLKS / 16u), 8, 0}, rsvd);
    pipe_barrier(PIPE_V);
    GatherMask(X0[off], ev, 1u, false, 0u, {1, (uint8_t)(GHASH_IN_BLKS / 32u), 8, 0}, rsvd);
    GatherMask(X2[off], ev, 2u, false, 0u, {1, (uint8_t)(GHASH_IN_BLKS / 32u), 8, 0}, rsvd);
    GatherMask(X1[off], od, 1u, false, 0u, {1, (uint8_t)(GHASH_IN_BLKS / 32u), 8, 0}, rsvd);
    GatherMask(X3[off], od, 2u, false, 0u, {1, (uint8_t)(GHASH_IN_BLKS / 32u), 8, 0}, rsvd);
}

__aicore__ inline void ghash_load_tile_2048(GlobalTensor<uint32_t>& gin, uint64_t base_blk,
                                            const LocalTensor<uint32_t>& inPP0,
                                            const LocalTensor<uint32_t>& inPP1,
                                            const LocalTensor<uint32_t>& w_half,
                                            const LocalTensor<uint32_t>& X0,
                                            const LocalTensor<uint32_t>& X1,
                                            const LocalTensor<uint32_t>& X2,
                                            const LocalTensor<uint32_t>& X3) {
    uint64_t base_u32 = base_blk * 4ULL;
    DataCopy(inPP0, gin[base_u32], GHASH_IN_BLKS * 4u);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t q = 0u; q < 4u; ++q) {
        uint32_t off = q * GHASH_IN_BLKS;
        uint32_t p = q & 1u, pn = p ^ 1u;
        if (q + 1u < 4u) {
            if (q >= 1u) WaitFlag<HardEvent::V_MTE2>(pn ? EVENT_ID1 : EVENT_ID0);
            DataCopy(pn ? inPP1 : inPP0, gin[base_u32 + (uint64_t)(off + GHASH_IN_BLKS) * 4ULL], GHASH_IN_BLKS * 4u);
            SetFlag<HardEvent::MTE2_V>(pn ? EVENT_ID1 : EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE2_V>(p ? EVENT_ID1 : EVENT_ID0);
        ghash_deinterleave_512(p ? inPP1 : inPP0, w_half, X0, X1, X2, X3, off);
        if (q + 2u < 4u) SetFlag<HardEvent::V_MTE2>(p ? EVENT_ID1 : EVENT_ID0);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void ghash_mul_byte_2048(uint32_t b_idx,
                                           const LocalTensor<uint32_t>& u,
                                           const LocalTensor<uint32_t>& tabBuf,
                                           const LocalTensor<uint32_t>& Z0,
                                           const LocalTensor<uint32_t>& Z1,
                                           const LocalTensor<uint32_t>& Z2,
                                           const LocalTensor<uint32_t>& Z3,
                                           const LocalTensor<uint32_t>& w,
                                           const LocalTensor<uint32_t>& t) {
    constexpr int32_t N16 = (int32_t)(GHASH_L * 2u);
    uint32_t base = b_idx * 1024u;
    Gather(w, tabBuf[base + 0u],   u, 0u, GHASH_L);
    vec_xor_inplace(Z0, w, t, N16);
    Gather(w, tabBuf[base + 256u], u, 0u, GHASH_L);
    vec_xor_inplace(Z1, w, t, N16);
    Gather(w, tabBuf[base + 512u], u, 0u, GHASH_L);
    vec_xor_inplace(Z2, w, t, N16);
    Gather(w, tabBuf[base + 768u], u, 0u, GHASH_L);
    vec_xor_inplace(Z3, w, t, N16);
}

__aicore__ inline void ghash_mul_word_2048(uint32_t w_idx,
                                           const LocalTensor<uint32_t>& Yw,
                                           const LocalTensor<uint32_t>& tabBuf,
                                           const LocalTensor<uint32_t>& c_3fc,
                                           const LocalTensor<uint32_t>& Z0,
                                           const LocalTensor<uint32_t>& Z1,
                                           const LocalTensor<uint32_t>& Z2,
                                           const LocalTensor<uint32_t>& Z3,
                                           const LocalTensor<uint32_t>& u,
                                           const LocalTensor<uint32_t>& w,
                                           const LocalTensor<uint32_t>& t) {
    constexpr uint8_t REPS = (uint8_t)(GHASH_L / 64u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    // Byte 0 (LSB of raw little-endian word = GM byte 4*w_idx + 0)
    ShiftLeft(u, Yw, (uint32_t)24, GHASH_L);
    ShiftRight(u, u, (uint32_t)22, GHASH_L);
    ghash_mul_byte_2048(w_idx * 4u + 0u, u, tabBuf, Z0, Z1, Z2, Z3, w, t);

    // Byte 1
    ShiftRight(u, Yw, (uint32_t)6, GHASH_L);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, REPS, bcast);
    ghash_mul_byte_2048(w_idx * 4u + 1u, u, tabBuf, Z0, Z1, Z2, Z3, w, t);

    // Byte 2
    ShiftRight(u, Yw, (uint32_t)14, GHASH_L);
    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_3fc.ReinterpretCast<uint16_t>(),
        (uint64_t)128, REPS, bcast);
    ghash_mul_byte_2048(w_idx * 4u + 2u, u, tabBuf, Z0, Z1, Z2, Z3, w, t);

    // Byte 3 (MSB of raw little-endian word = GM byte 4*w_idx + 3)
    ShiftRight(u, Yw, (uint32_t)24, GHASH_L);
    ShiftLeft(u, u, (uint32_t)2, GHASH_L);
    ghash_mul_byte_2048(w_idx * 4u + 3u, u, tabBuf, Z0, Z1, Z2, Z3, w, t);
}

__aicore__ inline void ghash_mul_h1_scalar(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                           const LocalTensor<uint32_t>& t1) {
    uint32_t ws[4] = {a0, a1, a2, a3};
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    for (uint32_t jw = 0u; jw < 4u; ++jw) {
        uint32_t v = ws[jw];
        for (uint32_t jb = 0u; jb < 4u; ++jb) {
            uint32_t byte_val = (v >> (jb * 8u)) & 0xFFu;
            uint32_t base = (jw * 4u + jb) * 1024u;
            r0 ^= t1.GetValue(base + 0u   + byte_val);
            r1 ^= t1.GetValue(base + 256u + byte_val);
            r2 ^= t1.GetValue(base + 512u + byte_val);
            r3 ^= t1.GetValue(base + 768u + byte_val);
        }
    }
    a0 = r0; a1 = r1; a2 = r2; a3 = r3;
}

// Scalar 4-bit Shoup GF(2^128) helpers (big-endian 4 x uint32) for tail & var-len GCM batch
__aicore__ inline void gf128_mul_x_be(uint32_t x[4]) {
    uint32_t lsb = x[3] & 1u;
    x[3] = (x[3] >> 1) | (x[2] << 31);
    x[2] = (x[2] >> 1) | (x[1] << 31);
    x[1] = (x[1] >> 1) | (x[0] << 31);
    x[0] = (x[0] >> 1) ^ (lsb ? 0xE1000000u : 0u);
}

__aicore__ inline void ghash_build_shoup4_scalar(const uint32_t H[4], uint32_t M4[16][4]) {
    for (int w = 0; w < 4; ++w) { M4[0][w] = 0u; M4[8][w] = H[w]; }
    for (int idx = 4; idx >= 1; idx >>= 1) {
        for (int w = 0; w < 4; ++w) M4[idx][w] = M4[idx << 1][w];
        gf128_mul_x_be(M4[idx]);
    }
    for (int i = 2; i < 16; i <<= 1) {
        for (int j = 1; j < i; ++j) {
            for (int w = 0; w < 4; ++w) M4[i + j][w] = M4[i][w] ^ M4[j][w];
        }
    }
}

__aicore__ inline void ghash_mul_shoup4_scalar(uint32_t Y[4], const uint32_t M4[16][4]) {
    static constexpr uint32_t R4[16] = {
        0x00000000u, 0x1c200000u, 0x38400000u, 0x24600000u,
        0x70800000u, 0x6ca00000u, 0x48c00000u, 0x54e00000u,
        0xe1000000u, 0xfd200000u, 0xd9400000u, 0xc5600000u,
        0x91800000u, 0x8da00000u, 0xa9c00000u, 0xb5e00000u
    };
    uint32_t z0 = 0u, z1 = 0u, z2 = 0u, z3 = 0u;
    bool first = true;
    for (int wi = 3; wi >= 0; --wi) {
        uint32_t yw = Y[wi];
        for (int sh = 0; sh < 32; sh += 4) {
            uint32_t nib = (yw >> sh) & 0xFu;
            if (!first) {
                uint32_t rem = z3 & 0xFu;
                z3 = (z3 >> 4) | (z2 << 28);
                z2 = (z2 >> 4) | (z1 << 28);
                z1 = (z1 >> 4) | (z0 << 28);
                z0 = (z0 >> 4) ^ R4[rem];
            }
            first = false;
            z0 ^= M4[nib][0]; z1 ^= M4[nib][1]; z2 ^= M4[nib][2]; z3 ^= M4[nib][3];
        }
    }
    Y[0] = z0; Y[1] = z1; Y[2] = z2; Y[3] = z3;
}

__aicore__ inline void sm4_key_schedule_scalar(const uint32_t K[4], uint32_t rk[32],
                                               const LocalTensor<uint32_t>& TK0,
                                               const LocalTensor<uint32_t>& TK1,
                                               const LocalTensor<uint32_t>& TK2,
                                               const LocalTensor<uint32_t>& TK3) {
    static constexpr uint32_t FK[4] = {0xa3b1bac6u, 0x56aa3350u, 0x677d9197u, 0xb27022dcu};
    static constexpr uint32_t CK[32] = {
        0x00070e15u,0x1c232a31u,0x383f464du,0x545b6269u,0x70777e85u,0x8c939aa1u,0xa8afb6bdu,0xc4cbd2d9u,
        0xe0e7eef5u,0xfc030a11u,0x181f262du,0x343b4249u,0x50575e65u,0x6c737a81u,0x888f969du,0xa4abb2b9u,
        0xc0c7ced5u,0xdce3eaf1u,0xf8ff060du,0x141b2229u,0x30373e45u,0x4c535a61u,0x686f767du,0x848b9299u,
        0xa0a7aeb5u,0xbcc3cad1u,0xd8dfe6edu,0xf4fb0209u,0x10171e25u,0x2c333a41u,0x484f565du,0x646b7279u
    };
    uint32_t k0 = K[0] ^ FK[0], k1 = K[1] ^ FK[1], k2 = K[2] ^ FK[2], k3 = K[3] ^ FK[3];
    for (uint32_t r = 0; r < 32; r += 4) {
        uint32_t t;
        t = k1 ^ k2 ^ k3 ^ CK[r + 0];
        k0 ^= TK0.GetValue(t >> 24) ^ TK1.GetValue((t >> 16) & 0xFFu) ^ TK2.GetValue((t >> 8) & 0xFFu) ^ TK3.GetValue(t & 0xFFu);
        rk[r + 0] = k0;
        t = k2 ^ k3 ^ k0 ^ CK[r + 1];
        k1 ^= TK0.GetValue(t >> 24) ^ TK1.GetValue((t >> 16) & 0xFFu) ^ TK2.GetValue((t >> 8) & 0xFFu) ^ TK3.GetValue(t & 0xFFu);
        rk[r + 1] = k1;
        t = k3 ^ k0 ^ k1 ^ CK[r + 2];
        k2 ^= TK0.GetValue(t >> 24) ^ TK1.GetValue((t >> 16) & 0xFFu) ^ TK2.GetValue((t >> 8) & 0xFFu) ^ TK3.GetValue(t & 0xFFu);
        rk[r + 2] = k2;
        t = k0 ^ k1 ^ k2 ^ CK[r + 3];
        k3 ^= TK0.GetValue(t >> 24) ^ TK1.GetValue((t >> 16) & 0xFFu) ^ TK2.GetValue((t >> 8) & 0xFFu) ^ TK3.GetValue(t & 0xFFu);
        rk[r + 3] = k3;
    }
}

// Helper preventing Clang 15 DaVinci backend from pattern-matching BE byte stores into illegal i64=bswap!
__aicore__ inline void cann_put_be32_gm(__gm__ uint8_t* dst, uint32_t v) {
    uint8_t b0 = (uint8_t)(v >> 24);
    uint8_t b1 = (uint8_t)(v >> 16);
    uint8_t b2 = (uint8_t)(v >> 8);
    uint8_t b3 = (uint8_t)(v);
    dst[0] = b0; asm volatile("" ::: "memory");
    dst[1] = b1; asm volatile("" ::: "memory");
    dst[2] = b2; asm volatile("" ::: "memory");
    dst[3] = b3;
}
__aicore__ inline void cann_put_be32_arr(uint8_t* dst, uint32_t v) {
    dst[0] = (uint8_t)(v >> 24); asm volatile("" ::: "memory");
    dst[1] = (uint8_t)(v >> 16); asm volatile("" ::: "memory");
    dst[2] = (uint8_t)(v >> 8);  asm volatile("" ::: "memory");
    dst[3] = (uint8_t)(v);
}

__aicore__ inline uint32_t cann_ld_be32_gm(const __gm__ uint8_t* p) {
    uint32_t b0 = p[0]; asm volatile("" ::: "memory");
    uint32_t b1 = p[1]; asm volatile("" ::: "memory");
    uint32_t b2 = p[2]; asm volatile("" ::: "memory");
    uint32_t b3 = p[3];
    return (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
}

__aicore__ inline void sm4_gcm_one_msg_scalar(const __gm__ uint8_t* key16, const __gm__ uint8_t* iv12,
                                              const __gm__ uint8_t* aad, uint64_t aad_len,
                                              const __gm__ uint8_t* in, __gm__ uint8_t* out, uint64_t msg_len,
                                              __gm__ uint8_t* tag_ptr, __gm__ uint8_t* valid_ptr,
                                              uint32_t tag_len, uint32_t is_decrypt,
                                              const LocalTensor<uint32_t>& T0, const LocalTensor<uint32_t>& T1,
                                              const LocalTensor<uint32_t>& T2, const LocalTensor<uint32_t>& T3,
                                              const LocalTensor<uint32_t>& TK0, const LocalTensor<uint32_t>& TK1,
                                              const LocalTensor<uint32_t>& TK2, const LocalTensor<uint32_t>& TK3) {
    uint32_t K[4] = {cann_ld_be32_gm(key16), cann_ld_be32_gm(key16 + 4), cann_ld_be32_gm(key16 + 8), cann_ld_be32_gm(key16 + 12)};
    uint32_t rk[32];
    sm4_key_schedule_scalar(K, rk, TK0, TK1, TK2, TK3);

    uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
    sm4_block_scalar(h0, h1, h2, h3, rk, T0, T1, T2, T3);
    uint32_t H[4] = {h3, h2, h1, h0};
    uint32_t M4[16][4];
    ghash_build_shoup4_scalar(H, M4);

    uint32_t iv0 = cann_ld_be32_gm(iv12), iv1 = cann_ld_be32_gm(iv12 + 4), iv2 = cann_ld_be32_gm(iv12 + 8);
    uint32_t j0 = iv0, j1 = iv1, j2 = iv2, j3 = 1u;
    sm4_block_scalar(j0, j1, j2, j3, rk, T0, T1, T2, T3);
    uint32_t J0E[4] = {j3, j2, j1, j0};

    uint32_t Y[4] = {0u, 0u, 0u, 0u};
    // AAD
    uint64_t pos = 0;
    while (pos + 16ULL <= aad_len) {
        Y[0] ^= cann_ld_be32_gm(aad + pos); Y[1] ^= cann_ld_be32_gm(aad + pos + 4);
        Y[2] ^= cann_ld_be32_gm(aad + pos + 8); Y[3] ^= cann_ld_be32_gm(aad + pos + 12);
        ghash_mul_shoup4_scalar(Y, M4);
        pos += 16ULL;
    }
    if (pos < aad_len) {
        uint32_t pw[4] = {0u, 0u, 0u, 0u};
        for (uint64_t i = 0; i < aad_len - pos; ++i) {
            pw[i >> 2] |= (uint32_t)aad[pos + i] << (24u - (uint32_t)(i & 3u) * 8u);
        }
        Y[0] ^= pw[0]; Y[1] ^= pw[1]; Y[2] ^= pw[2]; Y[3] ^= pw[3];
        ghash_mul_shoup4_scalar(Y, M4);
    }

    if (!is_decrypt) {
        uint32_t ctr = 2u;
        pos = 0;
        while (pos + 16ULL <= msg_len) {
            uint32_t c0 = iv0, c1 = iv1, c2 = iv2, c3 = ctr++;
            sm4_block_scalar(c0, c1, c2, c3, rk, T0, T1, T2, T3);
            uint32_t ct0 = cann_ld_be32_gm(in + pos + 0)  ^ c3;
            uint32_t ct1 = cann_ld_be32_gm(in + pos + 4)  ^ c2;
            uint32_t ct2 = cann_ld_be32_gm(in + pos + 8)  ^ c1;
            uint32_t ct3 = cann_ld_be32_gm(in + pos + 12) ^ c0;
            uint32_t cw[4] = {ct0, ct1, ct2, ct3};
            for (int w = 0; w < 4; ++w) cann_put_be32_gm(out + pos + 4 * w, cw[w]);
            Y[0] ^= ct0; Y[1] ^= ct1; Y[2] ^= ct2; Y[3] ^= ct3;
            ghash_mul_shoup4_scalar(Y, M4);
            pos += 16ULL;
        }
        if (pos < msg_len) {
            uint32_t c0 = iv0, c1 = iv1, c2 = iv2, c3 = ctr;
            sm4_block_scalar(c0, c1, c2, c3, rk, T0, T1, T2, T3);
            uint32_t ks[4] = {c3, c2, c1, c0};
            uint32_t pw[4] = {0u, 0u, 0u, 0u};
            for (uint64_t i = 0; i < msg_len - pos; ++i) {
                uint8_t kb = (uint8_t)(ks[i >> 2] >> (24u - (uint32_t)(i & 3u) * 8u));
                uint8_t cb = in[pos + i] ^ kb;
                out[pos + i] = cb;
                pw[i >> 2] |= (uint32_t)cb << (24u - (uint32_t)(i & 3u) * 8u);
            }
            Y[0] ^= pw[0]; Y[1] ^= pw[1]; Y[2] ^= pw[2]; Y[3] ^= pw[3];
            ghash_mul_shoup4_scalar(Y, M4);
        }
        uint64_t abits = aad_len << 3, mbits = msg_len << 3;
        Y[0] ^= (uint32_t)(abits >> 32); Y[1] ^= (uint32_t)abits;
        Y[2] ^= (uint32_t)(mbits >> 32); Y[3] ^= (uint32_t)mbits;
        ghash_mul_shoup4_scalar(Y, M4);
        uint32_t T[4] = {Y[0] ^ J0E[0], Y[1] ^ J0E[1], Y[2] ^ J0E[2], Y[3] ^ J0E[3]};
        for (uint32_t i = 0; i < tag_len; ++i) {
            tag_ptr[i] = (uint8_t)(T[i >> 2] >> (24u - (i & 3u) * 8u));
        }
    } else {
        // RUP-safe decrypt: GHASH ciphertext FIRST, verify tag, THEN decrypt (or zero out!)
        pos = 0;
        while (pos + 16ULL <= msg_len) {
            Y[0] ^= cann_ld_be32_gm(in + pos + 0); Y[1] ^= cann_ld_be32_gm(in + pos + 4);
            Y[2] ^= cann_ld_be32_gm(in + pos + 8); Y[3] ^= cann_ld_be32_gm(in + pos + 12);
            ghash_mul_shoup4_scalar(Y, M4);
            pos += 16ULL;
        }
        if (pos < msg_len) {
            uint32_t pw[4] = {0u, 0u, 0u, 0u};
            for (uint64_t i = 0; i < msg_len - pos; ++i) {
                pw[i >> 2] |= (uint32_t)in[pos + i] << (24u - (uint32_t)(i & 3u) * 8u);
            }
            Y[0] ^= pw[0]; Y[1] ^= pw[1]; Y[2] ^= pw[2]; Y[3] ^= pw[3];
            ghash_mul_shoup4_scalar(Y, M4);
        }
        uint64_t abits = aad_len << 3, mbits = msg_len << 3;
        Y[0] ^= (uint32_t)(abits >> 32); Y[1] ^= (uint32_t)abits;
        Y[2] ^= (uint32_t)(mbits >> 32); Y[3] ^= (uint32_t)mbits;
        ghash_mul_shoup4_scalar(Y, M4);
        uint32_t T[4] = {Y[0] ^ J0E[0], Y[1] ^ J0E[1], Y[2] ^ J0E[2], Y[3] ^ J0E[3]};
        uint32_t diff = 0u;
        for (uint32_t i = 0; i < tag_len; ++i) {
            uint8_t tb = (uint8_t)(T[i >> 2] >> (24u - (i & 3u) * 8u));
            diff |= (uint32_t)(tb ^ tag_ptr[i]);
        }
        uint8_t ok = (diff == 0u) ? 1u : 0u;
        *valid_ptr = ok;
        if (!ok) {
            for (uint64_t i = 0; i < msg_len; ++i) out[i] = 0u;
        } else {
            uint32_t ctr = 2u;
            pos = 0;
            while (pos + 16ULL <= msg_len) {
                uint32_t c0 = iv0, c1 = iv1, c2 = iv2, c3 = ctr++;
                sm4_block_scalar(c0, c1, c2, c3, rk, T0, T1, T2, T3);
                uint32_t pw[4] = {
                    cann_ld_be32_gm(in + pos + 0) ^ c3, cann_ld_be32_gm(in + pos + 4) ^ c2,
                    cann_ld_be32_gm(in + pos + 8) ^ c1, cann_ld_be32_gm(in + pos + 12) ^ c0
                };
                for (int w = 0; w < 4; ++w) cann_put_be32_gm(out + pos + 4 * w, pw[w]);
                pos += 16ULL;
            }
            if (pos < msg_len) {
                uint32_t c0 = iv0, c1 = iv1, c2 = iv2, c3 = ctr;
                sm4_block_scalar(c0, c1, c2, c3, rk, T0, T1, T2, T3);
                uint32_t ks[4] = {c3, c2, c1, c0};
                for (uint64_t i = 0; i < msg_len - pos; ++i) {
                    uint8_t kb = (uint8_t)(ks[i >> 2] >> (24u - (uint32_t)(i & 3u) * 8u));
                    out[pos + i] = in[pos + i] ^ kb;
                }
            }
        }
    }
}

// Vectorized 256-lane helpers for Multi-Key SM4-GCM
__aicore__ inline void gb_gf_mul_x_256(const LocalTensor<uint32_t>& d0, const LocalTensor<uint32_t>& d1,
                                       const LocalTensor<uint32_t>& d2, const LocalTensor<uint32_t>& d3,
                                       const LocalTensor<uint32_t>& s0, const LocalTensor<uint32_t>& s1,
                                       const LocalTensor<uint32_t>& s2, const LocalTensor<uint32_t>& s3,
                                       const LocalTensor<uint32_t>& c_e1,
                                       const LocalTensor<uint32_t>& t0, const LocalTensor<uint32_t>& t1) {
    constexpr int32_t N16 = (int32_t)(GB_L * 2u);
    constexpr uint8_t REPS = (uint8_t)(GB_L / 64u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
    // lsb_mask = ((int32_t)(s3 << 31)) >> 31 (0x00000000 or 0xFFFFFFFF) -> then & 0xE1000000!
    ShiftLeft(t0, s3, (uint32_t)31, GB_L);
    ShiftRight(t0.ReinterpretCast<int32_t>(), t0.ReinterpretCast<int32_t>(), (int32_t)31, GB_L);
    And(t0.ReinterpretCast<uint16_t>(), t0.ReinterpretCast<uint16_t>(), c_e1.ReinterpretCast<uint16_t>(),
        (uint64_t)128, REPS, bcast);

    ShiftRight(d3, s3, (uint32_t)1, GB_L);
    ShiftLeft(t1, s2, (uint32_t)31, GB_L);
    Or(d3.ReinterpretCast<uint16_t>(), d3.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(), N16);

    ShiftRight(d2, s2, (uint32_t)1, GB_L);
    ShiftLeft(t1, s1, (uint32_t)31, GB_L);
    Or(d2.ReinterpretCast<uint16_t>(), d2.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(), N16);

    ShiftRight(d1, s1, (uint32_t)1, GB_L);
    ShiftLeft(t1, s0, (uint32_t)31, GB_L);
    Or(d1.ReinterpretCast<uint16_t>(), d1.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(), N16);

    ShiftRight(d0, s0, (uint32_t)1, GB_L);
    vec_xor_inplace(d0, t0, t1, N16);
}

__aicore__ inline void gb_shoup4_mul_256(const LocalTensor<uint32_t>& Y0, const LocalTensor<uint32_t>& Y1,
                                         const LocalTensor<uint32_t>& Y2, const LocalTensor<uint32_t>& Y3,
                                         const LocalTensor<uint32_t>& M0, const LocalTensor<uint32_t>& M1,
                                         const LocalTensor<uint32_t>& M2, const LocalTensor<uint32_t>& M3,
                                         const LocalTensor<uint32_t>& r4Tab,
                                         const LocalTensor<uint32_t>& laneOff4,
                                         const LocalTensor<uint32_t>& c_0f,
                                         const LocalTensor<uint32_t>& Z0, const LocalTensor<uint32_t>& Z1,
                                         const LocalTensor<uint32_t>& Z2, const LocalTensor<uint32_t>& Z3,
                                         const LocalTensor<uint32_t>& u, const LocalTensor<uint32_t>& v,
                                         const LocalTensor<uint32_t>& t) {
    constexpr int32_t N32 = (int32_t)GB_L;
    constexpr int32_t N16 = (int32_t)(GB_L * 2u);
    constexpr uint8_t REPS = (uint8_t)(GB_L / 64u);
    BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);

    bool first = true;
    for (int wi = 3; wi >= 0; --wi) {
        auto Yw = (wi == 3) ? Y3 : ((wi == 2) ? Y2 : ((wi == 1) ? Y1 : Y0));
        for (uint32_t sh = 0u; sh < 32u; sh += 4u) {
            if (sh == 0u) {
                And(u.ReinterpretCast<uint16_t>(), Yw.ReinterpretCast<uint16_t>(), c_0f.ReinterpretCast<uint16_t>(),
                    (uint64_t)128, REPS, bcast);
            } else {
                ShiftRight(u, Yw, sh, GB_L);
                if (sh < 28u) {
                    And(u.ReinterpretCast<uint16_t>(), u.ReinterpretCast<uint16_t>(), c_0f.ReinterpretCast<uint16_t>(),
                        (uint64_t)128, REPS, bcast);
                }
            }
            ShiftLeft(u, u, (uint32_t)10, GB_L); // nib * 1024 bytes (256 u32 stride!)
            Add(u.ReinterpretCast<int32_t>(), u.ReinterpretCast<int32_t>(), laneOff4.ReinterpretCast<int32_t>(), N32);

            if (first) {
                Gather(Z0, M0, u, 0u, GB_L);
                Gather(Z1, M1, u, 0u, GB_L);
                Gather(Z2, M2, u, 0u, GB_L);
                Gather(Z3, M3, u, 0u, GB_L);
                first = false;
            } else {
                // rem = (Z3 & 0xF) << 2 -> Gather from r4Tab!
                And(v.ReinterpretCast<uint16_t>(), Z3.ReinterpretCast<uint16_t>(), c_0f.ReinterpretCast<uint16_t>(),
                    (uint64_t)128, REPS, bcast);
                ShiftLeft(v, v, (uint32_t)2, GB_L);

                ShiftRight(Z3, Z3, (uint32_t)4, GB_L);
                ShiftLeft(t, Z2, (uint32_t)28, GB_L);
                Or(Z3.ReinterpretCast<uint16_t>(), Z3.ReinterpretCast<uint16_t>(), t.ReinterpretCast<uint16_t>(), N16);

                ShiftRight(Z2, Z2, (uint32_t)4, GB_L);
                ShiftLeft(t, Z1, (uint32_t)28, GB_L);
                Or(Z2.ReinterpretCast<uint16_t>(), Z2.ReinterpretCast<uint16_t>(), t.ReinterpretCast<uint16_t>(), N16);

                ShiftRight(Z1, Z1, (uint32_t)4, GB_L);
                ShiftLeft(t, Z0, (uint32_t)28, GB_L);
                Or(Z1.ReinterpretCast<uint16_t>(), Z1.ReinterpretCast<uint16_t>(), t.ReinterpretCast<uint16_t>(), N16);

                ShiftRight(Z0, Z0, (uint32_t)4, GB_L);
                Gather(t, r4Tab, v, 0u, GB_L);
                vec_xor_inplace(Z0, t, v, N16);

                Gather(v, M0, u, 0u, GB_L); vec_xor_inplace(Z0, v, t, N16);
                Gather(v, M1, u, 0u, GB_L); vec_xor_inplace(Z1, v, t, N16);
                Gather(v, M2, u, 0u, GB_L); vec_xor_inplace(Z2, v, t, N16);
                Gather(v, M3, u, 0u, GB_L); vec_xor_inplace(Z3, v, t, N16);
            }
        }
    }
    DataCopy(Y0, Z0, GB_L); DataCopy(Y1, Z1, GB_L);
    DataCopy(Y2, Z2, GB_L); DataCopy(Y3, Z3, GB_L);
}

__aicore__ inline void gb_sm4_encrypt_256(const LocalTensor<uint32_t>& X0, const LocalTensor<uint32_t>& X1,
                                          const LocalTensor<uint32_t>& X2, const LocalTensor<uint32_t>& X3,
                                          const LocalTensor<uint32_t>& RK,
                                          const LocalTensor<uint32_t>& B0, const LocalTensor<uint32_t>& B1,
                                          const LocalTensor<uint32_t>& B2, const LocalTensor<uint32_t>& B3,
                                          const LocalTensor<uint32_t>& c_3fc,
                                          const LocalTensor<uint32_t>& t, const LocalTensor<uint32_t>& u,
                                          const LocalTensor<uint32_t>& w) {
    constexpr int32_t N16 = (int32_t)(GB_L * 2u);
    for (uint32_t r = 0; r < 32u; r += 4u) {
        vec_xor3(t, X1, X2, u, w, N16); vec_xor3(t, t, X3, u, w, N16); vec_xor3(t, t, RK[(r + 0u) * GB_L], u, w, N16);
        sm4_t4_apply_t<GB_L>(X0, t, B0, B1, B2, B3, c_3fc, u, w);

        vec_xor3(t, X2, X3, u, w, N16); vec_xor3(t, t, X0, u, w, N16); vec_xor3(t, t, RK[(r + 1u) * GB_L], u, w, N16);
        sm4_t4_apply_t<GB_L>(X1, t, B0, B1, B2, B3, c_3fc, u, w);

        vec_xor3(t, X3, X0, u, w, N16); vec_xor3(t, t, X1, u, w, N16); vec_xor3(t, t, RK[(r + 2u) * GB_L], u, w, N16);
        sm4_t4_apply_t<GB_L>(X2, t, B0, B1, B2, B3, c_3fc, u, w);

        vec_xor3(t, X0, X1, u, w, N16); vec_xor3(t, t, X2, u, w, N16); vec_xor3(t, t, RK[(r + 3u) * GB_L], u, w, N16);
        sm4_t4_apply_t<GB_L>(X3, t, B0, B1, B2, B3, c_3fc, u, w);
    }
}

__aicore__ inline void gb_deinterleave_256(const LocalTensor<uint32_t>& inT,
                                           const LocalTensor<uint32_t>& w_half,
                                           const LocalTensor<uint32_t>& X0, const LocalTensor<uint32_t>& X1,
                                           const LocalTensor<uint32_t>& X2, const LocalTensor<uint32_t>& X3) {
    uint64_t rsvd = 0;
    auto ev = w_half[0];
    auto od = w_half[GB_L * 2u];
    GatherMask(ev, inT, 1u, false, 0u, {1, (uint8_t)(GB_L / 16u), 8, 0}, rsvd);
    GatherMask(od, inT, 2u, false, 0u, {1, (uint8_t)(GB_L / 16u), 8, 0}, rsvd);
    pipe_barrier(PIPE_V);
    GatherMask(X0, ev, 1u, false, 0u, {1, (uint8_t)(GB_L / 32u), 8, 0}, rsvd);
    GatherMask(X2, ev, 2u, false, 0u, {1, (uint8_t)(GB_L / 32u), 8, 0}, rsvd);
    GatherMask(X1, od, 1u, false, 0u, {1, (uint8_t)(GB_L / 32u), 8, 0}, rsvd);
    GatherMask(X3, od, 2u, false, 0u, {1, (uint8_t)(GB_L / 32u), 8, 0}, rsvd);
}

} // namespace

extern "C" __global__ __aicore__ void k_sm4_ghash_vec_cann(GM_ADDR in_gm, GM_ADDR tab_hl_gm,
                                                           GM_ADDR tab_h1_gm, GM_ADDR partial_out_gm,
                                                           uint64_t n_blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 64(tabBuf) + 32(ySlab) + 32(zSlab) + 16(inBuf) + 24(scBuf) + 0.25(constBuf) = 168.25 KB < 192 KB!
    TBuf<TPosition::VECCALC> tabBuf, ySlab, zSlab, inBuf, scBuf, constBuf;
    pipe.InitBuffer(tabBuf,   16 * 4 * 256 * 4);
    pipe.InitBuffer(ySlab,    4 * GHASH_L * 4);
    pipe.InitBuffer(zSlab,    4 * GHASH_L * 4);
    pipe.InitBuffer(inBuf,    2 * GHASH_IN_BLKS * 4 * 4);
    pipe.InitBuffer(scBuf,    3 * GHASH_L * 4);
    pipe.InitBuffer(constBuf, 256);

    auto tab   = tabBuf.Get<uint32_t>();
    auto yall  = ySlab.Get<uint32_t>();
    auto zall  = zSlab.Get<uint32_t>();
    auto inAll = inBuf.Get<uint32_t>();
    auto scall = scBuf.Get<uint32_t>();
    auto c_3fc = constBuf.Get<uint32_t>();

    auto Y0 = yall[0], Y1 = yall[GHASH_L], Y2 = yall[2 * GHASH_L], Y3 = yall[3 * GHASH_L];
    auto Z0 = zall[0], Z1 = zall[GHASH_L], Z2 = zall[2 * GHASH_L], Z3 = zall[3 * GHASH_L];
    auto inPP0 = inAll[0], inPP1 = inAll[GHASH_IN_BLKS * 4u];
    auto u = scall[0], w = scall[GHASH_L], t = scall[2 * GHASH_L];

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    uint64_t c_start = (n_blocks * blk) / bnum;
    uint64_t c_end   = (n_blocks * (blk + 1ULL)) / bnum;
    uint64_t n_local = c_end - c_start;

    GlobalTensor<uint32_t> gin, gtab_hl, gtab_h1, gout;
    gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, n_blocks * 4ULL);
    gtab_hl.SetGlobalBuffer((__gm__ uint32_t*)tab_hl_gm, 16384);
    gtab_h1.SetGlobalBuffer((__gm__ uint32_t*)tab_h1_gm, 16384);
    gout.SetGlobalBuffer((__gm__ uint32_t*)partial_out_gm, bnum * 8ULL);

    Duplicate(c_3fc, (uint32_t)0x000003FCu, 64);
    uint64_t n_tiles = n_local / GHASH_L;
    uint32_t parity = 0u;

    if (n_tiles >= 1ULL) {
        if (n_tiles >= 2ULL) {
            DataCopy(tab, gtab_hl, 16384);
            pipe_barrier(PIPE_ALL);
        }
        ghash_load_tile_2048(gin, c_start, inPP0, inPP1, u, Y0, Y1, Y2, Y3);
        for (uint64_t tile = 1ULL; tile < n_tiles; ++tile) {
            auto cur0 = parity ? Z0 : Y0, cur1 = parity ? Z1 : Y1, cur2 = parity ? Z2 : Y2, cur3 = parity ? Z3 : Y3;
            auto nxt0 = parity ? Y0 : Z0, nxt1 = parity ? Y1 : Z1, nxt2 = parity ? Y2 : Z2, nxt3 = parity ? Y3 : Z3;
            ghash_load_tile_2048(gin, c_start + tile * GHASH_L, inPP0, inPP1, u, nxt0, nxt1, nxt2, nxt3);
            ghash_mul_word_2048(0u, cur0, tab, c_3fc, nxt0, nxt1, nxt2, nxt3, u, w, t);
            ghash_mul_word_2048(1u, cur1, tab, c_3fc, nxt0, nxt1, nxt2, nxt3, u, w, t);
            ghash_mul_word_2048(2u, cur2, tab, c_3fc, nxt0, nxt1, nxt2, nxt3, u, w, t);
            ghash_mul_word_2048(3u, cur3, tab, c_3fc, nxt0, nxt1, nxt2, nxt3, u, w, t);
            parity ^= 1u;
        }
    }

    // Load H^1 byte-table into tabBuf and fold the GHASH_L lanes + remaining tail blocks in scalar!
    pipe_barrier(PIPE_ALL);
    DataCopy(tab, gtab_h1, 16384);
    pipe_barrier(PIPE_ALL);

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    if (n_tiles >= 1ULL) {
        auto fin0 = parity ? Z0 : Y0, fin1 = parity ? Z1 : Y1, fin2 = parity ? Z2 : Y2, fin3 = parity ? Z3 : Y3;
        for (uint32_t j = 0u; j < GHASH_L; ++j) {
            a0 ^= fin0.GetValue(j);
            a1 ^= fin1.GetValue(j);
            a2 ^= fin2.GetValue(j);
            a3 ^= fin3.GetValue(j);
            ghash_mul_h1_scalar(a0, a1, a2, a3, tab);
        }
    }

    const __gm__ uint32_t* g_in_raw = (const __gm__ uint32_t*)in_gm;
    for (uint64_t pos = c_start + n_tiles * GHASH_L; pos < c_end; ++pos) {
        uint64_t o = pos * 4ULL;
        a0 ^= g_in_raw[o + 0]; a1 ^= g_in_raw[o + 1];
        a2 ^= g_in_raw[o + 2]; a3 ^= g_in_raw[o + 3];
        ghash_mul_h1_scalar(a0, a1, a2, a3, tab);
    }

    // Write 32B-aligned per-core partial via MTE3 DMA (ZERO inter-core scalar L1D cacheline false sharing!)
    c_3fc.SetValue(0, a0);
    c_3fc.SetValue(1, a1);
    c_3fc.SetValue(2, a2);
    c_3fc.SetValue(3, a3);
    c_3fc.SetValue(4, 0u);
    c_3fc.SetValue(5, 0u);
    c_3fc.SetValue(6, 0u);
    c_3fc.SetValue(7, 0u);
    pipe_barrier(PIPE_ALL);
    DataCopy(gout[blk * 8ULL], c_3fc, 8);
    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// v13.2 Kernel 4: 48-AIV Batched Multi-Key SM4-GCM Uniform (L=256, 100% UB!)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm4_gcm_batch_uniform_cann(
    GM_ADDR keys_gm, GM_ADDR ivs_gm, GM_ADDR aads_gm, GM_ADDR in_gm, GM_ADDR out_gm,
    GM_ADDR tags_gm, GM_ADDR valid_gm, GM_ADDR tab_gm,
    uint64_t n_msgs, uint64_t aad_len, uint64_t msg_len,
    uint32_t tag_len, uint32_t is_decrypt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: 64(m4) + 32(rk) + 15(state) + 12(sc) + 8(btab) + 8(rawTab) + 6(aux) + 32(dma+ct+idx8) = 177 KB < 192 KB!
    TBuf<TPosition::VECCALC> m4Buf, rkBuf, stBuf, scBuf, btabBuf, rawTabBuf, auxBuf, dmaBufT, ctSlabT, idxDe8T, idxIn8T;
    pipe.InitBuffer(m4Buf,     4 * 16 * GB_L * 4);
    pipe.InitBuffer(rkBuf,     32 * GB_L * 4);
    pipe.InitBuffer(stBuf,     15 * GB_L * 4);
    pipe.InitBuffer(scBuf,     12 * GB_L * 4);
    pipe.InitBuffer(btabBuf,   8 * 1024);
    pipe.InitBuffer(rawTabBuf, 8 * 1024);
    pipe.InitBuffer(auxBuf,    6 * 1024);
    pipe.InitBuffer(dmaBufT,   8 * GB_L * 4);
    pipe.InitBuffer(ctSlabT,   8 * GB_L * 4);
    pipe.InitBuffer(idxDe8T,   8 * GB_L * 4);
    pipe.InitBuffer(idxIn8T,   8 * GB_L * 4);

    auto m4All = m4Buf.Get<uint32_t>();
    auto M0 = m4All[0], M1 = m4All[16 * GB_L], M2 = m4All[32 * GB_L], M3 = m4All[48 * GB_L];
    auto RK = rkBuf.Get<uint32_t>();
    auto st = stBuf.Get<uint32_t>();
    auto X0 = st[0], X1 = st[GB_L], X2 = st[2 * GB_L], X3 = st[3 * GB_L];
    auto Y0 = st[4 * GB_L], Y1 = st[5 * GB_L], Y2 = st[6 * GB_L], Y3 = st[7 * GB_L];
    auto IV0 = st[8 * GB_L], IV1 = st[9 * GB_L], IV2 = st[10 * GB_L];
    auto J0 = st[11 * GB_L], J1 = st[12 * GB_L], J2 = st[13 * GB_L], J3 = st[14 * GB_L];

    auto sc = scBuf.Get<uint32_t>();
    auto s0 = sc[0], s1 = sc[GB_L], s2 = sc[2 * GB_L], s3 = sc[3 * GB_L];
    auto z0 = sc[4 * GB_L], z1 = sc[5 * GB_L], z2 = sc[6 * GB_L], z3 = sc[7 * GB_L];
    auto ioBuf = sc[8 * GB_L]; // 4 * GB_L u32 = 4 KiB AoS chunk!

    auto btabs = btabBuf.Get<uint32_t>();
    auto B0 = btabs[0], B1 = btabs[256], B2 = btabs[512], B3 = btabs[768];
    auto K0 = btabs[1024], K1 = btabs[1280], K2 = btabs[1536], K3 = btabs[1792];

    auto rawTabs = rawTabBuf.Get<uint32_t>();
    auto T0 = rawTabs[0], T1 = rawTabs[256], T2 = rawTabs[512], T3 = rawTabs[768];
    auto TK0 = rawTabs[1024], TK1 = rawTabs[1280], TK2 = rawTabs[1536], TK3 = rawTabs[1792];

    auto aux = auxBuf.Get<uint32_t>();
    auto laneOff4 = aux[0];           // 256 u32
    auto r4Tab    = aux[256];         // 64 u32 (first 16 used)
    auto c_3fc    = aux[320];         // 64 u32
    auto c_0f     = aux[384];         // 64 u32
    auto c_e1     = aux[448];         // 64 u32
    auto idxInter = aux[512];         // 1024 u32 = 256 * 4 interleave gather indices for X3,X2,X1,X0!
    auto dmaBuf   = dmaBufT.Get<uint32_t>();
    auto ctSlab   = ctSlabT.Get<uint32_t>();
    auto idxDe8   = idxDe8T.Get<uint32_t>();
    auto idxIn8   = idxIn8T.Get<uint32_t>();

    GlobalTensor<uint32_t> gtab;
    gtab.SetGlobalBuffer((__gm__ uint32_t*)tab_gm, 2048);
    DataCopy(rawTabs, gtab, 2048);
    pipe_barrier(PIPE_ALL);
    sm4_make_bswap_tables(btabs[0], rawTabs[0]);
    sm4_make_bswap_tables(btabs[1024], rawTabs[1024]);

    static constexpr uint32_t R4_INIT[16] = {
        0x00000000u, 0x1c200000u, 0x38400000u, 0x24600000u,
        0x70800000u, 0x6ca00000u, 0x48c00000u, 0x54e00000u,
        0xe1000000u, 0xfd200000u, 0xd9400000u, 0xc5600000u,
        0x91800000u, 0x8da00000u, 0xa9c00000u, 0xb5e00000u
    };
    for (uint32_t i = 0; i < 16u; ++i) r4Tab.SetValue(i, R4_INIT[i]);
    for (uint32_t m = 0; m < GB_L; ++m) {
        laneOff4.SetValue(m, m * 4u);
        idxInter.SetValue(4u * m + 0u, 3u * GB_L * 4u + m * 4u);
        idxInter.SetValue(4u * m + 1u, 2u * GB_L * 4u + m * 4u);
        idxInter.SetValue(4u * m + 2u, 1u * GB_L * 4u + m * 4u);
        idxInter.SetValue(4u * m + 3u, 0u * GB_L * 4u + m * 4u);
        for (uint32_t w = 0; w < 8u; ++w) {
            idxDe8.SetValue(w * GB_L + m, (8u * m + w) * 4u);
            idxIn8.SetValue(8u * m + w, w * GB_L * 4u + m * 4u);
        }
    }
    Duplicate(c_3fc, (uint32_t)0x000003FCu, 64);
    Duplicate(c_0f,  (uint32_t)0x0000000Fu, 64);
    Duplicate(c_e1,  (uint32_t)0xE1000000u, 64);
    pipe_barrier(PIPE_ALL);

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    uint64_t n_tiles_tot = n_msgs / GB_L;
    uint64_t tail_start = n_tiles_tot * GB_L;

    GlobalTensor<uint32_t> gkeys, givs, gaads, gin, gout, gtags;
    gkeys.SetGlobalBuffer((__gm__ uint32_t*)keys_gm, n_msgs * 4ULL);
    givs.SetGlobalBuffer((__gm__ uint32_t*)ivs_gm, n_msgs * 3ULL);
    if (aad_len > 0) gaads.SetGlobalBuffer((__gm__ uint32_t*)aads_gm, (n_msgs * aad_len + 3ULL) / 4ULL);
    if (msg_len > 0) {
        gin.SetGlobalBuffer((__gm__ uint32_t*)in_gm, (n_msgs * msg_len + 3ULL) / 4ULL);
        gout.SetGlobalBuffer((__gm__ uint32_t*)out_gm, (n_msgs * msg_len + 3ULL) / 4ULL);
    }
    if (tag_len == 16u) gtags.SetGlobalBuffer((__gm__ uint32_t*)tags_gm, n_msgs * 4ULL);

    static constexpr uint32_t FK_B[4] = {0xc6bab1a3u, 0x5033aa56u, 0x97917d67u, 0xdc2270b2u};
    static constexpr uint32_t CK_B[32] = {
        0x150e0700u,0x312a231cu,0x4d463f38u,0x69625b54u,0x857e7770u,0xa19a938cu,0xbdb6afa8u,0xd9d2cbc4u,
        0xf5eee7e0u,0x110a03fcu,0x2d261f18u,0x49423b34u,0x655e5750u,0x817a736cu,0x9d968f88u,0xb9b2aba4u,
        0xd5cec7c0u,0xf1eae3dcu,0x0d06fff8u,0x29221b14u,0x453e3730u,0x615a534cu,0x7d766f68u,0x99928b84u,
        0xb5aea7a0u,0xd1cac3bcu,0xede6dfd8u,0x0902fbf4u,0x251e1710u,0x413a332cu,0x5d564f48u,0x79726b64u
    };

    uint64_t n_aad_blks = aad_len / 16ULL;
    uint64_t n_msg_blks = msg_len / 16ULL;
    uint64_t aad_stride_blks = (aad_len >= 16ULL && (aad_len % 32ULL) == 0ULL) ? ((aad_len - 16ULL) / 32ULL) : 0ULL;
    uint64_t msg_stride_blks = (msg_len >= 16ULL && (msg_len % 32ULL) == 0ULL) ? ((msg_len - 16ULL) / 32ULL) : 0ULL;
    // Note: 16B is 0.5 of a 32B block; use scalar DataCopy or 32B aligned gather when msg_len % 32 == 0!
    constexpr int32_t N16 = (int32_t)(GB_L * 2u);
    constexpr uint8_t REPS = (uint8_t)(GB_L / 64u);

    for (uint64_t tile = blk; tile < n_tiles_tot; tile += bnum) {
        uint64_t m0 = tile * GB_L;

        // 1. Load 256 keys (4 KiB contiguous) -> de-interleave into X0..X3 (raw GM bytes = bswap domain!)
        DataCopy(ioBuf, gkeys[m0 * 4ULL], GB_L * 4u);
        pipe_barrier(PIPE_ALL);
        gb_deinterleave_256(ioBuf, z0, X0, X1, X2, X3);

        // 2. Vectorized SM4 Key Schedule in bswap domain -> RK[0..31] in UB!
        Duplicate(s0, FK_B[0], 64); vec_xor3_bcast(X0, X0, s0, s1, s2, REPS);
        Duplicate(s0, FK_B[1], 64); vec_xor3_bcast(X1, X1, s0, s1, s2, REPS);
        Duplicate(s0, FK_B[2], 64); vec_xor3_bcast(X2, X2, s0, s1, s2, REPS);
        Duplicate(s0, FK_B[3], 64); vec_xor3_bcast(X3, X3, s0, s1, s2, REPS);
        for (uint32_t r = 0u; r < 32u; r += 4u) {
            Duplicate(s3, CK_B[r + 0u], 64);
            vec_xor3(s0, X1, X2, s1, s2, N16); vec_xor3(s0, s0, X3, s1, s2, N16); vec_xor3_bcast(s0, s0, s3, s1, s2, REPS);
            sm4_t4_apply_t<GB_L>(X0, s0, K0, K1, K2, K3, c_3fc, s1, s2);
            DataCopy(RK[(r + 0u) * GB_L], X0, GB_L);

            Duplicate(s3, CK_B[r + 1u], 64);
            vec_xor3(s0, X2, X3, s1, s2, N16); vec_xor3(s0, s0, X0, s1, s2, N16); vec_xor3_bcast(s0, s0, s3, s1, s2, REPS);
            sm4_t4_apply_t<GB_L>(X1, s0, K0, K1, K2, K3, c_3fc, s1, s2);
            DataCopy(RK[(r + 1u) * GB_L], X1, GB_L);

            Duplicate(s3, CK_B[r + 2u], 64);
            vec_xor3(s0, X3, X0, s1, s2, N16); vec_xor3(s0, s0, X1, s1, s2, N16); vec_xor3_bcast(s0, s0, s3, s1, s2, REPS);
            sm4_t4_apply_t<GB_L>(X2, s0, K0, K1, K2, K3, c_3fc, s1, s2);
            DataCopy(RK[(r + 2u) * GB_L], X2, GB_L);

            Duplicate(s3, CK_B[r + 3u], 64);
            vec_xor3(s0, X0, X1, s1, s2, N16); vec_xor3(s0, s0, X2, s1, s2, N16); vec_xor3_bcast(s0, s0, s3, s1, s2, REPS);
            sm4_t4_apply_t<GB_L>(X3, s0, K0, K1, K2, K3, c_3fc, s1, s2);
            DataCopy(RK[(r + 3u) * GB_L], X3, GB_L);
        }

        // 3. Compute H = SM4_K(0) -> bswap to BE -> build per-lane 4-bit Shoup table M4[0..15] in UB!
        Duplicate(X0, 0u, GB_L); Duplicate(X1, 0u, GB_L); Duplicate(X2, 0u, GB_L); Duplicate(X3, 0u, GB_L);
        gb_sm4_encrypt_256(X0, X1, X2, X3, RK, B0, B1, B2, B3, c_3fc, s0, s1, s2);
        // Output of SM4 is (X3, X2, X1, X0) in bswap domain -> bswap to BE into M4[8]!
        DataCopy(M0[8 * GB_L], X3, GB_L); vec_bswap32_fast(M0[8 * GB_L], s0, s1, GB_L);
        DataCopy(M1[8 * GB_L], X2, GB_L); vec_bswap32_fast(M1[8 * GB_L], s0, s1, GB_L);
        DataCopy(M2[8 * GB_L], X1, GB_L); vec_bswap32_fast(M2[8 * GB_L], s0, s1, GB_L);
        DataCopy(M3[8 * GB_L], X0, GB_L); vec_bswap32_fast(M3[8 * GB_L], s0, s1, GB_L);

        Duplicate(M0[0], 0u, GB_L); Duplicate(M1[0], 0u, GB_L);
        Duplicate(M2[0], 0u, GB_L); Duplicate(M3[0], 0u, GB_L);
        gb_gf_mul_x_256(M0[4 * GB_L], M1[4 * GB_L], M2[4 * GB_L], M3[4 * GB_L],
                        M0[8 * GB_L], M1[8 * GB_L], M2[8 * GB_L], M3[8 * GB_L], c_e1, s0, s1);
        gb_gf_mul_x_256(M0[2 * GB_L], M1[2 * GB_L], M2[2 * GB_L], M3[2 * GB_L],
                        M0[4 * GB_L], M1[4 * GB_L], M2[4 * GB_L], M3[4 * GB_L], c_e1, s0, s1);
        gb_gf_mul_x_256(M0[1 * GB_L], M1[1 * GB_L], M2[1 * GB_L], M3[1 * GB_L],
                        M0[2 * GB_L], M1[2 * GB_L], M2[2 * GB_L], M3[2 * GB_L], c_e1, s0, s1);
        for (uint32_t i = 2u; i < 16u; i <<= 1) {
            for (uint32_t j = 1u; j < i; ++j) {
                vec_xor3(M0[(i + j) * GB_L], M0[i * GB_L], M0[j * GB_L], s0, s1, N16);
                vec_xor3(M1[(i + j) * GB_L], M1[i * GB_L], M1[j * GB_L], s0, s1, N16);
                vec_xor3(M2[(i + j) * GB_L], M2[i * GB_L], M2[j * GB_L], s0, s1, N16);
                vec_xor3(M3[(i + j) * GB_L], M3[i * GB_L], M3[j * GB_L], s0, s1, N16);
            }
        }

        // 4. Load 256 IVs (12B each = 768 u32) -> unpack into IV0, IV1, IV2 (raw GM bytes = bswap domain!)
        DataCopy(ioBuf, givs[m0 * 3ULL], GB_L * 3u);
        pipe_barrier(PIPE_ALL);
        for (uint32_t m = 0; m < GB_L; ++m) {
            IV0.SetValue(m, ioBuf.GetValue(3u * m + 0u));
            IV1.SetValue(m, ioBuf.GetValue(3u * m + 1u));
            IV2.SetValue(m, ioBuf.GetValue(3u * m + 2u));
        }
        pipe_barrier(PIPE_ALL);

        // 5. Compute J0E = SM4_K(IV || 1) -> store in J0..J3 (raw GM bytes = bswap domain!)
        DataCopy(X0, IV0, GB_L); DataCopy(X1, IV1, GB_L); DataCopy(X2, IV2, GB_L);
        Duplicate(X3, 0x01000000u, GB_L);
        gb_sm4_encrypt_256(X0, X1, X2, X3, RK, B0, B1, B2, B3, c_3fc, s0, s1, s2);
        DataCopy(J0, X3, GB_L); DataCopy(J1, X2, GB_L); DataCopy(J2, X1, GB_L); DataCopy(J3, X0, GB_L);

        // 6. Initialize GHASH Y = 0 and absorb AAD blocks
        Duplicate(Y0, 0u, GB_L); Duplicate(Y1, 0u, GB_L);
        Duplicate(Y2, 0u, GB_L); Duplicate(Y3, 0u, GB_L);

        const __gm__ uint32_t* gaad_raw = (const __gm__ uint32_t*)aads_gm;
        for (uint64_t b = 0; b < n_aad_blks; ++b) {
            for (uint32_t m = 0; m < GB_L; ++m) {
                uint64_t o = (m0 + m) * (n_aad_blks * 4ULL) + b * 4ULL;
                ioBuf.SetValue(4u * m + 0u, gaad_raw[o + 0]);
                ioBuf.SetValue(4u * m + 1u, gaad_raw[o + 1]);
                ioBuf.SetValue(4u * m + 2u, gaad_raw[o + 2]);
                ioBuf.SetValue(4u * m + 3u, gaad_raw[o + 3]);
            }
            pipe_barrier(PIPE_ALL);
            gb_deinterleave_256(ioBuf, z0, X0, X1, X2, X3);
            vec_bswap32_fast(X0, s0, s1, GB_L); vec_bswap32_fast(X1, s0, s1, GB_L);
            vec_bswap32_fast(X2, s0, s1, GB_L); vec_bswap32_fast(X3, s0, s1, GB_L);
            vec_xor_inplace(Y0, X0, s0, N16); vec_xor_inplace(Y1, X1, s0, N16);
            vec_xor_inplace(Y2, X2, s0, N16); vec_xor_inplace(Y3, X3, s0, N16);
            gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);
        }

        const __gm__ uint32_t* gin_raw = (const __gm__ uint32_t*)in_gm;
        __gm__ uint32_t* gout_raw = (__gm__ uint32_t*)out_gm;
        bool use_dma32 = (n_msg_blks >= 2ULL && (n_msg_blks % 2ULL) == 0ULL && ((msg_len - 32ULL) / 32ULL) <= 65535ULL);
        uint16_t dma_gap32 = use_dma32 ? (uint16_t)((msg_len - 32ULL) / 32ULL) : 0u;

        if (!is_decrypt) {
            if (use_dma32) {
                DataCopyParams lp((uint16_t)GB_L, 1u, dma_gap32, 0u);
                DataCopyParams sp((uint16_t)GB_L, 1u, 0u, dma_gap32);
                for (uint64_t b = 0; b < n_msg_blks; b += 2ULL) {
                    // 1-instruction 2D strided MTE2 loads 256 msgs x 32B (2 blocks!) concurrently with SM4 A!
                    DataCopy(dmaBuf, gin[m0 * (n_msg_blks * 4ULL) + b * 4ULL], lp);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    // Block A (ctr = b + 2)
                    DataCopy(X0, IV0, GB_L); DataCopy(X1, IV1, GB_L); DataCopy(X2, IV2, GB_L);
                    Duplicate(X3, bswap32_s((uint32_t)(b + 2ULL)), GB_L);
                    gb_sm4_encrypt_256(X0, X1, X2, X3, RK, B0, B1, B2, B3, c_3fc, s0, s1, s2);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Gather(z0, dmaBuf, idxDe8[0u * GB_L], 0u, GB_L);
                    Gather(z1, dmaBuf, idxDe8[1u * GB_L], 0u, GB_L);
                    Gather(z2, dmaBuf, idxDe8[2u * GB_L], 0u, GB_L);
                    Gather(z3, dmaBuf, idxDe8[3u * GB_L], 0u, GB_L);
                    vec_xor_inplace(X3, z0, s0, N16);
                    vec_xor_inplace(X2, z1, s0, N16);
                    vec_xor_inplace(X1, z2, s0, N16);
                    vec_xor_inplace(X0, z3, s0, N16);
                    DataCopy(ctSlab[0u * GB_L], X3, GB_L); DataCopy(ctSlab[1u * GB_L], X2, GB_L);
                    DataCopy(ctSlab[2u * GB_L], X1, GB_L); DataCopy(ctSlab[3u * GB_L], X0, GB_L);
                    vec_bswap32_fast(X3, s0, s1, GB_L); vec_bswap32_fast(X2, s0, s1, GB_L);
                    vec_bswap32_fast(X1, s0, s1, GB_L); vec_bswap32_fast(X0, s0, s1, GB_L);
                    vec_xor_inplace(Y0, X3, s0, N16); vec_xor_inplace(Y1, X2, s0, N16);
                    vec_xor_inplace(Y2, X1, s0, N16); vec_xor_inplace(Y3, X0, s0, N16);
                    gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);

                    // Block B (ctr = b + 3)
                    DataCopy(X0, IV0, GB_L); DataCopy(X1, IV1, GB_L); DataCopy(X2, IV2, GB_L);
                    Duplicate(X3, bswap32_s((uint32_t)(b + 3ULL)), GB_L);
                    gb_sm4_encrypt_256(X0, X1, X2, X3, RK, B0, B1, B2, B3, c_3fc, s0, s1, s2);
                    Gather(z0, dmaBuf, idxDe8[4u * GB_L], 0u, GB_L);
                    Gather(z1, dmaBuf, idxDe8[5u * GB_L], 0u, GB_L);
                    Gather(z2, dmaBuf, idxDe8[6u * GB_L], 0u, GB_L);
                    Gather(z3, dmaBuf, idxDe8[7u * GB_L], 0u, GB_L);
                    vec_xor_inplace(X3, z0, s0, N16);
                    vec_xor_inplace(X2, z1, s0, N16);
                    vec_xor_inplace(X1, z2, s0, N16);
                    vec_xor_inplace(X0, z3, s0, N16);
                    DataCopy(ctSlab[4u * GB_L], X3, GB_L); DataCopy(ctSlab[5u * GB_L], X2, GB_L);
                    DataCopy(ctSlab[6u * GB_L], X1, GB_L); DataCopy(ctSlab[7u * GB_L], X0, GB_L);
                    pipe_barrier(PIPE_V);
                    // Interleave all 256 x 32B CT into dmaBuf and launch 2D MTE3 concurrently with GHASH B!
                    Gather(dmaBuf, ctSlab, idxIn8, 0u, GB_L * 8u);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    DataCopy(gout[m0 * (n_msg_blks * 4ULL) + b * 4ULL], dmaBuf, sp);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);

                    vec_bswap32_fast(X3, s0, s1, GB_L); vec_bswap32_fast(X2, s0, s1, GB_L);
                    vec_bswap32_fast(X1, s0, s1, GB_L); vec_bswap32_fast(X0, s0, s1, GB_L);
                    vec_xor_inplace(Y0, X3, s0, N16); vec_xor_inplace(Y1, X2, s0, N16);
                    vec_xor_inplace(Y2, X1, s0, N16); vec_xor_inplace(Y3, X0, s0, N16);
                    gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                }
            } else {
                for (uint64_t b = 0; b < n_msg_blks; ++b) {
                    DataCopy(X0, IV0, GB_L); DataCopy(X1, IV1, GB_L); DataCopy(X2, IV2, GB_L);
                    Duplicate(X3, bswap32_s((uint32_t)(b + 2ULL)), GB_L);
                    gb_sm4_encrypt_256(X0, X1, X2, X3, RK, B0, B1, B2, B3, c_3fc, s0, s1, s2);
                    for (uint32_t m = 0; m < GB_L; ++m) {
                        uint64_t o = (m0 + m) * (n_msg_blks * 4ULL) + b * 4ULL;
                        ioBuf.SetValue(4u * m + 0u, gin_raw[o + 0]);
                        ioBuf.SetValue(4u * m + 1u, gin_raw[o + 1]);
                        ioBuf.SetValue(4u * m + 2u, gin_raw[o + 2]);
                        ioBuf.SetValue(4u * m + 3u, gin_raw[o + 3]);
                    }
                    pipe_barrier(PIPE_ALL);
                    gb_deinterleave_256(ioBuf, s0, z0, z1, z2, z3);
                    vec_xor_inplace(X3, z0, s0, N16); vec_xor_inplace(X2, z1, s0, N16);
                    vec_xor_inplace(X1, z2, s0, N16); vec_xor_inplace(X0, z3, s0, N16);
                    Gather(ioBuf, st, idxInter, 0u, GB_L * 4u);
                    pipe_barrier(PIPE_ALL);
                    for (uint32_t m = 0; m < GB_L; ++m) {
                        uint64_t o = (m0 + m) * (n_msg_blks * 4ULL) + b * 4ULL;
                        gout_raw[o + 0] = ioBuf.GetValue(4u * m + 0u);
                        gout_raw[o + 1] = ioBuf.GetValue(4u * m + 1u);
                        gout_raw[o + 2] = ioBuf.GetValue(4u * m + 2u);
                        gout_raw[o + 3] = ioBuf.GetValue(4u * m + 3u);
                    }
                    vec_bswap32_fast(X3, s0, s1, GB_L); vec_bswap32_fast(X2, s0, s1, GB_L);
                    vec_bswap32_fast(X1, s0, s1, GB_L); vec_bswap32_fast(X0, s0, s1, GB_L);
                    vec_xor_inplace(Y0, X3, s0, N16); vec_xor_inplace(Y1, X2, s0, N16);
                    vec_xor_inplace(Y2, X1, s0, N16); vec_xor_inplace(Y3, X0, s0, N16);
                    gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);
                }
            }

            // Final length block
            uint64_t abits = aad_len << 3, mbits = msg_len << 3;
            Duplicate(s0, (uint32_t)(abits >> 32), 64); vec_xor3_bcast(Y0, Y0, s0, s1, s2, REPS);
            Duplicate(s0, (uint32_t)(abits),       64); vec_xor3_bcast(Y1, Y1, s0, s1, s2, REPS);
            Duplicate(s0, (uint32_t)(mbits >> 32), 64); vec_xor3_bcast(Y2, Y2, s0, s1, s2, REPS);
            Duplicate(s0, (uint32_t)(mbits),       64); vec_xor3_bcast(Y3, Y3, s0, s1, s2, REPS);
            gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);

            // Convert Y to raw GM bytes and XOR with J0E -> write tags via MTE3 DMA when tag_len == 16!
            vec_bswap32_fast(Y0, s0, s1, GB_L); vec_bswap32_fast(Y1, s0, s1, GB_L);
            vec_bswap32_fast(Y2, s0, s1, GB_L); vec_bswap32_fast(Y3, s0, s1, GB_L);
            vec_xor_inplace(Y0, J0, s0, N16); vec_xor_inplace(Y1, J1, s0, N16);
            vec_xor_inplace(Y2, J2, s0, N16); vec_xor_inplace(Y3, J3, s0, N16);
            if (tag_len == 16u) {
                DataCopy(X3, Y0, GB_L); DataCopy(X2, Y1, GB_L);
                DataCopy(X1, Y2, GB_L); DataCopy(X0, Y3, GB_L);
                Gather(ioBuf, st, idxInter, 0u, GB_L * 4u);
                pipe_barrier(PIPE_ALL);
                DataCopy(gtags[m0 * 4ULL], ioBuf, GB_L * 4u);
                pipe_barrier(PIPE_ALL);
            } else {
                pipe_barrier(PIPE_ALL);
                __gm__ uint8_t* gtag_u8 = (__gm__ uint8_t*)tags_gm;
                for (uint32_t m = 0; m < GB_L; ++m) {
                    uint32_t tw[4] = {Y0.GetValue(m), Y1.GetValue(m), Y2.GetValue(m), Y3.GetValue(m)};
                    __gm__ uint8_t* dst = gtag_u8 + (m0 + m) * (uint64_t)tag_len;
                    for (uint32_t i = 0; i < tag_len; ++i) {
                        dst[i] = (uint8_t)((tw[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu);
                    }
                }
            }
        } else {
            // RUP-safe Decrypt Pass 1: GHASH all ciphertext blocks first!
            if (use_dma32) {
                DataCopyParams lp((uint16_t)GB_L, 1u, dma_gap32, 0u);
                for (uint64_t b = 0; b < n_msg_blks; b += 2ULL) {
                    DataCopy(dmaBuf, gin[m0 * (n_msg_blks * 4ULL) + b * 4ULL], lp);
                    pipe_barrier(PIPE_ALL);
                    Gather(X0, dmaBuf, idxDe8[0u * GB_L], 0u, GB_L);
                    Gather(X1, dmaBuf, idxDe8[1u * GB_L], 0u, GB_L);
                    Gather(X2, dmaBuf, idxDe8[2u * GB_L], 0u, GB_L);
                    Gather(X3, dmaBuf, idxDe8[3u * GB_L], 0u, GB_L);
                    vec_bswap32_fast(X0, s0, s1, GB_L); vec_bswap32_fast(X1, s0, s1, GB_L);
                    vec_bswap32_fast(X2, s0, s1, GB_L); vec_bswap32_fast(X3, s0, s1, GB_L);
                    vec_xor_inplace(Y0, X0, s0, N16); vec_xor_inplace(Y1, X1, s0, N16);
                    vec_xor_inplace(Y2, X2, s0, N16); vec_xor_inplace(Y3, X3, s0, N16);
                    gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);

                    Gather(X0, dmaBuf, idxDe8[4u * GB_L], 0u, GB_L);
                    Gather(X1, dmaBuf, idxDe8[5u * GB_L], 0u, GB_L);
                    Gather(X2, dmaBuf, idxDe8[6u * GB_L], 0u, GB_L);
                    Gather(X3, dmaBuf, idxDe8[7u * GB_L], 0u, GB_L);
                    vec_bswap32_fast(X0, s0, s1, GB_L); vec_bswap32_fast(X1, s0, s1, GB_L);
                    vec_bswap32_fast(X2, s0, s1, GB_L); vec_bswap32_fast(X3, s0, s1, GB_L);
                    vec_xor_inplace(Y0, X0, s0, N16); vec_xor_inplace(Y1, X1, s0, N16);
                    vec_xor_inplace(Y2, X2, s0, N16); vec_xor_inplace(Y3, X3, s0, N16);
                    gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);
                }
            } else {
                for (uint64_t b = 0; b < n_msg_blks; ++b) {
                    for (uint32_t m = 0; m < GB_L; ++m) {
                        uint64_t o = (m0 + m) * (n_msg_blks * 4ULL) + b * 4ULL;
                        ioBuf.SetValue(4u * m + 0u, gin_raw[o + 0]);
                        ioBuf.SetValue(4u * m + 1u, gin_raw[o + 1]);
                        ioBuf.SetValue(4u * m + 2u, gin_raw[o + 2]);
                        ioBuf.SetValue(4u * m + 3u, gin_raw[o + 3]);
                    }
                    pipe_barrier(PIPE_ALL);
                    gb_deinterleave_256(ioBuf, z0, X0, X1, X2, X3);
                    vec_bswap32_fast(X0, s0, s1, GB_L); vec_bswap32_fast(X1, s0, s1, GB_L);
                    vec_bswap32_fast(X2, s0, s1, GB_L); vec_bswap32_fast(X3, s0, s1, GB_L);
                    vec_xor_inplace(Y0, X0, s0, N16); vec_xor_inplace(Y1, X1, s0, N16);
                    vec_xor_inplace(Y2, X2, s0, N16); vec_xor_inplace(Y3, X3, s0, N16);
                    gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);
                }
            }
            uint64_t abits = aad_len << 3, mbits = msg_len << 3;
            Duplicate(s0, (uint32_t)(abits >> 32), 64); vec_xor3_bcast(Y0, Y0, s0, s1, s2, REPS);
            Duplicate(s0, (uint32_t)(abits),       64); vec_xor3_bcast(Y1, Y1, s0, s1, s2, REPS);
            Duplicate(s0, (uint32_t)(mbits >> 32), 64); vec_xor3_bcast(Y2, Y2, s0, s1, s2, REPS);
            Duplicate(s0, (uint32_t)(mbits),       64); vec_xor3_bcast(Y3, Y3, s0, s1, s2, REPS);
            gb_shoup4_mul_256(Y0, Y1, Y2, Y3, M0, M1, M2, M3, r4Tab, laneOff4, c_0f, z0, z1, z2, z3, s0, s1, s2);

            vec_bswap32_fast(Y0, s0, s1, GB_L); vec_bswap32_fast(Y1, s0, s1, GB_L);
            vec_bswap32_fast(Y2, s0, s1, GB_L); vec_bswap32_fast(Y3, s0, s1, GB_L);
            vec_xor_inplace(Y0, J0, s0, N16); vec_xor_inplace(Y1, J1, s0, N16);
            vec_xor_inplace(Y2, J2, s0, N16); vec_xor_inplace(Y3, J3, s0, N16);
            pipe_barrier(PIPE_ALL);

            const __gm__ uint8_t* gtag_u8 = (const __gm__ uint8_t*)tags_gm;
            __gm__ uint8_t* gval_u8 = (__gm__ uint8_t*)valid_gm;
            for (uint32_t m = 0; m < GB_L; ++m) {
                uint32_t tw[4] = {Y0.GetValue(m), Y1.GetValue(m), Y2.GetValue(m), Y3.GetValue(m)};
                const __gm__ uint8_t* exp = gtag_u8 + (m0 + m) * (uint64_t)tag_len;
                uint32_t diff = 0u;
                for (uint32_t i = 0; i < tag_len; ++i) {
                    uint8_t got = (uint8_t)((tw[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu);
                    diff |= (uint32_t)(got ^ exp[i]);
                }
                uint8_t ok = (diff == 0u) ? 1u : 0u;
                gval_u8[m0 + m] = ok;
                Y0.SetValue(m, ok ? 0xFFFFFFFFu : 0x00000000u);
            }
            pipe_barrier(PIPE_ALL);

            // Pass 2: Decrypt and mask by Y0 (invalid messages emit all zeros!)
            if (use_dma32) {
                DataCopyParams lp((uint16_t)GB_L, 1u, dma_gap32, 0u);
                DataCopyParams sp((uint16_t)GB_L, 1u, 0u, dma_gap32);
                for (uint64_t b = 0; b < n_msg_blks; b += 2ULL) {
                    DataCopy(dmaBuf, gin[m0 * (n_msg_blks * 4ULL) + b * 4ULL], lp);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    DataCopy(X0, IV0, GB_L); DataCopy(X1, IV1, GB_L); DataCopy(X2, IV2, GB_L);
                    Duplicate(X3, bswap32_s((uint32_t)(b + 2ULL)), GB_L);
                    gb_sm4_encrypt_256(X0, X1, X2, X3, RK, B0, B1, B2, B3, c_3fc, s0, s1, s2);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Gather(z0, dmaBuf, idxDe8[0u * GB_L], 0u, GB_L);
                    Gather(z1, dmaBuf, idxDe8[1u * GB_L], 0u, GB_L);
                    Gather(z2, dmaBuf, idxDe8[2u * GB_L], 0u, GB_L);
                    Gather(z3, dmaBuf, idxDe8[3u * GB_L], 0u, GB_L);
                    vec_xor_inplace(X3, z0, s0, N16); vec_xor_inplace(X2, z1, s0, N16);
                    vec_xor_inplace(X1, z2, s0, N16); vec_xor_inplace(X0, z3, s0, N16);
                    And(X3.ReinterpretCast<uint16_t>(), X3.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X2.ReinterpretCast<uint16_t>(), X2.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X1.ReinterpretCast<uint16_t>(), X1.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X0.ReinterpretCast<uint16_t>(), X0.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    DataCopy(ctSlab[0u * GB_L], X3, GB_L); DataCopy(ctSlab[1u * GB_L], X2, GB_L);
                    DataCopy(ctSlab[2u * GB_L], X1, GB_L); DataCopy(ctSlab[3u * GB_L], X0, GB_L);

                    DataCopy(X0, IV0, GB_L); DataCopy(X1, IV1, GB_L); DataCopy(X2, IV2, GB_L);
                    Duplicate(X3, bswap32_s((uint32_t)(b + 3ULL)), GB_L);
                    gb_sm4_encrypt_256(X0, X1, X2, X3, RK, B0, B1, B2, B3, c_3fc, s0, s1, s2);
                    Gather(z0, dmaBuf, idxDe8[4u * GB_L], 0u, GB_L);
                    Gather(z1, dmaBuf, idxDe8[5u * GB_L], 0u, GB_L);
                    Gather(z2, dmaBuf, idxDe8[6u * GB_L], 0u, GB_L);
                    Gather(z3, dmaBuf, idxDe8[7u * GB_L], 0u, GB_L);
                    vec_xor_inplace(X3, z0, s0, N16); vec_xor_inplace(X2, z1, s0, N16);
                    vec_xor_inplace(X1, z2, s0, N16); vec_xor_inplace(X0, z3, s0, N16);
                    And(X3.ReinterpretCast<uint16_t>(), X3.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X2.ReinterpretCast<uint16_t>(), X2.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X1.ReinterpretCast<uint16_t>(), X1.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X0.ReinterpretCast<uint16_t>(), X0.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    DataCopy(ctSlab[4u * GB_L], X3, GB_L); DataCopy(ctSlab[5u * GB_L], X2, GB_L);
                    DataCopy(ctSlab[6u * GB_L], X1, GB_L); DataCopy(ctSlab[7u * GB_L], X0, GB_L);
                    pipe_barrier(PIPE_V);

                    Gather(dmaBuf, ctSlab, idxIn8, 0u, GB_L * 8u);
                    pipe_barrier(PIPE_ALL);
                    DataCopy(gout[m0 * (n_msg_blks * 4ULL) + b * 4ULL], dmaBuf, sp);
                    pipe_barrier(PIPE_ALL);
                }
            } else {
                for (uint64_t b = 0; b < n_msg_blks; ++b) {
                    DataCopy(X0, IV0, GB_L); DataCopy(X1, IV1, GB_L); DataCopy(X2, IV2, GB_L);
                    Duplicate(X3, bswap32_s((uint32_t)(b + 2ULL)), GB_L);
                    gb_sm4_encrypt_256(X0, X1, X2, X3, RK, B0, B1, B2, B3, c_3fc, s0, s1, s2);
                    for (uint32_t m = 0; m < GB_L; ++m) {
                        uint64_t o = (m0 + m) * (n_msg_blks * 4ULL) + b * 4ULL;
                        ioBuf.SetValue(4u * m + 0u, gin_raw[o + 0]);
                        ioBuf.SetValue(4u * m + 1u, gin_raw[o + 1]);
                        ioBuf.SetValue(4u * m + 2u, gin_raw[o + 2]);
                        ioBuf.SetValue(4u * m + 3u, gin_raw[o + 3]);
                    }
                    pipe_barrier(PIPE_ALL);
                    gb_deinterleave_256(ioBuf, s0, z0, z1, z2, z3);
                    vec_xor_inplace(X3, z0, s0, N16); vec_xor_inplace(X2, z1, s0, N16);
                    vec_xor_inplace(X1, z2, s0, N16); vec_xor_inplace(X0, z3, s0, N16);
                    And(X3.ReinterpretCast<uint16_t>(), X3.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X2.ReinterpretCast<uint16_t>(), X2.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X1.ReinterpretCast<uint16_t>(), X1.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    And(X0.ReinterpretCast<uint16_t>(), X0.ReinterpretCast<uint16_t>(), Y0.ReinterpretCast<uint16_t>(), N16);
                    Gather(ioBuf, st, idxInter, 0u, GB_L * 4u);
                    pipe_barrier(PIPE_ALL);
                    for (uint32_t m = 0; m < GB_L; ++m) {
                        uint64_t o = (m0 + m) * (n_msg_blks * 4ULL) + b * 4ULL;
                        gout_raw[o + 0] = ioBuf.GetValue(4u * m + 0u);
                        gout_raw[o + 1] = ioBuf.GetValue(4u * m + 1u);
                        gout_raw[o + 2] = ioBuf.GetValue(4u * m + 2u);
                        gout_raw[o + 3] = ioBuf.GetValue(4u * m + 3u);
                    }
                }
            }
        }
    }

    if (blk == 0 && tail_start < n_msgs) {
        const __gm__ uint8_t* gk = (const __gm__ uint8_t*)keys_gm;
        const __gm__ uint8_t* gi = (const __gm__ uint8_t*)ivs_gm;
        const __gm__ uint8_t* ga = (const __gm__ uint8_t*)aads_gm;
        const __gm__ uint8_t* gp = (const __gm__ uint8_t*)in_gm;
        __gm__ uint8_t* go = (__gm__ uint8_t*)out_gm;
        __gm__ uint8_t* gt = (__gm__ uint8_t*)tags_gm;
        __gm__ uint8_t* gv = (__gm__ uint8_t*)valid_gm;
        for (uint64_t m = tail_start; m < n_msgs; ++m) {
            sm4_gcm_one_msg_scalar(gk + m * 16ULL, gi + m * 12ULL,
                                   aad_len ? (ga + m * aad_len) : nullptr, aad_len,
                                   msg_len ? (gp + m * msg_len) : nullptr,
                                   msg_len ? (go + m * msg_len) : nullptr, msg_len,
                                   gt + m * (uint64_t)tag_len, is_decrypt ? (gv + m) : nullptr,
                                   tag_len, is_decrypt, T0, T1, T2, T3, TK0, TK1, TK2, TK3);
        }
    }
    if (msg_len > 0) DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gout);
    GlobalTensor<uint8_t> gt_t; gt_t.SetGlobalBuffer((__gm__ uint8_t*)tags_gm, n_msgs * (uint64_t)tag_len);
    if (!is_decrypt) DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gt_t);
    if (is_decrypt) {
        GlobalTensor<uint8_t> gv_t; gv_t.SetGlobalBuffer((__gm__ uint8_t*)valid_gm, n_msgs);
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gv_t);
    }
}

// ============================================================================
// v13.2 Kernel 5: 48-AIV Batched Multi-Key SM4-GCM Variable-Length (Scalar Parallel)
// ============================================================================
extern "C" __global__ __aicore__ void k_sm4_gcm_batch_var_cann(
    GM_ADDR keys_gm, GM_ADDR ivs_gm,
    GM_ADDR aads_gm, GM_ADDR aad_offs_gm, GM_ADDR aad_lens_gm,
    GM_ADDR in_gm, GM_ADDR out_gm, GM_ADDR msg_offs_gm, GM_ADDR msg_lens_gm,
    GM_ADDR tags_gm, GM_ADDR valid_gm, GM_ADDR tab_gm,
    uint64_t n_msgs, uint32_t tag_len, uint32_t is_decrypt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawTabBuf;
    pipe.InitBuffer(rawTabBuf, 8 * 1024);
    auto rawTabs = rawTabBuf.Get<uint32_t>();
    GlobalTensor<uint32_t> gtab;
    gtab.SetGlobalBuffer((__gm__ uint32_t*)tab_gm, 2048);
    DataCopy(rawTabs, gtab, 2048);
    pipe_barrier(PIPE_ALL);
    auto T0 = rawTabs[0], T1 = rawTabs[256], T2 = rawTabs[512], T3 = rawTabs[768];
    auto TK0 = rawTabs[1024], TK1 = rawTabs[1280], TK2 = rawTabs[1536], TK3 = rawTabs[1792];

    uint64_t blk = GetBlockIdx();
    uint64_t bnum = GetBlockNum();
    const __gm__ uint8_t*  gk  = (const __gm__ uint8_t*)keys_gm;
    const __gm__ uint8_t*  gi  = (const __gm__ uint8_t*)ivs_gm;
    const __gm__ uint8_t*  ga  = (const __gm__ uint8_t*)aads_gm;
    const __gm__ uint64_t* gao = (const __gm__ uint64_t*)aad_offs_gm;
    const __gm__ uint64_t* gal = (const __gm__ uint64_t*)aad_lens_gm;
    const __gm__ uint8_t*  gp  = (const __gm__ uint8_t*)in_gm;
    __gm__ uint8_t*        go  = (__gm__ uint8_t*)out_gm;
    const __gm__ uint64_t* gmo = (const __gm__ uint64_t*)msg_offs_gm;
    const __gm__ uint64_t* gml = (const __gm__ uint64_t*)msg_lens_gm;
    __gm__ uint8_t*        gt  = (__gm__ uint8_t*)tags_gm;
    __gm__ uint8_t*        gv  = (__gm__ uint8_t*)valid_gm;

    // Process in chunks of 64 messages so AIV cores NEVER share a 64B scalar L1D cacheline in valid_gm/tags_gm!
    uint64_t n_chunks = (n_msgs + 63ULL) / 64ULL;
    for (uint64_t c = blk; c < n_chunks; c += bnum) {
        uint64_t m_end = ((c + 1ULL) * 64ULL < n_msgs) ? ((c + 1ULL) * 64ULL) : n_msgs;
        for (uint64_t m = c * 64ULL; m < m_end; ++m) {
            uint64_t alen = gal[m], aoff = alen ? gao[m] : 0ULL;
            uint64_t mlen = gml[m], moff = mlen ? gmo[m] : 0ULL;
            sm4_gcm_one_msg_scalar(gk + m * 16ULL, gi + m * 12ULL,
                                   alen ? (ga + aoff) : nullptr, alen,
                                   mlen ? (gp + moff) : nullptr,
                                   mlen ? (go + moff) : nullptr, mlen,
                                   gt + m * (uint64_t)tag_len, is_decrypt ? (gv + m) : nullptr,
                                   tag_len, is_decrypt, T0, T1, T2, T3, TK0, TK1, TK2, TK3);
        }
    }
    if (out_gm) {
        GlobalTensor<uint8_t> go_t; go_t.SetGlobalBuffer((__gm__ uint8_t*)out_gm, 64);
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(go_t);
    }
    if (!is_decrypt) {
        GlobalTensor<uint8_t> gt_t; gt_t.SetGlobalBuffer((__gm__ uint8_t*)tags_gm, n_msgs * (uint64_t)tag_len);
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gt_t);
    } else {
        GlobalTensor<uint8_t> gv_t; gv_t.SetGlobalBuffer((__gm__ uint8_t*)valid_gm, n_msgs);
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE>(gv_t);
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

void launch_sm4_ghash_vec(const void* d_in, const void* d_tab_hl, const void* d_tab_h1,
                          void* d_partial_out, uint64_t n_blocks,
                          uint32_t n_cores_launch, aclrtStream stream) {
    uint32_t blocks = (n_cores_launch == 0u) ? 1u : n_cores_launch;
    k_sm4_ghash_vec_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_in),
        (uint8_t*)const_cast<void*>(d_tab_hl),
        (uint8_t*)const_cast<void*>(d_tab_h1),
        (uint8_t*)d_partial_out, n_blocks);
}

void launch_sm4_gcm_batch_uniform(const void* d_keys16, const void* d_ivs12,
                                  const void* d_aads, const void* d_in, void* d_out,
                                  void* d_tags, void* d_valid_out, const void* d_tables,
                                  uint64_t n_msgs, uint64_t aad_len, uint64_t msg_len,
                                  uint32_t tag_len, uint32_t is_decrypt,
                                  int n_cores, aclrtStream stream) {
    uint64_t n_tiles = n_msgs / GB_L;
    uint32_t blocks = (n_tiles == 0ULL) ? 1u : (uint32_t)(n_tiles < (uint64_t)n_cores ? n_tiles : (uint64_t)n_cores);
    k_sm4_gcm_batch_uniform_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_keys16), (uint8_t*)const_cast<void*>(d_ivs12),
        (uint8_t*)const_cast<void*>(d_aads), (uint8_t*)const_cast<void*>(d_in), (uint8_t*)d_out,
        (uint8_t*)d_tags, (uint8_t*)d_valid_out, (uint8_t*)const_cast<void*>(d_tables),
        n_msgs, aad_len, msg_len, tag_len, is_decrypt);
}

void launch_sm4_gcm_batch_var(const void* d_keys16, const void* d_ivs12,
                              const void* d_aads, const void* d_aad_offs, const void* d_aad_lens,
                              const void* d_in, void* d_out,
                              const void* d_msg_offs, const void* d_msg_lens,
                              void* d_tags, void* d_valid_out, const void* d_tables,
                              uint64_t n_msgs, uint32_t tag_len, uint32_t is_decrypt,
                              int n_cores, aclrtStream stream) {
    uint32_t blocks = (n_msgs < (uint64_t)n_cores) ? (uint32_t)(n_msgs ? n_msgs : 1) : (uint32_t)n_cores;
    k_sm4_gcm_batch_var_cann<<<blocks, nullptr, stream>>>(
        (uint8_t*)const_cast<void*>(d_keys16), (uint8_t*)const_cast<void*>(d_ivs12),
        (uint8_t*)const_cast<void*>(d_aads), (uint8_t*)const_cast<void*>(d_aad_offs), (uint8_t*)const_cast<void*>(d_aad_lens),
        (uint8_t*)const_cast<void*>(d_in), (uint8_t*)d_out,
        (uint8_t*)const_cast<void*>(d_msg_offs), (uint8_t*)const_cast<void*>(d_msg_lens),
        (uint8_t*)d_tags, (uint8_t*)d_valid_out, (uint8_t*)const_cast<void*>(d_tables),
        n_msgs, tag_len, is_decrypt);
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
