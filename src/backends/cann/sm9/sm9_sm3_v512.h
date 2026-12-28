#pragma once
#include "kernel_operator.h"
#include <cstdint>

namespace guomi {
namespace sm9 {

using namespace AscendC;

// ============================================================================
// Ascend 910B2 100%-in-UB V=512 Vectorized SM3 Engine for SM9 Tier-2 Schemes
//   - Zero L2 spill: fits entirely inside (bufA 40KB, bufB 40KB, bufT 80KB)
//     so kernels using Fp256Engine can zero-cost alias E.A, E.B, E.T!
//   - Supports H1(id32, hid), H2(msg32, w_fp12), and IBE KDF(C, w_fp12, id32)
//     with exact GM/T 0044-2016 / GB/T 38635.2 byte ordering & shared prefixes.
// ============================================================================

static constexpr uint32_t SM3V_L   = 512u;
static constexpr int32_t  SM3V_N32 = 512;
static constexpr int32_t  SM3V_N16 = 1024;

static constexpr uint32_t SM3V_IV[8] = {
    0x7380166fu, 0x4914b2b9u, 0x172442d7u, 0xda8a0600u,
    0xa96f30bcu, 0x163138aau, 0xe38dee4du, 0xb0fb0e4eu
};

// GM/T 0044-2016 Fp12 big-endian serialization order across 12 U256s components
static constexpr uint8_t SM3V_FP12_BE_ORDER[12] = {
    11u, 10u, // w.c1.c2.c1, w.c1.c2.c0
     3u,  2u, // w.c0.c1.c1, w.c0.c1.c0
     5u,  4u, // w.c0.c2.c1, w.c0.c2.c0
     7u,  6u, // w.c1.c0.c1, w.c1.c0.c0
     9u,  8u, // w.c1.c1.c1, w.c1.c1.c0
     1u,  0u  // w.c0.c0.c1, w.c0.c0.c0
};

__aicore__ inline uint32_t sm3v_rotl_s(uint32_t x, uint32_t n) {
    return (n == 0u) ? x : ((x << n) | (x >> (32u - n)));
}

__aicore__ inline void sm3v_rotl(const LocalTensor<uint32_t>& dst,
                                 const LocalTensor<uint32_t>& src,
                                 uint32_t k,
                                 const LocalTensor<uint32_t>& tmp) {
    ShiftLeft(tmp, src, k, SM3V_L);
    ShiftRight(dst, src, 32u - k, SM3V_L);
    pipe_barrier(PIPE_V);
    Or(dst.ReinterpretCast<uint16_t>(), dst.ReinterpretCast<uint16_t>(),
       tmp.ReinterpretCast<uint16_t>(), SM3V_N16);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void sm3v_xor_out(const LocalTensor<uint32_t>& dst,
                                    const LocalTensor<uint32_t>& a,
                                    const LocalTensor<uint32_t>& b,
                                    const LocalTensor<uint32_t>& tmp,
                                    int32_t n16 = SM3V_N16) {
    auto a16 = a.ReinterpretCast<uint16_t>();
    auto b16 = b.ReinterpretCast<uint16_t>();
    auto d16 = dst.ReinterpretCast<uint16_t>();
    Or(d16, a16, b16, n16);
    And(tmp.ReinterpretCast<uint16_t>(), a16, b16, n16);
    pipe_barrier(PIPE_V);
    Sub(dst.ReinterpretCast<int16_t>(), dst.ReinterpretCast<int16_t>(),
        tmp.ReinterpretCast<int16_t>(), n16);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void sm3v_xor_inplace(const LocalTensor<uint32_t>& dst,
                                        const LocalTensor<uint32_t>& b,
                                        const LocalTensor<uint32_t>& tmp,
                                        int32_t n16 = SM3V_N16) {
    auto d16 = dst.ReinterpretCast<uint16_t>();
    auto b16 = b.ReinterpretCast<uint16_t>();
    And(tmp.ReinterpretCast<uint16_t>(), d16, b16, n16);
    Or(d16, d16, b16, n16);
    pipe_barrier(PIPE_V);
    Sub(dst.ReinterpretCast<int16_t>(), dst.ReinterpretCast<int16_t>(),
        tmp.ReinterpretCast<int16_t>(), n16);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void sm3v_bswap32_inplace(const LocalTensor<uint32_t>& x,
                                            const LocalTensor<uint32_t>& t0,
                                            const LocalTensor<uint32_t>& t1,
                                            uint32_t n_u32) {
    int32_t n16 = (int32_t)(n_u32 * 2u);
    auto x16   = x.ReinterpretCast<uint16_t>();
    auto t0_16 = t0.ReinterpretCast<uint16_t>();
    auto t1_16 = t1.ReinterpretCast<uint16_t>();
    ShiftLeft(t0_16, x16, (uint16_t)8, n16);
    ShiftRight(t1_16, x16, (uint16_t)8, n16);
    pipe_barrier(PIPE_V);
    Or(t0_16, t0_16, t1_16, n16);
    pipe_barrier(PIPE_V);
    ShiftLeft(t1, t0, (uint32_t)16, n_u32);
    ShiftRight(x, t0, (uint32_t)16, n_u32);
    pipe_barrier(PIPE_V);
    Or(x16, x16, t1_16, n16);
    pipe_barrier(PIPE_V);
}

struct Sm3Vec512 {
    LocalTensor<uint32_t> bufA;    // 20 x 512 u32 (40 KB): V[0..7], S[0..7], s0, s1, s2, tA
    LocalTensor<uint32_t> bufB;    // 20 x 512 u32 (40 KB): W[0..15], tB, tC, prev, wTmp
    LocalTensor<uint32_t> bufT;    // 40 x 512 u32 (80 KB): io_raw[0..15], chunked[16..23], V_save[24..31], X[32..39]
    LocalTensor<uint32_t> idx_t;   // 512 u32 (2 KB): AoS 64x8 -> Chunked-SoA 8x64 Gather
    LocalTensor<uint32_t> idx_aos; // 512 u32 (2 KB): Chunked-SoA 8x64 -> AoS 64x8 Gather

    __aicore__ inline void bind(const LocalTensor<int32_t>& a40k,
                                const LocalTensor<int32_t>& b40k,
                                const LocalTensor<int32_t>& t80k,
                                const LocalTensor<uint32_t>& idx_t_in,
                                const LocalTensor<uint32_t>& idx_aos_in) {
        bufA    = a40k.ReinterpretCast<uint32_t>();
        bufB    = b40k.ReinterpretCast<uint32_t>();
        bufT    = t80k.ReinterpretCast<uint32_t>();
        idx_t   = idx_t_in;
        idx_aos = idx_aos_in;
    }

    __aicore__ inline void init_standalone(TPipe& pipe,
                                           TBuf<TPosition::VECCALC>& aBuf,
                                           TBuf<TPosition::VECCALC>& bBuf,
                                           TBuf<TPosition::VECCALC>& tBuf,
                                           TBuf<TPosition::VECCALC>& idxBuf) {
        pipe.InitBuffer(aBuf,   20u * SM3V_L * 4u); // 40 KB
        pipe.InitBuffer(bBuf,   20u * SM3V_L * 4u); // 40 KB
        pipe.InitBuffer(tBuf,   40u * SM3V_L * 4u); // 80 KB
        pipe.InitBuffer(idxBuf, 2u  * SM3V_L * 4u); //  4 KB -> Total 164 KB < 192 KB!
        bufA    = aBuf.Get<uint32_t>();
        bufB    = bBuf.Get<uint32_t>();
        bufT    = tBuf.Get<uint32_t>();
        auto ib = idxBuf.Get<uint32_t>();
        idx_t   = ib[0];
        idx_aos = ib[SM3V_L];
        for (uint32_t w = 0; w < 8u; ++w) {
            for (uint32_t j = 0; j < 64u; ++j) {
                idx_t.SetValue(w * 64u + j, (j * 8u + w) * 4u);
                idx_aos.SetValue(j * 8u + w, (w * 64u + j) * 4u);
            }
        }
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline LocalTensor<uint32_t> V(uint32_t i)      { return bufA[i * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> S(uint32_t i)      { return bufA[(8u + i) * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> s0()               { return bufA[16u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> s1()               { return bufA[17u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> s2()               { return bufA[18u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> tA()               { return bufA[19u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> W(uint32_t i)      { return bufB[i * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> tB()               { return bufB[16u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> tC()               { return bufB[17u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> prev()             { return bufB[18u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> wTmp()             { return bufB[19u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> io_raw()           { return bufT[0]; }
    __aicore__ inline LocalTensor<uint32_t> io_tmp()           { return bufT[8u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> chunked()          { return bufT[16u * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> V_save(uint32_t i) { return bufT[(24u + i) * SM3V_L]; }
    __aicore__ inline LocalTensor<uint32_t> X(uint32_t i)      { return bufT[(32u + i) * SM3V_L]; }

    __aicore__ inline void init_iv() {
        for (uint32_t i = 0; i < 8u; ++i) Duplicate(V(i), SM3V_IV[i], SM3V_N32);
        pipe_barrier(PIPE_V);
    }

    // 100%-in-UB 64-round SM3 block compression on 512 lanes (ONLY touches V, S, s0..s2, tA, W[0..15]!)
    __aicore__ __attribute__((noinline)) void compress() {
        DataCopy(S(0), V(0), 8u * SM3V_L);
        pipe_barrier(PIPE_V);
        auto _s0 = s0(), _s1 = s1(), _s2 = s2(), _tA = tA();

        for (uint32_t r = 0; r < 64u; ++r) {
            if (r >= 12u) {
                uint32_t k = r + 4u;
                auto wm16 = W(k & 15u);
                auto wm13 = W((k - 13u) & 15u);
                auto wm9  = W((k - 9u)  & 15u);
                auto wm6  = W((k - 6u)  & 15u);
                auto wm3  = W((k - 3u)  & 15u);
                sm3v_rotl(_s0, wm3, 15u, _s1);
                sm3v_xor_inplace(_s0, wm16, _s1);
                sm3v_xor_inplace(_s0, wm9,  _s1);
                sm3v_rotl(_s1, _s0, 15u, _s2);
                sm3v_rotl(_tA, _s0, 23u, _s2);
                sm3v_xor_inplace(_s0, _s1, _s2);
                sm3v_xor_inplace(_s0, _tA, _s2);
                sm3v_rotl(_s1, wm13, 7u, _s2);
                sm3v_xor_inplace(_s0, _s1, _s2);
                sm3v_xor_out(wm16, _s0, wm6, _s1); // W[k & 15] = W[k] (safe: k&15 != r&15!)
            }

            uint32_t rot = (4u - (r & 3u)) & 3u;
            auto A = S(rot);
            auto B = S((rot + 1u) & 3u);
            auto C = S((rot + 2u) & 3u);
            auto D = S((rot + 3u) & 3u);
            auto E = S(4u + rot);
            auto F = S(4u + ((rot + 1u) & 3u));
            auto G = S(4u + ((rot + 2u) & 3u));
            auto H = S(4u + ((rot + 3u) & 3u));
            auto wr  = W(r & 15u);
            auto wr4 = W((r + 4u) & 15u);

            uint32_t Tj = (r < 16u) ? sm3v_rotl_s(0x79cc4519u, r) : sm3v_rotl_s(0x7a879d8au, r & 31u);

            sm3v_rotl(_s0, A, 12u, _s1);
            Add(_s1.ReinterpretCast<int32_t>(), _s0.ReinterpretCast<int32_t>(), E.ReinterpretCast<int32_t>(), SM3V_N32);
            pipe_barrier(PIPE_V);
            Adds(_s1.ReinterpretCast<int32_t>(), _s1.ReinterpretCast<int32_t>(), (int32_t)Tj, SM3V_N32);
            pipe_barrier(PIPE_V);
            sm3v_rotl(_s2, _s1, 7u, _tA);            // _s2 = SS1
            sm3v_xor_inplace(_s0, _s2, _tA);         // _s0 = SS2 = a12 ^ SS1

            Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), _s0.ReinterpretCast<int32_t>(), SM3V_N32);
            sm3v_xor_out(_s1, wr, wr4, _tA);         // _s1 = W[r] ^ W[r+4]
            Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), _s1.ReinterpretCast<int32_t>(), SM3V_N32);
            if (r < 16u) {
                sm3v_xor_out(_s1, A, B, _tA);
                sm3v_xor_inplace(_s1, C, _tA);
            } else {
                auto A16 = A.ReinterpretCast<uint16_t>(), B16 = B.ReinterpretCast<uint16_t>(), C16 = C.ReinterpretCast<uint16_t>();
                auto s1_16 = _s1.ReinterpretCast<uint16_t>(), tA_16 = _tA.ReinterpretCast<uint16_t>();
                And(s1_16, A16, B16, SM3V_N16);
                Or(tA_16, A16, B16, SM3V_N16);
                pipe_barrier(PIPE_V);
                And(tA_16, tA_16, C16, SM3V_N16);
                pipe_barrier(PIPE_V);
                Or(s1_16, s1_16, tA_16, SM3V_N16);
                pipe_barrier(PIPE_V);
            }
            Add(D.ReinterpretCast<int32_t>(), D.ReinterpretCast<int32_t>(), _s1.ReinterpretCast<int32_t>(), SM3V_N32);

            Add(_s0.ReinterpretCast<int32_t>(), H.ReinterpretCast<int32_t>(), _s2.ReinterpretCast<int32_t>(), SM3V_N32);
            pipe_barrier(PIPE_V);
            Add(_s0.ReinterpretCast<int32_t>(), _s0.ReinterpretCast<int32_t>(), wr.ReinterpretCast<int32_t>(), SM3V_N32);
            if (r < 16u) {
                sm3v_xor_out(_s1, E, F, _tA);
                sm3v_xor_inplace(_s1, G, _tA);
            } else {
                auto E16 = E.ReinterpretCast<uint16_t>(), F16 = F.ReinterpretCast<uint16_t>(), G16 = G.ReinterpretCast<uint16_t>();
                auto s1_16 = _s1.ReinterpretCast<uint16_t>(), tA_16 = _tA.ReinterpretCast<uint16_t>();
                And(s1_16, E16, F16, SM3V_N16);
                Not(tA_16, E16, SM3V_N16);
                pipe_barrier(PIPE_V);
                And(tA_16, tA_16, G16, SM3V_N16);
                pipe_barrier(PIPE_V);
                Or(s1_16, s1_16, tA_16, SM3V_N16);
                pipe_barrier(PIPE_V);
            }
            Add(_s0.ReinterpretCast<int32_t>(), _s0.ReinterpretCast<int32_t>(), _s1.ReinterpretCast<int32_t>(), SM3V_N32);
            pipe_barrier(PIPE_V);

            sm3v_rotl(_s1, _s0, 9u, _tA);
            sm3v_rotl(_s2, _s0, 17u, _tA);
            sm3v_xor_out(H, _s0, _s1, _tA);
            sm3v_xor_inplace(H, _s2, _tA);

            ShiftLeft(_s0, B, 9u, SM3V_L);
            ShiftLeft(_s1, F, 19u, SM3V_L);
            pipe_barrier(PIPE_V);
            ShiftRight(B, B, 23u, SM3V_L);
            ShiftRight(F, F, 13u, SM3V_L);
            pipe_barrier(PIPE_V);
            Or(B.ReinterpretCast<uint16_t>(), B.ReinterpretCast<uint16_t>(), _s0.ReinterpretCast<uint16_t>(), SM3V_N16);
            Or(F.ReinterpretCast<uint16_t>(), F.ReinterpretCast<uint16_t>(), _s1.ReinterpretCast<uint16_t>(), SM3V_N16);
            pipe_barrier(PIPE_V);
        }

        // V[0..7] ^= S[0..7] in one 8-reg vector sweep!
        for (uint32_t i = 0; i < 8u; ++i) {
            sm3v_xor_inplace(V(i), S(i), _s0);
        }
    }

    // Load 512 x 32B AoS from GM/L2 -> transpose into 8 flat 512-lane vectors at dst8[0..4095]
    __aicore__ __attribute__((noinline)) void load_u256_to_flat8(const LocalTensor<uint32_t>& dst8,
                                                                 const __gm__ uint32_t* src_gm,
                                                                 uint32_t src_block_stride,
                                                                 bool bswap_words,
                                                                 bool reverse_order) {
        auto raw = io_raw();
        auto chd = chunked();
        GlobalTensor<uint32_t> gSrc;
        gSrc.SetGlobalBuffer((__gm__ uint32_t*)src_gm, (uint64_t)SM3V_L * (src_block_stride + 1u) * 8u);
        if (src_block_stride == 0u) {
            DataCopy(raw, gSrc, SM3V_L * 8u);
        } else {
            DataCopyParams cp((uint16_t)SM3V_L, (uint16_t)1u, (uint16_t)src_block_stride, (uint16_t)0u);
            DataCopy(raw, gSrc, cp);
        }
        pipe_barrier(PIPE_ALL);
        if (bswap_words) {
            sm3v_bswap32_inplace(raw, io_tmp(), chd, SM3V_L * 8u);
        }
        for (uint32_t ch = 0; ch < 8u; ++ch) {
            Gather(chd[ch * 512u], raw[ch * 512u], idx_t, 0u, 512u);
        }
        pipe_barrier(PIPE_V);
        BinaryRepeatParams rp_64_to_8(1, 1, 1, 8, 64, 64);
        for (uint32_t w = 0; w < 8u; ++w) {
            uint32_t dw = reverse_order ? (7u - w) : w;
            auto src16 = chd[w * 64u].ReinterpretCast<uint16_t>();
            auto dst16 = dst8[dw * SM3V_L].ReinterpretCast<uint16_t>();
            Or(dst16, src16, src16, (uint64_t)128, (uint8_t)8, rp_64_to_8);
        }
        pipe_barrier(PIPE_V);
    }

    // Store 8 flat 512-lane vectors (src8[0..4095]) -> optional bswap -> AoS 512x32B MTE3 to dst_gm!
    __aicore__ __attribute__((noinline)) void store_flat8_to_u256(const LocalTensor<uint32_t>& src8,
                                                                  __gm__ uint32_t* dst_gm,
                                                                  bool bswap_words) {
        auto raw = io_raw();
        auto chd = chunked();
        BinaryRepeatParams rp_8_to_64(1, 1, 1, 64, 8, 8);
        for (uint32_t w = 0; w < 8u; ++w) {
            auto s16 = src8[w * SM3V_L].ReinterpretCast<uint16_t>();
            auto d16 = chd[w * 64u].ReinterpretCast<uint16_t>();
            Or(d16, s16, s16, (uint64_t)128, (uint8_t)8, rp_8_to_64);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < 8u; ++ch) {
            Gather(raw[ch * 512u], chd[ch * 512u], idx_aos, 0u, 512u);
        }
        pipe_barrier(PIPE_V);
        if (bswap_words) {
            sm3v_bswap32_inplace(raw, io_tmp(), chd, SM3V_L * 8u);
        }
        pipe_barrier(PIPE_ALL);
        GlobalTensor<uint32_t> gDst;
        gDst.SetGlobalBuffer(dst_gm, SM3V_L * 8u);
        DataCopy(gDst, raw, SM3V_L * 8u);
        pipe_barrier(PIPE_ALL);
    }

    // Shift 8 big-endian words right by 1 byte using carry `prev` (bits 31..24) -> W[w_off..w_off+7]
    __aicore__ inline void shift1_feed8(uint32_t w_off, const LocalTensor<uint32_t>& src8) {
        auto _prev = prev(), _wt = wTmp();
        for (uint32_t i = 0; i < 8u; ++i) {
            auto xi = src8[i * SM3V_L];
            ShiftRight(_wt, xi, 8u, SM3V_L);
            pipe_barrier(PIPE_V);
            Or(W(w_off + i).ReinterpretCast<uint16_t>(),
               _prev.ReinterpretCast<uint16_t>(),
               _wt.ReinterpretCast<uint16_t>(), SM3V_N16);
            pipe_barrier(PIPE_V);
            ShiftLeft(_prev, xi, 24u, SM3V_L);
            pipe_barrier(PIPE_V);
        }
    }

    // Compute H1 SM3 digests V1[0..7] (in io_raw[0..4095]) and V2[0..1] (in V(0..1)) for 512 x 32B IDs!
    __aicore__ __attribute__((noinline)) void run_h1_digests(const __gm__ uint32_t* ids_tile_gm, uint8_t hid) {
        load_u256_to_flat8(X(0), ids_tile_gm, 0u, true, false); // X[0..7] = big-endian id32 words
        auto _wt = wTmp();
        uint32_t hid_u32 = ((uint32_t)hid) << 16;

        for (uint32_t ct = 1u; ct <= 2u; ++ct) {
            init_iv();
            Duplicate(prev(), (uint32_t)0x01000000u, SM3V_N32);
            pipe_barrier(PIPE_V);
            shift1_feed8(0u, X(0)); // W[0..7] filled; prev = id[31] << 24!
            Duplicate(_wt, hid_u32, SM3V_N32);
            pipe_barrier(PIPE_V);
            Or(W(8).ReinterpretCast<uint16_t>(), prev().ReinterpretCast<uint16_t>(),
               _wt.ReinterpretCast<uint16_t>(), SM3V_N16);
            Duplicate(W(9), (ct << 16) | 0x00008000u, SM3V_N32);
            Duplicate(W(10), (uint32_t)0u, 5 * SM3V_N32);
            Duplicate(W(15), (uint32_t)304u, SM3V_N32);
            pipe_barrier(PIPE_V);
            compress();
            if (ct == 1u) {
                DataCopy(io_raw(), V(0), 8u * SM3V_L);
                pipe_barrier(PIPE_V);
            }
        }
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline const __gm__ uint32_t* h2_comp_ptr(const __gm__ uint32_t* w_tile_gm,
                                                         uint32_t p, bool w_is_flat_be_order) {
        if (w_is_flat_be_order) return w_tile_gm + (uint64_t)p * (SM3V_L * 8u);
        return w_tile_gm + (uint64_t)SM3V_FP12_BE_ORDER[p] * 8u;
    }

    // Compute H2 SM3 digests V1[0..7] (in io_raw[0..4095]) and V2[0..1] (in V(0..1)) for 512 x (msg32, w_fp12)!
    //   - If w_is_flat_be_order == false: w_gm points to AoS Fp12s[512] (stride=11, permuted via SM3V_FP12_BE_ORDER)
    //   - If w_is_flat_be_order == true:  w_gm points to 12 contiguous U256s[512] already in SM3V_FP12_BE_ORDER!
    __aicore__ __attribute__((noinline)) void run_h2_digests(const __gm__ uint32_t* msgs_tile_gm,
                                                             const __gm__ uint32_t* w_tile_gm,
                                                             bool w_is_flat_be_order) {
        uint32_t w_stride = w_is_flat_be_order ? 0u : 11u;

        init_iv();
        Duplicate(prev(), (uint32_t)0x02000000u, SM3V_N32);
        pipe_barrier(PIPE_V);

        // Block 0: 0x02 || msg32 || w_be[0]
        load_u256_to_flat8(X(0), msgs_tile_gm, 0u, true, false);
        shift1_feed8(0u, X(0));
        load_u256_to_flat8(X(0), h2_comp_ptr(w_tile_gm, 0u, w_is_flat_be_order), w_stride, false, true);
        shift1_feed8(8u, X(0));
        compress();

        // Blocks 1..5: shared prefix w_be[1..10] (2 components per 64B block!)
        for (uint32_t b = 1u; b <= 5u; ++b) {
            load_u256_to_flat8(X(0), h2_comp_ptr(w_tile_gm, 2u * b - 1u, w_is_flat_be_order), w_stride, false, true);
            shift1_feed8(0u, X(0));
            load_u256_to_flat8(X(0), h2_comp_ptr(w_tile_gm, 2u * b,      w_is_flat_be_order), w_stride, false, true);
            shift1_feed8(8u, X(0));
            compress();
        }

        // Save V_mid[0..7] and prev before branching to ct=1 and ct=2!
        DataCopy(V_save(0), V(0), 8u * SM3V_L);
        DataCopy(tC(), prev(), SM3V_L);
        pipe_barrier(PIPE_V);

        // Load final component w_be[11] once into X(0) (reused by both ct=1 and ct=2!)
        load_u256_to_flat8(X(0), h2_comp_ptr(w_tile_gm, 11u, w_is_flat_be_order), w_stride, false, true);

        // ct = 1 -> V1[0..7] saved to io_raw[0..4095]
        shift1_feed8(0u, X(0));
        DataCopy(W(8), prev(), SM3V_L);
        Duplicate(W(9),  (uint32_t)0x01800000u, SM3V_N32);
        Duplicate(W(10), (uint32_t)0u, 5 * SM3V_N32);
        Duplicate(W(15), (uint32_t)3368u, SM3V_N32);
        pipe_barrier(PIPE_V);
        compress();
        DataCopy(io_raw(), V(0), 8u * SM3V_L);
        pipe_barrier(PIPE_V);

        // ct = 2 -> V2[0..1] in V(0..1)
        DataCopy(V(0), V_save(0), 8u * SM3V_L);
        DataCopy(prev(), tC(), SM3V_L);
        pipe_barrier(PIPE_V);
        shift1_feed8(0u, X(0));
        DataCopy(W(8), prev(), SM3V_L);
        Duplicate(W(9),  (uint32_t)0x02800000u, SM3V_N32);
        Duplicate(W(10), (uint32_t)0u, 5 * SM3V_N32);
        Duplicate(W(15), (uint32_t)3368u, SM3V_N32);
        pipe_barrier(PIPE_V);
        compress();
        pipe_barrier(PIPE_ALL);
    }

    // Compute IBE KDF (32B key, ct=1) on 512 lanes: SM3(C.x || C.y || w_be384 || id32 || ct=1) -> key_tile_gm!
    __aicore__ __attribute__((noinline)) void run_ibe_kdf32(const __gm__ uint32_t* c_tile_gm,
                                                            const __gm__ uint32_t* w_tile_gm,
                                                            const __gm__ uint32_t* ids_tile_gm,
                                                            __gm__ uint32_t* key_tile_gm) {
        init_iv();
        // Block 0: C.x (be) || C.y (be)
        load_u256_to_flat8(W(0), c_tile_gm + 0u, 1u, false, true);
        load_u256_to_flat8(W(8), c_tile_gm + 8u, 1u, false, true);
        compress();

        // Blocks 1..6: w_be384 (6 exact 64B blocks!)
        for (uint32_t p = 0; p < 6u; ++p) {
            load_u256_to_flat8(W(0), w_tile_gm + (uint64_t)SM3V_FP12_BE_ORDER[2u * p]      * 8u, 11u, false, true);
            load_u256_to_flat8(W(8), w_tile_gm + (uint64_t)SM3V_FP12_BE_ORDER[2u * p + 1u] * 8u, 11u, false, true);
            compress();
        }

        // Block 7: id32 (be) || ct=1 || 0x80 || 0..0 || 3872
        load_u256_to_flat8(W(0), ids_tile_gm, 0u, true, false);
        Duplicate(W(8),  (uint32_t)1u, SM3V_N32);
        Duplicate(W(9),  (uint32_t)0x80000000u, SM3V_N32);
        Duplicate(W(10), (uint32_t)0u, 5 * SM3V_N32);
        Duplicate(W(15), (uint32_t)3872u, SM3V_N32);
        pipe_barrier(PIPE_V);
        compress();

        // Output V[0..7] -> bswap32 -> 512x32B AoS MTE3!
        store_flat8_to_u256(V(0), key_tile_gm, true);
    }
};

} // namespace sm9
} // namespace guomi
