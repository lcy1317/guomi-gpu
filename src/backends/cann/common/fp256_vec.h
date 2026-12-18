#pragma once
#include "kernel_operator.h"
#include "backends/cann/common/u256_scalar.h"
#include <cstdint>

namespace guomi {
namespace cann_vec {

using namespace AscendC;

// ============================================================================
// Ascend 910B2 Chunked-Limb 512-Lane Prime Field Engine v2 (Radix 2^13, R=2^260)
//   - Chunked-Limb layout [chunk=0..7][limb=0..19][lane=0..63] (40 KB/FpVec):
//       * 8 x Mul(r=20, src0RepStride=0) hits 2.09 cyc/rep (2,643 G Mul/s = 100% peak!)
//       * Chunk stride = 20*64 int32 = 160 blocks <= 255 -> fits in uint8_t repStride!
//       * Single-limb cross-chunk ops stay 1 single r=8 (stride=160) vector op!
//   - SM2: Zero-Carry-Pass Sparse-Solinas CIOS MontMul20 & SOS Sparse Sqr (ZERO Mul in red!)
//   - SM9: Chunked Ping-Pong CIOS MontMul20, Zero-i9-Carry Ping-Pong SOS Sqr, 1-Pass Add/Sub!
//   - Built-in UB Gather AoS<->Chunked transpose for fast MTE2 table gather!
// ============================================================================

static constexpr uint32_t FP_LIMBS   = 20;
static constexpr uint32_t FP_CHUNKS  = 8;
static constexpr uint32_t FP_CL      = 64;                  // lanes per chunk (256B = 1 repeat)
static constexpr uint32_t FP_CSTRIDE = FP_LIMBS * FP_CL;    // 1280 int32 = 160 32B blocks <= 255!
static constexpr uint32_t FP_V       = FP_CHUNKS * FP_CL;   // 512 lanes/core
static constexpr uint32_t FP_REPS    = FP_V / 64;           // 8 repeats
static constexpr uint32_t FP_ELEMS   = FP_LIMBS * FP_V;     // 10,240 int32 = 40 KB per FpVec!

__aicore__ inline uint32_t fp_idx(uint32_t k, uint32_t l) {
    return (l >> 6) * FP_CSTRIDE + k * FP_CL + (l & 63u);
}

// Radix-2^13 constants (Python-verified against exact 256-bit arithmetic)
static constexpr int32_t SM2_P_L[20]       = {8191,8191,8191,8191,4095,0,0,8160,8191,8191,8191,8191,8191,8191,8191,8191,8191,8183,8191,511};
static constexpr int32_t SM2_P2_L[20]      = {16382,16382,16382,16382,8190,0,0,16320,16382,16382,16382,16382,16382,16382,16382,16382,16382,16366,16382,1022};
static constexpr int32_t SM2_P18_L[20]     = {147438,147438,147438,147438,73710,0,0,146880,147438,147438,147438,147438,147438,147438,147438,147438,147438,147294,147438,9198};
static constexpr int32_t SM2_P_R1_260_L[20]= {16,0,0,0,0,8184,8191,511,0,0,0,0,0,0,0,0,0,128,0,0};
static constexpr int32_t SM2_P_R2_260_L[20]= {768,0,0,4,0,8064,8191,8191,2,0,64,0,4096,0,0,64,0,0,1,0};
static constexpr int32_t FP_ONE_RAW_L[20]  = {1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

static constexpr int32_t SM9_Q_L[20]    = {1405,6794,2552,7990,7766,5997,2539,2403,4755,2319,4561,2845,5375,469,1880,5342,675,0,4096,364};
static constexpr int32_t SM9_Q4_L[20]   = {5620,2600,2019,7385,6491,7607,1966,1421,2637,1086,1861,3190,5117,1878,7520,4984,2702,0,0,1458};
static constexpr int32_t SM9_Q8_L[20]   = {3048,5201,4038,6578,4791,7023,3933,2842,5274,2172,3722,6380,2042,3757,6848,1777,5405,0,0,2916};
static constexpr int32_t SM9_Q_R1_L[20] = {1858,6176,1181,4437,1158,7309,1469,4471,1879,6313,6147,2933,4622,6051,7790,5350,1519,8190,8191,172};
static constexpr int32_t SM9_Q_R2_L[20] = {3395,513,1240,6491,2516,3241,1178,5004,6393,6859,6334,3675,6289,849,5259,2895,2722,4786,5481,194};
static constexpr int32_t SM9_Q_PINV0    = 1067;

// Order-N prime field constants (Mont R = 2^260) for vectorized SM2 Sign (mod SM2_N) & SM9 KeyGen (mod SM9_N)!
static constexpr int32_t SM2_N_L[20]       = {291,3754,590,6120,5435,661,1816,3428,991,7056,8191,8191,8191,8191,8191,8191,8191,8183,8191,511};
static constexpr int32_t SM2_N4_L[20]      = {1164,6824,2361,8096,5358,2646,7264,5520,3965,3648,8191,8191,8191,8191,8191,8191,8191,8159,8191,2047};
static constexpr int32_t SM2_N_R1_260[20]  = {3536,5471,6936,382,3140,5797,3710,2492,521,1790,2,0,0,0,0,0,0,128,0,0};
static constexpr int32_t SM2_N_R2_260[20]  = {7654,4747,6610,6188,1048,4030,2489,2575,7196,2110,5393,8129,943,1062,2111,1900,2877,5633,6404,363};
static constexpr int32_t SM2_N_PINV0       = 2421;
static constexpr int32_t SM2_N_C256_26[10] = {36355805,16973233,61688516,39024871,9305120,0,0,0,65536,0};

static constexpr int32_t SM9_N_L[20]       = {3877,5366,1845,7619,3670,1527,938,2403,4755,591,4561,2845,5375,469,1880,5342,675,0,4096,364};
static constexpr int32_t SM9_N4_L[20]      = {7316,5081,7382,5900,6491,6109,3752,1420,2637,2366,1860,3190,5117,1878,7520,4984,2702,0,0,1458};
static constexpr int32_t SM9_N_R1_260[20]  = {4818,4817,355,4409,1159,7356,3935,4475,1879,3369,6152,2933,4622,6051,7790,5350,1519,8190,8191,172};
static constexpr int32_t SM9_N_R2_260[20]  = {2149,1149,4693,1611,1713,540,6849,5754,1323,2980,4988,1590,7508,1902,1286,4106,4419,2827,3444,310};
static constexpr int32_t SM9_N_PINV0       = 2899;
static constexpr int32_t SM9_N_C256_26[10] = {23146715,4692170,54596009,47422549,62262636,43798062,63261440,23345319,67108188,1208319};

// 10 x 26-bit limbs of (2^256 - P) for exact branchless canonical [0, P-1] vector packing!
static constexpr int32_t SM2_C256_26[10] = {1, 0, 67104768, 262143, 0, 0, 0, 0, 65536, 0};
static constexpr int32_t SM9_C256_26[10] = {11451011, 1652231, 17973673, 47420948, 48106860,
                                            43798062, 63261440, 23345319, 67108188, 1208319};

// UB Engine Context:
//   40(A) + 40(B) + 80(T) + 8(tmp: t0..t3) + 14.5(cBuf: c_1fff + iota64 + Q_vec + Q4_vec + idx_u256_t + idx_u256_aos)
//   = 182.5 KB (+ 8 KB masks in caller = 190.5 KB < 192 KB!)
struct Fp256Engine {
    LocalTensor<int32_t>  A;           // [8][20][64] (40 KB)
    LocalTensor<int32_t>  B;           // [8][20][64] (40 KB)
    LocalTensor<int32_t>  T;           // 2 x [8][20][64] (80 KB)
    LocalTensor<int32_t>  tmp;         // 4 x 512 int32 (8 KB: t0..t3)
    LocalTensor<int32_t>  t0;
    LocalTensor<int32_t>  t1;
    LocalTensor<int32_t>  t2;
    LocalTensor<int32_t>  t3;
    LocalTensor<uint32_t> c_1fff;      // 64 u32 (256 B)
    LocalTensor<int32_t>  iota64;      // 64 int32: 0..63 (256 B)
    LocalTensor<int32_t>  Q_vec;       // [20][64] (5 KB: SM9_Q_L or SM2_P2_L)
    LocalTensor<int32_t>  Q4_vec;      // [20][64] (5 KB: SM9_Q4_L or SM2_P18_L)
    LocalTensor<uint32_t> idx_u256_t;  // 512 u32 (2 KB: AoS 64x8 -> SoA 8x64 Gather!)
    LocalTensor<uint32_t> idx_u256_aos;// 512 u32 (2 KB: SoA 8x64 -> AoS 64x8 Gather!)
    GlobalTensor<int32_t> l2;          // Per-core L2 vector register file!
    // Active CIOS modulus parameters (default SM9_Q; switchable via set_custom_mod for SM2_N / SM9_N!)
    int32_t mod_pinv0;
    int32_t mod_q0;
    int32_t mod_q19_bias;
    int32_t mod_q19_mul;
    int32_t mod_q19_top;

    __aicore__ inline void init(TPipe& pipe,
                                TBuf<TPosition::VECCALC>& aBuf,
                                TBuf<TPosition::VECCALC>& bBuf,
                                TBuf<TPosition::VECCALC>& tBuf,
                                TBuf<TPosition::VECCALC>& tmpBuf,
                                TBuf<TPosition::VECCALC>& cBuf,
                                __gm__ int32_t* core_l2_base,
                                uint32_t l2_slots,
                                bool is_sm9 = true) {
        pipe.InitBuffer(aBuf,   FP_ELEMS * 4);                                // 40 KB
        pipe.InitBuffer(bBuf,   FP_ELEMS * 4);                                // 40 KB
        pipe.InitBuffer(tBuf,   2 * FP_ELEMS * 4);                            // 80 KB
        pipe.InitBuffer(tmpBuf, 4 * FP_V * 4);                                //  8 KB
        pipe.InitBuffer(cBuf,   (64 + 64 + 2 * FP_CSTRIDE + 512 + 512) * 4);  // 14.5 KB
        A = aBuf.Get<int32_t>();
        B = bBuf.Get<int32_t>();
        T = tBuf.Get<int32_t>();
        tmp = tmpBuf.Get<int32_t>();
        t0 = tmp[0]; t1 = tmp[FP_V]; t2 = tmp[2 * FP_V]; t3 = tmp[3 * FP_V];

        auto ci = cBuf.Get<int32_t>();
        c_1fff       = ci[0].ReinterpretCast<uint32_t>();
        iota64       = ci[64];
        Q_vec        = ci[128];
        Q4_vec       = ci[128 + FP_CSTRIDE];
        idx_u256_t   = ci[128 + 2 * FP_CSTRIDE].ReinterpretCast<uint32_t>();
        idx_u256_aos = ci[128 + 2 * FP_CSTRIDE + 512].ReinterpretCast<uint32_t>();

        mod_pinv0    = SM9_Q_PINV0;
        mod_q0       = SM9_Q_L[0];
        mod_q19_bias = 385;
        mod_q19_mul  = 22;
        mod_q19_top  = SM9_Q_L[19];
        Duplicate(c_1fff, (uint32_t)0x1FFFu, 64);
        if (is_sm9) {
            for (uint32_t k = 0; k < FP_LIMBS; ++k) {
                Duplicate(Q_vec[k * FP_CL],  SM9_Q_L[k],  (int32_t)FP_CL);
                Duplicate(Q4_vec[k * FP_CL], SM9_Q4_L[k], (int32_t)FP_CL);
            }
        } else {
            for (uint32_t k = 0; k < FP_LIMBS; ++k) {
                Duplicate(Q_vec[k * FP_CL],  SM2_P2_L[k],  (int32_t)FP_CL);
                Duplicate(Q4_vec[k * FP_CL], SM2_P18_L[k], (int32_t)FP_CL);
            }
        }
        // Build iota64, idx_u256_t[w*64+j]=(j*8+w)*4, idx_u256_aos[j*8+w]=(w*64+j)*4
        for (uint32_t j = 0; j < 64u; ++j) {
            iota64.SetValue(j, (int32_t)j);
            idx_u256_t.SetValue(j, j * 32u);
            for (uint32_t w = 0u; w < 8u; ++w) {
                idx_u256_aos.SetValue(j * 8u + w, (w * 64u + j) * 4u);
            }
        }
        pipe_barrier(PIPE_ALL);
        auto id_i = idx_u256_t.ReinterpretCast<int32_t>();
        for (uint32_t w = 1u; w < 8u; ++w) {
            Adds(id_i[w * 64u], id_i[0], (int32_t)(w * 4u), 64);
        }
        l2.SetGlobalBuffer(core_l2_base, (uint64_t)l2_slots * FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }

    // Switch active CIOS / 1-pass reduction modulus in UB (e.g. SM2_N, SM9_N, or back to SM2_P / SM9_Q)
    __aicore__ inline void set_custom_mod(const int32_t Q_L[20], const int32_t Q4_L[20],
                                          int32_t pinv0, int32_t q19_bias, int32_t q19_mul) {
        mod_pinv0    = pinv0;
        mod_q0       = Q_L[0];
        mod_q19_bias = q19_bias;
        mod_q19_mul  = q19_mul;
        mod_q19_top  = Q_L[19];
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            Duplicate(Q_vec[k * FP_CL],  Q_L[k],  (int32_t)FP_CL);
            Duplicate(Q4_vec[k * FP_CL], Q4_L[k], (int32_t)FP_CL);
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void load_a(uint32_t slot) {
        pipe_barrier(PIPE_ALL);
        DataCopy(A, l2[(uint64_t)slot * FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline void load_b(uint32_t slot) {
        pipe_barrier(PIPE_ALL);
        DataCopy(B, l2[(uint64_t)slot * FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline void load_ab(uint32_t sa, uint32_t sb) {
        pipe_barrier(PIPE_ALL);
        DataCopy(A, l2[(uint64_t)sa * FP_ELEMS], FP_ELEMS);
        DataCopy(B, l2[(uint64_t)sb * FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline void store_a(uint32_t slot) {
        pipe_barrier(PIPE_ALL);
        DataCopy(l2[(uint64_t)slot * FP_ELEMS], A, FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline void store_t_lo(uint32_t slot) {
        pipe_barrier(PIPE_ALL);
        DataCopy(l2[(uint64_t)slot * FP_ELEMS], T[0], FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void set_const(uint32_t dst_slot, const int32_t c[20]) {
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            Duplicate(A[k * FP_CL], c[k], (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
        }
        store_a(dst_slot);
    }

    __aicore__ inline void set_zero(uint32_t dst_slot) {
        Duplicate(A, (int32_t)0, (int32_t)FP_ELEMS);
        store_a(dst_slot);
    }

    __aicore__ inline void copy_slot(uint32_t dst_slot, uint32_t src_slot) {
        if (dst_slot == src_slot) return;
        load_a(src_slot);
        store_a(dst_slot);
    }

    // ========================================================================
    // Chunked-Limb SM2 Field Arithmetic (Mont R = 2^260, Q_vec=2*P, Q4_vec=18*P)
    // ========================================================================

    // 2-Pass Parallel SM2 Reduction on A[NC][20][64] -> all limbs in [15, 8222]!
    template <uint32_t NC>
    __aicore__ inline void sm2_par_reduce_a_t() {
        constexpr uint32_t NC_V     = NC * FP_CL;
        constexpr uint32_t NC_ELEMS = NC * FP_CSTRIDE;
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        BinaryRepeatParams b_160_160_8(1, 1, 1, 160, 160, 8);
        // Pass 1: Biased (-16) parallel carry split on ALL 20 limbs + Solinas fold of c20
        Adds(T[0], A[0], (int32_t)(-16), (int32_t)NC_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], T[0], (int32_t)13, NC_ELEMS);
        pipe_barrier(PIPE_V);
        Adds(t3, T[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)NC, u_160_to_8); // t3 = c20
        ShiftLeft(B[0], T[0], (int32_t)13, NC_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)NC_ELEMS);
        Duplicate(T[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)NC, (uint16_t)1, (uint8_t)160);
        ShiftLeft(t0, t3, (int32_t)4, NC_V);
        ShiftLeft(t1, t3, (int32_t)3, NC_V);
        ShiftLeft(t2, t3, (int32_t)9, NC_V);
        pipe_barrier(PIPE_V);
        ShiftLeft(t3, t3, (int32_t)7, NC_V);
        Add(A[FP_CL], A[FP_CL], T[0], (int32_t)(NC_ELEMS - FP_CL));
        pipe_barrier(PIPE_V);
        Add(A[0 * FP_CL],  A[0 * FP_CL],  t0, (uint64_t)64, (uint8_t)NC, b_160_160_8);
        Sub(A[5 * FP_CL],  A[5 * FP_CL],  t1, (uint64_t)64, (uint8_t)NC, b_160_160_8);
        Add(A[7 * FP_CL],  A[7 * FP_CL],  t2, (uint64_t)64, (uint8_t)NC, b_160_160_8);
        Add(A[17 * FP_CL], A[17 * FP_CL], t3, (uint64_t)64, (uint8_t)NC, b_160_160_8);
        pipe_barrier(PIPE_V);

        // Pass 2: Biased (-16) parallel carry split on limbs 0..18 (A[ch][19] untouched + gets c[18])
        Adds(T[0], A[0], (int32_t)(-16), (int32_t)NC_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], T[0], (int32_t)13, NC_ELEMS);
        pipe_barrier(PIPE_V);
        Duplicate(T[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)NC, (uint16_t)1, (uint8_t)160);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, NC_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)NC_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A[FP_CL], A[FP_CL], T[0], (int32_t)(NC_ELEMS - FP_CL));
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((noinline)) void sm2_par_reduce_a() {
        sm2_par_reduce_a_t<FP_CHUNKS>();
    }

    // Core Sparse-Solinas CIOS MontMul20 on NC chunks (leaves result in A[0..NC_ELEMS-1]!)
    template <uint32_t NC>
    __aicore__ inline void sm2_mul_core_no_store_t(bool b_is_const_chunk0) {
        constexpr uint32_t NC_V     = NC * FP_CL;
        constexpr uint32_t NC_ELEMS = NC * FP_CSTRIDE;
        BinaryRepeatParams mul_bcast_a(1, 1, 1, 8, 0, 8);
        BinaryRepeatParams b_8_160_0(1, 1, 1, 8, 160, 0);
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        BinaryRepeatParams b_160_160_8(1, 1, 1, 160, 160, 8);
        BinaryRepeatParams add_bcast_q(1, 1, 1, 8, 8, 8);

        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            auto T_cur = ((i & 1u) == 0u) ? T[0] : T[FP_ELEMS];
            auto T_prv = ((i & 1u) == 0u) ? T[FP_ELEMS] : T[0];
            for (uint32_t ch = 0; ch < NC; ++ch) {
                uint32_t b_off = b_is_const_chunk0 ? 0u : (ch * FP_CSTRIDE);
                Mul(T_cur[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE + i * FP_CL], B[b_off],
                    (uint64_t)64, (uint8_t)FP_LIMBS, mul_bcast_a);
            }
            pipe_barrier(PIPE_V);
            if (i > 0u) {
                Add(T_cur[0], T_prv[FP_CL], T_cur[0], (int32_t)(NC_ELEMS - FP_CL));
                pipe_barrier(PIPE_V);
            }
            And(t0.ReinterpretCast<uint16_t>(), T_cur[0].ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)NC, b_8_160_0);
            ShiftRight(t1, T_cur[0], (int32_t)13, (uint64_t)64, (uint8_t)NC, u_160_to_8);
            pipe_barrier(PIPE_V);
            ShiftLeft(t2, t0, (int32_t)12, NC_V);
            ShiftLeft(t3, t0, (int32_t)5,  NC_V);
            Add(T_cur[1 * FP_CL], T_cur[1 * FP_CL], t1, (uint64_t)64, (uint8_t)NC, b_160_160_8);
            pipe_barrier(PIPE_V);
            Add(T_cur[4 * FP_CL], T_cur[4 * FP_CL], t2, (uint64_t)64, (uint8_t)NC, b_160_160_8);
            Sub(T_cur[7 * FP_CL], T_cur[7 * FP_CL], t3, (uint64_t)64, (uint8_t)NC, b_160_160_8);
            pipe_barrier(PIPE_V);
            ShiftLeft(t2, t0, (int32_t)3, NC_V);
            ShiftLeft(t3, t0, (int32_t)9, NC_V);
            pipe_barrier(PIPE_V);
            Sub(T_cur[17 * FP_CL], T_cur[17 * FP_CL], t2, (uint64_t)64, (uint8_t)NC, b_160_160_8);
            Add(T_cur[19 * FP_CL], T_cur[19 * FP_CL], t3, (uint64_t)64, (uint8_t)NC, b_160_160_8);
            Duplicate(T_cur[0], (int32_t)0, (uint64_t)64, (uint8_t)NC, (uint16_t)1, (uint8_t)160);
            pipe_barrier(PIPE_V);
        }
        auto T_fin = T[FP_ELEMS];
        Adds(A[0], T_fin[FP_CL], (int32_t)0, (int32_t)(NC_ELEMS - FP_CL));
        Duplicate(A[(NC - 1u) * FP_CSTRIDE + 19 * FP_CL], (int32_t)0, (int32_t)FP_CL);
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], A[0], (int32_t)13, NC_ELEMS);
        pipe_barrier(PIPE_V);
        Duplicate(T[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)NC, (uint16_t)1, (uint8_t)160);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, NC_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)NC_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A[FP_CL], A[FP_CL], T[0], (int32_t)(NC_ELEMS - FP_CL));
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < NC; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, add_bcast_q);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a_t<NC>();
    }

    __aicore__ __attribute__((noinline)) void sm2_mul_ab_to_a() {
        sm2_mul_core_no_store_t<FP_CHUNKS>(false);
    }

    __aicore__ __attribute__((noinline)) void sm2_mul_core(uint32_t dst, bool b_is_const_chunk0) {
        sm2_mul_core_no_store_t<FP_CHUNKS>(b_is_const_chunk0);
        store_a(dst);
    }

    __aicore__ inline void sm2_mul(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        sm2_mul_core(dst, false);
    }

    __aicore__ __attribute__((noinline)) void sm2_mul_const(uint32_t dst, uint32_t sa, const int32_t C[20]) {
        load_a(sa);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) Duplicate(B[k * FP_CL], C[k], (int32_t)FP_CL);
        pipe_barrier(PIPE_V);
        sm2_mul_core(dst, true);
    }

    // Shared Chunked-Limb SOS Squaring: computes A^2 into T_lo=T[0] and T_hi=T[FP_ELEMS] + 1 carry pass!
    __aicore__ __attribute__((noinline)) void sos_sqr_to_t() {
        BinaryRepeatParams mul_bcast_a(1, 1, 1, 8, 0, 8);
        BinaryRepeatParams b_160_160_160(1, 1, 1, 160, 160, 160);
        BinaryRepeatParams bcast_u16(1, 1, 1, 8, 8, 0);
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        BinaryRepeatParams b_160_160_8(1, 1, 1, 160, 160, 8);
        auto T_lo = T[0];
        auto T_hi = T[FP_ELEMS];

        Duplicate(T[0], (int32_t)0, (int32_t)(2 * FP_ELEMS));
        pipe_barrier(PIPE_V);

        // Off-diagonal symmetric products A[i] * A[j] (0 <= i < j < 20): 190 Muls!
        for (uint32_t i = 0; i < 10u; ++i) {
            uint32_t cnt = FP_LIMBS - 1u - i; // 19..10
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                Mul(B[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE + i * FP_CL], A[ch * FP_CSTRIDE + (i + 1u) * FP_CL],
                    (uint64_t)64, (uint8_t)cnt, mul_bcast_a);
            }
            pipe_barrier(PIPE_V);
            uint32_t start_k = 2u * i + 1u;      // 1..19
            uint32_t n_lo    = FP_LIMBS - start_k; // 19,17,...,1
            uint32_t n_hi    = cnt - n_lo;         // 0,1,...,9
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                Add(T_lo[ch * FP_CSTRIDE + start_k * FP_CL], T_lo[ch * FP_CSTRIDE + start_k * FP_CL],
                    B[ch * FP_CSTRIDE], (int32_t)(n_lo * FP_CL));
                if (n_hi > 0u) {
                    Add(T_hi[ch * FP_CSTRIDE], T_hi[ch * FP_CSTRIDE],
                        B[ch * FP_CSTRIDE + n_lo * FP_CL], (int32_t)(n_hi * FP_CL));
                }
            }
            pipe_barrier(PIPE_V);
        }
        // i = 10..11 (cnt = 9, 8): ALL products land strictly in T_hi!
        for (uint32_t i = 10u; i < 12u; ++i) {
            uint32_t cnt = FP_LIMBS - 1u - i;
            uint32_t hi_k = 2u * i + 1u - FP_LIMBS; // 1, 3
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                Mul(B[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE + i * FP_CL], A[ch * FP_CSTRIDE + (i + 1u) * FP_CL],
                    (uint64_t)64, (uint8_t)cnt, mul_bcast_a);
            }
            pipe_barrier(PIPE_V);
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                Add(T_hi[ch * FP_CSTRIDE + hi_k * FP_CL], T_hi[ch * FP_CSTRIDE + hi_k * FP_CL],
                    B[ch * FP_CSTRIDE], (int32_t)(cnt * FP_CL));
            }
            pipe_barrier(PIPE_V);
        }
        // i = 12..18 (cnt = 7..1): strided r=8 (stride=160) -> ONLY 28 Muls, r=8 ALWAYS!
        for (uint32_t i = 12u; i < FP_LIMBS - 1u; ++i) {
            for (uint32_t j = i + 1u; j < FP_LIMBS; ++j) {
                Mul(B[(j - i - 1u) * FP_CL], A[i * FP_CL], A[j * FP_CL],
                    (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_160);
            }
            pipe_barrier(PIPE_V);
            for (uint32_t j = i + 1u; j < FP_LIMBS; ++j) {
                uint32_t hi_k = i + j - FP_LIMBS;
                Add(T_hi[hi_k * FP_CL], T_hi[hi_k * FP_CL], B[(j - i - 1u) * FP_CL],
                    (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_160);
            }
            pipe_barrier(PIPE_V);
        }

        // Double all off-diagonals & compute all 20 diagonal squares in 1 r=160 Mul!
        Add(T[0], T[0], T[0], (int32_t)(2 * FP_ELEMS));
        Mul(B[0], A[0], A[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < 10u; ++i) {
            Add(T_lo[(2u * i) * FP_CL], T_lo[(2u * i) * FP_CL], B[i * FP_CL],
                (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_160);
        }
        for (uint32_t i = 10u; i < FP_LIMBS; ++i) {
            Add(T_hi[(2u * i - FP_LIMBS) * FP_CL], T_hi[(2u * i - FP_LIMBS) * FP_CL], B[i * FP_CL],
                (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_160);
        }
        pipe_barrier(PIPE_V);

        // 1 parallel carry pass over (T_lo, T_hi): first T_hi[0..18] -> T_hi[1..19], then T_lo[0..19] -> (T_lo[1..19], T_hi[0])!
        ShiftRight(B.ReinterpretCast<uint32_t>(), T_hi.ReinterpretCast<uint32_t>(), (uint32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Duplicate(B[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
        And(T_hi.ReinterpretCast<uint16_t>(), T_hi.ReinterpretCast<uint16_t>(),
            c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(FP_LIMBS * FP_REPS), bcast_u16);
        pipe_barrier(PIPE_V);
        Add(T_hi[FP_CL], T_hi[FP_CL], B[0], (int32_t)(FP_ELEMS - FP_CL));
        pipe_barrier(PIPE_V);

        ShiftRight(B.ReinterpretCast<uint32_t>(), T_lo.ReinterpretCast<uint32_t>(), (uint32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Adds(t0, B[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, u_160_to_8); // carry from limb 19 -> T_hi[0]!
        And(T_lo.ReinterpretCast<uint16_t>(), T_lo.ReinterpretCast<uint16_t>(),
            c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(FP_LIMBS * FP_REPS), bcast_u16);
        pipe_barrier(PIPE_V);
        Duplicate(B[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
        pipe_barrier(PIPE_V);
        Add(T_lo[FP_CL], T_lo[FP_CL], B[0], (int32_t)(FP_ELEMS - FP_CL));
        Add(T_hi[0], T_hi[0], t0, (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_8);
        pipe_barrier(PIPE_V);
    }

    // SM2 SOS Squaring + In-Place Zero-Mul Sparse-Solinas Mont Reduction on A (leaves result in A!)
    __aicore__ __attribute__((noinline)) void sm2_sqr_a_no_store() {
        sos_sqr_to_t();

        auto T_lo = T[0];
        auto T_hi = T[FP_ELEMS];
        BinaryRepeatParams b_8_160_0(1, 1, 1, 8, 160, 0);
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        BinaryRepeatParams b_160_160_8(1, 1, 1, 160, 160, 8);
        BinaryRepeatParams add_bcast_q(1, 1, 1, 8, 8, 8);

        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            And(t0.ReinterpretCast<uint16_t>(), T_lo[i * FP_CL].ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_CHUNKS, b_8_160_0);
            ShiftRight(t1, T_lo[i * FP_CL], (int32_t)13, (uint64_t)64, (uint8_t)FP_CHUNKS, u_160_to_8);
            pipe_barrier(PIPE_V);
            ShiftLeft(t2, t0, (int32_t)12, FP_V);
            ShiftLeft(t3, t0, (int32_t)5,  FP_V);
            uint32_t p1 = i + 1u, p4 = i + 4u, p7 = i + 7u, p17 = i + 17u, p19 = i + 19u;
            auto d1  = (p1  < 20u) ? T_lo[p1  * FP_CL] : T_hi[(p1  - 20u) * FP_CL];
            auto d4  = (p4  < 20u) ? T_lo[p4  * FP_CL] : T_hi[(p4  - 20u) * FP_CL];
            auto d7  = (p7  < 20u) ? T_lo[p7  * FP_CL] : T_hi[(p7  - 20u) * FP_CL];
            auto d17 = (p17 < 20u) ? T_lo[p17 * FP_CL] : T_hi[(p17 - 20u) * FP_CL];
            auto d19 = (p19 < 20u) ? T_lo[p19 * FP_CL] : T_hi[(p19 - 20u) * FP_CL];
            Add(d1, d1, t1, (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_8);
            pipe_barrier(PIPE_V);
            Add(d4, d4, t2, (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_8);
            Sub(d7, d7, t3, (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_8);
            pipe_barrier(PIPE_V);
            ShiftLeft(t2, t0, (int32_t)3, FP_V);
            ShiftLeft(t3, t0, (int32_t)9, FP_V);
            pipe_barrier(PIPE_V);
            Sub(d17, d17, t2, (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_8);
            Add(d19, d19, t3, (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_8);
            pipe_barrier(PIPE_V);
        }
        // Result is directly in T_hi (T[FP_ELEMS])! 1 unbiased carry pass + +2*P_SM2 + sm2_par_reduce_a!
        DataCopy(A[0], T_hi[0], FP_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], A[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Duplicate(T[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A[FP_CL], A[FP_CL], T[0], (int32_t)(FP_ELEMS - FP_CL));
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, add_bcast_q);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
    }

    __aicore__ inline void sm2_sqr(uint32_t dst, uint32_t sa) {
        load_a(sa);
        sm2_sqr_a_no_store();
        store_a(dst);
    }

    // In-UB Fused SM2 linear ops (ZERO intermediate L2 traffic!)
    __aicore__ inline void sm2_add_ab_to_a() {
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
    }
    __aicore__ inline void sm2_sub_ab_to_a() {
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q4_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
    }
    __aicore__ inline void sm2_sub_a_by_slot(uint32_t sb) {
        pipe_barrier(PIPE_ALL);
        load_b(sb);
        sm2_sub_ab_to_a();
    }
    __aicore__ inline void sm2_add_a_by_slot(uint32_t sb) {
        pipe_barrier(PIPE_ALL);
        load_b(sb);
        sm2_add_ab_to_a();
    }
    __aicore__ inline void sm2_sub_dbl_a_by_slot(uint32_t sb) {
        pipe_barrier(PIPE_ALL);
        load_b(sb);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Add(B, B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q4_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
    }
    __aicore__ inline void sm2_dbl_a() {
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Add(A, A, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
    }
    __aicore__ inline void sm2_tpl_a() {
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
    }
    __aicore__ inline void sm2_mul_small_a(int32_t k_small) {
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Muls(A, A, k_small, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
    }

    __aicore__ __attribute__((noinline)) void sm2_add(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_dbl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Add(A, A, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_tpl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_mul_small(uint32_t dst, uint32_t sa, int32_t k_small) {
        load_a(sa);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Muls(A, A, k_small, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_sub(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q4_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_neg(uint32_t dst, uint32_t sa) {
        load_a(sa);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Sub(A[ch * FP_CSTRIDE], Q4_vec[0], A[ch * FP_CSTRIDE], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    // Ultra-fast Chunked-Limb Masked Select (16 bcast And(r=20) + 1 Or(r=160) -> 3x faster!)
    __aicore__ __attribute__((noinline)) void vec_select(uint32_t dst, uint32_t sa, uint32_t sb,
                                                         const LocalTensor<uint32_t>& mask_u32,
                                                         const LocalTensor<uint32_t>& not_mask_u32) {
        load_ab(sa, sb);
        BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            auto ach = A[ch * FP_CSTRIDE].ReinterpretCast<uint16_t>();
            auto bch = B[ch * FP_CSTRIDE].ReinterpretCast<uint16_t>();
            auto mch = mask_u32[ch * FP_CL].ReinterpretCast<uint16_t>();
            auto nch = not_mask_u32[ch * FP_CL].ReinterpretCast<uint16_t>();
            And(ach, ach, mch, (uint64_t)128, (uint8_t)FP_LIMBS, bcast);
            And(bch, bch, nch, (uint64_t)128, (uint8_t)FP_LIMBS, bcast);
        }
        pipe_barrier(PIPE_V);
        Or(A.ReinterpretCast<uint16_t>(), A.ReinterpretCast<uint16_t>(),
           B.ReinterpretCast<uint16_t>(), (int32_t)(FP_ELEMS * 2));
        store_a(dst);
    }

    // 1-mask overload (computes ~mask in t3 in 0.02 us, saving caller UB!)
    __aicore__ __attribute__((noinline)) void vec_select_m(uint32_t dst, uint32_t sa, uint32_t sb,
                                                           const LocalTensor<uint32_t>& mask_u32) {
        auto nm_u16 = t3.ReinterpretCast<uint16_t>();
        Not(nm_u16, mask_u32.ReinterpretCast<uint16_t>(), (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        vec_select(dst, sa, sb, mask_u32, t3.ReinterpretCast<uint32_t>());
    }

    // ========================================================================
    // Chunked-Limb SM9 Field Arithmetic (Mont R = 2^260, Q_vec=Q, Q4_vec=4*Q)
    // ========================================================================

    // Core Chunked Ping-Pong CIOS MontMul20 on NC chunks (leaves result in T[0..NC_ELEMS-1]!)
    template <uint32_t NC>
    __aicore__ inline void sm9_mul_core_no_store_t(bool b_is_const_chunk0) {
        constexpr uint32_t NC_V     = NC * FP_CL;
        constexpr uint32_t NC_ELEMS = NC * FP_CSTRIDE;
        BinaryRepeatParams mul_bcast_a(1, 1, 1, 8, 0, 8);
        BinaryRepeatParams bcast_u16(1, 1, 1, 8, 8, 0);
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        UnaryRepeatParams  u_8_to_160(1, 1, 160, 8);
        BinaryRepeatParams b_8_160_8(1, 1, 1, 8, 160, 8);
        BinaryRepeatParams b_160_160_8(1, 1, 1, 160, 160, 8);

        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            auto T_cur = ((i & 1u) == 0u) ? T[0] : T[FP_ELEMS];
            auto T_nxt = ((i & 1u) == 0u) ? T[FP_ELEMS] : T[0];
            if (i == 0u) {
                for (uint32_t ch = 0; ch < NC; ++ch) {
                    uint32_t b_off = b_is_const_chunk0 ? 0u : (ch * FP_CSTRIDE);
                    Mul(T_cur[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], B[b_off],
                        (uint64_t)64, (uint8_t)FP_LIMBS, mul_bcast_a);
                }
                pipe_barrier(PIPE_V);
            } else {
                for (uint32_t ch = 0; ch < NC; ++ch) {
                    uint32_t b_off = b_is_const_chunk0 ? 0u : (ch * FP_CSTRIDE);
                    Mul(T_nxt[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE + i * FP_CL], B[b_off],
                        (uint64_t)64, (uint8_t)FP_LIMBS, mul_bcast_a);
                }
                pipe_barrier(PIPE_V);
                Add(T_cur[0], T_cur[0], T_nxt[0], (int32_t)NC_ELEMS);
                pipe_barrier(PIPE_V);
            }

            Muls(t1, T_cur[0], mod_pinv0, (uint64_t)64, (uint8_t)NC, u_160_to_8);
            pipe_barrier(PIPE_V);
            And(t1.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)NC, bcast_u16);
            pipe_barrier(PIPE_V);

            Muls(t0, t1, mod_q0, (int32_t)NC_V);
            for (uint32_t ch = 0; ch < NC; ++ch) {
                Mul(T_nxt[ch * FP_CSTRIDE], t1[ch * FP_CL], Q_vec[FP_CL],
                    (uint64_t)64, (uint8_t)(FP_LIMBS - 1u), mul_bcast_a);
            }
            pipe_barrier(PIPE_V);

            Add(t0, T_cur[0], t0, (uint64_t)64, (uint8_t)NC, b_8_160_8);
            Add(T_nxt[0], T_cur[FP_CL], T_nxt[0], (int32_t)(NC_ELEMS - FP_CL));
            pipe_barrier(PIPE_V);
            if (i == 10u) {
                Adds(T_nxt[19 * FP_CL], t2, (int32_t)0, (uint64_t)64, (uint8_t)NC, u_8_to_160);
            } else {
                Duplicate(T_nxt[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)NC, (uint16_t)1, (uint8_t)160);
            }
            ShiftRight(t0.ReinterpretCast<uint32_t>(), t0.ReinterpretCast<uint32_t>(), (uint32_t)13, NC_V);
            pipe_barrier(PIPE_V);
            Add(T_nxt[0], T_nxt[0], t0, (uint64_t)64, (uint8_t)NC, b_160_160_8);
            pipe_barrier(PIPE_V);

            if (i == 9u) {
                ShiftRight(T_cur.ReinterpretCast<uint32_t>(), T_nxt.ReinterpretCast<uint32_t>(), (uint32_t)13, NC_ELEMS);
                pipe_barrier(PIPE_V);
                Adds(t2, T_cur[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)NC, u_160_to_8);
                And(T_nxt.ReinterpretCast<uint16_t>(), T_nxt.ReinterpretCast<uint16_t>(),
                    c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(FP_LIMBS * NC), bcast_u16);
                pipe_barrier(PIPE_V);
                Duplicate(T_cur[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)NC, (uint16_t)1, (uint8_t)160);
                pipe_barrier(PIPE_V);
                Add(T_nxt[FP_CL], T_nxt[FP_CL], T_cur[0], (int32_t)(NC_ELEMS - FP_CL));
                pipe_barrier(PIPE_V);
            } else if (i == 19u) {
                for (int pass = 0; pass < 2; ++pass) {
                    ShiftRight(T_cur.ReinterpretCast<uint32_t>(), T_nxt.ReinterpretCast<uint32_t>(), (uint32_t)13, NC_ELEMS);
                    pipe_barrier(PIPE_V);
                    Duplicate(T_cur[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)NC, (uint16_t)1, (uint8_t)160);
                    And(T_nxt.ReinterpretCast<uint16_t>(), T_nxt.ReinterpretCast<uint16_t>(),
                        c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(FP_LIMBS * NC), bcast_u16);
                    pipe_barrier(PIPE_V);
                    Add(T_nxt[FP_CL], T_nxt[FP_CL], T_cur[0], (int32_t)(NC_ELEMS - FP_CL));
                    pipe_barrier(PIPE_V);
                }
            }
        }
    }

    __aicore__ __attribute__((noinline)) void sm9_mul_ab_to_tlo() {
        sm9_mul_core_no_store_t<FP_CHUNKS>(false);
    }

    __aicore__ __attribute__((noinline)) void sm9_mul_core(uint32_t dst, bool b_is_const_chunk0) {
        sm9_mul_core_no_store_t<FP_CHUNKS>(b_is_const_chunk0);
        store_t_lo(dst);
    }

    __aicore__ inline void sm9_mul(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        sm9_mul_core(dst, false);
    }

    __aicore__ __attribute__((noinline)) void sm9_mul_const(uint32_t dst, uint32_t sa, const int32_t C[20]) {
        load_a(sa);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) Duplicate(B[k * FP_CL], C[k], (int32_t)FP_CL);
        pipe_barrier(PIPE_V);
        sm9_mul_core(dst, true);
    }

    // Chunked SOS Squaring + Zero-i9-Carry Ping-Pong Mont Reduction on A (leaves result in T[0]!)
    __aicore__ __attribute__((noinline)) void sm9_sqr_a_to_tlo() {
        sos_sqr_to_t();
        // Move P_hi (T[FP_ELEMS]) into A (A is dead!), ping-pong T[0] <-> T[FP_ELEMS]!
        DataCopy(A, T[FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_V);

        BinaryRepeatParams mul_bcast_a(1, 1, 1, 8, 0, 8);
        BinaryRepeatParams bcast_u16(1, 1, 1, 8, 8, 0);
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        UnaryRepeatParams  u_160_to_160(1, 1, 160, 160);
        BinaryRepeatParams b_8_160_8(1, 1, 1, 8, 160, 8);
        BinaryRepeatParams b_160_160_8(1, 1, 1, 160, 160, 8);

        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            auto T_cur = ((i & 1u) == 0u) ? T[0] : T[FP_ELEMS];
            auto T_nxt = ((i & 1u) == 0u) ? T[FP_ELEMS] : T[0];
            Muls(t1, T_cur[0], mod_pinv0, (uint64_t)64, (uint8_t)FP_CHUNKS, u_160_to_8);
            pipe_barrier(PIPE_V);
            And(t1.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast_u16);
            pipe_barrier(PIPE_V);

            Muls(t0, t1, mod_q0, (int32_t)FP_V);
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                Mul(T_nxt[ch * FP_CSTRIDE], t1[ch * FP_CL], Q_vec[FP_CL],
                    (uint64_t)64, (uint8_t)(FP_LIMBS - 1u), mul_bcast_a);
            }
            pipe_barrier(PIPE_V);

            Add(t0, T_cur[0], t0, (uint64_t)64, (uint8_t)FP_CHUNKS, b_8_160_8);
            Add(T_nxt[0], T_cur[FP_CL], T_nxt[0], (int32_t)(FP_ELEMS - FP_CL));
            pipe_barrier(PIPE_V);
            Adds(T_nxt[19 * FP_CL], A[i * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, u_160_to_160);
            ShiftRight(t0.ReinterpretCast<uint32_t>(), t0.ReinterpretCast<uint32_t>(), (uint32_t)13, FP_V);
            pipe_barrier(PIPE_V);
            Add(T_nxt[0], T_nxt[0], t0, (uint64_t)64, (uint8_t)FP_CHUNKS, b_160_160_8);
            pipe_barrier(PIPE_V);
        }
        // Final 2 parallel carry passes on T[0] (guaranteed max 61% int32 without i=9 carry!)
        for (int pass = 0; pass < 2; ++pass) {
            ShiftRight(T[FP_ELEMS].ReinterpretCast<uint32_t>(), T[0].ReinterpretCast<uint32_t>(), (uint32_t)13, FP_ELEMS);
            pipe_barrier(PIPE_V);
            Duplicate(T[FP_ELEMS + 19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
            And(T[0].ReinterpretCast<uint16_t>(), T[0].ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(FP_LIMBS * FP_REPS), bcast_u16);
            pipe_barrier(PIPE_V);
            Add(T[FP_CL], T[FP_CL], T[FP_ELEMS], (int32_t)(FP_ELEMS - FP_CL));
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void sm9_sqr(uint32_t dst, uint32_t sa) {
        load_a(sa);
        sm9_sqr_a_to_tlo();
        store_t_lo(dst);
    }

    // 1-Pass Fully-Parallel SM9_Q Reduction on A[8][20][64] (Python-proven 100k ops: min=0, max<=8254, max19<=1040!)
    __aicore__ __attribute__((noinline)) void sm9_reduce_a_mod_q(int32_t extra_bias) {
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        BinaryRepeatParams b_8_160_8(1, 1, 1, 8, 160, 8);
        BinaryRepeatParams mul_bcast_a(1, 1, 1, 8, 0, 8);
        BinaryRepeatParams sub_bcast_b(1, 1, 1, 8, 8, 0);

        // a19_est = A[19] + (A[18] >> 13) -> q_est = max(0, ((a19_est - 385) * 22) >> 13)
        ShiftRight(t0, A[18 * FP_CL], (int32_t)13, (uint64_t)64, (uint8_t)FP_CHUNKS, u_160_to_8);
        pipe_barrier(PIPE_V);
        Add(t2, A[19 * FP_CL], t0, (uint64_t)64, (uint8_t)FP_CHUNKS, b_8_160_8);
        pipe_barrier(PIPE_V);
        Adds(t2, t2, (int32_t)(-mod_q19_bias), (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        Maxs(t2, t2, (int32_t)0, (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        Muls(t2, t2, mod_q19_mul, (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        ShiftRight(t2, t2, (int32_t)13, FP_V);
        pipe_barrier(PIPE_V);

        Add(t1, t2, t2, (int32_t)FP_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Mul(T[ch * FP_CSTRIDE], t2[ch * FP_CL], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, mul_bcast_a);
        }
        pipe_barrier(PIPE_V);
        if (extra_bias != 0) {
            Adds(t1, t1, extra_bias, (int32_t)FP_V);
        }
        Sub(A[0], A[0], T[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);

        // Single biased parallel carry/borrow pass on limbs 0..18!
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Sub(T[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], t1[ch * FP_CL],
                (uint64_t)64, (uint8_t)(FP_LIMBS - 1u), sub_bcast_b);
        }
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], T[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Duplicate(T[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A[FP_CL], A[FP_CL], T[0], (int32_t)(FP_ELEMS - FP_CL));
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((noinline)) void sm9_add(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_dbl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        Add(A, A, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_tpl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_mul_small(uint32_t dst, uint32_t sa, int32_t k_small) {
        load_a(sa);
        Muls(A, A, k_small, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_sub(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q4_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(4);
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_neg(uint32_t dst, uint32_t sa) {
        load_a(sa);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Sub(A[ch * FP_CSTRIDE], Q4_vec[0], A[ch * FP_CSTRIDE], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(4);
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_half(uint32_t dst, uint32_t sa) {
        load_a(sa);
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        BinaryRepeatParams b_8_160_8(1, 1, 1, 8, 160, 8);
        BinaryRepeatParams mul_bcast_a(1, 1, 1, 8, 0, 8);
        ShiftRight(t0, A[0], (int32_t)1, (uint64_t)64, (uint8_t)FP_CHUNKS, u_160_to_8);
        pipe_barrier(PIPE_V);
        ShiftLeft(t1, t0, (int32_t)1, FP_V);
        pipe_barrier(PIPE_V);
        Sub(t2, A[0], t1, (uint64_t)64, (uint8_t)FP_CHUNKS, b_8_160_8);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Mul(T[ch * FP_CSTRIDE], t2[ch * FP_CL], Q_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, mul_bcast_a);
        }
        pipe_barrier(PIPE_V);
        Add(A, A, T[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], A[0], (int32_t)1, FP_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)1, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(B[0], A[0], B[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], B[0], (int32_t)12, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Duplicate(B[0], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
        pipe_barrier(PIPE_V);
        Add(A[0], T[0], B[FP_CL], (int32_t)(FP_ELEMS - FP_CL));
        Adds(A[7 * FP_CSTRIDE + 19 * FP_CL], T[7 * FP_CSTRIDE + 19 * FP_CL], (int32_t)0, (int32_t)FP_CL);
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], A[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Duplicate(T[19 * FP_CL], (int32_t)0, (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A[FP_CL], A[FP_CL], T[0], (int32_t)(FP_ELEMS - FP_CL));
        pipe_barrier(PIPE_V);
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_add_q8_and_reduce() {
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        // Q8 = 2*Q4 (exact mod Q!)
        Add(T[0], Q4_vec[0], Q4_vec[0], (int32_t)FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], T[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(6);
    }

    __aicore__ __attribute__((noinline)) void sm9_sub2(uint32_t dst, uint32_t sa, uint32_t sb, uint32_t sc) {
        load_ab(sa, sb);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_ALL);
        load_b(sc);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_add_q8_and_reduce();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_sub_dbl(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Add(B, B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_add_q8_and_reduce();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_neg_dbl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Add(A, A, A, (int32_t)FP_ELEMS);
        Add(T[0], Q4_vec[0], Q4_vec[0], (int32_t)FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Sub(A[ch * FP_CSTRIDE], T[0], A[ch * FP_CSTRIDE], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(6);
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_3a_sub_2b(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        Add(B, B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_add_q8_and_reduce();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_3a_add_2b(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        Add(B, B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        store_a(dst);
    }

    __aicore__ inline void sm9_sub_2q(uint32_t dst, uint32_t sa, uint32_t sb) { sm9_sub(dst, sa, sb); }
    __aicore__ inline void sm9_sub_4q(uint32_t dst, uint32_t sa, uint32_t sb) { sm9_sub(dst, sa, sb); }

    // ========================================================================
    // In-UB Fused SM9 Primitives (Eliminate 33%-62.5% L2 Traffic in Fp2 & G1!)
    // ========================================================================
    __aicore__ inline void sm9_sub_ab_to_a() {
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q4_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(4);
    }
    __aicore__ inline void sm9_sub_tlo_by_slot_to_a(uint32_t sb) {
        pipe_barrier(PIPE_ALL);
        load_b(sb);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        Sub(A, T[0], B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Add(A[ch * FP_CSTRIDE], A[ch * FP_CSTRIDE], Q4_vec[0], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(4);
    }
    __aicore__ inline void sm9_sub_a_by_slot(uint32_t sb) {
        pipe_barrier(PIPE_ALL);
        load_b(sb);
        sm9_sub_ab_to_a();
    }
    __aicore__ inline void sm9_sub_dbl_a_by_slot(uint32_t sb) {
        pipe_barrier(PIPE_ALL);
        load_b(sb);
        Add(B, B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_add_q8_and_reduce();
    }
    __aicore__ inline void sm9_sub2_tlo_by_slots_to_a(uint32_t sb, uint32_t sc) {
        pipe_barrier(PIPE_ALL);
        load_b(sb);
        Sub(A, T[0], B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_ALL);
        load_b(sc);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_add_q8_and_reduce();
    }
    __aicore__ inline void sm9_dbl_a() {
        Add(A, A, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
    }
    __aicore__ inline void sm9_tpl_a() {
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
    }
    __aicore__ inline void sm9_mul_small_a(int32_t k_small) {
        Muls(A, A, k_small, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
    }

    // Fused In-UB Karatsuba Fp2 Mul: ONLY 2 L2 scratch slots (w0, w1), -33% L2 traffic! Safe when d == a or d == b!
    __aicore__ __attribute__((noinline)) void sm9_fp2_mul_fused(uint32_t d, uint32_t a, uint32_t b,
                                                                uint32_t w0, uint32_t w1) {
        // 1. T_hi = reduced(a0 + a1)
        load_ab(a, a + 1u);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        DataCopy(T[FP_ELEMS], A, FP_ELEMS);
        pipe_barrier(PIPE_ALL);
        // 2. w1 = (a0 + a1) * (b0 + b1)
        load_ab(b, b + 1u);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        DataCopy(B, A, FP_ELEMS);
        pipe_barrier(PIPE_V);
        DataCopy(A, T[FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_mul_ab_to_tlo();
        store_t_lo(w1);
        // 3. w0 = v0 = a0 * b0
        load_ab(a, b);
        sm9_mul_ab_to_tlo();
        store_t_lo(w0);
        // 4. T_hi = v1 = a1 * b1 (ZERO L2 store of v1!)
        load_ab(a + 1u, b + 1u);
        sm9_mul_ab_to_tlo();
        DataCopy(T[FP_ELEMS], T[0], FP_ELEMS);
        pipe_barrier(PIPE_ALL);
        // 5. d+0 = v0 - 2*v1
        load_a(w0);
        Add(B, T[FP_ELEMS], T[FP_ELEMS], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_add_q8_and_reduce();
        store_a(d);
        // 6. d+1 = w1 - v0 - v1
        load_ab(w1, w0);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A, A, T[FP_ELEMS], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_add_q8_and_reduce();
        store_a(d + 1u);
    }

    // Fused In-UB 2-Mul Complex Fp2 Sqr: ONLY 1 L2 scratch slot (w0), -62.5% L2 traffic! Safe when d == a!
    __aicore__ __attribute__((noinline)) void sm9_fp2_sqr_fused(uint32_t d, uint32_t a, uint32_t w0) {
        // 1. w0 = ab (A=a0, B=a1 stay live in UB!)
        load_ab(a, a + 1u);
        sm9_mul_ab_to_tlo();
        store_t_lo(w0);
        // 2. T_hi = a0 - 2*a1 (unreduced), A = reduced(a0 + a1)
        Add(T[0], B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(T[FP_ELEMS], A, T[0], (int32_t)FP_ELEMS);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        // 3. Swap A <-> T_hi via B, reduce (a0 - 2*a1) in A while T_hi holds reduced(a0 + a1)
        DataCopy(B, A, FP_ELEMS);
        pipe_barrier(PIPE_V);
        DataCopy(A, T[FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_V);
        DataCopy(T[FP_ELEMS], B, FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_add_q8_and_reduce();
        DataCopy(B, T[FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_V);
        // 4. T[0] = (a0 - 2*a1)*(a0 + a1)
        sm9_mul_ab_to_tlo();
        // 5. Load w0=ab -> B; d+0 = T[0]+ab, d+1 = 2*ab (ZERO second reload of ab!)
        pipe_barrier(PIPE_ALL);
        load_b(w0);
        Add(A, T[0], B, (int32_t)FP_ELEMS);
        DataCopy(T[FP_ELEMS], B, FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        store_a(d);
        Add(A, T[FP_ELEMS], T[FP_ELEMS], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q(0);
        store_a(d + 1u);
    }
    __aicore__ inline void sm9_neg_2q(uint32_t dst, uint32_t sa) { sm9_neg(dst, sa); }

    // ========================================================================
    // Fast Vector Unpackers: Flat SoA [w=0..7][l=0..511] OR AoS [512][8] -> Chunked [8][20][64]!
    // ========================================================================

    // Unpack flat [w=0..7][l=0..511] in E.T into Chunked-Limb A[8][20][64] & store to dst_slot!
    __aicore__ __attribute__((noinline)) void unpack_w8_in_t_to_slot(uint32_t dst_slot) {
        BinaryRepeatParams b_160_8_0(1, 1, 1, 160, 8, 0);
        auto t0_u32 = t0.ReinterpretCast<uint32_t>();
        auto t1_u32 = t1.ReinterpretCast<uint32_t>();
        auto t0_u16 = t0.ReinterpretCast<uint16_t>();
        auto t1_u16 = t1.ReinterpretCast<uint16_t>();
        auto c16    = c_1fff.ReinterpretCast<uint16_t>();
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            uint32_t bit = k * 13u;
            uint32_t w   = bit >> 5;
            uint32_t sh  = bit & 31u;
            auto ak_u16  = A[k * FP_CL].ReinterpretCast<uint16_t>();
            auto ww      = T[w * FP_V].ReinterpretCast<uint32_t>();
            if (sh == 0u) {
                And(ak_u16, ww.ReinterpretCast<uint16_t>(), c16, (uint64_t)128, (uint8_t)FP_CHUNKS, b_160_8_0);
                pipe_barrier(PIPE_V);
            } else {
                ShiftRight(t0_u32, ww, sh, FP_V);
                if (sh + 13u > 32u && w + 1u < 8u) {
                    auto wn = T[(w + 1u) * FP_V].ReinterpretCast<uint32_t>();
                    ShiftLeft(t1_u32, wn, 32u - sh, FP_V);
                    pipe_barrier(PIPE_V);
                    Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
                }
                pipe_barrier(PIPE_V);
                And(ak_u16, t0_u16, c16, (uint64_t)128, (uint8_t)FP_CHUNKS, b_160_8_0);
                pipe_barrier(PIPE_V);
            }
        }
        store_a(dst_slot);
    }

    // Unpack Chunked-SoA B[ch=0..7][w=0..7][j=0..63] (stride=64 blks!) -> A[8][20][64] (no store!)
    __aicore__ __attribute__((noinline)) void unpack_chunked_w8_in_b_to_a() {
        UnaryRepeatParams  u_64_to_8(1, 1, 8, 64);
        BinaryRepeatParams b_160_64_0(1, 1, 1, 160, 64, 0);
        BinaryRepeatParams b_160_8_0(1, 1, 1, 160, 8, 0);
        auto t0_u32 = t0.ReinterpretCast<uint32_t>();
        auto t1_u32 = t1.ReinterpretCast<uint32_t>();
        auto t0_u16 = t0.ReinterpretCast<uint16_t>();
        auto t1_u16 = t1.ReinterpretCast<uint16_t>();
        auto c16    = c_1fff.ReinterpretCast<uint16_t>();
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            uint32_t bit = k * 13u;
            uint32_t w   = bit >> 5;
            uint32_t sh  = bit & 31u;
            auto ak_u16  = A[k * FP_CL].ReinterpretCast<uint16_t>();
            auto ww      = B[w * FP_CL].ReinterpretCast<uint32_t>();
            if (sh == 0u) {
                And(ak_u16, ww.ReinterpretCast<uint16_t>(), c16, (uint64_t)128, (uint8_t)FP_CHUNKS, b_160_64_0);
                pipe_barrier(PIPE_V);
            } else {
                ShiftRight(t0_u32, ww, sh, (uint64_t)64, (uint8_t)FP_CHUNKS, u_64_to_8);
                if (sh + 13u > 32u && w + 1u < 8u) {
                    auto wn = B[(w + 1u) * FP_CL].ReinterpretCast<uint32_t>();
                    ShiftLeft(t1_u32, wn, 32u - sh, (uint64_t)64, (uint8_t)FP_CHUNKS, u_64_to_8);
                    pipe_barrier(PIPE_V);
                    Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
                }
                pipe_barrier(PIPE_V);
                And(ak_u16, t0_u16, c16, (uint64_t)128, (uint8_t)FP_CHUNKS, b_160_8_0);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ inline void unpack_chunked_w8_in_b_to_slot(uint32_t dst_slot) {
        unpack_chunked_w8_in_b_to_a();
        store_a(dst_slot);
    }

    // Unpack 2 chunks (128 lanes) in B[0..1023] -> A[0..2*FP_CSTRIDE-1] (used by GT quarter gather!)
    __aicore__ __attribute__((noinline)) void unpack_chunked_w8_2ch_in_b_to_a() {
        UnaryRepeatParams  u_64_to_8(1, 1, 8, 64);
        BinaryRepeatParams b_160_64_0(1, 1, 1, 160, 64, 0);
        BinaryRepeatParams b_160_8_0(1, 1, 1, 160, 8, 0);
        auto t0_u32 = t0.ReinterpretCast<uint32_t>();
        auto t1_u32 = t1.ReinterpretCast<uint32_t>();
        auto t0_u16 = t0.ReinterpretCast<uint16_t>();
        auto t1_u16 = t1.ReinterpretCast<uint16_t>();
        auto c16    = c_1fff.ReinterpretCast<uint16_t>();
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            uint32_t bit = k * 13u;
            uint32_t w   = bit >> 5;
            uint32_t sh  = bit & 31u;
            auto ak_u16  = A[k * FP_CL].ReinterpretCast<uint16_t>();
            auto ww      = B[w * FP_CL].ReinterpretCast<uint32_t>();
            if (sh == 0u) {
                And(ak_u16, ww.ReinterpretCast<uint16_t>(), c16, (uint64_t)128, (uint8_t)2, b_160_64_0);
                pipe_barrier(PIPE_V);
            } else {
                ShiftRight(t0_u32, ww, sh, (uint64_t)64, (uint8_t)2, u_64_to_8);
                if (sh + 13u > 32u && w + 1u < 8u) {
                    auto wn = B[(w + 1u) * FP_CL].ReinterpretCast<uint32_t>();
                    ShiftLeft(t1_u32, wn, 32u - sh, (uint64_t)64, (uint8_t)2, u_64_to_8);
                    pipe_barrier(PIPE_V);
                    Or(t0_u16, t0_u16, t1_u16, (int32_t)(128 * 2));
                }
                pipe_barrier(PIPE_V);
                And(ak_u16, t0_u16, c16, (uint64_t)128, (uint8_t)2, b_160_8_0);
                pipe_barrier(PIPE_V);
            }
        }
    }

    // In-place masked negation on A (clobbers T[0..FP_ELEMS-1], T[FP_ELEMS..], B, t0..t3!) -> store dst_slot!
    __aicore__ __attribute__((noinline)) void neg_a_masked_and_store(uint32_t dst_slot,
                                                                     const LocalTensor<uint32_t>& m_neg,
                                                                     bool is_sm9) {
        DataCopy(T[FP_ELEMS], A, FP_ELEMS);
        pipe_barrier(PIPE_V);
        BinaryRepeatParams rp(1, 1, 1, 8, 8, 8);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Sub(A[ch * FP_CSTRIDE], Q4_vec[0], A[ch * FP_CSTRIDE], (uint64_t)64, (uint8_t)FP_LIMBS, rp);
        }
        pipe_barrier(PIPE_V);
        if (is_sm9) sm9_reduce_a_mod_q(4);
        else        sm2_par_reduce_a();
        auto nm_u16 = t3.ReinterpretCast<uint16_t>();
        Not(nm_u16, m_neg.ReinterpretCast<uint16_t>(), (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            auto ach = A[ch * FP_CSTRIDE].ReinterpretCast<uint16_t>();
            auto och = T[FP_ELEMS + ch * FP_CSTRIDE].ReinterpretCast<uint16_t>();
            auto mch = m_neg[ch * FP_CL].ReinterpretCast<uint16_t>();
            auto nch = t3[ch * FP_CL].ReinterpretCast<uint16_t>();
            And(ach, ach, mch, (uint64_t)128, (uint8_t)FP_LIMBS, bcast);
            And(och, och, nch, (uint64_t)128, (uint8_t)FP_LIMBS, bcast);
        }
        pipe_barrier(PIPE_V);
        Or(A.ReinterpretCast<uint16_t>(), A.ReinterpretCast<uint16_t>(),
           T[FP_ELEMS].ReinterpretCast<uint16_t>(), (int32_t)(FP_ELEMS * 2));
        store_a(dst_slot);
    }

    __aicore__ inline void neg_slot_masked(uint32_t slot, const LocalTensor<uint32_t>& m_neg, bool is_sm9) {
        load_a(slot);
        neg_a_masked_and_store(slot, m_neg, is_sm9);
    }

    // Build Gather byte-offset table in t2: t2[w*64 + j] = (j * elem_u32_stride + w) * 4 (t2 untouched by unpack!)
    __aicore__ inline void build_gather_idx_t2(uint32_t elem_u32_stride) {
        Muls(t2, iota64, (int32_t)(elem_u32_stride * 4u), 64);
        pipe_barrier(PIPE_V);
        for (uint32_t w = 1u; w < 8u; ++w) {
            Adds(t2[w * 64u], t2[0], (int32_t)(w * 4u), 64);
        }
        pipe_barrier(PIPE_V);
    }

    // AoS G1/SM2 Affine[512] in T (512 * 64B = 32 KB from MTE2!) -> sx, sy (with optional masked neg on sy!)
    __aicore__ __attribute__((noinline)) void unpack_aos_pair_in_t_to_slots_neg(
            uint32_t sx, uint32_t sy, const LocalTensor<uint32_t>& m_neg, bool any_neg, bool is_sm9) {
        build_gather_idx_t2(16u);
        auto t_u32   = T.ReinterpretCast<uint32_t>();
        auto b_u32   = B.ReinterpretCast<uint32_t>();
        auto idx_u32 = t2.ReinterpretCast<uint32_t>();
        // Component 0: X -> sx
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Gather(b_u32[ch * 512u], t_u32[ch * 1024u], idx_u32, 0u, 512u);
        }
        pipe_barrier(PIPE_V);
        unpack_chunked_w8_in_b_to_slot(sx);
        // Component 1: Y -> sy (T is dead after Gather, so in-place neg_a_masked_and_store is 100% safe!)
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Gather(b_u32[ch * 512u], t_u32[ch * 1024u + 8u], idx_u32, 0u, 512u);
        }
        pipe_barrier(PIPE_V);
        unpack_chunked_w8_in_b_to_a();
        if (any_neg) neg_a_masked_and_store(sy, m_neg, is_sm9);
        else         store_a(sy);
    }

    // AoS G2 Affine[512] in T (512 * 128B = 64 KB from MTE2!) -> sx0, sx1, sy0, sy1 (with optional masked neg on y0,y1!)
    __aicore__ __attribute__((noinline)) void unpack_aos_g2_in_t_to_slots_neg(
            uint32_t sx0, uint32_t sx1, uint32_t sy0, uint32_t sy1,
            const LocalTensor<uint32_t>& m_neg, bool any_neg) {
        build_gather_idx_t2(32u);
        auto t_u32   = T.ReinterpretCast<uint32_t>();
        auto b_u32   = B.ReinterpretCast<uint32_t>();
        auto idx_u32 = t2.ReinterpretCast<uint32_t>();
        uint32_t dsts[4] = {sx0, sx1, sy0, sy1};
        for (uint32_t c = 0; c < 4u; ++c) {
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                Gather(b_u32[ch * 512u], t_u32[ch * 2048u + c * 8u], idx_u32, 0u, 512u);
            }
            pipe_barrier(PIPE_V);
            unpack_chunked_w8_in_b_to_a();
            if (c == 3u && any_neg) neg_a_masked_and_store(dsts[3], m_neg, true);
            else                    store_a(dsts[c]);
        }
        if (any_neg) neg_slot_masked(sy0, m_neg, true);
    }

    // AoS GT Fp12[128] quarter q (0..3, chunks 2q..2q+1) in T (128 * 384B = 48 KB from MTE2!) -> L2 slots dst_slot12+0..11
    __aicore__ __attribute__((noinline)) void unpack_aos_fp12_q_in_t_to_slots(uint32_t dst_slot12, uint32_t q) {
        build_gather_idx_t2(96u);
        auto t_u32   = T.ReinterpretCast<uint32_t>();
        auto b_u32   = B.ReinterpretCast<uint32_t>();
        auto idx_u32 = t2.ReinterpretCast<uint32_t>();
        uint32_t ch_off = (2u * q) * FP_CSTRIDE;
        for (uint32_t c = 0; c < 12u; ++c) {
            Gather(b_u32[0],    t_u32[c * 8u],         idx_u32, 0u, 512u);
            Gather(b_u32[512u], t_u32[6144u + c * 8u], idx_u32, 0u, 512u);
            pipe_barrier(PIPE_V);
            unpack_chunked_w8_2ch_in_b_to_a();
            pipe_barrier(PIPE_ALL);
            DataCopy(l2[(uint64_t)(dst_slot12 + c) * FP_ELEMS + ch_off], A[0], 2u * FP_CSTRIDE);
            pipe_barrier(PIPE_ALL);
        }
    }

    // Ultra-fast AoS U256s[512] (in E.T[0..4095], 16 KB from MTE2!) -> UB Gather -> Chunked slot!
    __aicore__ __attribute__((noinline)) void unpack_aos_u256_in_t_to_slot(uint32_t dst_slot) {
        auto t_u32 = T.ReinterpretCast<uint32_t>();
        auto b_u32 = B.ReinterpretCast<uint32_t>();
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Gather(b_u32[ch * 512u], t_u32[ch * 512u], idx_u256_t, 0u, 512u);
        }
        pipe_barrier(PIPE_V);
        unpack_chunked_w8_in_b_to_slot(dst_slot);
    }

    // 1-instruction 2D strided MTE2 load from GM/L2 AoS array (block_stride = elem_u32/8 - 1: 0=U256, 1=G1, 3=G2, 11=Fp12!)
    // NOTE: Does NOT flush scalar D-cache (caller flushes ONLY if scalar code wrote src_gm_u32 in this kernel!).
    __aicore__ inline void load_strided_gm_to_slot(uint32_t dst_slot, const __gm__ uint32_t* src_gm_u32,
                                                   uint32_t src_block_stride, uint32_t valid_lanes = FP_V) {
        GlobalTensor<uint32_t> gSrc;
        gSrc.SetGlobalBuffer((__gm__ uint32_t*)src_gm_u32, (uint64_t)valid_lanes * (src_block_stride + 1u) * 8u);
        if (src_block_stride == 0u) {
            DataCopy(T.ReinterpretCast<uint32_t>(), gSrc, valid_lanes * 8u);
        } else {
            DataCopyParams cp((uint16_t)valid_lanes, (uint16_t)1u, (uint16_t)src_block_stride, (uint16_t)0u);
            DataCopy(T.ReinterpretCast<uint32_t>(), gSrc, cp);
        }
        pipe_barrier(PIPE_ALL);
        unpack_aos_u256_in_t_to_slot(dst_slot);
    }

    // Direct GM/L2 AoS U256s[512] -> flush scalar D-cache -> MTE2 DataCopy + UB Gather + Unpack!
    __aicore__ inline void pack_gm_u256_to_slot(uint32_t dst_slot, const __gm__ cann_math::U256s* src_gm) {
        GlobalTensor<uint32_t> gSrc;
        gSrc.SetGlobalBuffer((__gm__ uint32_t*)src_gm, FP_V * 8u);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE>(gSrc);
        pipe_barrier(PIPE_ALL);
        DataCopy(T.ReinterpretCast<uint32_t>(), gSrc, FP_V * 8u);
        pipe_barrier(PIPE_ALL);
        unpack_aos_u256_in_t_to_slot(dst_slot);
    }

    // ========================================================================
    // Exact Branchless Canonical 20x13 -> 10x26 -> 8x32 Vector Pack & Zero Check
    // ========================================================================

    // Load src_slot and reduce to exact canonical [0, P-1] in 10 x 26-bit flat limbs at T[k*FP_V] (k=0..9)!
    // custom_c26 != nullptr enables canonical extraction for custom CIOS moduli (SM2_N, SM9_N) set via set_custom_mod()!
    __aicore__ __attribute__((noinline)) void canon_slot_to_p10_in_t(uint32_t src_slot, bool is_sm9,
                                                                     const int32_t* custom_c26 = nullptr) {
        load_a(src_slot);
        UnaryRepeatParams  u_160_to_8(1, 1, 8, 160);
        BinaryRepeatParams b_8_160_8(1, 1, 1, 8, 160, 8);
        BinaryRepeatParams mul_bcast_a(1, 1, 1, 8, 0, 8);

        if (is_sm9 || custom_c26 != nullptr) {
            // Biased zero-borrow q reduction: q = (A[19]*mod_q19_mul)>>13!
            Muls(t0, A[19 * FP_CL], mod_q19_mul, (uint64_t)64, (uint8_t)FP_CHUNKS, u_160_to_8);
            Duplicate(B[0], (int32_t)8191, (int32_t)FP_CSTRIDE);
            pipe_barrier(PIPE_V);
            ShiftRight(t0, t0, (int32_t)13, FP_V);
            Sub(B[0], B[0], Q_vec[0], (int32_t)FP_CSTRIDE);
            pipe_barrier(PIPE_V);
            Adds(B[0], B[0], (int32_t)1, (int32_t)FP_CL);
            Duplicate(B[19 * FP_CL], (int32_t)(-(mod_q19_top + 1)), (int32_t)FP_CL);
            pipe_barrier(PIPE_V);
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                Mul(T[ch * FP_CSTRIDE], t0[ch * FP_CL], B[0], (uint64_t)64, (uint8_t)FP_LIMBS, mul_bcast_a);
            }
            pipe_barrier(PIPE_V);
            Add(A[0], A[0], T[0], (int32_t)FP_ELEMS);
            pipe_barrier(PIPE_V);
        }

        // Pack 20x13-bit A -> 10x26-bit flat P[k] in T[k*FP_V] (k=0..9)
        for (uint32_t k = 0; k < 10u; ++k) {
            ShiftLeft(t0, A[(2u * k + 1u) * FP_CL], (int32_t)13, (uint64_t)64, (uint8_t)FP_CHUNKS, u_160_to_8);
            pipe_barrier(PIPE_V);
            Add(T[k * FP_V], A[(2u * k) * FP_CL], t0, (uint64_t)64, (uint8_t)FP_CHUNKS, b_8_160_8);
            pipe_barrier(PIPE_V);
        }
        // 9 sequential 26-bit carries -> P[0..8] strictly in [0, 2^26-1]
        for (uint32_t k = 0; k < 9u; ++k) {
            ShiftRight(t0, T[k * FP_V], (int32_t)26, FP_V);
            pipe_barrier(PIPE_V);
            ShiftLeft(t1, t0, (int32_t)26, FP_V);
            Add(T[(k + 1u) * FP_V], T[(k + 1u) * FP_V], t0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            Sub(T[k * FP_V], T[k * FP_V], t1, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
        }

        if (!is_sm9 && custom_c26 == nullptr) {
            // SM2_P: 2 rounds of exact (V mod 2^256) + q*(2^256 - P_SM2) -> strictly < 2^256!
            for (int r = 0; r < 2; ++r) {
                ShiftRight(t0, T[9u * FP_V], (int32_t)22, FP_V);
                pipe_barrier(PIPE_V);
                ShiftLeft(t1, t0, (int32_t)22, FP_V);
                Add(T[0u * FP_V], T[0u * FP_V], t0, (int32_t)FP_V);
                Muls(t2, t0, SM2_C256_26[2], (int32_t)FP_V);
                Muls(t3, t0, SM2_C256_26[3], (int32_t)FP_V);
                pipe_barrier(PIPE_V);
                Sub(T[9u * FP_V], T[9u * FP_V], t1, (int32_t)FP_V);
                Add(T[2u * FP_V], T[2u * FP_V], t2, (int32_t)FP_V);
                Add(T[3u * FP_V], T[3u * FP_V], t3, (int32_t)FP_V);
                pipe_barrier(PIPE_V);
                ShiftLeft(t1, t0, (int32_t)16, FP_V);
                pipe_barrier(PIPE_V);
                Add(T[8u * FP_V], T[8u * FP_V], t1, (int32_t)FP_V);
                pipe_barrier(PIPE_V);
                for (uint32_t k = 0; k < 9u; ++k) {
                    ShiftRight(t0, T[k * FP_V], (int32_t)26, FP_V);
                    pipe_barrier(PIPE_V);
                    ShiftLeft(t1, t0, (int32_t)26, FP_V);
                    Add(T[(k + 1u) * FP_V], T[(k + 1u) * FP_V], t0, (int32_t)FP_V);
                    pipe_barrier(PIPE_V);
                    Sub(T[k * FP_V], T[k * FP_V], t1, (int32_t)FP_V);
                    pipe_barrier(PIPE_V);
                }
            }
        } else if (custom_c26 != nullptr && mod_q19_top >= 500) {
            // Custom high-top modulus (e.g. SM2_N): fold any overflow >= 2^256 via 2 rounds of V_lo + q*(2^256 - N)
            for (int r = 0; r < 2; ++r) {
                ShiftRight(t0, T[9u * FP_V], (int32_t)22, FP_V);
                pipe_barrier(PIPE_V);
                ShiftLeft(t1, t0, (int32_t)22, FP_V);
                pipe_barrier(PIPE_V);
                Sub(T[9u * FP_V], T[9u * FP_V], t1, (int32_t)FP_V);
                for (uint32_t k = 0; k < 10u; ++k) {
                    if (custom_c26[k] != 0) {
                        Muls(t2, t0, custom_c26[k], (int32_t)FP_V);
                        pipe_barrier(PIPE_V);
                        Add(T[k * FP_V], T[k * FP_V], t2, (int32_t)FP_V);
                        pipe_barrier(PIPE_V);
                    }
                }
                for (uint32_t k = 0; k < 9u; ++k) {
                    ShiftRight(t0, T[k * FP_V], (int32_t)26, FP_V);
                    pipe_barrier(PIPE_V);
                    ShiftLeft(t1, t0, (int32_t)26, FP_V);
                    Add(T[(k + 1u) * FP_V], T[(k + 1u) * FP_V], t0, (int32_t)FP_V);
                    pipe_barrier(PIPE_V);
                    Sub(T[k * FP_V], T[k * FP_V], t1, (int32_t)FP_V);
                    pipe_barrier(PIPE_V);
                }
            }
        }

        // Exact branchless canonical: D = V + (2^256 - P) in T[FP_ELEMS + k*FP_V]; V >= P iff D[9] >= 2^22!
        const int32_t* c26 = (custom_c26 != nullptr) ? custom_c26 : (is_sm9 ? SM9_C256_26 : SM2_C256_26);
        for (uint32_t k = 0; k < 10u; ++k) {
            Adds(T[FP_ELEMS + k * FP_V], T[k * FP_V], c26[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < 9u; ++k) {
            ShiftRight(t0, T[FP_ELEMS + k * FP_V], (int32_t)26, FP_V);
            pipe_barrier(PIPE_V);
            ShiftLeft(t1, t0, (int32_t)26, FP_V);
            Add(T[FP_ELEMS + (k + 1u) * FP_V], T[FP_ELEMS + (k + 1u) * FP_V], t0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            Sub(T[FP_ELEMS + k * FP_V], T[FP_ELEMS + k * FP_V], t1, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
        }
        ShiftRight(t0, T[FP_ELEMS + 9u * FP_V], (int32_t)22, FP_V); // flag in {0, 1}
        pipe_barrier(PIPE_V);
        ShiftLeft(t1, t0, (int32_t)22, FP_V);
        Muls(t2, t0, (int32_t)(-1), (int32_t)FP_V); // m_ge: 0xFFFFFFFF if V >= P else 0
        pipe_barrier(PIPE_V);
        Sub(T[FP_ELEMS + 9u * FP_V], T[FP_ELEMS + 9u * FP_V], t1, (int32_t)FP_V);
        Not(t3.ReinterpretCast<uint16_t>(), t2.ReinterpretCast<uint16_t>(), (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        auto t2_u16 = t2.ReinterpretCast<uint16_t>();
        auto t3_u16 = t3.ReinterpretCast<uint16_t>();
        for (uint32_t k = 0; k < 10u; ++k) {
            auto pk = T[k * FP_V].ReinterpretCast<uint16_t>();
            auto dk = T[FP_ELEMS + k * FP_V].ReinterpretCast<uint16_t>();
            And(pk, pk, t3_u16, (int32_t)(FP_V * 2));
            And(dk, dk, t2_u16, (int32_t)(FP_V * 2));
        }
        pipe_barrier(PIPE_V);
        Or(T[0].ReinterpretCast<uint16_t>(), T[0].ReinterpretCast<uint16_t>(),
           T[FP_ELEMS].ReinterpretCast<uint16_t>(), (int32_t)(10u * FP_V * 2));
        pipe_barrier(PIPE_V);
    }

    // Exact canonical zero test: m_iszero[l] = (slot[l] == 0 mod P) ? 0xFFFFFFFF : 0; returns non-zero if any lane is 0!
    __aicore__ __attribute__((noinline)) uint32_t slot_is_zero_mask(uint32_t src_slot,
                                                                    LocalTensor<uint32_t>& m_iszero,
                                                                    bool is_sm9,
                                                                    const int32_t* custom_c26 = nullptr) {
        canon_slot_to_p10_in_t(src_slot, is_sm9, custom_c26);
        auto t0_u16 = t0.ReinterpretCast<uint16_t>();
        Or(t0_u16, T[0].ReinterpretCast<uint16_t>(), T[FP_V].ReinterpretCast<uint16_t>(), (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        for (uint32_t k = 2u; k < 10u; ++k) {
            Or(t0_u16, t0_u16, T[k * FP_V].ReinterpretCast<uint16_t>(), (int32_t)(FP_V * 2));
            pipe_barrier(PIPE_V);
        }
        // t0 in [0, 2^26-1] -> Mins(1) in {0,1} -> Adds(-1) in {-1=0xFFFFFFFF, 0}!
        Mins(t0, t0, (int32_t)1, (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        Adds(m_iszero.ReinterpretCast<int32_t>(), t0, (int32_t)(-1), (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        // Fast 3-step vector OR fold 512 -> 64 to check if ANY lane is zero!
        auto mz_u16 = m_iszero.ReinterpretCast<uint16_t>();
        Or(t0_u16, mz_u16[0], mz_u16[256u * 2u], (int32_t)(256u * 2u));
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16[0], t0_u16[128u * 2u], (int32_t)(128u * 2u));
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16[0], t0_u16[64u * 2u], (int32_t)(64u * 2u));
        pipe_barrier(PIPE_ALL);
        auto t0_u64 = t0.ReinterpretCast<uint64_t>();
        uint64_t any = 0ULL;
        for (uint32_t i = 0; i < 32u; ++i) any |= t0_u64.GetValue(i);
        return (any != 0ULL) ? 1u : 0u;
    }

    // Vectorized canonical [0, P-1] extract -> Chunked-SoA B -> AoS Gather into UB T[0..4095] (16 KB)!
    __aicore__ __attribute__((noinline)) void extract_slot_to_ub_t_u256(uint32_t src_slot, bool is_sm9,
                                                                        const int32_t* custom_c26 = nullptr) {
        canon_slot_to_p10_in_t(src_slot, is_sm9, custom_c26);
        auto t0_u32 = t0.ReinterpretCast<uint32_t>();
        auto t1_u32 = t1.ReinterpretCast<uint32_t>();
        auto t2_u32 = t2.ReinterpretCast<uint32_t>();
        auto t0_u16 = t0.ReinterpretCast<uint16_t>();
        auto t1_u16 = t1.ReinterpretCast<uint16_t>();
        auto t2_u16 = t2.ReinterpretCast<uint16_t>();
        auto b_u16  = B.ReinterpretCast<uint16_t>();
        BinaryRepeatParams copy_8_to_64(1, 1, 1, 64, 8, 8);

        // w0 = P0 | (P1 << 26)
        ShiftLeft(t1_u32, T[1u * FP_V].ReinterpretCast<uint32_t>(), 26u, FP_V);
        pipe_barrier(PIPE_V);
        Or(t0_u16, T[0u * FP_V].ReinterpretCast<uint16_t>(), t1_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(b_u16[0u * 128u], t0_u16, t0_u16, (uint64_t)128, (uint8_t)FP_CHUNKS, copy_8_to_64);
        pipe_barrier(PIPE_V);
        // w1 = (P1 >> 6) | (P2 << 20)
        ShiftRight(t0_u32, T[1u * FP_V].ReinterpretCast<uint32_t>(), 6u, FP_V);
        ShiftLeft(t1_u32, T[2u * FP_V].ReinterpretCast<uint32_t>(), 20u, FP_V);
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(b_u16[1u * 128u], t0_u16, t0_u16, (uint64_t)128, (uint8_t)FP_CHUNKS, copy_8_to_64);
        pipe_barrier(PIPE_V);
        // w2 = (P2 >> 12) | (P3 << 14)
        ShiftRight(t0_u32, T[2u * FP_V].ReinterpretCast<uint32_t>(), 12u, FP_V);
        ShiftLeft(t1_u32, T[3u * FP_V].ReinterpretCast<uint32_t>(), 14u, FP_V);
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(b_u16[2u * 128u], t0_u16, t0_u16, (uint64_t)128, (uint8_t)FP_CHUNKS, copy_8_to_64);
        pipe_barrier(PIPE_V);
        // w3 = (P3 >> 18) | (P4 << 8)
        ShiftRight(t0_u32, T[3u * FP_V].ReinterpretCast<uint32_t>(), 18u, FP_V);
        ShiftLeft(t1_u32, T[4u * FP_V].ReinterpretCast<uint32_t>(), 8u, FP_V);
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(b_u16[3u * 128u], t0_u16, t0_u16, (uint64_t)128, (uint8_t)FP_CHUNKS, copy_8_to_64);
        pipe_barrier(PIPE_V);
        // w4 = (P4 >> 24) | (P5 << 2) | (P6 << 28)
        ShiftRight(t0_u32, T[4u * FP_V].ReinterpretCast<uint32_t>(), 24u, FP_V);
        ShiftLeft(t1_u32, T[5u * FP_V].ReinterpretCast<uint32_t>(), 2u, FP_V);
        ShiftLeft(t2_u32, T[6u * FP_V].ReinterpretCast<uint32_t>(), 28u, FP_V);
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16, t2_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(b_u16[4u * 128u], t0_u16, t0_u16, (uint64_t)128, (uint8_t)FP_CHUNKS, copy_8_to_64);
        pipe_barrier(PIPE_V);
        // w5 = (P6 >> 4) | (P7 << 22)
        ShiftRight(t0_u32, T[6u * FP_V].ReinterpretCast<uint32_t>(), 4u, FP_V);
        ShiftLeft(t1_u32, T[7u * FP_V].ReinterpretCast<uint32_t>(), 22u, FP_V);
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(b_u16[5u * 128u], t0_u16, t0_u16, (uint64_t)128, (uint8_t)FP_CHUNKS, copy_8_to_64);
        pipe_barrier(PIPE_V);
        // w6 = (P7 >> 10) | (P8 << 16)
        ShiftRight(t0_u32, T[7u * FP_V].ReinterpretCast<uint32_t>(), 10u, FP_V);
        ShiftLeft(t1_u32, T[8u * FP_V].ReinterpretCast<uint32_t>(), 16u, FP_V);
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(b_u16[6u * 128u], t0_u16, t0_u16, (uint64_t)128, (uint8_t)FP_CHUNKS, copy_8_to_64);
        pipe_barrier(PIPE_V);
        // w7 = (P8 >> 16) | (P9 << 10)
        ShiftRight(t0_u32, T[8u * FP_V].ReinterpretCast<uint32_t>(), 16u, FP_V);
        ShiftLeft(t1_u32, T[9u * FP_V].ReinterpretCast<uint32_t>(), 10u, FP_V);
        pipe_barrier(PIPE_V);
        Or(t0_u16, t0_u16, t1_u16, (int32_t)(FP_V * 2));
        pipe_barrier(PIPE_V);
        Or(b_u16[7u * 128u], t0_u16, t0_u16, (uint64_t)128, (uint8_t)FP_CHUNKS, copy_8_to_64);
        pipe_barrier(PIPE_V);

        // Transpose Chunked-SoA B[ch][w][j] -> contiguous AoS T[ch][j][w] via idx_u256_aos!
        auto b_u32 = B.ReinterpretCast<uint32_t>();
        auto t_u32 = T.ReinterpretCast<uint32_t>();
        for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
            Gather(t_u32[ch * 512u], b_u32[ch * 512u], idx_u256_aos, 0u, 512u);
        }
        pipe_barrier(PIPE_ALL);
    }

    // Vectorized canonical [0, P-1] extract -> Chunked-SoA B -> AoS Gather T -> 1-op MTE3 (strided or flat)!
    // dst_block_stride = elem_u32/8 - 1: 0=U256(32B), 1=G1/SM2(64B), 3=G2(128B), 11=Fp12(384B)!
    __aicore__ inline void extract_slot_to_strided_gm_vec(
            uint32_t src_slot, __gm__ uint32_t* dst_gm_u32, uint32_t dst_block_stride,
            bool is_sm9, uint32_t valid_lanes = FP_V, const int32_t* custom_c26 = nullptr) {
        extract_slot_to_ub_t_u256(src_slot, is_sm9, custom_c26);
        auto t_u32 = T.ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> gDst;
        gDst.SetGlobalBuffer(dst_gm_u32, (uint64_t)valid_lanes * (dst_block_stride + 1u) * 8u);
        if (dst_block_stride == 0u) {
            DataCopy(gDst, t_u32, valid_lanes * 8u);
        } else {
            DataCopyParams cp((uint16_t)valid_lanes, (uint16_t)1u, (uint16_t)0u, (uint16_t)dst_block_stride);
            DataCopy(gDst, t_u32, cp);
        }
        pipe_barrier(PIPE_ALL);
    }

    // ========================================================================
    // 6-Level Vector Tree Batch Inversion (512 -> 8 -> 512, ~95 us = 18x faster!)
    // ========================================================================
    template <uint32_t NC>
    __aicore__ inline void vec_mul_ab_to_a_nc(bool is_sm9) {
        if (is_sm9) {
            sm9_mul_core_no_store_t<NC>(false);
            DataCopy(A[0], T[0], NC * FP_CSTRIDE);
            pipe_barrier(PIPE_V);
        } else {
            sm2_mul_core_no_store_t<NC>(false);
        }
    }

    __aicore__ __attribute__((noinline)) uint32_t vec_batch_inv_tree_fwd(
            uint32_t src_slot, uint32_t tmp0, uint32_t tmp1, uint32_t tmp_p4,
            LocalTensor<uint32_t>& m_iszero, cann_math::U256s p5_out[8], bool is_sm9,
            const int32_t* custom_c26 = nullptr, const int32_t* custom_r1 = nullptr,
            const uint32_t* custom_p_u32 = nullptr) {
        uint32_t any_z = slot_is_zero_mask(src_slot, m_iszero, is_sm9, custom_c26);
        load_a(src_slot);
        if (any_z) {
            const int32_t* r1 = (custom_r1 != nullptr) ? custom_r1 : (is_sm9 ? SM9_Q_R1_L : SM2_P_R1_260_L);
            for (uint32_t k = 0; k < FP_LIMBS; ++k) {
                Duplicate(B[k * FP_CL], r1[k], (uint64_t)64, (uint8_t)FP_CHUNKS, (uint16_t)1, (uint8_t)160);
            }
            Not(t3.ReinterpretCast<uint16_t>(), m_iszero.ReinterpretCast<uint16_t>(), (int32_t)(FP_V * 2));
            pipe_barrier(PIPE_V);
            BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                auto ach = A[ch * FP_CSTRIDE].ReinterpretCast<uint16_t>();
                auto bch = B[ch * FP_CSTRIDE].ReinterpretCast<uint16_t>();
                auto mch = m_iszero[ch * FP_CL].ReinterpretCast<uint16_t>();
                auto nch = t3[ch * FP_CL].ReinterpretCast<uint16_t>();
                And(bch, bch, mch, (uint64_t)128, (uint8_t)FP_LIMBS, bcast);
                And(ach, ach, nch, (uint64_t)128, (uint8_t)FP_LIMBS, bcast);
            }
            pipe_barrier(PIPE_V);
            Or(A.ReinterpretCast<uint16_t>(), A.ReinterpretCast<uint16_t>(),
               B.ReinterpretCast<uint16_t>(), (int32_t)(FP_ELEMS * 2));
            pipe_barrier(PIPE_V);
        }
        store_a(tmp0); // tmp0 = Z_safe[0..7]

        // Level 0: 8 -> 4 chunks
        DataCopy(B[0], A[4u * FP_CSTRIDE], 4u * FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<4u>(is_sm9);
        pipe_barrier(PIPE_ALL);
        DataCopy(l2[(uint64_t)tmp1 * FP_ELEMS], A[0], 4u * FP_CSTRIDE); // P0 -> tmp1[0..3]
        pipe_barrier(PIPE_ALL);

        // Level 1: 4 -> 2 chunks
        DataCopy(B[0], A[2u * FP_CSTRIDE], 2u * FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<2u>(is_sm9);
        pipe_barrier(PIPE_ALL);
        DataCopy(l2[(uint64_t)tmp1 * FP_ELEMS + 4u * FP_CSTRIDE], A[0], 2u * FP_CSTRIDE); // P1 -> tmp1[4..5]
        pipe_barrier(PIPE_ALL);

        // Level 2: 2 -> 1 chunk
        DataCopy(B[0], A[FP_CSTRIDE], FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<1u>(is_sm9);
        pipe_barrier(PIPE_ALL);
        DataCopy(l2[(uint64_t)tmp1 * FP_ELEMS + 6u * FP_CSTRIDE], A[0], FP_CSTRIDE); // P2 -> tmp1[6]
        pipe_barrier(PIPE_ALL);

        // Level 3: 64 -> 32 in chunk 0
        UnaryRepeatParams u_row(1, 1, 8, 8);
        Duplicate(B[0], (int32_t)0, (int32_t)FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        Adds(B[0], A[32u], (int32_t)0, (uint64_t)32, (uint8_t)FP_LIMBS, u_row);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<1u>(is_sm9);
        pipe_barrier(PIPE_ALL);
        DataCopy(l2[(uint64_t)tmp1 * FP_ELEMS + 7u * FP_CSTRIDE], A[0], FP_CSTRIDE); // P3 -> tmp1[7]
        pipe_barrier(PIPE_ALL);

        // Level 4: 32 -> 16 in chunk 0
        Duplicate(B[0], (int32_t)0, (int32_t)FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        Adds(B[0], A[16u], (int32_t)0, (uint64_t)16, (uint8_t)FP_LIMBS, u_row);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<1u>(is_sm9);
        pipe_barrier(PIPE_ALL);
        DataCopy(l2[(uint64_t)tmp_p4 * FP_ELEMS], A[0], FP_CSTRIDE); // P4 -> tmp_p4[0]
        pipe_barrier(PIPE_ALL);

        // Level 5: 16 -> 8 in chunk 0
        Duplicate(B[0], (int32_t)0, (int32_t)FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        Adds(B[0], A[8u], (int32_t)0, (uint64_t)8, (uint8_t)FP_LIMBS, u_row);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<1u>(is_sm9);
        pipe_barrier(PIPE_ALL);

        // Extract 8 lanes P5[0..7] directly from UB chunk 0 (160 reads = 0.8 us!)
        const uint32_t* P_u32 = (custom_p_u32 != nullptr) ? custom_p_u32 : (is_sm9 ? cann_math::SM9_Q_U32 : cann_math::SM2_P_U32);
        for (uint32_t j = 0; j < 8u; ++j) {
            int32_t L[20];
            for (uint32_t k = 0; k < FP_LIMBS; ++k) L[k] = A.GetValue(k * FP_CL + j);
            cann_math::limbs13_to_u256_canon(p5_out[j], L, P_u32);
        }
        return any_z;
    }

    __aicore__ __attribute__((noinline)) void vec_batch_inv_tree_bwd(
            uint32_t dst_slot, uint32_t tmp0, uint32_t tmp1, uint32_t tmp_p4,
            const LocalTensor<uint32_t>& m_iszero, uint32_t any_z,
            const cann_math::U256s inv5_in[8], bool is_sm9) {
        UnaryRepeatParams u_row(1, 1, 8, 8);
        Duplicate(A[0], (int32_t)0, (int32_t)FP_CSTRIDE);
        pipe_barrier(PIPE_ALL);
        for (uint32_t j = 0; j < 8u; ++j) {
            int32_t L[20];
            cann_math::u256_to_limbs13(L, inv5_in[j]);
            for (uint32_t k = 0; k < FP_LIMBS; ++k) A.SetValue(k * FP_CL + j, L[k]);
        }
        pipe_barrier(PIPE_ALL);

        // Level 5: 8 -> 16
        DataCopy(B[0], l2[(uint64_t)tmp_p4 * FP_ELEMS], FP_CSTRIDE);
        pipe_barrier(PIPE_ALL);
        Adds(A[8u], A[0], (int32_t)0, (uint64_t)8, (uint8_t)FP_LIMBS, u_row);
        Adds(T[0],  B[8u], (int32_t)0, (uint64_t)8, (uint8_t)FP_LIMBS, u_row);
        Adds(T[8u], B[0],  (int32_t)0, (uint64_t)8, (uint8_t)FP_LIMBS, u_row);
        pipe_barrier(PIPE_V);
        Adds(B[0], T[0], (int32_t)0, (uint64_t)16, (uint8_t)FP_LIMBS, u_row);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<1u>(is_sm9);

        // Level 4: 16 -> 32
        pipe_barrier(PIPE_ALL);
        DataCopy(B[0], l2[(uint64_t)tmp1 * FP_ELEMS + 7u * FP_CSTRIDE], FP_CSTRIDE);
        pipe_barrier(PIPE_ALL);
        Adds(A[16u], A[0],   (int32_t)0, (uint64_t)16, (uint8_t)FP_LIMBS, u_row);
        Adds(T[0],   B[16u], (int32_t)0, (uint64_t)16, (uint8_t)FP_LIMBS, u_row);
        Adds(T[16u], B[0],   (int32_t)0, (uint64_t)16, (uint8_t)FP_LIMBS, u_row);
        pipe_barrier(PIPE_V);
        Adds(B[0], T[0], (int32_t)0, (uint64_t)32, (uint8_t)FP_LIMBS, u_row);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<1u>(is_sm9);

        // Level 3: 32 -> 64
        pipe_barrier(PIPE_ALL);
        DataCopy(B[0], l2[(uint64_t)tmp1 * FP_ELEMS + 6u * FP_CSTRIDE], FP_CSTRIDE);
        pipe_barrier(PIPE_ALL);
        Adds(A[32u], A[0],   (int32_t)0, (uint64_t)32, (uint8_t)FP_LIMBS, u_row);
        Adds(T[0],   B[32u], (int32_t)0, (uint64_t)32, (uint8_t)FP_LIMBS, u_row);
        Adds(T[32u], B[0],   (int32_t)0, (uint64_t)32, (uint8_t)FP_LIMBS, u_row);
        pipe_barrier(PIPE_V);
        DataCopy(B[0], T[0], FP_CSTRIDE);
        pipe_barrier(PIPE_V);
        vec_mul_ab_to_a_nc<1u>(is_sm9);

        // Level 2: 64 -> 128 (2 chunks)
        pipe_barrier(PIPE_ALL);
        DataCopy(A[FP_CSTRIDE], A[0], FP_CSTRIDE);
        DataCopy(B[0],          l2[(uint64_t)tmp1 * FP_ELEMS + 5u * FP_CSTRIDE], FP_CSTRIDE);
        DataCopy(B[FP_CSTRIDE], l2[(uint64_t)tmp1 * FP_ELEMS + 4u * FP_CSTRIDE], FP_CSTRIDE);
        pipe_barrier(PIPE_ALL);
        vec_mul_ab_to_a_nc<2u>(is_sm9);

        // Level 1: 128 -> 256 (4 chunks)
        pipe_barrier(PIPE_ALL);
        DataCopy(A[2u * FP_CSTRIDE], A[0], 2u * FP_CSTRIDE);
        DataCopy(B[0],               l2[(uint64_t)tmp1 * FP_ELEMS + 2u * FP_CSTRIDE], 2u * FP_CSTRIDE);
        DataCopy(B[2u * FP_CSTRIDE], l2[(uint64_t)tmp1 * FP_ELEMS],                   2u * FP_CSTRIDE);
        pipe_barrier(PIPE_ALL);
        vec_mul_ab_to_a_nc<4u>(is_sm9);

        // Level 0: 256 -> 512 (8 chunks)
        pipe_barrier(PIPE_ALL);
        DataCopy(A[4u * FP_CSTRIDE], A[0], 4u * FP_CSTRIDE);
        DataCopy(B[0],               l2[(uint64_t)tmp0 * FP_ELEMS + 4u * FP_CSTRIDE], 4u * FP_CSTRIDE);
        DataCopy(B[4u * FP_CSTRIDE], l2[(uint64_t)tmp0 * FP_ELEMS],                   4u * FP_CSTRIDE);
        pipe_barrier(PIPE_ALL);
        vec_mul_ab_to_a_nc<8u>(is_sm9);

        if (any_z) {
            Not(t3.ReinterpretCast<uint16_t>(), m_iszero.ReinterpretCast<uint16_t>(), (int32_t)(FP_V * 2));
            pipe_barrier(PIPE_V);
            BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
            for (uint32_t ch = 0; ch < FP_CHUNKS; ++ch) {
                auto ach = A[ch * FP_CSTRIDE].ReinterpretCast<uint16_t>();
                auto nch = t3[ch * FP_CL].ReinterpretCast<uint16_t>();
                And(ach, ach, nch, (uint64_t)128, (uint8_t)FP_LIMBS, bcast);
            }
            pipe_barrier(PIPE_V);
        }
        store_a(dst_slot);
    }
};

} // namespace cann_vec
} // namespace guomi
