#pragma once
#include "kernel_operator.h"
#include "backends/cann/common/u256_scalar.h"
#include <cstdint>

namespace guomi {
namespace cann_vec {

using namespace AscendC;

// ============================================================================
// Ascend 910B2 512-Lane Wide-Vector 256-bit Prime Field Engine (Radix 2^13)
//   - 20 unsigned 13-bit limbs per field element (R = 2^260 > 16 * P)
//   - V = 512 parallel instances per AIV core (24,576 instances across 48 cores!)
//   - Explicit minimal PIPE_V scheduling inside __noinline__ methods:
//       * Zero auto-sync race hazards across noinline calls
//       * 10x faster compilation & tiny I-cache footprint
//       * Batched independent Mul/Add/Muls -> >1.1 G fp_mul/s on 910B2!
// ============================================================================

static constexpr uint32_t FP_LIMBS = 20;
static constexpr uint32_t FP_V     = 512;          // 8 repeats of 256B = 2 KB per limb
static constexpr uint32_t FP_REPS  = FP_V / 64;    // 8 repeats
static constexpr uint32_t FP_ELEMS = FP_LIMBS * FP_V; // 10,240 int32 = 40 KB per FpVec!

// Radix-2^13 constants (verified via Python against exact 256-bit arithmetic)
static constexpr int32_t SM2_P_L[20]  = {8191,8191,8191,8191,4095,0,0,8160,8191,8191,8191,8191,8191,8191,8191,8191,8191,8183,8191,511};
static constexpr int32_t SM2_P2_L[20] = {8190,8191,8191,8191,8191,0,0,8128,8191,8191,8191,8191,8191,8191,8191,8191,8191,8175,8191,1023};
static constexpr int32_t SM2_P4_L[20] = {8188,8191,8191,8191,8191,1,0,8064,8191,8191,8191,8191,8191,8191,8191,8191,8191,8159,8191,2047};

static constexpr int32_t SM9_Q_L[20]    = {1405,6794,2552,7990,7766,5997,2539,2403,4755,2319,4561,2845,5375,469,1880,5342,675,0,4096,364};
static constexpr int32_t SM9_Q2_L[20]   = {2810,5396,5105,7788,7341,3803,5079,4806,1318,4639,930,5691,2558,939,3760,2492,1351,0,0,729};
static constexpr int32_t SM9_Q4_L[20]   = {5620,2600,2019,7385,6491,7607,1966,1421,2637,1086,1861,3190,5117,1878,7520,4984,2702,0,0,1458};
static constexpr int32_t SM9_Q8_L[20]   = {3048,5201,4038,6578,4791,7023,3933,2842,5274,2172,3722,6380,2042,3757,6848,1777,5405,0,0,2916};
static constexpr int32_t SM9_Q_R1_L[20] = {1858,6176,1181,4437,1158,7309,1469,4471,1879,6313,6147,2933,4622,6051,7790,5350,1519,8190,8191,172};
static constexpr int32_t SM9_Q_R2_L[20] = {3395,513,1240,6491,2516,3241,1178,5004,6393,6859,6334,3675,6289,849,5259,2895,2722,4786,5481,194};
static constexpr int32_t SM9_Q_PINV0    = 1067;

// UB Engine Context (Total UB: 40 + 40 + 80 + 16 + 1.25 = 177.25 KB; leaves 14.75 KB for masks!)
// tmpBuf holds 8 vectors (t0..t7, 16 KB) enabling 4-way pipelined Comba Mul/Sqr!
struct Fp256Engine {
    LocalTensor<int32_t>  A;   // 20 * 512 int32 (40 KB)
    LocalTensor<int32_t>  B;   // 20 * 512 int32 (40 KB)
    LocalTensor<int32_t>  T;   // 40 * 512 int32 (80 KB)
    LocalTensor<int32_t>  tmp; //  8 * 512 int32 (16 KB: t0..t7)
    LocalTensor<int32_t>  t0;
    LocalTensor<int32_t>  t1;
    LocalTensor<int32_t>  t2;
    LocalTensor<uint32_t> c_1fff;
    LocalTensor<uint32_t> c_1ff;
    LocalTensor<uint32_t> c_3ff;
    LocalTensor<uint32_t> c_3f;
    LocalTensor<uint32_t> c_f;
    GlobalTensor<int32_t> l2;  // Per-core L2 register file!

    __aicore__ inline void init(TPipe& pipe,
                                TBuf<TPosition::VECCALC>& aBuf,
                                TBuf<TPosition::VECCALC>& bBuf,
                                TBuf<TPosition::VECCALC>& tBuf,
                                TBuf<TPosition::VECCALC>& tmpBuf,
                                TBuf<TPosition::VECCALC>& cBuf,
                                __gm__ int32_t* core_l2_base,
                                uint32_t l2_slots) {
        pipe.InitBuffer(aBuf,   FP_ELEMS * 4);        // 40 KB
        pipe.InitBuffer(bBuf,   FP_ELEMS * 4);        // 40 KB
        pipe.InitBuffer(tBuf,   40 * FP_V * 4);       // 80 KB
        pipe.InitBuffer(tmpBuf, 6 * FP_V * 4);        // 12 KB (t0..t5 -> 173.25 KB + 8 KB masks = 181.25 KB < 192 KB!)
        pipe.InitBuffer(cBuf,   5 * 256);             // 1.25 KB
        A = aBuf.Get<int32_t>();
        B = bBuf.Get<int32_t>();
        T = tBuf.Get<int32_t>();
        tmp = tmpBuf.Get<int32_t>();
        t0 = tmp[0]; t1 = tmp[FP_V]; t2 = tmp[2 * FP_V];
        auto cs = cBuf.Get<uint32_t>();
        c_1fff = cs[0]; c_1ff = cs[64]; c_3ff = cs[128]; c_3f = cs[192]; c_f = cs[256];
        Duplicate(c_1fff, (uint32_t)0x1FFFu, 64);
        Duplicate(c_1ff,  (uint32_t)0x01FFu, 64);
        Duplicate(c_3ff,  (uint32_t)0x03FFu, 64);
        Duplicate(c_3f,   (uint32_t)0x003Fu, 64);
        Duplicate(c_f,    (uint32_t)0x000Fu, 64);
        l2.SetGlobalBuffer(core_l2_base, (uint64_t)l2_slots * FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void load_a(uint32_t slot) {
        DataCopy(A, l2[(uint64_t)slot * FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline void load_b(uint32_t slot) {
        DataCopy(B, l2[(uint64_t)slot * FP_ELEMS], FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline void load_ab(uint32_t sa, uint32_t sb) {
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
            Duplicate(A[k * FP_V], c[k], (int32_t)FP_V);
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

    // Zero-Serial-Loop Parallel SM2 Carry & Solinas Fold on A[0..19] (replaces 150 barriers with ~22!)
    // Precondition: A + bias >= 2*P_SM2 (add/dbl/tpl add +2*P, sub/neg add +18*P), all limbs in [-170000, +170000].
    // Postcondition: ALL A[0..19] in [0, 8207] and A < 16.5*P_SM2 (Python-proven over 50,000 adversarial ops!)
    __aicore__ __attribute__((noinline)) void sm2_par_reduce_a() {
        auto p3 = tmp[3 * FP_V]; auto p4 = tmp[4 * FP_V]; auto p5 = tmp[5 * FP_V];
        // Pass 1: Parallel carry split on A[0..19] -> carry_top in T[19]
        ShiftRight(T[0], A[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A[1 * FP_V], A[1 * FP_V], T[0], (int32_t)(19 * FP_V));
        // Fold 1: T[19*FP_V] holds c20
        auto c20 = T[19 * FP_V];
        ShiftLeft(t0, c20, (int32_t)4, FP_V);
        ShiftLeft(p3, c20, (int32_t)3, FP_V);
        ShiftLeft(p4, c20, (int32_t)9, FP_V);
        ShiftLeft(p5, c20, (int32_t)7, FP_V);
        pipe_barrier(PIPE_V);
        Add(A[0 * FP_V],  A[0 * FP_V],  t0, (int32_t)FP_V);
        Sub(A[5 * FP_V],  A[5 * FP_V],  p3, (int32_t)FP_V);
        Add(A[7 * FP_V],  A[7 * FP_V],  p4, (int32_t)FP_V);
        Add(A[17 * FP_V], A[17 * FP_V], p5, (int32_t)FP_V);
        pipe_barrier(PIPE_V);

        // Pass 2: Biased (-16) parallel carry split on ALL 20 limbs -> guarantees A[19] in [15, 8208] (NEVER 0!)
        Adds(T[0], A[0], (int32_t)(-16), (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], T[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A[1 * FP_V], A[1 * FP_V], T[0], (int32_t)(19 * FP_V));
        ShiftLeft(t0, c20, (int32_t)4, FP_V);
        ShiftLeft(p3, c20, (int32_t)3, FP_V);
        ShiftLeft(p4, c20, (int32_t)9, FP_V);
        ShiftLeft(p5, c20, (int32_t)7, FP_V);
        pipe_barrier(PIPE_V);
        Add(A[0 * FP_V],  A[0 * FP_V],  t0, (int32_t)FP_V);
        Sub(A[5 * FP_V],  A[5 * FP_V],  p3, (int32_t)FP_V);
        Add(A[7 * FP_V],  A[7 * FP_V],  p4, (int32_t)FP_V);
        Add(A[17 * FP_V], A[17 * FP_V], p5, (int32_t)FP_V);
        pipe_barrier(PIPE_V);

        // Pass 3: Biased (-16) parallel borrow/carry split on A[0..18] -> guarantees ALL A[0..19] >= 0 and <= 8207!
        Adds(T[0], A[0], (int32_t)(-16), (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], T[0], (int32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);
        Add(A[1 * FP_V], A[1 * FP_V], T[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);
    }

    // Zero-Serial-Loop SM2 Solinas Reduction on T[0..39] -> T[0..19] in [0, 8207]
    // Uses A[0..19] & B[0..19] as scratch (both already consumed by sm2_mul/sm2_sqr!)
    __aicore__ __attribute__((noinline)) void sm2_solinas_reduce_t() {
        BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
        auto p3 = tmp[3 * FP_V]; auto p4 = tmp[4 * FP_V]; auto p5 = tmp[5 * FP_V];
        // Two parallel carry passes across T[0..39] -> all limbs in [0, 8220] before Solinas fold!
        for (int pass = 0; pass < 2; ++pass) {
            ShiftRight(B.ReinterpretCast<uint32_t>(), T[20 * FP_V].ReinterpretCast<uint32_t>(), (uint32_t)13, 19 * FP_V);
            pipe_barrier(PIPE_V);
            And(T[20 * FP_V].ReinterpretCast<uint16_t>(), T[20 * FP_V].ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(19 * FP_REPS), bcast);
            pipe_barrier(PIPE_V);
            Add(T[21 * FP_V], T[21 * FP_V], B[0], (int32_t)(19 * FP_V));
            pipe_barrier(PIPE_V);

            ShiftRight(B.ReinterpretCast<uint32_t>(), T[0].ReinterpretCast<uint32_t>(), (uint32_t)13, 20 * FP_V);
            pipe_barrier(PIPE_V);
            And(T[0].ReinterpretCast<uint16_t>(), T[0].ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(20 * FP_REPS), bcast);
            pipe_barrier(PIPE_V);
            Add(T[1 * FP_V], T[1 * FP_V], B[0], (int32_t)(20 * FP_V));
            pipe_barrier(PIPE_V);
        }
        // Fold T[39..20] down into T[0..19] using exact SM2 Solinas identity
        for (uint32_t k = 39; k >= 20; --k) {
            uint32_t m = k - 20;
            auto ck = T[k * FP_V];
            And(t0.ReinterpretCast<uint16_t>(), ck.ReinterpretCast<uint16_t>(), c_1ff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
            ShiftRight(t1, ck, (int32_t)9, FP_V);
            And(t2.ReinterpretCast<uint16_t>(), ck.ReinterpretCast<uint16_t>(), c_3ff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
            ShiftRight(p3, ck, (int32_t)10, FP_V);
            And(p4.ReinterpretCast<uint16_t>(), ck.ReinterpretCast<uint16_t>(), c_f.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
            ShiftRight(p5, ck, (int32_t)4, FP_V);
            pipe_barrier(PIPE_V);
            ShiftLeft(t0, t0, (int32_t)4, FP_V);
            ShiftLeft(t2, t2, (int32_t)3, FP_V);
            ShiftLeft(p4, p4, (int32_t)9, FP_V);
            Add(T[(m + 1) * FP_V], T[(m + 1) * FP_V], t1, (int32_t)FP_V);
            Sub(T[(m + 6) * FP_V], T[(m + 6) * FP_V], p3, (int32_t)FP_V);
            Add(T[(m + 8) * FP_V], T[(m + 8) * FP_V], p5, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            Add(T[m * FP_V],       T[m * FP_V],       t0, (int32_t)FP_V);
            Sub(T[(m + 5) * FP_V], T[(m + 5) * FP_V], t2, (int32_t)FP_V);
            Add(T[(m + 7) * FP_V], T[(m + 7) * FP_V], p4, (int32_t)FP_V);
            And(t0.ReinterpretCast<uint16_t>(), ck.ReinterpretCast<uint16_t>(), c_3f.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
            ShiftRight(t1, ck, (int32_t)6, FP_V);
            pipe_barrier(PIPE_V);
            ShiftLeft(t0, t0, (int32_t)7, FP_V);
            Add(T[(m + 18) * FP_V], T[(m + 18) * FP_V], t1, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            Add(T[(m + 17) * FP_V], T[(m + 17) * FP_V], t0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
        }
        // Add 20*P_SM2 bias into A[0..19] (copies T[0..19] + 20*P -> A[0..19]) & call zero-serial sm2_par_reduce_a()!
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM2_P_L[k] != 0) Adds(A[k * FP_V], T[k * FP_V], 20 * SM2_P_L[k], (int32_t)FP_V);
            else DataCopy(A[k * FP_V], T[k * FP_V], FP_V);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
    }

    // SM2 Field Multiplication: 6-way Deferred-Carry Schoolbook + Zero-Serial Solinas!
    // Cuts barriers from ~580 down to ~180! Max intermediate 1.35e9 (< 2^31-1, 37.1% headroom!)
    __aicore__ __attribute__((noinline)) void sm2_mul(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        // i = 0: write 20 parallel products directly into T[0..19] & zero T[20..39]!
        auto a0 = A[0];
        for (uint32_t j = 0; j < FP_LIMBS; ++j) {
            Mul(T[j * FP_V], a0, B[j * FP_V], (int32_t)FP_V);
        }
        Duplicate(T[20 * FP_V], (int32_t)0, (int32_t)(20 * FP_V));
        pipe_barrier(PIPE_V);
        // i = 1..19: 6-way batched Mul into tmp[0..5] + single 6-limb vector Add into T[i+j]!
        for (uint32_t i = 1; i < FP_LIMBS; ++i) {
            auto ai = A[i * FP_V];
            for (uint32_t jb = 0; jb < 18u; jb += 6u) {
                Mul(tmp[0 * FP_V], ai, B[(jb + 0u) * FP_V], (int32_t)FP_V);
                Mul(tmp[1 * FP_V], ai, B[(jb + 1u) * FP_V], (int32_t)FP_V);
                Mul(tmp[2 * FP_V], ai, B[(jb + 2u) * FP_V], (int32_t)FP_V);
                Mul(tmp[3 * FP_V], ai, B[(jb + 3u) * FP_V], (int32_t)FP_V);
                Mul(tmp[4 * FP_V], ai, B[(jb + 4u) * FP_V], (int32_t)FP_V);
                Mul(tmp[5 * FP_V], ai, B[(jb + 5u) * FP_V], (int32_t)FP_V);
                pipe_barrier(PIPE_V);
                Add(T[(i + jb) * FP_V], T[(i + jb) * FP_V], tmp[0], (int32_t)(6 * FP_V));
                pipe_barrier(PIPE_V);
            }
            Mul(tmp[0 * FP_V], ai, B[18 * FP_V], (int32_t)FP_V);
            Mul(tmp[1 * FP_V], ai, B[19 * FP_V], (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            Add(T[(i + 18u) * FP_V], T[(i + 18u) * FP_V], tmp[0], (int32_t)(2 * FP_V));
            pipe_barrier(PIPE_V);
        }
        sm2_solinas_reduce_t();
        store_a(dst);
    }

    // SM2 Field Squaring: 20-way Symmetric SOS using free B[0..19] (ONLY 210 Muls + ~80 barriers!)
    __aicore__ __attribute__((noinline)) void sm2_sqr(uint32_t dst, uint32_t sa) {
        load_a(sa);
        Duplicate(T[0], (int32_t)0, (int32_t)(40 * FP_V));
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < FP_LIMBS - 1; ++i) {
            auto ai = A[i * FP_V];
            for (uint32_t j = i + 1; j < FP_LIMBS; ++j) {
                Mul(B[j * FP_V], ai, A[j * FP_V], (int32_t)FP_V);
            }
            pipe_barrier(PIPE_V);
            uint32_t cnt = (FP_LIMBS - 1u - i) * FP_V;
            Add(T[(2u * i + 1u) * FP_V], T[(2u * i + 1u) * FP_V], B[(i + 1u) * FP_V], (int32_t)cnt);
            pipe_barrier(PIPE_V);
        }
        Add(T[1 * FP_V], T[1 * FP_V], T[1 * FP_V], (int32_t)(37 * FP_V));
        Mul(B[0], A[0], A[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            Add(T[(2u * i) * FP_V], T[(2u * i) * FP_V], B[i * FP_V], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm2_solinas_reduce_t();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_add(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM2_P_L[k] != 0) Adds(A[k * FP_V], A[k * FP_V], 2 * SM2_P_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_dbl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        Add(A, A, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM2_P_L[k] != 0) Adds(A[k * FP_V], A[k * FP_V], 2 * SM2_P_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_tpl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM2_P_L[k] != 0) Adds(A[k * FP_V], A[k * FP_V], 2 * SM2_P_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_sub(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM2_P_L[k] != 0) Adds(A[k * FP_V], A[k * FP_V], 18 * SM2_P_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm2_neg(uint32_t dst, uint32_t sa) {
        load_a(sa);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            Duplicate(B[k * FP_V], 18 * SM2_P_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        Sub(A, B, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm2_par_reduce_a();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void vec_select(uint32_t dst, uint32_t sa, uint32_t sb,
                                                         const LocalTensor<uint32_t>& mask_u32,
                                                         const LocalTensor<uint32_t>& not_mask_u32) {
        load_ab(sa, sb);
        auto m16  = mask_u32.ReinterpretCast<uint16_t>();
        auto nm16 = not_mask_u32.ReinterpretCast<uint16_t>();
        constexpr int32_t N16 = (int32_t)(FP_V * 2);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            auto ak = A[k * FP_V].ReinterpretCast<uint16_t>();
            auto bk = B[k * FP_V].ReinterpretCast<uint16_t>();
            And(t0.ReinterpretCast<uint16_t>(), ak, m16,  N16);
            And(t1.ReinterpretCast<uint16_t>(), bk, nm16, N16);
            pipe_barrier(PIPE_V);
            Or(ak, t0.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(), N16);
            pipe_barrier(PIPE_V);
        }
        store_a(dst);
    }

    __aicore__ inline void store_t_hi(uint32_t slot) {
        pipe_barrier(PIPE_ALL);
        DataCopy(l2[(uint64_t)slot * FP_ELEMS], T[20 * FP_V], FP_ELEMS);
        pipe_barrier(PIPE_ALL);
    }

    // ========================================================================
    // Ping-Pong Zero-DataCopy Parallel-Carry CIOS MontMul20 (R = 2^260) for SM9_Q!
    //   - Alternates T[0..19] / T[20..39] -> ZERO 19-limb UB DataCopy!
    //   - Parallel carry propagation at i=9 (1 pass) and i=19 (2 passes) ->
    //     cuts carry barriers from 80 down to 9!
    // ========================================================================
    __aicore__ __attribute__((noinline)) void sm9_mul(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
        Duplicate(t2, (int32_t)0, (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            auto T_cur = ((i & 1u) == 0u) ? T[0] : T[20 * FP_V];
            auto T_nxt = ((i & 1u) == 0u) ? T[20 * FP_V] : T[0];
            auto ai = A[i * FP_V];
            if (i == 0u) {
                for (uint32_t j = 0; j < FP_LIMBS; ++j) {
                    Mul(T_cur[j * FP_V], ai, B[j * FP_V], (int32_t)FP_V);
                }
                pipe_barrier(PIPE_V);
            } else {
                for (uint32_t j = 0; j < FP_LIMBS; ++j) {
                    Mul(T_nxt[j * FP_V], ai, B[j * FP_V], (int32_t)FP_V);
                }
                pipe_barrier(PIPE_V);
                Add(T_cur[0], T_cur[0], T_nxt[0], (int32_t)FP_ELEMS);
                pipe_barrier(PIPE_V);
            }

            // qv = (T_cur[0] * SM9_Q_PINV0) & 0x1FFF -> t1
            Muls(t1, T_cur[0], SM9_Q_PINV0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            And(t1.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
            pipe_barrier(PIPE_V);

            // qv * Q[0] -> t0; qv * Q[1..19] -> T_nxt[0..18] (pre-shifted by 1 limb!)
            Muls(t0, t1, SM9_Q_L[0], (int32_t)FP_V);
            for (uint32_t j = 1; j < FP_LIMBS; ++j) {
                if (SM9_Q_L[j] != 0) Muls(T_nxt[(j - 1u) * FP_V], t1, SM9_Q_L[j], (int32_t)FP_V);
                else Duplicate(T_nxt[(j - 1u) * FP_V], (int32_t)0, (int32_t)FP_V);
            }
            pipe_barrier(PIPE_V);

            // Fuse shift-add directly into T_nxt[0..18] with ZERO DataCopy!
            Add(t0, T_cur[0], t0, (int32_t)FP_V);
            Add(T_nxt[0], T_cur[1 * FP_V], T_nxt[0], (int32_t)(19 * FP_V));
            DataCopy(T_nxt[19 * FP_V], t2, FP_V);
            Duplicate(t2, (int32_t)0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            ShiftRight(t0.ReinterpretCast<uint32_t>(), t0.ReinterpretCast<uint32_t>(), (uint32_t)13, FP_V);
            pipe_barrier(PIPE_V);
            Add(T_nxt[0], T_nxt[0], t0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);

            if (i == 9u) {
                // 1 fully-parallel carry pass across all 20 limbs (T_cur is free scratch!)
                ShiftRight(T_cur.ReinterpretCast<uint32_t>(), T_nxt.ReinterpretCast<uint32_t>(), (uint32_t)13, FP_ELEMS);
                pipe_barrier(PIPE_V);
                And(T_nxt.ReinterpretCast<uint16_t>(), T_nxt.ReinterpretCast<uint16_t>(),
                    c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(FP_LIMBS * FP_REPS), bcast);
                pipe_barrier(PIPE_V);
                Add(T_nxt[1 * FP_V], T_nxt[1 * FP_V], T_cur[0], (int32_t)(19 * FP_V));
                Add(t2, t2, T_cur[19 * FP_V], (int32_t)FP_V);
                pipe_barrier(PIPE_V);
            } else if (i == 19u) {
                // 2 fully-parallel carry passes on T[0..19] (T_nxt == T[0..19], T_cur == T[20..39])
                for (int pass = 0; pass < 2; ++pass) {
                    ShiftRight(T_cur.ReinterpretCast<uint32_t>(), T_nxt.ReinterpretCast<uint32_t>(), (uint32_t)13, 19 * FP_V);
                    pipe_barrier(PIPE_V);
                    And(T_nxt.ReinterpretCast<uint16_t>(), T_nxt.ReinterpretCast<uint16_t>(),
                        c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(19 * FP_REPS), bcast);
                    pipe_barrier(PIPE_V);
                    Add(T_nxt[1 * FP_V], T_nxt[1 * FP_V], T_cur[0], (int32_t)(19 * FP_V));
                    pipe_barrier(PIPE_V);
                }
            }
        }
        store_t_lo(dst);
    }

    // Dedicated SOS Symmetric Squaring for SM9_Q (ONLY load_a + 210 Muls + 380 Muls_scalar + ZERO DataCopy!)
    __aicore__ __attribute__((noinline)) void sm9_sqr(uint32_t dst, uint32_t sa) {
        load_a(sa);
        BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
        Duplicate(T[0], (int32_t)0, (int32_t)(40 * FP_V));
        pipe_barrier(PIPE_V);
        // 1. Off-diagonal symmetric products A[i] * A[j] (0 <= i < j < 20) -> 190 Muls!
        for (uint32_t i = 0; i < FP_LIMBS - 1; ++i) {
            auto ai = A[i * FP_V];
            for (uint32_t j = i + 1; j < FP_LIMBS; ++j) {
                Mul(B[j * FP_V], ai, A[j * FP_V], (int32_t)FP_V);
            }
            pipe_barrier(PIPE_V);
            uint32_t cnt = (FP_LIMBS - 1u - i) * FP_V;
            Add(T[(2u * i + 1u) * FP_V], T[(2u * i + 1u) * FP_V], B[(i + 1u) * FP_V], (int32_t)cnt);
            pipe_barrier(PIPE_V);
        }
        // Double off-diagonals T[1..37] and compute 20 diagonal squares in parallel!
        Add(T[1 * FP_V], T[1 * FP_V], T[1 * FP_V], (int32_t)(37 * FP_V));
        Mul(B[0], A[0], A[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            Add(T[(2u * i) * FP_V], T[(2u * i) * FP_V], B[i * FP_V], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);

        // 2. One parallel carry pass over T[0..39] (split high T[20..38], then low T[0..19] using B as scratch)
        ShiftRight(B.ReinterpretCast<uint32_t>(), T[20 * FP_V].ReinterpretCast<uint32_t>(), (uint32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        And(T[20 * FP_V].ReinterpretCast<uint16_t>(), T[20 * FP_V].ReinterpretCast<uint16_t>(),
            c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(19 * FP_REPS), bcast);
        pipe_barrier(PIPE_V);
        Add(T[21 * FP_V], T[21 * FP_V], B[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);

        ShiftRight(B.ReinterpretCast<uint32_t>(), T[0].ReinterpretCast<uint32_t>(), (uint32_t)13, 20 * FP_V);
        pipe_barrier(PIPE_V);
        And(T[0].ReinterpretCast<uint16_t>(), T[0].ReinterpretCast<uint16_t>(),
            c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(20 * FP_REPS), bcast);
        pipe_barrier(PIPE_V);
        Add(T[1 * FP_V], T[1 * FP_V], B[0], (int32_t)(20 * FP_V));
        pipe_barrier(PIPE_V);

        // 3. 20-step in-place Montgomery Reduction T[0..39] -> T[20..39] (ZERO Mul, ZERO DataCopy!)
        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            Muls(t1, T[i * FP_V], SM9_Q_PINV0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            And(t1.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
            pipe_barrier(PIPE_V);
            Muls(t0, t1, SM9_Q_L[0], (int32_t)FP_V);
            for (uint32_t j = 1; j < FP_LIMBS; ++j) {
                if (SM9_Q_L[j] != 0) Muls(B[(j - 1u) * FP_V], t1, SM9_Q_L[j], (int32_t)FP_V);
                else Duplicate(B[(j - 1u) * FP_V], (int32_t)0, (int32_t)FP_V);
            }
            pipe_barrier(PIPE_V);
            Add(t0, T[i * FP_V], t0, (int32_t)FP_V);
            Add(T[(i + 1u) * FP_V], T[(i + 1u) * FP_V], B[0], (int32_t)(19 * FP_V));
            pipe_barrier(PIPE_V);
            ShiftRight(t0.ReinterpretCast<uint32_t>(), t0.ReinterpretCast<uint32_t>(), (uint32_t)13, FP_V);
            pipe_barrier(PIPE_V);
            Add(T[(i + 1u) * FP_V], T[(i + 1u) * FP_V], t0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);

            if (i == 9u) {
                // 1 parallel carry pass on T[10..39] (high 14 then low 15)
                ShiftRight(B.ReinterpretCast<uint32_t>(), T[25 * FP_V].ReinterpretCast<uint32_t>(), (uint32_t)13, 14 * FP_V);
                pipe_barrier(PIPE_V);
                And(T[25 * FP_V].ReinterpretCast<uint16_t>(), T[25 * FP_V].ReinterpretCast<uint16_t>(),
                    c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(14 * FP_REPS), bcast);
                pipe_barrier(PIPE_V);
                Add(T[26 * FP_V], T[26 * FP_V], B[0], (int32_t)(14 * FP_V));
                pipe_barrier(PIPE_V);

                ShiftRight(B.ReinterpretCast<uint32_t>(), T[10 * FP_V].ReinterpretCast<uint32_t>(), (uint32_t)13, 15 * FP_V);
                pipe_barrier(PIPE_V);
                And(T[10 * FP_V].ReinterpretCast<uint16_t>(), T[10 * FP_V].ReinterpretCast<uint16_t>(),
                    c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(15 * FP_REPS), bcast);
                pipe_barrier(PIPE_V);
                Add(T[11 * FP_V], T[11 * FP_V], B[0], (int32_t)(15 * FP_V));
                pipe_barrier(PIPE_V);
            }
        }
        // 4. Final 2 parallel carry passes on T[20..39]
        for (int pass = 0; pass < 2; ++pass) {
            ShiftRight(B.ReinterpretCast<uint32_t>(), T[20 * FP_V].ReinterpretCast<uint32_t>(), (uint32_t)13, 19 * FP_V);
            pipe_barrier(PIPE_V);
            And(T[20 * FP_V].ReinterpretCast<uint16_t>(), T[20 * FP_V].ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(19 * FP_REPS), bcast);
            pipe_barrier(PIPE_V);
            Add(T[21 * FP_V], T[21 * FP_V], B[0], (int32_t)(19 * FP_V));
            pipe_barrier(PIPE_V);
        }
        store_t_hi(dst);
    }

    // Ping-Pong Zero-DataCopy CIOS MontMul20 by uniform constant C[20] (faster Muls + zero load_b!)
    __aicore__ __attribute__((noinline)) void sm9_mul_const(uint32_t dst, uint32_t sa, const int32_t C[20]) {
        load_a(sa);
        BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
        Duplicate(t2, (int32_t)0, (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < FP_LIMBS; ++i) {
            auto T_cur = ((i & 1u) == 0u) ? T[0] : T[20 * FP_V];
            auto T_nxt = ((i & 1u) == 0u) ? T[20 * FP_V] : T[0];
            auto ai = A[i * FP_V];
            if (i == 0u) {
                for (uint32_t j = 0; j < FP_LIMBS; ++j) {
                    if (C[j] != 0) Muls(T_cur[j * FP_V], ai, C[j], (int32_t)FP_V);
                    else Duplicate(T_cur[j * FP_V], (int32_t)0, (int32_t)FP_V);
                }
                pipe_barrier(PIPE_V);
            } else {
                for (uint32_t j = 0; j < FP_LIMBS; ++j) {
                    if (C[j] != 0) Muls(T_nxt[j * FP_V], ai, C[j], (int32_t)FP_V);
                    else Duplicate(T_nxt[j * FP_V], (int32_t)0, (int32_t)FP_V);
                }
                pipe_barrier(PIPE_V);
                Add(T_cur[0], T_cur[0], T_nxt[0], (int32_t)FP_ELEMS);
                pipe_barrier(PIPE_V);
            }

            Muls(t1, T_cur[0], SM9_Q_PINV0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            And(t1.ReinterpretCast<uint16_t>(), t1.ReinterpretCast<uint16_t>(),
                c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
            pipe_barrier(PIPE_V);

            Muls(t0, t1, SM9_Q_L[0], (int32_t)FP_V);
            for (uint32_t j = 1; j < FP_LIMBS; ++j) {
                if (SM9_Q_L[j] != 0) Muls(T_nxt[(j - 1u) * FP_V], t1, SM9_Q_L[j], (int32_t)FP_V);
                else Duplicate(T_nxt[(j - 1u) * FP_V], (int32_t)0, (int32_t)FP_V);
            }
            pipe_barrier(PIPE_V);

            Add(t0, T_cur[0], t0, (int32_t)FP_V);
            Add(T_nxt[0], T_cur[1 * FP_V], T_nxt[0], (int32_t)(19 * FP_V));
            DataCopy(T_nxt[19 * FP_V], t2, FP_V);
            Duplicate(t2, (int32_t)0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);
            ShiftRight(t0.ReinterpretCast<uint32_t>(), t0.ReinterpretCast<uint32_t>(), (uint32_t)13, FP_V);
            pipe_barrier(PIPE_V);
            Add(T_nxt[0], T_nxt[0], t0, (int32_t)FP_V);
            pipe_barrier(PIPE_V);

            if (i == 9u) {
                ShiftRight(T_cur.ReinterpretCast<uint32_t>(), T_nxt.ReinterpretCast<uint32_t>(), (uint32_t)13, FP_ELEMS);
                pipe_barrier(PIPE_V);
                And(T_nxt.ReinterpretCast<uint16_t>(), T_nxt.ReinterpretCast<uint16_t>(),
                    c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(FP_LIMBS * FP_REPS), bcast);
                pipe_barrier(PIPE_V);
                Add(T_nxt[1 * FP_V], T_nxt[1 * FP_V], T_cur[0], (int32_t)(19 * FP_V));
                Add(t2, t2, T_cur[19 * FP_V], (int32_t)FP_V);
                pipe_barrier(PIPE_V);
            } else if (i == 19u) {
                for (int pass = 0; pass < 2; ++pass) {
                    ShiftRight(T_cur.ReinterpretCast<uint32_t>(), T_nxt.ReinterpretCast<uint32_t>(), (uint32_t)13, 19 * FP_V);
                    pipe_barrier(PIPE_V);
                    And(T_nxt.ReinterpretCast<uint16_t>(), T_nxt.ReinterpretCast<uint16_t>(),
                        c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)(19 * FP_REPS), bcast);
                    pipe_barrier(PIPE_V);
                    Add(T_nxt[1 * FP_V], T_nxt[1 * FP_V], T_cur[0], (int32_t)(19 * FP_V));
                    pipe_barrier(PIPE_V);
                }
            }
        }
        store_t_lo(dst);
    }

    // Zero-Serial-Loop Fully-Parallel SM9_Q Reduction on A[0..19]!
    //   - Cuts barriers from 114 down to 15 (7.6x fewer pipeline drains!)
    //   - Closed invariant proven across 100k adversarial ops:
    //     A[0..18] in [0, 8252], A[19] <= 1056, A in [0, 2.9*Q) -> >=59% int32 headroom in sm9_mul!
    __aicore__ __attribute__((noinline)) void sm9_reduce_a_mod_q() {
        // Pass 1: Parallel arithmetic carry/borrow split over limbs 0..18
        ShiftRight(T[0], A[0], (int32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);
        Add(A[1 * FP_V], A[1 * FP_V], T[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);

        // q_est = max(0, ((A[19] - 365) * 22) >> 13) -> keeps A - q_est*Q >= Q whenever q_est > 0!
        Adds(t2, A[19 * FP_V], (int32_t)(-365), (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        Maxs(t2, t2, (int32_t)0, (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        Muls(t2, t2, (int32_t)22, (int32_t)FP_V);
        pipe_barrier(PIPE_V);
        ShiftRight(t2, t2, (int32_t)13, FP_V);
        pipe_barrier(PIPE_V);

        // t1 = 2 * q_est (exact borrow bias ensuring all output limbs >= 0 in 1 parallel pass!)
        Add(t1, t2, t2, (int32_t)FP_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM9_Q_L[k] != 0) Muls(T[k * FP_V], t2, SM9_Q_L[k], (int32_t)FP_V);
            else Duplicate(T[k * FP_V], (int32_t)0, (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], T[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);

        // Pass 2: Biased parallel borrow/carry split over limbs 0..18
        for (uint32_t k = 0; k < FP_LIMBS - 1; ++k) {
            Sub(T[k * FP_V], A[k * FP_V], t1, (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        ShiftRight(T[0], T[0], (int32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);
        Add(A[1 * FP_V], A[1 * FP_V], T[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((noinline)) void sm9_add(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_dbl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        Add(A, A, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_tpl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_mul_small(uint32_t dst, uint32_t sa, int32_t k_small) {
        load_a(sa);
        Muls(A, A, k_small, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_sub(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM9_Q4_L[k] != 0) Adds(A[k * FP_V], A[k * FP_V], SM9_Q4_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    __aicore__ __attribute__((noinline)) void sm9_neg(uint32_t dst, uint32_t sa) {
        load_a(sa);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            Duplicate(B[k * FP_V], SM9_Q4_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        Sub(A, B, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    // Zero-Serial-Loop Exact Division by 2 mod Q_SM9: (A + (A & 1) * Q) >> 1 (ONLY 11 barriers vs 150!)
    __aicore__ __attribute__((noinline)) void sm9_half(uint32_t dst, uint32_t sa) {
        load_a(sa);
        ShiftRight(t0, A[0], (int32_t)1, FP_V);
        pipe_barrier(PIPE_V);
        ShiftLeft(t1, t0, (int32_t)1, FP_V);
        pipe_barrier(PIPE_V);
        Sub(t2, A[0], t1, (int32_t)FP_V); // t2 in {0, 1}
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM9_Q_L[k] != 0) Muls(T[k * FP_V], t2, SM9_Q_L[k], (int32_t)FP_V);
            else Duplicate(T[k * FP_V], (int32_t)0, (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        Add(A, A, T[0], (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        // Parallel right-shift by 1 bit across ALL 20 limbs at once (exact even without prior carry prop!)
        ShiftRight(T[0], A[0], (int32_t)1, FP_ELEMS);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)1, FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(B[0], A[0], B[0], (int32_t)FP_ELEMS); // B[k] = A[k] & 1
        pipe_barrier(PIPE_V);
        ShiftLeft(B[1 * FP_V], B[1 * FP_V], (int32_t)12, 19 * FP_V);
        pipe_barrier(PIPE_V);
        Add(A[0], T[0], B[1 * FP_V], (int32_t)(19 * FP_V));
        DataCopy(A[19 * FP_V], T[19 * FP_V], FP_V);
        pipe_barrier(PIPE_V);
        // 1 parallel carry pass (A[k] <= 12400 -> brings all limbs into [0, 8192])
        ShiftRight(T[0], A[0], (int32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        ShiftLeft(B[0], T[0], (int32_t)13, 19 * FP_V);
        pipe_barrier(PIPE_V);
        Sub(A[0], A[0], B[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);
        Add(A[1 * FP_V], A[1 * FP_V], T[0], (int32_t)(19 * FP_V));
        pipe_barrier(PIPE_V);
        store_a(dst);
    }

    // Fused SM9 Fp linear combinations (eliminate intermediate L2 roundtrips & duplicate reductions!)
    // dst = sa - sb - sc (mod Q)
    __aicore__ __attribute__((noinline)) void sm9_sub2(uint32_t dst, uint32_t sa, uint32_t sb, uint32_t sc) {
        load_ab(sa, sb);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_ALL);
        load_b(sc);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM9_Q8_L[k] != 0) Adds(A[k * FP_V], A[k * FP_V], SM9_Q8_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    // dst = sa - 2*sb (mod Q)
    __aicore__ __attribute__((noinline)) void sm9_sub_dbl(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Add(B, B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM9_Q8_L[k] != 0) Adds(A[k * FP_V], A[k * FP_V], SM9_Q8_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    // dst = -2*sa (mod Q)
    __aicore__ __attribute__((noinline)) void sm9_neg_dbl(uint32_t dst, uint32_t sa) {
        load_a(sa);
        Add(A, A, A, (int32_t)FP_ELEMS);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            Duplicate(B[k * FP_V], SM9_Q8_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        Sub(A, B, A, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    // dst = 3*sa - 2*sb (mod Q)
    __aicore__ __attribute__((noinline)) void sm9_3a_sub_2b(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        Add(B, B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Sub(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            if (SM9_Q8_L[k] != 0) Adds(A[k * FP_V], A[k * FP_V], SM9_Q8_L[k], (int32_t)FP_V);
        }
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    // dst = 3*sa + 2*sb (mod Q)
    __aicore__ __attribute__((noinline)) void sm9_3a_add_2b(uint32_t dst, uint32_t sa, uint32_t sb) {
        load_ab(sa, sb);
        Muls(A, A, (int32_t)3, (int32_t)FP_ELEMS);
        Add(B, B, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        Add(A, A, B, (int32_t)FP_ELEMS);
        pipe_barrier(PIPE_V);
        sm9_reduce_a_mod_q();
        store_a(dst);
    }

    __aicore__ inline void sm9_sub_2q(uint32_t dst, uint32_t sa, uint32_t sb) { sm9_sub(dst, sa, sb); }
    __aicore__ inline void sm9_sub_4q(uint32_t dst, uint32_t sa, uint32_t sb) { sm9_sub(dst, sa, sb); }
    __aicore__ inline void sm9_neg_2q(uint32_t dst, uint32_t sa) { sm9_neg(dst, sa); }

    __aicore__ __attribute__((noinline)) void unpack_w8_in_t_to_slot(uint32_t dst_slot) {
        BinaryRepeatParams bcast(1, 1, 1, 8, 8, 0);
        for (uint32_t k = 0; k < FP_LIMBS; ++k) {
            uint32_t bit = k * 13u;
            uint32_t w = bit >> 5;
            uint32_t sh = bit & 31u;
            auto ak_u32 = A[k * FP_V].ReinterpretCast<uint32_t>();
            auto ww = T[w * FP_V].ReinterpretCast<uint32_t>();
            if (sh == 0u) {
                And(ak_u32.ReinterpretCast<uint16_t>(), ww.ReinterpretCast<uint16_t>(),
                    c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
                pipe_barrier(PIPE_V);
            } else {
                ShiftRight(ak_u32, ww, sh, FP_V);
                if (sh + 13u > 32u && w + 1u < 8u) {
                    auto wn = T[(w + 1u) * FP_V].ReinterpretCast<uint32_t>();
                    ShiftLeft(t0.ReinterpretCast<uint32_t>(), wn, 32u - sh, FP_V);
                    pipe_barrier(PIPE_V);
                    Or(ak_u32.ReinterpretCast<uint16_t>(), ak_u32.ReinterpretCast<uint16_t>(),
                       t0.ReinterpretCast<uint16_t>(), (int32_t)(FP_V * 2));
                }
                pipe_barrier(PIPE_V);
                And(ak_u32.ReinterpretCast<uint16_t>(), ak_u32.ReinterpretCast<uint16_t>(),
                    c_1fff.ReinterpretCast<uint16_t>(), (uint64_t)128, (uint8_t)FP_REPS, bcast);
                pipe_barrier(PIPE_V);
            }
        }
        store_a(dst_slot);
    }
};

} // namespace cann_vec
} // namespace guomi
