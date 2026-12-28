#pragma once

#include "guomi_gpu/sm9.h"
#include <cstdint>

namespace guomi {
namespace sm9 {

struct KaraComp { Fp2 g1, g2, g4, g5; };

static constexpr int G1_FIX_W = 15;
static constexpr int G1_FIX_HALF = 1 << (G1_FIX_W - 1);
static constexpr int G1_FIX_WINDOWS = 17;
static constexpr int G1_TBL_ENTRIES = G1_FIX_WINDOWS * G1_FIX_HALF + 2;

static constexpr int G2_FIX_W = 13;
static constexpr int G2_FIX_HALF = 1 << (G2_FIX_W - 1);
static constexpr int G2_FIX_WINDOWS = (256 + G2_FIX_W - 1) / G2_FIX_W;
static constexpr int G2_TBL_ENTRIES = G2_FIX_WINDOWS * G2_FIX_HALF + 1;

static constexpr int GT_FIX_W = 11;
static constexpr int GT_FIX_HALF = 1 << (GT_FIX_W - 1);
static constexpr int GT_FIX_WINDOWS = (256 + GT_FIX_W - 1) / GT_FIX_W;

static constexpr uint64_t GT22_W0    = 1ULL << 21;
static constexpr uint64_t GT22_W1    = 1ULL << 21;
static constexpr uint64_t GT22_W2    = 1ULL << 21;
static constexpr uint64_t GT22_OFF1  = GT22_W0;
static constexpr uint64_t GT22_OFF2  = GT22_W0 + GT22_W1;
static constexpr uint64_t GT22_TOTAL = GT22_W0 + GT22_W1 + GT22_W2;

static constexpr uint64_t GT25_W0    = 1ULL << 24;
static constexpr uint64_t GT25_W1    = 1ULL << 23;
static constexpr uint64_t GT25_W2    = 1ULL << 16;
static constexpr uint64_t GT25_OFF1  = GT25_W0;
static constexpr uint64_t GT25_OFF2  = GT25_W0 + GT25_W1;
static constexpr uint64_t GT25_TOTAL = GT25_W0 + GT25_W1 + GT25_W2;

static constexpr uint64_t G1_22_H     = 1ULL << 21;
static constexpr uint64_t G1_22_T     = 270336ULL;
static constexpr uint64_t G1_22_OT    = 5ULL * G1_22_H;
static constexpr uint64_t G1_22_TOTAL = G1_22_OT + G1_22_T;

static constexpr uint64_t G2_22_H     = 1ULL << 21;
static constexpr uint64_t G2_22_T     = 1ULL << 21;
static constexpr uint64_t G2_22_O1    = G2_22_H;
static constexpr uint64_t G2_22_O2    = 2ULL * G2_22_H;
static constexpr uint64_t G2_22_TOTAL = G2_22_O2 + G2_22_T;

static constexpr uint64_t G2_26J_H     = 1ULL << 25;
static constexpr uint64_t G2_26J_MAXA  = 3841ULL;
static constexpr uint64_t G2_26J_COLS  = 2ULL * G2_26J_MAXA + 1ULL;
static constexpr uint64_t G2_26J_ROWS  = G2_26J_MAXA + 1ULL;
static constexpr uint64_t G2_26J_T2N   = G2_26J_ROWS * G2_26J_COLS;
static constexpr uint64_t G2_26J_O1    = G2_26J_H;
static constexpr uint64_t G2_26J_O2    = 2ULL * G2_26J_H;
static constexpr uint64_t G2_26J_TOTAL = 2ULL * G2_26J_H + G2_26J_T2N;

static constexpr uint64_t GT26J_H      = 1ULL << 25;
static constexpr uint64_t GT26J_MAXA   = 2306ULL;
static constexpr uint64_t GT26J_COLS   = 2ULL * GT26J_MAXA + 1ULL;
static constexpr uint64_t GT26J_ROWS   = GT26J_MAXA + 1ULL;
static constexpr uint64_t GT26J_T2N    = GT26J_ROWS * GT26J_COLS;
static constexpr uint64_t GT26J_O1     = GT26J_H;
static constexpr uint64_t GT26J_O2     = 2ULL * GT26J_H;
static constexpr uint64_t GT26J_TOTAL  = 2ULL * GT26J_H + GT26J_T2N;

static constexpr int G1W_H16   = 32768;
static constexpr int G1W_H17   = 73728;
static constexpr int G1W_OFF7  = 7 * G1W_H16;
static constexpr int G1W_TOTAL = G1W_OFF7 + G1W_H17;

static constexpr int G2W_H16   = 32768;
static constexpr int G2W_H17   = 114688;
static constexpr int G2W_OFF3  = 3 * G2W_H16;
static constexpr int G2W_TOTAL = G2W_OFF3 + G2W_H17;

static constexpr uint64_t G1_26_H     = 1ULL << 25;
static constexpr uint64_t G1_26_T     = 7094272ULL;
static constexpr uint64_t G1_26_OT    = 4ULL * G1_26_H;
static constexpr uint64_t G1_26_TOTAL = G1_26_OT + G1_26_T;

} // namespace sm9
} // namespace guomi
