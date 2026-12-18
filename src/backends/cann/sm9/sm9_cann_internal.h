#pragma once
#include "guomi_gpu/sm9.h"
#include "backends/cann/common/u256_scalar.h"
#include "acl/acl.h"
#include <cstdint>
#include <cstddef>

namespace guomi {
namespace sm9 {

// ============================================================================
// Non-overaligned SM9 internal types (identical memory layout to guomi::sm9::*)
// CRITICAL for Ascend dav-c220: NEVER declare local variables of alignas(32)
// structs on AIV stack (triggers bisheng dynamic stack realignment bug!).
// ============================================================================
struct Fp2s   { cann_math::U256s c0, c1; };
struct Fp6s   { Fp2s c0, c1, c2; };
struct Fp12s  { Fp6s c0, c1; };
struct G1Affs { cann_math::U256s x, y; };
struct G2Affs { Fp2s x, y; };

static_assert(sizeof(Fp2s)   == sizeof(Fp2),      "Fp2s size mismatch");
static_assert(sizeof(Fp6s)   == sizeof(Fp6),      "Fp6s size mismatch");
static_assert(sizeof(Fp12s)  == sizeof(Fp12),     "Fp12s size mismatch");
static_assert(sizeof(G1Affs) == sizeof(G1Affine), "G1Affs size mismatch");
static_assert(sizeof(G2Affs) == sizeof(G2Affine), "G2Affs size mismatch");

// ============================================================================
// Ascend 910B2 SM9 L2-Resident Precomp Table Geometries & Constants
//   - All external G1Affine/G2Affine/Fp12 buffers hold CANONICAL normal-form
//     [0, Q_SM9) coordinates (matching GM/T 0044-2016 wire values cleanly).
//   - Internal L2 fixed-base precomp tables hold Mont R=2^260 directly so the
//     V=512 Fp256Engine inner loops perform ZERO Montgomery domain conversion!
// ============================================================================
static constexpr uint32_t SM9_G1_WIN         = 16u;
static constexpr uint32_t SM9_G1_WIN_ENTRIES = 32768u;
static constexpr uint32_t SM9_G1_TBL_ENTRIES = SM9_G1_WIN * SM9_G1_WIN_ENTRIES; // 524,288
static constexpr size_t   SM9_G1_TBL_BYTES   = (size_t)SM9_G1_TBL_ENTRIES * sizeof(G1Affs); // 32.00 MiB

static constexpr uint32_t SM9_GLS_W0_LEN      = 32768u;
static constexpr uint32_t SM9_GLS_W3_LEN      = 37000u;
static constexpr uint32_t SM9_GLS_TBL_ENTRIES = 3u * SM9_GLS_W0_LEN + SM9_GLS_W3_LEN; // 135,304
static constexpr size_t   SM9_G2_TBL_BYTES    = (size_t)SM9_GLS_TBL_ENTRIES * sizeof(G2Affs); // 16.52 MiB
static constexpr size_t   SM9_GT_TBL_BYTES    = (size_t)SM9_GLS_TBL_ENTRIES * sizeof(Fp12s);  // 49.55 MiB

// Compact Transient L2 Tables for Production APIs (Mont-2^256, 128 KiB MPK cache slabs)
static constexpr uint32_t SM9_API_GT_TBL_LEN = 208u; // 13 x 16 Fp12s = 79,872 B
static constexpr uint32_t SM9_API_P2_TBL_LEN = 208u; // 13 x 16 G2Affs = 26,624 B
static constexpr uint32_t SM9_API_P1_TBL_LEN = 513u; // 64 x 8 + 1 G1Affs = 32,832 B
static constexpr size_t   SM9_IBS_CACHE_SLAB_BYTES = 131072u; // 128 KiB
static constexpr size_t   SM9_IBE_CACHE_SLAB_BYTES = 131072u; // 128 KiB

// Slab byte offsets inside 128 KiB IBS / IBE cache slabs
static constexpr size_t SM9_IBS_OFF_PPUBS  = 0u;     // 128 B (G2Affs M256)
static constexpr size_t SM9_IBS_OFF_G      = 256u;   // 384 B (Fp12s M256)
static constexpr size_t SM9_IBS_OFF_GTTBL  = 768u;   // 79,872 B (208 Fp12s M256)
static constexpr size_t SM9_IBS_OFF_P2TBL  = 80896u; // 26,624 B (208 G2Affs M256) -> ends 107,520 < 131,072

static constexpr size_t SM9_IBE_OFF_PPUBE  = 0u;     // 64 B (G1Affs M256)
static constexpr size_t SM9_IBE_OFF_G      = 256u;   // 384 B (Fp12s M256)
static constexpr size_t SM9_IBE_OFF_GTTBL  = 768u;   // 79,872 B (208 Fp12s M256)
static constexpr size_t SM9_IBE_OFF_P1TBL  = 80896u; // 32,832 B (513 G1Affs M256) -> ends 113,728 < 131,072

// Per-core L2 vector register file sizing (40 KB per FpVec slot = 20 * 512 int32)
static constexpr uint32_t SM9_CANN_FP_ELEMS   = 20u * 512u;
static constexpr uint32_t SM9_L2_SLOTS_G1_FIX = 20u;  // 16 FpVec + 160 KB scratch
static constexpr uint32_t SM9_L2_SLOTS_G1_UNK = 70u;  // 48 FpVec + 880 KB scratch
static constexpr uint32_t SM9_L2_SLOTS_G2_FIX = 34u;  // 32 FpVec +  80 KB scratch (fits 100% in L2!)
static constexpr uint32_t SM9_L2_SLOTS_G2_UNK = 98u;  // 70 FpVec + 1.12 MB scratch (183.8 MiB < 192 MiB L2!)
static constexpr uint32_t SM9_L2_SLOTS_PAIR   = 96u;  // 96 FpVec (180.0 MiB < 192 MiB L2 — ZERO L2 spill!)
static constexpr uint32_t SM9_L2_SLOTS_GT_FIX = 74u;  // 72 FpVec + 80 KB scratch (138.8 + 49.6 = 188.3 MiB < 192 MiB L2!)
static constexpr uint32_t SM9_L2_SLOTS_GT_UNK = 152u; // 72 FpVec + 3.20 MB scratch (16*512 Fp12s)

// ============================================================================
// Verified SM9_P256 Constants (Normal [0, Q), Mont-2^256, and Mont-2^260 L13)
// ============================================================================
static constexpr uint32_t SM9_P1_X_NORM[8] = {
    0x7C66DDDDu, 0xE8C4E481u, 0x09DC3280u, 0xE1E40869u,
    0x487D01D6u, 0xF5ED0704u, 0x62BF718Fu, 0x93DE051Du
};
static constexpr uint32_t SM9_P1_Y_NORM[8] = {
    0x0A3EA616u, 0x0C464CD7u, 0xFA602435u, 0x1C1C00CBu,
    0x5C395BBCu, 0x63106512u, 0x4F21E607u, 0x21FE8DDAu
};
static constexpr uint32_t SM9_P2_X0_NORM[8] = {
    0xAF82D65Bu, 0xF9B7213Bu, 0xD19C17ABu, 0xEE265948u,
    0xD34EC120u, 0xD2AAB97Fu, 0x92130B08u, 0x37227552u
};
static constexpr uint32_t SM9_P2_X1_NORM[8] = {
    0xD8806141u, 0x54806C11u, 0x0F5E93C4u, 0xF1DD2C19u,
    0xB441A01Fu, 0x597B6027u, 0x78640C98u, 0x85AEF3D0u
};
static constexpr uint32_t SM9_P2_Y0_NORM[8] = {
    0xC999A7C7u, 0x6215BBA5u, 0xA71A0811u, 0x47EFBA98u,
    0x3D278FF2u, 0x5F317015u, 0x19BE3DA6u, 0xA7CF28D5u
};
static constexpr uint32_t SM9_P2_Y1_NORM[8] = {
    0x84EBEB96u, 0x856DC76Bu, 0xA347C8BDu, 0x0736A96Fu,
    0x2CBEE6EDu, 0x66BA0D26u, 0x2E845C12u, 0x17509B09u
};

// Mont-2^256 Generators & Frobenius Constants (for scalar Mont-2^256 arithmetic)
static constexpr uint32_t SM9_P1_X_M256[8] = {
    0x9860501Bu, 0x22E935E2u, 0x0073282Cu, 0xA946FD5Eu,
    0x17A649BEu, 0xEFD0CEC8u, 0x869140B5u, 0x5129787Cu
};
static constexpr uint32_t SM9_P1_Y_M256[8] = {
    0xEB87F7C7u, 0xEE779649u, 0xEC30A576u, 0x15563CBDu,
    0x2824EFBFu, 0x32635391u, 0x63C39828u, 0x72157177u
};
static constexpr uint32_t SM9_P2_X0_M256[8] = {
    0x8CE2DA8Fu, 0x260226A6u, 0xDBF6C06Bu, 0x7EE5645Eu,
    0xB1495444u, 0xF8F57C82u, 0xBC47C4D1u, 0x61FCF018u
};
static constexpr uint32_t SM9_P2_X1_M256[8] = {
    0x2750A8A6u, 0xDB6DB482u, 0x5121F134u, 0x84C6135Au,
    0x88791D41u, 0x1874032Fu, 0xB85F3A37u, 0x905112F2u
};
static constexpr uint32_t SM9_P2_Y0_M256[8] = {
    0x9171C24Au, 0xC03F138Fu, 0xA15A3CA7u, 0x92FBAB45u,
    0x2FF77CDBu, 0x2445561Eu, 0xC0F62ECEu, 0x108495E0u
};
static constexpr uint32_t SM9_P2_Y1_M256[8] = {
    0x4C89BFBBu, 0xF7B82DACu, 0xA49DC12Fu, 0x3706F3F6u,
    0xD3EEF769u, 0x1E29DE93u, 0xC76A5D53u, 0x81E448C3u
};

static constexpr uint32_t SM9_FROB_W1_M256[8] = {
    0x4575299Fu, 0x1A98DFBDu, 0x245C54FDu, 0x9EC8547Bu,
    0x13DF846Cu, 0xF51F5EACu, 0xD5A16393u, 0x9EF74015u
};
static constexpr uint32_t SM9_FROB_V1_M256[8] = {
    0xCE4736CAu, 0xB626197Du, 0x57ED0186u, 0x08296B35u,
    0xFD91512Au, 0x9C705DB2u, 0x8601C992u, 0x1C753E74u
};
static constexpr uint32_t SM9_FROB_W3_M256[8] = {
    0x3EE72529u, 0x39B4EF0Fu, 0x08582782u, 0xDB043BF5u,
    0x54AC91E3u, 0xB8554AB0u, 0x5498CAB5u, 0x9848EEC2u
};
static constexpr uint32_t SM9_FROB_V2_M256[8] = {
    0x94E9C1C4u, 0x81054FCDu, 0x8CE2DF3Eu, 0x4C0E91CBu,
    0xE8AEDFB4u, 0x4877B452u, 0x8B491776u, 0x88F53E74u
};
static constexpr uint32_t SM9_FROB_W5_M256[8] = {
    0xDCC34107u, 0x048BAA79u, 0xFE76C161u, 0x5E2E7AC4u,
    0x365BD4BCu, 0x99399754u, 0x819B0E13u, 0xAF91AEACu
};
static constexpr uint32_t SM9_INV_FROB_V1_M256[8] = {
    0x4E6783B9u, 0x646A4B5Au, 0x8D980F9Du, 0xD5E4017Fu,
    0x0CDFE790u, 0x8D8BF6FDu, 0x775A8F7Bu, 0x2D4AC18Bu
};
static constexpr uint32_t SM9_INV_FROB_W3_M256[8] = {
    0xA46A2054u, 0xABBAAC18u, 0x1222C759u, 0x46EE5756u,
    0xA0E23561u, 0x1DAE609Fu, 0xAE0ADC3Cu, 0x1DF7113Du
};
static constexpr uint32_t SM9_INV_FROB_V1_SQ_M256[8] = {
    0x150A0EB3u, 0x2F4981AAu, 0xC28DED55u, 0x19C92815u,
    0xF7FD761Bu, 0x39934D9Cu, 0x7CA1DD5Fu, 0x99CAC18Bu
};
static constexpr uint32_t SM9_FIVE_M256[8] = {
    0xC8C71995u, 0xB9F2C1E8u, 0x46A377FCu, 0x125DF8F2u,
    0x49188D1Cu, 0x25E650D0u, 0xED866F63u, 0x043FFFFFu
};
static constexpr uint32_t SM9_NHALF_U32[8] = {
    0x6B4F6792u, 0x72B770CEu, 0x8C7545F7u, 0x24F949A5u,
    0xFAC763A2u, 0xEB01D5A7u, 0x0151D378u, 0x5B200000u
};
// 2^264 mod Q_SM9 and 2^264 mod N_SM9 (for zero-conversion scalar Mont-2^260 batch inversion!)
static constexpr uint32_t SM9_C264_U32[8] = {
    0x39078DB5u, 0x407D6B10u, 0xDD9B09A1u, 0x64D371ADu,
    0xA4C68E0Du, 0xE0DAC2DEu, 0x4C80E2DCu, 0x6C3FFFFCu
};
static constexpr uint32_t SM9_N_C264_U32[8] = {
    0x074B831Du, 0x41819D0Fu, 0x0F15C3FCu, 0x4CD371B0u,
    0xA4C68F3Cu, 0xE0DAC2DEu, 0x4C80E2DCu, 0x6C3FFFFCu
};
// 2^260 mod Q_SM9 (normal u256 -> *2^260 via scalar mont_mul_s with 2^516? Or 2^260 in Mont-2^256!)
// Note: mont_mul_s(a_normal, 2^516 mod Q) = a * 2^260 mod Q!
// Let's also keep 2^260 in Mont-2^256 = R260_M256 = 2^516 mod Q, and 2^252 mod Q for Mont-2^260 -> Normal?
// Actually Mont-2^260 -> Normal via vector sm9_mul_const(x, ONE_L) or scalar mont_mul_s(x_m260, 2^252? No: x*2^260 * C * 2^-256 = x => C = 2^-4 mod Q!)
// And Normal -> Mont-2^260 via vector sm9_mul_const(x, SM9_R260_SQ_L)!

// Mont-2^260 Radix-2^13 Constants (for Fp256Engine::sm9_mul_const / set_const)
static constexpr int32_t SM9_ONE_L[20]          = {1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static constexpr int32_t SM9_R260_L[20]         = {1858,6176,1181,4437,1158,7309,1469,4471,1879,6313,6147,2933,4622,6051,7790,5350,1519,8190,8191,172};
static constexpr int32_t SM9_R260_SQ_L[20]      = {3395,513,1240,6491,2516,3241,1178,5004,6393,6859,6334,3675,6289,849,5259,2895,2722,4786,5481,194};
static constexpr int32_t SM9_FROB_W1_L[20]      = {4759,400,4979,1589,4142,5971,5660,7229,5068,6553,2577,2928,6940,795,7631,6110,6086,2793,3328,348};
static constexpr int32_t SM9_FROB_V1_L[20]      = {422,3719,839,1219,6520,7513,1896,6121,4492,4597,261,7151,2302,8002,6251,2408,6869,6722,5369,181};
static constexpr int32_t SM9_FROB_W3_L[20]      = {2871,6798,7000,2079,3914,2940,5393,4101,4676,6071,8174,1297,8029,4731,3740,1570,1853,297,5051,134};
static constexpr int32_t SM9_FROB_V2_L[20]      = {6756,5734,7849,4973,5361,204,427,1650,2613,6476,2305,4217,5872,1950,6653,5249,5349,6724,5369,8};
static constexpr int32_t SM9_FROB_W5_L[20]      = {7709,4999,4574,288,7539,2966,2272,7467,4362,1837,1966,1215,6464,4405,6181,801,4634,5695,5818,150};
static constexpr int32_t SM9_INV_FROB_V1_L[20]  = {2841,1059,2895,3016,2405,5793,2112,753,2142,4035,2255,6820,7694,6710,3418,92,3518,1467,6918,355};
static constexpr int32_t SM9_INV_FROB_W3_L[20]  = {6726,8187,3743,5910,3852,3057,5338,6493,78,4440,4578,1547,5538,3929,6331,3771,7014,7894,7236,229};
static constexpr int32_t SM9_INV_FROB_V1SQ_L[20]= {983,3075,1713,6771,1246,6676,642,4474,262,5914,4299,3886,3072,659,3820,2933,1998,1469,6918,182};

// ============================================================================
// Core V=512 Vectorized Kernel Launchers (sm9_cann_core_kernels.asc.cpp)
//   All external G1/G2/Fp12 buffers are CANONICAL normal-form [0, Q_SM9)!
//   Fixed tables store Mont R=2^260 directly for zero-conversion vector loops!
// ============================================================================
void launch_sm9_build_g1_w16_table(void* d_tbl_g1, const void* d_base_or_null, aclrtStream stream);
void launch_sm9_build_g2_gls_table(void* d_tbl_g2, const void* d_base_or_null, aclrtStream stream);
void launch_sm9_build_gt_gls_table(void* d_tbl_gt, const void* d_g_fp12_norm, aclrtStream stream);

void launch_sm9_g1_fixed_pmul(void* d_out_g1, const void* d_k, const void* d_tbl_g1,
                              void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_g1_unknown_pmul(void* d_out_g1, const void* d_P, const void* d_k,
                                void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_g2_fixed_pmul(void* d_out_g2, const void* d_k, const void* d_tbl_g2,
                              void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_g2_unknown_pmul(void* d_out_g2, const void* d_Q, const void* d_k,
                                void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_pairing_batch(void* d_out_fp12, const void* d_P, const void* d_Q,
                              void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_gt_fixed_exp(void* d_out_fp12, const void* d_k, const void* d_tbl_gt,
                             void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_gt_unknown_exp(void* d_out_fp12, const void* d_g, const void* d_k,
                               void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);

// ============================================================================
// Scheme, Compliance Ref & Public Wire-Format API Launchers
// (implemented in sm9_cann_scheme_kernels.asc.cpp)
// ============================================================================
void launch_sm9_fill_scalars(void* d_out, uint32_t n, uint64_t seed, uint32_t num_cores, aclrtStream stream);
void launch_sm9_fill_ids(void* d_ids32, uint32_t n, uint32_t party_b, uint32_t num_cores, aclrtStream stream);
void launch_sm9_h1_32_batch(void* d_out_u256, const void* d_ids32, uint8_t hid,
                            uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_keygen_scalars(void* d_t2_out, const void* d_ids32, uint8_t hid,
                               const void* d_master_k, void* d_l2_ws,
                               uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_h1_plus_k_batch(void* d_out_u256, const void* d_ids32, uint8_t hid,
                                const void* d_master_k, uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_g1_add_const(void* d_pts_inout, const void* d_const_pt, void* d_l2_ws,
                             uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_g2_add_const(void* d_pts_inout, const void* d_const_pt, void* d_l2_ws,
                             uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_h2_32_and_s_scalar(void* d_h_out, void* d_l_out,
                                   const void* d_msgs32, const void* d_w_fp12, const void* d_r_u256,
                                   uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ibs_verify_finish(void* d_ok_u8, const void* d_u_fp12, const void* d_t_fp12,
                                  const void* d_msgs32, const void* d_h_u256, void* d_l2_ws,
                                  uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ibe_kdf_32(void* d_key32_out, const void* d_C_g1, const void* d_w_fp12,
                           const void* d_ids32, uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ka_kdf_32(void* d_sk32_out,
                          const void* d_idA32, const void* d_idB32,
                          const void* d_RA, const void* d_RB,
                          const void* d_g1, const void* d_g2, const void* d_g3,
                          uint32_t n, uint32_t num_cores, aclrtStream stream);

void launch_sm9_ref_checks(void* d_flags_i32, void* d_e1_384, void* d_g_384, void* d_g_fp12_norm, aclrtStream stream);
void launch_sm9_ref_g1_pmul(void* d_out, const void* d_in_or_null, const void* d_k, uint32_t n, aclrtStream stream);
void launch_sm9_ref_g2_pmul(void* d_out, const void* d_in_or_null, const void* d_k, uint32_t n, aclrtStream stream);
void launch_sm9_ref_gt_exp(void* d_out, const void* d_in_g, const void* d_k, uint32_t n, aclrtStream stream);
void launch_sm9_ref_pairing(void* d_out, const void* d_P, const void* d_Q, uint32_t n, aclrtStream stream);

// Production Wire-Format API Launchers (GB/T 38635.2)
void launch_sm9_h1_api_cann(const void* d_ids, const void* d_ioff, const void* d_ilen,
                            uint8_t hid, void* d_h1_32, uint64_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ibs_mpk_api_cann(const void* d_ks32, void* d_ppubs129, void* d_ok_i32, aclrtStream stream);
void launch_sm9_ibe_mpk_api_cann(const void* d_ke32, void* d_ppube65, void* d_ok_i32, aclrtStream stream);
void launch_sm9_ibs_keygen_api_cann(const void* d_ks32, const void* d_ids, const void* d_ioff, const void* d_ilen,
                                    void* d_dsa65, void* d_err_i32, uint64_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ibe_keygen_api_cann(const void* d_ke32, uint8_t hid, const void* d_ids, const void* d_ioff, const void* d_ilen,
                                    void* d_de129, void* d_err_i32, uint64_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ibs_prep_mpk_cache_cann(const void* d_ppubs129, void* d_cache_slab, void* d_ok_i32, int build_p2, aclrtStream stream);
void launch_sm9_ibe_prep_mpk_cache_cann(const void* d_ppube65, void* d_cache_slab, void* d_ok_i32, int build_p1, aclrtStream stream);
void launch_sm9_ibs_sign_api_cann(const void* d_cache_slab, const void* d_dsa65,
                                  const void* d_msgs, const void* d_moff, const void* d_mlen,
                                  const void* d_r32, void* d_h32, void* d_s65, void* d_retry_u8,
                                  uint64_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ibs_verify_api_cann(const void* d_cache_slab,
                                    const void* d_ids, const void* d_ioff, const void* d_ilen,
                                    const void* d_msgs, const void* d_moff, const void* d_mlen,
                                    const void* d_h32, const void* d_s65, void* d_valid_u8,
                                    uint64_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ibe_encap_api_cann(const void* d_cache_slab,
                                   const void* d_ids, const void* d_ioff, const void* d_ilen,
                                   const void* d_r32, uint64_t klen, void* d_c65, void* d_key, void* d_retry_u8,
                                   uint64_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ibe_decap_api_cann(const void* d_deb129,
                                   const void* d_ids, const void* d_ioff, const void* d_ilen,
                                   const void* d_c65, uint64_t klen, void* d_key, void* d_ok_u8,
                                   uint64_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ka_msgexch_api_cann(const void* d_ppube65, const void* d_p1_tbl_or_null,
                                    const void* d_ids, const void* d_ioff, const void* d_ilen,
                                    const void* d_r32, void* d_R65, void* d_ok_u8,
                                    uint64_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm9_ka_sesskey_api_cann(int is_initiator, const void* d_cache_slab,
                                    const void* d_de129, const void* d_r32,
                                    const void* d_selfR65, const void* d_peerR65,
                                    const void* d_sids, const void* d_sioff, const void* d_silen,
                                    const void* d_pids, const void* d_pioff, const void* d_pilen,
                                    uint64_t klen, void* d_sk, void* d_ok_u8,
                                    uint64_t n, uint32_t num_cores, aclrtStream stream);

} // namespace sm9
} // namespace guomi
