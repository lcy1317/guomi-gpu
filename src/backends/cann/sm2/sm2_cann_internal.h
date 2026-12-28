#pragma once
#include "backends/cann/common/u256_scalar.h"
#include "acl/acl.h"
#include <cstdint>
#include <cstddef>

namespace guomi {
namespace sm2 {

// 64-byte canonical non-Montgomery SM2 affine point (8x u32 LE for x, y in [0, P_SM2))
// NOTE: Do NOT use alignas(>16) on dav-c220 stack structs (triggers bisheng dynamic stack realignment bug).
struct Sm2Affine {
    cann_math::U256s x;
    cann_math::U256s y;
};
static_assert(sizeof(Sm2Affine) == 64, "Sm2Affine must be 64 bytes");

// L2-Resident Signed w=16 Fixed-Base Table for SM2 Generator G:
//   16 windows x 32,768 affine points x 64 B = 32.00 MiB (6x smaller than 910B2 192 MiB L2!)
//   Entry (win * 32768 + (d - 1)) holds [d * 2^(16 * win)] G for d in [1, 32768].
static constexpr uint32_t SM2_CANN_W           = 16u;
static constexpr uint32_t SM2_CANN_WIN         = 16u;
static constexpr uint32_t SM2_CANN_WIN_ENTRIES = 32768u;
static constexpr uint32_t SM2_CANN_TBL_ENTRIES = SM2_CANN_WIN * SM2_CANN_WIN_ENTRIES; // 524,288
static constexpr size_t   SM2_CANN_TBL_BYTES   = (size_t)SM2_CANN_TBL_ENTRIES * sizeof(Sm2Affine); // 32 MiB

// Per-core L2 vector register file workspace sizing:
//   - Fixed PMul / Sign: 14 FpVec slots/core (560 KB/core, 26.25 MiB across 48 cores)
//   - Unknown PMul / Verify: 36 FpVec slots/core (1.406 MiB/core, 67.5 MiB across 48 cores)
static constexpr uint32_t SM2_CANN_L2_SLOTS_FIX = 24u; // 16 FpVec + per-core L2 scratch (< 8 KB stack!)
static constexpr uint32_t SM2_CANN_L2_SLOTS_UNK = 52u; // 36 FpVec + per-core L2 scratch + 8*512 aff8
static constexpr uint32_t SM2_CANN_FP_ELEMS     = 20u * 512u; // 40 KB per slot

// Device-resident kernel launchers (implemented in sm2_cann_kernels.asc.cpp)
void launch_sm2_build_w16_table(void* d_tbl, aclrtStream stream);

void launch_sm2_fixed_pmul(void* d_out_aff, const void* d_k_u256, const void* d_tbl,
                           void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);

void launch_sm2_sign_batch(void* d_r_u256, void* d_s_u256,
                           const void* d_e_u256, const void* d_k_u256,
                           const void* d_inv1d_R, const void* d_dA_inv1d_R,
                           const void* d_tbl, void* d_l2_ws,
                           uint32_t n, uint32_t num_cores, aclrtStream stream);

void launch_sm2_unknown_pmul(void* d_out_aff, const void* d_in_aff, const void* d_k_u256,
                             void* d_l2_ws, uint32_t n, uint32_t num_cores, aclrtStream stream);

void launch_sm2_verify_batch(void* d_ok_u8,
                             const void* d_PA_aff, const void* d_r_u256,
                             const void* d_s_u256, const void* d_e_u256,
                             const void* d_tbl, void* d_l2_ws,
                             uint32_t n, uint32_t num_cores, aclrtStream stream);

// Benchmark & compliance helper kernels
void launch_sm2_fill_scalars(void* d_out_u256, uint32_t n, uint64_t seed, int for_privkey,
                             uint32_t num_cores, aclrtStream stream);
void launch_sm2_prep_sign_params(void* d_inv1d_R, void* d_dA_inv1d_R, const void* d_priv_u256,
                                 uint32_t n, uint32_t num_cores, aclrtStream stream);
void launch_sm2_ref_pmul(void* d_out_aff, const void* d_in_aff_or_null, const void* d_k_u256,
                         uint32_t n, aclrtStream stream);

// Public wire-format API kernels (BE bytes -> NPU -> BE bytes)
void launch_sm2_msg_digest_cann(const void* d_pub64,
                                const void* d_ids, const void* d_ioff, const void* d_ilen,
                                const void* d_msgs, const void* d_moff, const void* d_mlen,
                                void* d_dgst32, uint64_t n, uint32_t num_cores, aclrtStream stream);

void launch_sm2_pubkey_api_cann(const void* d_priv32, void* d_pub64, void* d_err_i32,
                                const void* d_tbl, void* d_l2_ws,
                                uint64_t n, uint32_t num_cores, aclrtStream stream);

void launch_sm2_sign_api_cann(const void* d_priv32, const void* d_dgst32, const void* d_k32,
                              void* d_sig64, void* d_retry_u8,
                              const void* d_tbl, void* d_l2_ws,
                              uint64_t n, uint32_t num_cores, aclrtStream stream);

void launch_sm2_verify_api_cann(const void* d_pub64, const void* d_dgst32, const void* d_sig64,
                                void* d_valid_u8, const void* d_tbl, void* d_l2_ws,
                                uint64_t n, uint32_t num_cores, aclrtStream stream);

// Shared lazy-initialized device fixed-base w=16 table (32 MiB, built once per process)
const void* sm2_cann_get_w16_table();

} // namespace sm2
} // namespace guomi
