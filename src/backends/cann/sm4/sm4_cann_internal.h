#pragma once
#include <cstddef>
#include <cstdint>
#include "backends/cann/cann_runtime.h"

namespace guomi {
namespace sm4 {
namespace cann_impl {

static constexpr uint32_t SM4_GHASH_VEC_L = 2048u; // Strided vector GHASH width (r=32 repeats)
static constexpr size_t   SM4_GHASH_TAB_BYTES = 16u * 4u * 256u * sizeof(uint32_t); // 64 KiB per byte-table

// Launch high-throughput 48-AIV T4-Gather SM4-ECB kernel on Ascend NPU.
void launch_sm4_ecb(const void* d_in, void* d_out, const void* d_rk, const void* d_tables,
                    uint64_t n_blocks, int n_cores, aclrtStream stream);

// Launch high-throughput 48-AIV T4-Gather SM4-CTR kernel (CTR128 or CTR32) on Ascend NPU.
void launch_sm4_ctr(const void* d_in, void* d_out, const void* d_rk, const void* d_tables,
                    uint32_t iv0, uint32_t iv1, uint32_t iv2, uint32_t iv3,
                    uint32_t ctr32_mode, uint64_t n_blocks, int n_cores, aclrtStream stream);

// v13.2: 48-AIV Strided Vector 8-bit Gather GHASH (zero-bswap raw byte domain, L=2048).
// Emits n_blocks_launched x 16B partial states in d_partial_out (raw GM byte order).
void launch_sm4_ghash_vec(const void* d_in, const void* d_tab_hl, const void* d_tab_h1,
                          void* d_partial_out, uint64_t n_blocks,
                          uint32_t n_cores_launch, aclrtStream stream);

// v13.2: 48-AIV Batched Multi-Key SM4-GCM uniform-length encrypt/decrypt (L=256 parallel msgs/core,
// 100% UB-resident RK[32] + per-key 4-bit Shoup Gather M4 table, RUP-safe decrypt!).
void launch_sm4_gcm_batch_uniform(const void* d_keys16, const void* d_ivs12,
                                  const void* d_aads, const void* d_in, void* d_out,
                                  void* d_tags, void* d_valid_out, const void* d_tables,
                                  uint64_t n_msgs, uint64_t aad_len, uint64_t msg_len,
                                  uint32_t tag_len, uint32_t is_decrypt,
                                  int n_cores, aclrtStream stream);

// v13.2: 48-AIV Batched Multi-Key SM4-GCM arbitrary/variable-length encrypt/decrypt (scalar parallel).
void launch_sm4_gcm_batch_var(const void* d_keys16, const void* d_ivs12,
                              const void* d_aads, const void* d_aad_offs, const void* d_aad_lens,
                              const void* d_in, void* d_out,
                              const void* d_msg_offs, const void* d_msg_lens,
                              void* d_tags, void* d_valid_out, const void* d_tables,
                              uint64_t n_msgs, uint32_t tag_len, uint32_t is_decrypt,
                              int n_cores, aclrtStream stream);

// Launch GM/T 0002-2016 Appendix A.2 1,000,000-iteration self-test kernel on NPU.
void launch_sm4_ecb_1m(void* d_blk16, const void* d_rk, const void* d_tables, aclrtStream stream);

// Launch pseudo-random buffer filler on NPU (for honest non-uniform benchmark inputs).
void launch_sm4_fill_random(void* d_buf, uint64_t n_u32, uint32_t seed, int n_cores, aclrtStream stream);

// Obtain device pointer to immutable precomputed SM4 T0..T3 + Tks0..Tks3 tables (8 x 256 x uint32_t = 8192 B).
const void* get_sm4_device_tables();

} // namespace cann_impl
} // namespace sm4
} // namespace guomi
