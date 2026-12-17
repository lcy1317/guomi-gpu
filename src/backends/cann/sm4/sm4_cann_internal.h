#pragma once
#include <cstddef>
#include <cstdint>
#include "backends/cann/cann_runtime.h"

namespace guomi {
namespace sm4 {
namespace cann_impl {

// Launch high-throughput 48-AIV T4-Gather SM4-ECB kernel on Ascend NPU.
// d_in, d_out: device pointers (n_blocks * 16 bytes), d_rk: 32 x uint32_t device round keys.
void launch_sm4_ecb(const void* d_in, void* d_out, const void* d_rk, const void* d_tables,
                    uint64_t n_blocks, int n_cores, aclrtStream stream);

// Launch high-throughput 48-AIV T4-Gather SM4-CTR kernel (CTR128 or CTR32) on Ascend NPU.
void launch_sm4_ctr(const void* d_in, void* d_out, const void* d_rk, const void* d_tables,
                    uint32_t iv0, uint32_t iv1, uint32_t iv2, uint32_t iv3,
                    uint32_t ctr32_mode, uint64_t n_blocks, int n_cores, aclrtStream stream);

// Launch GM/T 0002-2016 Appendix A.2 1,000,000-iteration self-test kernel on NPU.
void launch_sm4_ecb_1m(void* d_blk16, const void* d_rk, const void* d_tables, aclrtStream stream);

// Launch pseudo-random buffer filler on NPU (for honest non-uniform benchmark inputs).
void launch_sm4_fill_random(void* d_buf, uint64_t n_u32, uint32_t seed, int n_cores, aclrtStream stream);

// Obtain device pointer to immutable precomputed SM4 T0..T3 tables (4 x 256 x uint32_t = 4096 B).
const void* get_sm4_device_tables();

} // namespace cann_impl
} // namespace sm4
} // namespace guomi
