#pragma once
#include <cstddef>
#include <cstdint>
#include "backends/cann/cann_runtime.h"

namespace guomi {
namespace sm3 {
namespace cann_impl {

// Tier-1 64-byte raw compression batch (AoS 64B blocks -> AoS 32B digests)
void launch_sm3_compress_64b(const void* d_in64, void* d_out32, uint64_t n_msgs,
                             int n_cores, aclrtStream stream);

// Tier-1 multi-block SoA-u32x4 raw compression (n_streams x blocks_per_msg x 64B)
// Layout: block b, word w (0..15), lane s -> d_in[(b * 16 + w) * n_streams + s] (big-endian bytes in GM, swapped on-chip)
void launch_sm3_multiblock_soa(const void* d_in_soa, void* d_out_soa,
                               uint32_t n_streams, uint32_t blocks_per_msg,
                               int n_cores, aclrtStream stream);

// Full-message GB/T 32905 uniform-length batch (fast 1024-lane wide-vector path!)
void launch_sm3_uniform_msg(const void* d_msgs, void* d_digests32,
                            uint64_t n_msgs, uint64_t msg_len,
                            int n_cores, aclrtStream stream);

// Full-message GB/T 32905 arbitrary/mixed-length batch (48-AIV scalar parallel path)
void launch_sm3_var_msg(const void* d_msgs, const void* d_offsets, const void* d_lengths,
                        void* d_digests32, uint64_t n_msgs,
                        int n_cores, aclrtStream stream);

// On-NPU pseudo-random data filler
void launch_sm3_fill_random(void* d_buf, uint64_t n_u32, uint32_t seed, int n_cores, aclrtStream stream);

} // namespace cann_impl
} // namespace sm3
} // namespace guomi
