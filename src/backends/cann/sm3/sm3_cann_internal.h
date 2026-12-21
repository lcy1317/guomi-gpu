#pragma once
#include <cstddef>
#include <cstdint>
#include "backends/cann/cann_runtime.h"

namespace guomi {
namespace sm3 {
namespace cann_impl {

static constexpr uint32_t SM3_L2_MAX_LANES = 3072u; // r = 48 repeats per core!
static constexpr uint32_t SM3_L2_SLOTS     = 32u;   // 16 W + 8 V + 8 OpadV vectors per core

inline size_t sm3_l2_ws_bytes(uint64_t n_items, int n_cores, uint32_t& blocks_out, uint32_t& stride_l_out) {
    uint64_t groups64 = n_items / 64ULL;
    if (groups64 == 0ULL) {
        blocks_out = 1u;
        stride_l_out = 64u;
        return ((size_t)SM3_L2_SLOTS * 64u + 3072u) * sizeof(uint32_t);
    }
    uint64_t b = (groups64 < (uint64_t)n_cores) ? groups64 : (uint64_t)n_cores;
    blocks_out = (uint32_t)b;
    uint64_t max_g_per_core = (groups64 + b - 1ULL) / b;
    uint64_t l_need = max_g_per_core * 64ULL;
    if (l_need > SM3_L2_MAX_LANES) l_need = SM3_L2_MAX_LANES;
    stride_l_out = (uint32_t)l_need;
    return (size_t)blocks_out * ((size_t)SM3_L2_SLOTS * (size_t)stride_l_out + 3072u) * sizeof(uint32_t);
}

// Tier-1 64-byte raw compression batch (AoS 64B blocks -> AoS 32B digests)
void launch_sm3_compress_64b(const void* d_in64, void* d_out32, void* d_l2_ws,
                             uint64_t n_msgs, int n_cores, aclrtStream stream);

// Tier-1 multi-block SoA-u32x4 raw compression (n_streams x blocks_per_msg x 64B)
void launch_sm3_multiblock_soa(const void* d_in_soa, void* d_out_soa, void* d_l2_ws,
                               uint32_t n_streams, uint32_t blocks_per_msg,
                               int n_cores, aclrtStream stream);

// Full-message GB/T 32905 uniform-length batch (L2-W r=48 wide-vector + const-W padding!)
void launch_sm3_uniform_msg(const void* d_msgs, void* d_digests32, void* d_l2_ws,
                            uint64_t n_msgs, uint64_t msg_len,
                            int n_cores, aclrtStream stream);

// Full-message GB/T 32905 arbitrary/mixed-length batch (48-AIV scalar parallel path)
void launch_sm3_var_msg(const void* d_msgs, const void* d_offsets, const void* d_lengths,
                        void* d_digests32, uint64_t n_msgs,
                        int n_cores, aclrtStream stream);

// v13.2 GB/T 33560-2026 SM3-HMAC shared-key uniform-length batch (L2-W r=48 wide-vector!)
void launch_sm3_hmac_shared_uniform(const void* d_msgs, void* d_macs32, void* d_l2_ws,
                                    uint64_t n_msgs, uint64_t msg_len,
                                    const uint32_t ipad_iv[8], const uint32_t opad_iv[8],
                                    int n_cores, aclrtStream stream);

// v13.2 GB/T 33560-2026 SM3-HMAC multi-key uniform-length batch (L2-W r=48 wide-vector!)
void launch_sm3_hmac_multikey_uniform(const void* d_keys, const void* d_msgs, void* d_macs32, void* d_l2_ws,
                                      uint64_t n_msgs, uint64_t key_len, uint64_t msg_len,
                                      int n_cores, aclrtStream stream);

// v13.2 SM3-HMAC arbitrary/mixed-length shared-key or multi-key batch (48-AIV scalar parallel path)
void launch_sm3_hmac_var(const void* d_keys, const void* d_koffs, const void* d_klens,
                         const void* d_msgs, const void* d_moffs, const void* d_mlens,
                         void* d_macs32, uint64_t n_msgs, uint32_t shared_key_flag,
                         const uint32_t ipad_iv[8], const uint32_t opad_iv[8],
                         int n_cores, aclrtStream stream);

// On-NPU pseudo-random data filler
void launch_sm3_fill_random(void* d_buf, uint64_t n_u32, uint32_t seed, int n_cores, aclrtStream stream);

} // namespace cann_impl
} // namespace sm3
} // namespace guomi
