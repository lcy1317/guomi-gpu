#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace guomi {
namespace sm4 {
namespace c90 {

// 4,096-byte Canright BS32 folded round-key masks passed via Hopper/Blackwell 32 KiB
// __grid_constant__ parameter bank c[0] (0 global loads, 0 LDS contention, 100% stream-safe).
struct Sm4GcmUMaskFull {
    uint32_t u[32][32];
};

static inline void build_gcm_umask_host(const uint32_t rk[32], Sm4GcmUMaskFull& out) noexcept {
    for (int r = 0; r < 32; ++r) {
        for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
            uint8_t rb = static_cast<uint8_t>(rk[r] >> (byte_idx * 8));
            uint8_t r0 = (rb >> 0) & 1u, r1 = (rb >> 1) & 1u, r2 = (rb >> 2) & 1u, r3 = (rb >> 3) & 1u;
            uint8_t r4 = (rb >> 4) & 1u, r5 = (rb >> 5) & 1u, r6 = (rb >> 6) & 1u, r7 = (rb >> 7) & 1u;
            uint8_t ub[8] = {
                static_cast<uint8_t>(1u ^ r0 ^ r2 ^ r4 ^ r7),
                static_cast<uint8_t>(1u ^ r3 ^ r5 ^ r7),
                static_cast<uint8_t>(     r1 ^ r3 ^ r7),
                static_cast<uint8_t>(1u ^ r2 ^ r4 ^ r3 ^ r5),
                static_cast<uint8_t>(     r1 ^ r2 ^ r6),
                static_cast<uint8_t>(     r2 ^ r6),
                static_cast<uint8_t>(     r0 ^ r2 ^ r4 ^ r3 ^ r6 ^ r7),
                static_cast<uint8_t>(     r0 ^ r1 ^ r3 ^ r5)
            };
            uint8_t opt[8] = {
                ub[5],
                static_cast<uint8_t>(ub[4] ^ ub[5]),
                ub[1],
                static_cast<uint8_t>(ub[3] ^ ub[1]),
                static_cast<uint8_t>(ub[7] ^ ub[1]),
                static_cast<uint8_t>(ub[0] ^ ub[7] ^ ub[1]),
                static_cast<uint8_t>(ub[6] ^ ub[0]),
                ub[2]
            };
            for (int j = 0; j < 8; ++j) {
                out.u[r][byte_idx * 8 + j] = opt[j] ? 0xFFFFFFFFu : 0u;
            }
        }
    }
}

cudaError_t ensure_gcm_c90_smem() noexcept;

cudaError_t launch_gcm_bs32_fused_c90(bool is_decrypt,
                                      const uint4* d_in,
                                      uint4* d_out,
                                      ulonglong2* d_partial_rev,
                                      uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3_init,
                                      uint64_t n_tiles_total,
                                      const uint8_t* d_slab,
                                      const Sm4GcmUMaskFull& um,
                                      unsigned grid,
                                      bool enable_stagger,
                                      cudaStream_t stream) noexcept;

} // namespace c90
} // namespace sm4
} // namespace guomi
