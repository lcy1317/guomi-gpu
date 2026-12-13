#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"

namespace guomi {
namespace sm4 {

// CPU reference implementations (GM/T 0002-2016)
void sm4_set_key_cpu(const uint8_t key[16], uint32_t rk[32], bool decrypt = false);
void sm4_ecb_block_cpu(const uint8_t in[16], uint8_t out[16], const uint32_t rk[32]);

// Verify GM/T 0002-2016 SM4 standard test vectors on CUDA
bool verify_sm4_cuda(bool verbose = true);

// Run SM4 CUDA benchmark suite (CTR/ECB 0-BC, Bitsliced-32, T4-ILP)
void run_sm4_benchmark(int runs = 20);

// Unified peer API aliases
inline bool verify_cuda(bool verbose = true) { return verify_sm4_cuda(verbose); }
inline void run_benchmark(int runs = 20)     { run_sm4_benchmark(runs); }

} // namespace sm4
} // namespace guomi
