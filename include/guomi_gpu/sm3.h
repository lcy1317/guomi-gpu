#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"

namespace guomi {
namespace sm3 {

// CPU reference implementation (GM/T 0004-2012)
void sm3_cpu(const uint8_t* msg, size_t len, uint8_t out[32]);

// Verify GM/T 0004-2012 SM3 standard test vectors on CUDA
bool verify_sm3_cuda(bool verbose = true);

// Run SM3 CUDA benchmark suite (64B-block batch & Multi-Block Coalesced)
void run_sm3_benchmark(int runs = 20);

// Unified peer API aliases
inline bool verify_cuda(bool verbose = true) { return verify_sm3_cuda(verbose); }
inline void run_benchmark(int runs = 20)     { run_sm3_benchmark(runs); }

} // namespace sm3
} // namespace guomi
