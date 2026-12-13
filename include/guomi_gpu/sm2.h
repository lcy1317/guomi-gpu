#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"

namespace guomi {
namespace sm2 {

// Verify GM/T 0003-2012 SM2 standard test vectors on CUDA
bool verify_sm2_cuda(bool verbose = true);

// Run SM2 CUDA benchmark suite (Sign, Verify, Fixed PMul, Unknown PMul)
void run_sm2_benchmark(int runs = 15);

// Unified peer API aliases
inline bool verify_cuda(bool verbose = true) { return verify_sm2_cuda(verbose); }
inline void run_benchmark(int runs = 15)     { run_sm2_benchmark(runs); }

} // namespace sm2
} // namespace guomi
