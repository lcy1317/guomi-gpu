#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"

namespace guomi {
namespace sm9 {

// 256-bit little-endian limb representation (8 x uint32_t)
struct alignas(16) U256 {
    uint32_t v[8];
};

// Fp2 element: c0 + c1 * u  (u^2 = -2)
struct alignas(16) Fp2 {
    U256 c0, c1;
};

// Fp6 element: c0 + c1 * v + c2 * v^2  (v^3 = u)
struct alignas(16) Fp6 {
    Fp2 c0, c1, c2;
};

// Fp12 element: c0 + c1 * w  (w^2 = v)
struct alignas(16) Fp12 {
    Fp6 c0, c1;
};

// Affine G1 point on E(Fp): y^2 = x^3 + 5
struct alignas(16) G1Affine {
    U256 x, y;
};

// Affine G2 point on E'(Fp2): y^2 = x^3 + 5*u (M-type sextic twist)
struct alignas(16) G2Affine {
    Fp2 x, y;
};

// Verify GM/T 0044-2016 standard test vectors on GPU (Pairing, G1/G2/GT, IBS, IBE, KA)
bool verify_sm9_standard_vectors(bool verbose = true);

// Run full GAPS-comparable SM9 benchmark suite on CUDA (Table 4 curve ops + Table 2 IBS/IBE/KA)
void run_sm9_full_benchmark(int runs = 15);

// Unified peer API aliases
inline bool verify_sm9_cuda(bool verbose = true) { return verify_sm9_standard_vectors(verbose); }
inline void run_sm9_benchmark(int runs = 10)     { run_sm9_full_benchmark(runs); }
inline bool verify_cuda(bool verbose = true)     { return verify_sm9_standard_vectors(verbose); }
inline void run_benchmark(int runs = 10)         { run_sm9_full_benchmark(runs); }

} // namespace sm9
} // namespace guomi
