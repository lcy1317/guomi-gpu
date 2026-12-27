#pragma once
#include "guomi_gpu/sm9.h"
#include <cuda_runtime.h>

namespace guomi::sm9::detail {

// Bound the scratch used by standalone calls. The upper limit accommodates
// two independent pairings for every element of a 1024-item KA batch.
inline constexpr int small_pairing_limit = 2048;
constexpr size_t small_pairing_bytes(size_t n) {
    return 3072 * n + 4096;
}

cudaError_t small_pairing(Fp12* out, const G1Affine* P, const G2Affine* Q,
                          uint8_t* scratch, int n);

cudaError_t small_gt_power(Fp12* out, const uint8_t* scalars, const Fp12* table,
                           int n, cudaStream_t stream);

} // namespace guomi::sm9::detail
