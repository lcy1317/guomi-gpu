#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"

namespace guomi {

namespace sm3 {
void sm3_cpu(const uint8_t* msg, size_t len, uint8_t out[32]);
bool verify_sm3_cuda(bool verbose = true);
void run_sm3_benchmark(int runs = 20);
} // namespace sm3

namespace sm4 {
void sm4_set_key_cpu(const uint8_t key[16], uint32_t rk[32], bool decrypt = false);
void sm4_ecb_block_cpu(const uint8_t in[16], uint8_t out[16], const uint32_t rk[32]);
bool verify_sm4_cuda(bool verbose = true);
void run_sm4_benchmark(int runs = 20);
} // namespace sm4

namespace sm2 {
bool verify_sm2_cuda(bool verbose = true);
void run_sm2_benchmark(int runs = 15);
} // namespace sm2

} // namespace guomi
