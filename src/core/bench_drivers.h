#pragma once

// Internal-only declarations for compliance verification and benchmark driver targets
// (`opensmx_bench_sm*`). Intentionally NOT installed with the production runtime headers
// so every symbol declared under <guomi_gpu/*.h> links cleanly from installed OpenSMX::* libs.

namespace guomi {

namespace sm2 {
bool verify_sm2_cuda(bool verbose = true);
void run_sm2_benchmark(int runs = 15);
} // namespace sm2

namespace sm3 {
bool verify_sm3_cuda(bool verbose = true);
void run_sm3_benchmark(int runs = 20);
} // namespace sm3

namespace sm4 {
bool verify_sm4_cuda(bool verbose = true);
void run_sm4_benchmark(int runs = 20);
} // namespace sm4

namespace sm9 {
bool verify_sm9_standard_vectors(bool verbose = true);
void last_verify_counts(int& n_pass, int& n_skip, int& n_fail);
void run_sm9_full_benchmark(int runs = 10);
} // namespace sm9

} // namespace guomi
