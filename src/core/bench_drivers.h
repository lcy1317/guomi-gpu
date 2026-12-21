#pragma once

#include <cstddef>
#include <cstdint>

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

namespace detail {
bool prepare_sm3_hmac_key_state(const uint8_t* key, size_t key_len,
                                uint32_t ipad_iv_out[8], uint32_t opad_iv_out[8]);
void launch_sm3_uniform_128b_dev(int mode,
                                 const uint32_t ipad_iv[8], const uint32_t opad_iv[8],
                                 const uint8_t* d_keys, const size_t* d_koff, const size_t* d_klen,
                                 const uint8_t* d_msgs, size_t msg_len,
                                 uint8_t* d_out32, size_t n_msgs, int sms);
} // namespace detail
} // namespace sm3

namespace sm4 {
bool verify_sm4_cuda(bool verbose = true);
void run_sm4_benchmark(int runs = 20);

namespace detail {
size_t gcm_slab_bytes();
bool   gcm_prepare_slab_dev(const uint8_t key[16], uint8_t* d_slab);
void   gcm_launch_bs32_fused_dev(bool is_decrypt,
                                 const void* d_in_u4, void* d_out_u4, void* d_partial_u64x2,
                                 uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3_init,
                                 uint64_t n_blocks, const uint8_t* d_slab,
                                 unsigned grid, bool enable_stagger);
void   gcm_finalize_tag_host(const uint8_t key[16], const uint8_t iv12[12],
                             const uint8_t* aad, size_t aad_len,
                             const void* h_partial_u64x2, size_t n_warps,
                             uint64_t n_blocks, uint8_t tag16_out[16]);
void   gcm_launch_encrypt_batch_dev(const uint8_t* d_keys16, const uint8_t* d_ivs12,
                                    const uint8_t* d_aads, const size_t* d_aoff, const size_t* d_alen,
                                    const uint8_t* d_pts, uint8_t* d_cts,
                                    const size_t* d_moff, const size_t* d_mlen,
                                    uint8_t* d_tags, size_t tag_len, size_t n_msgs, int sms);
void   gcm_launch_encrypt_batch_uniform_dev(const uint8_t* d_keys16, const uint8_t* d_ivs12,
                                            const uint8_t* d_aads, size_t aad_len,
                                            const uint8_t* d_pts, uint8_t* d_cts, size_t msg_len,
                                            uint8_t* d_tags, size_t n_msgs, int sms);
} // namespace detail
} // namespace sm4

namespace sm9 {
bool verify_sm9_standard_vectors(bool verbose = true);
void last_verify_counts(int& n_pass, int& n_skip, int& n_fail);
void run_sm9_full_benchmark(int runs = 10);
} // namespace sm9

} // namespace guomi
