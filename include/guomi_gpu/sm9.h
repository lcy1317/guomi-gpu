#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"
#include "guomi_gpu/status.h"
#include "guomi_gpu/workspace.h"

namespace guomi {
namespace sm9 {

// 256-bit little-endian limb representation (8 x uint32_t)
struct alignas(32) U256 {
    uint32_t v[8];
};

// Fp2 element: c0 + c1 * u  (u^2 = -2)
struct alignas(32) Fp2 {
    U256 c0, c1;
};

// Fp6 element: c0 + c1 * v + c2 * v^2  (v^3 = u)
struct alignas(32) Fp6 {
    Fp2 c0, c1, c2;
};

// Fp12 element: c0 + c1 * w  (w^2 = v)
struct alignas(32) Fp12 {
    Fp6 c0, c1;
};

// Affine G1 point on E(Fp): y^2 = x^3 + 5
struct alignas(32) G1Affine {
    U256 x, y;
};

// Affine G2 point on E'(Fp2): y^2 = x^3 + 5*u (M-type sextic twist)
struct alignas(32) G2Affine {
    Fp2 x, y;
};

// SM9 HID constants (GB/T 38635.2 / GM/T 0044-2016)
static constexpr uint8_t HID_SIGN = 0x01u;
static constexpr uint8_t HID_EXCH = 0x02u;
static constexpr uint8_t HID_ENC  = 0x03u;

// ============================================================================
// Public Host-Callable GB/T 38635.2 SM9 GPU APIs (Standard Wire Byte Encodings)
//   - Scalars:   32B big-endian
//   - G1 points: 65B uncompressed (0x04 || x_32B_BE || y_32B_BE)
//   - G2 points: 129B uncompressed (0x04 || x.c1_32B || x.c0_32B || y.c1_32B || y.c0_32B)
// ============================================================================
bool sm9_h1_batch_cuda(const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                       uint8_t hid, uint8_t* h1_32_out, size_t n);

// SM9-IBS (Identity-Based Signature)
bool sm9_ibs_master_pubkey_cuda(const uint8_t ks32[32], uint8_t ppubs129_out[129]);
bool sm9_ibs_keygen_batch_cuda(const uint8_t ks32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* dsa65_out, size_t n);
bool sm9_ibs_sign_batch_cuda(const uint8_t ppubs129[129], const uint8_t* dsa65_list,
                             const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                             uint8_t* h32_out, uint8_t* s65_out, size_t n,
                             const uint8_t* optional_r32 = nullptr);
bool sm9_ibs_verify_batch_cuda(const uint8_t ppubs129[129],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                               const uint8_t* h32_list, const uint8_t* s65_list,
                               uint8_t* valid_out, size_t n);

// SM9-IBE KEM (Key Encapsulation Mechanism — K = KDF(C_64B || w_384B || ID_B, klen))
bool sm9_ibe_master_pubkey_cuda(const uint8_t ke32[32], uint8_t ppube65_out[65]);
bool sm9_ibe_keygen_batch_cuda(const uint8_t ke32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* deb129_out, size_t n);
bool sm9_ibe_kem_encap_batch_cuda(const uint8_t ppube65[65],
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  size_t klen, uint8_t* c65_out, uint8_t* key_out, size_t n,
                                  const uint8_t* optional_r32 = nullptr);
bool sm9_ibe_kem_decap_batch_cuda(const uint8_t* deb129_list,
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  const uint8_t* c65_list, size_t klen, uint8_t* key_out, size_t n);

// SM9-KA (Key Agreement / Key Exchange — SK = KDF(ID_A || ID_B || R_A || R_B || g1 || g2 || g3, klen))
bool sm9_ka_keygen_batch_cuda(const uint8_t ke32[32],
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              uint8_t* de129_out, size_t n);
bool sm9_ka_msg_exchange_batch_cuda(const uint8_t ppube65[65],
                                    const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                    const uint8_t* r32_list, uint8_t* r_pt65_out, size_t n);
bool sm9_ka_session_key_batch_cuda(bool is_initiator, const uint8_t ppube65[65],
                                   const uint8_t* self_de129_list, const uint8_t* self_r32_list,
                                   const uint8_t* self_R65_list, const uint8_t* peer_R65_list,
                                   const uint8_t* self_ids, const size_t* self_id_offsets, const size_t* self_id_lengths,
                                   const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                   size_t klen, uint8_t* sk_out, size_t n);

// Reusable-workspace SM9 host APIs (typed Status, dedicated non-blocking stream, cached master-pubkey tables).
Status h1_batch(GpuWorkspace& ws,
                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                uint8_t hid, uint8_t* h1_32_out, size_t n);
Status ibs_sign_batch(GpuWorkspace& ws, const uint8_t ppubs129[129], const uint8_t* dsa65_list,
                      const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                      uint8_t* h32_out, uint8_t* s65_out, size_t n,
                      const uint8_t* optional_r32 = nullptr);
Status ibs_verify_batch_async(GpuWorkspace& ws, const uint8_t ppubs129[129],
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              const uint8_t* h32_list, const uint8_t* s65_list,
                              uint8_t* valid_out, size_t n);
Status ibs_verify_batch(GpuWorkspace& ws, const uint8_t ppubs129[129],
                        const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                        const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                        const uint8_t* h32_list, const uint8_t* s65_list,
                        uint8_t* valid_out, size_t n);
Status ibe_kem_encap_batch(GpuWorkspace& ws, const uint8_t ppube65[65],
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           size_t klen, uint8_t* c65_out, uint8_t* key_out, size_t n,
                           const uint8_t* optional_r32 = nullptr);
Status ibe_kem_decap_batch(GpuWorkspace& ws, const uint8_t* deb129_list,
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           const uint8_t* c65_list, size_t klen, uint8_t* key_out, size_t n);

// Verify GM/T 0044-2016 standard test vectors on GPU (Pairing, G1/G2/GT, IBS, IBE, KA)
bool verify_sm9_standard_vectors(bool verbose = true);
// Query exact (pass, skip, fail) counts recorded by the most recent verify_sm9_standard_vectors call.
void last_verify_counts(int& n_pass, int& n_skip, int& n_fail);

// Run full GAPS-comparable SM9 benchmark suite on CUDA (Table 4 curve ops + Table 2 IBS/IBE/KA)
void run_sm9_full_benchmark(int runs = 10);

// Unified peer API aliases
inline bool verify_sm9_cuda(bool verbose = true) { return verify_sm9_standard_vectors(verbose); }
inline void run_sm9_benchmark(int runs = 10)     { run_sm9_full_benchmark(runs); }
inline bool verify_cuda(bool verbose = true)     { return verify_sm9_standard_vectors(verbose); }
inline void run_benchmark(int runs = 10)         { run_sm9_full_benchmark(runs); }

} // namespace sm9
} // namespace guomi
