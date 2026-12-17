#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"
#include "guomi_gpu/status.h"
#include "guomi_gpu/workspace.h"

namespace guomi {
namespace sm2 {

// Default GB/T 32918.2 signer identity ("1234567812345678", 16 bytes)
static constexpr const char* DEFAULT_ID = "1234567812345678";

// Derive uncompressed 64-byte SM2 public keys (x_32B_BE || y_32B_BE) from 32-byte BE private keys on CUDA.
bool pubkey_from_privkey_cuda(const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n);

// GB/T 32918.2 Step A1: ZA = SM3(ENTLA_2B_BE || ID || a || b || xG || yG || xA || yA)
// Status-returning checked variant leaves za32_out untouched on invalid arguments.
bool compute_za_cpu_checked(const uint8_t pubkey64[64], const uint8_t* id, size_t id_len, uint8_t za32_out[32]);
void compute_za_cpu(const uint8_t pubkey64[64], const uint8_t* id, size_t id_len, uint8_t za32_out[32]);

// GB/T 32918.2 Step A2: e = SM3(ZA || M)
// Status-returning checked variant leaves digest32_out untouched on invalid arguments or overflow.
bool compute_msg_digest_cpu_checked(const uint8_t pubkey64[64], const uint8_t* id, size_t id_len,
                                    const uint8_t* msg, size_t msg_len, uint8_t digest32_out[32]);
void compute_msg_digest_cpu(const uint8_t pubkey64[64], const uint8_t* id, size_t id_len,
                            const uint8_t* msg, size_t msg_len, uint8_t digest32_out[32]);

// ASN.1 DER encoding/decoding helpers for raw 64-byte SM2 signatures (r_32B_BE || s_32B_BE)
bool sig_raw_to_der_cpu(const uint8_t sig64[64], uint8_t* der_out, size_t* der_len_io);
bool sig_der_to_raw_cpu(const uint8_t* der, size_t der_len, uint8_t sig64_out[64]);

// Digest-level batched SM2 sign on CUDA (raw 64-byte r||s output).
// Supports multi-key, arbitrary batch size n, CSPRNG k from /dev/urandom (when optional_k32 == nullptr),
// and automatic GB/T 32918.2 retry if r==0, r+k==n, or s==0.
bool sign_digests_batch_cuda(const uint8_t* privkeys32, const uint8_t* digests32,
                             uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32 = nullptr);

// Digest-level batched SM2 verify on CUDA (raw 64-byte r||s input; writes 1=valid / 0=invalid per item).
// Enforces GB/T 32918.2 1<=r<n, 1<=s<n, t=(r+s) mod n != 0, and public key on-curve check.
bool verify_digests_batch_cuda(const uint8_t* pubkeys64, const uint8_t* digests32,
                               const uint8_t* sigs64, uint8_t* valid_out, size_t n);

// Full message-level batched SM2 sign (computes ZA + e = SM3(ZA || M), then signs on CUDA).
bool sign_messages_batch_cuda(const uint8_t* privkeys32, const uint8_t* pubkeys64,
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              uint8_t* sigs64_out, size_t n);

// Full message-level batched SM2 verify (computes ZA + e = SM3(ZA || M), then verifies on CUDA).
bool verify_messages_batch_cuda(const uint8_t* pubkeys64,
                                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* sigs64, uint8_t* valid_out, size_t n);

// Reusable-workspace SM2 host APIs (typed Status, dedicated stream, zero per-call cudaMalloc after warm-up).
Status pubkey_from_privkey(GpuWorkspace& ws, const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n);
Status sign_messages_batch(GpuWorkspace& ws,
                           const uint8_t* privkeys32, const uint8_t* pubkeys64,
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                           uint8_t* sigs64_out, size_t n);
Status verify_messages_batch_async(GpuWorkspace& ws,
                                   const uint8_t* pubkeys64,
                                   const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                   const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                   const uint8_t* sigs64, uint8_t* valid_out, size_t n);
Status verify_messages_batch(GpuWorkspace& ws,
                             const uint8_t* pubkeys64,
                             const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                             const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                             const uint8_t* sigs64, uint8_t* valid_out, size_t n);

// DER-to-bitmap batched SM2 message verifier:
//   - Decodes ASN.1 DER signatures strictly (ITU-T X.690) and verifies valid encodings on GPU.
//   - Writes per-item VerifyCode into status_codes_out:
//       VerifyCode::Valid (1), VerifyCode::InvalidSig (0), or VerifyCode::InvalidDer (2).
//   - Malformed DER items do NOT abort the batch; returns non-Ok Status only on batch-level errors.
Status verify_der_messages_batch(GpuWorkspace& ws,
                                 const uint8_t* pubkeys64,
                                 const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                 const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                 const uint8_t* ders, const size_t* der_offsets, const size_t* der_lengths,
                                 uint8_t* status_codes_out, size_t n);

// Verify GM/T 0003-2012 SM2 standard test vectors on CUDA
bool verify_sm2_cuda(bool verbose = true);

// Run SM2 CUDA benchmark suite (Sign, Verify, Fixed PMul, Unknown PMul; prints w=24 table build time & VRAM)
void run_sm2_benchmark(int runs = 15);

// Unified peer API aliases
inline bool verify_cuda(bool verbose = true) { return verify_sm2_cuda(verbose); }
inline void run_benchmark(int runs = 15)     { run_sm2_benchmark(runs); }

} // namespace sm2
} // namespace guomi
