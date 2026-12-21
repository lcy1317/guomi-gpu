#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"
#include "guomi_gpu/status.h"
#include "guomi_gpu/workspace.h"

namespace guomi {
namespace sm4 {

// CPU reference implementations (GM/T 0002-2016 / GB/T 32907)
void sm4_set_key_cpu(const uint8_t key[16], uint32_t rk[32], bool decrypt = false);
void sm4_ecb_block_cpu(const uint8_t in[16], uint8_t out[16], const uint32_t rk[32]);

// CTR counter increment rule (GB/T 17964 / GmSSL compatible):
// - CTR128: full 128-bit big-endian counter increment with carry across all 16 bytes (GmSSL sm4_ctr_encrypt)
// - CTR32:  low 32-bit big-endian counter increment mod 2^32, preserving top 96-bit nonce (GmSSL sm4_ctr32_encrypt)
enum class CtrMode {
    CTR128 = 0,
    CTR32  = 1
};

// Streaming SM4-CTR context supporting arbitrary byte lengths and segmented multi-call encryption/decryption.
// Thread safety: independent threads may call sm4_ctr_crypt_cuda concurrently on distinct Sm4CtrState instances;
// concurrent calls sharing the same Sm4CtrState instance require external synchronization.
// Failure contract: if sm4_ctr_crypt_cuda returns false (invalid args, counter exhaustion, or CUDA allocation/
// execution error prior to D2H copy), `st` is left completely unchanged and `out` (including in-place `in == out`)
// is untouched so callers can safely diagnose or retry.
// Caller MUST NEVER reuse a (key, iv) pair; in CTR32 mode, blocks_processed is capped at 2^32 unless
// allow_ctr32_wrap=true is explicitly requested.
struct Sm4CtrState {
    uint8_t  key[16];
    uint8_t  ctr[16];          // Next 128-bit big-endian counter block to encrypt
    uint8_t  ks_buf[16];       // Cached keystream block for sub-16B segmented streaming
    uint32_t ks_used;          // Number of bytes consumed from ks_buf (16 = empty)
    uint64_t blocks_processed; // Total 16B counter blocks generated under this (key, iv)
    CtrMode  mode;
    bool     ctr128_wrapped;   // True once CTR128 has consumed counter 0xFF..FF and wrapped past 2^128
};

void sm4_ctr_init(Sm4CtrState& st, const uint8_t key[16], const uint8_t iv[16],
                  CtrMode mode = CtrMode::CTR128);

// Always-available CPU reference streaming CTR and ECB helpers (same atomic failure contract as GPU paths).
Status sm4_ctr_crypt_cpu(Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                         size_t len_bytes, bool allow_ctr32_wrap = false);
Status sm4_ecb_crypt_cpu(const uint8_t key[16], const uint8_t* in, uint8_t* out,
                         size_t len_bytes, bool decrypt = false);

// Encrypt/decrypt arbitrary byte length (0, 1, 15, 16, 17, ..., multi-MB) using CUDA.
// Supports segmented multi-call streaming via Sm4CtrState.
bool sm4_ctr_crypt_cuda(Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool allow_ctr32_wrap = false);

// Encrypt or decrypt exact 16-byte multiple buffer in SM4-ECB mode on CUDA.
// Returns false if len_bytes % 16 != 0.
bool sm4_ecb_crypt_cuda(const uint8_t key[16], const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool decrypt = false);

// Reusable-workspace stream-scoped SM4-CTR and SM4-ECB (sync & async).
Status ctr_crypt(GpuWorkspace& ws, Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                 size_t len_bytes, bool allow_ctr32_wrap = false);
Status ecb_crypt_async(GpuWorkspace& ws, const uint8_t key[16], const uint8_t* in, uint8_t* out,
                       size_t len_bytes, bool decrypt = false);
Status ecb_crypt(GpuWorkspace& ws, const uint8_t key[16], const uint8_t* in, uint8_t* out,
                 size_t len_bytes, bool decrypt = false);

// ----------------------------------------------------------------------------
// SM4-GCM Authenticated Encryption (GB/T 17964-2021 / SP 800-38D / RFC 8998 / GB/T 33560-2026)
// ----------------------------------------------------------------------------
// Tag length contract: tag_len must be one of {4, 8, 12, 13, 14, 15, 16} (default 16 for RFC 8998).
// IV contract: iv_len >= 1 byte (96-bit / 12-byte fast path + general GHASH J0 derivation for iv_len != 12).
// Payload limit: len_bytes <= (2^36 - 32) bytes per invocation (32-bit block counter limit per SP 800-38D).
// Decrypt failure contract:
//   - Single-message decrypt (CPU / CUDA / workspace) verifies the tag in constant time BEFORE writing
//     plaintext to host memory; on Status::VerifyFailed (or false), `pt_out` (including in-place `ct == pt_out`)
//     is left completely unmodified and device staging plaintext is scrubbed.
//   - Batch decrypt writes VerifyCode::Valid (1) or VerifyCode::InvalidSig (0) to valid_out[i]; for any
//     failed item, plaintext decryption is skipped and its non-aliasing output span is zeroized.

// Always-available CPU reference SM4-GCM authenticated encryption & decryption.
Status sm4_gcm_encrypt_cpu(const uint8_t key[16],
                           const uint8_t* iv, size_t iv_len,
                           const uint8_t* aad, size_t aad_len,
                           const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                           uint8_t* tag_out, size_t tag_len = 16);

Status sm4_gcm_decrypt_cpu(const uint8_t key[16],
                           const uint8_t* iv, size_t iv_len,
                           const uint8_t* aad, size_t aad_len,
                           const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                           const uint8_t* tag, size_t tag_len = 16);

// Always-available batched CPU SM4-GCM (per-message 16B key, 12B IV, variable AAD & payload).
Status sm4_gcm_encrypt_batch_cpu(const uint8_t* keys16, const uint8_t* ivs12,
                                 const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                 const uint8_t* pts, uint8_t* cts_out,
                                 const size_t* msg_offsets, const size_t* msg_lengths,
                                 uint8_t* tags_out, size_t tag_len, size_t n_msgs);

Status sm4_gcm_decrypt_batch_cpu(const uint8_t* keys16, const uint8_t* ivs12,
                                 const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                 const uint8_t* cts, uint8_t* pts_out,
                                 const size_t* msg_offsets, const size_t* msg_lengths,
                                 const uint8_t* tags, size_t tag_len,
                                 uint8_t* valid_out, size_t n_msgs);

// Standalone single-stream CUDA SM4-GCM (fused GCTR + parallel stride-256 GHASH).
bool sm4_gcm_encrypt_cuda(const uint8_t key[16],
                          const uint8_t* iv, size_t iv_len,
                          const uint8_t* aad, size_t aad_len,
                          const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                          uint8_t* tag_out, size_t tag_len = 16);

bool sm4_gcm_decrypt_cuda(const uint8_t key[16],
                          const uint8_t* iv, size_t iv_len,
                          const uint8_t* aad, size_t aad_len,
                          const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                          const uint8_t* tag, size_t tag_len = 16);

// Reusable-workspace single-stream SM4-GCM (caches per-key GHASH tables in GpuWorkspace).
Status gcm_encrypt(GpuWorkspace& ws, const uint8_t key[16],
                   const uint8_t* iv, size_t iv_len,
                   const uint8_t* aad, size_t aad_len,
                   const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                   uint8_t* tag_out, size_t tag_len = 16);

Status gcm_decrypt(GpuWorkspace& ws, const uint8_t key[16],
                   const uint8_t* iv, size_t iv_len,
                   const uint8_t* aad, size_t aad_len,
                   const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                   const uint8_t* tag, size_t tag_len = 16);

// Standalone batched CUDA SM4-GCM (many independent AEAD packets / TLS 1.3 records, 12B IV).
bool sm4_gcm_encrypt_batch_cuda(const uint8_t* keys16, const uint8_t* ivs12,
                                const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                const uint8_t* pts, uint8_t* cts_out,
                                const size_t* msg_offsets, const size_t* msg_lengths,
                                uint8_t* tags_out, size_t tag_len, size_t n_msgs);

bool sm4_gcm_decrypt_batch_cuda(const uint8_t* keys16, const uint8_t* ivs12,
                                const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                const uint8_t* cts, uint8_t* pts_out,
                                const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* tags, size_t tag_len,
                                uint8_t* valid_out, size_t n_msgs);

// Reusable-workspace stream-scoped batched SM4-GCM.
Status gcm_encrypt_batch(GpuWorkspace& ws,
                         const uint8_t* keys16, const uint8_t* ivs12,
                         const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                         const uint8_t* pts, uint8_t* cts_out,
                         const size_t* msg_offsets, const size_t* msg_lengths,
                         uint8_t* tags_out, size_t tag_len, size_t n_msgs);

Status gcm_decrypt_batch(GpuWorkspace& ws,
                         const uint8_t* keys16, const uint8_t* ivs12,
                         const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                         const uint8_t* cts, uint8_t* pts_out,
                         const size_t* msg_offsets, const size_t* msg_lengths,
                         const uint8_t* tags, size_t tag_len,
                         uint8_t* valid_out, size_t n_msgs);

} // namespace sm4
} // namespace guomi
