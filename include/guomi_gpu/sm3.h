#pragma once
#include <cstdint>
#include <cstddef>
#include "guomi_gpu/backend.h"
#include "guomi_gpu/status.h"
#include "guomi_gpu/workspace.h"

namespace guomi {
namespace sm3 {

// CPU reference implementation (GM/T 0004-2012 / GB/T 32905)
void sm3_cpu(const uint8_t* msg, size_t len, uint8_t out[32]);

// Batched CPU full-message SM3 hashing (always available, including CPU-only builds).
Status hash_messages_batch_cpu(const uint8_t* msgs, const size_t* offsets,
                               const size_t* lengths, uint8_t* digests32_out, size_t n_msgs);

// Batched full-message SM3 hashing on CUDA with standard GB/T 32905 padding & 64-bit bit-length.
// Supports arbitrary and mixed message lengths (including 0, 1, 55, 56, 63, 64, 65, 1024, 8192+ bytes).
// - msgs:          concatenated host input buffer (may be nullptr if all lengths are 0)
// - offsets:       byte offset of message i in msgs (length n_msgs)
// - lengths:       byte length of message i (length n_msgs)
// - digests32_out: host output buffer of size n_msgs * 32 bytes
bool hash_messages_batch_cuda(const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* digests32_out, size_t n_msgs);

// Reusable-workspace asynchronous SM3 hashing on ws.native_stream() (caller synchronizes ws before reading digests32_out).
Status hash_messages_batch_async(GpuWorkspace& ws, const uint8_t* msgs, const size_t* offsets,
                                 const size_t* lengths, uint8_t* digests32_out, size_t n_msgs);

// Reusable-workspace synchronous SM3 hashing (synchronizes ONLY ws's stream).
Status hash_messages_batch(GpuWorkspace& ws, const uint8_t* msgs, const size_t* offsets,
                           const size_t* lengths, uint8_t* digests32_out, size_t n_msgs);

// ----------------------------------------------------------------------------
// SM3-HMAC (RFC 2104 / GB/T 15852.2 / GB/T 33560-2026 / RFC 8998)
// ----------------------------------------------------------------------------
// Precomputed inner (K0 ^ 0x36) and outer (K0 ^ 0x5c) SM3 compression states.
struct Sm3HmacKeyState {
    uint32_t ipad_iv[8];
    uint32_t opad_iv[8];
};

// Initialize SM3-HMAC key state from an arbitrary-length key (supports key_len == 0, <= 64, > 64).
Status sm3_hmac_init_key(Sm3HmacKeyState& st, const uint8_t* key, size_t key_len);

// Single-message CPU reference SM3-HMAC (always available, including CPU-only builds).
Status sm3_hmac_cpu(const uint8_t* key, size_t key_len,
                    const uint8_t* msg, size_t msg_len,
                    uint8_t mac32_out[32]);

// Batched CPU SM3-HMAC with a shared key across n_msgs arbitrary/mixed-length messages.
Status hmac_messages_batch_cpu(const uint8_t* key, size_t key_len,
                               const uint8_t* msgs, const size_t* offsets,
                               const size_t* lengths, uint8_t* macs32_out, size_t n_msgs);

// Batched CPU SM3-HMAC with per-message independent keys (arbitrary/mixed key and message lengths).
Status hmac_multi_key_batch_cpu(const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                uint8_t* macs32_out, size_t n_msgs);

// Batched CUDA SM3-HMAC with a shared key (standalone default-stream synchronous helper).
bool hmac_messages_batch_cuda(const uint8_t* key, size_t key_len,
                              const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* macs32_out, size_t n_msgs);

// Batched CUDA SM3-HMAC with per-message independent keys (standalone default-stream sync helper).
bool hmac_multi_key_batch_cuda(const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                               const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                               uint8_t* macs32_out, size_t n_msgs);

// Reusable-workspace asynchronous SM3-HMAC with a shared key (caller synchronizes ws before reading macs32_out).
Status hmac_messages_batch_async(GpuWorkspace& ws, const uint8_t* key, size_t key_len,
                                 const uint8_t* msgs, const size_t* offsets,
                                 const size_t* lengths, uint8_t* macs32_out, size_t n_msgs);

// Reusable-workspace synchronous SM3-HMAC with a shared key (synchronizes ONLY ws's stream).
Status hmac_messages_batch(GpuWorkspace& ws, const uint8_t* key, size_t key_len,
                           const uint8_t* msgs, const size_t* offsets,
                           const size_t* lengths, uint8_t* macs32_out, size_t n_msgs);

// Reusable-workspace asynchronous SM3-HMAC with per-message independent keys (keys scrubbed in secret arena).
Status hmac_multi_key_batch_async(GpuWorkspace& ws,
                                  const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                                  const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                  uint8_t* macs32_out, size_t n_msgs);

// Reusable-workspace synchronous SM3-HMAC with per-message independent keys.
Status hmac_multi_key_batch(GpuWorkspace& ws,
                            const uint8_t* keys, const size_t* key_offsets, const size_t* key_lengths,
                            const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                            uint8_t* macs32_out, size_t n_msgs);

} // namespace sm3
} // namespace guomi
