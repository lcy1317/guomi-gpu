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

} // namespace sm3
} // namespace guomi
