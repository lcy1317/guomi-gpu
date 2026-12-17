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

// Verify GM/T 0002-2016 SM4 standard test vectors & CTR128/CTR32 boundary/streaming on CUDA
bool verify_sm4_cuda(bool verbose = true);

// Run SM4 CUDA benchmark suite (ECB & CTR separated; GCM not included)
void run_sm4_benchmark(int runs = 20);

// Unified peer API aliases
inline bool verify_cuda(bool verbose = true) { return verify_sm4_cuda(verbose); }
inline void run_benchmark(int runs = 20)     { run_sm4_benchmark(runs); }

} // namespace sm4
} // namespace guomi
