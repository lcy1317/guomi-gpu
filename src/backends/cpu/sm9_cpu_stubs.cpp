#include "core/backend_features.h"
#include "guomi_gpu/sm9.h"

namespace guomi {
namespace sm9 {

#ifndef GUOMI_HAS_ACCELERATOR
bool sm9_h1_batch_cuda(const uint8_t*, const size_t*, const size_t*, uint8_t, uint8_t*, size_t n) { return n == 0; }
bool sm9_ibs_master_pubkey_cuda(const uint8_t[32], uint8_t[129]) { return false; }
bool sm9_ibs_keygen_batch_cuda(const uint8_t[32], const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n) { return n == 0; }
bool sm9_ibs_sign_batch_cuda(const uint8_t[129], const uint8_t*, const uint8_t*, const size_t*, const size_t*, uint8_t*, uint8_t*, size_t n, const uint8_t*) { return n == 0; }
bool sm9_ibs_verify_batch_cuda(const uint8_t[129], const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const uint8_t*, uint8_t*, size_t n) { return n == 0; }
bool sm9_ibe_master_pubkey_cuda(const uint8_t[32], uint8_t[65]) { return false; }
bool sm9_ibe_keygen_batch_cuda(const uint8_t[32], const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n) { return n == 0; }
bool sm9_ibe_kem_encap_batch_cuda(const uint8_t[65], const uint8_t*, const size_t*, const size_t*, size_t, uint8_t*, uint8_t*, size_t n, const uint8_t*) { return n == 0; }
bool sm9_ibe_kem_decap_batch_cuda(const uint8_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, size_t, uint8_t*, size_t n) { return n == 0; }
bool sm9_ka_keygen_batch_cuda(const uint8_t[32], const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n) { return n == 0; }
bool sm9_ka_msg_exchange_batch_cuda(const uint8_t[65], const uint8_t*, const size_t*, const size_t*, const uint8_t*, uint8_t*, size_t n) { return n == 0; }
bool sm9_ka_session_key_batch_cuda(bool, const uint8_t[65], const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, size_t, uint8_t*, size_t n) { return n == 0; }

Status h1_batch(GpuWorkspace&, const uint8_t*, const size_t*, const size_t*, uint8_t, uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status ibs_sign_batch(GpuWorkspace&, const uint8_t[129], const uint8_t*, const uint8_t*, const size_t*, const size_t*, uint8_t*, uint8_t*, size_t n, const uint8_t*) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status ibs_verify_batch_async(GpuWorkspace&, const uint8_t[129], const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const uint8_t*, uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status ibs_verify_batch(GpuWorkspace&, const uint8_t[129], const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const uint8_t*, uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status ibe_kem_encap_batch(GpuWorkspace&, const uint8_t[65], const uint8_t*, const size_t*, const size_t*, size_t, uint8_t*, uint8_t*, size_t n, const uint8_t*) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status ibe_kem_decap_batch(GpuWorkspace&, const uint8_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, size_t, uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
#endif

} // namespace sm9
} // namespace guomi
