#include "guomi_gpu/guomi_all.h"
#include <cstdio>

namespace guomi {

#define GUOMI_DECL_BACKEND_APIS(NS) \
namespace NS { \
namespace sm2 { \
bool pubkey_from_privkey_cuda(const uint8_t*, uint8_t*, size_t); \
bool sign_digests_batch_cuda(const uint8_t*, const uint8_t*, uint8_t*, size_t, const uint8_t*); \
bool verify_digests_batch_cuda(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, size_t); \
bool sign_messages_batch_cuda(const uint8_t*, const uint8_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t); \
bool verify_messages_batch_cuda(const uint8_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, uint8_t*, size_t); \
bool verify_sm2_cuda(bool); \
void run_sm2_benchmark(int); \
} \
namespace sm3 { \
bool hash_messages_batch_cuda(const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t); \
bool verify_sm3_cuda(bool); \
void run_sm3_benchmark(int); \
} \
namespace sm4 { \
bool sm4_ctr_crypt_cuda(::guomi::sm4::Sm4CtrState&, const uint8_t*, uint8_t*, size_t, bool); \
bool sm4_ecb_crypt_cuda(const uint8_t[16], const uint8_t*, uint8_t*, size_t, bool); \
bool verify_sm4_cuda(bool); \
void run_sm4_benchmark(int); \
} \
namespace sm9 { \
bool sm9_h1_batch_cuda(const uint8_t*, const size_t*, const size_t*, uint8_t, uint8_t*, size_t); \
bool sm9_ibs_master_pubkey_cuda(const uint8_t[32], uint8_t[129]); \
bool sm9_ibs_keygen_batch_cuda(const uint8_t[32], const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t); \
bool sm9_ibs_sign_batch_cuda(const uint8_t[129], const uint8_t*, const uint8_t*, const size_t*, const size_t*, uint8_t*, uint8_t*, size_t, const uint8_t*); \
bool sm9_ibs_verify_batch_cuda(const uint8_t[129], const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const uint8_t*, uint8_t*, size_t); \
bool sm9_ibe_master_pubkey_cuda(const uint8_t[32], uint8_t[65]); \
bool sm9_ibe_keygen_batch_cuda(const uint8_t[32], const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t); \
bool sm9_ibe_kem_encap_batch_cuda(const uint8_t[65], const uint8_t*, const size_t*, const size_t*, size_t, uint8_t*, uint8_t*, size_t, const uint8_t*); \
bool sm9_ibe_kem_decap_batch_cuda(const uint8_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, size_t, uint8_t*, size_t); \
bool sm9_ka_keygen_batch_cuda(const uint8_t[32], const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t); \
bool sm9_ka_msg_exchange_batch_cuda(const uint8_t[65], const uint8_t*, const size_t*, const size_t*, const uint8_t*, uint8_t*, size_t); \
bool sm9_ka_session_key_batch_cuda(bool, const uint8_t[65], const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*, size_t, uint8_t*, size_t); \
bool verify_sm9_standard_vectors(bool); \
void run_sm9_full_benchmark(int); \
} \
}

#ifdef GUOMI_ENABLE_CUDA
GUOMI_DECL_BACKEND_APIS(cuda_impl)
#endif
#ifdef GUOMI_ENABLE_KUDA
GUOMI_DECL_BACKEND_APIS(kuda_impl)
#endif

#if defined(GUOMI_ENABLE_CUDA) && defined(GUOMI_ENABLE_KUDA)
static inline bool dispatch_use_kuda() {
    return BackendSelector::select_best() == BackendType::Kuda;
}
#define GUOMI_DISPATCH(CALL) return dispatch_use_kuda() ? kuda_impl::CALL : cuda_impl::CALL
#define GUOMI_DISPATCH_VOID(CALL) do { if (dispatch_use_kuda()) kuda_impl::CALL; else cuda_impl::CALL; } while (0)
#elif defined(GUOMI_ENABLE_KUDA)
#define GUOMI_DISPATCH(CALL) return kuda_impl::CALL
#define GUOMI_DISPATCH_VOID(CALL) kuda_impl::CALL
#elif defined(GUOMI_ENABLE_CUDA)
#define GUOMI_DISPATCH(CALL) return cuda_impl::CALL
#define GUOMI_DISPATCH_VOID(CALL) cuda_impl::CALL
#else
#define GUOMI_DISPATCH(CALL) return false
#define GUOMI_DISPATCH_VOID(CALL) do { fprintf(stderr, "ERROR: No GPU backend compiled in.\n"); } while (0)
#endif

namespace sm2 {

bool pubkey_from_privkey_cuda(const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n) {
    GUOMI_DISPATCH(sm2::pubkey_from_privkey_cuda(privkeys32, pubkeys64_out, n));
}
bool sign_digests_batch_cuda(const uint8_t* privkeys32, const uint8_t* digests32,
                             uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32) {
    GUOMI_DISPATCH(sm2::sign_digests_batch_cuda(privkeys32, digests32, sigs64_out, n, optional_k32));
}
bool verify_digests_batch_cuda(const uint8_t* pubkeys64, const uint8_t* digests32,
                               const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    GUOMI_DISPATCH(sm2::verify_digests_batch_cuda(pubkeys64, digests32, sigs64, valid_out, n));
}
bool sign_messages_batch_cuda(const uint8_t* privkeys32, const uint8_t* pubkeys64,
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              uint8_t* sigs64_out, size_t n) {
    GUOMI_DISPATCH(sm2::sign_messages_batch_cuda(privkeys32, pubkeys64, ids, id_offsets, id_lengths,
                                                 msgs, msg_offsets, msg_lengths, sigs64_out, n));
}
bool verify_messages_batch_cuda(const uint8_t* pubkeys64,
                                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    GUOMI_DISPATCH(sm2::verify_messages_batch_cuda(pubkeys64, ids, id_offsets, id_lengths,
                                                   msgs, msg_offsets, msg_lengths, sigs64, valid_out, n));
}
bool verify_sm2_cuda(bool verbose) {
    GUOMI_DISPATCH(sm2::verify_sm2_cuda(verbose));
}
void run_sm2_benchmark(int runs) {
    GUOMI_DISPATCH_VOID(sm2::run_sm2_benchmark(runs));
}

} // namespace sm2

namespace sm3 {

bool hash_messages_batch_cuda(const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    GUOMI_DISPATCH(sm3::hash_messages_batch_cuda(msgs, offsets, lengths, digests32_out, n_msgs));
}
bool verify_sm3_cuda(bool verbose) {
    GUOMI_DISPATCH(sm3::verify_sm3_cuda(verbose));
}
void run_sm3_benchmark(int runs) {
    GUOMI_DISPATCH_VOID(sm3::run_sm3_benchmark(runs));
}

} // namespace sm3

namespace sm4 {

bool sm4_ctr_crypt_cuda(Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool allow_ctr32_wrap) {
    GUOMI_DISPATCH(sm4::sm4_ctr_crypt_cuda(st, in, out, len_bytes, allow_ctr32_wrap));
}
bool sm4_ecb_crypt_cuda(const uint8_t key[16], const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool decrypt) {
    GUOMI_DISPATCH(sm4::sm4_ecb_crypt_cuda(key, in, out, len_bytes, decrypt));
}
bool verify_sm4_cuda(bool verbose) {
    GUOMI_DISPATCH(sm4::verify_sm4_cuda(verbose));
}
void run_sm4_benchmark(int runs) {
    GUOMI_DISPATCH_VOID(sm4::run_sm4_benchmark(runs));
}

} // namespace sm4

namespace sm9 {

bool sm9_h1_batch_cuda(const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                       uint8_t hid, uint8_t* h1_32_out, size_t n) {
    GUOMI_DISPATCH(sm9::sm9_h1_batch_cuda(ids, id_offsets, id_lengths, hid, h1_32_out, n));
}
bool sm9_ibs_master_pubkey_cuda(const uint8_t ks32[32], uint8_t ppubs129_out[129]) {
    GUOMI_DISPATCH(sm9::sm9_ibs_master_pubkey_cuda(ks32, ppubs129_out));
}
bool sm9_ibs_keygen_batch_cuda(const uint8_t ks32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* dsa65_out, size_t n) {
    GUOMI_DISPATCH(sm9::sm9_ibs_keygen_batch_cuda(ks32, ids, id_offsets, id_lengths, dsa65_out, n));
}
bool sm9_ibs_sign_batch_cuda(const uint8_t ppubs129[129], const uint8_t* dsa65_list,
                             const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                             uint8_t* h32_out, uint8_t* s65_out, size_t n,
                             const uint8_t* optional_r32) {
    GUOMI_DISPATCH(sm9::sm9_ibs_sign_batch_cuda(ppubs129, dsa65_list, msgs, msg_offsets, msg_lengths,
                                                h32_out, s65_out, n, optional_r32));
}
bool sm9_ibs_verify_batch_cuda(const uint8_t ppubs129[129],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                               const uint8_t* h32_list, const uint8_t* s65_list,
                               uint8_t* valid_out, size_t n) {
    GUOMI_DISPATCH(sm9::sm9_ibs_verify_batch_cuda(ppubs129, ids, id_offsets, id_lengths,
                                                  msgs, msg_offsets, msg_lengths, h32_list, s65_list, valid_out, n));
}
bool sm9_ibe_master_pubkey_cuda(const uint8_t ke32[32], uint8_t ppube65_out[65]) {
    GUOMI_DISPATCH(sm9::sm9_ibe_master_pubkey_cuda(ke32, ppube65_out));
}
bool sm9_ibe_keygen_batch_cuda(const uint8_t ke32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* deb129_out, size_t n) {
    GUOMI_DISPATCH(sm9::sm9_ibe_keygen_batch_cuda(ke32, ids, id_offsets, id_lengths, deb129_out, n));
}
bool sm9_ibe_kem_encap_batch_cuda(const uint8_t ppube65[65],
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  size_t klen, uint8_t* c65_out, uint8_t* key_out, size_t n,
                                  const uint8_t* optional_r32) {
    GUOMI_DISPATCH(sm9::sm9_ibe_kem_encap_batch_cuda(ppube65, ids, id_offsets, id_lengths,
                                                     klen, c65_out, key_out, n, optional_r32));
}
bool sm9_ibe_kem_decap_batch_cuda(const uint8_t* deb129_list,
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  const uint8_t* c65_list, size_t klen, uint8_t* key_out, size_t n) {
    GUOMI_DISPATCH(sm9::sm9_ibe_kem_decap_batch_cuda(deb129_list, ids, id_offsets, id_lengths,
                                                     c65_list, klen, key_out, n));
}
bool sm9_ka_keygen_batch_cuda(const uint8_t ke32[32],
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              uint8_t* de129_out, size_t n) {
    GUOMI_DISPATCH(sm9::sm9_ka_keygen_batch_cuda(ke32, ids, id_offsets, id_lengths, de129_out, n));
}
bool sm9_ka_msg_exchange_batch_cuda(const uint8_t ppube65[65],
                                    const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                    const uint8_t* r32_list, uint8_t* r_pt65_out, size_t n) {
    GUOMI_DISPATCH(sm9::sm9_ka_msg_exchange_batch_cuda(ppube65, peer_ids, peer_id_offsets, peer_id_lengths,
                                                       r32_list, r_pt65_out, n));
}
bool sm9_ka_session_key_batch_cuda(bool is_initiator, const uint8_t ppube65[65],
                                   const uint8_t* self_de129_list, const uint8_t* self_r32_list,
                                   const uint8_t* self_R65_list, const uint8_t* peer_R65_list,
                                   const uint8_t* self_ids, const size_t* self_id_offsets, const size_t* self_id_lengths,
                                   const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                   size_t klen, uint8_t* sk_out, size_t n) {
    GUOMI_DISPATCH(sm9::sm9_ka_session_key_batch_cuda(is_initiator, ppube65, self_de129_list, self_r32_list,
                                                      self_R65_list, peer_R65_list,
                                                      self_ids, self_id_offsets, self_id_lengths,
                                                      peer_ids, peer_id_offsets, peer_id_lengths,
                                                      klen, sk_out, n));
}
bool verify_sm9_standard_vectors(bool verbose) {
    GUOMI_DISPATCH(sm9::verify_sm9_standard_vectors(verbose));
}
void run_sm9_full_benchmark(int runs) {
    GUOMI_DISPATCH_VOID(sm9::run_sm9_full_benchmark(runs));
}

} // namespace sm9

} // namespace guomi
