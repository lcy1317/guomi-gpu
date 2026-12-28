#ifndef OPENSMX_C_H
#define OPENSMX_C_H

#include <stddef.h>
#include <stdint.h>

#define OPENSMX_C_ABI_VERSION 1
#define OPENSMX_C_VERSION_MAJOR 15
#define OPENSMX_C_VERSION_MINOR 0
#define OPENSMX_C_VERSION_PATCH 0

#if defined(_WIN32)
  #if defined(OPENSMX_C_BUILDING_SHARED)
    #define OPENSMX_API __declspec(dllexport)
  #elif defined(OPENSMX_C_USING_SHARED)
    #define OPENSMX_API __declspec(dllimport)
  #else
    #define OPENSMX_API
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define OPENSMX_API __attribute__((visibility("default")))
#else
  #define OPENSMX_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum opensmx_status_t {
    OPENSMX_OK                = 0,
    OPENSMX_ERR_INVALID_ARG   = 1,
    OPENSMX_ERR_OVERFLOW      = 2,
    OPENSMX_ERR_NOT_AVAILABLE = 3,
    OPENSMX_ERR_OUT_OF_MEMORY = 4,
    OPENSMX_ERR_CUDA_RUNTIME  = 5,
    OPENSMX_ERR_RNG_FAILED    = 6,
    OPENSMX_ERR_VERIFY_FAILED = 7,
    OPENSMX_ERR_IO            = 8,
    OPENSMX_ERR_BUSY          = 9,
    OPENSMX_ERR_NOT_SUPPORTED = 10
} opensmx_status_t;

typedef enum opensmx_verify_code_t {
    OPENSMX_VERIFY_INVALID_SIG    = 0,
    OPENSMX_VERIFY_VALID          = 1,
    OPENSMX_VERIFY_INVALID_DER    = 2,
    OPENSMX_VERIFY_INVALID_PUBKEY = 3
} opensmx_verify_code_t;

typedef enum opensmx_backend_t {
    OPENSMX_BACKEND_AUTO   = 0,
    OPENSMX_BACKEND_CUDA   = 1,
    OPENSMX_BACKEND_OPENCL = 2,
    OPENSMX_BACKEND_KUDA   = 3,
    OPENSMX_BACKEND_CPU    = 4,
    OPENSMX_BACKEND_CANN   = 5,
    OPENSMX_BACKEND_MACA   = 6
} opensmx_backend_t;

typedef enum opensmx_op_kind_t {
    OPENSMX_OP_SM3_HASH       = 0,
    OPENSMX_OP_SM4_CTR        = 1,
    OPENSMX_OP_SM4_ECB        = 2,
    OPENSMX_OP_SM2_SIGN       = 3,
    OPENSMX_OP_SM2_VERIFY     = 4,
    OPENSMX_OP_SM9_IBS_SIGN   = 5,
    OPENSMX_OP_SM9_IBS_VERIFY = 6,
    OPENSMX_OP_SM9_IBE_ENCAP  = 7,
    OPENSMX_OP_SM9_IBE_DECAP  = 8,
    OPENSMX_OP_SM3_HMAC       = 9,
    OPENSMX_OP_SM4_GCM        = 10
} opensmx_op_kind_t;

typedef enum opensmx_ctr_mode_t {
    OPENSMX_SM4_CTR128 = 0,
    OPENSMX_SM4_CTR32  = 1
} opensmx_ctr_mode_t;

typedef struct opensmx_device_info_t {
    char     name[128];
    int32_t  compute_major;
    int32_t  compute_minor;
    int32_t  sm_count;
    int32_t  l2_cache_bytes;
    uint64_t global_mem_bytes;
    int32_t  available;
} opensmx_device_info_t;

typedef struct opensmx_workspace_stats_t {
    size_t peak_device_bytes;
    size_t current_device_bytes;
    size_t peak_host_bytes;
    size_t current_host_bytes;
    size_t alloc_count;
    size_t reuse_hits;
    size_t sm9_mpk_cache_hits;
    size_t sm9_mpk_cache_misses;
} opensmx_workspace_stats_t;

typedef struct opensmx_dispatch_constraints_t {
    double            max_p95_us;
    double            estimated_queue_wait_us;
    opensmx_backend_t force_backend;
} opensmx_dispatch_constraints_t;

typedef struct opensmx_dispatch_decision_t {
    opensmx_backend_t backend;
    int32_t           meets_budget;
    double            estimated_p50_us;
    double            estimated_p95_us;
    size_t            threshold_batch;
    char              reason[128];
} opensmx_dispatch_decision_t;

typedef struct opensmx_sm4_ctr_state_t {
    uint8_t  key[16];
    uint8_t  ctr[16];
    uint8_t  ks_buf[16];
    uint32_t ks_used;
    uint64_t blocks_processed;
    int32_t  mode;
    uint8_t  ctr128_wrapped;
    uint8_t  reserved[7];
} opensmx_sm4_ctr_state_t;

typedef struct opensmx_workspace_t  opensmx_workspace_t;
typedef struct opensmx_dispatcher_t opensmx_dispatcher_t;

/* -------------------------------------------------------------------------- */
/* Version, capability & device discovery                                     */
/* -------------------------------------------------------------------------- */
OPENSMX_API int32_t     opensmx_abi_version(void);
OPENSMX_API const char* opensmx_version_string(void);
OPENSMX_API const char* opensmx_status_string(opensmx_status_t status);
/* Returns 1 for a compiled component named "core", "c_api", "cuda", "maca",
 * "cann", "sm2", "sm3", "sm4", or "sm9". */
OPENSMX_API int32_t     opensmx_has_component(const char* component_name);
/* This legacy entry point queries the accelerator selected at build time.
 * On a CPU-only build or when no device is present, available is zero. */
OPENSMX_API opensmx_status_t opensmx_query_cuda_device(opensmx_device_info_t* out_info);

/* -------------------------------------------------------------------------- */
/* Reusable GPU Workspace & Asynchronous Stream Execution                     */
/* -------------------------------------------------------------------------- */
OPENSMX_API opensmx_status_t opensmx_workspace_create(opensmx_workspace_t** out_ws);
/* Accepts the active runtime's native stream. Ownership stays with the caller. */
OPENSMX_API opensmx_status_t opensmx_workspace_create_with_stream(void* cuda_stream,
                                                                  opensmx_workspace_t** out_ws);
OPENSMX_API void             opensmx_workspace_destroy(opensmx_workspace_t* ws);
OPENSMX_API opensmx_status_t opensmx_workspace_sync(opensmx_workspace_t* ws);
OPENSMX_API opensmx_status_t opensmx_workspace_query_ready(const opensmx_workspace_t* ws);
OPENSMX_API void             opensmx_workspace_reset(opensmx_workspace_t* ws);
OPENSMX_API void             opensmx_workspace_release(opensmx_workspace_t* ws);
OPENSMX_API opensmx_status_t opensmx_workspace_get_stats(const opensmx_workspace_t* ws,
                                                         opensmx_workspace_stats_t* out_stats);

/* -------------------------------------------------------------------------- */
/* Per-Machine Calibrated CPU/GPU Dynamic Dispatcher                          */
/* -------------------------------------------------------------------------- */
OPENSMX_API opensmx_status_t opensmx_dispatcher_create(opensmx_dispatcher_t** out_disp);
OPENSMX_API void             opensmx_dispatcher_destroy(opensmx_dispatcher_t* disp);
OPENSMX_API opensmx_status_t opensmx_dispatcher_load_json(opensmx_dispatcher_t* disp, const char* path);
OPENSMX_API opensmx_status_t opensmx_dispatcher_save_json(const opensmx_dispatcher_t* disp, const char* path);
OPENSMX_API opensmx_status_t opensmx_dispatcher_import_paired_sm3_csv(opensmx_dispatcher_t* disp,
                                                                      const char* csv_path,
                                                                      size_t msg_bytes);
OPENSMX_API opensmx_status_t opensmx_dispatcher_calibrate_sm3(opensmx_dispatcher_t* disp,
                                                              opensmx_workspace_t* ws,
                                                              size_t msg_bytes,
                                                              int32_t reps);
OPENSMX_API opensmx_status_t opensmx_dispatcher_calibrate_sm3_hmac(opensmx_dispatcher_t* disp,
                                                                   opensmx_workspace_t* ws,
                                                                   size_t msg_bytes,
                                                                   int32_t reps);
OPENSMX_API opensmx_status_t opensmx_dispatcher_calibrate_sm4(opensmx_dispatcher_t* disp,
                                                              opensmx_workspace_t* ws,
                                                              opensmx_op_kind_t mode,
                                                              int32_t reps);
OPENSMX_API opensmx_status_t opensmx_dispatcher_select(const opensmx_dispatcher_t* disp,
                                                       opensmx_op_kind_t op,
                                                       size_t batch_size,
                                                       size_t total_payload_bytes,
                                                       const opensmx_dispatch_constraints_t* constraints,
                                                       opensmx_dispatch_decision_t* out_decision);
OPENSMX_API size_t           opensmx_dispatcher_recommend_max_batch(const opensmx_dispatcher_t* disp,
                                                                    opensmx_op_kind_t op,
                                                                    double max_p95_us,
                                                                    double queue_wait_us);
OPENSMX_API opensmx_status_t opensmx_dispatcher_sm3_hash_batch(const opensmx_dispatcher_t* disp,
                                                               opensmx_workspace_t* ws,
                                                               const uint8_t* msgs,
                                                               const size_t* offsets,
                                                               const size_t* lengths,
                                                               uint8_t* digests32_out,
                                                               size_t n_msgs,
                                                               const opensmx_dispatch_constraints_t* constraints,
                                                               opensmx_dispatch_decision_t* out_decision);
OPENSMX_API opensmx_status_t opensmx_dispatcher_sm3_hmac_batch(const opensmx_dispatcher_t* disp,
                                                               opensmx_workspace_t* ws,
                                                               const uint8_t* key,
                                                               size_t key_len,
                                                               const uint8_t* msgs,
                                                               const size_t* offsets,
                                                               const size_t* lengths,
                                                               uint8_t* macs32_out,
                                                               size_t n_msgs,
                                                               const opensmx_dispatch_constraints_t* constraints,
                                                               opensmx_dispatch_decision_t* out_decision);
OPENSMX_API opensmx_status_t opensmx_dispatcher_sm4_ctr_crypt(const opensmx_dispatcher_t* disp,
                                                              opensmx_workspace_t* ws,
                                                              opensmx_sm4_ctr_state_t* state,
                                                              const uint8_t* in,
                                                              uint8_t* out,
                                                              size_t len_bytes,
                                                              int32_t allow_ctr32_wrap,
                                                              const opensmx_dispatch_constraints_t* constraints,
                                                              opensmx_dispatch_decision_t* out_decision);
OPENSMX_API opensmx_status_t opensmx_dispatcher_sm4_ecb_crypt(const opensmx_dispatcher_t* disp,
                                                              opensmx_workspace_t* ws,
                                                              const uint8_t key[16],
                                                              const uint8_t* in,
                                                              uint8_t* out,
                                                              size_t len_bytes,
                                                              int32_t decrypt,
                                                              const opensmx_dispatch_constraints_t* constraints,
                                                              opensmx_dispatch_decision_t* out_decision);
OPENSMX_API opensmx_status_t opensmx_dispatcher_sm4_gcm_encrypt(const opensmx_dispatcher_t* disp,
                                                                opensmx_workspace_t* ws,
                                                                const uint8_t key[16],
                                                                const uint8_t* iv,
                                                                size_t iv_len,
                                                                const uint8_t* aad,
                                                                size_t aad_len,
                                                                const uint8_t* pt,
                                                                uint8_t* ct_out,
                                                                size_t len_bytes,
                                                                uint8_t* tag_out,
                                                                size_t tag_len,
                                                                const opensmx_dispatch_constraints_t* constraints,
                                                                opensmx_dispatch_decision_t* out_decision);
OPENSMX_API opensmx_status_t opensmx_dispatcher_sm4_gcm_decrypt(const opensmx_dispatcher_t* disp,
                                                                opensmx_workspace_t* ws,
                                                                const uint8_t key[16],
                                                                const uint8_t* iv,
                                                                size_t iv_len,
                                                                const uint8_t* aad,
                                                                size_t aad_len,
                                                                const uint8_t* ct,
                                                                uint8_t* pt_out,
                                                                size_t len_bytes,
                                                                const uint8_t* tag,
                                                                size_t tag_len,
                                                                const opensmx_dispatch_constraints_t* constraints,
                                                                opensmx_dispatch_decision_t* out_decision);

/* -------------------------------------------------------------------------- */
/* SM3 & SM3-HMAC (GB/T 32905 / RFC 2104 / GB/T 15852.2 / GB/T 33560-2026)    */
/* -------------------------------------------------------------------------- */
OPENSMX_API opensmx_status_t opensmx_sm3_cpu(const uint8_t* msg, size_t len, uint8_t digest32_out[32]);
OPENSMX_API opensmx_status_t opensmx_sm3_hash_batch(opensmx_workspace_t* ws,
                                                    const uint8_t* msgs,
                                                    const size_t* offsets,
                                                    const size_t* lengths,
                                                    uint8_t* digests32_out,
                                                    size_t n_msgs);
OPENSMX_API opensmx_status_t opensmx_sm3_hash_batch_async(opensmx_workspace_t* ws,
                                                          const uint8_t* msgs,
                                                          const size_t* offsets,
                                                          const size_t* lengths,
                                                          uint8_t* digests32_out,
                                                          size_t n_msgs);
OPENSMX_API opensmx_status_t opensmx_sm3_hmac_cpu(const uint8_t* key,
                                                  size_t key_len,
                                                  const uint8_t* msg,
                                                  size_t msg_len,
                                                  uint8_t mac32_out[32]);
OPENSMX_API opensmx_status_t opensmx_sm3_hmac_batch(opensmx_workspace_t* ws,
                                                    const uint8_t* key,
                                                    size_t key_len,
                                                    const uint8_t* msgs,
                                                    const size_t* offsets,
                                                    const size_t* lengths,
                                                    uint8_t* macs32_out,
                                                    size_t n_msgs);
OPENSMX_API opensmx_status_t opensmx_sm3_hmac_batch_async(opensmx_workspace_t* ws,
                                                          const uint8_t* key,
                                                          size_t key_len,
                                                          const uint8_t* msgs,
                                                          const size_t* offsets,
                                                          const size_t* lengths,
                                                          uint8_t* macs32_out,
                                                          size_t n_msgs);
OPENSMX_API opensmx_status_t opensmx_sm3_hmac_multi_key_batch(opensmx_workspace_t* ws,
                                                              const uint8_t* keys,
                                                              const size_t* key_offsets,
                                                              const size_t* key_lengths,
                                                              const uint8_t* msgs,
                                                              const size_t* msg_offsets,
                                                              const size_t* msg_lengths,
                                                              uint8_t* macs32_out,
                                                              size_t n_msgs);
OPENSMX_API opensmx_status_t opensmx_sm3_hmac_multi_key_batch_async(opensmx_workspace_t* ws,
                                                                    const uint8_t* keys,
                                                                    const size_t* key_offsets,
                                                                    const size_t* key_lengths,
                                                                    const uint8_t* msgs,
                                                                    const size_t* msg_offsets,
                                                                    const size_t* msg_lengths,
                                                                    uint8_t* macs32_out,
                                                                    size_t n_msgs);

/* -------------------------------------------------------------------------- */
/* SM4 & SM4-GCM (GB/T 32907 / GB/T 17964-2021 / SP 800-38D / RFC 8998)       */
/* -------------------------------------------------------------------------- */
OPENSMX_API opensmx_status_t opensmx_sm4_ctr_init(opensmx_sm4_ctr_state_t* state,
                                                  const uint8_t key[16],
                                                  const uint8_t iv[16],
                                                  opensmx_ctr_mode_t mode);
OPENSMX_API opensmx_status_t opensmx_sm4_ctr_crypt(opensmx_workspace_t* ws,
                                                   opensmx_sm4_ctr_state_t* state,
                                                   const uint8_t* in,
                                                   uint8_t* out,
                                                   size_t len_bytes,
                                                   int32_t allow_ctr32_wrap);
OPENSMX_API opensmx_status_t opensmx_sm4_ecb_crypt(opensmx_workspace_t* ws,
                                                   const uint8_t key[16],
                                                   const uint8_t* in,
                                                   uint8_t* out,
                                                   size_t len_bytes,
                                                   int32_t decrypt);
OPENSMX_API opensmx_status_t opensmx_sm4_ecb_crypt_async(opensmx_workspace_t* ws,
                                                         const uint8_t key[16],
                                                         const uint8_t* in,
                                                         uint8_t* out,
                                                         size_t len_bytes,
                                                         int32_t decrypt);
OPENSMX_API opensmx_status_t opensmx_sm4_gcm_encrypt_cpu(const uint8_t key[16],
                                                         const uint8_t* iv,
                                                         size_t iv_len,
                                                         const uint8_t* aad,
                                                         size_t aad_len,
                                                         const uint8_t* pt,
                                                         uint8_t* ct_out,
                                                         size_t len_bytes,
                                                         uint8_t* tag_out,
                                                         size_t tag_len);
OPENSMX_API opensmx_status_t opensmx_sm4_gcm_decrypt_cpu(const uint8_t key[16],
                                                         const uint8_t* iv,
                                                         size_t iv_len,
                                                         const uint8_t* aad,
                                                         size_t aad_len,
                                                         const uint8_t* ct,
                                                         uint8_t* pt_out,
                                                         size_t len_bytes,
                                                         const uint8_t* tag,
                                                         size_t tag_len);
OPENSMX_API opensmx_status_t opensmx_sm4_gcm_encrypt(opensmx_workspace_t* ws,
                                                     const uint8_t key[16],
                                                     const uint8_t* iv,
                                                     size_t iv_len,
                                                     const uint8_t* aad,
                                                     size_t aad_len,
                                                     const uint8_t* pt,
                                                     uint8_t* ct_out,
                                                     size_t len_bytes,
                                                     uint8_t* tag_out,
                                                     size_t tag_len);
OPENSMX_API opensmx_status_t opensmx_sm4_gcm_decrypt(opensmx_workspace_t* ws,
                                                     const uint8_t key[16],
                                                     const uint8_t* iv,
                                                     size_t iv_len,
                                                     const uint8_t* aad,
                                                     size_t aad_len,
                                                     const uint8_t* ct,
                                                     uint8_t* pt_out,
                                                     size_t len_bytes,
                                                     const uint8_t* tag,
                                                     size_t tag_len);
OPENSMX_API opensmx_status_t opensmx_sm4_gcm_encrypt_batch(opensmx_workspace_t* ws,
                                                           const uint8_t* keys16,
                                                           const uint8_t* ivs12,
                                                           const uint8_t* aads,
                                                           const size_t* aad_offsets,
                                                           const size_t* aad_lengths,
                                                           const uint8_t* pts,
                                                           uint8_t* cts_out,
                                                           const size_t* msg_offsets,
                                                           const size_t* msg_lengths,
                                                           uint8_t* tags_out,
                                                           size_t tag_len,
                                                           size_t n_msgs);
OPENSMX_API opensmx_status_t opensmx_sm4_gcm_decrypt_batch(opensmx_workspace_t* ws,
                                                           const uint8_t* keys16,
                                                           const uint8_t* ivs12,
                                                           const uint8_t* aads,
                                                           const size_t* aad_offsets,
                                                           const size_t* aad_lengths,
                                                           const uint8_t* cts,
                                                           uint8_t* pts_out,
                                                           const size_t* msg_offsets,
                                                           const size_t* msg_lengths,
                                                           const uint8_t* tags,
                                                           size_t tag_len,
                                                           uint8_t* valid_out,
                                                           size_t n_msgs);

/* -------------------------------------------------------------------------- */
/* SM2 (GB/T 32918.2 / ITU-T X.690 DER)                                       */
/* -------------------------------------------------------------------------- */
OPENSMX_API opensmx_status_t opensmx_sm2_compute_za_cpu(const uint8_t pubkey64[64],
                                                        const uint8_t* id, size_t id_len,
                                                        uint8_t za32_out[32]);
OPENSMX_API opensmx_status_t opensmx_sm2_compute_msg_digest_cpu(const uint8_t pubkey64[64],
                                                                const uint8_t* id, size_t id_len,
                                                                const uint8_t* msg, size_t msg_len,
                                                                uint8_t digest32_out[32]);
OPENSMX_API opensmx_status_t opensmx_sm2_sig_raw_to_der_cpu(const uint8_t sig64[64],
                                                            uint8_t* der_out,
                                                            size_t* der_len_io);
OPENSMX_API opensmx_status_t opensmx_sm2_sig_der_to_raw_cpu(const uint8_t* der,
                                                            size_t der_len,
                                                            uint8_t sig64_out[64]);
OPENSMX_API opensmx_status_t opensmx_sm2_pubkey_from_privkey(opensmx_workspace_t* ws,
                                                             const uint8_t* privkeys32,
                                                             uint8_t* pubkeys64_out,
                                                             size_t n);
OPENSMX_API opensmx_status_t opensmx_sm2_sign_messages_batch(opensmx_workspace_t* ws,
                                                             const uint8_t* privkeys32,
                                                             const uint8_t* pubkeys64,
                                                             const uint8_t* ids,
                                                             const size_t* id_offsets,
                                                             const size_t* id_lengths,
                                                             const uint8_t* msgs,
                                                             const size_t* msg_offsets,
                                                             const size_t* msg_lengths,
                                                             uint8_t* sigs64_out,
                                                             size_t n);
OPENSMX_API opensmx_status_t opensmx_sm2_verify_messages_batch(opensmx_workspace_t* ws,
                                                               const uint8_t* pubkeys64,
                                                               const uint8_t* ids,
                                                               const size_t* id_offsets,
                                                               const size_t* id_lengths,
                                                               const uint8_t* msgs,
                                                               const size_t* msg_offsets,
                                                               const size_t* msg_lengths,
                                                               const uint8_t* sigs64,
                                                               uint8_t* valid_out,
                                                               size_t n);
OPENSMX_API opensmx_status_t opensmx_sm2_verify_messages_batch_async(opensmx_workspace_t* ws,
                                                                     const uint8_t* pubkeys64,
                                                                     const uint8_t* ids,
                                                                     const size_t* id_offsets,
                                                                     const size_t* id_lengths,
                                                                     const uint8_t* msgs,
                                                                     const size_t* msg_offsets,
                                                                     const size_t* msg_lengths,
                                                                     const uint8_t* sigs64,
                                                                     uint8_t* valid_out,
                                                                     size_t n);
/* DER-to-bitmap SM2 verification: writes opensmx_verify_code_t per item (VALID=1, INVALID_SIG=0, INVALID_DER=2). */
OPENSMX_API opensmx_status_t opensmx_sm2_verify_der_messages_batch(opensmx_workspace_t* ws,
                                                                   const uint8_t* pubkeys64,
                                                                   const uint8_t* ids,
                                                                   const size_t* id_offsets,
                                                                   const size_t* id_lengths,
                                                                   const uint8_t* msgs,
                                                                   const size_t* msg_offsets,
                                                                   const size_t* msg_lengths,
                                                                   const uint8_t* ders,
                                                                   const size_t* der_offsets,
                                                                   const size_t* der_lengths,
                                                                   uint8_t* status_codes_out,
                                                                   size_t n);

/* -------------------------------------------------------------------------- */
/* SM9 (GB/T 38635.2)                                                         */
/* -------------------------------------------------------------------------- */
OPENSMX_API opensmx_status_t opensmx_sm9_h1_batch(opensmx_workspace_t* ws,
                                                  const uint8_t* ids,
                                                  const size_t* id_offsets,
                                                  const size_t* id_lengths,
                                                  uint8_t hid,
                                                  uint8_t* h1_32_out,
                                                  size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ibs_master_pubkey(const uint8_t ks32[32],
                                                           uint8_t ppubs129_out[129]);
OPENSMX_API opensmx_status_t opensmx_sm9_ibs_keygen_batch(const uint8_t ks32[32],
                                                          const uint8_t* ids,
                                                          const size_t* id_offsets,
                                                          const size_t* id_lengths,
                                                          uint8_t* dsa65_out,
                                                          size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ibs_sign_batch(opensmx_workspace_t* ws,
                                                        const uint8_t ppubs129[129],
                                                        const uint8_t* dsa65_list,
                                                        const uint8_t* msgs,
                                                        const size_t* msg_offsets,
                                                        const size_t* msg_lengths,
                                                        uint8_t* h32_out,
                                                        uint8_t* s65_out,
                                                        size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ibs_verify_batch(opensmx_workspace_t* ws,
                                                          const uint8_t ppubs129[129],
                                                          const uint8_t* ids,
                                                          const size_t* id_offsets,
                                                          const size_t* id_lengths,
                                                          const uint8_t* msgs,
                                                          const size_t* msg_offsets,
                                                          const size_t* msg_lengths,
                                                          const uint8_t* h32_list,
                                                          const uint8_t* s65_list,
                                                          uint8_t* valid_out,
                                                          size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ibs_verify_batch_async(opensmx_workspace_t* ws,
                                                                const uint8_t ppubs129[129],
                                                                const uint8_t* ids,
                                                                const size_t* id_offsets,
                                                                const size_t* id_lengths,
                                                                const uint8_t* msgs,
                                                                const size_t* msg_offsets,
                                                                const size_t* msg_lengths,
                                                                const uint8_t* h32_list,
                                                                const uint8_t* s65_list,
                                                                uint8_t* valid_out,
                                                                size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ibe_master_pubkey(const uint8_t ke32[32],
                                                           uint8_t ppube65_out[65]);
OPENSMX_API opensmx_status_t opensmx_sm9_ibe_keygen_batch(const uint8_t ke32[32],
                                                          const uint8_t* ids,
                                                          const size_t* id_offsets,
                                                          const size_t* id_lengths,
                                                          uint8_t* deb129_out,
                                                          size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ibe_kem_encap_batch(opensmx_workspace_t* ws,
                                                             const uint8_t ppube65[65],
                                                             const uint8_t* ids,
                                                             const size_t* id_offsets,
                                                             const size_t* id_lengths,
                                                             size_t klen,
                                                             uint8_t* c65_out,
                                                             uint8_t* key_out,
                                                             size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ibe_kem_decap_batch(opensmx_workspace_t* ws,
                                                             const uint8_t* deb129_list,
                                                             const uint8_t* ids,
                                                             const size_t* id_offsets,
                                                             const size_t* id_lengths,
                                                             const uint8_t* c65_list,
                                                             size_t klen,
                                                             uint8_t* key_out,
                                                             size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ka_keygen_batch(const uint8_t ke32[32],
                                                         const uint8_t* ids,
                                                         const size_t* id_offsets,
                                                         const size_t* id_lengths,
                                                         uint8_t* de129_out,
                                                         size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ka_msg_exchange_batch(const uint8_t ppube65[65],
                                                               const uint8_t* peer_ids,
                                                               const size_t* peer_id_offsets,
                                                               const size_t* peer_id_lengths,
                                                               const uint8_t* r32_list,
                                                               uint8_t* r_pt65_out,
                                                               size_t n);
OPENSMX_API opensmx_status_t opensmx_sm9_ka_session_key_batch(int32_t is_initiator,
                                                              const uint8_t ppube65[65],
                                                              const uint8_t* self_de129_list,
                                                              const uint8_t* self_r32_list,
                                                              const uint8_t* self_R65_list,
                                                              const uint8_t* peer_R65_list,
                                                              const uint8_t* self_ids,
                                                              const size_t* self_id_offsets,
                                                              const size_t* self_id_lengths,
                                                              const uint8_t* peer_ids,
                                                              const size_t* peer_id_offsets,
                                                              const size_t* peer_id_lengths,
                                                              size_t klen,
                                                              uint8_t* sk_out,
                                                              size_t n);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OPENSMX_C_H */
