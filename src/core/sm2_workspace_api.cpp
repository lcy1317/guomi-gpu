#include "guomi_gpu/sm2.h"
#include "guomi_gpu/workspace.h"

namespace guomi::sm2 {

// Standalone CANN and MACA calls use the same validation, dedicated stream,
// CSPRNG and secret-buffer lifecycle as the explicit workspace APIs.
bool sign_messages_batch_cuda(const uint8_t* privkeys32, const uint8_t* pubkeys64,
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              uint8_t* sigs64_out, size_t n) {
    if (n == 0) return true;
    GpuWorkspace ws(0);
    return sign_messages_batch(ws, privkeys32, pubkeys64, ids, id_offsets, id_lengths,
                               msgs, msg_offsets, msg_lengths, sigs64_out, n) == Status::Ok;
}

bool verify_messages_batch_cuda(const uint8_t* pubkeys64,
                                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    GpuWorkspace ws(0);
    return verify_messages_batch(ws, pubkeys64, ids, id_offsets, id_lengths,
                                 msgs, msg_offsets, msg_lengths, sigs64, valid_out, n) == Status::Ok;
}

} // namespace guomi::sm2
