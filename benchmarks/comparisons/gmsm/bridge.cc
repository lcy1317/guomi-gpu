#include "bridge.h"
#include <guomi_gpu/sm4.h>
#include <random>

// Match the GmSSL comparison input stream byte-for-byte, including the IV prefix
// that the caller will overwrite with a different value for each round.
void prepare_inputs(int seed, size_t batch, size_t bytes, uint8_t *keys,
                    uint8_t *ivs, uint8_t *aad, uint8_t *msg) {
    std::mt19937 gen(93217 + seed);
    auto fill = [&](uint8_t *p, size_t width) {
        for (size_t i = 0; i < batch * width; ++i) p[i] = gen() & 255;
    };
    fill(keys, 16);
    fill(ivs, 12);
    fill(aad, 13);
    fill(msg, bytes);
}

int encrypt_opensmx(size_t batch, size_t bytes, const uint8_t *keys, const uint8_t *ivs,
                    const uint8_t *aad, const size_t *ao, const size_t *al,
                    const uint8_t *msg, const size_t *mo, const size_t *ml,
                    uint8_t *ct, uint8_t *tags) {
    using namespace guomi::sm4;
    if (batch == 1)
        return sm4_gcm_encrypt_cuda(keys, ivs, 12, aad, 13, msg, ct, bytes, tags, 16);
    return sm4_gcm_encrypt_batch_cuda(keys, ivs, aad, ao, al, msg, ct, mo, ml, tags, 16, batch);
}
