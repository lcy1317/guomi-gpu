#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
void prepare_inputs(int seed, size_t batch, size_t bytes, uint8_t *keys,
                    uint8_t *ivs, uint8_t *aad, uint8_t *msg);
int encrypt_opensmx(size_t batch, size_t bytes, const uint8_t *keys, const uint8_t *ivs,
                    const uint8_t *aad, const size_t *ao, const size_t *al,
                    const uint8_t *msg, const size_t *mo, const size_t *ml,
                    uint8_t *ct, uint8_t *tags);
#ifdef __cplusplus
}
#endif
