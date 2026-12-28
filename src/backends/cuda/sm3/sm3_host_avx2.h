#pragma once
#include "guomi_gpu/sm3.h"
namespace guomi::sm3::detail {
// Eight packed messages, each a nonzero whole number of 64-byte blocks.
// A shared HMAC state or eight adjacent 32-byte keys select HMAC mode.
void sm3_host_eight(const uint8_t* msgs, size_t len, uint8_t* out, const Sm3HmacKeyState* shared,
                    const uint8_t* keys) noexcept;
} // namespace guomi::sm3::detail
