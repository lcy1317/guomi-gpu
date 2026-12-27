#pragma once
#include "guomi_gpu/sm9.h"

namespace guomi::sm9::detail {

// Only for public master keys already decoded and validated on the GPU.
// The host arithmetic is variable time. Never pass private scalars or points.
#if defined(__x86_64__) && defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
inline constexpr bool host_pairing_available = true;
#else
inline constexpr bool host_pairing_available = false;
#endif
Fp12 public_pairing(const G2Affine& signing_master) noexcept;
Fp12 public_pairing(const G1Affine& encryption_master) noexcept;

} // namespace guomi::sm9::detail
