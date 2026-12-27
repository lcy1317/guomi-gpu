#pragma once
#include "guomi_gpu/sm9.h"

namespace guomi::sm9::detail {

// Only for public master keys. Validate before calling public_pairing.
// The host arithmetic is variable time. Never pass private scalars or points.
#if defined(__x86_64__) && defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
inline constexpr bool host_pairing_available = true;
#else
inline constexpr bool host_pairing_available = false;
#endif
bool decode_signing_master(G2Affine& master, const uint8_t* bytes) noexcept;
Fp12 public_pairing(const G2Affine& signing_master) noexcept;
Fp12 public_pairing(const G1Affine& encryption_master) noexcept;

inline constexpr int g1_rows = 65;
bool decode_encryption_master(G1Affine& master, const uint8_t* bytes) noexcept;
void public_g1_windows(const G1Affine& master, G1Affine* bases) noexcept;

void prepare_public_workers() noexcept;
void public_window_table(const Fp12& pairing, Fp12* table) noexcept;

} // namespace guomi::sm9::detail
