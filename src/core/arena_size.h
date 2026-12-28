#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace guomi {

// Each slice size has already passed its multiplication/offset check.
// Saturate on alignment or addition overflow. reserve_buffer rejects SIZE_MAX
// with Status::Overflow before consulting even an already-allocated arena.
inline size_t aligned_arena_bytes(std::initializer_list<size_t> slices) noexcept {
    size_t total = 0;
    for (size_t bytes : slices) {
        if (bytes > SIZE_MAX - 255u) return SIZE_MAX;
        const size_t rounded = (bytes + 255u) & ~size_t(255u);
        if (rounded > SIZE_MAX - total) return SIZE_MAX;
        total += rounded;
    }
    return total;
}

} // namespace guomi
