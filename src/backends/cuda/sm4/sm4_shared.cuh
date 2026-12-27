#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace guomi::sm4::detail {

// Row and lane occupy disjoint bits of the shared-memory byte offset.
// One LOP3 computes (shifted & mask) | column without a separate add.
template<int Copies>
__device__ __forceinline__ uint32_t load_sm4_table(const uint32_t table[][Copies],
                                                   uint32_t shifted, unsigned column) {
    static_assert(Copies == 8 || Copies == 16 || Copies == 32);
    constexpr unsigned mask = 255u * Copies * sizeof(uint32_t);
    unsigned offset;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(offset)
        : "r"(shifted), "n"(mask), "r"(column * 4u));
    const auto* bytes = reinterpret_cast<const uint8_t*>(table);
    return *reinterpret_cast<const uint32_t*>(bytes + offset);
}

// A row spans 128 bytes. Each input byte starts at bit 7 after shifting.
__device__ __forceinline__ uint32_t lookup_sm4_0bc(uint32_t t, const uint32_t table[][32], unsigned lane) {
    return load_sm4_table(table, t >> 17, lane) ^
           __byte_perm(load_sm4_table(table, t >> 9, lane), 0u, 0x0321u) ^
           __byte_perm(load_sm4_table(table, t >> 1, lane), 0u, 0x1032u) ^
           __byte_perm(load_sm4_table(table, t << 7, lane), 0u, 0x2103u);
}

} // namespace guomi::sm4::detail
