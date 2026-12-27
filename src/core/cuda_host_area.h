#pragma once
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <link.h>

namespace guomi::cuda_detail {

// CPU ownership keeps the addresses valid across CUDA device resets.
// Only executable-backed pages may stay registered between calls. For
// dlopen modules deregister while the calling context is still live.
struct HostArea {
    alignas(4096) uint8_t data[3u << 20];
    std::atomic_flag busy = ATOMIC_FLAG_INIT;

    static HostArea* claim() {
        static HostArea pool[2];
        for (auto& area : pool)
            if (!area.busy.test_and_set(std::memory_order_acquire)) return &area;
        return nullptr;
    }
    bool in_executable() const {
        static const bool main_image = dl_iterate_phdr([](dl_phdr_info* image, size_t, void* p) {
            if (image->dlpi_name && *image->dlpi_name) return 0;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            for (unsigned i = 0; i < image->dlpi_phnum; ++i) {
                const auto& ph = image->dlpi_phdr[i];
                const uintptr_t base = image->dlpi_addr + ph.p_vaddr;
                if (ph.p_type == PT_LOAD && addr >= base && addr - base < ph.p_memsz) return 1;
            }
            return 0;
        }, const_cast<HostArea*>(this)) == 1;
        return main_image;
    }
    // Re-check the registration after every lease. Resets may remove it.
    cudaError_t ensure_registered(bool& registered) {
        registered = false;
        cudaPointerAttributes attr{};
        auto err = cudaPointerGetAttributes(&attr, data);
        if (err != cudaSuccess) return err;
        if (attr.type == cudaMemoryTypeUnregistered) {
            err = cudaHostRegister(data, sizeof data, cudaHostRegisterPortable);
            registered = err == cudaSuccess;
            return err;
        }
        return attr.type == cudaMemoryTypeHost && attr.hostPointer == data
                   ? cudaSuccess : cudaErrorNotSupported;
    }
};

} // namespace guomi::cuda_detail
