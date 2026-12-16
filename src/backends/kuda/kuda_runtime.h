#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <kuda.h>
#include "guomi_gpu/backend.h"

namespace guomi {
namespace kuda_rt {

enum ModId : int {
    MOD_SM2     = 0,
    MOD_SM3     = 1,
    MOD_SM4     = 2,
    MOD_SM9     = 3,
    MOD_SM9_API = 4,
    MOD_COUNT   = 5
};

struct Dim3 {
    unsigned int x = 1;
    unsigned int y = 1;
    unsigned int z = 1;
    constexpr Dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};

bool is_available();
bool ensure_init();
CUcontext context();
CUdevice device();
DeviceInfo query_device_info();

CUmodule get_module(ModId mod);
CUfunction get_function(ModId mod, const char* name);

CUresult last_error();
CUresult peek_last_error();
void set_last_error(CUresult r);
const char* error_string(CUresult r);

CUresult launch_raw(CUfunction fn,
                    unsigned int gx, unsigned int gy, unsigned int gz,
                    unsigned int bx, unsigned int by, unsigned int bz,
                    size_t shared_mem_bytes, CUstream stream,
                    void** kernel_params);

// Compile-time type-safe kernel argument packer: converts each callsite argument
// to the exact C++ parameter type of the kernel prototype before passing addresses
// to kuLaunchKernel (prevents int-vs-size_t / nullptr size mismatches).
template<typename FnPtr>
struct TypedLauncher;

template<typename... Params>
struct TypedLauncher<void (*)(Params...)> {
    static void call(CUfunction fn, Dim3 g, Dim3 b, size_t smem, CUstream stream, const Params&... args) {
        if constexpr (sizeof...(Params) == 0) {
            (void)launch_raw(fn, g.x, g.y, g.z, b.x, b.y, b.z, smem, stream, nullptr);
        } else {
            void* ptrs[] = { const_cast<void*>(static_cast<const void*>(&args))... };
            (void)launch_raw(fn, g.x, g.y, g.z, b.x, b.y, b.z, smem, stream, ptrs);
        }
    }
};

} // namespace kuda_rt
} // namespace guomi
