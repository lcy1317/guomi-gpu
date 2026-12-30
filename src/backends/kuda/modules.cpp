// Private NVCC host bindings for the OpenSMX KUDA build. The device images
// come from the same translation units as the CUDA build. Registration never
// probes a GPU, including when a process only calls the CPU helpers.
#include "bridge.h"
#include "host.h"
#include <cuda.h>
#include <fatbinary_section.h>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <mutex>
#include <new>
#include <unordered_map>

namespace opensmx_kuda {
namespace {
struct Image {
    const void* data;
    void* module = nullptr;
};

struct Symbol {
    Image* image;
    const char* name;
    void* function = nullptr;
};

struct Registry {
    std::mutex lock;
    std::unordered_map<const void*, Symbol> symbols;
};

Registry& registry() {
    static Registry instance;
    return instance;
}

struct Device {
    void* context = nullptr;
    cudaError_t status = cudaErrorInvalidDevice;
    Device() {
        long ordinal = 0;
        if (const char* value = std::getenv("GUOMI_KUDA_DEVICE")) {
            char* end = nullptr;
            errno = 0;
            ordinal = std::strtol(value, &end, 10);
            if (errno || end == value || *end || ordinal < 0 || ordinal > INT_MAX) return;
        }
        // libkuda's current context is process-wide. Bind that primary
        // context on each host worker, never the CPU simulator.
        status = static_cast<cudaError_t>(osmx_ku_init(static_cast<int>(ordinal), &context));
    }
    ~Device() {
        CUcontext previous = nullptr;
        const bool saved = context && cuCtxGetCurrent(&previous) == CUDA_SUCCESS;
        osmx_ku_shutdown();
        if (saved && previous != context) (void)cuCtxSetCurrent(previous);
    }
};

// The caller holds registry().lock across lookup and every libkuda operation.
// Host transfers and waits on independent streams do not acquire this lock.
cudaError_t resolve(const void* token, Symbol*& symbol, bool kernel) {
    auto& symbols = registry().symbols;
    const auto it = symbols.find(token);
    if (it == symbols.end()) return cudaErrorInvalidDeviceFunction;
    symbol = &it->second;
    auto& image = *symbol->image;
    if (!image.module) {
        int rc = osmx_ku_load(image.data, &image.module);
        if (rc) return static_cast<cudaError_t>(rc);
    }
    if (kernel && !symbol->function) {
        int rc = osmx_ku_function(image.module, symbol->name, &symbol->function);
        if (rc) return static_cast<cudaError_t>(rc);
    }
    return cudaSuccess;
}

struct Launch {
    dim3 grid, block;
    size_t shared;
    cudaStream_t stream;
};
// NVCC pushes the configuration before evaluating kernel arguments.
thread_local Launch pending[16];
thread_local unsigned depth;

void add_symbol(void** handle, const void* token, const char* name) {
    if (!handle || !token || !name) return;
    auto& r = registry();
    std::lock_guard<std::mutex> guard(r.lock);
    r.symbols.emplace(token, Symbol{reinterpret_cast<Image*>(handle), name});
}
} // namespace

ScopedContext::ScopedContext() {
    static const Device device;
    status = device.status;
    if (status != cudaSuccess) return;
    CUcontext current = nullptr;
    CUresult rc = cuCtxGetCurrent(&current);
    if (rc == CUDA_SUCCESS && current != device.context) {
        rc = cuCtxPushCurrent(static_cast<CUcontext>(device.context));
        pushed_ = rc == CUDA_SUCCESS;
    }
    status = static_cast<cudaError_t>(rc);
}

ScopedContext::~ScopedContext() {
    if (!pushed_) return;
    CUcontext popped = nullptr;
    (void)cuCtxPopCurrent(&popped);
}

extern "C" {
void** osmx___cudaRegisterFatBinary(void* wrapper) {
    auto* w = static_cast<const __fatBinC_Wrapper_t*>(wrapper);
    if (!w || w->magic != FATBINC_MAGIC || w->version != FATBINC_VERSION || !w->data)
        return nullptr;
    // Construct before NVCC installs its atexit hook, even for empty modules.
    (void)registry();
    return reinterpret_cast<void**>(new (std::nothrow) Image{w->data});
}
void osmx___cudaRegisterFatBinaryEnd(void**) {}

void osmx___cudaUnregisterFatBinary(void** handle) {
    auto* image = reinterpret_cast<Image*>(handle);
    if (!image) return;
    auto& r = registry();
    std::lock_guard<std::mutex> guard(r.lock);
    for (auto it = r.symbols.begin(); it != r.symbols.end();) {
        if (it->second.image == image) it = r.symbols.erase(it);
        else ++it;
    }
    // The KUDA context retains the loaded module until shutdown.
    delete image;
}

void osmx___cudaRegisterFunction(void** handle, const char* host, char*, const char* name,
                                 int, uint3*, uint3*, dim3*, dim3*, int*) {
    add_symbol(handle, host, name);
}
void osmx___cudaRegisterVar(void** handle, char* host, char*, const char* name,
                            int, size_t, int, int) {
    add_symbol(handle, host, name);
}

unsigned osmx___cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shared, cudaStream_t stream) {
    if (depth == sizeof(pending) / sizeof(*pending))
        return record(cudaErrorLaunchOutOfResources);
    pending[depth++] = {grid, block, shared, stream};
    return cudaSuccess;
}

cudaError_t osmx___cudaPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, void* stream) {
    if (!depth) return record(cudaErrorInvalidConfiguration);
    const Launch& call = pending[--depth];
    *grid = call.grid;
    *block = call.block;
    *shared = call.shared;
    *static_cast<cudaStream_t*>(stream) = call.stream;
    return cudaSuccess;
}

cudaError_t osmx_cudaLaunchKernel(const void* token, dim3 grid, dim3 block, void** args,
                                  size_t shared, cudaStream_t stream) {
    if (shared > UINT_MAX) return record(cudaErrorInvalidConfiguration);
    const ScopedContext context;
    if (context.status != cudaSuccess) return record(context.status);
    std::lock_guard<std::mutex> guard(registry().lock);
    Symbol* symbol;
    auto error = resolve(token, symbol, true);
    if (error != cudaSuccess) return record(error);
    return record(static_cast<cudaError_t>(osmx_ku_launch(symbol->function,
        grid.x, grid.y, grid.z, block.x, block.y, block.z, static_cast<unsigned>(shared), stream, args)));
}

#if CUDART_VERSION >= 13000
// CUDA 13 caches an opaque handle in the generated stub. Keep it independent
// of GPU initialization and resolve the symbol lazily at launch.
cudaError_t osmx___cudaGetKernel(cudaKernel_t* kernel, const void* token) {
    *kernel = reinterpret_cast<cudaKernel_t>(const_cast<void*>(token));
    return cudaSuccess;
}

cudaError_t osmx___cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block,
                                    void** args, size_t shared, cudaStream_t stream) {
    return osmx_cudaLaunchKernel(kernel, grid, block, args, shared, stream);
}
#endif

cudaError_t osmx_cudaFuncSetAttribute(const void* token, cudaFuncAttribute attr, int value) {
    const ScopedContext context;
    if (context.status != cudaSuccess) return record(context.status);
    std::lock_guard<std::mutex> guard(registry().lock);
    Symbol* symbol;
    auto error = resolve(token, symbol, true);
    if (error != cudaSuccess) return record(error);
    if (attr == cudaFuncAttributeMaxDynamicSharedMemorySize)
        return record(static_cast<cudaError_t>(osmx_ku_set_dynamic_shared(symbol->function, value)));
    auto fn = static_cast<CUfunction>(osmx_ku_native_function(symbol->function));
    return record(static_cast<cudaError_t>(cuFuncSetAttribute(fn, static_cast<CUfunction_attribute>(attr), value)));
}

cudaError_t osmx_cudaMemcpyToSymbol(const void* token, const void* src, size_t bytes,
                                    size_t offset, cudaMemcpyKind kind) {
    if (kind != cudaMemcpyHostToDevice) return record(cudaErrorInvalidMemcpyDirection);
    const ScopedContext context;
    if (context.status != cudaSuccess) return record(context.status);
    std::lock_guard<std::mutex> guard(registry().lock);
    Symbol* symbol;
    auto error = resolve(token, symbol, false);
    if (error != cudaSuccess) return record(error);
    const auto mod = static_cast<CUmodule>(osmx_ku_native_module(symbol->image->module));
    CUdeviceptr ptr = 0;
    size_t capacity = 0;
    auto rc = cuModuleGetGlobal(&ptr, &capacity, mod, symbol->name);
    if (rc != CUDA_SUCCESS) return record(static_cast<cudaError_t>(rc));
    if (offset > capacity || bytes > capacity - offset) return record(cudaErrorInvalidValue);
    return record(static_cast<cudaError_t>(cuMemcpyHtoD(ptr + offset, src, bytes)));
}
} // extern "C"
} // namespace opensmx_kuda
