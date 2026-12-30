#include "guomi_gpu/dispatcher.h"
#include "guomi_gpu/opensmx_c.h"
#include "guomi_gpu/sm3.h"
#include <cuda.h>

#include <array>
#include <cstdio>
#include <memory>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "KUDA v15 check failed at line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (0)

static int check_dispatch() {
    using namespace guomi;
    CHECK(BackendSelector::primary_gpu_backend() == BackendType::Kuda);
    CHECK(BackendSelector::is_gpu_backend(BackendType::Kuda));
    CHECK(!BackendSelector::is_available(BackendType::Cuda));
    CHECK(opensmx_has_component("kuda") && !opensmx_has_component("cuda"));

    const auto device = BackendSelector::query_device(BackendType::Kuda);
    CHECK(device.backend == BackendType::Kuda);
    CHECK(device.available == BackendSelector::is_available(BackendType::Kuda));
    opensmx_device_info_t info{};
    CHECK(opensmx_query_cuda_device(&info) == OPENSMX_OK);
    CHECK(bool(info.available) == device.available);
    if (!device.available) {
        std::puts("SKIP: no KUDA device available");
        return 77;
    }
    CHECK(!device.name.empty() && device.name == info.name);
    CHECK(BackendSelector::select_best(BackendType::Kuda) == BackendType::Kuda);

    // A small, mixed-length batch normally favors the CPU. Both dispatchers
    // must honor the override and use the supplied GPU workspace.
    constexpr size_t count = 3;
    const uint8_t input[68] = {'a', 'b', 'c', 1, 2, 3, 4};
    const size_t offsets[count] = {0, 0, 3};
    const size_t lengths[count] = {0, 3, 65};
    std::array<uint8_t, 32 * count> reference{}, actual{};
    CHECK(sm3::hash_messages_batch_cpu(input, offsets, lengths, reference.data(), count) == Status::Ok);

    GpuWorkspace ws;
    CHECK(ws.is_valid() && ws.native_stream());
    DispatchConstraints force{};
    force.force_backend = BackendType::Kuda;
    DispatchDecision decision{};
    CHECK(DynamicDispatcher{}.sm3_hash_batch(&ws, input, offsets, lengths, actual.data(),
                                             count, force, &decision) == Status::Ok);
    CHECK(decision.backend == BackendType::Kuda && ws.stats().peak_device_bytes > 0);
    CHECK(actual == reference);

    opensmx_workspace_t* raw_ws = nullptr;
    CHECK(opensmx_workspace_create(&raw_ws) == OPENSMX_OK);
    std::unique_ptr<opensmx_workspace_t, decltype(&opensmx_workspace_destroy)>
        cws(raw_ws, opensmx_workspace_destroy);
    opensmx_dispatcher_t* raw_disp = nullptr;
    CHECK(opensmx_dispatcher_create(&raw_disp) == OPENSMX_OK);
    std::unique_ptr<opensmx_dispatcher_t, decltype(&opensmx_dispatcher_destroy)>
        disp(raw_disp, opensmx_dispatcher_destroy);
    opensmx_dispatch_constraints_t constraints{};
    constraints.force_backend = OPENSMX_BACKEND_KUDA;
    opensmx_dispatch_decision_t result{};
    actual.fill(0);
    CHECK(opensmx_dispatcher_sm3_hash_batch(disp.get(), cws.get(), input, offsets, lengths,
                                           actual.data(), count, &constraints, &result) == OPENSMX_OK);
    CHECK(result.backend == OPENSMX_BACKEND_KUDA && actual == reference);
    opensmx_workspace_stats_t stats{};
    CHECK(opensmx_workspace_get_stats(cws.get(), &stats) == OPENSMX_OK && stats.peak_device_bytes > 0);
    std::printf("PASS: KUDA v15 SM3 C and C++ dispatch on %s\n", info.name);
    return 0;
}

int main() {
    CUdevice gpu;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&gpu, 0) != CUDA_SUCCESS)
        return check_dispatch();

    // Simulate a client with its own non-primary CUDA context. Both probing
    // KUDA and using the two workspace APIs must preserve that context.
    CUcontext client = nullptr, current = nullptr;
#if CUDA_VERSION >= 13000
    CHECK(cuCtxCreate(&client, nullptr, 0, gpu) == CUDA_SUCCESS);
#else
    CHECK(cuCtxCreate(&client, 0, gpu) == CUDA_SUCCESS);
#endif
    const int rc = check_dispatch();
    CHECK(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == client);
    CHECK(cuCtxDestroy(client) == CUDA_SUCCESS);
    return rc;
}
