#pragma once

#include <cuda_runtime_api.h>

namespace opensmx_kuda {

// A caller may already be using a different context on the same thread.
// Bind KUDA only for the duration of the driver call or kernel submission.
class ScopedContext {
public:
    ScopedContext();
    ~ScopedContext();
    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;
    cudaError_t status;
private:
    bool pushed_ = false;
};
cudaError_t record(cudaError_t error);

} // namespace opensmx_kuda
