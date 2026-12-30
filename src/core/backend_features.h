#pragma once

// Each build selects a single accelerator. MACA uses the SDK's CUDA bridge,
// while CANN exposes the same host entry points through the ACL runtime.
#if defined(GUOMI_ENABLE_CUDA) || defined(GUOMI_ENABLE_MACA) || defined(GUOMI_ENABLE_KUDA)
#define GUOMI_HAS_CUDA_RUNTIME 1
#endif

#if defined(GUOMI_HAS_CUDA_RUNTIME) || defined(GUOMI_ENABLE_CANN)
#define GUOMI_HAS_ACCELERATOR 1
#endif
