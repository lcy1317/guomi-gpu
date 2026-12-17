#pragma once
#include <cstdint>

#define OPENSMX_VERSION_MAJOR 13
#define OPENSMX_VERSION_MINOR 0
#define OPENSMX_VERSION_PATCH 0
#define OPENSMX_VERSION_STRING "13.0.0"
#define OPENSMX_ABI_VERSION 1

namespace guomi {

// Typed status codes distinguishing invalid arguments, overflow, missing backends,
// memory allocation failures, CUDA runtime errors, RNG errors, and I/O errors.
enum class Status : int32_t {
    Ok           = 0,
    InvalidArg   = 1,
    Overflow     = 2,
    NotAvailable = 3,
    OutOfMemory  = 4,
    CudaRuntime  = 5,
    RngFailed    = 6,
    VerifyFailed = 7,
    IoError      = 8,
    Busy         = 9,
    NotSupported = 10
};

inline const char* status_string(Status s) noexcept {
    switch (s) {
        case Status::Ok:           return "ok";
        case Status::InvalidArg:   return "invalid_argument";
        case Status::Overflow:     return "overflow";
        case Status::NotAvailable: return "backend_not_available";
        case Status::OutOfMemory:  return "out_of_memory";
        case Status::CudaRuntime:  return "cuda_runtime_error";
        case Status::RngFailed:    return "csprng_failed";
        case Status::VerifyFailed: return "verification_failed";
        case Status::IoError:      return "io_error";
        case Status::Busy:         return "stream_busy";
        case Status::NotSupported: return "not_supported";
        default:                   return "unknown_status";
    }
}

// Per-item verification result codes for DER-to-bitmap batch verification APIs.
// Distinguishes malformed DER encoding from cryptographic signature failure and valid signatures.
enum class VerifyCode : uint8_t {
    InvalidSig    = 0,
    Valid         = 1,
    InvalidDer    = 2,
    InvalidPubkey = 3
};

} // namespace guomi
