// OpenSMX device wrappers and OpenSSL oracle for the independent Triton SM3 benchmark.
#include "backends/cuda/sm3/sm3_cuda.cu"
#include <openssl/evp.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>

using Byte = unsigned char;

// Produce the same 64 MiB of messages as replay/sm3_pair.cu. For the single
// compression test, 55 bytes of plaintext are padded into each 64-byte block.
extern "C" void reference(Byte* msg, Byte* digest, int count, int bytes, int trial) {
    const bool raw = bytes == 64;
    std::mt19937 rng(73037 + trial);
    for (size_t j = 0; j < size_t(count)*bytes; j += 4) {
        uint32_t v = rng();
        std::memcpy(msg+j, &v, sizeof(v));
    }
    const auto* algo = EVP_sm3();
    #pragma omp parallel num_threads(8)
    {
        auto* ctx = EVP_MD_CTX_new();
        #pragma omp for schedule(static)
        for (int i=0; i<count; ++i) {
            auto* p = msg + size_t(i)*bytes;
            if (raw) {
                p[55] = 128;
                std::memset(p+56, 0, 6);
                p[62] = 1;
                p[63] = 184;
            }
            unsigned len = 0;
            if (!ctx || EVP_DigestInit_ex(ctx, algo, nullptr) != 1 ||
                EVP_DigestUpdate(ctx, p, raw ? 55 : bytes) != 1 ||
                EVP_DigestFinal_ex(ctx, digest + size_t(i)*32, &len) != 1 || len != 32)
                std::abort();
        }
        EVP_MD_CTX_free(ctx);
    }
}

// The OpenSMX device helper submits to CUDA stream 0. Python checks this
// is the same stream PyTorch and Triton use for launches and timing events.
extern "C" int opensmx_hash(Byte* input, Byte* out, int count, int bytes, int sms) {
    if (bytes == 64)
        guomi::sm3::k_sm3_compress_batch_64b<<<(count+255)/256,256>>>(
          reinterpret_cast<uint4*>(input), reinterpret_cast<uint4*>(out), count);
    else
        guomi::sm3::detail::launch_sm3_uniform_128b_dev(
          0, nullptr, nullptr, nullptr, nullptr, nullptr, input, bytes, out, count, sms);
    return int(cudaGetLastError());
}
