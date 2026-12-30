// Device-resident SM4-ECB only. Input packing, round keys, copies and validation
// remain outside the two CUDA events. The fixtures are public synthetic data.
#include <openssl/evp.h>
#include <openssl/crypto.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "backends/cuda/sm4/sm4_cuda.cu"

namespace besticsp {
#include "BESTICSP.cuh"
}
namespace sunm1996 {
#include "sunm1996.cuh"
}
static_assert(sizeof(besticsp::muint32) == 4 && sizeof(sunm1996::muint32) == 4);

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", \
    __LINE__, #expr); return 2; } } while (false)
#define CUDA(expr) do { const auto status_ = (expr); if (status_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(status_)); \
    return 3; } } while (false)

using Buffer = std::vector<uint8_t>;
static void swap_words(Buffer& buf) {
    // Upstream reads and writes native little-endian uint32_t words, whereas
    // OpenSSL and OpenSMX read and write standard big-endian octet strings.
    for (size_t i = 0; i < buf.size(); i += 4) {
        std::swap(buf[i], buf[i + 3]);
        std::swap(buf[i + 1], buf[i + 2]);
    }
}
static void fingerprint(const char* label, const Buffer& buf) {
    uint8_t hash[EVP_MAX_MD_SIZE];
    unsigned n = 0;
    if (!EVP_Digest(buf.data(), buf.size(), hash, &n, EVP_sha256(), nullptr)) std::abort();
    std::fprintf(stderr, "%s.sha256=", label);
    for (unsigned i = 0; i < n; i++) std::fprintf(stderr, "%02x", hash[i]);
    std::fputc('\n', stderr);
}

int main(int argc, char** argv) {
    CHECK(argc == 3);
    const int mib = std::atoi(argv[1]), trial = std::atoi(argv[2]);
    CHECK((mib == 64 || mib == 108) && trial >= 1 && trial <= 3);
    const size_t bytes = size_t(mib) << 20;
    const int blocks = int(bytes / 16);
    constexpr int warmups = 4, rounds = 12, threads = 1024;
    cudaDeviceProp p{};
    CUDA(cudaSetDevice(0));
    CUDA(cudaGetDeviceProperties(&p, 0));
    CHECK(p.maxThreadsPerBlock == threads && blocks % threads == 0);
    const int grid = p.multiProcessorCount * 12;
    std::fprintf(stderr, "SM4-ECB, %s sm=%d%d, %s, trial=%d MiB=%d warmups=%d runs=%d "
                 "OpenSMX grid=%dx512 upstream grid=%dx1024\n", p.name, p.major, p.minor,
                 OpenSSL_version(OPENSSL_VERSION), trial, mib, warmups, rounds, grid, blocks / threads);

    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,
                             0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    Buffer src(bytes), out(bytes), ref(bytes + EVP_MAX_BLOCK_LENGTH);
    uint32_t seed = 0x85a73192u + trial - 1;
    for (size_t i = 0; i < bytes; i += 4) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        for (int k = 0; k < 4; ++k) src[i + k] = uint8_t(seed >> (24 - 8 * k));
    }
    int len = 0, tail = 0;
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    CHECK(ctx);
    CHECK(EVP_EncryptInit_ex(ctx, EVP_sm4_ecb(), nullptr, key, nullptr) == 1);
    CHECK(EVP_CIPHER_CTX_set_padding(ctx, 0) == 1);
    CHECK(EVP_EncryptUpdate(ctx, ref.data(), &len, src.data(), int(bytes)) == 1);
    CHECK(EVP_EncryptFinal_ex(ctx, ref.data() + len, &tail) == 1 && len + tail == int(bytes));
    EVP_CIPHER_CTX_free(ctx);
    ref.resize(bytes);
    fingerprint("plaintext", src);
    fingerprint("expected", ref);

    uint32_t rk[32], *d_rk = nullptr;
    uint8_t *input = nullptr, *native = nullptr, *output = nullptr;
    guomi::sm4::sm4_set_key_cpu(key, rk, false);
    guomi::sm4::upload_sm4_tables(rk);
    CUDA(cudaMalloc(&input, bytes));
    CUDA(cudaMalloc(&native, bytes));
    CUDA(cudaMalloc(&output, bytes));
    CUDA(cudaMalloc(&d_rk, sizeof(rk)));
    CUDA(cudaMemcpy(d_rk, rk, sizeof(rk), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(input, src.data(), bytes, cudaMemcpyHostToDevice));
    swap_words(src);
    CUDA(cudaMemcpy(native, src.data(), bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    cudaEvent_t begin, end;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    CUDA(cudaDeviceSynchronize());
    constexpr int order[6][3] = {{0,1,2},{1,2,0},{2,0,1},{0,2,1},{2,1,0},{1,0,2}};
    const char *names[3] = {"opensmx_0bc", "BESTICSP", "sunm1996"};
    std::puts("mode,impl,phase,round,position,payload_bytes,ms,gbps,verified_bytes");
    for (int round = -warmups; round < rounds; ++round) {
        for (int pos = 0; pos < 3; ++pos) {
            const int id = order[(round + 6 + 2 * (trial - 1)) % 6][pos];
            CUDA(cudaMemsetAsync(output, 0x5a + pos, bytes, stream));
            CUDA(cudaStreamSynchronize(stream));
            CUDA(cudaEventRecord(begin, stream));
            if (id == 0) {
                guomi::sm4::k_sm4_ecb_0bc<<<grid, 512, 0, stream>>>(
                    reinterpret_cast<uint4*>(input), reinterpret_cast<uint4*>(output), blocks);
            } else if (id == 1) {
                besticsp::SM4_encrypt_cuda_ecb<<<blocks / threads, threads, 0, stream>>>(
                    native, output, d_rk, blocks);
            } else {
                sunm1996::SM4_encrypt_cuda_ecb<<<blocks / threads, threads, 0, stream>>>(
                    native, output, d_rk, blocks);
            }
            CUDA(cudaEventRecord(end, stream));
            CUDA(cudaGetLastError());
            CUDA(cudaEventSynchronize(end));
            float ms = 0;
            CUDA(cudaEventElapsedTime(&ms, begin, end));
            CHECK(ms > 0);
            CUDA(cudaMemcpy(out.data(), output, bytes, cudaMemcpyDeviceToHost));
            if (id != 0) swap_words(out);
            if (out != ref) {
                std::fprintf(stderr, "FAIL: SM4-ECB mismatch %s round %d\n", names[id], round);
                return 4;
            }
            std::printf("resident,%s,%s,%d,%d,%zu,%.9f,%.6f,%zu\n", names[id],
                        round < 0 ? "warmup" : "measured", round, pos, bytes, ms,
                        bytes * 8e-6 / ms, bytes);
            std::fflush(stdout);
        }
    }
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(input));
    CUDA(cudaFree(native));
    CUDA(cudaFree(output));
    CUDA(cudaFree(d_rk));
    std::fputs("SM4-ECB PASS: every byte checked against OpenSSL.\n", stderr);
}
