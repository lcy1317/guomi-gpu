// SM4-CTR32 with device-only and separate copy-inclusive timings.
// Both APIs use preallocated device and host buffers. Synthetic inputs only.
#include <openssl/evp.h>
#include <openssl/crypto.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "backends/cuda/sm4/sm4_cuda.cu"

#include <chrono>
#include <gmssl/sm4_cl.h>
#define CL_OK(expr) do { cl_int err_ = (expr); if (err_ != CL_SUCCESS) { \
    std::fprintf(stderr, "OpenCL line %d: %d\n", __LINE__, err_); return 4; } } while (false)

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", \
    __LINE__, #expr); return 2; } } while (false)
#define CUDA(expr) do { const auto status_ = (expr); if (status_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(status_)); \
    return 3; } } while (false)

using Buffer = std::vector<uint8_t>;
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
    const size_t blocks = bytes / 16, local = 32;
    constexpr int warmups = 4, rounds = 12;
    cudaDeviceProp p{};
    CUDA(cudaSetDevice(0));
    CUDA(cudaGetDeviceProperties(&p, 0));
    CHECK(p.maxThreadsPerBlock >= 512 && blocks % local == 0);
    const int grid = p.multiProcessorCount * 12;
    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,
                             0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint32_t ctr[4] = {0x98761234u,0xCDEFF00Du,0x28374655u,0x17629B42u};
    CHECK(blocks <= UINT32_MAX - ctr[3]);
    uint8_t iv[16];
    for (int j = 0; j < 16; ++j) iv[j] = uint8_t(ctr[j / 4] >> (24 - 8 * (j % 4)));
    Buffer src(bytes), out(bytes), ref(bytes + EVP_MAX_BLOCK_LENGTH);
    uint32_t seed = 0x85a73192u;
    for (size_t i = 0; i < bytes; i += 4) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        for (int k = 0; k < 4; ++k) src[i + k] = uint8_t(seed >> (24 - 8 * k));
    }
    int len = 0, tail = 0;
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    CHECK(ctx);
    CHECK(EVP_EncryptInit_ex(ctx, EVP_sm4_ctr(), nullptr, key, iv) == 1);
    CHECK(EVP_CIPHER_CTX_set_padding(ctx, 0) == 1);
    CHECK(EVP_EncryptUpdate(ctx, ref.data(), &len, src.data(), int(bytes)) == 1);
    CHECK(EVP_EncryptFinal_ex(ctx, ref.data() + len, &tail) == 1 && len + tail == int(bytes));
    EVP_CIPHER_CTX_free(ctx);
    ref.resize(bytes);
    fingerprint("plaintext", src);
    fingerprint("expected", ref);

    uint32_t rk[32];
    guomi::sm4::sm4_set_key_cpu(key, rk, false);
    guomi::sm4::upload_sm4_tables(rk);
    uint8_t *input = nullptr, *output = nullptr;
    CUDA(cudaMalloc(&input, bytes));
    CUDA(cudaMalloc(&output, bytes));
    cudaStream_t stream;
    cudaEvent_t begin, end;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    CUDA(cudaDeviceSynchronize());

    // Use GmSSL's own device selection, runtime compilation and key expansion.
    // Only the launch queue and preallocated profiling buffers are supplied here.
    SM4_CL_CTX gm{};
    CHECK(sm4_cl_set_encrypt_key(&gm, key) == 1);
    CHECK(std::memcmp(gm.rk, rk, sizeof(rk)) == 0);
    cl_device_id dev;
    CL_OK(clGetCommandQueueInfo(gm.queue, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr));
    char name[256] = {}, version[256] = {}, driver[256] = {};
    cl_device_type type = 0;
    cl_uint vendor = 0;
    CL_OK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, nullptr));
    CL_OK(clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof(version), version, nullptr));
    CL_OK(clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof(driver), driver, nullptr));
    CL_OK(clGetDeviceInfo(dev, CL_DEVICE_TYPE, sizeof(type), &type, nullptr));
    CL_OK(clGetDeviceInfo(dev, CL_DEVICE_VENDOR_ID, sizeof(vendor), &vendor, nullptr));
    CHECK((type & CL_DEVICE_TYPE_GPU) != 0 && vendor == 0x10de);
    CHECK(std::strcmp(name, p.name) == 0);
    // NVIDIA cl_nv_device_attribute_query reports the PCI bus for the OpenCL device.
    constexpr cl_device_info pci_bus_id_nv = 0x4008;
    cl_uint bus = 0;
    CL_OK(clGetDeviceInfo(dev, pci_bus_id_nv, sizeof(bus), &bus, nullptr));
    CHECK(int(bus) == p.pciBusID);
    std::fprintf(stderr, "SM4-CTR32 CUDA=%s sm=%d%d OpenCL=%s type=GPU "
                 "vendor=0x%x bus=%u version=%s driver=%s %s\n", p.name, p.major, p.minor,
                 name, vendor, bus, version, driver, OpenSSL_version(OPENSSL_VERSION));
    std::fprintf(stderr, "trial=%d MiB=%d warmups=%d runs=%d CUDA=%dx512 CL=%zux32\n",
                 trial, mib, warmups, rounds, grid, blocks / local);
    cl_int status;
    cl_command_queue queue = clCreateCommandQueue(gm.context, dev, CL_QUEUE_PROFILING_ENABLE, &status);
    CL_OK(status);
    cl_mem mem_key = clCreateBuffer(gm.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     sizeof(rk), gm.rk, &status);
    CL_OK(status);
    cl_mem mem_ctr = clCreateBuffer(gm.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     sizeof(ctr), const_cast<uint32_t*>(ctr), &status);
    CL_OK(status);
    cl_mem mem_io = clCreateBuffer(gm.context, CL_MEM_READ_WRITE, bytes, nullptr, &status);
    CL_OK(status);
    CL_OK(clSetKernelArg(gm.kernel, 0, sizeof(mem_key), &mem_key));
    CL_OK(clSetKernelArg(gm.kernel, 1, sizeof(mem_ctr), &mem_ctr));
    CL_OK(clSetKernelArg(gm.kernel, 2, sizeof(mem_io), &mem_io));

    using Clock = std::chrono::steady_clock;
    std::puts("mode,impl,phase,round,position,payload_bytes,ms,gbps,verified_bytes");
    for (int scope = 0; scope < 2; ++scope) {
        const bool copy = scope == 1;
        for (int r = -warmups; r < rounds; ++r) {
            for (int pos = 0; pos < 2; ++pos) {
                const bool own = ((r + warmups + trial) & 1) ^ pos;
                double ms;
                std::fill(out.begin(), out.end(), 0xa5);
                if (own) {
                    CUDA(cudaMemsetAsync(output, 0x5a, bytes, stream));
                    CUDA(cudaStreamSynchronize(stream));
                    auto t0 = Clock::now();
                    CUDA(cudaMemcpyAsync(input, src.data(), bytes, cudaMemcpyHostToDevice, stream));
                    if (!copy) {
                        CUDA(cudaStreamSynchronize(stream));
                        CUDA(cudaEventRecord(begin, stream));
                    }
                    guomi::sm4::k_sm4_ctr_0bc<<<grid, 512, 0, stream>>>(
                        reinterpret_cast<uint4*>(input), reinterpret_cast<uint4*>(output),
                        ctr[0], ctr[1], ctr[2], ctr[3], blocks);
                    if (!copy) CUDA(cudaEventRecord(end, stream));
                    CUDA(cudaGetLastError());
                    CUDA(cudaMemcpyAsync(out.data(), output, bytes, cudaMemcpyDeviceToHost, stream));
                    CUDA(cudaStreamSynchronize(stream));
                    ms = std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
                    if (!copy) {
                        float t = 0;
                        CUDA(cudaEventElapsedTime(&t, begin, end));
                        ms = t;
                    }
                } else {
                    cl_event event = nullptr;
                    auto t0 = Clock::now();
                    CL_OK(clEnqueueWriteBuffer(queue, mem_io, CL_TRUE, 0, bytes, src.data(),
                                               0, nullptr, nullptr));
                    CL_OK(clEnqueueNDRangeKernel(queue, gm.kernel, 1, nullptr, &blocks, &local,
                                                0, nullptr, copy ? nullptr : &event));
                    CL_OK(clEnqueueReadBuffer(queue, mem_io, CL_TRUE, 0, bytes, out.data(),
                                              0, nullptr, nullptr));
                    ms = std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
                    if (!copy) {
                        cl_ulong a, b;
                        CL_OK(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(a), &a, nullptr));
                        CL_OK(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(b), &b, nullptr));
                        CL_OK(clReleaseEvent(event));
                        CHECK(b > a);
                        ms = (b - a) * 1e-6;
                    }
                }
                CHECK(ms > 0);
                CHECK(out == ref);
                std::printf("%s,%s,%s,%d,%d,%zu,%.9f,%.6f,%zu\n", copy ? "copy" : "resident",
                            own ? "opensmx_0bc" : "GmSSL_CL", r < 0 ? "warmup" : "measured",
                            r, pos, bytes, ms, bytes * 8e-6 / ms, bytes);
                std::fflush(stdout);
            }
        }
    }
    CL_OK(clReleaseMemObject(mem_io));
    CL_OK(clReleaseMemObject(mem_ctr));
    CL_OK(clReleaseMemObject(mem_key));
    CL_OK(clReleaseCommandQueue(queue));
    sm4_cl_cleanup(&gm);
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(input));
    CUDA(cudaFree(output));
    std::fputs("SM4-CTR32 OpenCL PASS: every byte checked against OpenSSL.\n", stderr);
}
