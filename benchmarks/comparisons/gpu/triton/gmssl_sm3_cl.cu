// Same OpenSSL oracle and CUDA launch wrappers as the Triton comparison.
#include "triton_bridge.cu"
#include <CL/cl.h>
#include <chrono>
#include <cstdio>
#include <vector>

extern "C" const char* sm3_cl_source(void);

// GmSSL provides device functions, not a standalone batched SM3 API.
// Give one message to each work-item and call those functions unmodified.
static const char* entry = R"CLC(
__kernel void batch_sm3(__global const uchar *src, __global uchar *dst, uint width) {
    const size_t i = get_global_id(0);
    uint state[8];
    uchar block[64], digest[32];
    sm3_init_state(state);
    for (uint offset=0; offset<width; offset+=64) {
        for (uint k=0; k<64; ++k) block[k] = src[i*width+offset+k];
        sm3_compress_blocks(state, block);
    }
    if (width == 64) {
        for (uint k=0; k<8; ++k) store_be32(digest+4*k, state[k]);
    } else {
        sm3_finish_ctx(state, block, 0, width/64, digest);
    }
    for (uint k=0; k<32; ++k) dst[i*32+k] = digest[k];
}
)CLC";

#define CONFIRM(call) do { if (!(call)) { std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #call); std::exit(1); } } while (0)
#define API(call) do { int code = int(call); if (code != 0) { std::fprintf(stderr, "line %d code %d: %s\n", __LINE__, code, #call); std::exit(1); } } while (0)

static cl_device_id same_device(const cudaDeviceProp& p) {
    cl_uint n = 0;
    API(clGetPlatformIDs(0, nullptr, &n));
    std::vector<cl_platform_id> platforms(n);
    API(clGetPlatformIDs(n, platforms.data(), nullptr));
    for (auto plat : platforms) {
        cl_uint count = 0;
        auto err = clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr, &count);
        if (err == CL_DEVICE_NOT_FOUND) continue;
        API(err);
        std::vector<cl_device_id> devices(count);
        API(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, count, devices.data(), nullptr));
        for (auto d : devices) {
            cl_uint vendor, bus;
            API(clGetDeviceInfo(d, CL_DEVICE_VENDOR_ID, sizeof(vendor), &vendor, nullptr));
            if (vendor != 0x10de) continue;
            constexpr cl_device_info bus_id_nv = 0x4008;
            API(clGetDeviceInfo(d, bus_id_nv, sizeof(bus), &bus, nullptr));
            char name[256] = {}, version[256] = {}, driver[256] = {};
            API(clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof(name), name, nullptr));
            if (int(bus) != p.pciBusID || std::strcmp(p.name, name)) continue;
            API(clGetDeviceInfo(d, CL_DEVICE_VERSION, sizeof(version), version, nullptr));
            API(clGetDeviceInfo(d, CL_DRIVER_VERSION, sizeof(driver), driver, nullptr));
            std::fprintf(stderr, "CUDA=%s sm=%d%d OpenCL=%s bus=%u version=%s driver=%s %s\n",
                         p.name, p.major, p.minor, name, bus, version, driver, OpenSSL_version(OPENSSL_VERSION));
            return d;
        }
    }
    std::fprintf(stderr, "No matching NVIDIA OpenCL GPU\n");
    std::exit(1);
}

static void compare(int trial, int sms, const char* scope,
                    cl_context ctx, cl_command_queue q, cl_kernel kernel) {
    const bool copies = !std::strcmp(scope,"full1024_copy");
    const cl_uint width = !std::strcmp(scope,"compress64") ? 64 : 1024;
    const size_t bytes = 64 << 20, count = bytes / width, outlen = count * 32, local = 128;
    std::vector<Byte> msg(bytes), ref(outlen), out(outlen);
    reference(msg.data(), ref.data(), count, width, trial);
    Byte *src, *dst;
    API(cudaMalloc(&src, bytes));
    API(cudaMalloc(&dst, outlen));
    cudaEvent_t start, stop;
    API(cudaEventCreate(&start));
    API(cudaEventCreate(&stop));
    cl_int err;
    cl_mem inbuf = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bytes, nullptr, &err);
    API(err);
    cl_mem outbuf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, outlen, nullptr, &err);
    API(err);
    API(clSetKernelArg(kernel, 0, sizeof(inbuf), &inbuf));
    API(clSetKernelArg(kernel, 1, sizeof(outbuf), &outbuf));
    API(clSetKernelArg(kernel, 2, sizeof(width), &width));
    if (!copies) {
        API(cudaMemcpy(src, msg.data(), bytes, cudaMemcpyHostToDevice));
        API(clEnqueueWriteBuffer(q, inbuf, CL_TRUE, 0, bytes, msg.data(), 0, nullptr, nullptr));
    }
    using Clock = std::chrono::steady_clock;
    for (int round = -4; round < 12; ++round) {
        int first = (round + 4 + trial) & 1;
        double ms[2] = {};
        for (int pos = 0; pos < 2; ++pos) {
            const int side = first ^ pos;
            const Byte marker = (round + 10)*3 + pos;
            std::memset(out.data(), 0xa5, outlen);
            if (side == 0) {
                API(cudaMemset(dst, marker, outlen));
                API(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                if (copies) API(cudaMemcpy(src, msg.data(), bytes, cudaMemcpyHostToDevice));
                else API(cudaEventRecord(start));
                API(opensmx_hash(src, dst, count, width, sms));
                if (!copies) API(cudaEventRecord(stop));
                API(cudaMemcpy(out.data(), dst, outlen, cudaMemcpyDeviceToHost));
                ms[side] = std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
                if (!copies) {
                    float elapsed;
                    API(cudaEventElapsedTime(&elapsed, start, stop));
                    ms[side] = elapsed;
                }
            } else {
                API(clEnqueueFillBuffer(q, outbuf, &marker, 1, 0, outlen, 0, nullptr, nullptr));
                API(clFinish(q));
                cl_event event;
                auto t0 = Clock::now();
                if (copies) API(clEnqueueWriteBuffer(q, inbuf, CL_TRUE, 0, bytes, msg.data(), 0, nullptr, nullptr));
                API(clEnqueueNDRangeKernel(q, kernel, 1, nullptr, &count, &local, 0, nullptr,
                                           copies ? nullptr : &event));
                API(clEnqueueReadBuffer(q, outbuf, CL_TRUE, 0, outlen, out.data(), 0, nullptr, nullptr));
                ms[side] = std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
                if (!copies) {
                    cl_ulong a, b;
                    API(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(a), &a, nullptr));
                    API(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(b), &b, nullptr));
                    API(clReleaseEvent(event));
                    CONFIRM(b > a);
                    ms[side] = double(b - a) / 1e6;
                }
            }
            if (out != ref || !(ms[side] > 0)) {
                std::fprintf(stderr,"check failed %s trial=%d round=%d side=%d\n",scope, trial,round,side);
                std::exit(1);
            }
        }
        if (round >= 0) std::printf("%d,%s,%zu,%u,%d,%s,%.9f,%.9f,%zu,1\n", trial, scope, count, width,
            round, first ? "gmssl_cl" : "opensmx", ms[0], ms[1], outlen);
    }
    API(clReleaseMemObject(inbuf));
    API(clReleaseMemObject(outbuf));
    API(cudaEventDestroy(start));
    API(cudaEventDestroy(stop));
    API(cudaFree(src));
    API(cudaFree(dst));
    std::fprintf(stderr, "%s PASS\n", scope);
}

int main(int argc, char** argv) {
    CONFIRM(argc == 2 && std::strlen(argv[1]) == 1 && argv[1][0] >= '1' && argv[1][0] <= '3');
    int trial = argv[1][0] - '0';
    API(cudaSetDevice(0));
    cudaDeviceProp p;
    API(cudaGetDeviceProperties(&p, 0));
    auto dev = same_device(p);
    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    API(err);
    auto q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    API(err);
    const char* parts[] = {sm3_cl_source(), entry};
    auto prog = clCreateProgramWithSource(ctx, 2, parts, nullptr, &err);
    API(err);
    err = clBuildProgram(prog, 1, &dev, "-cl-std=CL1.2", nullptr, nullptr);
    if (err) {
        size_t len = 0;
        API(clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len));
        std::vector<char> log(len + 1);
        API(clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr));
        std::fprintf(stderr, "OpenCL build failed: %s\n", log.data());
        return 1;
    }
    auto kernel = clCreateKernel(prog, "batch_sm3", &err);
    API(err);
    std::puts("trial,scope,count,bytes,round,first,opensmx_ms,upstream_ms,checked_bytes_per_impl,verified");
    if (trial & 1) compare(trial,p.multiProcessorCount,"compress64",ctx,q,kernel);
    compare(trial,p.multiProcessorCount,"full1024",ctx,q,kernel);
    compare(trial,p.multiProcessorCount,"full1024_copy",ctx,q,kernel);
    if (!(trial & 1)) compare(trial,p.multiProcessorCount,"compress64",ctx,q,kernel);
    API(clReleaseKernel(kernel));
    API(clReleaseProgram(prog));
    API(clReleaseCommandQueue(q));
    API(clReleaseContext(ctx));
    std::fprintf(stderr,"GmSSL OpenCL SM3 PASS\n");
}
