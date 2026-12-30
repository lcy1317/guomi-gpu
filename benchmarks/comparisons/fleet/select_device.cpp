// Restrict GmSSL's OpenCL launcher to the one GPU requested by full CUDA UUID.
// A selector failure returns before the original main, CL context and kernels.
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <vector>

namespace {
cl_platform_id chosen_platform;
cl_device_id chosen_device;

bool select_device() {
    const char *requested = std::getenv("CUDA_VISIBLE_DEVICES");
    if (!requested || std::strlen(requested) != 40 || std::strncmp(requested, "GPU-", 4)) {
        std::fputs("Expected CUDA_VISIBLE_DEVICES=GPU-<full GPU UUID>\n", stderr);
        return false;
    }
    int count = 0;
    cudaDeviceProp p{};
    char pci[32] = {};
    if (cudaGetDeviceCount(&count) != cudaSuccess || count != 1 ||
        cudaGetDeviceProperties(&p, 0) != cudaSuccess ||
        cudaDeviceGetPCIBusId(pci, sizeof(pci), 0) != cudaSuccess) {
        std::fputs("Expected one visible CUDA device\n", stderr);
        return false;
    }
    char cuda_uuid[41] = "GPU-";
    size_t j = 4;
    for (int k = 0; k < 16; ++k) {
        if (k == 4 || k == 6 || k == 8 || k == 10) cuda_uuid[j++] = '-';
        std::snprintf(cuda_uuid + j, 3, "%02x", static_cast<unsigned char>(p.uuid.bytes[k]));
        j += 2;
    }
    if (strcasecmp(requested, cuda_uuid)) {
        std::fputs("Unexpected CUDA UUID\n", stderr);
        return false;
    }
    cl_uint n = 0;
    if (clGetPlatformIDs(0, nullptr, &n) != CL_SUCCESS || !n) return false;
    std::vector<cl_platform_id> platforms(n);
    if (clGetPlatformIDs(n, platforms.data(), nullptr) != CL_SUCCESS) return false;
    const char* evidence = nullptr;
    for (cl_platform_id platform : platforms) {
        cl_uint num = 0;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &num) != CL_SUCCESS || !num) continue;
        std::vector<cl_device_id> devices(num);
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, num, devices.data(), nullptr) != CL_SUCCESS) return false;
        for (cl_device_id dev : devices) {
            constexpr cl_device_info bus_id_nv = 0x4008;
            cl_uint vendor = 0, bus = 0;
            char name[256] = {};
            if (clGetDeviceInfo(dev, CL_DEVICE_VENDOR_ID, sizeof(vendor), &vendor, nullptr) != CL_SUCCESS || vendor != 0x10de ||
                clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, nullptr) != CL_SUCCESS || std::strcmp(name, p.name) ||
                clGetDeviceInfo(dev, bus_id_nv, sizeof(bus), &bus, nullptr) != CL_SUCCESS || int(bus) != p.pciBusID) continue;

            unsigned char uuid[CL_UUID_SIZE_KHR] = {};
            cl_device_pci_bus_info_khr bdf{};
            size_t uuid_size = 0, bdf_size = 0;
            const cl_int uq = clGetDeviceInfo(dev, CL_DEVICE_UUID_KHR, sizeof(uuid), uuid, &uuid_size);
            const cl_int bq = clGetDeviceInfo(dev, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(bdf), &bdf, &bdf_size);
            if (uq != CL_SUCCESS && uq != CL_INVALID_VALUE) continue;
            if (bq != CL_SUCCESS && bq != CL_INVALID_VALUE) continue;
            if (uq != CL_SUCCESS && bq != CL_SUCCESS) continue;
            if (uq == CL_SUCCESS && (uuid_size != sizeof(uuid) || std::memcmp(uuid, p.uuid.bytes, sizeof(uuid)))) continue;
            if (bq == CL_SUCCESS) {
                char opencl_pci[32] = {};
                std::snprintf(opencl_pci, sizeof(opencl_pci), "%04x:%02x:%02x.%x",
                              bdf.pci_domain, bdf.pci_bus, bdf.pci_device, bdf.pci_function);
                if (bdf_size != sizeof(bdf) || strcasecmp(pci, opencl_pci)) continue;
            }
            if (chosen_device) {
                std::fputs("Ambiguous OpenCL device\n", stderr);
                return false;
            }
            chosen_platform = platform;
            chosen_device = dev;
            evidence = uq == CL_SUCCESS ? (bq == CL_SUCCESS ? "UUID+BDF" : "UUID") : "BDF";
        }
    }
    if (!chosen_device) return false;
    std::fprintf(stderr, "Matched OpenCL device to CUDA 0 by %s, PCI=%s\n", evidence, pci);
    return true;
}
}

extern "C" int __wrap_gmssl_cl_get_gpu_device(cl_platform_id *platform, cl_device_id *device) {
    if (!platform || !device || !chosen_platform || !chosen_device) return -1;
    *platform = chosen_platform;
    *device = chosen_device;
    return 1;
}

extern "C" int __real_main(int, char **);
extern "C" int __wrap_main(int argc, char **argv) {
    if (!select_device()) {
        std::fputs("No unique authorized OpenCL device. Refusing to launch.\n", stderr);
        return 7;
    }
    return __real_main(argc, argv);
}
