cmake_minimum_required(VERSION 3.18)
project(guomi-gpu LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

option(GUOMI_ENABLE_CUDA   "Enable NVIDIA CUDA backend" ON)
option(GUOMI_ENABLE_OPENCL "Enable OpenCL backend [待完成]" OFF)
option(GUOMI_ENABLE_KUDA   "Enable KUDA cross-hardware backend [待完成]" OFF)

if(GUOMI_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Mainstream NVIDIA SM multi-arch fatbin:
        #   sm_80 (A100), sm_86 (RTX 30), sm_89 (RTX 40 Ada), sm_90 (H100),
        #   sm_100 (B200 Blackwell DC, CUDA >= 12.8), sm_120 (RTX 50 Blackwell, CUDA >= 12.8)
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
            set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90 100 120)
        else()
            set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)
        endif()
    endif()
    message(STATUS "[guomi-gpu] CUDA ${CUDAToolkit_VERSION} | Target SM architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

add_library(guomi_gpu STATIC
    src/core/backend_selector.cpp
    src/backends/cpu/sm3_sm4_cpu.cpp
    src/backends/opencl/opencl_stub.cpp
    src/backends/kuda/kuda_stub.cpp
    src/backends/cuda/sm2_cuda.cu
    src/backends/cuda/sm3_cuda.cu
    src/backends/cuda/sm4_cuda.cu
    src/backends/cuda/sm9_cuda.cu
)

target_include_directories(guomi_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(GUOMI_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(guomi_gpu PUBLIC GUOMI_ENABLE_CUDA)
    target_link_libraries(guomi_gpu PUBLIC CUDA::cudart)
endif()
target_compile_options(guomi_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads 0>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(bench_sm9 benchmarks/bench_sm9.cu)
target_link_libraries(bench_sm9 PRIVATE guomi_gpu)

add_executable(bench_sm234 benchmarks/bench_sm234.cu)
target_link_libraries(bench_sm234 PRIVATE guomi_gpu)

add_executable(test_all tests/test_all.cu)
target_link_libraries(test_all PRIVATE guomi_gpu)
