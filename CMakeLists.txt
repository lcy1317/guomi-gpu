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

# Core HAL & Registry + Backend Stubs
set(GUOMI_CORE_SOURCES
    src/core/backend_selector.cpp
    src/core/algorithm_registry.cpp
    src/backends/cpu/sm3_sm4_cpu.cpp
    src/backends/opencl/opencl_stub.cpp
    src/backends/kuda/kuda_stub.cpp
)

# Four symmetric peer GM/T algorithm modules (SM2 | SM3 | SM4 | SM9)
set(GUOMI_SM2_CUDA_SOURCES src/backends/cuda/sm2/sm2_cuda.cu)
set(GUOMI_SM3_CUDA_SOURCES src/backends/cuda/sm3/sm3_cuda.cu)
set(GUOMI_SM4_CUDA_SOURCES src/backends/cuda/sm4/sm4_cuda.cu)
set(GUOMI_SM9_CUDA_SOURCES src/backends/cuda/sm9/sm9_cuda.cu)

add_library(guomi_gpu STATIC
    ${GUOMI_CORE_SOURCES}
    ${GUOMI_SM2_CUDA_SOURCES}
    ${GUOMI_SM3_CUDA_SOURCES}
    ${GUOMI_SM4_CUDA_SOURCES}
    ${GUOMI_SM9_CUDA_SOURCES}
)

target_include_directories(guomi_gpu
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
if(GUOMI_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(guomi_gpu PUBLIC GUOMI_ENABLE_CUDA)
    target_link_libraries(guomi_gpu PUBLIC CUDA::cudart)
endif()
target_compile_options(guomi_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads 0>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# Unified compliance test suite (SM2 | SM3 | SM4 | SM9)
add_executable(test_all tests/test_all.cu)
target_link_libraries(test_all PRIVATE guomi_gpu)

# Unified benchmark runner (--algo all|sm2|sm3|sm4|sm9 --runs N)
add_executable(bench_all benchmarks/bench_all.cu)
target_link_libraries(bench_all PRIVATE guomi_gpu)

# Four symmetric peer per-algorithm benchmarks
foreach(ALGO sm2 sm3 sm4 sm9)
    add_executable(bench_${ALGO} benchmarks/bench_${ALGO}.cu)
    target_link_libraries(bench_${ALGO} PRIVATE guomi_gpu)
endforeach()
