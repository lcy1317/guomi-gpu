cmake_minimum_required(VERSION 3.18)
project(guomi-gpu LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(GUOMI_ENABLE_CUDA          "Enable NVIDIA CUDA backend" ON)
option(GUOMI_ENABLE_OPENCL        "Enable OpenCL backend [待完成]" OFF)
option(GUOMI_ENABLE_KUDA          "Enable KUDA cross-hardware Driver API backend (MisaZhu/ewokos)" ON)
option(GUOMI_KUDA_EMBED_MODULES   "Compile offline KUDA .fatbin modules and embed into libguomi_gpu" ON)

set(GUOMI_KUDA_EXTERNAL_DIR "" CACHE PATH
    "Optional external EwokOS/other-card KUDA directory containing include/kuda.h and libkuda.a")
set(GUOMI_KUDA_BSP_LIB "" CACHE FILEPATH
    "Optional external KUDA BSP static archive (e.g. libkudabsp.a) replacing Linux NVIDIA Driver BSP")
set(GUOMI_KUDA_NVCC "" CACHE FILEPATH
    "Optional compiler path (nvcc / kudacc) for offline KUDA device module compilation")
set(GUOMI_KUDA_ARCHITECTURES "" CACHE STRING
    "Target SM architectures for offline KUDA .fatbin modules (defaults to CMAKE_CUDA_ARCHITECTURES)")

# Core HAL, Registry, Dispatcher, CPU reference & Backend Stubs
set(GUOMI_CORE_SOURCES
    src/core/backend_selector.cpp
    src/core/algorithm_registry.cpp
    src/core/backend_dispatch.cpp
    src/backends/cpu/sm2_cpu.cpp
    src/backends/cpu/sm3_sm4_cpu.cpp
    src/backends/opencl/opencl_stub.cpp
)
if(NOT GUOMI_ENABLE_KUDA)
    list(APPEND GUOMI_CORE_SOURCES src/backends/kuda/kuda_stub.cpp)
endif()

# ============================================================================
# Native CUDA Backend (Optional)
# ============================================================================
set(GUOMI_CUDA_SOURCES "")
if(GUOMI_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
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
    # Four symmetric peer GM/T algorithm modules (SM2 | SM3 | SM4 | SM9)
    set(GUOMI_CUDA_SOURCES
        src/backends/cuda/sm2/sm2_cuda.cu
        src/backends/cuda/sm3/sm3_cuda.cu
        src/backends/cuda/sm4/sm4_cuda.cu
        src/backends/cuda/sm9/sm9_cuda.cu
        src/backends/cuda/sm9/sm9_api_cuda.cu
    )
endif()

# ============================================================================
# KUDA Cross-Hardware Driver API Backend (MisaZhu/ewokos libkuda, ZERO libcudart)
# ============================================================================
set(GUOMI_KUDA_HOST_SOURCES "")
set(GUOMI_KUDA_EMBED_SOURCES "")
set(GUOMI_KUDA_INCLUDE_DIRS "")
set(GUOMI_KUDA_LINK_LIBS "")

if(GUOMI_ENABLE_KUDA)
    if(GUOMI_KUDA_EXTERNAL_DIR)
        set(GUOMI_KUDA_INCLUDE_DIRS "${GUOMI_KUDA_EXTERNAL_DIR}/include")
        find_library(GUOMI_KUDA_EXT_LIB NAMES kuda libkuda.a
            PATHS "${GUOMI_KUDA_EXTERNAL_DIR}" "${GUOMI_KUDA_EXTERNAL_DIR}/lib"
            NO_DEFAULT_PATH REQUIRED)
        message(STATUS "[guomi-gpu] KUDA external core: ${GUOMI_KUDA_EXT_LIB}")
        if(GUOMI_KUDA_BSP_LIB)
            message(STATUS "[guomi-gpu] KUDA external BSP : ${GUOMI_KUDA_BSP_LIB}")
            list(APPEND GUOMI_KUDA_LINK_LIBS "-Wl,--start-group" "${GUOMI_KUDA_BSP_LIB}" "${GUOMI_KUDA_EXT_LIB}" "-Wl,--end-group")
        else()
            list(APPEND GUOMI_KUDA_LINK_LIBS "${GUOMI_KUDA_EXT_LIB}")
        endif()
    else()
        set(GUOMI_KUDA_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/kuda/include")
        add_library(guomi_kuda_core STATIC
            third_party/kuda/src/api.c
            third_party/kuda/src/backend_sim.c
            third_party/kuda/src/bsp_default.c
            third_party/kuda/src/cubin.c
            third_party/kuda/src/fatbin.c
            third_party/kuda/src/graph.c
            third_party/kuda/src/kfatbin.c
            third_party/kuda/src/launch.c
            third_party/kuda/src/mem.c
            third_party/kuda/src/module.c
            third_party/kuda/src/occupancy.c
            third_party/kuda/src/qmd.c
            third_party/kuda/src/stream.c
        )
        target_include_directories(guomi_kuda_core
            PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/kuda/include
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/kuda/src
        )
        target_compile_options(guomi_kuda_core PRIVATE -O3)

        if(GUOMI_KUDA_BSP_LIB)
            message(STATUS "[guomi-gpu] KUDA bundled core + external BSP: ${GUOMI_KUDA_BSP_LIB}")
            list(APPEND GUOMI_KUDA_LINK_LIBS "-Wl,--start-group" "${GUOMI_KUDA_BSP_LIB}" guomi_kuda_core "-Wl,--end-group")
        else()
            add_library(guomi_kuda_bsp STATIC
                src/backends/kuda/kuda_bsp_nvdriver.c
            )
            target_include_directories(guomi_kuda_bsp
                PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/kuda/include
                PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/kuda/src
            )
            target_compile_options(guomi_kuda_bsp PRIVATE -O3)
            target_link_libraries(guomi_kuda_bsp PUBLIC ${CMAKE_DL_LIBS})
            message(STATUS "[guomi-gpu] KUDA bundled core + Linux NVIDIA Driver API BSP (dlopen libcuda.so.1, ZERO libcudart)")
            list(APPEND GUOMI_KUDA_LINK_LIBS "-Wl,--start-group" guomi_kuda_bsp guomi_kuda_core "-Wl,--end-group" ${CMAKE_DL_LIBS})
        endif()
    endif()

    set(GUOMI_KUDA_HOST_SOURCES
        src/backends/kuda/kuda_runtime.cpp
        src/backends/kuda/kuda_sm2.cpp
        src/backends/kuda/kuda_sm3.cpp
        src/backends/kuda/kuda_sm4.cpp
        src/backends/kuda/kuda_sm9.cpp
        src/backends/kuda/kuda_sm9_api.cpp
    )

    if(GUOMI_KUDA_EMBED_MODULES)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        if(GUOMI_KUDA_NVCC)
            set(KUDA_DEV_COMPILER "${GUOMI_KUDA_NVCC}")
        elseif(CMAKE_CUDA_COMPILER)
            set(KUDA_DEV_COMPILER "${CMAKE_CUDA_COMPILER}")
        else()
            find_program(KUDA_DEV_COMPILER NAMES nvcc kudacc
                HINTS ENV CUDA_HOME ENV CUDA_PATH
                PATH_SUFFIXES bin
                PATHS /usr/local/cuda/bin /usr/local/cuda-13.2/bin /usr/local/cuda-12.8/bin /usr/local/cuda-12/bin)
        endif()
        if(NOT KUDA_DEV_COMPILER)
            message(FATAL_ERROR "[guomi-gpu] GUOMI_KUDA_EMBED_MODULES=ON requires nvcc or kudacc (or set -DGUOMI_KUDA_EMBED_MODULES=OFF to load modules from GUOMI_KUDA_MODULE_DIR at runtime)")
        endif()

        if(GUOMI_KUDA_ARCHITECTURES)
            set(KUDA_ARCH_LIST ${GUOMI_KUDA_ARCHITECTURES})
        elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
            set(KUDA_ARCH_LIST ${CMAKE_CUDA_ARCHITECTURES})
        else()
            set(KUDA_ARCH_LIST 80 86 89 90 100 120)
        endif()

        set(KUDA_GENCODE_FLAGS "")
        foreach(ARCH ${KUDA_ARCH_LIST})
            string(REGEX REPLACE "[^0-9]" "" ARCH_NUM "${ARCH}")
            if(ARCH_NUM)
                list(APPEND KUDA_GENCODE_FLAGS -gencode "arch=compute_${ARCH_NUM},code=sm_${ARCH_NUM}")
            endif()
        endforeach()
        message(STATUS "[guomi-gpu] KUDA offline device compiler: ${KUDA_DEV_COMPILER} | Archs: ${KUDA_ARCH_LIST}")

        set(KUDA_MOD_DIR "${CMAKE_BINARY_DIR}/kuda_modules")
        set(KUDA_EMB_DIR "${CMAKE_BINARY_DIR}/kuda_embedded")
        file(MAKE_DIRECTORY "${KUDA_MOD_DIR}" "${KUDA_EMB_DIR}")

        function(guomi_add_kuda_module SLUG SRC_REL)
            set(EXTRA_DEPS ${ARGN})
            set(SRC_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_REL}")
            set(FATBIN_OUT "${KUDA_MOD_DIR}/guomi_${SLUG}.fatbin")
            set(EMBED_C_OUT "${KUDA_EMB_DIR}/kuda_mod_${SLUG}.c")
            set(DEP_ABS "${SRC_ABS}" "${CMAKE_CURRENT_SOURCE_DIR}/src/core/gpu_launch.h")
            foreach(D ${EXTRA_DEPS})
                list(APPEND DEP_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${D}")
            endforeach()
            add_custom_command(
                OUTPUT "${FATBIN_OUT}"
                COMMAND "${KUDA_DEV_COMPILER}" -O3 -std=c++17 --threads 0
                        -DGUOMI_KUDA_DEVICE_ONLY
                        "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
                        "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
                        ${KUDA_GENCODE_FLAGS}
                        -Xfatbin=--compress-mode=none
                        -fatbin "${SRC_ABS}" -o "${FATBIN_OUT}"
                DEPENDS ${DEP_ABS}
                COMMENT "[KUDA] Compiling offline device module guomi_${SLUG}.fatbin"
                VERBATIM
            )
            add_custom_command(
                OUTPUT "${EMBED_C_OUT}"
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_fatbin.py"
                        "${FATBIN_OUT}" "${EMBED_C_OUT}" "guomi_kuda_mod_${SLUG}"
                DEPENDS "${FATBIN_OUT}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_fatbin.py"
                COMMENT "[KUDA] Embedding guomi_${SLUG}.fatbin into kuda_mod_${SLUG}.c"
                VERBATIM
            )
            set(GUOMI_KUDA_EMBED_SOURCES ${GUOMI_KUDA_EMBED_SOURCES} "${EMBED_C_OUT}" PARENT_SCOPE)
        endfunction()

        guomi_add_kuda_module(sm2     src/backends/cuda/sm2/sm2_cuda.cu     src/backends/cuda/sm2/sm2_g_comb.cuh)
        guomi_add_kuda_module(sm3     src/backends/cuda/sm3/sm3_cuda.cu)
        guomi_add_kuda_module(sm4     src/backends/cuda/sm4/sm4_cuda.cu)
        guomi_add_kuda_module(sm9     src/backends/cuda/sm9/sm9_cuda.cu     src/backends/cuda/sm9/sm9_fp.cuh src/backends/cuda/sm9/sm9_curve.cuh src/backends/cuda/sm9/sm9_v6_coop.cuh src/backends/cuda/sm9/sm9_table_consts.h)
        guomi_add_kuda_module(sm9_api src/backends/cuda/sm9/sm9_api_cuda.cu src/backends/cuda/sm9/sm9_fp.cuh src/backends/cuda/sm9/sm9_curve.cuh src/backends/cuda/sm9/sm9_table_consts.h)
    endif()
endif()

add_library(guomi_gpu STATIC
    ${GUOMI_CORE_SOURCES}
    ${GUOMI_CUDA_SOURCES}
    ${GUOMI_KUDA_HOST_SOURCES}
    ${GUOMI_KUDA_EMBED_SOURCES}
)

target_include_directories(guomi_gpu
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${GUOMI_KUDA_INCLUDE_DIRS}
)
if(GUOMI_ENABLE_CUDA)
    target_compile_definitions(guomi_gpu PUBLIC GUOMI_ENABLE_CUDA)
    target_link_libraries(guomi_gpu PUBLIC CUDA::cudart)
endif()
if(GUOMI_ENABLE_KUDA)
    target_compile_definitions(guomi_gpu PUBLIC GUOMI_ENABLE_KUDA)
    if(GUOMI_KUDA_EMBED_MODULES)
        target_compile_definitions(guomi_gpu PRIVATE GUOMI_KUDA_HAS_EMBEDDED_MODULES=1)
    endif()
    target_link_libraries(guomi_gpu PUBLIC ${GUOMI_KUDA_LINK_LIBS})
    target_link_options(guomi_gpu INTERFACE -Wl,-u,kuda_backend_bsp)
endif()
target_compile_options(guomi_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads 0>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:C>:-O3>
)

if(GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA)
    set(GUOMI_APP_CU_SOURCES
        tests/test_all.cu
        benchmarks/bench_all.cu
        benchmarks/bench_sm2.cu
        benchmarks/bench_sm3.cu
        benchmarks/bench_sm4.cu
        benchmarks/bench_sm9.cu
        benchmarks/bench_e2e.cu
    )
    if(NOT GUOMI_ENABLE_CUDA)
        # Pure-KUDA build: compile harness .cu files directly with plain C++ compiler (ZERO libcudart!)
        set_source_files_properties(${GUOMI_APP_CU_SOURCES} PROPERTIES
            LANGUAGE CXX
            COMPILE_OPTIONS "-x;c++"
        )
    endif()

    # Unified compliance test suite (SM2 | SM3 | SM4 | SM9)
    add_executable(test_all tests/test_all.cu)
    target_link_libraries(test_all PRIVATE guomi_gpu)

    # Unified benchmark runner (--algo all|sm2|sm3|sm4|sm9 --backend auto|cuda|kuda --runs N)
    add_executable(bench_all benchmarks/bench_all.cu)
    target_link_libraries(bench_all PRIVATE guomi_gpu)

    # Four symmetric peer per-algorithm benchmarks
    foreach(ALGO sm2 sm3 sm4 sm9)
        add_executable(bench_${ALGO} benchmarks/bench_${ALGO}.cu)
        target_link_libraries(bench_${ALGO} PRIVATE guomi_gpu)
    endforeach()

    # Tier-3 Host-to-Host End-to-End benchmark (H2D + Kernel + D2H + Sync)
    add_executable(bench_e2e benchmarks/bench_e2e.cu)
    target_link_libraries(bench_e2e PRIVATE guomi_gpu)

    # Minimal application integration example
    add_executable(demo_guomi examples/demo_guomi.cpp)
    target_link_libraries(demo_guomi PRIVATE guomi_gpu)

    # Optional GmSSL 3.x cross-library interoperability test suite (-DGUOMI_GMSSL_DIR=/path/to/GmSSL)
    set(GUOMI_GMSSL_DIR "" CACHE PATH "Optional path to built GmSSL 3.x root directory for cross-library interop tests")
    if(GUOMI_GMSSL_DIR AND EXISTS "${GUOMI_GMSSL_DIR}/include/gmssl/sm9.h")
        find_library(GMSSL_LIB NAMES gmssl PATHS "${GUOMI_GMSSL_DIR}/build/bin" "${GUOMI_GMSSL_DIR}/lib" NO_DEFAULT_PATH)
        if(GMSSL_LIB)
            message(STATUS "[guomi-gpu] Enabling GmSSL 3.x cross-library interop target: ${GMSSL_LIB}")
            if(NOT GUOMI_ENABLE_CUDA)
                set_source_files_properties(tests/test_gmssl_interop.cu PROPERTIES
                    LANGUAGE CXX
                    COMPILE_OPTIONS "-x;c++"
                )
            endif()
            add_executable(test_gmssl_interop tests/test_gmssl_interop.cu)
            target_include_directories(test_gmssl_interop PRIVATE "${GUOMI_GMSSL_DIR}/include")
            target_link_libraries(test_gmssl_interop PRIVATE guomi_gpu "${GMSSL_LIB}")
        endif()
    endif()
endif()
