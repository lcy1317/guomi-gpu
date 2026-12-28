cmake_minimum_required(VERSION 3.18)
project(OpenSMXKuda LANGUAGES C CXX)

# The v12 dispatcher and public headers have their own ABI. No targets here
# link the main OpenSMX libraries or use their CUDA translation units.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
    include(CTest)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(GUOMI_ENABLE_CUDA "Include the v12 CUDA runtime in the KUDA dispatcher" ON)
option(GUOMI_BUILD_TESTS "Build KUDA compliance tests" ON)
option(GUOMI_BUILD_BENCHMARKS "Build KUDA benchmarks" ON)
option(GUOMI_BUILD_EXAMPLES "Build the KUDA integration demo" ON)
option(GUOMI_KUDA_EMBED_MODULES "Build and embed device modules for KUDA" ON)
set(GUOMI_KUDA_EXTERNAL_DIR "" CACHE PATH "KUDA SDK with include/kuda.h and libkuda.a")
set(GUOMI_KUDA_BSP_LIB "" CACHE FILEPATH "External KUDA BSP static archive")
set(GUOMI_KUDA_NVCC "" CACHE FILEPATH "Offline KUDA device compiler (nvcc or kudacc)")
set(GUOMI_KUDA_ARCHITECTURES "" CACHE STRING "Offline KUDA module SM architectures")
set(GUOMI_GMSSL_DIR "" CACHE PATH "Optional GmSSL 3.x root for interoperability tests")
set(KUDA_VENDOR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/kuda")
find_package(Threads REQUIRED)

if(NOT DEFINED GUOMI_KUDA_PREFIXED_TARGETS)
    set(GUOMI_KUDA_PREFIXED_TARGETS "${GUOMI_ENABLE_CUDA}")
endif()
set(KUDA_PREFIX "")
if(GUOMI_KUDA_PREFIXED_TARGETS)
    set(KUDA_PREFIX kuda_)
endif()

if(GUOMI_ENABLE_CUDA)
    if(NOT CMAKE_CUDA_COMPILER_LOADED)
        enable_language(CUDA)
    endif()
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT TARGET CUDA::cudart)
        find_package(CUDAToolkit REQUIRED)
    endif()
endif()

add_library(kuda_guomi_gpu STATIC
    src/core/backend_selector.cpp
    src/core/algorithm_registry.cpp
    src/core/backend_dispatch.cpp
    src/backends/cpu/sm2_cpu.cpp
    src/backends/cpu/sm3_sm4_cpu.cpp
    src/backends/opencl/opencl_stub.cpp
    src/backends/kuda/kuda_runtime.cpp
    src/backends/kuda/kuda_sm2.cpp
    src/backends/kuda/kuda_sm3.cpp
    src/backends/kuda/kuda_sm4.cpp
    src/backends/kuda/kuda_sm9.cpp
    src/backends/kuda/kuda_sm9_api.cpp)
add_library(OpenSMX::kuda ALIAS kuda_guomi_gpu)
target_include_directories(kuda_guomi_gpu PUBLIC include PRIVATE src)
target_compile_definitions(kuda_guomi_gpu PUBLIC GUOMI_ENABLE_KUDA)
target_compile_options(kuda_guomi_gpu PRIVATE -O3 "$<$<COMPILE_LANGUAGE:CUDA>:--threads;0>")
target_link_libraries(kuda_guomi_gpu PUBLIC Threads::Threads)
target_link_options(kuda_guomi_gpu INTERFACE -Wl,-u,kuda_backend_bsp)
if(GUOMI_ENABLE_CUDA)
    target_compile_definitions(kuda_guomi_gpu PUBLIC GUOMI_ENABLE_CUDA)
    target_link_libraries(kuda_guomi_gpu PUBLIC CUDA::cudart)
endif()

set(KUDA_BSP "")
if(GUOMI_KUDA_EXTERNAL_DIR)
    if(NOT EXISTS "${GUOMI_KUDA_EXTERNAL_DIR}/include/kuda.h")
        message(FATAL_ERROR "GUOMI_KUDA_EXTERNAL_DIR must contain include/kuda.h")
    endif()
    find_library(KUDA_EXT_LIB NAMES kuda
        PATHS "${GUOMI_KUDA_EXTERNAL_DIR}" "${GUOMI_KUDA_EXTERNAL_DIR}/lib"
        NO_DEFAULT_PATH REQUIRED)
    target_include_directories(kuda_guomi_gpu PRIVATE "${GUOMI_KUDA_EXTERNAL_DIR}/include")
    set(KUDA_CORE "${KUDA_EXT_LIB}")
else()
    add_library(kuda_core STATIC
        ${KUDA_VENDOR}/src/api.c
        ${KUDA_VENDOR}/src/backend_sim.c
        ${KUDA_VENDOR}/src/bsp_default.c
        ${KUDA_VENDOR}/src/cubin.c
        ${KUDA_VENDOR}/src/fatbin.c
        ${KUDA_VENDOR}/src/graph.c
        ${KUDA_VENDOR}/src/kfatbin.c
        ${KUDA_VENDOR}/src/launch.c
        ${KUDA_VENDOR}/src/mem.c
        ${KUDA_VENDOR}/src/module.c
        ${KUDA_VENDOR}/src/occupancy.c
        ${KUDA_VENDOR}/src/qmd.c
        ${KUDA_VENDOR}/src/stream.c)
    target_include_directories(kuda_core PUBLIC "${KUDA_VENDOR}/include" PRIVATE "${KUDA_VENDOR}/src")
    target_include_directories(kuda_guomi_gpu PRIVATE "${KUDA_VENDOR}/include")
    target_compile_options(kuda_core PRIVATE -O3)
    set(KUDA_CORE kuda_core)
endif()

if(GUOMI_KUDA_BSP_LIB)
    set(KUDA_BSP "${GUOMI_KUDA_BSP_LIB}")
elseif(NOT GUOMI_KUDA_EXTERNAL_DIR)
    add_library(kuda_bsp STATIC src/backends/kuda/kuda_bsp_nvdriver.c)
    target_include_directories(kuda_bsp PRIVATE "${KUDA_VENDOR}/include" "${KUDA_VENDOR}/src")
    target_compile_options(kuda_bsp PRIVATE -O3)
    target_link_libraries(kuda_bsp PUBLIC ${CMAKE_DL_LIBS})
    set(KUDA_BSP kuda_bsp)
endif()
# The BSP and libkuda refer to each other. Pull in the strong BSP definition
# even if the core archive also supplies a weak fallback.
target_link_libraries(kuda_guomi_gpu PUBLIC
    "-Wl,--start-group" ${KUDA_BSP} ${KUDA_CORE} "-Wl,--end-group" ${CMAKE_DL_LIBS})

if(GUOMI_KUDA_EMBED_MODULES)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    if(GUOMI_KUDA_NVCC)
        set(KUDA_DEV_COMPILER "${GUOMI_KUDA_NVCC}")
    elseif(CMAKE_CUDA_COMPILER)
        set(KUDA_DEV_COMPILER "${CMAKE_CUDA_COMPILER}")
    else()
        find_program(KUDA_DEV_COMPILER NAMES nvcc kudacc
            HINTS ENV CUDA_HOME ENV CUDA_PATH PATH_SUFFIXES bin
            PATHS /usr/local/cuda /usr/local/cuda-13.2 /usr/local/cuda-12.8 /usr/local/cuda-12)
    endif()
    if(NOT KUDA_DEV_COMPILER OR NOT EXISTS "${KUDA_DEV_COMPILER}")
        message(FATAL_ERROR "Set GUOMI_KUDA_NVCC or use GUOMI_KUDA_EMBED_MODULES=OFF and load modules at runtime")
    endif()
    set(KUDA_ARCH_LIST ${GUOMI_KUDA_ARCHITECTURES})
    if(NOT KUDA_ARCH_LIST)
        set(KUDA_ARCH_LIST ${CMAKE_CUDA_ARCHITECTURES})
    endif()
    if(NOT KUDA_ARCH_LIST)
        set(KUDA_ARCH_LIST 80 86 89 90 100 120)
    endif()
    # The Driver API loader expects cubins, including for CMake targets
    # whose native CUDA build also requests virtual architectures.
    set(KUDA_SMS "")
    foreach(arch IN LISTS KUDA_ARCH_LIST)
        if(NOT arch MATCHES "^(sm_|compute_)?([0-9]+)(-real|-virtual)?$")
            message(FATAL_ERROR "Set GUOMI_KUDA_ARCHITECTURES to numeric SM targets, e.g. 89;120")
        endif()
        list(APPEND KUDA_SMS "${CMAKE_MATCH_2}")
    endforeach()
    list(REMOVE_DUPLICATES KUDA_SMS)
    set(KUDA_GENCODE_FLAGS "")
    foreach(sm IN LISTS KUDA_SMS)
        list(APPEND KUDA_GENCODE_FLAGS -gencode "arch=compute_${sm},code=sm_${sm}")
    endforeach()
    message(STATUS "[OpenSMX KUDA] Offline compiler ${KUDA_DEV_COMPILER}, SM targets ${KUDA_ARCH_LIST}")
    set(KUDA_MOD_DIR "${CMAKE_BINARY_DIR}/kuda_modules")
    set(KUDA_EMB_DIR "${CMAKE_CURRENT_BINARY_DIR}/kuda_embedded")
    file(MAKE_DIRECTORY "${KUDA_MOD_DIR}" "${KUDA_EMB_DIR}")
    target_compile_definitions(kuda_guomi_gpu PRIVATE GUOMI_KUDA_HAS_EMBEDDED_MODULES=1)
endif()

function(kuda_module slug source)
    if(GUOMI_ENABLE_CUDA)
        target_sources(kuda_guomi_gpu PRIVATE "${source}")
    endif()
    if(NOT GUOMI_KUDA_EMBED_MODULES)
        return()
    endif()
    set(fatbin "${KUDA_MOD_DIR}/guomi_${slug}.fatbin")
    set(embedded "${KUDA_EMB_DIR}/kuda_mod_${slug}.c")
    set(embed_script "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_fatbin.py")
    add_custom_command(OUTPUT "${fatbin}"
        COMMAND "${KUDA_DEV_COMPILER}" -O3 -std=c++17 --threads 0
                -DGUOMI_KUDA_DEVICE_ONLY "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
                "-I${CMAKE_CURRENT_SOURCE_DIR}/src" ${KUDA_GENCODE_FLAGS}
                -Xfatbin=--compress-mode=none -fatbin "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${fatbin}"
        DEPENDS "${source}" src/core/gpu_launch.h src/core/bench_utils.h
                include/guomi_gpu/backend.h include/guomi_gpu/sm2.h include/guomi_gpu/sm3.h
                include/guomi_gpu/sm4.h include/guomi_gpu/sm9.h ${ARGN}
        COMMENT "[KUDA] Compiling guomi_${slug}.fatbin"
        VERBATIM)
    add_custom_command(OUTPUT "${embedded}"
        COMMAND "${Python3_EXECUTABLE}" "${embed_script}" "${fatbin}" "${embedded}" "guomi_kuda_mod_${slug}"
        DEPENDS "${fatbin}" "${embed_script}"
        COMMENT "[KUDA] Embedding guomi_${slug}.fatbin"
        VERBATIM)
    target_sources(kuda_guomi_gpu PRIVATE "${embedded}")
endfunction()

set(KUDA_SM9_HEADERS src/backends/cuda/sm9/sm9_fp.cuh src/backends/cuda/sm9/sm9_curve.cuh
    src/backends/cuda/sm9/sm9_table_consts.h)
kuda_module(sm2 src/backends/cuda/sm2/sm2_cuda.cu src/backends/cuda/sm2/sm2_g_comb.cuh)
kuda_module(sm3 src/backends/cuda/sm3/sm3_cuda.cu)
kuda_module(sm4 src/backends/cuda/sm4/sm4_cuda.cu)
kuda_module(sm9 src/backends/cuda/sm9/sm9_cuda.cu ${KUDA_SM9_HEADERS} src/backends/cuda/sm9/sm9_v6_coop.cuh)
kuda_module(sm9_api src/backends/cuda/sm9/sm9_api_cuda.cu ${KUDA_SM9_HEADERS})

function(kuda_app name source)
    # In a pure Driver API build, even the harnesses are regular C++.
    if(NOT GUOMI_ENABLE_CUDA AND source MATCHES "\\.cu$")
        set_source_files_properties("${source}" PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
    endif()
    add_executable(${KUDA_PREFIX}${name} "${source}")
    set_target_properties(${KUDA_PREFIX}${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_link_libraries(${KUDA_PREFIX}${name} PRIVATE kuda_guomi_gpu)
endfunction()

if(GUOMI_BUILD_TESTS)
    kuda_app(test_all tests/test_all.cu)
    if(BUILD_TESTING)
        add_test(NAME kuda_compliance COMMAND ${KUDA_PREFIX}test_all)
        set_tests_properties(kuda_compliance PROPERTIES ENVIRONMENT "GUOMI_GPU_BACKEND=kuda")
    endif()
    if(GUOMI_GMSSL_DIR AND EXISTS "${GUOMI_GMSSL_DIR}/include/gmssl/sm9.h")
        find_library(KUDA_GMSSL_LIB NAMES gmssl PATHS "${GUOMI_GMSSL_DIR}/build/bin" "${GUOMI_GMSSL_DIR}/lib" NO_DEFAULT_PATH)
        if(KUDA_GMSSL_LIB)
            kuda_app(test_gmssl_interop tests/test_gmssl_interop.cu)
            target_include_directories(${KUDA_PREFIX}test_gmssl_interop PRIVATE "${GUOMI_GMSSL_DIR}/include")
            target_link_libraries(${KUDA_PREFIX}test_gmssl_interop PRIVATE "${KUDA_GMSSL_LIB}")
        endif()
    endif()
endif()
if(GUOMI_BUILD_BENCHMARKS)
    foreach(bench all sm2 sm3 sm4 sm9 e2e)
        kuda_app(bench_${bench} benchmarks/bench_${bench}.cu)
    endforeach()
endif()
if(GUOMI_BUILD_EXAMPLES)
    kuda_app(demo_guomi examples/demo_guomi.cpp)
endif()
