cmake_minimum_required(VERSION 3.18)
project(guomi-gpu VERSION 12.4.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(GUOMI_ENABLE_CUDA          "Enable NVIDIA CUDA backend" ON)
option(GUOMI_ENABLE_OPENCL        "Enable OpenCL backend [Planned]" OFF)
option(GUOMI_ENABLE_KUDA          "Enable KUDA cross-hardware backend [Planned]" OFF)
option(GUOMI_BUILD_CROSSOVER_BENCH "Build paired OpenSSL CPU-vs-GPU SM3 and batch-sweep benchmark" OFF)
option(GUOMI_BUILD_OPENSSL_DIFF    "Build independent OpenSSL 3.x cross-library differential test suite" OFF)

# Core HAL & Registry + Always-Compiled CPU Reference Helpers + Planned Backend Stubs
set(GUOMI_CORE_SOURCES
    src/core/backend_selector.cpp
    src/core/algorithm_registry.cpp
    src/backends/cpu/sm2_cpu.cpp
    src/backends/cpu/sm3_sm4_cpu.cpp
    src/backends/opencl/opencl_stub.cpp
    src/backends/kuda/kuda_stub.cpp
)

set(GUOMI_CUDA_SOURCES "")
if(GUOMI_ENABLE_CUDA)
    # Record whether the caller explicitly supplied CMAKE_CUDA_ARCHITECTURES or CUDAARCHS
    # BEFORE enable_language(CUDA), because CMake populates a compiler default (e.g., 52/75)
    # during enable_language(CUDA).
    set(_GUOMI_USER_CUDA_ARCHS FALSE)
    if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
        set(_GUOMI_USER_CUDA_ARCHS TRUE)
    elseif(DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
        set(_GUOMI_USER_CUDA_ARCHS TRUE)
    endif()

    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)

    if(NOT _GUOMI_USER_CUDA_ARCHS)
        # Mainstream NVIDIA SM multi-arch fatbin:
        #   sm_80 (A100), sm_86 (RTX 30), sm_89 (RTX 40 Ada), sm_90 (H100),
        #   sm_100 (B200 Blackwell DC) & sm_120 (RTX 50 Blackwell) enabled by default on CUDA >= 13.0
        #   (CUDA 12.9.86 ptxas exhibits a known crash compiling sm9_api_cuda.cu for sm_120).
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
            set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;100;120" CACHE STRING "Target CUDA SM architectures" FORCE)
        else()
            set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90" CACHE STRING "Target CUDA SM architectures" FORCE)
            if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
                message(STATUS "[guomi-gpu] CUDA ${CUDAToolkit_VERSION} < 13.0: defaulting to sm_80;86;89;90 "
                               "(use CUDA >= 13.0 for verified Blackwell sm_100/sm_120 builds, or pass -DCMAKE_CUDA_ARCHITECTURES=...)")
            endif()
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

add_library(guomi_gpu STATIC
    ${GUOMI_CORE_SOURCES}
    ${GUOMI_CUDA_SOURCES}
)

target_include_directories(guomi_gpu
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
if(GUOMI_ENABLE_CUDA)
    target_compile_definitions(guomi_gpu PUBLIC GUOMI_ENABLE_CUDA)
    target_link_libraries(guomi_gpu PUBLIC CUDA::cudart)
endif()
target_compile_options(guomi_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads 0>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

include(CTest)

# CPU-only reference & registry smoke test (always built, including -DGUOMI_ENABLE_CUDA=OFF)
add_executable(test_cpu_smoke tests/test_cpu_smoke.cpp)
target_link_libraries(test_cpu_smoke PRIVATE guomi_gpu)
add_test(NAME cpu_smoke COMMAND test_cpu_smoke)

# Scope-safe baseline comparator negative-control regression test (runs via Python3 if available)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
    add_test(NAME baseline_comparator_controls
             COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compare_baselines.py")
endif()

if(GUOMI_ENABLE_CUDA)
    # Unified compliance test suite (SM2 | SM3 | SM4 | SM9)
    add_executable(test_all tests/test_all.cu)
    target_link_libraries(test_all PRIVATE guomi_gpu)
    add_test(NAME compliance_all COMMAND test_all)

    # Unified benchmark runner (--algo all|sm2|sm3|sm4|sm9 --runs N [--json path])
    add_executable(bench_all benchmarks/bench_all.cu)
    target_include_directories(bench_all PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(bench_all PRIVATE guomi_gpu)

    # Four symmetric peer per-algorithm benchmarks
    foreach(ALGO sm2 sm3 sm4 sm9)
        add_executable(bench_${ALGO} benchmarks/bench_${ALGO}.cu)
        target_include_directories(bench_${ALGO} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(bench_${ALGO} PRIVATE guomi_gpu)
    endforeach()

    # Tier-3 Host-to-Host End-to-End benchmark (H2D + Kernel + D2H + Sync)
    add_executable(bench_e2e benchmarks/bench_e2e.cu)
    target_include_directories(bench_e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(bench_e2e PRIVATE guomi_gpu)

    # Minimal application integration example
    add_executable(demo_guomi examples/demo_guomi.cpp)
    target_link_libraries(demo_guomi PRIVATE guomi_gpu)
    add_test(NAME integration_demo COMMAND demo_guomi)

    # Optional GmSSL 3.x cross-library interoperability test suite (-DGUOMI_GMSSL_DIR=/path/to/GmSSL)
    set(GUOMI_GMSSL_DIR "" CACHE PATH "Optional path to built GmSSL 3.x root directory for cross-library interop tests")
    if(GUOMI_GMSSL_DIR)
        if(EXISTS "${GUOMI_GMSSL_DIR}/include/gmssl/sm9.h")
            find_library(GMSSL_LIB NAMES gmssl
                PATHS "${GUOMI_GMSSL_DIR}/build/bin" "${GUOMI_GMSSL_DIR}/build/lib"
                      "${GUOMI_GMSSL_DIR}/build" "${GUOMI_GMSSL_DIR}/lib" "${GUOMI_GMSSL_DIR}/lib64"
                NO_DEFAULT_PATH)
            if(GMSSL_LIB)
                message(STATUS "[guomi-gpu] Enabling GmSSL 3.x cross-library interop target: ${GMSSL_LIB}")
                add_executable(test_gmssl_interop tests/test_gmssl_interop.cu)
                target_include_directories(test_gmssl_interop PRIVATE "${GUOMI_GMSSL_DIR}/include")
                target_link_libraries(test_gmssl_interop PRIVATE guomi_gpu "${GMSSL_LIB}")
                add_test(NAME gmssl_interop COMMAND test_gmssl_interop)
            else()
                message(WARNING "[guomi-gpu] GUOMI_GMSSL_DIR='${GUOMI_GMSSL_DIR}' has headers but libgmssl was not found; skipping test_gmssl_interop")
            endif()
        else()
            message(WARNING "[guomi-gpu] GUOMI_GMSSL_DIR='${GUOMI_GMSSL_DIR}' does not contain include/gmssl/sm9.h; skipping test_gmssl_interop")
        endif()
    endif()

    # Optional OpenSSL 3.x tools: verify active compiler+headers+OpenSSL::Crypto actually expose EVP_MD_fetch
    # (catches mixed Conda 1.1.x headers + system OpenSSL 3.x library toolchains at configure time!)
    if(GUOMI_BUILD_CROSSOVER_BENCH OR GUOMI_BUILD_OPENSSL_DIFF)
        find_package(OpenSSL 3.0 REQUIRED)
        include(CheckCXXSourceCompiles)
        set(CMAKE_REQUIRED_LIBRARIES OpenSSL::Crypto)
        set(CMAKE_REQUIRED_INCLUDES  ${OPENSSL_INCLUDE_DIR})
        check_cxx_source_compiles("
            #include <openssl/evp.h>
            #include <openssl/core_names.h>
            int main() {
                EVP_MD* md = EVP_MD_fetch(nullptr, \"SM3\", nullptr);
                if (md) EVP_MD_free(md);
                return 0;
            }
        " GUOMI_OPENSSL3_EVP_FETCH_WORKS)
        unset(CMAKE_REQUIRED_LIBRARIES)
        unset(CMAKE_REQUIRED_INCLUDES)
        if(NOT GUOMI_OPENSSL3_EVP_FETCH_WORKS)
            message(FATAL_ERROR
                "[guomi-gpu] OpenSSL ${OPENSSL_VERSION} was found (${OPENSSL_INCLUDE_DIR}), but the active "
                "C++ compiler (${CMAKE_CXX_COMPILER}) failed to compile/link EVP_MD_fetch(). "
                "This typically happens when a Conda/virtual environment injects OpenSSL 1.1.x headers or "
                "compiler wrappers ahead of the system toolchain. Rebuild in a fresh build directory with "
                "a clean system PATH (e.g., env -i PATH=/usr/bin:/bin:/usr/local/cuda/bin HOME=$HOME cmake ...).")
        endif()
    endif()

    # Optional paired OpenSSL 3 CPU-vs-GPU SM3 crossover & batch-latency sweep benchmark
    if(GUOMI_BUILD_CROSSOVER_BENCH)
        find_package(OpenMP REQUIRED)
        add_executable(bench_crossover benchmarks/bench_crossover.cpp)
        target_link_libraries(bench_crossover PRIVATE guomi_gpu OpenSSL::Crypto OpenMP::OpenMP_CXX)
        message(STATUS "[guomi-gpu] Enabling bench_crossover (OpenSSL ${OPENSSL_VERSION} + OpenMP)")
    endif()

    # Optional independent OpenSSL 3.x cross-library differential test suite
    if(GUOMI_BUILD_OPENSSL_DIFF)
        add_executable(test_openssl_diff tests/test_openssl_diff.cpp)
        target_link_libraries(test_openssl_diff PRIVATE guomi_gpu OpenSSL::Crypto)
        add_test(NAME openssl_diff COMMAND test_openssl_diff)
        message(STATUS "[guomi-gpu] Enabling test_openssl_diff (OpenSSL ${OPENSSL_VERSION})")
    endif()
endif()
