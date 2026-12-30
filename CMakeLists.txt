cmake_minimum_required(VERSION 3.18)
project(OpenSMX VERSION 15.0.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(_OPENSMX_IS_TOP_LEVEL FALSE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_OPENSMX_IS_TOP_LEVEL TRUE)
endif()

if(_OPENSMX_IS_TOP_LEVEL)
    include(CTest)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# ----------------------------------------------------------------------------
# Build & Component Options
# ----------------------------------------------------------------------------
option(GUOMI_ENABLE_HOST_ASSIST    "Split large pageable SM3 and SM4 batches across CUDA or KUDA and host SIMD workers" ON)
option(GUOMI_ENABLE_CANN           "Enable Huawei Ascend CANN (Ascend C and ACL)" OFF)
option(GUOMI_ENABLE_MACA           "Enable MetaX MACA (mxcc)" OFF)
option(GUOMI_ENABLE_KUDA           "Enable the KUDA backend (NVIDIA Driver API)" OFF)
set(_OPENSMX_CUDA_DEFAULT ON)
if(GUOMI_ENABLE_CANN OR GUOMI_ENABLE_MACA OR GUOMI_ENABLE_KUDA)
    set(_OPENSMX_CUDA_DEFAULT OFF)
endif()
option(GUOMI_ENABLE_CUDA           "Enable NVIDIA CUDA backend" ${_OPENSMX_CUDA_DEFAULT})
option(GUOMI_ENABLE_OPENCL         "Enable OpenCL backend [Planned]" OFF)

option(GUOMI_ENABLE_SM2            "Build SM2 (GB/T 32918.2) component (requires SM3)" ON)
option(GUOMI_ENABLE_SM3            "Build SM3 (GB/T 32905) component" ON)
option(GUOMI_ENABLE_SM4            "Build SM4 (GB/T 32907) component" ON)
option(GUOMI_ENABLE_SM9            "Build SM9 (GB/T 38635.2) component" ON)
option(GUOMI_BUILD_C_API           "Build stable C99 ABI library (OpenSMX::c_api)" ON)
option(GUOMI_BUILD_SHARED_C_API    "Build OpenSMX::c_api as a shared library (recommended for C/FFI)" ON)

set(_OPENSMX_DEFAULT_TESTS OFF)
if(_OPENSMX_IS_TOP_LEVEL AND BUILD_TESTING)
    set(_OPENSMX_DEFAULT_TESTS ON)
endif()
option(GUOMI_BUILD_TESTS           "Build OpenSMX unit, compliance, and soak tests" ${_OPENSMX_DEFAULT_TESTS})
option(GUOMI_BUILD_BENCHMARKS      "Build OpenSMX benchmark executables" ${_OPENSMX_IS_TOP_LEVEL})
option(GUOMI_BUILD_EXAMPLES        "Build OpenSMX integration examples" ${_OPENSMX_IS_TOP_LEVEL})
option(GUOMI_BUILD_TOOLS           "Build OpenSMX CLI tools (opensmx_calibrate)" ${_OPENSMX_IS_TOP_LEVEL})
option(GUOMI_INSTALL               "Generate CMake install, find_package, and pkg-config rules" ${_OPENSMX_IS_TOP_LEVEL})

option(GUOMI_BUILD_CROSSOVER_BENCH "Build paired OpenSSL CPU-vs-GPU SM3 and batch-sweep benchmark" OFF)
option(GUOMI_BUILD_OPENSSL_DIFF    "Build independent OpenSSL 3.x cross-library differential test suite" OFF)

# SM2 ZA/digest depends on SM3
if(GUOMI_ENABLE_SM2 AND NOT GUOMI_ENABLE_SM3)
    message(STATUS "[OpenSMX] GUOMI_ENABLE_SM2=ON requires SM3; automatically enabling GUOMI_ENABLE_SM3")
    set(GUOMI_ENABLE_SM3 ON CACHE BOOL "Build SM3 (GB/T 32905) component" FORCE)
endif()

# The v15 library exports a single set of accelerator entry points. Keep
# the different SDKs out of each other's include paths and link interfaces.
set(_OPENSMX_ACCELERATOR "")
foreach(backend CUDA CANN MACA KUDA)
    if(GUOMI_ENABLE_${backend})
        if(_OPENSMX_ACCELERATOR)
            message(FATAL_ERROR "Conflicting backends ${_OPENSMX_ACCELERATOR} and ${backend}. Use separate build directories with only one enabled per v15 library.")
        endif()
        set(_OPENSMX_ACCELERATOR "${backend}")
    endif()
endforeach()
if(GUOMI_ENABLE_CANN)
    include(cmake/OpenSMXCANN.cmake)
elseif(GUOMI_ENABLE_MACA)
    include(cmake/OpenSMXMACA.cmake)
endif()

find_package(Threads REQUIRED)

# Keep generic binaries portable. Per-function targets and runtime CPU
# feature checks are used only when the compiler supports the intrinsics.
set(_OPENSMX_HOST_ASSIST OFF)
if((GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA) AND GUOMI_ENABLE_HOST_ASSIST AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   AND ((CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 11)
     OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14)))
    set(_OPENSMX_HOST_ASSIST ON)
endif()

if(GUOMI_ENABLE_KUDA)
    if(GUOMI_KUDA_EXTERNAL_DIR OR GUOMI_KUDA_BSP_LIB OR GUOMI_KUDA_PREFIXED_TARGETS
       OR (DEFINED GUOMI_KUDA_EMBED_MODULES AND NOT GUOMI_KUDA_EMBED_MODULES))
        message(FATAL_ERROR "OpenSMX v15 KUDA uses the bundled NVIDIA BSP, embedded modules and standard OpenSMX targets. Remove obsolete KUDA options or use a fresh build directory.")
    endif()
    enable_language(C)
    set(CMAKE_CUDA_RUNTIME_LIBRARY None)
    if(GUOMI_KUDA_NVCC AND NOT CMAKE_CUDA_COMPILER)
        set(CMAKE_CUDA_COMPILER "${GUOMI_KUDA_NVCC}")
    endif()
    if(GUOMI_KUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "${GUOMI_KUDA_ARCHITECTURES}")
    endif()
endif()

if(GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA)
    # Record whether caller explicitly supplied CMAKE_CUDA_ARCHITECTURES or CUDAARCHS
    # BEFORE enable_language(CUDA), because CMake populates a compiler default during enable_language.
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
                message(STATUS "[OpenSMX] CUDA ${CUDAToolkit_VERSION} < 13.0: defaulting to sm_80;86;89;90 "
                               "(use CUDA >= 13.0 for verified Blackwell sm_100/sm_120 builds, or pass -DCMAKE_CUDA_ARCHITECTURES=...)")
            endif()
        endif()
    endif()
    if(GUOMI_ENABLE_KUDA)
        # The KUDA loader selects a native cubin. PTX has no execution path.
        list(TRANSFORM CMAKE_CUDA_ARCHITECTURES APPEND "-real" REGEX "^[0-9]+$")
        if(CMAKE_CUDA_ARCHITECTURES MATCHES "-virtual")
            message(FATAL_ERROR "KUDA requires native GPU targets, e.g. -DCMAKE_CUDA_ARCHITECTURES=120-real")
        endif()
    endif()
    message(STATUS "[OpenSMX] CUDA ${CUDAToolkit_VERSION} | Target SM architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

message(STATUS "[OpenSMX] Components: core=ON sm2=${GUOMI_ENABLE_SM2} sm3=${GUOMI_ENABLE_SM3} sm4=${GUOMI_ENABLE_SM4} sm9=${GUOMI_ENABLE_SM9} c_api=${GUOMI_BUILD_C_API} (shared=${GUOMI_BUILD_SHARED_C_API}) cuda=${GUOMI_ENABLE_CUDA} cann=${GUOMI_ENABLE_CANN} maca=${GUOMI_ENABLE_MACA} kuda=${GUOMI_ENABLE_KUDA}")

# Helper applying consistent compiler flags, PIC, and include directories to OpenSMX library targets
function(opensmx_configure_lib target_name export_name)
    set_target_properties(${target_name} PROPERTIES
        EXPORT_NAME ${export_name}
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads 0>
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wall -Wextra>
    )
endfunction()

set(_OPENSMX_EXPORT_TARGETS "")
set(_OPENSMX_CPP_COMPONENTS "")

# ----------------------------------------------------------------------------
# 1. OpenSMX::core — HAL, Registry, GpuWorkspace, DynamicDispatcher Core
# ----------------------------------------------------------------------------
add_library(opensmx_core STATIC
    src/core/backend_selector.cpp
    src/core/algorithm_registry.cpp
    src/core/workspace.cpp
    src/core/dispatcher.cpp
    src/backends/opencl/opencl_stub.cpp
    $<$<NOT:$<BOOL:${GUOMI_ENABLE_KUDA}>>:src/backends/kuda/kuda_stub.cpp>
)
add_library(OpenSMX::core ALIAS opensmx_core)
opensmx_configure_lib(opensmx_core core)
target_link_libraries(opensmx_core PUBLIC Threads::Threads)
if(GUOMI_ENABLE_CUDA)
    target_compile_definitions(opensmx_core PUBLIC GUOMI_ENABLE_CUDA)
    target_link_libraries(opensmx_core PUBLIC CUDA::cudart)
elseif(GUOMI_ENABLE_KUDA)
    include(cmake/OpenSMXKUDA.cmake)
    opensmx_configure_kuda_core(opensmx_core)
elseif(GUOMI_ENABLE_CANN)
    opensmx_configure_cann_core(opensmx_core)
elseif(GUOMI_ENABLE_MACA)
    opensmx_configure_maca_core(opensmx_core)
endif()

function(opensmx_add_vendor_api target algo)
    if(GUOMI_ENABLE_CANN)
        opensmx_add_cann_api(${target} ${algo})
    elseif(GUOMI_ENABLE_MACA)
        opensmx_compile_maca_cu(obj src/backends/maca/${algo}/${algo}_api_cuda.cu)
        target_sources(${target} PRIVATE "${obj}")
    endif()
endfunction()

list(APPEND _OPENSMX_EXPORT_TARGETS opensmx_core)
list(APPEND _OPENSMX_CPP_COMPONENTS opensmx_core)

# ----------------------------------------------------------------------------
# 2. OpenSMX::sm3 — SM3 Hash (CPU reference + production CUDA API + Dispatcher)
# ----------------------------------------------------------------------------
if(GUOMI_ENABLE_SM3)
    set(_SM3_SOURCES
        src/backends/cpu/sm3_cpu.cpp
        src/backends/cpu/sm3_dispatch.cpp
    )
    if(GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA)
        list(APPEND _SM3_SOURCES
            src/backends/cuda/sm3/sm3_api_cuda.cu
            src/backends/cuda/sm3/sm3_host_avx2.cpp
        )
    endif()
    add_library(opensmx_sm3 STATIC ${_SM3_SOURCES})
    add_library(OpenSMX::sm3 ALIAS opensmx_sm3)
    opensmx_configure_lib(opensmx_sm3 sm3)
    opensmx_add_vendor_api(opensmx_sm3 sm3)
    target_compile_definitions(opensmx_sm3 PUBLIC GUOMI_ENABLE_SM3)
    if(_OPENSMX_HOST_ASSIST)
        target_compile_definitions(opensmx_sm3 PRIVATE OPENSMX_HOST_ASSIST)
    endif()
    target_link_libraries(opensmx_sm3 PUBLIC opensmx_core)
    list(APPEND _OPENSMX_EXPORT_TARGETS opensmx_sm3)
    list(APPEND _OPENSMX_CPP_COMPONENTS opensmx_sm3)
endif()

# ----------------------------------------------------------------------------
# 3. OpenSMX::sm4 — SM4 Block Cipher (CPU reference + production CUDA API + Dispatcher)
# ----------------------------------------------------------------------------
if(GUOMI_ENABLE_SM4)
    set(_SM4_SOURCES
        src/backends/cpu/sm4_cpu.cpp
        src/backends/cpu/sm4_dispatch.cpp
    )
    set(_OPENSMX_SM4_C90_ARCHS "")
    if(GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA)
        list(APPEND _SM4_SOURCES
            src/backends/cuda/sm4/sm4_api_cuda.cu
            src/backends/cuda/sm4/sm4_host_blocks.cpp
        )
        # Filter CUDA architectures >= 90 for the 32 KiB __grid_constant__ 96 KiB SM4-GCM kernel
        foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
            if(_arch STREQUAL "native")
                find_program(_NVIDIA_SMI nvidia-smi)
                if(_NVIDIA_SMI)
                    execute_process(
                        COMMAND ${_NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
                        OUTPUT_VARIABLE _NVSMI_CC
                        RESULT_VARIABLE _NVSMI_RC
                        OUTPUT_STRIP_TRAILING_WHITESPACE
                    )
                    if(_NVSMI_RC EQUAL 0 AND _NVSMI_CC)
                        set(_ALL_GE90 TRUE)
                        string(REPLACE "\n" ";" _CC_LIST "${_NVSMI_CC}")
                        foreach(_cc IN LISTS _CC_LIST)
                            string(STRIP "${_cc}" _cc)
                            if(_cc MATCHES "^([0-9]+)\\.")
                                if(CMAKE_MATCH_1 LESS 9)
                                    set(_ALL_GE90 FALSE)
                                endif()
                            endif()
                        endforeach()
                        if(_ALL_GE90)
                            list(APPEND _OPENSMX_SM4_C90_ARCHS "native")
                        endif()
                    endif()
                endif()
            elseif(_arch MATCHES "^([0-9]+)")
                if(CMAKE_MATCH_1 GREATER_EQUAL 90)
                    list(APPEND _OPENSMX_SM4_C90_ARCHS "${_arch}")
                endif()
            endif()
        endforeach()
        if(_OPENSMX_SM4_C90_ARCHS)
            add_library(opensmx_sm4_c90 OBJECT src/backends/cuda/sm4/sm4_gcm_c90.cu)
            set_target_properties(opensmx_sm4_c90 PROPERTIES
                POSITION_INDEPENDENT_CODE ON
                CUDA_ARCHITECTURES "${_OPENSMX_SM4_C90_ARCHS}"
            )
            target_include_directories(opensmx_sm4_c90 PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CMAKE_CURRENT_SOURCE_DIR}/src
            )
            target_compile_options(opensmx_sm4_c90 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads 0>)
            list(APPEND _SM4_SOURCES $<TARGET_OBJECTS:opensmx_sm4_c90>)
        endif()
    endif()
    add_library(opensmx_sm4 STATIC ${_SM4_SOURCES})
    add_library(OpenSMX::sm4 ALIAS opensmx_sm4)
    opensmx_configure_lib(opensmx_sm4 sm4)
    opensmx_add_vendor_api(opensmx_sm4 sm4)
    target_compile_definitions(opensmx_sm4 PUBLIC GUOMI_ENABLE_SM4)
    if(_OPENSMX_SM4_C90_ARCHS)
        target_compile_definitions(opensmx_sm4 PRIVATE OPENSMX_HAS_SM4_GCM_C90=1)
    endif()
    if(_OPENSMX_HOST_ASSIST)
        target_compile_definitions(opensmx_sm4 PRIVATE OPENSMX_HOST_ASSIST)
    endif()
    target_link_libraries(opensmx_sm4 PUBLIC opensmx_core)
    list(APPEND _OPENSMX_EXPORT_TARGETS opensmx_sm4)
    list(APPEND _OPENSMX_CPP_COMPONENTS opensmx_sm4)
endif()

# ----------------------------------------------------------------------------
# 4. OpenSMX::sm2 — SM2 ECC + DER + ZA (depends on SM3, zero SM4/SM9/benchmark code)
# ----------------------------------------------------------------------------
if(GUOMI_ENABLE_SM2)
    set(_SM2_SOURCES
        src/backends/cpu/sm2_cpu.cpp
    )
    if(GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA)
        list(APPEND _SM2_SOURCES src/backends/cuda/sm2/sm2_api_cuda.cu)
    endif()
    add_library(opensmx_sm2 STATIC ${_SM2_SOURCES})
    add_library(OpenSMX::sm2 ALIAS opensmx_sm2)
    opensmx_configure_lib(opensmx_sm2 sm2)
    opensmx_add_vendor_api(opensmx_sm2 sm2)
    if(GUOMI_ENABLE_CANN OR GUOMI_ENABLE_MACA)
        target_sources(opensmx_sm2 PRIVATE src/core/sm2_workspace_api.cpp)
    endif()
    target_compile_definitions(opensmx_sm2 PUBLIC GUOMI_ENABLE_SM2)
    target_link_libraries(opensmx_sm2 PUBLIC opensmx_sm3)
    if(GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA)
        # Keep the generated 1,507,840-byte fixed-base table out of the source tree.
        find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            set(_SM2_TABLE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/sm2")
            set(_SM2_TABLE "${_SM2_TABLE_DIR}/sm2_api_g.cuh")
            add_custom_command(
                OUTPUT "${_SM2_TABLE}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${_SM2_TABLE_DIR}"
                COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_sm2_api_comb.py"
                        -o "${_SM2_TABLE}"
                DEPENDS scripts/generate_sm2_api_comb.py scripts/generate_sm2_comb.py
                        src/backends/cuda/sm2/sm2_api_cuda.cu
                COMMENT "Generating SM2 fixed-base signing and verification table"
                VERBATIM
            )
            target_sources(opensmx_sm2 PRIVATE "${_SM2_TABLE}")
            target_include_directories(opensmx_sm2 PRIVATE "${_SM2_TABLE_DIR}")
            target_compile_definitions(opensmx_sm2 PRIVATE GUOMI_SM2_SIGNED_WINDOWS)
        else()
            message(STATUS "[OpenSMX] Python 3.8+ unavailable, using the built-in SM2 comb table")
        endif()
    endif()
    list(APPEND _OPENSMX_EXPORT_TARGETS opensmx_sm2)
    list(APPEND _OPENSMX_CPP_COMPONENTS opensmx_sm2)
endif()

# ----------------------------------------------------------------------------
# 5. OpenSMX::sm9 — SM9 Pairing Schemes (IBS / IBE-KEM / KA, zero benchmark code)
# ----------------------------------------------------------------------------
if(GUOMI_ENABLE_SM9)
    set(_SM9_SOURCES
        src/backends/cpu/sm9_cpu_stubs.cpp
    )
    if(GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA)
        list(APPEND _SM9_SOURCES
            src/backends/cuda/sm9/sm9_api_cuda.cu
            src/backends/cuda/sm9/sm9_small_pairing.cu
            src/backends/cuda/sm9/sm9_public_pairing.cpp
        )
    elseif(GUOMI_ENABLE_MACA)
        list(APPEND _SM9_SOURCES src/backends/cuda/sm9/sm9_public_pairing.cpp)
    endif()
    add_library(opensmx_sm9 STATIC ${_SM9_SOURCES})
    add_library(OpenSMX::sm9 ALIAS opensmx_sm9)
    opensmx_configure_lib(opensmx_sm9 sm9)
    opensmx_add_vendor_api(opensmx_sm9 sm9)
    target_compile_definitions(opensmx_sm9 PUBLIC GUOMI_ENABLE_SM9)
    target_link_libraries(opensmx_sm9 PUBLIC opensmx_core)
    if(GUOMI_ENABLE_CUDA OR GUOMI_ENABLE_KUDA)
        find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            set(_SM9_TABLE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/sm9")
            set(_SM9_TABLE "${_SM9_TABLE_DIR}/sm9_p1_w8.cuh")
            add_custom_command(
                OUTPUT "${_SM9_TABLE}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${_SM9_TABLE_DIR}"
                COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_sm9_window_bases.py"
                        --p1-w8 "${_SM9_TABLE}"
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                DEPENDS scripts/generate_sm9_window_bases.py
                        src/backends/cuda/sm9/sm9_fp.cuh src/backends/cuda/sm9/sm9_curve.cuh
                COMMENT "Generating SM9 public P1 radix-256 table"
                VERBATIM
            )
            target_sources(opensmx_sm9 PRIVATE "${_SM9_TABLE}")
            target_include_directories(opensmx_sm9 PRIVATE "${_SM9_TABLE_DIR}")
            target_compile_definitions(opensmx_sm9 PRIVATE GUOMI_SM9_P1_W8)
        else()
            message(STATUS "[OpenSMX] Python 3.8+ unavailable, using the built-in SM9 P1 radix-16 table")
        endif()
    endif()
    list(APPEND _OPENSMX_EXPORT_TARGETS opensmx_sm9)
    list(APPEND _OPENSMX_CPP_COMPONENTS opensmx_sm9)
endif()

# ----------------------------------------------------------------------------
# 6. OpenSMX::opensmx (C++ umbrella) & guomi_gpu (backwards-compatible umbrella)
# ----------------------------------------------------------------------------
add_library(opensmx INTERFACE)
add_library(OpenSMX::opensmx ALIAS opensmx)
set_target_properties(opensmx PROPERTIES EXPORT_NAME opensmx)
target_link_libraries(opensmx INTERFACE ${_OPENSMX_CPP_COMPONENTS})
list(APPEND _OPENSMX_EXPORT_TARGETS opensmx)

add_library(guomi_gpu INTERFACE)
target_link_libraries(guomi_gpu INTERFACE opensmx)

# ----------------------------------------------------------------------------
# 7. OpenSMX::c_api — Stable C99 ABI Library (SOVERSION 1)
# ----------------------------------------------------------------------------
if(GUOMI_BUILD_C_API)
    if(GUOMI_BUILD_SHARED_C_API)
        add_library(opensmx_c SHARED src/c_api/opensmx_c.cpp)
        target_compile_definitions(opensmx_c PRIVATE OPENSMX_C_BUILDING_SHARED)
        set_target_properties(opensmx_c PROPERTIES
            VERSION ${PROJECT_VERSION}
            SOVERSION 1
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
            INSTALL_RPATH_USE_LINK_PATH TRUE
        )
        if(UNIX AND NOT APPLE)
            target_link_options(opensmx_c PRIVATE -Wl,--exclude-libs,ALL)
        endif()
        target_link_libraries(opensmx_c PRIVATE ${_OPENSMX_CPP_COMPONENTS})
    else()
        add_library(opensmx_c STATIC src/c_api/opensmx_c.cpp)
        target_link_libraries(opensmx_c PUBLIC ${_OPENSMX_CPP_COMPONENTS})
    endif()
    add_library(OpenSMX::c_api ALIAS opensmx_c)
    opensmx_configure_lib(opensmx_c c_api)
    list(APPEND _OPENSMX_EXPORT_TARGETS opensmx_c)
endif()

# ----------------------------------------------------------------------------
# 8. Internal Benchmark & Compliance Verification Drivers (NEVER installed!)
# ----------------------------------------------------------------------------
set(_OPENSMX_BENCH_DRIVERS "")
if(_OPENSMX_ACCELERATOR AND (GUOMI_BUILD_TESTS OR GUOMI_BUILD_BENCHMARKS))
    foreach(algo sm2 sm3 sm4 sm9)
        string(TOUPPER "${algo}" component)
        if(NOT GUOMI_ENABLE_${component})
            continue()
        endif()
        set(driver opensmx_bench_${algo})
        if(GUOMI_ENABLE_CANN)
            add_library(${driver} STATIC src/backends/cann/${algo}/${algo}_cann_bench.cpp)
            target_compile_options(${driver} PRIVATE -O3)
        elseif(GUOMI_ENABLE_MACA)
            opensmx_compile_maca_cu(obj src/backends/maca/${algo}/${algo}_cuda.cu)
            add_library(${driver} STATIC "${obj}")
            set_target_properties(${driver} PROPERTIES LINKER_LANGUAGE CXX)
        else()
            add_library(${driver} STATIC src/backends/cuda/${algo}/${algo}_cuda.cu)
            target_compile_options(${driver} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads 0>)
        endif()
        target_include_directories(${driver} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(${driver} PUBLIC opensmx_${algo})
        list(APPEND _OPENSMX_BENCH_DRIVERS ${driver})
    endforeach()
    add_library(opensmx_bench_hooks OBJECT src/core/bench_hooks_register.cpp)
    target_include_directories(opensmx_bench_hooks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(opensmx_bench_hooks PUBLIC ${_OPENSMX_CPP_COMPONENTS})
endif()

# ----------------------------------------------------------------------------
# Use the native SDK only for accelerator translation units.
function(opensmx_add_harness target src)
    if(GUOMI_ENABLE_MACA)
        opensmx_compile_maca_cu(obj "${src}")
        add_executable(${target} "${obj}" ${ARGN})
        set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
    else()
        if(GUOMI_ENABLE_CANN)
            set_source_files_properties("${src}" PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
        endif()
        add_executable(${target} "${src}" ${ARGN})
    endif()
endfunction()

# ----------------------------------------------------------------------------
# 9. CLI Tools (opensmx_calibrate)
# ----------------------------------------------------------------------------
if(GUOMI_BUILD_TOOLS)
    add_executable(opensmx_calibrate tools/opensmx_calibrate.cpp)
    target_link_libraries(opensmx_calibrate PRIVATE opensmx)
    target_compile_options(opensmx_calibrate PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3 -Wall -Wextra>
    )
endif()

# ----------------------------------------------------------------------------
# 10. Tests (gated by GUOMI_BUILD_TESTS; OFF by default when used as subproject)
# ----------------------------------------------------------------------------
if(GUOMI_BUILD_TESTS)
    if(GUOMI_ENABLE_KUDA AND GUOMI_BUILD_C_API AND GUOMI_ENABLE_SM3)
        add_executable(test_kuda_v15 tests/test_kuda_v15.cpp)
        target_link_libraries(test_kuda_v15 PRIVATE opensmx opensmx_c)
        add_test(NAME kuda_v15_dispatch COMMAND test_kuda_v15)
        set_tests_properties(kuda_v15_dispatch PROPERTIES
            ENVIRONMENT "GUOMI_GPU_BACKEND=kuda" SKIP_RETURN_CODE 77)
    endif()
    # CPU-only reference & registry smoke test
    if(GUOMI_ENABLE_SM2 AND GUOMI_ENABLE_SM3 AND GUOMI_ENABLE_SM4)
        add_executable(test_cpu_smoke tests/test_cpu_smoke.cpp)
        target_link_libraries(test_cpu_smoke PRIVATE opensmx)
        add_test(NAME cpu_smoke COMMAND test_cpu_smoke)
    endif()

    # v13.0 Engineering test suite (workspace reuse, multi-stream concurrency, DER-to-bitmap,
    # SM9 MPK cache, dynamic dispatcher, and C99 ABI sanity — works in partial & CPU-only builds too!)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v13_engineering.cpp")
        add_executable(test_v13_engineering tests/test_v13_engineering.cpp)
        target_include_directories(test_v13_engineering PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(test_v13_engineering PRIVATE opensmx)
        if(GUOMI_BUILD_C_API)
            target_compile_definitions(test_v13_engineering PRIVATE GUOMI_BUILD_C_API)
            target_link_libraries(test_v13_engineering PRIVATE opensmx_c)
        endif()
        target_compile_definitions(test_v13_engineering PRIVATE
            OPENSMX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        target_compile_options(test_v13_engineering PRIVATE
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3 -Wall -Wextra>
        )
        add_test(NAME v13_engineering COMMAND test_v13_engineering)
        if(GUOMI_ENABLE_KUDA)
            # This test checks batch crossover. Only the dedicated dispatch
            # test above should force KUDA for small batches.
            set_tests_properties(v13_engineering PROPERTIES ENVIRONMENT "GUOMI_GPU_BACKEND=auto")
        endif()
    endif()

    # Scope-safe baseline comparator negative-control regression test
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_FOUND)
        add_test(NAME baseline_comparator_controls
                 COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compare_baselines.py")
    endif()

    if(_OPENSMX_ACCELERATOR)
        # Unified compliance test suite (SM2 | SM3 | SM4 | SM9)
        if(GUOMI_ENABLE_SM2 AND GUOMI_ENABLE_SM3 AND GUOMI_ENABLE_SM4 AND GUOMI_ENABLE_SM9)
            opensmx_add_harness(test_all tests/test_all.cu $<TARGET_OBJECTS:opensmx_bench_hooks>)
            target_include_directories(test_all PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
            target_link_libraries(test_all PRIVATE ${_OPENSMX_BENCH_DRIVERS})
            add_test(NAME compliance_all COMMAND test_all)
        endif()

        # Sustained multi-stream stability & zero-leak soak test (exit 77 = CTest Skipped when no GPU)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stability_soak.cpp")
            add_executable(test_stability_soak tests/test_stability_soak.cpp)
            target_link_libraries(test_stability_soak PRIVATE opensmx)
            target_compile_options(test_stability_soak PRIVATE
                $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3 -Wall -Wextra>
            )
            add_test(NAME v13_stability_soak COMMAND test_stability_soak --seconds 3 --streams 4)
            set_tests_properties(v13_stability_soak PROPERTIES SKIP_RETURN_CODE 77)
        endif()

        # Optional GmSSL 3.x cross-library interoperability test suite
        set(GUOMI_GMSSL_DIR "" CACHE PATH "Optional path to built GmSSL 3.x root directory for cross-library interop tests")
        if(GUOMI_GMSSL_DIR AND GUOMI_ENABLE_SM2 AND GUOMI_ENABLE_SM4 AND GUOMI_ENABLE_SM9)
            if(EXISTS "${GUOMI_GMSSL_DIR}/include/gmssl/sm9.h")
                find_library(GMSSL_LIB NAMES gmssl
                    PATHS "${GUOMI_GMSSL_DIR}/build/bin" "${GUOMI_GMSSL_DIR}/build/lib"
                          "${GUOMI_GMSSL_DIR}/build" "${GUOMI_GMSSL_DIR}/lib" "${GUOMI_GMSSL_DIR}/lib64"
                    NO_DEFAULT_PATH)
                if(GMSSL_LIB)
                    message(STATUS "[OpenSMX] Enabling GmSSL 3.x cross-library interop target: ${GMSSL_LIB}")
                    # Pure host test. Its external include path must reach the compiler.
                    if(GUOMI_ENABLE_MACA)
                        set_source_files_properties(tests/test_gmssl_interop.cu PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
                        add_executable(test_gmssl_interop tests/test_gmssl_interop.cu)
                    else()
                        opensmx_add_harness(test_gmssl_interop tests/test_gmssl_interop.cu)
                    endif()
                    target_include_directories(test_gmssl_interop PRIVATE "${GUOMI_GMSSL_DIR}/include")
                    target_link_libraries(test_gmssl_interop PRIVATE opensmx "${GMSSL_LIB}")
                    add_test(NAME gmssl_interop COMMAND test_gmssl_interop)
                else()
                    message(WARNING "[OpenSMX] GUOMI_GMSSL_DIR='${GUOMI_GMSSL_DIR}' has headers but libgmssl was not found; skipping test_gmssl_interop")
                endif()
            else()
                message(WARNING "[OpenSMX] GUOMI_GMSSL_DIR='${GUOMI_GMSSL_DIR}' does not contain include/gmssl/sm9.h; skipping test_gmssl_interop")
            endif()
        endif()
    endif()
endif()

# ----------------------------------------------------------------------------
# 11. Benchmarks & Examples (gated cleanly)
# ----------------------------------------------------------------------------
if(_OPENSMX_ACCELERATOR)
    if(GUOMI_BUILD_BENCHMARKS)
        if(GUOMI_ENABLE_SM2 AND GUOMI_ENABLE_SM3 AND GUOMI_ENABLE_SM4 AND GUOMI_ENABLE_SM9)
            opensmx_add_harness(bench_all benchmarks/bench_all.cu $<TARGET_OBJECTS:opensmx_bench_hooks>)
            target_include_directories(bench_all PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
            target_link_libraries(bench_all PRIVATE ${_OPENSMX_BENCH_DRIVERS})

            opensmx_add_harness(bench_e2e benchmarks/bench_e2e.cu)
            target_include_directories(bench_e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
            target_link_libraries(bench_e2e PRIVATE opensmx)
        endif()

        if(GUOMI_ENABLE_SM3 AND GUOMI_ENABLE_SM9)
            add_executable(bench_workspace benchmarks/bench_workspace.cpp)
            target_link_libraries(bench_workspace PRIVATE opensmx)
            target_compile_options(bench_workspace PRIVATE
                $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3 -Wall -Wextra>
            )
        endif()
    endif()

    if(GUOMI_BUILD_EXAMPLES AND GUOMI_ENABLE_SM2 AND GUOMI_ENABLE_SM3 AND GUOMI_ENABLE_SM4 AND GUOMI_ENABLE_SM9)
        add_executable(demo_guomi examples/demo_guomi.cpp)
        target_link_libraries(demo_guomi PRIVATE opensmx)
        if(GUOMI_BUILD_TESTS)
            add_test(NAME integration_demo COMMAND demo_guomi)
        endif()
    endif()

    # Optional OpenSSL 3.x targets (verify EVP_MD_fetch works with active toolchain)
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
                "[OpenSMX] OpenSSL ${OPENSSL_VERSION} was found (${OPENSSL_INCLUDE_DIR}), but the active "
                "C++ compiler (${CMAKE_CXX_COMPILER}) failed to compile/link EVP_MD_fetch(). "
                "Rebuild in a fresh build directory with a clean system PATH.")
        endif()
    endif()

    if(GUOMI_BUILD_CROSSOVER_BENCH AND GUOMI_ENABLE_SM2 AND GUOMI_ENABLE_SM3 AND GUOMI_ENABLE_SM4 AND GUOMI_ENABLE_SM9)
        find_package(OpenMP REQUIRED)
        add_executable(bench_crossover benchmarks/bench_crossover.cpp)
        target_link_libraries(bench_crossover PRIVATE opensmx OpenSSL::Crypto OpenMP::OpenMP_CXX)
        message(STATUS "[OpenSMX] Enabling bench_crossover (OpenSSL ${OPENSSL_VERSION} + OpenMP)")
    endif()

    if(GUOMI_BUILD_OPENSSL_DIFF AND GUOMI_BUILD_TESTS AND GUOMI_ENABLE_SM2 AND GUOMI_ENABLE_SM3 AND GUOMI_ENABLE_SM4 AND GUOMI_ENABLE_SM9)
        add_executable(test_openssl_diff tests/test_openssl_diff.cpp)
        target_link_libraries(test_openssl_diff PRIVATE opensmx OpenSSL::Crypto)
        add_test(NAME openssl_diff COMMAND test_openssl_diff)
        message(STATUS "[OpenSMX] Enabling test_openssl_diff (OpenSSL ${OPENSSL_VERSION})")
    endif()
endif()

# ----------------------------------------------------------------------------
# 12. Standard CMake Install, find_package(OpenSMX), and pkg-config Export
# ----------------------------------------------------------------------------
if(GUOMI_INSTALL)
    if(GUOMI_ENABLE_KUDA)
        install(FILES src/backends/kuda/LICENSE
            DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/OpenSMX/kuda)
        install(FILES third_party/kuda/LICENSE third_party/kuda/UPSTREAM.md
            DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/OpenSMX/libkuda)
    endif()
    install(TARGETS ${_OPENSMX_EXPORT_TARGETS}
        EXPORT OpenSMXTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    if(GUOMI_BUILD_TOOLS)
        install(TARGETS opensmx_calibrate
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        )
    endif()
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/guomi_gpu
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h"
    )

    set(_OPENSMX_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/OpenSMX")
    install(EXPORT OpenSMXTargets
        FILE OpenSMXTargets.cmake
        NAMESPACE OpenSMX::
        DESTINATION ${_OPENSMX_CMAKE_INSTALL_DIR}
    )

    # Boolean literals for OpenSMXConfig.cmake
    foreach(_OPT GUOMI_ENABLE_CUDA GUOMI_ENABLE_KUDA GUOMI_ENABLE_CANN GUOMI_ENABLE_MACA GUOMI_ENABLE_SM2 GUOMI_ENABLE_SM3 GUOMI_ENABLE_SM4 GUOMI_ENABLE_SM9 GUOMI_BUILD_C_API GUOMI_BUILD_SHARED_C_API)
        if(${_OPT})
            set(${_OPT}_BOOL TRUE)
        else()
            set(${_OPT}_BOOL FALSE)
        endif()
    endforeach()

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/OpenSMXConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/OpenSMXConfig.cmake
        INSTALL_DESTINATION ${_OPENSMX_CMAKE_INSTALL_DIR}
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/OpenSMXConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/OpenSMXConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/OpenSMXConfigVersion.cmake
        DESTINATION ${_OPENSMX_CMAKE_INSTALL_DIR}
    )

    # pkg-config files (relocatable via ${pcfiledir})
    file(RELATIVE_PATH OPENSMX_PC_REL_PREFIX "/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/")
    string(REGEX REPLACE "/$" "" OPENSMX_PC_REL_PREFIX "${OPENSMX_PC_REL_PREFIX}")
    set(OPENSMX_PC_CFLAGS "")
    set(OPENSMX_PC_LIBS "")
    if(GUOMI_ENABLE_SM9)
        string(APPEND OPENSMX_PC_CFLAGS " -DGUOMI_ENABLE_SM9")
        string(APPEND OPENSMX_PC_LIBS " -lopensmx_sm9")
    endif()
    if(GUOMI_ENABLE_SM2)
        string(APPEND OPENSMX_PC_CFLAGS " -DGUOMI_ENABLE_SM2")
        string(APPEND OPENSMX_PC_LIBS " -lopensmx_sm2")
    endif()
    if(GUOMI_ENABLE_SM4)
        string(APPEND OPENSMX_PC_CFLAGS " -DGUOMI_ENABLE_SM4")
        string(APPEND OPENSMX_PC_LIBS " -lopensmx_sm4")
    endif()
    if(GUOMI_ENABLE_SM3)
        string(APPEND OPENSMX_PC_CFLAGS " -DGUOMI_ENABLE_SM3")
        string(APPEND OPENSMX_PC_LIBS " -lopensmx_sm3")
    endif()
    string(APPEND OPENSMX_PC_LIBS " -lopensmx_core")
    set(OPENSMX_PC_LIBS_PRIVATE "-lpthread -lm")
    set(OPENSMX_PC_C_LIBS_PRIVATE "")
    if(GUOMI_ENABLE_CUDA)
        string(APPEND OPENSMX_PC_CFLAGS " -DGUOMI_ENABLE_CUDA")
        set(OPENSMX_PC_LIBS_PRIVATE "-L${CUDAToolkit_LIBRARY_DIR} -Wl,-rpath,${CUDAToolkit_LIBRARY_DIR} -lcudart -lpthread -lm")
    elseif(GUOMI_ENABLE_KUDA)
        string(APPEND OPENSMX_PC_CFLAGS " -DGUOMI_ENABLE_KUDA")
        set(OPENSMX_PC_LIBS_PRIVATE "-lcuda -ldl -lpthread -lm")
    elseif(GUOMI_ENABLE_CANN)
        string(APPEND OPENSMX_PC_CFLAGS " -DGUOMI_ENABLE_CANN")
        set(OPENSMX_PC_LIBS_PRIVATE "-L${GUOMI_ASCEND_HOME}/lib64 -Wl,-rpath,${GUOMI_ASCEND_HOME}/lib64")
        foreach(lib IN LISTS _OPENSMX_CANN_LIBS)
            string(APPEND OPENSMX_PC_LIBS_PRIVATE " -l${lib}")
        endforeach()
        string(APPEND OPENSMX_PC_LIBS_PRIVATE " -lpthread -lm")
    elseif(GUOMI_ENABLE_MACA)
        string(APPEND OPENSMX_PC_CFLAGS " -DGUOMI_ENABLE_MACA")
        set(OPENSMX_PC_LIBS_PRIVATE "-L${GUOMI_MACA_PATH}/lib -Wl,-rpath,${GUOMI_MACA_PATH}/lib -lmcruntime -lruntime_cu -lmccompiler -lpthread -lm")
    endif()
    if(GUOMI_BUILD_C_API AND NOT GUOMI_BUILD_SHARED_C_API)
        set(OPENSMX_PC_C_LIBS_PRIVATE "${OPENSMX_PC_LIBS} ${OPENSMX_PC_LIBS_PRIVATE} -lstdc++")
    endif()
    string(STRIP "${OPENSMX_PC_CFLAGS}" OPENSMX_PC_CFLAGS)
    string(STRIP "${OPENSMX_PC_LIBS}" OPENSMX_PC_LIBS)

    configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/opensmx.pc.in
        ${CMAKE_CURRENT_BINARY_DIR}/opensmx.pc
        @ONLY
    )
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/opensmx.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
    )
    if(GUOMI_BUILD_C_API)
        configure_file(
            ${CMAKE_CURRENT_SOURCE_DIR}/cmake/opensmx-c.pc.in
            ${CMAKE_CURRENT_BINARY_DIR}/opensmx-c.pc
            @ONLY
        )
        install(FILES ${CMAKE_CURRENT_BINARY_DIR}/opensmx-c.pc
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
        )
    endif()
endif()

if(GUOMI_ENABLE_KUDA)
    opensmx_configure_kuda_targets()
endif()
