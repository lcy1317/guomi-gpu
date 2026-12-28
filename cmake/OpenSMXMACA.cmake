# MACA uses mxcc for device translation units and the project's C++ compiler
# for the host API, consumers and final link. CUDA language support is unused.
set(GUOMI_MACA_PATH "/opt/maca" CACHE PATH "MetaX MACA SDK root")
set(GUOMI_MACA_ARCH "native" CACHE STRING "MetaX MACA offload architecture")
find_program(GUOMI_MXCC NAMES mxcc
    HINTS "${GUOMI_MACA_PATH}/mxgpu_llvm/bin" "${GUOMI_MACA_PATH}/bin" REQUIRED)

function(opensmx_configure_maca_core target)
    target_compile_definitions(${target} PUBLIC GUOMI_ENABLE_MACA)
    target_include_directories(${target} SYSTEM PUBLIC
        "$<BUILD_INTERFACE:${GUOMI_MACA_PATH}/tools/cu-bridge/include>"
        "$<BUILD_INTERFACE:${GUOMI_MACA_PATH}/include>"
        "$<BUILD_INTERFACE:${GUOMI_MACA_PATH}/include/mcr>"
        "$<BUILD_INTERFACE:${GUOMI_MACA_PATH}/include/common>"
    )
    target_link_directories(${target} PUBLIC "${GUOMI_MACA_PATH}/lib")
    target_link_libraries(${target} PUBLIC mcruntime runtime_cu mccompiler)
    target_link_options(${target} PUBLIC "-Wl,-rpath,${GUOMI_MACA_PATH}/lib")
endfunction()

# Keep mxcc flags and feature definitions independent of the host compiler.
# A separate object directory per SDK, architecture and component set avoids
# reusing stale objects after a reconfigure, including with Makefile generators.
set(_OPENSMX_MACA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(_OPENSMX_MACA_FLAGS
    -x maca -offload-arch "${GUOMI_MACA_ARCH}" -O3 -fPIC -std=c++17
    -Wno-maca-min-blocks-per-multiprocessor
    "-I${_OPENSMX_MACA_ROOT}/include"
    "-I${_OPENSMX_MACA_ROOT}/src"
    "-I${GUOMI_MACA_PATH}/tools/cu-bridge/include"
    "-I${GUOMI_MACA_PATH}/include"
    -DGUOMI_ENABLE_MACA
    "--maca-path=${GUOMI_MACA_PATH}"
)
foreach(_algo SM2 SM3 SM4 SM9)
    if(GUOMI_ENABLE_${_algo})
        list(APPEND _OPENSMX_MACA_FLAGS "-DGUOMI_ENABLE_${_algo}")
    endif()
endforeach()
string(SHA256 _OPENSMX_MACA_ID "${GUOMI_MXCC};${_OPENSMX_MACA_FLAGS}")
string(SUBSTRING "${_OPENSMX_MACA_ID}" 0 16 _OPENSMX_MACA_ID)
file(GLOB _OPENSMX_MACA_COMMON_DEPS CONFIGURE_DEPENDS
    "${_OPENSMX_MACA_ROOT}/include/guomi_gpu/*.h"
    "${_OPENSMX_MACA_ROOT}/src/core/*.h"
    "${_OPENSMX_MACA_ROOT}/src/backends/maca/*.cuh"
)

# rel_cu is relative to the OpenSMX source root. Targets consisting only of
# external objects need LINKER_LANGUAGE CXX on the calling side.
function(opensmx_compile_maca_cu out_obj_var rel_cu)
    set(_src "${_OPENSMX_MACA_ROOT}/${rel_cu}")
    get_filename_component(_dir "${_src}" DIRECTORY)
    file(GLOB _local_headers CONFIGURE_DEPENDS "${_dir}/*.cuh" "${_dir}/*.h")
    if(rel_cu STREQUAL "src/backends/maca/sm9/sm9_api_cuda.cu")
        list(APPEND _local_headers "${_OPENSMX_MACA_ROOT}/src/backends/cuda/sm9/sm9_public_pairing.h")
    endif()
    set(_obj "${CMAKE_CURRENT_BINARY_DIR}/maca_objs/${_OPENSMX_MACA_ID}/${rel_cu}.maca.o")
    get_filename_component(_obj_dir "${_obj}" DIRECTORY)
    add_custom_command(
        OUTPUT "${_obj}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_obj_dir}"
        COMMAND "${GUOMI_MXCC}" ${_OPENSMX_MACA_FLAGS} -c "${_src}" -o "${_obj}"
        DEPENDS "${_src}" "${GUOMI_MXCC}" "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
                ${_OPENSMX_MACA_COMMON_DEPS} ${_local_headers}
        COMMENT "[MACA mxcc] Compiling ${rel_cu}"
        VERBATIM
    )
    set_source_files_properties("${_obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    set(${out_obj_var} "${_obj}" PARENT_SCOPE)
endfunction()

message(STATUS "[OpenSMX] MACA mxcc=${GUOMI_MXCC} arch=${GUOMI_MACA_ARCH} sdk=${GUOMI_MACA_PATH}")
