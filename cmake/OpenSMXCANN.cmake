# Ascend C is compiled separately from the normal C++ host translation units.
set(GUOMI_CANN_ARCH "dav-2201" CACHE STRING "Target NPU architecture (Ascend 910B)")
set(_ascend_home "$ENV{ASCEND_HOME_PATH}")
if(NOT _ascend_home)
    set(_ascend_home "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(GUOMI_ASCEND_HOME "${_ascend_home}" CACHE PATH "Ascend CANN toolkit root")
if(NOT EXISTS "${GUOMI_ASCEND_HOME}/include/acl/acl.h")
    message(FATAL_ERROR "CANN requires the toolkit. Source set_env.sh or specify GUOMI_ASCEND_HOME.")
endif()
find_program(GUOMI_BISHENG_EXECUTABLE NAMES bisheng
    HINTS "${GUOMI_ASCEND_HOME}/bin" "/usr/local/Ascend/cann/bin" REQUIRED)
message(STATUS "[OpenSMX] Ascend ${GUOMI_CANN_ARCH} | bisheng=${GUOMI_BISHENG_EXECUTABLE}")
set(_OPENSMX_CANN_LIBS ascendc_runtime ascendcl runtime register error_manager
    profapi ge_common_base unified_dlog mmpa ascend_dump c_sec dl)

function(opensmx_configure_cann_core target)
    target_sources(${target} PRIVATE src/backends/cann/cann_runtime.cpp)
    target_compile_definitions(${target} PUBLIC GUOMI_ENABLE_CANN)
    target_include_directories(${target} SYSTEM PUBLIC "${GUOMI_ASCEND_HOME}/include")
    target_link_directories(${target} PUBLIC "${GUOMI_ASCEND_HOME}/lib64")
    target_link_options(${target} PUBLIC "-Wl,-rpath,${GUOMI_ASCEND_HOME}/lib64")
    target_link_libraries(${target} PUBLIC ${_OPENSMX_CANN_LIBS})
endfunction()

function(opensmx_add_cann_api target algo)
    set(dir "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/cann")
    set(tik "${GUOMI_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/tikcfw")
    set(out "${CMAKE_CURRENT_BINARY_DIR}/asc_objs/${target}/${GUOMI_CANN_ARCH}")
    file(MAKE_DIRECTORY "${out}")
    target_sources(${target} PRIVATE "${dir}/${algo}/${algo}_cann_api.cpp")
    if(algo STREQUAL "sm9")
        set(kernels sm9_cann_core_kernels sm9_cann_scheme_kernels)
    else()
        set(kernels ${algo}_cann_kernels)
    endif()
    file(GLOB headers CONFIGURE_DEPENDS "${dir}/*.h" "${dir}/common/*.h" "${dir}/${algo}/*.h")
    foreach(kernel IN LISTS kernels)
        set(src "${dir}/${algo}/${kernel}.asc.cpp")
        set(obj "${out}/${kernel}.asc.o")
        add_custom_command(
            OUTPUT "${obj}"
            COMMAND "${GUOMI_BISHENG_EXECUTABLE}" "--npu-arch=${GUOMI_CANN_ARCH}"
                -O2 -fPIC -x asc -c -DGUOMI_ENABLE_CANN
                "-I${CMAKE_CURRENT_SOURCE_DIR}/include" "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
                "-I${GUOMI_ASCEND_HOME}/include"
                "-I${tik}" "-I${tik}/impl" "-I${tik}/interface" "${src}" -o "${obj}"
            DEPENDS "${src}" ${headers} "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
            COMMENT "[Ascend C] Compiling ${kernel} for ${GUOMI_CANN_ARCH}"
            VERBATIM)
        set_source_files_properties("${obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
        target_sources(${target} PRIVATE "${obj}")
    endforeach()
endfunction()
