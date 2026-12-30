# The CUDA compiler generates the same v15 device modules as CUDA. Only
# KUDA targets bind their host stubs to the private Driver API adapter.
function(opensmx_configure_kuda_core target)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        message(FATAL_ERROR "The bundled KUDA BSP requires Linux and NVIDIA nvcc")
    endif()
    set(dir "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/kuda")
    set(vendor "${CMAKE_CURRENT_SOURCE_DIR}/third_party/kuda")
    add_library(opensmx_kuda_adapter OBJECT
        ${dir}/bridge.c ${dir}/host.cpp ${dir}/modules.cpp
        ${vendor}/src/api.c ${vendor}/src/backend_sim.c ${vendor}/src/bsp_default.c
        ${vendor}/src/cubin.c ${vendor}/src/fatbin.c ${vendor}/src/graph.c
        ${vendor}/src/kfatbin.c ${vendor}/src/launch.c ${vendor}/src/mem.c
        ${vendor}/src/module.c ${vendor}/src/occupancy.c ${vendor}/src/qmd.c
        ${vendor}/src/stream.c)
    set_target_properties(opensmx_kuda_adapter PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(opensmx_kuda_adapter PRIVATE
        ${vendor}/include ${vendor}/src ${CUDAToolkit_INCLUDE_DIRS})
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:opensmx_kuda_adapter>)
    target_compile_definitions(${target} PUBLIC GUOMI_ENABLE_KUDA)
    target_link_libraries(${target} PUBLIC CUDA::cuda_driver ${CMAKE_DL_LIBS})
endfunction()

function(opensmx_configure_kuda_targets)
    set(prefix "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/kuda/redirect.h")
    get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
        if(target STREQUAL "opensmx_kuda_adapter")
            continue()
        endif()
        get_target_property(kind ${target} TYPE)
        if(kind MATCHES "^(STATIC_LIBRARY|SHARED_LIBRARY|OBJECT_LIBRARY|EXECUTABLE)$")
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=--compress-mode=none;-Xcompiler=-include,${prefix}>"
                "$<$<COMPILE_LANGUAGE:CXX>:-include;${prefix}>")
        endif()
    endforeach()
endfunction()
