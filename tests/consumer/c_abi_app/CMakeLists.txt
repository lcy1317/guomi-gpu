cmake_minimum_required(VERSION 3.18)
project(opensmx_c_abi_consumer LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

find_package(OpenSMX 15.0 REQUIRED COMPONENTS c_api)

add_executable(c_abi_consumer main.c)
target_link_libraries(c_abi_consumer PRIVATE OpenSMX::c_api)
if(NOT OPENSMX_SHARED_C_API)
    # Keep main.c strictly C99. The static implementation requires a C++ linker.
    enable_language(CXX)
    set_target_properties(c_abi_consumer PROPERTIES LINKER_LANGUAGE CXX)
endif()
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(c_abi_consumer PRIVATE -Wall -Wextra -Werror)
endif()
