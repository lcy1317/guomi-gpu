cmake_minimum_required(VERSION 3.18)
project(opensmx_cpp_full_consumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenSMX 13.0 REQUIRED)

add_executable(cpp_full_consumer main.cpp)
target_link_libraries(cpp_full_consumer PRIVATE OpenSMX::opensmx)
