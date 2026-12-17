cmake_minimum_required(VERSION 3.18)
project(opensmx_sm3_consumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenSMX 13.0 REQUIRED COMPONENTS sm3)

add_executable(sm3_consumer main.cpp)
target_link_libraries(sm3_consumer PRIVATE OpenSMX::sm3)
