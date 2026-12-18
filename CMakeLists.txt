cmake_minimum_required(VERSION 3.16)
project(rk3588_npu_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# RKNN headers/libs are provided by the RK3588 board (librknnrt.so + rknn_api.h).
# On the board this project can also be built directly with g++, since CMake is optional there.
set(RKNN_INCLUDE_DIR "/usr/include" CACHE PATH "Directory containing rknn_api.h")
set(RKNN_LIB_DIR "/usr/lib" CACHE PATH "Directory containing librknnrt.so")

add_executable(rknn_runtime_bench src/rknn_runtime_bench.cpp)
target_include_directories(rknn_runtime_bench PRIVATE "${RKNN_INCLUDE_DIR}")
target_compile_options(rknn_runtime_bench PRIVATE -O2 -Wall -Wextra -Wpedantic)
target_link_directories(rknn_runtime_bench PRIVATE "${RKNN_LIB_DIR}")
target_link_libraries(rknn_runtime_bench PRIVATE rknnrt)
