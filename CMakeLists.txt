cmake_minimum_required(VERSION 3.15)
project(ncnn_demo CXX)

set(CMAKE_CXX_STANDARD 17)

set(ncnn_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn-20240820-windows-vs2022/x64/lib/cmake/ncnn")
find_package(ncnn REQUIRED)

add_executable(ncnn_demo main.cpp)
target_include_directories(ncnn_demo PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn-20240820-windows-vs2022/x64/include"
    "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ncnn_demo ncnn)
