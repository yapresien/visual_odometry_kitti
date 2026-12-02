cmake_minimum_required(VERSION 3.16)
project(sgbm_cuda CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

add_executable(sgbm_cuda main.cpp)

target_include_directories(sgbm_cuda PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sgbm_cuda PRIVATE ${OpenCV_LIBS} Threads::Threads)

# Use -O3 for fast playback; switch to -O0 -g only if debugging in gdb
target_compile_options(sgbm_cuda PRIVATE -O3)
