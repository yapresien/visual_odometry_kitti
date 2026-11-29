cmake_minimum_required(VERSION 3.16)
project(kitti_vo VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(OpenCV REQUIRED)
find_package(OpenCL REQUIRED)
find_package(Threads REQUIRED)

include(CheckIncludeFileCXX)

check_include_file_cxx(
    opencv2/cudafeatures2d.hpp
    HAVE_OPENCV_CUDAFEATURES2D
)


if(HAVE_OPENCV_CUDAFEATURES2D)
    include_directories(${OpenCV_INCLUDE_DIRS}  
                        ${CMAKE_CURRENT_SOURCE_DIR}
                        /usr/include
                        )
    add_executable(kitti_vo_cuda main_cuda.cpp )
    target_link_libraries(kitti_vo_cuda ${OpenCV_LIBS} Threads::Threads)
    target_compile_definitions(
        sgbm_opencl
        PRIVATE
        HAVE_OPENCV_CUDAFEATURES2D=1
    )

    target_compile_definitions(
        sgbm_opencl_gtest
        PRIVATE
        HAVE_OPENCV_CUDAFEATURES2D=1
    )
endif()
add_subdirectory(opencl_sgbm)
add_subdirectory(sgbm_cpu)