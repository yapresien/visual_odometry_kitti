cmake_minimum_required(VERSION 3.16)
project(kitti_vo VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

add_subdirectory(sgbm_cpu)
# 1. Guard opencl_sgbm with OpenCL (not ROCm)
find_package(OpenCL QUIET)
if(OpenCL_FOUND)
    add_subdirectory(opencl_sgbm)
endif()

# 2. Guard sgbm_cuda with OpenCV CUDA stereo/imgproc headers
include(CheckIncludeFileCXX)
set(CMAKE_REQUIRED_INCLUDES ${OpenCV_INCLUDE_DIRS})
check_include_file_cxx("opencv2/cudastereo.hpp" HAVE_OPENCV_CUDASTEREO)

if(HAVE_OPENCV_CUDASTEREO)
    include_directories(${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
    add_subdirectory(sgbm_cuda)
else()
    message(WARNING "OpenCV in ${OpenCV_DIR} was built WITHOUT CUDA modules — skipping sgbm_cuda")
endif()

# Set the required maintainer/contact info
set(CPACK_PACKAGE_CONTACT "Your Name <your.email@example.com>")

# Optional: Automatically detect shared library dependencies (like OpenCV, Eigen, etc.)
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)

# Optional: Explicitly specify DEB generator if you don't want .tar.gz / .sh files too
set(CPACK_GENERATOR "DEB")

# Must come AFTER all CPACK_ variables
include(CPack)
