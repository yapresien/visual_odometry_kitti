# =============================================================================
# Project     : opencl_sgbm (OpenCL [1.2|2.0|3.0] + ROCm HIP Stereo SGBM SDK)
# Author      : Anshul Yadav <er.anshulyadav@gmail.com>
# Created     : 2026-11-28
# License     : MIT (SPDX-License-Identifier: MIT)
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(opencl_sgbm VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(OPENCL_TARGET_VERSION 120 CACHE STRING "Target OpenCL version")
add_compile_definitions(CL_TARGET_OPENCL_VERSION=${OPENCL_TARGET_VERSION})

find_package(OpenCL REQUIRED)
find_package(Threads REQUIRED)

# ─── 1. Shared Library: libopencl_sgbm ────────────────────────────────────────
add_library(opencl_sgbm SHARED
  src/opencl_sgbm.cpp
  src/binary_cache.cpp
)
add_library(opencl_sgbm::opencl_sgbm ALIAS opencl_sgbm)

target_include_directories(opencl_sgbm
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(opencl_sgbm
  PUBLIC
    OpenCL::OpenCL
    Threads::Threads
)

target_compile_options(opencl_sgbm PRIVATE
  $<$<CONFIG:Release>:-O3 -DNDEBUG -Wall -Wextra>
)

target_compile_definitions(opencl_sgbm PUBLIC
  OPENCL_SGBM_DEFAULT_KERNEL_PATH="/usr/share/opencl_sgbm/opencl_sgbm.cl"
  OPENCL_SGBM_SOURCE_KERNEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/kernels/opencl_sgbm.cl"
  OPENCL_TARGET_VERSION=${OPENCL_TARGET_VERSION}
)

option(SGBM_ENABLE_HIP "Build native ROCm HIP SGBM backend (libhip_sgbm)" ON)
# Lines 53–64: Verify ROCm bitcode actually exists before enabling HIP
option(SGBM_ENABLE_HIP "Build native ROCm HIP SGBM backend (libhip_sgbm)" ON)
set(SGBM_HIP_OFFLOAD_ARCH "gfx1102;gfx11-generic" CACHE STRING "Target AMDGPU offload architectures")
set(SGBM_ROCM_PATH "/opt/rocm/core-10.1" CACHE PATH "ROCm root directory containing llvm/bin/clang++")

set(INSTALL_TARGETS opencl_sgbm opencl_sgbm_profile)

if(SGBM_ENABLE_HIP
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_sgbm.hip"
   AND EXISTS "${SGBM_ROCM_PATH}/lib/llvm/amdgcn/bitcode")
  find_program(HIP_CLANG_COMPILER
    NAMES clang++
    PATHS "${SGBM_ROCM_PATH}/lib/llvm/bin" "/opt/rocm/llvm/bin" "/usr/bin"
    NO_DEFAULT_PATH
  )
  find_library(AMDHIP64_LIBRARY
    NAMES amdhip64
    PATHS "/usr/lib/x86_64-linux-gnu" "${SGBM_ROCM_PATH}/lib" "/opt/rocm/lib"
  )

  if(HIP_CLANG_COMPILER AND AMDHIP64_LIBRARY)
    set(HIP_SO_OUT "${CMAKE_CURRENT_BINARY_DIR}/libhip_sgbm.so")
    set(HIP_ARCH_FLAGS "")
    foreach(ARCH IN LISTS SGBM_HIP_OFFLOAD_ARCH)
      list(APPEND HIP_ARCH_FLAGS "--offload-arch=${ARCH}")
    endforeach()

    get_filename_component(AMDHIP64_DIR "${AMDHIP64_LIBRARY}" DIRECTORY)

    add_custom_command(
      OUTPUT "${HIP_SO_OUT}"
      COMMAND "${HIP_CLANG_COMPILER}" -x hip -O3 -DNDEBUG -std=c++17 -shared -fPIC
              ${HIP_ARCH_FLAGS}
              "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
              "-L${AMDHIP64_DIR}"
              -lamdhip64
              "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_sgbm.hip"
              -o "${HIP_SO_OUT}"
              "--hip-device-lib-path=${SGBM_ROCM_PATH}/lib/llvm/amdgcn/bitcode"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_sgbm.hip"
              "${CMAKE_CURRENT_SOURCE_DIR}/include/hip_sgbm/hip_sgbm.h"
      COMMENT "Building native ROCm HIP library libhip_sgbm.so"
      VERBATIM
    )

    add_custom_target(hip_sgbm_build ALL DEPENDS "${HIP_SO_OUT}")

    add_library(hip_sgbm SHARED IMPORTED GLOBAL)
    add_dependencies(hip_sgbm hip_sgbm_build)
    set_target_properties(hip_sgbm PROPERTIES
      IMPORTED_LOCATION "${HIP_SO_OUT}"
      INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    add_library(hip_sgbm::hip_sgbm ALIAS hip_sgbm)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/hip_sgbm_profile.cpp")
      add_executable(hip_sgbm_profile apps/hip_sgbm_profile.cpp)
      target_link_libraries(hip_sgbm_profile PRIVATE hip_sgbm::hip_sgbm Threads::Threads)
      target_compile_options(hip_sgbm_profile PRIVATE $<$<CONFIG:Release>:-O3 -DNDEBUG>)
      list(APPEND INSTALL_TARGETS hip_sgbm_profile)
    endif()

    # ─── Alias: hip_sgbm_kitti → opencl_sgbm_kitti --hip ─────────────────────────
    set(HIP_KITTI_WRAPPER "${CMAKE_CURRENT_BINARY_DIR}/hip_sgbm_kitti")

    file(GENERATE
        OUTPUT  "${HIP_KITTI_WRAPPER}"
        CONTENT "#!/bin/sh\nexec \"$<TARGET_FILE:opencl_sgbm_kitti>\" --hip \"$@\"\n"
        FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                        GROUP_READ GROUP_EXECUTE
                        WORLD_READ WORLD_EXECUTE
    )    
  else()
    message(WARNING "SGBM_ENABLE_HIP=ON but ROCm clang++ or libamdhip64 not found; skipping HIP target.")
  endif()
endif()

add_executable(opencl_sgbm_profile
  apps/opencl_sgbm_profile.cpp
)
target_link_libraries(opencl_sgbm_profile PRIVATE opencl_sgbm::opencl_sgbm)
target_compile_options(opencl_sgbm_profile PRIVATE $<$<CONFIG:Release>:-O3 -DNDEBUG>)
target_compile_definitions(opencl_sgbm_profile PRIVATE OPENCL_TARGET_VERSION=${OPENCL_TARGET_VERSION})

option(OPENCL_KITTI_DEMO_RUN "Build KITTI dataset demo run" ON)
if(OPENCL_KITTI_DEMO_RUN AND TARGET hip_sgbm)
  find_package(OpenCV REQUIRED)
  add_executable(opencl_sgbm_kitti demo/kitti_dataset_demo.cpp)
  target_link_libraries(opencl_sgbm_kitti PRIVATE opencl_sgbm::opencl_sgbm hip_sgbm::hip_sgbm ${OpenCV_LIBS} Threads::Threads)
  target_compile_options(opencl_sgbm_kitti PRIVATE $<$<CONFIG:Release>:-O3 -DNDEBUG>)
  target_compile_definitions(opencl_sgbm_kitti PRIVATE OPENCL_TARGET_VERSION=${OPENCL_TARGET_VERSION})
  list(APPEND INSTALL_TARGETS opencl_sgbm_kitti)
endif()

option(OPENCL_SGBM_BUILD_TESTS "Build GoogleTest unit and benchmark suites" ON)
if(OPENCL_SGBM_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()

  add_executable(opencl_sgbm_unit_tests
    tests/test_unit_stages.cpp
  )
  target_link_libraries(opencl_sgbm_unit_tests PRIVATE opencl_sgbm::opencl_sgbm GTest::gtest_main)
  target_compile_options(opencl_sgbm_unit_tests PRIVATE $<$<CONFIG:Release>:-O3 -DNDEBUG>)
  target_compile_definitions(opencl_sgbm_unit_tests PRIVATE UNIT_TESTS OPENCL_TARGET_VERSION=${OPENCL_TARGET_VERSION})

  include(GoogleTest)
  gtest_discover_tests(opencl_sgbm_unit_tests)

  find_package(OpenCV QUIET)
  if(OpenCV_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kitti_benchmark.cpp")
    add_executable(opencl_sgbm_kitti_gtest
      tests/test_kitti_benchmark.cpp
    )
    target_link_libraries(opencl_sgbm_kitti_gtest PRIVATE opencl_sgbm::opencl_sgbm GTest::gtest_main ${OpenCV_LIBS})
    target_compile_options(opencl_sgbm_kitti_gtest PRIVATE $<$<CONFIG:Release>:-O3 -DNDEBUG>)
    target_compile_definitions(opencl_sgbm_kitti_gtest PRIVATE UNIT_TESTS OPENCL_TARGET_VERSION=${OPENCL_TARGET_VERSION})
    gtest_discover_tests(opencl_sgbm_kitti_gtest)
  endif()

  if(TARGET hip_sgbm AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hip_sgbm.cpp")
    add_executable(hip_sgbm_unit_tests
      tests/test_hip_sgbm.cpp
    )
    target_link_libraries(hip_sgbm_unit_tests PRIVATE
      hip_sgbm::hip_sgbm
      opencl_sgbm::opencl_sgbm
      GTest::gtest_main
    )
    target_compile_options(hip_sgbm_unit_tests PRIVATE $<$<CONFIG:Release>:-O3 -DNDEBUG>)
    target_compile_definitions(hip_sgbm_unit_tests PRIVATE UNIT_TESTS OPENCL_TARGET_VERSION=${OPENCL_TARGET_VERSION})
    gtest_discover_tests(hip_sgbm_unit_tests)
  endif()
  if(TARGET hip_sgbm AND OpenCV_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hip_kitti_benchmark.cpp")
    add_executable(hip_sgbm_kitti_gtest
      tests/test_hip_kitti_benchmark.cpp
    )
    target_link_libraries(hip_sgbm_kitti_gtest PRIVATE
      hip_sgbm::hip_sgbm
      GTest::gtest
      ${OpenCV_LIBS}
      Threads::Threads
    )
    target_compile_options(hip_sgbm_kitti_gtest PRIVATE $<$<CONFIG:Release>:-O3 -DNDEBUG>)
    target_compile_definitions(hip_sgbm_kitti_gtest PRIVATE UNIT_TESTS)
    gtest_discover_tests(hip_sgbm_kitti_gtest)
  endif()

endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS ${INSTALL_TARGETS}
  EXPORT opencl_sgbmTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(TARGET hip_sgbm)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/libhip_sgbm.so"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
  install(DIRECTORY include/hip_sgbm
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
endif()

install(DIRECTORY include/opencl_sgbm
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(FILES kernels/opencl_sgbm.cl
  DESTINATION ${CMAKE_INSTALL_DATADIR}/opencl_sgbm
)

install(EXPORT opencl_sgbmTargets
  FILE opencl_sgbmTargets.cmake
  NAMESPACE opencl_sgbm::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/opencl_sgbm
)
if(OPENCL_KITTI_DEMO_RUN AND TARGET opencl_sgbm_kitti AND TARGET hip_sgbm)
    install(PROGRAMS "${HIP_KITTI_WRAPPER}"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()


write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/opencl_sgbmConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/opencl_sgbmConfig.cmake"
  "include(CMakeFindDependencyMacro)\n"
  "find_dependency(OpenCL REQUIRED)\n"
  "find_dependency(Threads REQUIRED)\n"
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/opencl_sgbmTargets.cmake\")\n"
)

install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/opencl_sgbmConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/opencl_sgbmConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/opencl_sgbm
)

set(CPACK_PACKAGE_NAME "libopencl-sgbm")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_VENDOR "Anshul Yadav")
set(CPACK_PACKAGE_CONTACT "Anshul Yadav <er.anshulyadav@gmail.com>")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "Anshul Yadav <er.anshulyadav@gmail.com>")
set(CPACK_GENERATOR "TGZ;DEB")
set(CPACK_DEBIAN_PACKAGE_DEPENDS "ocl-icd-libopencl1 | libopencl1")

# Package layout: install into /usr instead of /usr/local
set(CPACK_PACKAGING_INSTALL_PREFIX "/usr")

# Ensure the configuration is generated into the subproject's binary directory
set(CPACK_OUTPUT_CONFIG_FILE "${CMAKE_CURRENT_BINARY_DIR}/CPackConfig.cmake")
set(CPACK_INSTALL_CMAKE_PROJECTS "${CMAKE_CURRENT_BINARY_DIR};${PROJECT_NAME};ALL;/")

unset(CPack_CMake_INCLUDED)
include(CPack)
