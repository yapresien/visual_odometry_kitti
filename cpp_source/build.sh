#!/usr/bin/env bash
set -euo pipefail

# 1. Configure & Build Release
rm -rf build && mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr \
      -DSGBM_ENABLE_HIP=ON \
      -DOPENCL_KITTI_DEMO_RUN=ON \
      -DOPENCL_SGBM_BUILD_TESTS=OFF ..
cmake --build . -j"$(nproc)"

cpack --config opencl_sgbm/CPackConfig.cmake



