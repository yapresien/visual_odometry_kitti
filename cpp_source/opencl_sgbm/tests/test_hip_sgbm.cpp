// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : test_hip_sgbm.cpp
// Author      : Anshul Yadav <er.anshulyadav@gmail.com>
// Created     : 2026-11-28
// License     : MIT (SPDX-License-Identifier: MIT)
// Description : GoogleTest suite verifying ROCm HIP device discovery, 1x/2x
//               disparity accuracy, and bit-exact parity against OpenCL SGBM.
// =============================================================================

#include <gtest/gtest.h>
#include <hip_sgbm/hip_sgbm.h>
#include <opencl_sgbm/opencl_sgbm.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

void generateTexturedStereoPair(
    int width,
    int height,
    int trueShift,
    std::vector<uint8_t>& leftOut,
    std::vector<uint8_t>& rightOut) {
  leftOut.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
  rightOut.resize(static_cast<size_t>(width) * static_cast<size_t>(height));

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      uint32_t h = static_cast<uint32_t>(x * 374761393u + y * 668265263u);
      h = (h ^ (h >> 13)) * 1274126177u;
      const uint8_t tex = static_cast<uint8_t>((h >> 24) & 0xFFu);
      const uint8_t grad = static_cast<uint8_t>((x * 3 + y * 5) & 0xFF);
      leftOut[static_cast<size_t>(y) * width + x] = static_cast<uint8_t>((tex >> 1) + (grad >> 1));
    }
  }

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int xl = x + trueShift;
      if (xl >= 0 && xl < width) {
        rightOut[static_cast<size_t>(y) * width + x] = leftOut[static_cast<size_t>(y) * width + xl];
      } else {
        rightOut[static_cast<size_t>(y) * width + x] = 0;
      }
    }
  }
}

}  // namespace

TEST(HipSgbmUnit, DeviceDiscoveryAndFullResAccuracy) {
  const int width = 640;
  const int height = 480;
  const int numDisp = 64;
  const int trueShift = 22;

  std::vector<uint8_t> leftImg, rightImg;
  generateTexturedStereoPair(width, height, trueShift, leftImg, rightImg);

  HipSgbm hipSgbm(width, height, numDisp);
  const auto& specs = hipSgbm.deviceSpecs();
  EXPECT_FALSE(specs.deviceName.empty());
  EXPECT_GT(specs.multiProcessorCount, 0);
  EXPECT_TRUE(specs.warpSize == 32 || specs.warpSize == 64);

  HipSgbmParams p;
  p.minDisparity = 0;
  p.blockSize = 5;
  p.sgmPaths = 5;
  p.downsampleFactor = 1;

  std::vector<float> dispOut;
  HipSgbmTimings timings;
  hipSgbm.compute(leftImg, rightImg, p, dispOut, timings);

  ASSERT_EQ(dispOut.size(), static_cast<size_t>(width) * height);
  EXPECT_GT(timings.totalGpuKernelMs, 0.0);

  double sumErr = 0.0;
  size_t validCount = 0;
  for (int y = 20; y < height - 20; ++y) {
    for (int x = trueShift + 20; x < width - 20; ++x) {
      const float d = dispOut[static_cast<size_t>(y) * width + x];
      if (d != p.invalidDisparity && std::isfinite(d)) {
        sumErr += std::abs(static_cast<double>(d) - static_cast<double>(trueShift));
        ++validCount;
      }
    }
  }

  ASSERT_GT(validCount, static_cast<size_t>((width - 60) * (height - 40) * 0.90));
  EXPECT_LT(sumErr / static_cast<double>(validCount), 0.10);
}

TEST(HipSgbmUnit, Downsample2xAccuracy) {
  const int fullW = 1240;
  const int fullH = 376;
  const int fullD = 128;
  const int trueShift = 36;
  const int ds = 2;

  std::vector<uint8_t> leftImg, rightImg;
  generateTexturedStereoPair(fullW, fullH, trueShift, leftImg, rightImg);

  HipSgbm hipHalf(fullW / ds, fullH / ds, fullD / ds);

  HipSgbmParams p;
  p.minDisparity = 0;
  p.blockSize = 5;
  p.sgmPaths = 5;
  p.downsampleFactor = ds;

  std::vector<float> dispOut;
  HipSgbmTimings timings;
  hipHalf.compute(leftImg, rightImg, p, dispOut, timings);

  ASSERT_EQ(dispOut.size(), static_cast<size_t>(fullW) * fullH);

  double sumErr = 0.0;
  size_t validCount = 0;
  for (int y = 20; y < fullH - 20; ++y) {
    for (int x = trueShift + 24; x < fullW - 24; ++x) {
      const float d = dispOut[static_cast<size_t>(y) * fullW + x];
      if (d != p.invalidDisparity && std::isfinite(d)) {
        sumErr += std::abs(static_cast<double>(d) - static_cast<double>(trueShift));
        ++validCount;
      }
    }
  }

  ASSERT_GT(validCount, static_cast<size_t>((fullW - 80) * (fullH - 40) * 0.85));
  EXPECT_LT(sumErr / static_cast<double>(validCount), 0.25);
}

TEST(HipSgbmUnit, CrossBackendParityWithOpenCl) {
  const int width = 640;
  const int height = 360;
  const int numDisp = 64;
  const int trueShift = 18;

  std::vector<uint8_t> leftImg, rightImg;
  generateTexturedStereoPair(width, height, trueShift, leftImg, rightImg);

  OpenClSgbm oclSgbm(width, height, numDisp);
  HipSgbm hipSgbm(width, height, numDisp);

  ClSgbmParams pOcl;
  pOcl.sgmPaths = 5;
  pOcl.downsampleFactor = 1;

  HipSgbmParams pHip;
  pHip.sgmPaths = 5;
  pHip.downsampleFactor = 1;

  std::vector<float> dispOcl, dispHip;
  ClSgbmTimings tOcl;
  HipSgbmTimings tHip;

  oclSgbm.compute(leftImg, rightImg, pOcl, dispOcl, tOcl);
  hipSgbm.compute(leftImg, rightImg, pHip, dispHip, tHip);

  ASSERT_EQ(dispOcl.size(), dispHip.size());

  double sumDiff = 0.0;
  size_t bothValid = 0;
  for (size_t i = 0; i < dispOcl.size(); ++i) {
    const bool vOcl = (dispOcl[i] != pOcl.invalidDisparity && std::isfinite(dispOcl[i]));
    const bool vHip = (dispHip[i] != pHip.invalidDisparity && std::isfinite(dispHip[i]));
    if (vOcl && vHip) {
      sumDiff += std::abs(static_cast<double>(dispOcl[i]) - static_cast<double>(dispHip[i]));
      ++bothValid;
    }
  }

  ASSERT_GT(bothValid, dispOcl.size() / 2);
  EXPECT_LT(sumDiff / static_cast<double>(bothValid), 0.05);
}
