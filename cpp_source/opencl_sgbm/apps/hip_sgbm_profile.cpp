// =============================================================================
// Project     : hip_sgbm — CLI Hardware Profiler & Target Benchmark
// File        : hip_sgbm_profile.cpp
// Author      : <Your Name> <<your.email@example.com>>
// Created     : 2026-11-28
// License     : MIT (SPDX-License-Identifier: MIT)
// =============================================================================

#include <hip_sgbm/hip_sgbm.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  int width = 1240;
  int height = 376;
  int numDisparities = 128;
  int iterations = 50;
  int sgmPaths = 5;
  int downsampleFactor = 1;
  int deviceId = 0;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) width = std::stoi(argv[++i]);
    else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) height = std::stoi(argv[++i]);
    else if (std::strcmp(argv[i], "--disp") == 0 && i + 1 < argc) numDisparities = std::stoi(argv[++i]);
    else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iterations = std::stoi(argv[++i]);
    else if (std::strcmp(argv[i], "--paths") == 0 && i + 1 < argc) sgmPaths = std::stoi(argv[++i]);
    else if (std::strcmp(argv[i], "--ds") == 0 && i + 1 < argc) downsampleFactor = std::stoi(argv[++i]);
    else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) deviceId = std::stoi(argv[++i]);
  }

  HipSgbm sgbm(width / downsampleFactor, height / downsampleFactor, numDisparities / downsampleFactor, deviceId);
  const auto& specs = sgbm.deviceSpecs();

  const int gtShift = 28;
  std::vector<uint8_t> leftImg(static_cast<size_t>(width) * height);
  std::vector<uint8_t> rightImg(static_cast<size_t>(width) * height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      uint32_t h = static_cast<uint32_t>(x * 374761393u + y * 668265263u);
      h = (h ^ (h >> 13)) * 1274126177u;
      leftImg[static_cast<size_t>(y) * width + x] = static_cast<uint8_t>((h >> 24) & 0xFFu);
    }
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int xl = x + gtShift;
      rightImg[static_cast<size_t>(y) * width + x] = (xl < width) ? leftImg[static_cast<size_t>(y) * width + xl] : 0;
    }
  }

  HipSgbmParams p;
  p.sgmPaths = sgmPaths;
  p.downsampleFactor = downsampleFactor;

  std::vector<float> dispOut;
  HipSgbmTimings t;

  for (int w = 0; w < 5; ++w) sgbm.compute(leftImg, rightImg, p, dispOut, t);

  double sumPf = 0, sumCost = 0, sumAgg = 0, sumWta = 0, sumSp = 0, sumGpu = 0, sumE2E = 0;
  for (int it = 0; it < iterations; ++it) {
    sgbm.compute(leftImg, rightImg, p, dispOut, t);
    sumPf += t.prefilterMs;
    sumCost += t.costVolumeMs;
    sumAgg += t.aggregationMs;
    sumWta += t.wtaLrMs;
    sumSp += t.speckleMs;
    sumGpu += t.totalGpuKernelMs;
    sumE2E += t.endToEndMs;
  }

  double sumErr = 0.0;
  size_t validCount = 0;
  for (int y = 20; y < height - 20; ++y) {
    for (int x = gtShift + 24; x < width - 24; ++x) {
      const float d = dispOut[static_cast<size_t>(y) * width + x];
      if (d != p.invalidDisparity && std::isfinite(d)) {
        sumErr += std::abs(static_cast<double>(d) - static_cast<double>(gtShift));
        ++validCount;
      }
    }
  }

  const double meanE2E = sumE2E / iterations;
  std::cout << "=== hip_sgbm Native ROCm HIP Profiler ===\n"
            << "Device        : " << specs.deviceName << " (" << specs.gcnArchName
            << ", " << specs.multiProcessorCount << " CUs, Warp=" << specs.warpSize << ")\n"
            << "Workload      : " << width << "x" << height << " x D=" << numDisparities
            << " (" << sgmPaths << "-path, ds=" << downsampleFactor << "x)\n"
            << "Prefilter     : " << (sumPf / iterations) << " ms\n"
            << "Cost Volume   : " << (sumCost / iterations) << " ms\n"
            << "SGM Agg       : " << (sumAgg / iterations) << " ms\n"
            << "WTA + LR      : " << (sumWta / iterations) << " ms\n"
            << "Host Speckle  : " << (sumSp / iterations) << " ms\n"
            << "Total GPU     : " << (sumGpu / iterations) << " ms\n"
            << "End-to-End    : " << meanE2E << " ms (" << (1000.0 / meanE2E) << " FPS)\n"
            << "Synthetic MAE : " << (validCount ? sumErr / validCount : -1.0) << " px\n";
  return 0;
}
