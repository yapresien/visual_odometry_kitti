// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : hip_sgbm.h
// Author      : Anshul Yadav <er.anshulyadav@gmail.com>
// Created     : 2026-11-29
// License     : MIT (SPDX-License-Identifier: MIT)
// Description : Native ROCm HIP / CUDA-portable SGBM stereo matching library.
// =============================================================================

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct HipDeviceSpecs {
  std::string deviceName;
  std::string gcnArchName;
  int multiProcessorCount = 1;
  int maxThreadsPerBlock = 256;
  size_t sharedMemPerBlock = 65536;
  int warpSize = 32;
  bool integrated = false;
};

struct HipSgbmTimings {
  double prefilterMs = 0.0;
  double costVolumeMs = 0.0;
  double aggregationMs = 0.0;
  double wtaLrMs = 0.0;
  double speckleMs = 0.0;
  double totalGpuKernelMs = 0.0;
  double endToEndMs = 0.0;
};

struct HipSgbmParams {
  int minDisparity = 0;
  int blockSize = 5;
  int P1 = 200;
  int P2 = 800;
  int preFilterCap = 63;
  int uniquenessRatio = 10;
  int speckleWindowSize = 100;
  int speckleRange = 2;
  int disp12MaxDiff = 1;
  float invalidDisparity = -1.0f;
  int sgmPaths = 5;          // 3 = 3-way, 4 = 4-path, 5 = MODE_SGBM, 8 = MODE_HH
  int downsampleFactor = 1;  // 1 = full-res, 2 = 2x downsampled
  int outputWidth = 0;       // Optional exact output width when downsampleFactor == 2 (e.g. 1241)
  int outputHeight = 0;      // Optional exact output height when downsampleFactor == 2 (e.g. 376)
};

class HipSgbm {
 public:
  HipSgbm(int width, int height, int numDisparities, int deviceId = 0);
  ~HipSgbm();

  HipSgbm(const HipSgbm&) = delete;
  HipSgbm& operator=(const HipSgbm&) = delete;

  const HipDeviceSpecs& deviceSpecs() const noexcept { return specs_; }

  void compute(
      const std::vector<uint8_t>& rawLeft,
      const std::vector<uint8_t>& rawRight,
      const HipSgbmParams& p,
      std::vector<float>& dispLOut,
      HipSgbmTimings& timings);

 private:
  void allocateBuffers();
  void releaseBuffers();

  void speckleFilterHost(
      std::vector<float>& disp,
      int width,
      int height,
      int speckleWindowSize,
      int speckleRange,
      float invalidDisparity);

 private:
  int width_ = 0;
  int height_ = 0;
  size_t numPixels_ = 0;
  int numDisparities_ = 0;
  int deviceId_ = 0;

  HipDeviceSpecs specs_;
  void* stream_ = nullptr;     // hipStream_t
  void* graphExec_ = nullptr;  // hipGraphExec_t
  bool hasCachedParams_ = false;
  HipSgbmParams cachedParams_{};

  // Device buffers
  uint8_t* dFullRawL_ = nullptr;
  uint8_t* dFullRawR_ = nullptr;
  float* dFullDispL_ = nullptr;

  uint8_t* dRawL_ = nullptr;
  uint8_t* dRawR_ = nullptr;
  int16_t* dSobelL_ = nullptr;
  int16_t* dSobelR_ = nullptr;
  void* dSobelBoundsL_ = nullptr;  // short2*
  void* dSobelBoundsR_ = nullptr;  // short2*
  void* dRawBoundsL_ = nullptr;    // short2*
  void* dRawBoundsR_ = nullptr;    // short2*
  int16_t* dCostL_ = nullptr;
  uint16_t* dAggL_ = nullptr;
  uint32_t* dRightMinPacked_ = nullptr;
  float* dDispL_ = nullptr;

  // Host speckle scratch
  std::vector<uint8_t> speckleVisited_;
  std::vector<std::pair<int, int>> speckleStack_;
  std::vector<std::pair<int, int>> speckleComponent_;
};
