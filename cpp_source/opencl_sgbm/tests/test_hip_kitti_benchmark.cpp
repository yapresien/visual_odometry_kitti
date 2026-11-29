// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : test_hip_kitti_benchmark.cpp
// Author      : Anshul Yadav <er.anshulyadav@gmail.com>
// Created     : 2026-11-28
// License     : MIT (SPDX-License-Identifier: MIT)
// Description : 100-frame KITTI benchmark comparing native ROCm HIP SGBM (1x
//               and 2x downsampled) against multi-threaded OpenCV StereoSGBM.
// =============================================================================

#include <gtest/gtest.h>
#include <hip_sgbm/hip_sgbm.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string g_kittiSeqDirCli;

std::string resolveKittiSeqDir() {
  if (!g_kittiSeqDirCli.empty()) {
    return g_kittiSeqDirCli;
  }
  if (const char* envSeq = std::getenv("KITTI_SEQ_DIR"); envSeq && *envSeq != '\0') {
    return envSeq;
  }
  if (const char* envRoot = std::getenv("KITTI_DATASET_DIR"); envRoot && *envRoot != '\0') {
    return std::string(envRoot) + "/sequences/00";
  }
  return "/data/kitti/sequences/00";
}

struct KittiEvalResult {
  double meanHipE2EMs = 0.0;
  double meanHipGpuMs = 0.0;
  double meanPfMs = 0.0;
  double meanCostMs = 0.0;
  double meanAggMs = 0.0;
  double meanWtaMs = 0.0;
  double meanSpMs = 0.0;
  double meanOcvMs = 0.0;
  double meanMae = 0.0;
  double meanBad3Pct = 0.0;
  double meanValidRatio = 0.0;
};

KittiEvalResult runHipVsOpenCvKitti(
    const std::string& seqDir,
    int numFrames,
    int downsampleFactor,
    int sgmPaths) {
  cv::Mat firstL = cv::imread(seqDir + "/image_0/000000.png", cv::IMREAD_GRAYSCALE);
  const int width = firstL.cols;
  const int height = firstL.rows;
  const int numDisparities = 128;
  const int blockSize = 5;
  const int P1 = 8 * blockSize * blockSize;
  const int P2 = 32 * blockSize * blockSize;

  HipSgbm hipSgbm(width / downsampleFactor, height / downsampleFactor, numDisparities / downsampleFactor);

  HipSgbmParams p;
  p.minDisparity = 0;
  p.blockSize = blockSize;
  p.P1 = P1;
  p.P2 = P2;
  p.preFilterCap = 63;
  p.uniquenessRatio = 10;
  p.speckleWindowSize = 100;
  p.speckleRange = 2;
  p.disp12MaxDiff = 1;
  p.invalidDisparity = -1.0f;
  p.sgmPaths = sgmPaths;
  p.downsampleFactor = downsampleFactor;

  auto ocvSgbm = cv::StereoSGBM::create(
      0, numDisparities, blockSize, P1, P2,
      1, 63, 10, 100, 32,
      (sgmPaths >= 8) ? cv::StereoSGBM::MODE_HH : cv::StereoSGBM::MODE_SGBM);

  const size_t nPix = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::vector<uint8_t> rawL(nPix), rawR(nPix);
  std::vector<float> hipDisp;
  HipSgbmTimings t;

  // Warmup
  std::memcpy(rawL.data(), firstL.data, nPix);
  cv::Mat firstR = cv::imread(seqDir + "/image_1/000000.png", cv::IMREAD_GRAYSCALE);
  std::memcpy(rawR.data(), firstR.data, nPix);
  for (int w = 0; w < 3; ++w) {
    hipSgbm.compute(rawL, rawR, p, hipDisp, t);
  }

  KittiEvalResult res;
  int evaluated = 0;

  for (int idx = 0; idx < numFrames; ++idx) {
    char fname[64];
    std::snprintf(fname, sizeof(fname), "/image_0/%06d.png", idx);
    cv::Mat imgL = cv::imread(seqDir + fname, cv::IMREAD_GRAYSCALE);
    std::snprintf(fname, sizeof(fname), "/image_1/%06d.png", idx);
    cv::Mat imgR = cv::imread(seqDir + fname, cv::IMREAD_GRAYSCALE);
    if (imgL.empty() || imgR.empty()) break;

    if (!imgL.isContinuous()) imgL = imgL.clone();
    if (!imgR.isContinuous()) imgR = imgR.clone();
    std::memcpy(rawL.data(), imgL.data, nPix);
    std::memcpy(rawR.data(), imgR.data, nPix);

    hipSgbm.compute(rawL, rawR, p, hipDisp, t);

    cv::Mat ocvDisp16;
    const auto tOcv0 = std::chrono::steady_clock::now();
    ocvSgbm->compute(imgL, imgR, ocvDisp16);
    const auto tOcv1 = std::chrono::steady_clock::now();
    const double ocvMs = std::chrono::duration<double, std::milli>(tOcv1 - tOcv0).count();

    double sumAbsErr = 0.0;
    size_t bothValid = 0;
    size_t bad3Count = 0;
    size_t hipValid = 0;
    size_t ocvValid = 0;

    for (int y = 0; y < height; ++y) {
      const int16_t* ocvRow = ocvDisp16.ptr<int16_t>(y);
      for (int x = numDisparities; x < width; ++x) {
        const float dHip = hipDisp[static_cast<size_t>(y) * width + x];
        const int16_t dOcvRaw = ocvRow[x];
        const bool vHip = (dHip != p.invalidDisparity && std::isfinite(dHip) && dHip >= 0.0f);
        const bool vOcv = (dOcvRaw >= 0);

        if (vHip) ++hipValid;
        if (vOcv) ++ocvValid;
        if (vHip && vOcv) {
          const double dOcv = static_cast<double>(dOcvRaw) / 16.0;
          const double err = std::abs(static_cast<double>(dHip) - dOcv);
          sumAbsErr += err;
          if (err > 3.0) ++bad3Count;
          ++bothValid;
        }
      }
    }

    res.meanHipE2EMs += t.endToEndMs;
    res.meanHipGpuMs += t.totalGpuKernelMs;
    res.meanPfMs += t.prefilterMs;
    res.meanCostMs += t.costVolumeMs;
    res.meanAggMs += t.aggregationMs;
    res.meanWtaMs += t.wtaLrMs;
    res.meanSpMs += t.speckleMs;
    res.meanOcvMs += ocvMs;

    if (bothValid > 0) {
      res.meanMae += sumAbsErr / static_cast<double>(bothValid);
      res.meanBad3Pct += 100.0 * static_cast<double>(bad3Count) / static_cast<double>(bothValid);
    }
    if (ocvValid > 0) {
      res.meanValidRatio += static_cast<double>(hipValid) / static_cast<double>(ocvValid);
    }
    ++evaluated;
  }

  if (evaluated > 0) {
    const double invN = 1.0 / static_cast<double>(evaluated);
    res.meanHipE2EMs *= invN;
    res.meanHipGpuMs *= invN;
    res.meanPfMs *= invN;
    res.meanCostMs *= invN;
    res.meanAggMs *= invN;
    res.meanWtaMs *= invN;
    res.meanSpMs *= invN;
    res.meanOcvMs *= invN;
    res.meanMae *= invN;
    res.meanBad3Pct *= invN;
    res.meanValidRatio *= invN;
  }

  std::cout << "\n=== KITTI " << evaluated << "-Frame ROCm HIP SGBM Summary ("
            << sgmPaths << "-path, ds=" << downsampleFactor << "x) ===\n"
            << "HIP End-to-End    : mean=" << res.meanHipE2EMs << " ms (" << (1000.0 / res.meanHipE2EMs) << " FPS)\n"
            << "HIP GPU Kernels   : mean=" << res.meanHipGpuMs << " ms\n"
            << "  [1] Prefilter   : " << res.meanPfMs << " ms\n"
            << "  [2] Cost Volume : " << res.meanCostMs << " ms\n"
            << "  [3] SGM Agg     : " << res.meanAggMs << " ms\n"
            << "  [4] WTA + LR    : " << res.meanWtaMs << " ms\n"
            << "  [5] Host Speckle: " << res.meanSpMs << " ms\n"
            << "OpenCV CPU        : mean=" << res.meanOcvMs << " ms (" << (1000.0 / res.meanOcvMs) << " FPS)\n"
            << "Mean MAE vs OCV   : " << res.meanMae << " px\n"
            << "Mean Bad > 3px    : " << res.meanBad3Pct << "%\n"
            << "Mean Valid Ratio  : " << res.meanValidRatio << "x OpenCV\n";

  return res;
}

}  // namespace

TEST(HipSgbmBenchmark, First100KittiFramesFullResVsOpenCv) {
  const std::string seqDir = resolveKittiSeqDir();
  cv::Mat probe = cv::imread(seqDir + "/image_0/000000.png", cv::IMREAD_GRAYSCALE);
  if (probe.empty()) {
    GTEST_SKIP() << "KITTI sequence not found at " << seqDir
                 << " (set KITTI_SEQ_DIR or pass --kitti-seqdir=/path/to/sequences/00)";
  }

  const KittiEvalResult r = runHipVsOpenCvKitti(seqDir, 100, /*downsampleFactor=*/1, /*sgmPaths=*/5);
  EXPECT_LT(r.meanMae, 0.60);
  EXPECT_LT(r.meanBad3Pct, 2.0);
  EXPECT_GT(r.meanValidRatio, 0.90);
}

TEST(HipSgbmBenchmark, First100KittiFramesDownsample2xVsOpenCv) {
  const std::string seqDir = resolveKittiSeqDir();
  cv::Mat probe = cv::imread(seqDir + "/image_0/000000.png", cv::IMREAD_GRAYSCALE);
  if (probe.empty()) {
    GTEST_SKIP() << "KITTI sequence not found at " << seqDir
                 << " (set KITTI_SEQ_DIR or pass --kitti-seqdir=/path/to/sequences/00)";
  }

  const KittiEvalResult r = runHipVsOpenCvKitti(seqDir, 100, /*downsampleFactor=*/2, /*sgmPaths=*/5);
  EXPECT_LT(r.meanMae, 1.50);
  EXPECT_LT(r.meanBad3Pct, 5.0);
  EXPECT_GT(r.meanValidRatio, 0.85);
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--kitti-seqdir=", 15) == 0) {
      g_kittiSeqDirCli = argv[i] + 15;
    } else if (std::strcmp(argv[i], "--kitti-seqdir") == 0 && i + 1 < argc) {
      g_kittiSeqDirCli = argv[++i];
    }
  }
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
