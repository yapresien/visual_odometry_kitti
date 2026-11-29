// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : hip_sgbm.hip (Part 1 / 3)
// Author      : Anshul Yadav <er.anshulyadav@gmail.com>
// Created     : 2026-11-28
// License     : MIT (SPDX-License-Identifier: MIT)
// =============================================================================

#include "hip_sgbm/hip_sgbm.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

#define HIP_CHECK(call)                                                                           \
  do {                                                                                            \
    hipError_t _err = (call);                                                                     \
    if (_err != hipSuccess) {                                                                     \
      std::ostringstream _oss;                                                                    \
      _oss << "HIP error " << hipGetErrorString(_err) << " (" << _err << ") at " << __FILE__      \
           << ":" << __LINE__;                                                                    \
      throw std::runtime_error(_oss.str());                                                       \
    }                                                                                             \
  } while (0)


  static void HipCleanup(
    hipError_t err,
    const char* name)
{
    if(err != hipSuccess)
    {
        std::cerr
            << name
            << " failed: "
            << hipGetErrorString(err)
            << '\n';
    }
}
#define SAFE_HIP_FREE(ptr) \
    SafeHipFreeImpl(ptr, #ptr)

template <typename T>
inline void SafeHipFreeImpl(T*& ptr, const char* name) {
  auto err = hipFree(ptr);
  if (err != hipSuccess) {
    std::cerr << name << " failed: " << hipGetErrorString(err) << '\n';
  }

  ptr = nullptr;
}

namespace {

constexpr int PF_WG_W = 32;
constexpr int PF_WG_H = 8;
constexpr int PF_TILE_W = PF_WG_W + 4;
constexpr int PF_TILE_H = PF_WG_H + 4;
constexpr int PF_LDS_STRIDE = PF_TILE_W + 1;

constexpr int COST_WG_W = 32;
constexpr int COST_WG_H = 8;
constexpr int SGM_WG_SIZE = 32;
constexpr int WTA_ROWS_PER_WG = 8;

constexpr int MAX_B2 = 4;
constexpr int MAX_NUM_DISP = 256;
constexpr int INVALID_COST = 32767;
constexpr int MAX_PATH_INT = 100000000;

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
  return min(max(v, lo), hi);
}

__device__ __forceinline__ unsigned short sat_ushort(int v) {
  return static_cast<unsigned short>(min(max(v, 0), 65535));
}

// ─── Helper Kernel: Fast Device Fill ─────────────────────────────────────────
__global__ void k_clear_uint(unsigned int* __restrict__ buf, unsigned int val, unsigned int count) {
  const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) buf[idx] = val;
}

// ─── Optional 2x Downsample / Edge-Aware Upsample Kernels ────────────────────
__global__ void k_downsample_2x(
    const unsigned char* __restrict__ srcFull,
    unsigned char* __restrict__ dstHalf,
    int fullW,
    int fullH,
    int halfW,
    int halfH) {
  const int hx = blockIdx.x * blockDim.x + threadIdx.x;
  const int hy = blockIdx.y * blockDim.y + threadIdx.y;
  if (hx >= halfW || hy >= halfH) return;

  const int x0 = hx << 1;
  const int y0 = hy << 1;
  const int x1 = min(x0 + 1, fullW - 1);
  const int y1 = min(y0 + 1, fullH - 1);

  const unsigned int sum =
      static_cast<unsigned int>(srcFull[static_cast<size_t>(y0) * fullW + x0]) +
      static_cast<unsigned int>(srcFull[static_cast<size_t>(y0) * fullW + x1]) +
      static_cast<unsigned int>(srcFull[static_cast<size_t>(y1) * fullW + x0]) +
      static_cast<unsigned int>(srcFull[static_cast<size_t>(y1) * fullW + x1]);

  dstHalf[static_cast<size_t>(hy) * halfW + hx] = static_cast<unsigned char>((sum + 2u) >> 2);
}

__global__ void k_upsample_disp_2x(
    const float* __restrict__ dispHalf,
    float* __restrict__ dispFull,
    int fullW,
    int fullH,
    int halfW,
    int halfH,
    float invalidDisparity) {
  const int fx = blockIdx.x * blockDim.x + threadIdx.x;
  const int fy = blockIdx.y * blockDim.y + threadIdx.y;
  if (fx >= fullW || fy >= fullH) return;

  const float u = (static_cast<float>(fx) + 0.5f) * 0.5f - 0.5f;
  const float v = (static_cast<float>(fy) + 0.5f) * 0.5f - 0.5f;

  const int x0 = clampi(static_cast<int>(floorf(u)), 0, halfW - 1);
  const int y0 = clampi(static_cast<int>(floorf(v)), 0, halfH - 1);
  const int x1 = min(x0 + 1, halfW - 1);
  const int y1 = min(y0 + 1, halfH - 1);

  const float wx = fminf(fmaxf(u - static_cast<float>(x0), 0.0f), 1.0f);
  const float wy = fminf(fmaxf(v - static_cast<float>(y0), 0.0f), 1.0f);

  const float d00 = dispHalf[static_cast<size_t>(y0) * halfW + x0];
  const float d10 = dispHalf[static_cast<size_t>(y0) * halfW + x1];
  const float d01 = dispHalf[static_cast<size_t>(y1) * halfW + x0];
  const float d11 = dispHalf[static_cast<size_t>(y1) * halfW + x1];

  const bool v00 = (d00 != invalidDisparity) && isfinite(d00);
  const bool v10 = (d10 != invalidDisparity) && isfinite(d10);
  const bool v01 = (d01 != invalidDisparity) && isfinite(d01);
  const bool v11 = (d11 != invalidDisparity) && isfinite(d11);

  float dRef = invalidDisparity;
  if (v00) dRef = d00;
  else if (v10) dRef = d10;
  else if (v01) dRef = d01;
  else if (v11) dRef = d11;

  if (dRef == invalidDisparity) {
    dispFull[static_cast<size_t>(fy) * fullW + fx] = invalidDisparity;
    return;
  }

  float wSum = 0.0f;
  float valSum = 0.0f;
  const float w00 = (1.0f - wx) * (1.0f - wy);
  const float w10 = wx * (1.0f - wy);
  const float w01 = (1.0f - wx) * wy;
  const float w11 = wx * wy;

  if (v00 && fabsf(d00 - dRef) <= 1.5f) { wSum += w00; valSum += w00 * d00; }
  if (v10 && fabsf(d10 - dRef) <= 1.5f) { wSum += w10; valSum += w10 * d10; }
  if (v01 && fabsf(d01 - dRef) <= 1.5f) { wSum += w01; valSum += w01 * d01; }
  if (v11 && fabsf(d11 - dRef) <= 1.5f) { wSum += w11; valSum += w11 * d11; }

  dispFull[static_cast<size_t>(fy) * fullW + fx] =
      (wSum > 0.0f) ? (2.0f * (valSum / wSum)) : invalidDisparity;
}

// ─── Stage 1: Tiled Sobel-X Prefilter + Birchfield-Tomasi Bounds ─────────────
__global__ void k_prefilter_and_bt_bounds(
    const unsigned char* __restrict__ rawImg,
    short* __restrict__ sobelOut,
    short2* __restrict__ sobelBoundsOut,
    short2* __restrict__ rawBoundsOut,
    int width,
    int height,
    int preFilterCap) {
  const int lx = threadIdx.x;
  const int ly = threadIdx.y;
  const int gxBase = blockIdx.x * PF_WG_W;
  const int gyBase = blockIdx.y * PF_WG_H;

  __shared__ unsigned char tileRaw[PF_TILE_H][PF_LDS_STRIDE];
  __shared__ short tileSobel[PF_TILE_H][PF_LDS_STRIDE];

  for (int ty = ly; ty < PF_TILE_H; ty += PF_WG_H) {
    const int sy = clampi(gyBase - 2 + ty, 0, height - 1);
    const int rowOff = sy * width;
    for (int tx = lx; tx < PF_TILE_W; tx += PF_WG_W) {
      const int sx = clampi(gxBase - 2 + tx, 0, width - 1);
      tileRaw[ty][tx] = rawImg[rowOff + sx];
    }
  }
  __syncthreads();

  for (int ty = ly + 1; ty < PF_TILE_H - 1; ty += PF_WG_H) {
    for (int tx = lx + 1; tx < PF_TILE_W - 1; tx += PF_WG_W) {
      const int gx = gxBase - 2 + tx;
      int val = 0;
      if (gx >= 1 && gx < width - 1) {
        const int d0 = static_cast<int>(tileRaw[ty - 1][tx + 1]) - static_cast<int>(tileRaw[ty - 1][tx - 1]);
        const int d1 = static_cast<int>(tileRaw[ty][tx + 1])     - static_cast<int>(tileRaw[ty][tx - 1]);
        const int d2 = static_cast<int>(tileRaw[ty + 1][tx + 1]) - static_cast<int>(tileRaw[ty + 1][tx - 1]);
        val = clampi(d0 + 2 * d1 + d2, -preFilterCap, preFilterCap);
      }
      tileSobel[ty][tx] = static_cast<short>(val);
    }
  }
  __syncthreads();

  const int gx = gxBase + lx;
  const int gy = gyBase + ly;
  if (gx >= width || gy >= height) return;

  const int tx = lx + 2;
  const int ty = ly + 2;
  const int outIdx = gy * width + gx;

  const short sCenter = tileSobel[ty][tx];
  sobelOut[outIdx] = sCenter;

  if (gx < 1 || gx >= width - 1) {
    sobelBoundsOut[outIdx] = make_short2(sCenter, sCenter);
    const short rC = static_cast<short>(tileRaw[ty][tx]);
    rawBoundsOut[outIdx] = make_short2(rC, rC);
    return;
  }

  const int sC = static_cast<int>(sCenter);
  const int sL = (static_cast<int>(tileSobel[ty][tx - 1]) + sC) >> 1;
  const int sR = (static_cast<int>(tileSobel[ty][tx + 1]) + sC) >> 1;
  sobelBoundsOut[outIdx] = make_short2(static_cast<short>(min(sC, min(sL, sR))), static_cast<short>(max(sC, max(sL, sR))));

  const int rC = static_cast<int>(tileRaw[ty][tx]);
  const int rL = (static_cast<int>(tileRaw[ty][tx - 1]) + rC) >> 1;
  const int rR = (static_cast<int>(tileRaw[ty][tx + 1]) + rC) >> 1;
  rawBoundsOut[outIdx] = make_short2(static_cast<short>(min(rC, min(rL, rR))), static_cast<short>(max(rC, max(rL, rR))));
}


// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : hip_sgbm.hip (Part 2A)
// Author      : <Your Name> <<your.email@example.com>>
// Created     : 2026-11-28
// License     : MIT (SPDX-License-Identifier: MIT)
// =============================================================================

// ─── Stage 2: Fused Dual Birchfield-Tomasi + BxB Box Sum in LDS ──────────────
template <int MAX_DISP>
__global__ void k_bt_box_fused(
    const unsigned char* __restrict__ rawL,
    const unsigned char* __restrict__ rawR,
    const short* __restrict__ sobelL,
    const short* __restrict__ sobelR,
    const short2* __restrict__ sobelBoundsL,
    const short2* __restrict__ sobelBoundsR,
    const short2* __restrict__ rawBoundsL,
    const short2* __restrict__ rawBoundsR,
    short2* __restrict__ costOut2,
    int width,
    int height,
    int minDisparity,
    int numDisparities,
    int blockSize) {
  const int lane = threadIdx.x;
  const int sub = threadIdx.y;
  const int xBase = blockIdx.x * COST_WG_H;
  const int x = xBase + sub;
  const int y = blockIdx.y;

  if (y >= height) return;

  const int B2 = blockSize >> 1;
  const int tileCols = COST_WG_H + 2 * B2;
  const int numPairs = numDisparities >> 1;
  const short2 inv2 = make_short2(static_cast<short>(INVALID_COST), static_cast<short>(INVALID_COST));

  __shared__ ushort2 tileH[COST_WG_H + 2 * MAX_B2][(MAX_NUM_DISP >> 1) + 1];

  if (y < B2 || y >= height - B2) {
    if (x < width) {
      const size_t baseOut = (static_cast<size_t>(y) * width + x) * numPairs;
      for (int pIdx = lane; pIdx < numPairs; pIdx += COST_WG_W) {
        costOut2[baseOut + pIdx] = inv2;
      }
    }
    return;
  }

  constexpr int MAX_ITERS = (MAX_DISP + 2 * COST_WG_W - 1) / (2 * COST_WG_W);
  int2 blockSum[MAX_ITERS];
  for (int i = 0; i < MAX_ITERS; ++i) blockSum[i] = make_int2(0, 0);

  for (int by = -B2; by <= B2; ++by) {
    const int gy = y + by;
    const size_t rowImgOff = static_cast<size_t>(gy) * width;

    for (int col = sub; col < tileCols; col += COST_WG_H) {
      const int gx = xBase - B2 + col;
      if (gx >= 1 && gx < width - 1) {
        const size_t idxL = rowImgOff + gx;
        const int sL = static_cast<int>(sobelL[idxL]);
        const short2 sBL = sobelBoundsL[idxL];
        const int rL = static_cast<int>(rawL[idxL]);
        const short2 rBL = rawBoundsL[idxL];

        for (int pIdx = lane; pIdx < numPairs; pIdx += COST_WG_W) {
          const int d0 = minDisparity + (pIdx << 1);
          const int d1 = d0 + 1;
          const int xr0 = gx - d0;
          const int xr1 = gx - d1;

          unsigned short c0 = static_cast<unsigned short>(INVALID_COST);
          if (xr0 >= 1 && xr0 < width - 1) {
            const size_t idxR0 = rowImgOff + xr0;
            const int sR0 = static_cast<int>(sobelR[idxR0]);
            const short2 sBR0 = sobelBoundsR[idxR0];
            const int bt0 = min(
                max(0, max(sL - static_cast<int>(sBR0.y), static_cast<int>(sBR0.x) - sL)),
                max(0, max(sR0 - static_cast<int>(sBL.y), static_cast<int>(sBL.x) - sR0)));
            const int rR0 = static_cast<int>(rawR[idxR0]);
            const short2 rBR0 = rawBoundsR[idxR0];
            const int btr0 = min(
                max(0, max(rL - static_cast<int>(rBR0.y), static_cast<int>(rBR0.x) - rL)),
                max(0, max(rR0 - static_cast<int>(rBL.y), static_cast<int>(rBL.x) - rR0)));
            c0 = static_cast<unsigned short>(bt0 + btr0);
          }

          unsigned short c1 = static_cast<unsigned short>(INVALID_COST);
          if (xr1 >= 1 && xr1 < width - 1) {
            const size_t idxR1 = rowImgOff + xr1;
            const int sR1 = static_cast<int>(sobelR[idxR1]);
            const short2 sBR1 = sobelBoundsR[idxR1];
            const int bt1 = min(
                max(0, max(sL - static_cast<int>(sBR1.y), static_cast<int>(sBR1.x) - sL)),
                max(0, max(sR1 - static_cast<int>(sBL.y), static_cast<int>(sBL.x) - sR1)));
            const int rR1 = static_cast<int>(rawR[idxR1]);
            const short2 rBR1 = rawBoundsR[idxR1];
            const int btr1 = min(
                max(0, max(rL - static_cast<int>(rBR1.y), static_cast<int>(rBR1.x) - rL)),
                max(0, max(rR1 - static_cast<int>(rBL.y), static_cast<int>(rBL.x) - rR1)));
            c1 = static_cast<unsigned short>(bt1 + btr1);
          }

          tileH[col][pIdx] = make_ushort2(c0, c1);
        }
      }

      else {
        for (int pIdx = lane; pIdx < numPairs; pIdx += COST_WG_W) {
          tileH[col][pIdx] = make_ushort2(static_cast<unsigned short>(INVALID_COST), static_cast<unsigned short>(INVALID_COST));
        }
      }
    }
    __syncthreads();

    if (x >= B2 + 1 && x < width - B2 - 1) {
      int iter = 0;
      for (int pIdx = lane; pIdx < numPairs; pIdx += COST_WG_W, ++iter) {
        int2 rowSum = make_int2(0, 0);
        for (int k = 0; k <= 2 * B2; ++k) {
          const ushort2 tap = tileH[sub + k][pIdx];
          rowSum.x += static_cast<int>(tap.x);
          rowSum.y += static_cast<int>(tap.y);
        }
        blockSum[iter].x += rowSum.x;
        blockSum[iter].y += rowSum.y;
      }
    }
    __syncthreads();
  }

  if (x >= width) return;

  const size_t baseOut = (static_cast<size_t>(y) * width + x) * numPairs;
  if (x < B2 + 1 || x >= width - B2 - 1) {
    for (int pIdx = lane; pIdx < numPairs; pIdx += COST_WG_W) {
      costOut2[baseOut + pIdx] = inv2;
    }
    return;
  }

  int iter = 0;
  for (int pIdx = lane; pIdx < numPairs; pIdx += COST_WG_W, ++iter) {
    const int d0 = minDisparity + (pIdx << 1);
    const int d1 = d0 + 1;
    const int xr0 = x - d0;
    const int xr1 = x - d1;

    const bool valid0 = (xr0 - B2 >= 1 && xr0 + B2 < width - 1);
    const bool valid1 = (xr1 - B2 >= 1 && xr1 + B2 < width - 1);

    const short out0 = valid0 ? static_cast<short>(min(blockSum[iter].x, INVALID_COST - 1)) : static_cast<short>(INVALID_COST);
    const short out1 = valid1 ? static_cast<short>(min(blockSum[iter].y, INVALID_COST - 1)) : static_cast<short>(INVALID_COST);
    costOut2[baseOut + pIdx] = make_short2(out0, out1);
  }
}

// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : hip_sgbm.hip (Part 2B)
// Author      : <Your Name> <<your.email@example.com>>
// Created     : 2026-11-28
// License     : MIT (SPDX-License-Identifier: MIT)
// =============================================================================
// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : hip_sgbm.hip (Upgraded Templated LDS + HIP Graph Replay - Part 2)
// Author      : Anshul Yadav <er.anshulyadav@gmail.com>
// Created     : 2026-11-29
// License     : MIT (SPDX-License-Identifier: MIT)
// =============================================================================

template <int MAX_DISP>
__global__ void k_sgm_bidi_axis(
    const short* __restrict__ costIn,
    unsigned short* __restrict__ aggOut,
    int width,
    int height,
    int numDisparities,
    int P1,
    int P2,
    int dx,
    int dy,
    int isFirstAxis,
    int doBackwardPass) {
  const int lane = threadIdx.x;
  const int sub = threadIdx.y;
  const int scanId = blockIdx.x * WTA_ROWS_PER_WG + sub;

  int x0 = 0, y0 = 0, steps = 0;
  if (dy == 0) {
    if (scanId >= height) return;
    y0 = scanId; x0 = 0; steps = width;
  } else if (dx == 0) {
    if (scanId >= width) return;
    x0 = scanId; y0 = 0; steps = height;
  } else if (dx > 0 && dy > 0) {
    if (scanId >= width + height - 1) return;
    x0 = (scanId < height) ? 0 : (scanId - height + 1);
    y0 = (scanId < height) ? (height - 1 - scanId) : 0;
    steps = min(width - x0, height - y0);
  } else {
    if (scanId >= width + height - 1) return;
    x0 = (scanId < width) ? scanId : (width - 1);
    y0 = (scanId < width) ? 0 : (scanId - width + 1);
    steps = min(x0 + 1, height - y0);
  }

  __shared__ int sharedLPrev[WTA_ROWS_PER_WG][MAX_DISP + 2];
  __shared__ int sharedMin[WTA_ROWS_PER_WG][SGM_WG_SIZE];

  if (lane == 0) {
    *sharedLPrev[sub] = MAX_PATH_INT;
    sharedLPrev[sub][numDisparities + 1] = MAX_PATH_INT;
  }

  constexpr int MAX_D_PER_LANE = MAX_DISP / SGM_WG_SIZE;
  int lPrev[MAX_D_PER_LANE];
  for (int k = 0; k < MAX_D_PER_LANE; ++k) lPrev[k] = MAX_PATH_INT;
  bool prevValid = false;

  int x = x0, y = y0;
  for (int s = 0; s < steps; ++s, x += dx, y += dy) {
    const size_t baseIdx = (static_cast<size_t>(y) * width + x) * numDisparities;
    int cVal[MAX_D_PER_LANE];
    int laneMinPrev = MAX_PATH_INT;
    int hasAnyValid = 0;

    for (int k = 0; k < MAX_D_PER_LANE; ++k) {
      const int d = k * SGM_WG_SIZE + lane;
      if (d < numDisparities) {
        const short c = costIn[baseIdx + d];
        cVal[k] = static_cast<int>(c);
        if (c != INVALID_COST) hasAnyValid = 1;
        sharedLPrev[sub][d + 1] = lPrev[k];
        laneMinPrev = min(laneMinPrev, lPrev[k]);
      }
    }

    sharedMin[sub][lane] = laneMinPrev;
    __syncthreads();
    for (int stride = (SGM_WG_SIZE >> 1); stride > 0; stride >>= 1) {
      if (lane < stride) sharedMin[sub][lane] = min(sharedMin[sub][lane], sharedMin[sub][lane + stride]);
      __syncthreads();
    }
    const int minPrev = *sharedMin[sub];

    sharedMin[sub][lane] = hasAnyValid;
    __syncthreads();
    for (int stride = (SGM_WG_SIZE >> 1); stride > 0; stride >>= 1) {
      if (lane < stride) sharedMin[sub][lane] |= sharedMin[sub][lane + stride];
      __syncthreads();
    }
    const bool currHasValid = (*sharedMin[sub] != 0);

    for (int k = 0; k < MAX_D_PER_LANE; ++k) {
      const int d = k * SGM_WG_SIZE + lane;
      if (d >= numDisparities) break;
      const int c = cVal[k];
      int lCurr = MAX_PATH_INT;
      if (c != INVALID_COST) {
        if (!prevValid || minPrev >= MAX_PATH_INT) {
          lCurr = c;
        } else {
          const int best = min(
              min(sharedLPrev[sub][d + 1], sharedLPrev[sub][d] + P1),
              min(sharedLPrev[sub][d + 2] + P1, minPrev + P2));
          lCurr = c + best - minPrev;
        }
      }
      lPrev[k] = lCurr;
      const int addVal = (c != INVALID_COST) ? lCurr : 0;
      if (isFirstAxis) {
        aggOut[baseIdx + d] = sat_ushort(addVal);
      } else {
        aggOut[baseIdx + d] = sat_ushort(static_cast<int>(aggOut[baseIdx + d]) + addVal);
      }
    }
    prevValid = currHasValid;
    __syncthreads();
  }

  if (!doBackwardPass) return;

  for (int k = 0; k < MAX_D_PER_LANE; ++k) lPrev[k] = MAX_PATH_INT;
  prevValid = false;

  x -= dx;
  y -= dy;
  for (int s = 0; s < steps; ++s, x -= dx, y -= dy) {
    const size_t baseIdx = (static_cast<size_t>(y) * width + x) * numDisparities;
    int cVal[MAX_D_PER_LANE];
    int laneMinPrev = MAX_PATH_INT;
    int hasAnyValid = 0;

    for (int k = 0; k < MAX_D_PER_LANE; ++k) {
      const int d = k * SGM_WG_SIZE + lane;
      if (d < numDisparities) {
        const short c = costIn[baseIdx + d];
        cVal[k] = static_cast<int>(c);
        if (c != INVALID_COST) hasAnyValid = 1;
        sharedLPrev[sub][d + 1] = lPrev[k];
        laneMinPrev = min(laneMinPrev, lPrev[k]);
      }
    }

    sharedMin[sub][lane] = laneMinPrev;
    __syncthreads();
    for (int stride = (SGM_WG_SIZE >> 1); stride > 0; stride >>= 1) {
      if (lane < stride) sharedMin[sub][lane] = min(sharedMin[sub][lane], sharedMin[sub][lane + stride]);
      __syncthreads();
    }
    const int minPrev = *sharedMin[sub];

    sharedMin[sub][lane] = hasAnyValid;
    __syncthreads();
    for (int stride = (SGM_WG_SIZE >> 1); stride > 0; stride >>= 1) {
      if (lane < stride) sharedMin[sub][lane] |= sharedMin[sub][lane + stride];
      __syncthreads();
    }
    const bool currHasValid = (sharedMin[sub] != 0);

    for (int k = 0; k < MAX_D_PER_LANE; ++k) {
      const int d = k * SGM_WG_SIZE + lane;
      if (d >= numDisparities) break;
      const int c = cVal[k];
      int lCurr = MAX_PATH_INT;
      if (c != INVALID_COST) {
        if (!prevValid || minPrev >= MAX_PATH_INT) {
          lCurr = c;
        } else {
          const int best = min(
              min(sharedLPrev[sub][d + 1], sharedLPrev[sub][d] + P1),
              min(sharedLPrev[sub][d + 2] + P1, minPrev + P2));
          lCurr = c + best - minPrev;
        }
      }
      lPrev[k] = lCurr;
      if (c != INVALID_COST) {
        aggOut[baseIdx + d] = sat_ushort(static_cast<int>(aggOut[baseIdx + d]) + lCurr);
      }
    }
    prevValid = currHasValid;
    __syncthreads();
  }
}


// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : hip_sgbm.hip (Part 2C)
// Author      : <Your Name> <<your.email@example.com>>
// Created     : 2026-11-28
// License     : MIT (SPDX-License-Identifier: MIT)
// =============================================================================


template <int MAX_DISP>
__global__ void k_wta_subpixel_and_right_scatter(
    const unsigned short* __restrict__ aggIn,
    const short* __restrict__ costIn,
    float* __restrict__ dispLOut,
    unsigned int* __restrict__ rightMinPacked,
    int width,
    int height,
    int minDisparity,
    int numDisparities,
    int uniquenessRatio,
    float invalidDisparity) {
  const int lane = threadIdx.x;
  const int sub = threadIdx.y;
  const int x = blockIdx.x * WTA_ROWS_PER_WG + sub;
  const int y = blockIdx.y;

  if (x >= width || y >= height) return;

  const size_t base = (static_cast<size_t>(y) * width + x) * numDisparities;

  __shared__ unsigned short sharedAgg[WTA_ROWS_PER_WG][MAX_DISP];
  __shared__ short sharedCost[WTA_ROWS_PER_WG][MAX_DISP];
  __shared__ int minCostBuf[WTA_ROWS_PER_WG][SGM_WG_SIZE];
  __shared__ int minDispBuf[WTA_ROWS_PER_WG][SGM_WG_SIZE];

  constexpr int MAX_D_PER_LANE = MAX_DISP / SGM_WG_SIZE;
  int localBestC = INT_MAX;
  int localBestD = -1;

  for (int k = 0; k < MAX_D_PER_LANE; ++k) {
    const int dIdx = k * SGM_WG_SIZE + lane;
    if (dIdx < numDisparities) {
      const short c = costIn[base + dIdx];
      const unsigned short a = aggIn[base + dIdx];
      sharedCost[sub][dIdx] = c;
      sharedAgg[sub][dIdx] = a;

      if (c != INVALID_COST && static_cast<int>(a) < localBestC) {
        localBestC = static_cast<int>(a);
        localBestD = dIdx;
      }
    }
  }

  minCostBuf[sub][lane] = localBestC;
  minDispBuf[sub][lane] = localBestD;
  __syncthreads();

  for (int stride = (SGM_WG_SIZE >> 1); stride > 0; stride >>= 1) {
    if (lane < stride) {
      const int cOther = minCostBuf[sub][lane + stride];
      const int dOther = minDispBuf[sub][lane + stride];
      const int cCurr = minCostBuf[sub][lane];
      const int dCurr = minDispBuf[sub][lane];
      if (cOther < cCurr || (cOther == cCurr && dOther >= 0 && (dCurr < 0 || dOther < dCurr))) {
        minCostBuf[sub][lane] = cOther;
        minDispBuf[sub][lane] = dOther;
      }
    }
    __syncthreads();
  }

  const int bestC = *minCostBuf[sub];
  const int bestD = *minDispBuf[sub];

  if (bestD < 0) {
    if (lane == 0) dispLOut[static_cast<size_t>(y) * width + x] = invalidDisparity;
    return;
  }

  if (uniquenessRatio > 0) {
    int localMinOther = INT_MAX;
    for (int k = 0; k < MAX_D_PER_LANE; ++k) {
      const int d = k * SGM_WG_SIZE + lane;
      if (d < numDisparities && abs(d - bestD) > 1 && sharedCost[sub][d] != INVALID_COST) {
        localMinOther = min(localMinOther, static_cast<int>(sharedAgg[sub][d]));
      }
    }

    minCostBuf[sub][lane] = localMinOther;
    __syncthreads();

    for (int stride = (SGM_WG_SIZE >> 1); stride > 0; stride >>= 1) {
      if (lane < stride) {
        minCostBuf[sub][lane] = min(minCostBuf[sub][lane], minCostBuf[sub][lane + stride]);
      }
      __syncthreads();
    }

    const int minOther = *minCostBuf[sub];
    if (minOther != INT_MAX) {
      if (static_cast<long long>(bestC) * (100 + uniquenessRatio) > static_cast<long long>(minOther) * 100LL) {
        if (lane == 0) dispLOut[static_cast<size_t>(y) * width + x] = invalidDisparity;
        return;
      }
    }
  }

  if (lane == 0) {
    const int dStart = max(0, bestD - 1);
    const int dEnd = min(numDisparities - 1, bestD + 1);
    for (int dCand = dStart; dCand <= dEnd; ++dCand) {
      if (sharedCost[sub][dCand] != INVALID_COST) {
        const int xr = x - (minDisparity + dCand);
        if (xr >= 0 && xr < width) {
          const unsigned int packed = (static_cast<unsigned int>(sharedAgg[sub][dCand]) << 16) | static_cast<unsigned int>(dCand);
          atomicMin(&rightMinPacked[static_cast<size_t>(y) * width + xr], packed);
        }
      }
    }

    float subpixelOffset = 0.0f;
    if (bestD > 0 && bestD < numDisparities - 1 &&
        sharedCost[sub][bestD - 1] != INVALID_COST &&
        sharedCost[sub][bestD + 1] != INVALID_COST) {
      const int cPrev = static_cast<int>(sharedAgg[sub][bestD - 1]);
      const int cCurr = static_cast<int>(sharedAgg[sub][bestD]);
      const int cNext = static_cast<int>(sharedAgg[sub][bestD + 1]);
      const int denom = 2 * (cPrev - 2 * cCurr + cNext);
      if (denom > 0) {
        subpixelOffset = fminf(fmaxf(static_cast<float>(cPrev - cNext) / static_cast<float>(denom), -0.5f), 0.5f);
      }
    }
    dispLOut[static_cast<size_t>(y) * width + x] = static_cast<float>(minDisparity + bestD) + subpixelOffset;
  }
}

// ─── Stage 4B: Left-Right Consistency Filter ─────────────────────────────────
__global__ void k_lr_check_packed(
    const unsigned int* __restrict__ rightMinPacked,
    float* __restrict__ dispLInOut,
    int width,
    int height,
    int minDisparity,
    int disp12MaxDiff,
    float invalidDisparity) {
  if (disp12MaxDiff < 0) return;

  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const size_t idxL = static_cast<size_t>(y) * width + x;
  const float dL = dispLInOut[idxL];
  if (dL == invalidDisparity) return;

  const int dLInt = static_cast<int>(roundf(dL));
  const int xr = x - dLInt;
  if (xr < 0 || xr >= width) {
    dispLInOut[idxL] = invalidDisparity;
    return;
  }

  const unsigned int packedR = rightMinPacked[static_cast<size_t>(y) * width + xr];
  if (packedR == 0xFFFFFFFFu) {
    dispLInOut[idxL] = invalidDisparity;
    return;
  }

  const int dRInt = minDisparity + static_cast<int>(packedR & 0xFFFFu);
  if (abs(dLInt - dRInt) > disp12MaxDiff) {
    dispLInOut[idxL] = invalidDisparity;
  }
}

}  // namespace

// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : hip_sgbm.hip (Part 3A)
// Author      : <Your Name> <<your.email@example.com>>
// Created     : 2026-11-28
// License     : MIT (SPDX-License-Identifier: MIT)
// =============================================================================

HipSgbm::HipSgbm(int width, int height, int numDisparities, int deviceId)
    : width_(width),
      height_(height),
      numPixels_(static_cast<size_t>(width) * static_cast<size_t>(height)),
      numDisparities_(numDisparities),
      deviceId_(deviceId) {
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  if (count <= 0) throw std::runtime_error("No ROCm HIP devices found");
  if (deviceId_ < 0 || deviceId_ >= count) deviceId_ = 0;

  HIP_CHECK(hipSetDevice(deviceId_));

  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, deviceId_));
  specs_.deviceName = prop.name;
  specs_.gcnArchName = prop.gcnArchName;
  specs_.multiProcessorCount = prop.multiProcessorCount;
  specs_.maxThreadsPerBlock = prop.maxThreadsPerBlock;
  specs_.sharedMemPerBlock = prop.sharedMemPerBlock;
  specs_.warpSize = prop.warpSize;
  specs_.integrated = (prop.integrated != 0);

  hipStream_t st = nullptr;
  HIP_CHECK(hipStreamCreate(&st));
  stream_ = st;

  allocateBuffers();
}

HipSgbm::~HipSgbm() {
  releaseBuffers();
  if (stream_) {
    HipCleanup(hipStreamDestroy(static_cast<hipStream_t>(stream_)), "hipStreamDestroy");
    stream_ = nullptr;
  }
  
  if (graphExec_) hipGraphExecDestroy(static_cast<hipGraphExec_t>(graphExec_));

}

void HipSgbm::allocateBuffers() {
  const size_t rawBytes = numPixels_ * sizeof(uint8_t);
  const size_t sobelBytes = numPixels_ * sizeof(int16_t);
  const size_t boundsBytes = numPixels_ * sizeof(short2);
  const size_t costBytes = numPixels_ * numDisparities_ * sizeof(int16_t);
  const size_t aggBytes = numPixels_ * numDisparities_ * sizeof(uint16_t);
  const size_t dispBytes = numPixels_ * sizeof(float);
  const size_t packedBytes = numPixels_ * sizeof(uint32_t);

  const size_t maxFullPixels = numPixels_ * 4;
  HIP_CHECK(hipMalloc(&dFullRawL_, maxFullPixels * sizeof(uint8_t)));
  HIP_CHECK(hipMalloc(&dFullRawR_, maxFullPixels * sizeof(uint8_t)));
  HIP_CHECK(hipMalloc(&dFullDispL_, maxFullPixels * sizeof(float)));

  HIP_CHECK(hipMalloc(&dRawL_, rawBytes));
  HIP_CHECK(hipMalloc(&dRawR_, rawBytes));
  HIP_CHECK(hipMalloc(&dSobelL_, sobelBytes));
  HIP_CHECK(hipMalloc(&dSobelR_, sobelBytes));
  HIP_CHECK(hipMalloc(&dSobelBoundsL_, boundsBytes));
  HIP_CHECK(hipMalloc(&dSobelBoundsR_, boundsBytes));
  HIP_CHECK(hipMalloc(&dRawBoundsL_, boundsBytes));
  HIP_CHECK(hipMalloc(&dRawBoundsR_, boundsBytes));
  HIP_CHECK(hipMalloc(&dCostL_, costBytes));
  HIP_CHECK(hipMalloc(&dAggL_, aggBytes));
  HIP_CHECK(hipMalloc(&dRightMinPacked_, packedBytes));
  HIP_CHECK(hipMalloc(&dDispL_, dispBytes));
}

void HipSgbm::releaseBuffers()
{
    SAFE_HIP_FREE(dFullRawL_);
    SAFE_HIP_FREE(dFullRawR_);

    SAFE_HIP_FREE(dFullDispL_);

    SAFE_HIP_FREE(dRawL_);
    SAFE_HIP_FREE(dRawR_);

    SAFE_HIP_FREE(dSobelL_);
    SAFE_HIP_FREE(dSobelR_);

    SAFE_HIP_FREE(dSobelBoundsL_);
    SAFE_HIP_FREE(dSobelBoundsR_);

    SAFE_HIP_FREE(dRawBoundsL_);
    SAFE_HIP_FREE(dRawBoundsR_);

    SAFE_HIP_FREE(dCostL_);
    SAFE_HIP_FREE(dAggL_);

    SAFE_HIP_FREE(dRightMinPacked_);

    SAFE_HIP_FREE(dDispL_);
}

// =============================================================================
// Project     : hip_sgbm — Hardware-Agnostic ROCm HIP Semi-Global Block Matching
// File        : hip_sgbm.hip (Upgraded Templated LDS + HIP Graph Replay - Part 3)
// Author      : Anshul Yadav <er.anshulyadav@gmail.com>
// Created     : 2026-11-29
// License     : MIT (SPDX-License-Identifier: MIT)
// =============================================================================

// Note: Add `void* graphExec_ = nullptr;` and `bool hasCachedParams_ = false; HipSgbmParams cachedParams_{};`
// to HipSgbm private members in include/hip_sgbm/hip_sgbm.h, and in ~HipSgbm():
//   if (graphExec_) hipGraphExecDestroy(static_cast<hipGraphExec_t>(graphExec_));

void HipSgbm::compute(
    const std::vector<uint8_t>& rawLeft,
    const std::vector<uint8_t>& rawRight,
    const HipSgbmParams& p,
    std::vector<float>& dispLOut,
    HipSgbmTimings& timings) {
  const auto tWallStart = std::chrono::steady_clock::now();
  hipStream_t st = static_cast<hipStream_t>(stream_);

  const bool isDown2 = (p.downsampleFactor == 2);
  const int outW = isDown2 ? ((p.outputWidth > 0) ? p.outputWidth : (width_ * 2)) : width_;
  const int outH = isDown2 ? ((p.outputHeight > 0) ? p.outputHeight : (height_ * 2)) : height_;
  const size_t outPixels = static_cast<size_t>(outW) * static_cast<size_t>(outH);

  // 1. Async Host-to-Device Image Upload
  if (isDown2) {
    HIP_CHECK(hipMemcpyAsync(dFullRawL_, rawLeft.data(), outPixels, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(dFullRawR_, rawRight.data(), outPixels, hipMemcpyHostToDevice, st));
  } else {
    HIP_CHECK(hipMemcpyAsync(dRawL_, rawLeft.data(), numPixels_, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(dRawR_, rawRight.data(), numPixels_, hipMemcpyHostToDevice, st));
  }

  // 2. Check if cached HIP Graph matches current parameters
  const bool paramsChanged =
      !hasCachedParams_ ||
      cachedParams_.minDisparity != p.minDisparity ||
      cachedParams_.blockSize != p.blockSize ||
      cachedParams_.P1 != p.P1 ||
      cachedParams_.P2 != p.P2 ||
      cachedParams_.preFilterCap != p.preFilterCap ||
      cachedParams_.uniquenessRatio != p.uniquenessRatio ||
      cachedParams_.disp12MaxDiff != p.disp12MaxDiff ||
      cachedParams_.invalidDisparity != p.invalidDisparity ||
      cachedParams_.sgmPaths != p.sgmPaths ||
      cachedParams_.downsampleFactor != p.downsampleFactor ||
      cachedParams_.outputWidth != p.outputWidth ||
      cachedParams_.outputHeight != p.outputHeight;

  auto launchPipeline = [&]() {
    const dim3 pfBlock(PF_WG_W, PF_WG_H);
    const dim3 pfGrid((width_ + PF_WG_W - 1) / PF_WG_W, (height_ + PF_WG_H - 1) / PF_WG_H);

    if (isDown2) {
      hipLaunchKernelGGL(k_downsample_2x, pfGrid, pfBlock, 0, st, dFullRawL_, dRawL_, outW, outH, width_, height_);
      hipLaunchKernelGGL(k_downsample_2x, pfGrid, pfBlock, 0, st, dFullRawR_, dRawR_, outW, outH, width_, height_);
    }

    hipLaunchKernelGGL(k_prefilter_and_bt_bounds, pfGrid, pfBlock, 0, st,
        dRawL_, dSobelL_, static_cast<short2*>(dSobelBoundsL_), static_cast<short2*>(dRawBoundsL_), width_, height_, p.preFilterCap);
    hipLaunchKernelGGL(k_prefilter_and_bt_bounds, pfGrid, pfBlock, 0, st,
        dRawR_, dSobelR_, static_cast<short2*>(dSobelBoundsR_), static_cast<short2*>(dRawBoundsR_), width_, height_, p.preFilterCap);

    const int effMinDisp = isDown2 ? (p.minDisparity / 2) : p.minDisparity;
    const int effBlock = isDown2 ? std::max(3, p.blockSize - 2) : p.blockSize;
    const dim3 costBlock(COST_WG_W, COST_WG_H);
    const dim3 costGrid((width_ + COST_WG_H - 1) / COST_WG_H, height_);

    if (numDisparities_ <= 64) {
      hipLaunchKernelGGL((k_bt_box_fused<64>), costGrid, costBlock, 0, st,
          dRawL_, dRawR_, dSobelL_, dSobelR_,
          static_cast<short2*>(dSobelBoundsL_), static_cast<short2*>(dSobelBoundsR_),
          static_cast<short2*>(dRawBoundsL_), static_cast<short2*>(dRawBoundsR_),
          reinterpret_cast<short2*>(dCostL_), width_, height_, effMinDisp, numDisparities_, effBlock);
    } else if (numDisparities_ <= 128) {
      hipLaunchKernelGGL((k_bt_box_fused<128>), costGrid, costBlock, 0, st,
          dRawL_, dRawR_, dSobelL_, dSobelR_,
          static_cast<short2*>(dSobelBoundsL_), static_cast<short2*>(dSobelBoundsR_),
          static_cast<short2*>(dRawBoundsL_), static_cast<short2*>(dRawBoundsR_),
          reinterpret_cast<short2*>(dCostL_), width_, height_, effMinDisp, numDisparities_, effBlock);
    } else {
      hipLaunchKernelGGL((k_bt_box_fused<256>), costGrid, costBlock, 0, st,
          dRawL_, dRawR_, dSobelL_, dSobelR_,
          static_cast<short2*>(dSobelBoundsL_), static_cast<short2*>(dSobelBoundsR_),
          static_cast<short2*>(dRawBoundsL_), static_cast<short2*>(dRawBoundsR_),
          reinterpret_cast<short2*>(dCostL_), width_, height_, effMinDisp, numDisparities_, effBlock);
    }

    struct Axis { int dx; int dy; size_t numScanlines; int doBackward; };
    std::vector<Axis> axes;
    if (p.sgmPaths == 3) {
      axes = {{1, 0, static_cast<size_t>(height_), 1}, {0, 1, static_cast<size_t>(width_), 0}};
    } else if (p.sgmPaths == 4) {
      axes = {{1, 0, static_cast<size_t>(height_), 1}, {0, 1, static_cast<size_t>(width_), 1}};
    } else {
      const int doBwd = (p.sgmPaths >= 8) ? 1 : 0;
      axes = {
          {1, 0, static_cast<size_t>(height_), 1},
          {0, 1, static_cast<size_t>(width_), doBwd},
          {1, 1, static_cast<size_t>(width_ + height_ - 1), doBwd},
          {-1, 1, static_cast<size_t>(width_ + height_ - 1), doBwd}};
    }

    const int effP1 = isDown2 ? std::max(1, (p.P1 * effBlock * effBlock) / (p.blockSize * p.blockSize)) : p.P1;
    const int effP2 = isDown2 ? std::max(1, (p.P2 * effBlock * effBlock) / (p.blockSize * p.blockSize)) : p.P2;
    const dim3 aggBlock(SGM_WG_SIZE, WTA_ROWS_PER_WG);

    for (size_t i = 0; i < axes.size(); ++i) {
      const int isFirst = (i == 0) ? 1 : 0;
      const dim3 aggGrid((axes[i].numScanlines + WTA_ROWS_PER_WG - 1) / WTA_ROWS_PER_WG, 1);
      if (numDisparities_ <= 64) {
        hipLaunchKernelGGL((k_sgm_bidi_axis<64>), aggGrid, aggBlock, 0, st,
            dCostL_, dAggL_, width_, height_, numDisparities_, effP1, effP2,
            axes[i].dx, axes[i].dy, isFirst, axes[i].doBackward);
      } else if (numDisparities_ <= 128) {
        hipLaunchKernelGGL((k_sgm_bidi_axis<128>), aggGrid, aggBlock, 0, st,
            dCostL_, dAggL_, width_, height_, numDisparities_, effP1, effP2,
            axes[i].dx, axes[i].dy, isFirst, axes[i].doBackward);
      } else {
        hipLaunchKernelGGL((k_sgm_bidi_axis<256>), aggGrid, aggBlock, 0, st,
            dCostL_, dAggL_, width_, height_, numDisparities_, effP1, effP2,
            axes[i].dx, axes[i].dy, isFirst, axes[i].doBackward);
      }
    }

    const unsigned int pixCount = static_cast<unsigned int>(numPixels_);
    hipLaunchKernelGGL(k_clear_uint, dim3((pixCount + 255) / 256), dim3(256), 0, st,
        dRightMinPacked_, 0xFFFFFFFFu, pixCount);

    const dim3 wtaGrid((width_ + WTA_ROWS_PER_WG - 1) / WTA_ROWS_PER_WG, height_);
    if (numDisparities_ <= 64) {
      hipLaunchKernelGGL((k_wta_subpixel_and_right_scatter<64>), wtaGrid, aggBlock, 0, st,
          dAggL_, dCostL_, dDispL_, dRightMinPacked_,
          width_, height_, effMinDisp, numDisparities_, p.uniquenessRatio, p.invalidDisparity);
    } else if (numDisparities_ <= 128) {
      hipLaunchKernelGGL((k_wta_subpixel_and_right_scatter<128>), wtaGrid, aggBlock, 0, st,
          dAggL_, dCostL_, dDispL_, dRightMinPacked_,
          width_, height_, effMinDisp, numDisparities_, p.uniquenessRatio, p.invalidDisparity);
    } else {
      hipLaunchKernelGGL((k_wta_subpixel_and_right_scatter<256>), wtaGrid, aggBlock, 0, st,
          dAggL_, dCostL_, dDispL_, dRightMinPacked_,
          width_, height_, effMinDisp, numDisparities_, p.uniquenessRatio, p.invalidDisparity);
    }

    hipLaunchKernelGGL(k_lr_check_packed, pfGrid, pfBlock, 0, st,
        dRightMinPacked_, dDispL_, width_, height_, effMinDisp, p.disp12MaxDiff, p.invalidDisparity);

    if (isDown2) {
      const dim3 upGrid((outW + PF_WG_W - 1) / PF_WG_W, (outH + PF_WG_H - 1) / PF_WG_H);
      hipLaunchKernelGGL(k_upsample_disp_2x, upGrid, pfBlock, 0, st,
          dDispL_, dFullDispL_, outW, outH, width_, height_, p.invalidDisparity);
    }
  };

  if (paramsChanged) {
    if (graphExec_) {
      HIP_CHECK(hipGraphExecDestroy(static_cast<hipGraphExec_t>(graphExec_)));
      graphExec_ = nullptr;
    }
    hipGraph_t graph = nullptr;
    HIP_CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
    launchPipeline();
    HIP_CHECK(hipStreamEndCapture(st, &graph));

    hipGraphExec_t exec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphDestroy(graph));
    graphExec_ = exec;
    cachedParams_ = p;
    hasCachedParams_ = true;
  }

  hipEvent_t evGpuStart = nullptr, evGpuStop = nullptr;
  HIP_CHECK(hipEventCreate(&evGpuStart));
  HIP_CHECK(hipEventCreate(&evGpuStop));
  HIP_CHECK(hipEventRecord(evGpuStart, st));

  // Single-call HIP Graph replay (~5 us launch overhead for all 10 kernels!)
  HIP_CHECK(hipGraphLaunch(static_cast<hipGraphExec_t>(graphExec_), st));

  HIP_CHECK(hipEventRecord(evGpuStop, st));

  dispLOut.resize(outPixels);
  if (isDown2) {
    HIP_CHECK(hipMemcpyAsync(dispLOut.data(), dFullDispL_, outPixels * sizeof(float), hipMemcpyDeviceToHost, st));
  } else {
    HIP_CHECK(hipMemcpyAsync(dispLOut.data(), dDispL_, numPixels_ * sizeof(float), hipMemcpyDeviceToHost, st));
  }

  HIP_CHECK(hipStreamSynchronize(st));

  float gpuMs = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&gpuMs, evGpuStart, evGpuStop));
  HIP_CHECK(hipEventDestroy(evGpuStart));
  HIP_CHECK(hipEventDestroy(evGpuStop));

  timings.prefilterMs = 0.0;
  timings.costVolumeMs = 0.0;
  timings.aggregationMs = 0.0;
  timings.wtaLrMs = 0.0;
  timings.totalGpuKernelMs = static_cast<double>(gpuMs);
  const auto tSp0 = std::chrono::steady_clock::now();
  speckleFilterHost(dispLOut, outW, outH, p.speckleWindowSize, p.speckleRange, p.invalidDisparity);
  const auto tSp1 = std::chrono::steady_clock::now();
  timings.speckleMs = std::chrono::duration<double, std::milli>(tSp1 - tSp0).count();
  timings.endToEndMs = std::chrono::duration<double, std::milli>(tSp1 - tWallStart).count();
}

void HipSgbm::speckleFilterHost(
    std::vector<float>& disp,
    int width,
    int height,
    int speckleWindowSize,
    int speckleRange,
    float invalidDisparity) {
  if (speckleWindowSize <= 0 || speckleRange <= 0) return;
  const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
  speckleVisited_.assign(n, 0);
  speckleStack_.clear();
  speckleComponent_.clear();

  const float maxDiff = static_cast<float>(speckleRange);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const size_t idx = static_cast<size_t>(y) * width + x;
      if (speckleVisited_[idx]) continue;
      const float d0 = disp[idx];
      if (d0 == invalidDisparity || !std::isfinite(d0)) {
        speckleVisited_[idx] = 1;
        continue;
      }

      speckleStack_.clear();
      speckleComponent_.clear();
      speckleVisited_[idx] = 1;
      speckleStack_.emplace_back(x, y);

      while (!speckleStack_.empty()) {
        const auto [cx, cy] = speckleStack_.back();
        speckleStack_.pop_back();
        speckleComponent_.emplace_back(cx, cy);
        const float dc = disp[static_cast<size_t>(cy) * width + cx];

        const int dx0 = -1, dx1 = 1, dx2 = 0, dx3 = 0;
        const int dy0 = 0, dy1 = 0, dy2 = -1, dy3 = 1;
        const int dxs[4] = {dx0, dx1, dx2, dx3};
        const int dys[4] = {dy0, dy1, dy2, dy3};
        for (int k = 0; k < 4; ++k) {
          const int nx = cx + dxs[k];
          const int ny = cy + dys[k];

          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
          const size_t nIdx = static_cast<size_t>(ny) * width + nx;
          if (speckleVisited_[nIdx]) continue;
          const float dn = disp[nIdx];
          if (dn == invalidDisparity || !std::isfinite(dn)) continue;
          if (std::fabs(dn - dc) <= maxDiff) {
            speckleVisited_[nIdx] = 1;
            speckleStack_.emplace_back(nx, ny);
          }
        }
      }

      if (static_cast<int>(speckleComponent_.size()) < speckleWindowSize) {
        for (const auto& [px, py] : speckleComponent_) {
          disp[static_cast<size_t>(py) * width + px] = invalidDisparity;
        }
      }
    }
  }
}
