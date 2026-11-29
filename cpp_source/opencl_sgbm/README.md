# opencl_sgbm — Hardware-Agnostic OpenCL 1.2 & ROCm HIP Stereo SGBM SDK

A high-performance, self-tuning C++17 Semi-Global Block Matching (SGBM) stereo disparity library featuring **dual GPU backends**:
1. **Portable OpenCL 1.2 (`libopencl_sgbm.so`)**: Runs out-of-the-box across AMD APUs/dGPUs, NVIDIA CUDA/Jetson, and Intel GPUs with runtime device auto-tuning and persistent on-disk ISA binary caching (`clCreateProgramWithBinary`).
2. **Native ROCm HIP (`libhip_sgbm.so`)**: Native C++ HIP backend with compile-time LDS template specialization (`<64>`, `<128>`, `<256>`) and single-call `hipGraphExec_t` replay (~5 µs launch overhead).

---

## Key Features

- **4-Stage Fused GPU Stereo Pipeline**:
  1. **Tiled Sobel-X Prefilter & Dual Birchfield–Tomasi Bounds**: Computes clamped horizontal Sobel gradients and subpixel `[min, max]` bounds for both raw intensity and Sobel responses in Shared/Local Memory.
  2. **Fused Dual-BT + `B×B` Box Cost Aggregation**: Evaluates two disparities per thread (`short2` / `ushort2`) with horizontal sliding-window reduction in LDS to minimize global memory bandwidth.
  3. **Bidirectional Multi-Path SGM Sweep**: Supports **3-path** (`MODE_SGBM_3WAY`: `L↔R + T→B`), **4-path** (`L↔R + T↔B`), **5-path** (`MODE_SGBM`), and **8-path** (`MODE_HH`) dynamic programming with cooperative warp/work-group reductions.
  4. **Fused Left WTA + Subpixel Parabola + Atomic Right-View Scatter & LR Check**: Performs quadratic subpixel refinement and packs `(cost << 16) | disp` via `atomic_min` / `atomicMin` for single-pass Left–Right consistency filtering.
- **2× Multi-Scale Mode (`downsampleFactor = 2`)**: On-GPU `2×2` box downsampling and edge-aware bilinear disparity upsampling (`×2.0` scale) cuts DRAM traffic by **8×** while preserving subpixel accuracy.
- **Zero-Startup-Lag ISA Binary Cache (OpenCL)**: Automatically detects host OS/CPU architecture, OpenCL device, driver version, compiler flags, and kernel source hash to cache compiled GPU binaries under `~/.cache/opencl_sgbm/`.
- **Production Packaging**: Exports CMake `find_package(opencl_sgbm)` targets, standalone CLI profilers (`opencl_sgbm_profile`, `hip_sgbm_profile`), self-contained GoogleTest suites, and `CPack` `.deb` / `.tar.gz` installers.

---
## System Architecture & Design

### 1. End-to-End 4-Stage GPU Pipeline

    Raw Stereo Pair (Left / Right Grayscale U8, W × H)
         │
         ├──► [Optional 2× Downsample] (k_downsample_2x: 2×2 Box Average → W/2 × H/2)
         ▼
    ┌─────────────────────────────────────────────────────────────────────────┐
    │ Stage 1: Tiled Sobel-X Prefilter & Birchfield-Tomasi Bounds             │
    │ Kernel: k_prefilter_and_bt_bounds (32×8 WG, 36×12 LDS Tile + Halo)      │
    │ • Computes clamped horizontal Sobel-X gradient in Shared/Local Memory   │
    │ • Emits subpixel [min, max] bounds for both Sobel & Raw intensities     │
    └────────────────────────────────────┬────────────────────────────────────┘
                                         ▼
    ┌─────────────────────────────────────────────────────────────────────────┐
    │ Stage 2: Fused Dual Birchfield-Tomasi Cost + B×B Box Aggregation        │
    │ Kernel: k_bt_box_fused (32×8 WG, Dual-Disparity short2 / ushort2)       │
    │ • Evaluates 2 disparities per lane simultaneously (50% fewer loads)     │
    │ • Sliding horizontal row sums in LDS eliminate redundant box reads      │
    └────────────────────────────────────┬────────────────────────────────────┘
                                         ▼
    ┌─────────────────────────────────────────────────────────────────────────┐
    │ Stage 3: Bidirectional Multi-Path Semi-Global Matching (SGM)            │
    │ Kernel: k_sgm_bidi_axis (32-lane warp × 8 scanlines/WG)                 │
    │ • Sweeps 3, 4, 5, or 8 paths (L↔R, T↔B, TL↔BR, TR↔BL)                   │
    │ • Cooperative tree reduction in LDS finds min_k L_r(p - r, k) per step  │
    └────────────────────────────────────┬────────────────────────────────────┘
                                         ▼
    ┌─────────────────────────────────────────────────────────────────────────┐
    │ Stage 4: Fused WTA + Subpixel Parabola + Atomic Right-View LR Check     │
    │ Kernels: k_clear_uint → k_wta_subpixel_and_right_scatter → k_lr_check   │
    │ • Quadratic subpixel interpolation & uniqueness ratio filtering         │
    │ • Atomic scatter packs (cost << 16) | disp into rightMinPacked[y][xr]   │
    │ • Single-pass Left-Right consistency check (|d_L - d_R| <= disp12Max)   │
    └────────────────────────────────────┬────────────────────────────────────┘
                                         │
         ├──► [Optional 2× Edge-Aware Upsample] (k_upsample_disp_2x → W × H)
         ▼
    Host Connected-Components Speckle Filter → Final Float32 Disparity Map

---

### 2. Memory & Bandwidth Design

- **Dual-Disparity Vectorization (`short2` / `ushort2`)**: Packing adjacent disparities `(d, d+1)` into 32-bit vector loads/stores halves global memory transactions in Stage 2 (`k_bt_box_fused`) and doubles arithmetic intensity.
- **Bank-Conflict-Free LDS Padding**: Stage 1 pads the local tile stride (`PF_LDS_STRIDE = PF_TILE_W + 1 = 37`) so vertical halo reads across `32` warp lanes never hit shared-memory bank conflicts.
- **Zero-Allocation Right-View Consistency**: Instead of computing a full second cost volume for the right image (`2×` VRAM and `2×` compute), Stage 4A scatters the winning left-view candidates `(cost << 16) | disp` into a 1D-per-pixel `uint32_t` buffer (`rightMinPacked`) using hardware `atomic_min` / `atomicMin`, enabling exact `disp12MaxDiff` filtering in `< 0.3 ms`.
- **8× Bandwidth Reduction in Multi-Scale Mode (`downsampleFactor = 2`)**: Running Stages 1–4 at `(W/2, H/2, D/2)` shrinks the cost and aggregation volumes from `119.5 MB` down to `14.9 MB` (fitting inside GPU L2 cache on integrated APUs) while edge-aware bilinear upsampling guards against depth discontinuity smearing (`|d - d_ref| <= 1.5 px`).

---

### 3. Hardware-Agnostic Execution & Caching Strategy

| Concern | OpenCL 1.2 Backend (`libopencl_sgbm`) | Native ROCm HIP Backend (`libhip_sgbm`) |
| :--- | :--- | :--- |
| **Subgroup / Warp Width** | Queried dynamically via `CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE` (`32` on RDNA/NVIDIA, `64` on GCN/CDNA) | Queried via `hipGetDeviceProperties` (`prop.warpSize`) |
| **Kernel Specialization** | Runtime JIT `-D` flags (`WARP_WIDTH`, `NUM_DISPARITIES`, `D_PER_LANE`) | Compile-time C++ templates (`<64>`, `<128>`, `<256>`) sizing LDS tightly |
| **Startup & Launch Overhead** | Persistent on-disk ISA binary cache (`~/.cache/opencl_sgbm/*.bin`) keyed by OS, arch, GPU, driver, flags, and FNV-1a source hash | Precompiled `.hip_fatbin` + `hipGraphExec_t` single-call graph replay (`~5 µs`) |

### 4. Kernel Reference & Algorithmic Details

All OpenCL 1.2 kernels reside in `kernels/opencl_sgbm.cl` and map 1-to-1 to their templated C++ equivalents in `src/hip_sgbm.hip`:

| Kernel Name | Grid / Work-Group Geometry | Shared / Local Memory (LDS) | Core Algorithm & Optimization Notes |
| :--- | :--- | :--- | :--- |
| **`k_downsample_2x`** | 2D: `(W/2, H/2)`<br>WG: `32 × 8` | None (pure coalesced global reads/writes) | Computes `2×2` box average `(p00 + p01 + p10 + p11 + 2) >> 2` with border clamping when `downsampleFactor == 2`. |
| **`k_prefilter_and_bt_bounds`** | 2D: `(W, H)`<br>WG: `32 × 8` | `tileRaw[12][37]` (`uchar`)<br>`tileSobel[12][37]` (`short`)<br>*(~1.3 KB LDS, `+1` padded stride)* | Loads a `36 × 12` tile (including 2-pixel halo) into LDS, computes clamped `[-preFilterCap, +preFilterCap]` Sobel-X derivatives, and emits half-pixel Birchfield–Tomasi `[min, max]` envelopes (`short2`) for both Sobel and raw intensities. |
| **`k_bt_box_fused`** | 2D/3D: `(W/8, H)`<br>WG: `32 × 8`<br>*(32 disparity lanes × 8 cols)* | `tileH[8 + 2·B2][(D/2) + 1]` (`ushort2`)<br>*(1.0 KB for `D=64`, 4.1 KB for `D=128`)* | **Fused Pixel Cost + `B×B` Box Filter.** Each lane evaluates 2 disparities `(d0, d1)` simultaneously using symmetric Birchfield–Tomasi distance on both Sobel and raw bounds (`bt_sobel + bt_raw`), stores `ushort2` into `tileH`, and accumulates sliding horizontal window sums in registers (`int2 blockSum[]`) across `by ∈ [-B2, +B2]`. |
| **`k_sgm_bidi_axis`** | 2D: `(ceil(Scanlines/8), 1)`<br>WG: `32 × 8`<br>*(8 independent scanlines/WG)* | `sharedLPrev[8][D + 2]` (`int`)<br>`sharedMin[8][32]` (`int`)<br>*(3.1 KB for `D=64`, 5.2 KB for `D=128`)* | **Bidirectional Dynamic Programming Sweep.** Steps along horizontal `(1,0)`, vertical `(0,1)`, and diagonal `(±1,1)` scanlines. Each 32-thread warp cooperates on one pixel's `D` disparities (`D/32` disparities/lane), performing a parallel tree reduction in `sharedMin` to compute `min_k L_r(p - r, k)` and evaluating `L_r(p, d) = C(p, d) + min(L(d), L(d-1)+P1, L(d+1)+P1, minPrev+P2) - minPrev`. Performs forward and optional backward sweep in-register without global intermediate writes. |
| **`k_clear_uint`** | 1D: `(W·H)`<br>WG: `256` | None | Fast device fill initializing `rightMinPacked` to `0xFFFFFFFFu` (`cost = 0xFFFF`, `disp = 0xFFFF`) prior to right-view atomic scatter. |
| **`k_wta_subpixel_and_right_scatter`** | 2D: `(W/8, H)`<br>WG: `32 × 8`<br>*(8 pixels/WG)* | `sharedAgg[8][D]` (`ushort`)<br>`sharedCost[8][D]` (`short`)<br>`minCostBuf[8][32]`, `minDispBuf[8][32]` | **Winner-Take-All + Uniqueness + Subpixel + Atomic Right Scatter.** Finds minimum aggregated cost `bestD` via warp tree reduction, enforces `(100 + uniquenessRatio) · bestC <= 100 · secondBestC` for `|d - bestD| > 1`, scatters `(aggCost << 16) | d` into `rightMinPacked[y][x - (minDisp + d)]` via `atomic_min` / `atomicMin`, and refines `bestD` with clamped quadratic parabola interpolation `clamp((C_prev - C_next) / (2*(C_prev - 2*C_curr + C_next)), -0.5, 0.5)`. |
| **`k_lr_check_packed`** | 2D: `(W, H)`<br>WG: `32 × 8` | None | **Left–Right Consistency Filter.** Projects `xr = x - round(d_L)`, unpacks the minimum-cost right-view disparity `d_R = minDisp + (packed & 0xFFFF)`, and invalidates `d_L` if `|round(d_L) - d_R| > disp12MaxDiff`. |
| **`k_upsample_disp_2x`** | 2D: `(W, H)`<br>WG: `32 × 8` | None | **Edge-Aware Bilinear Disparity Upsampler.** Maps full-res pixel centers `(fx, fy)` to half-res coordinates, rejects invalid neighbors and depth discontinuities (`|d_ij - d_ref| > 1.5 px` in half-res), and scales valid interpolated disparity by `2.0f`. |


## Verified Benchmarks (AMD Ryzen AI 9 HX 375 / Radeon 890M `gfx1102`)

### 1. KITTI Odometry Sequence 00 Full Trajectory Evaluation (`4,541` Frames / `3.72 km`)

| Backend & Mode | SGM Paths | Stereo Latency (Mean / Min) | Full VO Pipeline FPS | Trajectory ATE RMSE | Final Endpoint Drift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenCV CPU (`MODE_SGBM_3WAY`)** | 3-path | `22.97 ms` / `16.24 ms` | `20.0 FPS` | `50.737 m` | `76.538 m` (`2.06%`) |
| **OpenCL 1.2 (`opencl_sgbm`, `ds=1x`)** | 3-path | `46.87 ms` / `35.88 ms` | `14.1 FPS` | `38.286 m` | `44.617 m` (`1.20%`) |
| **OpenCL 1.2 (`opencl_sgbm`, `ds=2x`)** | 5-path | **`12.19 ms` / `9.70 ms`** | **`53.5 FPS`** | `32.680 m` | **`46.814 m` (`1.26%`)** |
| **Native ROCm HIP (`hip_sgbm`, `ds=2x`)** | 5-path | **`14.12 ms` / `11.84 ms`** | **`48.9 FPS`** | — | — |
| **Native ROCm HIP (`hip_sgbm`, `ds=2x`, `MODE_HH`)** | **8-path** | **`16.73 ms` / `14.24 ms`** | **`39.1 FPS`** | **`32.472 m`** | **`50.235 m` (`1.35%`)** |

### 2. Standalone GPU Profiler (`1240 × 376 × D=128`, 5-Path)

| Backend | Mode | GPU Kernel Time | End-to-End Time (incl. Host Speckle) | Synthetic MAE |
| :--- | :--- | :--- | :--- | :--- |
| **ROCm HIP (`hip_sgbm_profile`)** | `ds=2x` | **`9.39 ms`** | **`14.82 ms` (`67.5 FPS`)** | `0.046 px` |
| **ROCm HIP (`hip_sgbm_profile`)** | `ds=1x` | `62.63 ms` | `67.62 ms` (`14.8 FPS`) | `0.014 px` |

---

## Repository Layout

    opencl_sgbm/
    ├── CMakeLists.txt
    ├── include/
    │   ├── opencl_sgbm/
    │   │   ├── opencl_sgbm.h          # OpenCL 1.2 SGBM public C++ API
    │   │   └── binary_cache.h         # OS/arch detection & persistent ISA binary cache
    │   └── hip_sgbm/
    │       └── hip_sgbm.h             # Native ROCm HIP SGBM public C++ API
    ├── src/
    │   ├── opencl_sgbm.cpp            # OpenCL host runtime & device auto-tuner
    │   ├── binary_cache.cpp           # FNV-1a cache key & binary serialization
    │   └── hip_sgbm.hip               # Native HIP kernels + HIP Graph capture/replay
    ├── kernels/
    │   └── opencl_sgbm.cl             # Single self-contained OpenCL 1.2 kernel file
    ├── apps/
    │   ├── opencl_sgbm_profile.cpp    # Zero-dependency OpenCL CLI profiler
    │   └── hip_sgbm_profile.cpp       # Zero-dependency ROCm HIP CLI profiler
    ├── demo/
    │   └── kitti_dataset_demo.cpp     # Full 3D stereo visual odometry pipeline
    └── tests/
        ├── test_unit_stages.cpp       # Synthetic OpenCL GoogleTest suite
        ├── test_hip_sgbm.cpp          # Synthetic HIP + OpenCL parity GoogleTest suite
        ├── test_kitti_benchmark.cpp   # 100-frame KITTI OpenCL vs. OpenCV benchmark
        └── test_hip_kitti_benchmark.cpp # 100-frame KITTI HIP vs. OpenCV benchmark

---

## Build, Test & Package

### Prerequisites
- **C++17 compiler** (`GCC >= 9` or `Clang >= 12`) & **CMake >= 3.16**
- **OpenCL 1.2+ ICD loader & headers** (`ocl-icd-opencl-dev` / ROCm OpenCL / NVIDIA CUDA OpenCL)
- *(Optional)* **ROCm HIP SDK** (`clang++ -x hip`, `libamdhip64`) for `libhip_sgbm.so`
- *(Optional)* **OpenCV >= 4.2** for KITTI demo and benchmark targets

### Configure & Build Release

    mkdir -p build && cd build
    cmake -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_INSTALL_PREFIX=/usr/local \
          -DSGBM_ENABLE_HIP=ON \
          -DOPENCL_SGBM_BUILD_TESTS=ON ..
    cmake --build . -j$(nproc)

### Run Unit Tests & KITTI Benchmarks

    # Run self-contained synthetic unit tests (no external dataset required)
    ctest --output-on-failure -R unit_tests

    # Run 100-frame KITTI benchmarks (via environment variable or CLI flag)
    KITTI_SEQ_DIR=/path/to/dataset_kitti/sequences/00 ./opencl_sgbm_kitti_gtest
    ./hip_sgbm_kitti_gtest --kitti-seqdir=/path/to/dataset_kitti/sequences/00

### Build Distributable `.deb` & `.tar.gz` Packages

    cpack -G "TGZ;DEB"
    sudo dpkg -i libopencl-sgbm-1.0.0-Linux.deb
    sudo ldconfig

---

## Quick Usage

### 1. CLI Profilers

    # OpenCL 1.2 target profiler (human-readable or JSON)
    opencl_sgbm_profile --width 1240 --height 376 --disp 128 --paths 5 --json

    # Native ROCm HIP profiler (1x full-res or 2x downsampled)
    hip_sgbm_profile --ds 2 --paths 5
    hip_sgbm_profile --ds 1 --paths 5

    # KITTI Stereo Visual Odometry Demo (OpenCL, HIP, or CPU fallback)
    ./opencl_sgbm_kitti --kitti-seqdir=/path/to/sequences/00
    ./hip_sgbm_kitti --kitti-seqdir=/path/to/sequences/00 --hip
    ./opencl_sgbm_kitti --kitti-seqdir=/path/to/sequences/00 --no-ocl

### 2. Linking in a Downstream CMake Project

    find_package(opencl_sgbm REQUIRED)
    target_link_libraries(your_app PRIVATE opencl_sgbm::opencl_sgbm)

### 3. C++ API Example (OpenCL & HIP)

    #include <opencl_sgbm/opencl_sgbm.h>

    const int width = 1241, height = 376, numDisp = 128, ds = 2;
    OpenClSgbm sgbm(width / ds, height / ds, numDisp / ds);

    ClSgbmParams params;
    params.sgmPaths = 5;
    params.downsampleFactor = ds;

    std::vector<float> disparity;
    ClSgbmTimings timings;
    sgbm.compute(leftGrayU8, rightGrayU8, params, disparity, timings);

---

## Author & License

- **Author**: Anshul Yadav (`er.anshulyadav@gmail.com`)
- **License**: MIT (`SPDX-License-Identifier: MIT`)
