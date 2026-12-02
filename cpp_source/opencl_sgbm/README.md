# opencl_sgbm — Hardware-Agnostic OpenCL (1.2 / 2.0 / 3.0) & ROCm HIP Stereo SGBM SDK

A high-performance, self-tuning C++17 Semi-Global Block Matching (SGBM) stereo disparity library featuring **dual GPU backends**:
1. **Portable OpenCL 1.2 / 2.0 / 3.0 (`libopencl_sgbm.so`)**: Fully compliant across **OpenCL 1.2, 2.0, and 3.0** (`-DOPENCL_TARGET_VERSION=120|200|300`), running out-of-the-box on AMD APUs/dGPUs, NVIDIA CUDA/Jetson, and Intel GPUs with runtime device auto-tuning and persistent on-disk ISA binary caching (`clCreateProgramWithBinary`).
2. **Native ROCm HIP (`libhip_sgbm.so`)**: Native C++ HIP backend with compile-time LDS template specialization (`<64>`, `<128>`, `<256>`) and single-call `hipGraphExec_t` replay (~5 µs launch overhead).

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

### 2. Memory & Bandwidth Design

- **Dual-Disparity Vectorization (`short2` / `ushort2`)**: Packing adjacent disparities `(d, d+1)` into 32-bit vector loads/stores halves global memory transactions in Stage 2 (`k_bt_box_fused`) and doubles arithmetic intensity.
- **Bank-Conflict-Free LDS Padding**: Stage 1 pads the local tile stride (`PF_LDS_STRIDE = PF_TILE_W + 1 = 37`) so vertical halo reads across `32` warp lanes never hit shared-memory bank conflicts.
- **Zero-Allocation Right-View Consistency**: Instead of computing a full second cost volume for the right image (`2×` VRAM and `2×` compute), Stage 4A scatters winning left-view candidates `(cost << 16) | disp` into a 1D-per-pixel `uint32_t` buffer (`rightMinPacked`) using hardware `atomic_min` / `atomicMin`, enabling exact `disp12MaxDiff` filtering in `< 0.3 ms`.
- **8× Bandwidth Reduction in Multi-Scale Mode (`downsampleFactor = 2`)**: Running Stages 1–4 at `(W/2, H/2, D/2)` shrinks the cost and aggregation volumes from `119.5 MB` down to `14.9 MB` (fitting inside GPU L2 cache on integrated APUs) while edge-aware bilinear upsampling guards against depth discontinuity smearing (`|d - d_ref| <= 1.5 px`).

### 3. Hardware-Agnostic Execution & Caching Strategy

| Concern | OpenCL 1.2 / 2.0 / 3.0 (`libopencl_sgbm`) | Native ROCm HIP (`libhip_sgbm`) |
| :--- | :--- | :--- |
| **API / Spec Compatibility** | Strictly standard OpenCL C (`CL_TARGET_OPENCL_VERSION = 120`, `200`, or `300`) with zero deprecated 1.x APIs | Native C++ HIP (`hip/hip_runtime.h`), portable across AMD ROCm and NVIDIA CUDA |
| **Subgroup / Warp Width** | Queried dynamically via `CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE` (`32` on RDNA/NVIDIA, `64` on GCN/CDNA) | Queried via `hipGetDeviceProperties` (`prop.warpSize`) |
| **Kernel Specialization** | Runtime JIT `-D` flags (`WARP_WIDTH`, `NUM_DISPARITIES`, `D_PER_LANE`) | Compile-time C++ templates (`<64>`, `<128>`, `<256>`) sizing LDS tightly |
| **Startup & Launch Overhead** | Persistent on-disk ISA binary cache (`~/.cache/opencl_sgbm/*.bin`) keyed by OS, arch, GPU, driver, flags, and FNV-1a source hash | Precompiled `.hip_fatbin` + `hipGraphExec_t` single-call graph replay (`~5 µs`) |

### 4. Kernel Reference & Algorithmic Details

| Kernel Name | Grid / Work-Group Geometry | Shared / Local Memory (LDS) | Core Algorithm & Optimization Notes |
| :--- | :--- | :--- | :--- |
| **`k_downsample_2x`** | 2D: `(W/2, H/2)`<br>WG: `32 × 8` | None | Computes `2×2` box average `(p00 + p01 + p10 + p11 + 2) >> 2` with border clamping when `downsampleFactor == 2`. |
| **`k_prefilter_and_bt_bounds`** | 2D: `(W, H)`<br>WG: `32 × 8` | `tileRaw[12][37]` (`uchar`)<br>`tileSobel[12][37]` (`short`) | Loads a `36 × 12` tile (including 2-pixel halo) into LDS, computes clamped `[-preFilterCap, +preFilterCap]` Sobel-X derivatives, and emits half-pixel Birchfield–Tomasi `[min, max]` envelopes (`short2`). |
| **`k_bt_box_fused`** | 2D/3D: `(W/8, H)`<br>WG: `32 × 8` | `tileH[8 + 2·B2][(D/2) + 1]` (`ushort2`) | Evaluates 2 disparities `(d0, d1)` per lane simultaneously using symmetric Birchfield–Tomasi distance (`bt_sobel + bt_raw`) and sliding horizontal window sums in registers. |
| **`k_sgm_bidi_axis`** | 2D: `(ceil(Scanlines/8), 1)`<br>WG: `32 × 8` | `sharedLPrev[8][D + 2]` (`int`)<br>`sharedMin[8][32]` (`int`) | Sweeps horizontal `(1,0)`, vertical `(0,1)`, and diagonal `(±1,1)` scanlines with warp-parallel tree reductions and in-register bidirectional passes. |
| **`k_clear_uint`** | 1D: `(W·H)`<br>WG: `256` | None | Fast device fill initializing `rightMinPacked` to `0xFFFFFFFFu`. |
| **`k_wta_subpixel_and_right_scatter`** | 2D: `(W/8, H)`<br>WG: `32 × 8` | `sharedAgg[8][D]`, `sharedCost[8][D]`<br>`minCostBuf[8][32]`, `minDispBuf[8][32]` | Selects `bestD` via warp tree reduction, enforces `uniquenessRatio`, scatters `(aggCost << 16) | d` into `rightMinPacked` via `atomic_min` / `atomicMin`, and computes clamped quadratic subpixel refinement. |
| **`k_lr_check_packed`** | 2D: `(W, H)`<br>WG: `32 × 8` | None | Projects `xr = x - round(d_L)` and invalidates `d_L` if `|round(d_L) - d_R| > disp12MaxDiff`. |
| **`k_upsample_disp_2x`** | 2D: `(W, H)`<br>WG: `32 × 8` | None | Edge-aware bilinear upsampler rejecting depth discontinuities (`|d_ij - d_ref| > 1.5 px` in half-res) and scaling disparity by `2.0f`. |

---

## Verified Benchmarks (AMD Ryzen AI 9 HX 375 / Radeon 890M `gfx1102`)

### 1. KITTI Odometry Sequence 00 Full Trajectory Evaluation (`4,541` Frames / `3.72 km`)

| Backend & Mode | SGM Paths | Stereo Latency (Mean / Min) | Full VO Pipeline FPS | Trajectory ATE RMSE | Final Endpoint Drift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenCV CPU (`MODE_SGBM_3WAY`)** | 3-path | `22.97 ms` / `16.24 ms` | `20.0 FPS` | `50.737 m` | `76.538 m` (`2.06%`) |
| **OpenCL (`opencl_sgbm`, `ds=1x`)** | 3-path | `46.87 ms` / `35.88 ms` | `14.1 FPS` | `38.286 m` | `44.617 m` (`1.20%`) |
| **OpenCL (`opencl_sgbm`, `ds=2x`)** | 5-path | **`12.19 ms` / `9.70 ms`** | **`53.5 FPS`** | `32.680 m` | **`46.814 m` (`1.26%`)** |
| **Native ROCm HIP (`hip_sgbm`, `ds=2x`)** | 5-path | **`14.12 ms` / `11.84 ms`** | **`48.9 FPS`** | — | — |
| **Native ROCm HIP (`hip_sgbm`, `ds=2x`, `MODE_HH`)** | **8-path** | **`16.73 ms` / `14.24 ms`** | **`39.1 FPS`** | **`32.472 m`** | **`50.235 m` (`1.35%`)** |

### 2. Standalone GPU Profiler (`1240 × 376 × D=128`, 5-Path)

| Backend | Mode | GPU Kernel Time | End-to-End Time (incl. Host Speckle) | Synthetic MAE |
| :--- | :--- | :--- | :--- | :--- |
| **ROCm HIP (`hip_sgbm_profile`)** | `ds=2x` | **`9.39 ms`** | **`14.82 ms` (`67.5 FPS`)** | `0.046 px` |
| **ROCm HIP (`hip_sgbm_profile`)** | `ds=1x` | `62.63 ms` | `67.62 ms` (`14.8 FPS`) | `0.014 px` |

---

## Build, Test & Package

### Configure & Build (OpenCL 1.2, 2.0, or 3.0 + Optional ROCm HIP)

    mkdir -p build && cd build
    cmake -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_INSTALL_PREFIX=/usr/local \
          -DOPENCL_TARGET_VERSION=120 \
          -DSGBM_ENABLE_HIP=ON \
          -DOPENCL_SGBM_BUILD_TESTS=ON ..
    cmake --build . -j$(nproc)

*(Pass `-DOPENCL_TARGET_VERSION=200` or `-DOPENCL_TARGET_VERSION=300` to target OpenCL 2.0 or 3.0 headers and device compiler standards.)*

### Run Unit Tests & KITTI Benchmarks

    # Run self-contained synthetic unit tests (zero external dataset required)
    ctest --output-on-failure -R unit_tests

    # Run 100-frame KITTI benchmarks (via environment variable or CLI flag)
    KITTI_SEQ_DIR=/path/to/dataset_kitti/sequences/00 ./opencl_sgbm_kitti_gtest
