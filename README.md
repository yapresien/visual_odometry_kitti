# Stereo Visual Odometry on KITTI — Python Reference & GPU-Accelerated C++ SDK (OpenCL 1.2 / 2.0 / 3.0 & ROCm HIP)

A complete **Stereo Visual Odometry (VO)** repository evaluated on the [KITTI Odometry Benchmark](https://cvlibs.net), combining:
1. **Python Stereo VO Reference Pipeline (`python_source/`)**: Rapid prototyping and trajectory evaluation (`ATE_RMSE` and endpoint drift) across KITTI stereo sequences using OpenCV `StereoSGBM`, Lucas–Kanade optical flow, and `solvePnPRansac`.
2. **Hardware-Agnostic C++17 GPU Engine (`cpp_source/opencl_sgbm` & `hip_sgbm`)**: Custom, self-tuning **OpenCL (1.2 / 2.0 / 3.0)** and **native ROCm HIP** Semi-Global Block Matching libraries that accelerate dense disparity estimation up to **53.5 FPS** (`12.19 ms` stereo) while cutting trajectory drift by **~39%** compared to OpenCV's CPU 3-way SGBM.

---

## Introduction to Semi-Global Block Matching (SGBM)

In stereo visual odometry, recovering accurate 3D metric scale ($Z = \frac{f_x \cdot B}{d}$) from rectified left and right camera frames requires finding dense, subpixel-accurate horizontal pixel correspondences (disparity $d = x_L - x_R$).

**Semi-Global Block Matching (SGBM)** (Hirschmüller, *TPAMI* 2008) bridges the gap between fast local block matching (noisy in textureless regions) and global Markov Random Field optimization (too slow for real-time robotics):

1. **Matching Cost ($C(\mathbf{p}, d)$)**: Computes Birchfield–Tomasi subpixel-insensitive pixel dissimilarity across horizontal Sobel gradients and raw intensities, aggregated over a local $B \times B$ window.
2. **Multi-Directional Dynamic Programming ($L_{\mathbf{r}}(\mathbf{p}, d)$)**: Approximates a 2D smoothness energy function by summing 1D minimum-cost paths along **3, 4, 5, or 8 scanline directions** ($\mathbf{r} \in \{L\leftrightarrow R, T\leftrightarrow B, TL\leftrightarrow BR, TR\leftrightarrow BL\}$):
   $$L_{\mathbf{r}}(\mathbf{p}, d) = C(\mathbf{p}, d) + \min\Big(L_{\mathbf{r}}(\mathbf{p}-\mathbf{r}, d),\; L_{\mathbf{r}}(\mathbf{p}-\mathbf{r}, d \pm 1) + P_1,\; \min_{k} L_{\mathbf{r}}(\mathbf{p}-\mathbf{r}, k) + P_2\Big) - \min_{k} L_{\mathbf{r}}(\mathbf{p}-\mathbf{r}, k)$$
   - **$P_1$**: Small penalty for $\pm 1\text{ px}$ disparity changes (preserves slanted road surfaces and ramps).
   - **$P_2$**: Larger penalty ($P_2 > P_1$) for sharp disparity jumps (preserves crisp object boundaries on cars, poles, and buildings).
3. **Subpixel Refinement & Left–Right Consistency**: Winner-Take-All (WTA) selects $d^* = \arg\min_d \sum_{\mathbf{r}} L_{\mathbf{r}}(\mathbf{p}, d)$, refines it with quadratic parabola fitting, and filters occlusions via Left–Right consistency ($|d_L(x) - d_R(x - d_L)| \le \text{disp12MaxDiff}$).

---

## Repository Structure

    visual_odometry_kitti/
    ├── README.md                      # Project overview, SGBM theory, Python & C++ usage
    ├── LICENSE                        # MIT License
    ├── setup.py / setup.cfg           # Python package configuration
    ├── python_source/                 # Python KITTI Stereo VO reference implementation
    ├── py_tests/                      # Python unit & trajectory validation tests
    └── cpp_source/
        ├── CMakeLists.txt             # Top-level C++ VO & GPU SGBM build
        └── opencl_sgbm/               # Portable OpenCL (1.2/2.0/3.0) + ROCm HIP SGBM SDK
            ├── README.md              # Kernel architecture, LDS layout & CPack guide
            ├── CMakeLists.txt
            ├── include/
            │   ├── opencl_sgbm/       # OpenCL runtime & persistent ISA binary cache
            │   └── hip_sgbm/          # Native ROCm HIP runtime & HIP Graph capture
            ├── src/
            │   ├── opencl_sgbm.cpp
            │   ├── binary_cache.cpp
            │   └── hip_sgbm.hip
            ├── kernels/
            │   └── opencl_sgbm.cl
            ├── apps/                  # Standalone CLI profilers (opencl_sgbm_profile, hip_sgbm_profile)
            ├── demo/                  # High-FPS C++ KITTI Stereo VO demo
            └── tests/                 # GoogleTest unit & 100-frame KITTI accuracy suites

---

## Quick Start: Python KITTI Stereo VO (`python_source/`)

### 1. Prerequisites
- **Python >= 3.9** (`.python-version`) with `numpy`, `opencv-python`, and `matplotlib`
- **KITTI Odometry Grayscale Dataset** (`sequences/00`–`10` and `poses/00.txt`–`10.txt`)

    pip install -e .
    pip install numpy opencv-python matplotlib

### 2. Run the Python KITTI Pipeline & Tests

    # Run Python Stereo VO from python_source/
    python3 python_source/<vo_script>.py --seq_dir /path/to/dataset_kitti/sequences/00 \
                                        --gt_poses /path/to/dataset_kitti/poses/00.txt

    # Run Python test suite
    pytest py_tests/

### 3. Evaluate Trajectory Accuracy (`ATE_RMSE` & Endpoint Drift)
Any generated `est_traj.txt` (12-column KITTI $3 \times 4$ pose format) can be evaluated directly against ground truth:

    python3 -c "
    import numpy as np
    est = np.loadtxt('est_traj.txt')[:, [3, 7, 11]]
    gt  = np.loadtxt('/path/to/dataset_kitti/poses/00.txt')[:, [3, 7, 11]]
    n = min(len(est), len(gt))
    err = np.linalg.norm(est[:n] - gt[:n], axis=1)
    dist = np.sum(np.linalg.norm(np.diff(gt[:n], axis=0), axis=1))
    print(f'Frames={n} | PathLen={dist:.1f} m | ATE_RMSE={np.sqrt(np.mean(err**2)):.3f} m | EndDrift={err[-1]:.3f} m ({100*err[-1]/dist:.2f}%)')
    "

---

## High-Speed C++ GPU Pipeline (`OpenCL 1.2 / 2.0 / 3.0` & `ROCm HIP`)

Both the OpenCL kernels (`kernels/opencl_sgbm.cl`) and C++17 host runtime are **100% compatible with OpenCL 1.2, 2.0, and 3.0** (`-DOPENCL_TARGET_VERSION=120|200|300`), alongside a native **ROCm HIP** backend (`libhip_sgbm.so`):

    cd cpp_source
    mkdir -p build && cd build
    cmake -DCMAKE_BUILD_TYPE=Release \
          -DOPENCL_TARGET_VERSION=120 \
          -DSGBM_ENABLE_HIP=ON ..
    cmake --build . -j$(nproc)

    # Run 4,541-frame KITTI Sequence 00 with OpenCL (53.5 FPS)
    ./opencl_sgbm/opencl_sgbm_kitti --kitti-seqdir=/path/to/dataset_kitti/sequences/00

    # Run 4,541-frame KITTI Sequence 00 with Native ROCm HIP (48.9 FPS 5-path / 39.1 FPS 8-path)
    ./opencl_sgbm/hip_sgbm_kitti --kitti-seqdir=/path/to/dataset_kitti/sequences/00

See [`cpp_source/opencl_sgbm/README.md`](cpp_source/opencl_sgbm/README.md) for detailed GPU kernel architecture, LDS memory layouts, `ctest` suites, and `.deb` / `.tar.gz` `CPack` packaging instructions.

---

## Verified KITTI Sequence 00 Benchmarks (`4,541` Frames / `3.72 km`)

Evaluated on **AMD Ryzen AI 9 HX 375 / Radeon 890M (`gfx1102`)** across the full 3.72 km KITTI Sequence 00 loop (pure frame-to-frame stereo PnP, zero loop closure):

| Backend & Mode | SGM Paths | Stereo Latency (Mean / Min) | Full VO Pipeline FPS | Trajectory ATE RMSE | Final Endpoint Drift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenCV CPU (`MODE_SGBM_3WAY`)** | 3-path | `22.97 ms` / `16.24 ms` | `20.0 FPS` | `50.737 m` | `76.538 m` (`2.06%`) |
| **OpenCL (`opencl_sgbm`, `ds=1x`)** | 3-path | `46.87 ms` / `35.88 ms` | `14.1 FPS` | `38.286 m` | `44.617 m` (`1.20%`) |
| **OpenCL (`opencl_sgbm`, `ds=2x`)** | 5-path | **`12.19 ms` / `9.70 ms`** | **`53.5 FPS`** | `32.680 m` | **`46.814 m` (`1.26%`)** |
| **Native ROCm HIP (`hip_sgbm`, `ds=2x`)** | 5-path | **`14.12 ms` / `11.84 ms`** | **`48.9 FPS`** | — | — |
| **Native ROCm HIP (`hip_sgbm`, `ds=2x`, `MODE_HH`)** | **8-path** | **`16.73 ms` / `14.24 ms`** | **`39.1 FPS`** | **`32.472 m`** | **`50.235 m` (`1.35%`)** |

---

## Author & License

- **Author**: Anshul Yadav (`er.anshulyadav@gmail.com`)
- **License**: MIT (`SPDX-License-Identifier: MIT`)
