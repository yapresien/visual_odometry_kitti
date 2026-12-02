# Semi-Global Block Matching (SGBM) — Explained Simply

## What's the goal?

In stereo visual odometry, we have two cameras side by side (left and right) looking at the same scene. To figure out how far away things are, we need to know **how much each pixel shifts horizontally** between the left and right images. That shift is called **disparity**.

Once we know the disparity d for a pixel, the distance is just:

    Z = (f_x * B) / d

where f_x is the camera focal length and B is the distance between the two cameras (the baseline). So **better disparity → better distance → better trajectory estimation**.

The hard part is finding that disparity **densely** (for every pixel), **accurately** (subpixel-level), and **fast** (real-time for robotics).

---

## The problem SGBM solves

There are two naive approaches, and both have problems:

- **Local block matching** (compare small patches): fast, but noisy in flat/textureless areas like roads or walls.
- **Global optimization** (solve the whole image at once with heavy math): accurate, but way too slow for real-time use.

**SGBM sits in the sweet spot** — nearly as accurate as global methods, but fast enough to run in real time. It was published by Hirschmüller in 2008 (TPAMI) and is still a workhorse today.

---

## How SGBM works — three steps

### Step 1: Measure how different two pixels look (matching cost)

For every pixel p in the left image and every possible disparity d, we ask: *"How different is this left pixel from the right pixel at position x - d?"*

SGBM uses a robust similarity measure (Birchfield–Tomasi) that looks at both raw brightness and edges (Sobel gradients). It then averages these differences over a small B x B window around the pixel, so a single noisy pixel doesn't ruin the result.

**Result:** a cost value C(p, d) for every pixel p and every candidate disparity d. Low cost = good match.

### Step 2: Smooth the costs along multiple directions (the "semi-global" part)

Raw costs are still noisy. Real scenes have smooth surfaces — neighboring pixels usually have similar disparities — except at object edges. So we want to enforce *smoothness* but allow *sharp jumps* at boundaries.

SGBM does this by running a **dynamic programming sweep** along several 1D directions across the image (typically 3, 5, or 8 paths: left-to-right, top-to-bottom, and diagonals). Along each path, it accumulates costs with two penalties:

- P1 — a small penalty when disparity changes by just 1 pixel. This keeps slanted surfaces (like roads and ramps) smooth.
- P2 — a larger penalty (P2 > P1) when disparity jumps sharply. This preserves crisp edges around cars, poles, and buildings.

The formula for each direction r is:

    L_r(p, d) = C(p, d)
              + min( L_r(p - r, d),
                     L_r(p - r, d - 1) + P1,
                     L_r(p - r, d + 1) + P1,
                     min over k of L_r(p - r, k) + P2 )
              - min over k of L_r(p - r, k)

The last term (subtracting the minimum) just keeps numbers from growing without bound.

We sum the costs from all directions to get a final cost per pixel per disparity:

    S(p, d) = sum over all directions r of L_r(p, d)

Running in many directions (instead of just two) is what makes it *semi*-global — it approximates a full 2D optimization without the full 2D cost.

### Step 3: Pick the best disparity and clean up

For each pixel, we choose the disparity with the **lowest total cost** (Winner-Take-All):

    d* = argmin over d of S(p, d)

Then two refinements:

- **Subpixel refinement** — fit a parabola through the cost values around the winner to get a fractional disparity (e.g., 12.37 px instead of 12 px). This matters because depth precision depends directly on subpixel accuracy.
- **Left–right consistency check** — compute disparity from left→right *and* right→left. If the two don't agree (within a tolerance like disp12MaxDiff), the pixel is probably occluded or mismatched, so mark it invalid:

    | d_L(x) - d_R(x - d_L) | <= disp12MaxDiff

---

## Why it matters in this project

The repo's GPU implementations (OpenCL 1.2/2.0/3.0 and native ROCm HIP) accelerate exactly this SGBM pipeline. The tuning choices map directly to the theory:

- **3 paths** = fastest, least accurate (OpenCV CPU MODE_SGBM_3WAY baseline: 22.97 ms stereo, 20.0 FPS, 50.737 m ATE).
- **5 paths** = good balance — the repo's sweet spot (12.19 ms stereo, 53.5 FPS, 32.680 m ATE on OpenCL ds=2x).
- **8 paths** = most accurate, slowest (native ROCm HIP MODE_HH: 16.73 ms stereo, 39.1 FPS, 32.472 m ATE).

The penalties P1 and P2 control how much the algorithm trusts smooth surfaces versus sharp edges — tuning them (plus the path count and downsampling factor ds) is what makes the trajectory drift drop by **~39%** compared to OpenCV's CPU 3-way SGBM (76.538 m → 46.814 m final endpoint drift on the 4,541-frame / 3.72 km KITTI Sequence 00 loop).

---

## Where this lives in the repository

- **Python reference pipeline** (python_source/) — uses OpenCV StereoSGBM + Lucas–Kanade optical flow + solvePnPRansac for rapid prototyping and ATE_RMSE / endpoint-drift evaluation.
- **Portable OpenCL SDK** (cpp_source/opencl_sgbm/) — kernels in kernels/opencl_sgbm.cl, host runtime in src/opencl_sgbm.cpp, with a persistent ISA binary cache (src/binary_cache.cpp). Compatible with OpenCL 1.2 / 2.0 / 3.0 via -DOPENCL_TARGET_VERSION=120|200|300.
- **Native ROCm HIP backend** — src/hip_sgbm.hip, with HIP Graph capture for low-overhead launches.
- **Tests** — GoogleTest unit + 100-frame KITTI accuracy suites under cpp_source/opencl_sgbm/tests/; Python unit + trajectory validation under py_tests/.

---

**In one sentence:** SGBM finds dense pixel correspondences between left and right images by combining a robust local matching cost with smoothness-aware dynamic programming in several directions, then refines and filters the result — giving accurate depth maps fast enough for real-time stereo visual odometry.

## Author & License

- **Author**: Anshul Yadav (`er.anshulyadav@gmail.com`)
- **License**: MIT (`SPDX-License-Identifier: MIT`)
