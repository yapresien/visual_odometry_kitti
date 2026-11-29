
#include "opencl_sgbm/opencl_sgbm.h"
#include "opencl_sgbm/binary_cache.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#define CL_CHECK(err)                                                                                                        \
  do {                                                                                                                       \
    cl_int _err = (err);                                                                                                     \
    if (_err != CL_SUCCESS) {                                                                                                \
      throw std::runtime_error("OpenCL error " + std::to_string(_err) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
    }                                                                                                                        \
  } while (0)

static std::string KernelLanguageOption() {
#if OPENCL_TARGET_VERSION >= 300
  return "-cl-std=CL2.0";  // AMD ROCm's OpenCL compiler (comgr / LLVM) does not support -cl-std=CL3.0 (CL_BUILD_PROGRAM_FAILURE = -11) — it supports up to -cl-std=CL2.0 (and -cl-std=CL1.2).
#elif OPENCL_TARGET_VERSION >= 200
  return "-cl-std=CL2.0";
#elif OPENCL_TARGET_VERSION >= 120
  return "-cl-std=CL1.2";
#elif OPENCL_TARGET_VERSION >= 110
  return "-cl-std=CL1.1";
#else
  return "-cl-std=CL1.0";
#endif
}
OpenClSgbm::OpenClSgbm( int width, int height, int numDisparities, const TuningConfig& tuning) 
  : width_(width), height_(height), numDisparities_(numDisparities), 
  numPixels_(static_cast<size_t>(width) * height), 
  tuningConfig_(tuning) {
  
    if (width_ <= 0 || height_ <= 0 || numDisparities_ <= 0) {
    throw std::invalid_argument("Invalid image dimensions or numDisparities");
  }

  auto devices = selectDevice(tuningConfig_.preferredVendor);
  device_ = devices.empty() ? nullptr : devices[0];
  assert(device_ != nullptr);
  specs_ = queryAndTuneDevice(device_, tuningConfig_);
  initContextAndQueue();
  buildProgram({OPENCL_SGBM_DEFAULT_KERNEL_PATH});
  refineWarpWidthFromKernel();  // Queries CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE & rebuilds if needed
  allocateBuffers();
}

OpenClSgbm::OpenClSgbm(const std::vector<std::string>& clFilePaths, int width, int height, int numDisparities, const TuningConfig& tuning) 
  : clFilePaths_(clFilePaths), width_(width), height_(height), 
  numDisparities_(numDisparities), 
  numPixels_(static_cast<size_t>(width) * height), 
  tuningConfig_(tuning) {
  
    if (width_ <= 0 || height_ <= 0 || numDisparities_ <= 0) {
    throw std::invalid_argument("Invalid image dimensions or numDisparities");
  }

  auto devices = selectDevice(tuningConfig_.preferredVendor);
  device_ = devices.empty() ? nullptr : devices[0];
  assert(device_ != nullptr);
  specs_ = queryAndTuneDevice(device_, tuningConfig_);
  initContextAndQueue();
  buildProgram(clFilePaths);
  refineWarpWidthFromKernel();  // Queries CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE & rebuilds if needed
  allocateBuffers();
}

OpenClSgbm::~OpenClSgbm() {
  if (bufRawL_) clReleaseMemObject(bufRawL_);
  if (bufSobelL_) clReleaseMemObject(bufSobelL_);
  if (bufSobelBoundsL_) clReleaseMemObject(bufSobelBoundsL_);
  if (bufRawBoundsL_) clReleaseMemObject(bufRawBoundsL_);
  if (kernelClearUint_) clReleaseKernel(kernelClearUint_);

  if (kernelPrefilter_) clReleaseKernel(kernelPrefilter_);
  if (kernelBtPixel_) clReleaseKernel(kernelBtPixel_);
  if (kernelAggDir_) clReleaseKernel(kernelAggDir_);
  if (kernelLrCheck_) clReleaseKernel(kernelLrCheck_);

  if (bufDispL_) clReleaseMemObject(bufDispL_);
  if (bufRightMinPacked_) clReleaseMemObject(bufRightMinPacked_);

  if (program_) clReleaseProgram(program_);
  if (queue_) clReleaseCommandQueue(queue_);
  if (context_) clReleaseContext(context_);
}

std::vector<cl_device_id> OpenClSgbm::selectDevice(const std::string& preferredVendor) {
  cl_uint numPlatforms = 0;
  CL_CHECK(clGetPlatformIDs(0, nullptr, &numPlatforms));
  if (numPlatforms == 0) throw std::runtime_error("No OpenCL platforms found");

  std::vector<cl_platform_id> platforms(numPlatforms);
  CL_CHECK(clGetPlatformIDs(numPlatforms, platforms.data(), nullptr));

  cl_device_id fallbackGpu = nullptr;

  for (auto plat : platforms) {
    cl_uint numDevices = 0;
    if (clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr, &numDevices) != CL_SUCCESS || numDevices == 0) {
      continue;
    }

    std::vector<cl_device_id> devices(numDevices);
    CL_CHECK(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, numDevices, devices.data(), nullptr));

    std::array<char, 256> vendor{};
    clGetPlatformInfo(plat, CL_PLATFORM_VENDOR, vendor.size(), vendor.data(), nullptr);
    const std::string vendorStr(vendor.data());

    if (!preferredVendor.empty() && vendorStr.find(preferredVendor) != std::string::npos) {
      platform_ = plat;
      return devices;
    }

    if (!fallbackGpu) {
      platform_ = plat;
      fallbackGpu = devices[0];
    }
  }

  if (!fallbackGpu) throw std::runtime_error("No OpenCL GPU device found");
  return {fallbackGpu};
}

std::string OpenClSgbm::detectOpenClCStandard(cl_device_id device) {
  std::array<char, 256> ver{};
  clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, ver.size(), ver.data(), nullptr);
  const std::string v(ver.data());

  // Clamp at CL2.0: AMD ROCm comgr rejects -cl-std=CL3.0, and CL2.0/CL1.2 is universally supported
  if (v.find("OpenCL C 2.") != std::string::npos || v.find("OpenCL C 3.") != std::string::npos) {
    return "-cl-std=CL2.0";
  }
  return "-cl-std=CL1.2";
}

std::string OpenClSgbm::buildCompilerOptions(const DeviceSpecs& specs, const TuningConfig& cfg, int numDisparities) {
  const int apron = 2;
  const int pfTileW = static_cast<int>(specs.pfWgW) + 2 * apron;
  const int pfTileH = static_cast<int>(specs.pfWgH) + 2 * apron;
  // Make LDS stride odd (coprime to power-of-2 LDS bank counts 16/32/64) to prevent bank conflicts
  const int pfLdsStride = (pfTileW % 2 == 0) ? (pfTileW + 1) : pfTileW;

  const int maxDPerLane = (numDisparities + static_cast<int>(specs.sgmWgSize) - 1) / static_cast<int>(specs.sgmWgSize);

  auto cl_ver = detectOpenClCStandard(device_);  // Ensure OpenCL C standard is detected before building options

  std::ostringstream opts;
  opts << " -cl-mad-enable -cl-fast-relaxed-math "
       << "-D WARP_WIDTH=" << specs.warpWidth << " "
       << "-D PF_WG_W=" << specs.pfWgW << " "
       << "-D PF_WG_H=" << specs.pfWgH << " "
       << "-D PF_TILE_W=" << pfTileW << " "
       << "-D PF_TILE_H=" << pfTileH << " "
       << "-D PF_LDS_STRIDE=" << pfLdsStride << " "
       << "-D COST_WG_W=" << specs.costWgW << " "
       << "-D COST_WG_H=" << specs.costWgH << " "
       << "-D SGM_WG_SIZE=" << specs.sgmWgSize << " "
       << "-D WTA_ROWS_PER_WG=" << specs.costWgH << " "
       << "-D NUM_DISPARITIES=" << numDisparities << " "
       << "-D D_PER_LANE=" << maxDPerLane << " "
       << "-D MAX_B2=" << (cfg.maxBlockSize / 2) << " "
       << "-D INVALID_COST=32767 ";
  return opts.str();
}
void OpenClSgbm::buildProgram(const std::vector<std::string>& clFilePaths) {
std::string kernelSource;
for (const auto& clFilePath : clFilePaths) {
    std::string path = clFilePath;
    std::ifstream file(path);

#ifdef OPENCL_SGBM_SOURCE_KERNEL_PATH
    if (!file) {
        std::ifstream fb(OPENCL_SGBM_SOURCE_KERNEL_PATH);
        if (fb) { file.swap(fb); path = OPENCL_SGBM_SOURCE_KERNEL_PATH; }
    }
#endif

    if (!file) throw std::runtime_error("Failed to open kernel file: " + path);

    std::stringstream ss;
    ss << file.rdbuf();
    kernelSource += ss.str();
    kernelSource += "\n";
}

  std::string buildOpts = KernelLanguageOption();
  const auto cflags = buildCompilerOptions(specs_, tuningConfig_, numDisparities_);
  if (!cflags.empty()) {
    buildOpts += " ";
    buildOpts += cflags;
  }

  // Query driver version for persistent ISA cache key
  std::array<char, 256> driverBuf{};
  clGetDeviceInfo(device_, CL_DEVICE_VERSION, driverBuf.size(), driverBuf.data(), nullptr);
  const auto hostInfo = opencl_sgbm::detectHostPlatform();
  const std::string cachePath = opencl_sgbm::buildCacheKeyPath(
      hostInfo, specs_.deviceName, driverBuf.data(), buildOpts, kernelSource);

  cl_int err = CL_SUCCESS;
  if (!opencl_sgbm::loadProgramBinary(context_, device_, cachePath, buildOpts, program_)) {
    std::cout << "Compiling OpenCL kernels for target (" << specs_.deviceName << ")...\n";
    const char* srcPtr = kernelSource.c_str();
    const size_t srcLen = kernelSource.size();
    program_ = clCreateProgramWithSource(context_, 1, &srcPtr, &srcLen, &err);
    CL_CHECK(err);

    err = clBuildProgram(program_, 1, &device_, buildOpts.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
      size_t logSize = 0;
      clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
      std::string buildLog(logSize, '\0');
      clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, logSize, buildLog.data(), nullptr);
      std::cerr << "OpenCL Build Log:\n" << buildLog << "\n";
      CL_CHECK(err);
    }
    opencl_sgbm::saveProgramBinary(program_, cachePath);
  }

  // Create kernels
  kernelClearUint_    = clCreateKernel(program_, "k_clear_uint", &err);                     CL_CHECK(err);
  kernelPrefilter_    = clCreateKernel(program_, "k_prefilter_and_bt_bounds", &err);        CL_CHECK(err);
  kernelBtBoxFused_   = clCreateKernel(program_, "k_bt_box_fused", &err);                   CL_CHECK(err);
  kernelDownsample2x_ = clCreateKernel(program_, "k_downsample_2x", &err);                  CL_CHECK(err);
  kernelUpsample2x_   = clCreateKernel(program_, "k_upsample_disp_2x", &err);               CL_CHECK(err);
  kernelAggBidiAxis_  = clCreateKernel(program_, "k_sgm_bidi_axis", &err);                  CL_CHECK(err);
  kernelWtaScatter_   = clCreateKernel(program_, "k_wta_subpixel_and_right_scatter", &err); CL_CHECK(err);
  kernelLrCheck_      = clCreateKernel(program_, "k_lr_check_packed", &err);                CL_CHECK(err);
}


void OpenClSgbm::refineWarpWidthFromKernel() {
  if (tuningConfig_.overrideWarpWidth > 0) return;  // User explicitly forced a warp width

  size_t hwWarpWidth = 0;
  CL_CHECK(clGetKernelWorkGroupInfo(kernelPrefilter_, device_, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(hwWarpWidth), &hwWarpWidth, nullptr));

  if (hwWarpWidth > 0 && hwWarpWidth != specs_.warpWidth) {
    tuningConfig_.overrideWarpWidth = hwWarpWidth;
    specs_ = queryAndTuneDevice(device_, tuningConfig_);
    // Release old program/kernels and rebuild with exact hardware warp width
    clReleaseKernel(kernelBtPixel_);
    clReleaseKernel(kernelPrefilter_);
    clReleaseKernel(kernelAggDir_);
    clReleaseKernel(kernelDownsample2x_);
    clReleaseKernel(kernelUpsample2x_);
    clReleaseProgram(program_);
    buildProgram(clFilePaths_);
  }
}

DeviceSpecs OpenClSgbm::queryAndTuneDevice(cl_device_id device, const TuningConfig& cfg) {
  DeviceSpecs specs;
  char nameBuf[256] = {0};
  clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(nameBuf), nameBuf, nullptr);
  specs.deviceName = nameBuf;

  clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(specs.maxComputeUnits), &specs.maxComputeUnits, nullptr);
  clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(specs.maxWorkGroupSize), &specs.maxWorkGroupSize, nullptr);
  clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(specs.localMemSizeBytes), &specs.localMemSizeBytes, nullptr);
  clGetDeviceInfo(device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(specs.unifiedMemory), &specs.unifiedMemory, nullptr);

  // Use user override or safe default before kernel inspection
  specs.warpWidth = (cfg.overrideWarpWidth > 0) ? cfg.overrideWarpWidth : 32;
  size_t targetWg = (cfg.overrideWgSize > 0) ? cfg.overrideWgSize : 256;
  specs.preferredWgSize = std::min(targetWg, specs.maxWorkGroupSize);

  // Derive 2D tile dimensions: pfWgW = warpWidth (coalesced row), pfWgH = preferredWgSize / warpWidth
  specs.pfWgW = std::min(specs.warpWidth, specs.preferredWgSize);
  specs.pfWgH = std::max<size_t>(1, specs.preferredWgSize / specs.pfWgW);

  specs.costWgW = specs.pfWgW;
  specs.costWgH = specs.pfWgH;
  specs.sgmWgSize = (cfg.overrideSgmScanWgSize > 0) ? cfg.overrideSgmScanWgSize : specs.warpWidth;

  return specs;
}

double OpenClSgbm::runPrefilter(const std::vector<uint8_t>& rawLeft, int preFilterCap, std::vector<int16_t>& sobelOut, std::vector<cl_short2>& sobelBoundsOut, std::vector<cl_short2>& rawBoundsOut) {
  cl_int err = CL_SUCCESS;

  // 1. Zero-copy map input buffer into host address space (Radeon 890M unified memory)
  void* mappedIn = clEnqueueMapBuffer(queue_, bufRawL_, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0, numPixels_ * sizeof(uint8_t), 0, nullptr, nullptr, &err);
  CL_CHECK(err);
  std::memcpy(mappedIn, rawLeft.data(), numPixels_ * sizeof(uint8_t));
  CL_CHECK(clEnqueueUnmapMemObject(queue_, bufRawL_, mappedIn, 0, nullptr, nullptr));

  // 2. Bind kernel arguments
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 0, sizeof(cl_mem), &bufRawL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 1, sizeof(cl_mem), &bufSobelL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 2, sizeof(cl_mem), &bufSobelBoundsL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 3, sizeof(cl_mem), &bufRawBoundsL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 4, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 5, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 6, sizeof(int), &preFilterCap));

  // 3. Dispatch 32x8 Wave32 work-groups (256 threads/WG)
  // Lines 68-71 in runPrefilter():
  // Stage 1 dispatch:
  const std::array<size_t, 2> pfLocal = {specs_.pfWgW, specs_.pfWgH};
  const std::array<size_t, 2> pfGlobal = {((static_cast<size_t>(width_) + specs_.pfWgW - 1) / specs_.pfWgW) * specs_.pfWgW, ((static_cast<size_t>(height_) + specs_.pfWgH - 1) / specs_.pfWgH) * specs_.pfWgH};

  cl_event profEvent = nullptr;
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelPrefilter_, 2, nullptr, pfGlobal.data(), pfLocal.data(), 0, nullptr, &profEvent));

  CL_CHECK(clFinish(queue_));

  // Query hardware GPU profiling timestamps (1ns resolution per clinfo)
  cl_ulong tStart = 0, tEnd = 0;
  CL_CHECK(clGetEventProfilingInfo(profEvent, CL_PROFILING_COMMAND_START, sizeof(tStart), &tStart, nullptr));
  CL_CHECK(clGetEventProfilingInfo(profEvent, CL_PROFILING_COMMAND_END, sizeof(tEnd), &tEnd, nullptr));
  clReleaseEvent(profEvent);
  const double kernelMs = static_cast<double>(tEnd - tStart) * 1e-6;

  // 4. Zero-copy readback of Sobel-X and packed short2 BT bounds
  sobelOut.resize(numPixels_);
  sobelBoundsOut.resize(numPixels_);
  rawBoundsOut.resize(numPixels_);

  auto* pSobel = static_cast<int16_t*>(clEnqueueMapBuffer(queue_, bufSobelL_, CL_TRUE, CL_MAP_READ, 0, numPixels_ * sizeof(int16_t), 0, nullptr, nullptr, &err));
  CL_CHECK(err);
  std::memcpy(sobelOut.data(), pSobel, numPixels_ * sizeof(int16_t));
  CL_CHECK(clEnqueueUnmapMemObject(queue_, bufSobelL_, pSobel, 0, nullptr, nullptr));

  auto* pSobelB = static_cast<cl_short2*>(clEnqueueMapBuffer(queue_, bufSobelBoundsL_, CL_TRUE, CL_MAP_READ, 0, numPixels_ * sizeof(cl_short2), 0, nullptr, nullptr, &err));
  CL_CHECK(err);
  std::memcpy(sobelBoundsOut.data(), pSobelB, numPixels_ * sizeof(cl_short2));
  CL_CHECK(clEnqueueUnmapMemObject(queue_, bufSobelBoundsL_, pSobelB, 0, nullptr, nullptr));

  auto* pRawB = static_cast<cl_short2*>(clEnqueueMapBuffer(queue_, bufRawBoundsL_, CL_TRUE, CL_MAP_READ, 0, numPixels_ * sizeof(cl_short2), 0, nullptr, nullptr, &err));
  CL_CHECK(err);
  std::memcpy(rawBoundsOut.data(), pRawB, numPixels_ * sizeof(cl_short2));
  CL_CHECK(clEnqueueUnmapMemObject(queue_, bufRawBoundsL_, pRawB, 0, nullptr, nullptr));

  return kernelMs;
}

double OpenClSgbm::runBoxCost(const std::vector<uint8_t>& rawLeft, const std::vector<uint8_t>& rawRight, int preFilterCap, int minDisparity, int blockSize, std::vector<short>& costOut) {
  // 1. Non-blocking upload of Left and Right raw images (hardware-agnostic)
  CL_CHECK(clEnqueueWriteBuffer(queue_, bufRawL_, CL_FALSE, 0, numPixels_ * sizeof(uint8_t), rawLeft.data(), 0, nullptr, nullptr));
  CL_CHECK(clEnqueueWriteBuffer(queue_, bufRawR_, CL_FALSE, 0, numPixels_ * sizeof(uint8_t), rawRight.data(), 0, nullptr, nullptr));

  // 2. Stage 1: Prefilter + Birchfield-Tomasi Bounds (BOTH Left & Right)
  const std::array<size_t, 2> pfLocal = {specs_.pfWgW, specs_.pfWgH};
  const std::array<size_t, 2> pfGlobal = {((static_cast<size_t>(width_) + specs_.pfWgW - 1) / specs_.pfWgW) * specs_.pfWgW, ((static_cast<size_t>(height_) + specs_.pfWgH - 1) / specs_.pfWgH) * specs_.pfWgH};

  CL_CHECK(clSetKernelArg(kernelPrefilter_, 0, sizeof(cl_mem), &bufRawL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 1, sizeof(cl_mem), &bufSobelL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 2, sizeof(cl_mem), &bufSobelBoundsL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 3, sizeof(cl_mem), &bufRawBoundsL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 4, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 5, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 6, sizeof(int), &preFilterCap));
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelPrefilter_, 2, nullptr, pfGlobal.data(), pfLocal.data(), 0, nullptr, nullptr));

  CL_CHECK(clSetKernelArg(kernelPrefilter_, 0, sizeof(cl_mem), &bufRawR_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 1, sizeof(cl_mem), &bufSobelR_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 2, sizeof(cl_mem), &bufSobelBoundsR_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 3, sizeof(cl_mem), &bufRawBoundsR_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 4, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 5, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 6, sizeof(int), &preFilterCap));
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelPrefilter_, 2, nullptr, pfGlobal.data(), pfLocal.data(), 0, nullptr, nullptr));

  // 3. Stage 2: Fused Dual-BT Pixel Cost + BxB Box Filter (k_bt_box_fused)
  const std::array<size_t, 3> stage2Local = {specs_.costWgW, specs_.costWgH, 1};
  const std::array<size_t, 3> stage2Global = {((static_cast<size_t>(width_) + specs_.costWgH - 1) / specs_.costWgH) * specs_.costWgW, static_cast<size_t>(height_) * specs_.costWgH, 1};

  cl_event evCost = nullptr;
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 0, sizeof(cl_mem), &bufRawL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 1, sizeof(cl_mem), &bufRawR_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 2, sizeof(cl_mem), &bufSobelL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 3, sizeof(cl_mem), &bufSobelR_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 4, sizeof(cl_mem), &bufSobelBoundsL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 5, sizeof(cl_mem), &bufSobelBoundsR_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 6, sizeof(cl_mem), &bufRawBoundsL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 7, sizeof(cl_mem), &bufRawBoundsR_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 8, sizeof(cl_mem), &bufCostL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 9, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 10, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 11, sizeof(int), &minDisparity));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 12, sizeof(int), &numDisparities_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 13, sizeof(int), &blockSize));
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelBtBoxFused_, 3, nullptr, stage2Global.data(), stage2Local.data(), 0, nullptr, &evCost));

  // 4. Blocking readback into costOut (also drains queue_ cleanly)
  const size_t totalElems = numPixels_ * static_cast<size_t>(numDisparities_);
  costOut.resize(totalElems);
  CL_CHECK(clEnqueueReadBuffer(queue_, bufCostL_, CL_TRUE, 0, totalElems * sizeof(short), costOut.data(), 0, nullptr, nullptr));

  cl_ulong t0 = 0, t1 = 0;
  CL_CHECK(clGetEventProfilingInfo(evCost, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr));
  CL_CHECK(clGetEventProfilingInfo(evCost, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr));
  clReleaseEvent(evCost);

  return static_cast<double>(t1 - t0) * 1e-6;
}

double OpenClSgbm::runAggregate(int P1, int P2, std::vector<uint16_t>& aggOut) {
  struct Dir {
    int dx;
    int dy;
    size_t numScanlines;
  };

  const std::array<Dir, 8> dirs = {{{1, 0, static_cast<size_t>(height_)}, {-1, 0, static_cast<size_t>(height_)}, {0, 1, static_cast<size_t>(width_)}, {0, -1, static_cast<size_t>(width_)}, {1, 1, static_cast<size_t>(width_ + height_ - 1)}, {-1, 1, static_cast<size_t>(width_ + height_ - 1)}, {1, -1, static_cast<size_t>(width_ + height_ - 1)}, {-1, -1, static_cast<size_t>(width_ + height_ - 1)}}};

  CL_CHECK(clSetKernelArg(kernelAggDir_, 0, sizeof(cl_mem), &bufCostL_));
  CL_CHECK(clSetKernelArg(kernelAggDir_, 1, sizeof(cl_mem), &bufAggL_));
  CL_CHECK(clSetKernelArg(kernelAggDir_, 2, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelAggDir_, 3, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelAggDir_, 4, sizeof(int), &numDisparities_));
  CL_CHECK(clSetKernelArg(kernelAggDir_, 5, sizeof(int), &P1));
  CL_CHECK(clSetKernelArg(kernelAggDir_, 6, sizeof(int), &P2));

  std::array<cl_event, 8> events{};
  const size_t localSize = specs_.sgmWgSize;

  for (size_t i = 0; i < dirs.size(); ++i) {
    const int isFirst = (i == 0) ? 1 : 0;
    CL_CHECK(clSetKernelArg(kernelAggDir_, 7, sizeof(int), &dirs[i].dx));
    CL_CHECK(clSetKernelArg(kernelAggDir_, 8, sizeof(int), &dirs[i].dy));
    CL_CHECK(clSetKernelArg(kernelAggDir_, 9, sizeof(int), &isFirst));

    const size_t globalSize = dirs[i].numScanlines * localSize;
    CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelAggDir_, 1, nullptr, &globalSize, &localSize, 0, nullptr, &events[i]));
  }

  CL_CHECK(clFinish(queue_));

  double totalAggMs = 0.0;
  for (size_t i = 0; i < dirs.size(); ++i) {
    cl_ulong t0 = 0, t1 = 0;
    CL_CHECK(clGetEventProfilingInfo(events[i], CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr));
    CL_CHECK(clGetEventProfilingInfo(events[i], CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr));
    clReleaseEvent(events[i]);
    totalAggMs += static_cast<double>(t1 - t0) * 1e-6;
  }

  cl_int err = CL_SUCCESS;
  const size_t totalElems = numPixels_ * static_cast<size_t>(numDisparities_);
  aggOut.resize(totalElems);
  auto* pAgg = static_cast<int32_t*>(clEnqueueMapBuffer(queue_, bufAggL_, CL_TRUE, CL_MAP_READ, 0, totalElems * sizeof(int32_t), 0, nullptr, nullptr, &err));
  CL_CHECK(err);
  std::memcpy(aggOut.data(), pAgg, totalElems * sizeof(int32_t));
  CL_CHECK(clEnqueueUnmapMemObject(queue_, bufAggL_, pAgg, 0, nullptr, nullptr));

  return totalAggMs;
}

double OpenClSgbm::runDisparitySelection(const ClSgbmParams& p, std::vector<float>& dispLOut) {
  // 4A. Left WTA + non-adjacent uniqueness + parabolic sub-pixel

  // const std::array<size_t, 2> wtaLocal = {specs_.sgmWgSize, 1};
  // const std::array<size_t, 2> wtaGlobal = {static_cast<size_t>(width_) * specs_.sgmWgSize, static_cast<size_t>(height_)};

  //cl_event evWtaL = nullptr;

  // 4C. Integer Left-Right consistency check
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 0, sizeof(cl_mem), &bufRightMinPacked_));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 1, sizeof(cl_mem), &bufDispL_));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 2, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 3, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 4, sizeof(int), &p.disp12MaxDiff));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 5, sizeof(float), &p.invalidDisparity));

  const std::array<size_t, 2> lrLocal = {specs_.pfWgW, specs_.pfWgH};
  const std::array<size_t, 2> lrGlobal = {((static_cast<size_t>(width_) + specs_.pfWgW - 1) / specs_.pfWgW) * specs_.pfWgW, ((static_cast<size_t>(height_) + specs_.pfWgH - 1) / specs_.pfWgH) * specs_.pfWgH};

  cl_event evLr = nullptr;
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelLrCheck_, 2, nullptr, lrGlobal.data(), lrLocal.data(), 0, nullptr, &evLr));
  CL_CHECK(clFinish(queue_));

  auto eventMs = [](cl_event ev) {
    cl_ulong t0 = 0, t1 = 0;
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
    clReleaseEvent(ev);
    return static_cast<double>(t1 - t0) * 1e-6;
  };

  const double wtaLrMs = eventMs(evLr);

  // Zero-copy map/read final 1.86 MB dispL buffer
  cl_int err = CL_SUCCESS;
  dispLOut.resize(numPixels_);
  if (specs_.unifiedMemory == CL_TRUE) {
    auto* pDisp = static_cast<float*>(clEnqueueMapBuffer(queue_, bufDispL_, CL_TRUE, CL_MAP_READ, 0, numPixels_ * sizeof(float), 0, nullptr, nullptr, &err));
    CL_CHECK(err);
    std::memcpy(dispLOut.data(), pDisp, numPixels_ * sizeof(float));
    CL_CHECK(clEnqueueUnmapMemObject(queue_, bufDispL_, pDisp, 0, nullptr, nullptr));
  } else {
    CL_CHECK(clEnqueueReadBuffer(queue_, bufDispL_, CL_TRUE, 0, numPixels_ * sizeof(float), dispLOut.data(), 0, nullptr, nullptr));
  }

  // Host speckle filter (~0.4 ms in -O3 Release)
  speckleFilterHost(dispLOut, width_, height_, p.speckleWindowSize, p.speckleRange, p.invalidDisparity);
  return wtaLrMs;
}

void OpenClSgbm::compute(const std::vector<uint8_t>& rawLeft, const std::vector<uint8_t>& rawRight, const ClSgbmParams& p, std::vector<float>& dispLOut, ClSgbmTimings& timings) {
  const auto tWallStart = std::chrono::steady_clock::now();

  auto eventMs = [](cl_event ev) {
    if (!ev) return 0.0;
    cl_ulong t0 = 0, t1 = 0;
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
    clReleaseEvent(ev);
    return static_cast<double>(t1 - t0) * 1e-6;
  };

  const bool isDown2 = (p.downsampleFactor == 2);
  const int outW = isDown2 ? (width_ * 2) : width_;
  const int outH = isDown2 ? (height_ * 2) : height_;
  const size_t outPixels = static_cast<size_t>(outW) * static_cast<size_t>(outH);

  const std::array<size_t, 2> pfLocal = {specs_.pfWgW, specs_.pfWgH};
  const std::array<size_t, 2> pfGlobal = {((static_cast<size_t>(width_) + specs_.pfWgW - 1) / specs_.pfWgW) * specs_.pfWgW, ((static_cast<size_t>(height_) + specs_.pfWgH - 1) / specs_.pfWgH) * specs_.pfWgH};

  cl_event evDownL = nullptr, evDownR = nullptr, evUp = nullptr;

  // 1. Upload & Optional 2x GPU Downsample
  if (isDown2) {
    CL_CHECK(clEnqueueWriteBuffer(queue_, bufFullRawL_, CL_FALSE, 0, outPixels * sizeof(uint8_t), rawLeft.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(queue_, bufFullRawR_, CL_FALSE, 0, outPixels * sizeof(uint8_t), rawRight.data(), 0, nullptr, nullptr));

    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 0, sizeof(cl_mem), &bufFullRawL_));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 1, sizeof(cl_mem), &bufRawL_));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 2, sizeof(int), &outW));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 3, sizeof(int), &outH));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 4, sizeof(int), &width_));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 5, sizeof(int), &height_));
    CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelDownsample2x_, 2, nullptr, pfGlobal.data(), pfLocal.data(), 0, nullptr, &evDownL));

    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 0, sizeof(cl_mem), &bufFullRawR_));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 1, sizeof(cl_mem), &bufRawR_));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 2, sizeof(int), &outW));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 3, sizeof(int), &outH));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 4, sizeof(int), &width_));
    CL_CHECK(clSetKernelArg(kernelDownsample2x_, 5, sizeof(int), &height_));
    CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelDownsample2x_, 2, nullptr, pfGlobal.data(), pfLocal.data(), 0, nullptr, &evDownR));
  } else {
    CL_CHECK(clEnqueueWriteBuffer(queue_, bufRawL_, CL_FALSE, 0, numPixels_ * sizeof(uint8_t), rawLeft.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(queue_, bufRawR_, CL_FALSE, 0, numPixels_ * sizeof(uint8_t), rawRight.data(), 0, nullptr, nullptr));
  }

  // 2. Stage 1: Tiled Sobel-X Prefilter + Birchfield-Tomasi Bounds (Left & Right)
  cl_event evPfL = nullptr, evPfR = nullptr;
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 0, sizeof(cl_mem), &bufRawL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 1, sizeof(cl_mem), &bufSobelL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 2, sizeof(cl_mem), &bufSobelBoundsL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 3, sizeof(cl_mem), &bufRawBoundsL_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 4, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 5, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 6, sizeof(int), &p.preFilterCap));
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelPrefilter_, 2, nullptr, pfGlobal.data(), pfLocal.data(), 0, nullptr, &evPfL));

  CL_CHECK(clSetKernelArg(kernelPrefilter_, 0, sizeof(cl_mem), &bufRawR_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 1, sizeof(cl_mem), &bufSobelR_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 2, sizeof(cl_mem), &bufSobelBoundsR_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 3, sizeof(cl_mem), &bufRawBoundsR_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 4, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 5, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelPrefilter_, 6, sizeof(int), &p.preFilterCap));
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelPrefilter_, 2, nullptr, pfGlobal.data(), pfLocal.data(), 0, nullptr, &evPfR));

  // 3. Stage 2: Fused Dual-BT Pixel Cost + BxB Box Filter
  const int effMinDisp = isDown2 ? (p.minDisparity / 2) : p.minDisparity;
  const int effBlock = isDown2 ? std::max(3, p.blockSize - 2) : p.blockSize;

  const std::array<size_t, 3> stage2Local = {specs_.costWgW, specs_.costWgH, 1};
  const std::array<size_t, 3> stage2Global = {((static_cast<size_t>(width_) + specs_.costWgH - 1) / specs_.costWgH) * specs_.costWgW, static_cast<size_t>(height_) * specs_.costWgH, 1};

  cl_event evCost = nullptr;
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 0, sizeof(cl_mem), &bufRawL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 1, sizeof(cl_mem), &bufRawR_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 2, sizeof(cl_mem), &bufSobelL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 3, sizeof(cl_mem), &bufSobelR_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 4, sizeof(cl_mem), &bufSobelBoundsL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 5, sizeof(cl_mem), &bufSobelBoundsR_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 6, sizeof(cl_mem), &bufRawBoundsL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 7, sizeof(cl_mem), &bufRawBoundsR_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 8, sizeof(cl_mem), &bufCostL_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 9, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 10, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 11, sizeof(int), &effMinDisp));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 12, sizeof(int), &numDisparities_));
  CL_CHECK(clSetKernelArg(kernelBtBoxFused_, 13, sizeof(int), &effBlock));
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelBtBoxFused_, 3, nullptr, stage2Global.data(), stage2Local.data(), 0, nullptr, &evCost));

  // 4. Stage 3: Bidirectional 256-Thread SGM Aggregation (3, 4, 5, or 8 paths)
  struct Axis {
    int dx;
    int dy;
    size_t numScanlines;
    int doBackward;
  };

  std::vector<Axis> axes;
  axes.reserve(4);
  if (p.sgmPaths == 3) {
    axes.push_back({1, 0, static_cast<size_t>(height_), 1});
    axes.push_back({0, 1, static_cast<size_t>(width_), 0});
  } else if (p.sgmPaths == 4) {
    axes.push_back({1, 0, static_cast<size_t>(height_), 1});
    axes.push_back({0, 1, static_cast<size_t>(width_), 1});
  } else {
    const int doBwd = (p.sgmPaths >= 8) ? 1 : 0;
    axes.push_back({1, 0, static_cast<size_t>(height_), 1});
    axes.push_back({0, 1, static_cast<size_t>(width_), doBwd});
    axes.push_back({1, 1, static_cast<size_t>(width_ + height_ - 1), doBwd});
    axes.push_back({-1, 1, static_cast<size_t>(width_ + height_ - 1), doBwd});
  }

  const int effP1 = isDown2 ? std::max(1, (p.P1 * effBlock * effBlock) / (p.blockSize * p.blockSize)) : p.P1;
  const int effP2 = isDown2 ? std::max(1, (p.P2 * effBlock * effBlock) / (p.blockSize * p.blockSize)) : p.P2;

  CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 0, sizeof(cl_mem), &bufCostL_));
  CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 1, sizeof(cl_mem), &bufAggL_));
  CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 2, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 3, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 4, sizeof(int), &numDisparities_));
  CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 5, sizeof(int), &effP1));
  CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 6, sizeof(int), &effP2));

  std::vector<cl_event> evAxes(axes.size(), nullptr);
  const std::array<size_t, 2> aggLocal = {specs_.sgmWgSize, specs_.costWgH};

  for (size_t i = 0; i < axes.size(); ++i) {
    const int isFirst = (i == 0) ? 1 : 0;
    CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 7, sizeof(int), &axes[i].dx));
    CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 8, sizeof(int), &axes[i].dy));
    CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 9, sizeof(int), &isFirst));
    CL_CHECK(clSetKernelArg(kernelAggBidiAxis_, 10, sizeof(int), &axes[i].doBackward));

    const std::array<size_t, 2> aggGlobal = {((axes[i].numScanlines + specs_.costWgH - 1) / specs_.costWgH) * specs_.sgmWgSize, specs_.costWgH};

    CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelAggBidiAxis_, 2, nullptr, aggGlobal.data(), aggLocal.data(), 0, nullptr, &evAxes[i]));
  }

  // 5. Stage 4: Compute Clear -> Fused Left WTA + Right Scatter -> LR Consistency Check
  const cl_uint fillSentinel = 0xFFFFFFFFu;
  const cl_uint pixCount = static_cast<cl_uint>(numPixels_);
  CL_CHECK(clSetKernelArg(kernelClearUint_, 0, sizeof(cl_mem), &bufRightMinPacked_));
  CL_CHECK(clSetKernelArg(kernelClearUint_, 1, sizeof(cl_uint), &fillSentinel));
  CL_CHECK(clSetKernelArg(kernelClearUint_, 2, sizeof(cl_uint), &pixCount));
  const size_t clearLocal = 256;
  const size_t clearGlobal = ((numPixels_ + 255) / 256) * 256;
  cl_event evClear = nullptr, evWta = nullptr, evLr = nullptr;
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelClearUint_, 1, nullptr, &clearGlobal, &clearLocal, 0, nullptr, &evClear));

  const std::array<size_t, 2> wtaLocal = {specs_.sgmWgSize, specs_.costWgH};
  const std::array<size_t, 2> wtaGlobal = {((static_cast<size_t>(width_) + specs_.costWgH - 1) / specs_.costWgH) * specs_.sgmWgSize, static_cast<size_t>(height_) * specs_.costWgH};

  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 0, sizeof(cl_mem), &bufAggL_));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 1, sizeof(cl_mem), &bufCostL_));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 2, sizeof(cl_mem), &bufDispL_));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 3, sizeof(cl_mem), &bufRightMinPacked_));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 4, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 5, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 6, sizeof(int), &effMinDisp));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 7, sizeof(int), &numDisparities_));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 8, sizeof(int), &p.uniquenessRatio));
  CL_CHECK(clSetKernelArg(kernelWtaScatter_, 9, sizeof(float), &p.invalidDisparity));
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelWtaScatter_, 2, nullptr, wtaGlobal.data(), wtaLocal.data(), 0, nullptr, &evWta));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 0, sizeof(cl_mem), &bufRightMinPacked_));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 1, sizeof(cl_mem), &bufDispL_));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 2, sizeof(int), &width_));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 3, sizeof(int), &height_));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 4, sizeof(int), &effMinDisp));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 5, sizeof(int), &p.disp12MaxDiff));
  CL_CHECK(clSetKernelArg(kernelLrCheck_, 6, sizeof(float), &p.invalidDisparity));
  CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelLrCheck_, 2, nullptr, pfGlobal.data(), pfLocal.data(), 0, nullptr, &evLr));
  // 6. Optional 2x Edge-Aware Upsample & Blocking Readback
  dispLOut.resize(outPixels);
  if (isDown2) {
    const std::array<size_t, 2> upGlobal = {((static_cast<size_t>(outW) + specs_.pfWgW - 1) / specs_.pfWgW) * specs_.pfWgW, ((static_cast<size_t>(outH) + specs_.pfWgH - 1) / specs_.pfWgH) * specs_.pfWgH};
    CL_CHECK(clSetKernelArg(kernelUpsample2x_, 0, sizeof(cl_mem), &bufDispL_));
    CL_CHECK(clSetKernelArg(kernelUpsample2x_, 1, sizeof(cl_mem), &bufFullDispL_));
    CL_CHECK(clSetKernelArg(kernelUpsample2x_, 2, sizeof(int), &outW));
    CL_CHECK(clSetKernelArg(kernelUpsample2x_, 3, sizeof(int), &outH));
    CL_CHECK(clSetKernelArg(kernelUpsample2x_, 4, sizeof(int), &width_));
    CL_CHECK(clSetKernelArg(kernelUpsample2x_, 5, sizeof(int), &height_));
    CL_CHECK(clSetKernelArg(kernelUpsample2x_, 6, sizeof(float), &p.invalidDisparity));
    CL_CHECK(clEnqueueNDRangeKernel(queue_, kernelUpsample2x_, 2, nullptr, upGlobal.data(), pfLocal.data(), 0, nullptr, &evUp));
    CL_CHECK(clEnqueueReadBuffer(queue_, bufFullDispL_, CL_TRUE, 0, outPixels * sizeof(float), dispLOut.data(), 0, nullptr, nullptr));
  } else {
    CL_CHECK(clEnqueueReadBuffer(queue_, bufDispL_, CL_TRUE, 0, numPixels_ * sizeof(float), dispLOut.data(), 0, nullptr, nullptr));
  }
  // Record accurate per-stage GPU profiling timestamps
  timings.prefilterMs = eventMs(evDownL) + eventMs(evDownR) + eventMs(evPfL) + eventMs(evPfR);
  timings.costVolumeMs = eventMs(evCost);
  timings.aggregationMs = 0.0;
  for (auto& ev : evAxes) timings.aggregationMs += eventMs(ev);
  timings.wtaLrMs = eventMs(evClear) + eventMs(evWta) + eventMs(evLr) + eventMs(evUp);
  timings.totalGpuKernelMs = timings.prefilterMs + timings.costVolumeMs + timings.aggregationMs + timings.wtaLrMs;
  // 7. Host speckle filter
  const auto tSp0 = std::chrono::steady_clock::now();
  speckleFilterHost(dispLOut, outW, outH, p.speckleWindowSize, p.speckleRange, p.invalidDisparity);
  const auto tSp1 = std::chrono::steady_clock::now();
  timings.speckleMs = std::chrono::duration<double, std::milli>(tSp1 - tSp0).count();
  timings.endToEndMs = std::chrono::duration<double, std::milli>(tSp1 - tWallStart).count();
}

void OpenClSgbm::initContextAndQueue() {
  cl_int err = CL_SUCCESS;

  context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);

  CL_CHECK(err);

#if CL_TARGET_OPENCL_VERSION >= 200

  const cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};

  queue_ = clCreateCommandQueueWithProperties(context_, device_, props, &err);

#else

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

  queue_ = clCreateCommandQueue(context_, device_, CL_QUEUE_PROFILING_ENABLE, &err);

#pragma GCC diagnostic pop

#endif

  CL_CHECK(err);
}

void OpenClSgbm::allocateBuffers() {
  cl_int err = CL_SUCCESS;

  const size_t rawBytes = numPixels_ * sizeof(uint8_t);
  const size_t sobelBytes = numPixels_ * sizeof(int16_t);
  const size_t boundsBytes = numPixels_ * sizeof(cl_short2);
  const size_t costVolumeBytes = numPixels_ * static_cast<size_t>(numDisparities_) * sizeof(int16_t);
  const size_t aggVolumeBytes = numPixels_ * static_cast<size_t>(numDisparities_) * sizeof(uint16_t);
  const size_t dispBytes = numPixels_ * sizeof(float);
  const size_t packedBytes = numPixels_ * sizeof(uint32_t);

  // Full-res I/O staging buffers (used when downsampleFactor == 2; max 4x numPixels_)
  const size_t maxFullPixels = numPixels_ * 4;
  bufFullRawL_ = clCreateBuffer(context_, CL_MEM_READ_ONLY, maxFullPixels * sizeof(uint8_t), nullptr, &err);
  CL_CHECK(err);
  bufFullRawR_ = clCreateBuffer(context_, CL_MEM_READ_ONLY, maxFullPixels * sizeof(uint8_t), nullptr, &err);
  CL_CHECK(err);
  bufFullDispL_ = clCreateBuffer(context_, CL_MEM_WRITE_ONLY, maxFullPixels * sizeof(float), nullptr, &err);
  CL_CHECK(err);

  // Working resolution buffers (1x or 1/2x)
  bufRawL_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, rawBytes, nullptr, &err);
  CL_CHECK(err);
  bufRawR_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, rawBytes, nullptr, &err);
  CL_CHECK(err);

  bufSobelL_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, sobelBytes, nullptr, &err);
  CL_CHECK(err);
  bufSobelBoundsL_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, boundsBytes, nullptr, &err);
  CL_CHECK(err);
  bufRawBoundsL_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, boundsBytes, nullptr, &err);
  CL_CHECK(err);

  bufSobelR_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, sobelBytes, nullptr, &err);
  CL_CHECK(err);
  bufSobelBoundsR_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, boundsBytes, nullptr, &err);
  CL_CHECK(err);
  bufRawBoundsR_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, boundsBytes, nullptr, &err);
  CL_CHECK(err);

  bufCostL_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, costVolumeBytes, nullptr, &err);
  CL_CHECK(err);
  bufAggL_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, aggVolumeBytes, nullptr, &err);
  CL_CHECK(err);

  bufRightMinPacked_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, packedBytes, nullptr, &err);
  CL_CHECK(err);
  bufDispL_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, dispBytes, nullptr, &err);
  CL_CHECK(err);
}

void OpenClSgbm::speckleFilterHost(std::vector<float>& disp, int width, int height, int speckleWindowSize, int speckleRange, float invalidDisparity) {
  if (speckleWindowSize <= 0) return;

  const float maxDiff = static_cast<float>(speckleRange);
  const size_t total = static_cast<size_t>(width) * height;

  speckleVisited_.assign(total, 0);
  speckleStack_.clear();
  speckleComponent_.clear();

  const std::array<std::pair<int, int>, 4> nb = {{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const size_t idx = static_cast<size_t>(y) * width + x;
      if (speckleVisited_[idx]) continue;

      if (disp[idx] == invalidDisparity || !std::isfinite(disp[idx])) {
        speckleVisited_[idx] = 1;
        continue;
      }

      speckleStack_.clear();
      speckleComponent_.clear();
      speckleStack_.push_back({x, y});
      speckleVisited_[idx] = 1;

      while (!speckleStack_.empty()) {
        const auto [cx, cy] = speckleStack_.back();
        speckleStack_.pop_back();
        speckleComponent_.push_back({cx, cy});

        const float ref = disp[static_cast<size_t>(cy) * width + cx];

        for (const auto& [dx, dy] : nb) {
          const int nx = cx + dx;
          const int ny = cy + dy;
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

          const size_t nIdx = static_cast<size_t>(ny) * width + nx;
          if (speckleVisited_[nIdx]) continue;

          const float v = disp[nIdx];
          if (v == invalidDisparity || !std::isfinite(v)) {
            speckleVisited_[nIdx] = 1;
            continue;
          }

          if (std::abs(v - ref) <= maxDiff) {
            speckleVisited_[nIdx] = 1;
            speckleStack_.push_back({nx, ny});
          }
        }
      }

      if (static_cast<int>(speckleComponent_.size()) < speckleWindowSize) {
        for (const auto& [cx, cy] : speckleComponent_) {
          disp[static_cast<size_t>(cy) * width + cx] = invalidDisparity;
        }
      }
    }
  }
}
