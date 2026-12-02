#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaoptflow.hpp>
#include <opencv2/cudastereo.hpp>
#include <opencv2/opencv.hpp>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

// SGBM, LK, PnP & Pool Parameters
const int NUM_DISP = 128;
const int P1_SGBM = 10;
const int P2_SGBM = 120;
const int UNIQUENESS = 10;
const int BLOCK_SIZE = 5;
const cv::Size LK_WIN = cv::Size(21, 21);
const int LK_LEVELS = 3;
const int LK_ITERS = 30;
const double LK_EPS = 0.01;
const float Z_MIN = 0.5f;
const float Z_MAX = 50.0f;
const int RANSAC_ITERS = 200;
const float RANSAC_REPROJ = 1.5f;
const double RANSAC_CONF = 0.99;
const int RANSAC_FLAGS = cv::SOLVEPNP_ITERATIVE;
const float MERGE_THRESHOLD = 8.0f;
const int POOL_MIN_POINTS = 100;

// GPU vs CPU & Runtime Flags
const bool USE_GPU_DETECTOR = true;
const bool USE_GPU_SGBM = true;
const bool USE_GPU_LK = true;
const bool ANY_GPU = USE_GPU_DETECTOR || USE_GPU_SGBM || USE_GPU_LK;
const int MAX_FRAMES = -1;  // -1 = None (process all frames)
const bool SHOW_TIMING = true;
const bool SHOW_DISP = false;
const bool SHOW_POOL = false;
const bool USE_Y_CLAMP = false;
const int RENDER_EVERY_N = 1;
const int FRAME_BUFFER = 16;

// ===========================================================================
// UTILITY & CALIBRATION LOADERS
// ===========================================================================
void show_quarter(const std::string& win_name, const cv::Mat& img) {
  cv::Mat small;
  cv::resize(img, small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
  cv::imshow(win_name, small);
}

struct StereoCalib {
  cv::Mat K;       // 3x3 float
  float baseline;  // meters
};

StereoCalib load_kitti_stereo_calib(const std::string& calib_path) {
  std::ifstream file(calib_path);
  if (!file.is_open()) {
    throw std::runtime_error("Calibration file not found at: " + calib_path);
  }

  cv::Mat P0, P1;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string key;
    iss >> key;

    if (key == "P0:" || key == "P1:") {
      cv::Mat P(3, 4, CV_32F);
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
          iss >> P.at<float>(r, c);
        }
      }
      if (key == "P0:")
        P0 = P;
      else
        P1 = P;
    }
  }

  if (P0.empty() || P1.empty()) {
    throw std::runtime_error("Could not find projection matrices P0 and P1 in calib file.");
  }

  StereoCalib calib;
  calib.K = P0(cv::Rect(0, 0, 3, 3)).clone();
  float focal_length = P0.at<float>(0, 0);
  calib.baseline = std::abs(P1.at<float>(0, 3) - P0.at<float>(0, 3)) / focal_length;
  return calib;
}

std::vector<cv::Mat> load_gt_poses(const std::string& poses_path) {
  std::ifstream file(poses_path);
  std::vector<cv::Mat> poses;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    cv::Mat pose(3, 4, CV_32F);
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 4; ++c) {
        iss >> pose.at<float>(r, c);
      }
    }
    poses.push_back(pose);
  }
  return poses;
}

std::vector<std::string> get_sorted_images(const std::string& dir_path) {
  std::vector<std::string> files;
  for (const auto& entry : fs::directory_iterator(dir_path)) {
    if (entry.path().extension() == ".png") {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

// ===========================================================================
// THREAD-SAFE BOUNDED QUEUE & ASYNC LOADER
// ===========================================================================
struct StereoFrame {
  cv::Mat left;
  cv::Mat right;
};

class FrameQueue {
 private:
  std::queue<StereoFrame> q_;
  std::mutex mtx_;
  std::condition_variable cv_not_full_;
  std::condition_variable cv_not_empty_;
  size_t max_size_;
  std::atomic<bool>& stop_ev_;

 public:
  FrameQueue(size_t max_size, std::atomic<bool>& stop_ev) : max_size_(max_size), stop_ev_(stop_ev) {}

  void push(StereoFrame frame) {
    std::unique_lock<std::mutex> lock(mtx_);
    cv_not_full_.wait(lock, [this]() { return q_.size() < max_size_ || stop_ev_.load(); });
    if (stop_ev_.load()) return;
    q_.push(std::move(frame));
    cv_not_empty_.notify_one();
  }

  bool pop_for(StereoFrame& out_frame, int timeout_ms) {
    std::unique_lock<std::mutex> lock(mtx_);
    bool ready = cv_not_empty_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this]() { return !q_.empty() || stop_ev_.load(); });
    if (!ready || q_.empty()) return false;
    out_frame = std::move(q_.front());
    q_.pop();
    cv_not_full_.notify_one();
    return true;
  }
};

void frame_loader(const std::vector<std::string>& left_paths, const std::vector<std::string>& right_paths, FrameQueue& out_q, std::atomic<bool>& stop_ev) {
  for (size_t i = 1; i < left_paths.size(); ++i) {
    if (stop_ev.load()) return;
    cv::Mat l_img = cv::imread(left_paths[i], cv::IMREAD_GRAYSCALE);
    cv::Mat r_img = cv::imread(right_paths[i], cv::IMREAD_GRAYSCALE);
    out_q.push({l_img, r_img});
  }
}

// ===========================================================================
// UNIFIED STAGE HELPERS (GPU / CPU)
// ===========================================================================
struct VOEngines {
  cv::Ptr<cv::cuda::CornersDetector> gpu_detector;
  cv::Ptr<cv::cuda::StereoSGM> gpu_sgbm;
  cv::Ptr<cv::StereoSGBM> cpu_sgbm;
  cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow> gpu_lk;
  cv::TermCriteria lk_criteria;
};

std::vector<cv::Point2f> detect_features(const cv::Mat& gray_cpu, const cv::cuda::GpuMat& gpu_gray, VOEngines& engines) {
  std::vector<cv::Point2f> pts;
  if (USE_GPU_DETECTOR && !gpu_gray.empty()) {
    cv::cuda::GpuMat gpu_corners;
    engines.gpu_detector->detect(gpu_gray, gpu_corners);
    if (!gpu_corners.empty()) {
      cv::Mat corners_cpu;
      gpu_corners.download(corners_cpu);
      pts.assign((cv::Point2f*)corners_cpu.datastart, (cv::Point2f*)corners_cpu.dataend);
    }
  } else {
    cv::goodFeaturesToTrack(gray_cpu, pts, 1500, 0.01, 10.0);
  }
  return pts;
}

cv::Mat compute_stereo(const cv::Mat& prev_l_cpu, const cv::Mat& prev_r_cpu, const cv::cuda::GpuMat& gpu_prev_l, const cv::cuda::GpuMat& gpu_prev_r, VOEngines& engines) {
  cv::Mat disp_16s, disp_32f;
  if (USE_GPU_SGBM) {
    cv::cuda::GpuMat gpu_disp;
    engines.gpu_sgbm->compute(gpu_prev_l, gpu_prev_r, gpu_disp);
    gpu_disp.download(disp_16s);
  } else {
    engines.cpu_sgbm->compute(prev_l_cpu, prev_r_cpu, disp_16s);
  }
  disp_16s.convertTo(disp_32f, CV_32F, 1.0 / 16.0);
  return disp_32f;
}

void track_lk(const cv::Mat& prev_l_cpu, const cv::Mat& curr_l_cpu, const std::vector<cv::Point2f>& prev_pts, const cv::cuda::GpuMat& gpu_prev_l, const cv::cuda::GpuMat& gpu_curr_l, std::vector<cv::Point2f>& next_pts, std::vector<uchar>& status, VOEngines& engines) {
  if (prev_pts.empty()) return;

  if (USE_GPU_LK) {
    cv::Mat prev_mat(1, static_cast<int>(prev_pts.size()), CV_32FC2, (void*)prev_pts.data());
    cv::cuda::GpuMat gp, gn, gs;
    gp.upload(prev_mat);

    engines.gpu_lk->calc(gpu_prev_l, gpu_curr_l, gp, gn, gs);

    cv::Mat next_mat, status_mat;
    gn.download(next_mat);
    gs.download(status_mat);

    next_pts.assign((cv::Point2f*)next_mat.datastart, (cv::Point2f*)next_mat.dataend);
    status.assign(status_mat.datastart, status_mat.dataend);
  } else {
    std::vector<float> err;
    cv::calcOpticalFlowPyrLK(prev_l_cpu, curr_l_cpu, prev_pts, next_pts, status, err, LK_WIN, LK_LEVELS, engines.lk_criteria);
  }
}
static std::string resolveKittiSeqDir() {
  if (const char* envSeq = std::getenv("KITTI_SEQ_DIR"); envSeq && *envSeq != '\0') {
    return envSeq;
  }
  if (const char* envRoot = std::getenv("KITTI_DATASET_DIR"); envRoot && *envRoot != '\0') {
    return std::string(envRoot) + "/sequences/00";
  }
  return "/data/kitti/sequences/00";
}

// ===========================================================================
// MAIN ENTRY POINT & TRACKING LOOP
// ===========================================================================
int main() {
  const std::string seqDir = resolveKittiSeqDir();
  auto img0_files = get_sorted_images(seqDir + "/image_0");
  auto img1_files = get_sorted_images(seqDir + "/image_1");
  if (img0_files.empty() || img1_files.empty()) {
    std::cerr << "Could not find sequential frames inside image_0 or image_1.\n";
    return -1;
  }
  const std::string CALIB_FILE = seqDir + "/calib.txt";
  StereoCalib calib = load_kitti_stereo_calib(CALIB_FILE);
  float fx = calib.K.at<float>(0, 0), fy = calib.K.at<float>(1, 1);
  float cx = calib.K.at<float>(0, 2), cy = calib.K.at<float>(1, 2);
  std::cout << "Successfully loaded Stereo Config.\nBaseline: " << std::fixed << std::setprecision(4) << calib.baseline << " meters\nBaseline: " << std::fixed << std::setprecision(4) << " meters\nIntrinsic Matrix K:\n" << calib.K << "\n";

  // Deduce "<kitti_root>/poses/<seq>.txt" from seqDir
  namespace fs = std::filesystem;
  fs::path sp = fs::path(seqDir).lexically_normal();
  if (sp.filename().empty()) {
    sp = sp.parent_path();
  }
  const fs::path gtPath = sp.parent_path().parent_path() / "poses" / (sp.filename().string() + ".txt");

  auto gt_poses = load_gt_poses(gtPath);
  std::cout << "[GT] loaded " << gt_poses.size() << " poses\n";

  std::cout << "[INIT] baseline=" << calib.baseline << "m  "
            << "det=" << (USE_GPU_DETECTOR ? "GPU" : "CPU") << "  "
            << "sgbm=" << (USE_GPU_SGBM ? "GPU" : "CPU") << "  "
            << "lk=" << (USE_GPU_LK ? "GPU" : "CPU") << "\n";

  cv::namedWindow("KITTI Stereo Tracking", cv::WINDOW_AUTOSIZE);
  cv::namedWindow("Stereo Trajectory Map", cv::WINDOW_AUTOSIZE);

  // Engine Initialization
  VOEngines engines;
  if (USE_GPU_DETECTOR) {
    engines.gpu_detector = cv::cuda::createGoodFeaturesToTrackDetector(CV_8UC1, 1500, 0.01, 10.0);
  }
  if (USE_GPU_SGBM) {
    engines.gpu_sgbm = cv::cuda::createStereoSGM(0, NUM_DISP, P1_SGBM, P2_SGBM, UNIQUENESS);
  } else {
    engines.cpu_sgbm = cv::StereoSGBM::create(0, NUM_DISP, BLOCK_SIZE, P1_SGBM, P2_SGBM, 1, UNIQUENESS, 100, 32, cv::StereoSGBM::MODE_SGBM_3WAY);
  }
  if (USE_GPU_LK) {
    engines.gpu_lk = cv::cuda::SparsePyrLKOpticalFlow::create(LK_WIN, LK_LEVELS, LK_ITERS, false);
  } else {
    engines.lk_criteria = cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, LK_ITERS, LK_EPS);
  }

  // Bootstrap Frame 0
  cv::Mat prev_l_cpu = cv::imread(img0_files[0], cv::IMREAD_GRAYSCALE);
  cv::Mat prev_r_cpu = cv::imread(img1_files[0], cv::IMREAD_GRAYSCALE);
  int h = prev_l_cpu.rows;
  int w = prev_l_cpu.cols;

  cv::cuda::GpuMat gpu_prev_l, gpu_prev_r;
  if (ANY_GPU) {
    gpu_prev_l.upload(prev_l_cpu);
    gpu_prev_r.upload(prev_r_cpu);
  }

  std::vector<cv::Point2f> pts_prev = detect_features(prev_l_cpu, gpu_prev_l, engines);

  // Start Async Frame Loader
  std::atomic<bool> stop_ev{false};
  FrameQueue frame_q(FRAME_BUFFER, stop_ev);
  std::thread loader_thread(frame_loader, std::cref(img0_files), std::cref(img1_files), std::ref(frame_q), std::ref(stop_ev));
  std::cout << "[LOADER] background prefetch started, buffer=" << FRAME_BUFFER << " frames\n";

  // Pose & Canvas State
  cv::Mat R_global = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat t_global = cv::Mat::zeros(3, 1, CV_64F);

  std::vector<cv::Mat> traj_log;
  cv::Mat init_pose;
  cv::hconcat(R_global, t_global, init_pose);
  traj_log.push_back(init_pose.reshape(1, 1));

  cv::Mat map_canvas = cv::Mat::zeros(600, 600, CV_8UC3);

  std::map<std::string, std::vector<double>> stage_times = {{"read", {}}, {"upload", {}}, {"detect", {}}, {"stereo", {}}, {"lk", {}}, {"pnp", {}}, {"merge", {}}, {"render", {}}};
  std::vector<double> total_times;

  auto now_sec = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };

  // Main Playback Loop
  for (size_t frame_idx = 1; frame_idx < img0_files.size(); ++frame_idx) {
    double t_frame = now_sec();

    // 1. Read Frame
    double t = now_sec();
    StereoFrame curr_frame;
    if (!frame_q.pop_for(curr_frame, 5000)) {
      std::cout << "[WARN] frame " << frame_idx << ": loader timeout, falling back to sync read\n";
      curr_frame.left = cv::imread(img0_files[frame_idx], cv::IMREAD_GRAYSCALE);
      curr_frame.right = cv::imread(img1_files[frame_idx], cv::IMREAD_GRAYSCALE);
    }
    stage_times["read"].push_back(now_sec() - t);

    cv::Mat curr_l_cpu = curr_frame.left;
    cv::Mat curr_r_cpu = curr_frame.right;
    if (curr_l_cpu.empty() || curr_r_cpu.empty()) continue;

    // 2. Upload to GPU
    t = now_sec();
    cv::cuda::GpuMat gpu_curr_l, gpu_curr_r;
    if (ANY_GPU) {
      gpu_curr_l.upload(curr_l_cpu);
      gpu_curr_r.upload(curr_r_cpu);
    }
    stage_times["upload"].push_back(now_sec() - t);

    // 3. Detect Features if Pool Low
    t = now_sec();
    if (static_cast<int>(pts_prev.size()) < POOL_MIN_POINTS) {
      pts_prev = detect_features(prev_l_cpu, gpu_prev_l, engines);
      if (pts_prev.empty()) {
        prev_l_cpu = curr_l_cpu;
        prev_r_cpu = curr_r_cpu;
        gpu_prev_l = gpu_curr_l;
        gpu_prev_r = gpu_curr_r;
        stage_times["detect"].push_back(now_sec() - t);
        continue;
      }
    }
    stage_times["detect"].push_back(now_sec() - t);

    // 4. Stereo Disparity
    t = now_sec();
    cv::Mat disp_float = compute_stereo(prev_l_cpu, prev_r_cpu, gpu_prev_l, gpu_prev_r, engines);
    stage_times["stereo"].push_back(now_sec() - t);

    if (SHOW_DISP) {
      double sum_d = 0.0;
      int valid_cnt = 0;
      for (int r = 0; r < disp_float.rows; ++r) {
        const float* row_ptr = disp_float.ptr<float>(r);
        for (int c = 0; c < disp_float.cols; ++c) {
          if (row_ptr[c] > 0.5f && row_ptr[c] < NUM_DISP - 1) {
            sum_d += row_ptr[c];
            valid_cnt++;
          }
        }
      }
      if (valid_cnt > 0) {
        printf("[DISP] mean=%.1f valid=%.0f%%\n", sum_d / valid_cnt, 100.0 * valid_cnt / (disp_float.rows * disp_float.cols));
      }
    }

    // 5. Optical Flow (LK)
    t = now_sec();
    std::vector<cv::Point2f> next_pts;
    std::vector<uchar> st;
    track_lk(prev_l_cpu, curr_l_cpu, pts_prev, gpu_prev_l, gpu_curr_l, next_pts, st, engines);
    stage_times["lk"].push_back(now_sec() - t);

    size_t n = std::min({pts_prev.size(), next_pts.size(), st.size()});
    std::vector<cv::Point2f> good_prev, good_curr;
    good_prev.reserve(n);
    good_curr.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      if (st[i] == 1) {
        good_prev.push_back(pts_prev[i]);
        good_curr.push_back(next_pts[i]);
      }
    }

    // 6. 3D-2D PnP RANSAC
    t = now_sec();
    std::vector<uchar> inlier_mask(good_prev.size(), 0);
    std::vector<int> valid_idx;

    if (good_prev.size() > 15) {
      std::vector<cv::Point3f> P3;
      std::vector<cv::Point2f> P2;
      std::vector<int> idx;

      for (size_t i = 0; i < good_prev.size(); ++i) {
        int x = static_cast<int>(std::round(good_prev[i].x));
        int y = static_cast<int>(std::round(good_prev[i].y));
        if (x < 0 || x >= w || y < 0 || y >= h) continue;

        float d = disp_float.at<float>(y, x);
        if (d <= 0.5f || d >= NUM_DISP - 1) continue;

        float Z = (fx * calib.baseline) / d;
        if (Z <= Z_MIN || Z > Z_MAX) continue;

        P3.emplace_back((x - cx) * Z / fx, (y - cy) * Z / fy, Z);
        P2.push_back(good_curr[i]);
        idx.push_back(static_cast<int>(i));
      }

      if (P3.size() > 6) {
        cv::Mat rvec, tvec, inl;
        bool ok = cv::solvePnPRansac(P3, P2, calib.K, cv::noArray(), rvec, tvec, false, RANSAC_ITERS, RANSAC_REPROJ, RANSAC_CONF, inl, RANSAC_FLAGS);

        if (ok && !inl.empty()) {
          for (int k = 0; k < inl.rows; ++k) {
            int orig_i = idx[inl.at<int>(k, 0)];
            valid_idx.push_back(orig_i);
            inlier_mask[orig_i] = 1;
          }

          cv::Mat Rm;
          cv::Rodrigues(rvec, Rm);
          Rm.convertTo(Rm, CV_64F);
          tvec.convertTo(tvec, CV_64F);

          cv::Mat Rd = Rm.t();
          cv::Mat td = -Rd * tvec;

          t_global = t_global + R_global * td;
          R_global = R_global * Rd;

          if (USE_Y_CLAMP && std::abs(t_global.at<double>(1, 0)) > 3.0) {
            t_global.at<double>(1, 0) *= 0.98;
          }

          cv::Mat pose_row;
          cv::hconcat(R_global, t_global, pose_row);
          traj_log.push_back(pose_row.reshape(1, 1));
        }
      }
    }
    stage_times["pnp"].push_back(now_sec() - t);

    // 7. Merge Feature Pool
    t = now_sec();
    std::vector<cv::Point2f> kept;
    int inlier_sum = std::accumulate(inlier_mask.begin(), inlier_mask.end(), 0);

    if (inlier_sum > 10) {
      for (size_t i = 0; i < good_curr.size(); ++i) {
        if (inlier_mask[i]) kept.push_back(good_curr[i]);
      }
    } else if (!valid_idx.empty()) {
      for (int i : valid_idx) kept.push_back(good_curr[i]);
    } else {
      kept = good_curr;
    }
    std::vector<cv::Point2f> fresh = detect_features(curr_l_cpu, gpu_curr_l, engines);
    std::vector<cv::Point2f> merged;
    if (!kept.empty() && !fresh.empty()) {
      merged = kept;
      cv::Mat kept_mat(static_cast<int>(kept.size()), 2, CV_32F, (void*)kept.data());
      cv::Mat fresh_mat(static_cast<int>(fresh.size()), 2, CV_32F, (void*)fresh.data());
      cv::flann::Index kdtree(kept_mat, cv::flann::KDTreeIndexParams(1));
      cv::Mat indices, dists;
      kdtree.knnSearch(fresh_mat, indices, dists, 1);
      float thresh_sq = MERGE_THRESHOLD * MERGE_THRESHOLD;
      for (size_t i = 0; i < fresh.size(); ++i) {
        if (dists.at<float>(static_cast<int>(i), 0) > thresh_sq) {
          merged.push_back(fresh[i]);
        }
      }
    } else if (!kept.empty()) {
      merged = kept;
    } else if (!fresh.empty()) {
      merged = fresh;
    }
    if (static_cast<int>(merged.size()) < POOL_MIN_POINTS) {
      auto fb = detect_features(curr_l_cpu, gpu_curr_l, engines);
      if (!fb.empty()) merged = fb;
    }
    stage_times["merge"].push_back(now_sec() - t);
    pts_prev = std::move(merged);
    prev_l_cpu = curr_l_cpu;
    prev_r_cpu = curr_r_cpu;
    gpu_prev_l = gpu_curr_l;
    gpu_prev_r = gpu_curr_r;
    if (SHOW_POOL) {
      std::cout << "[POOL] kept=" << kept.size() << " merged=" << pts_prev.size() << "\n";
    }

    // 8. Render HUD & Windows
    t = now_sec();
    if (frame_idx % RENDER_EVERY_N == 0) {
      cv::Mat side, img;
      cv::hconcat(curr_l_cpu, curr_r_cpu, side);
      cv::cvtColor(side, img, cv::COLOR_GRAY2BGR);

      for (size_t idx_pt = 0; idx_pt < good_curr.size(); ++idx_pt) {
        cv::Scalar color = (idx_pt < inlier_mask.size() && inlier_mask[idx_pt]) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 140, 255);
        cv::circle(img, cv::Point(static_cast<int>(good_curr[idx_pt].x), static_cast<int>(good_curr[idx_pt].y)), 2, color, -1);
      }

      double x_coord = t_global.at<double>(0, 0);
      double y_coord = t_global.at<double>(1, 0);
      double z_coord = t_global.at<double>(2, 0);

      double stereo_ms = stage_times["stereo"].empty() ? 0.0 : stage_times["stereo"].back() * 1000.0;
      double lk_ms = stage_times["lk"].empty() ? 0.0 : stage_times["lk"].back() * 1000.0;
      double pnp_ms = stage_times["pnp"].empty() ? 0.0 : stage_times["pnp"].back() * 1000.0;
      double elapsed_ms = (now_sec() - t_frame) * 1000.0;
      double inst_fps = 1000.0 / std::max(elapsed_ms, 1e-3);

      std::string gt_err_str = "N/A";
      if (frame_idx < gt_poses.size()) {
        double gx = gt_poses[frame_idx].at<float>(0, 3);
        double gy = gt_poses[frame_idx].at<float>(1, 3);
        double gz = gt_poses[frame_idx].at<float>(2, 3);
        double gt_err = std::sqrt(std::pow(x_coord - gx, 2) + std::pow(y_coord - gy, 2) + std::pow(z_coord - gz, 2));
        char err_buf[32];
        snprintf(err_buf, sizeof(err_buf), "%.2f m", gt_err);
        gt_err_str = err_buf;
      }

      char buf[6][128];
      snprintf(buf[0], sizeof(buf[0]), "Backend : %s", ANY_GPU ? "GPU (CUDA)" : "CPU (SGBM)");
      snprintf(buf[1], sizeof(buf[1]), "Frame   : %04zu / %zu", frame_idx, img0_files.size() - 1);
      snprintf(buf[2], sizeof(buf[2]), "FPS     : %5.1f FPS (%4.1f ms)", inst_fps, elapsed_ms);
      snprintf(buf[3], sizeof(buf[3]), "Timings : Stereo %.1fms | LK %.1fms | PnP %.1fms", stereo_ms, lk_ms, pnp_ms);
      snprintf(buf[4], sizeof(buf[4]), "Inliers : %d / %zu (Pool: %zu)", inlier_sum, good_curr.size(), pts_prev.size());
      snprintf(buf[5], sizeof(buf[5]), "Pose XZ : (%+.1f m, %+.1f m) | GT Err: %s", x_coord, z_coord, gt_err_str.c_str());

      int font = cv::FONT_HERSHEY_SIMPLEX;
      double f_scale = 0.92;
      int thick = 2, line_h = 38, pad_x = 18, pad_y = 16;

      int max_tw = 0;
      for (int r = 0; r < 6; ++r) {
        int baseline_txt = 0;
        cv::Size sz = cv::getTextSize(buf[r], font, f_scale, thick, &baseline_txt);
        max_tw = std::max(max_tw, sz.width);
      }
      int box_w = max_tw + 2 * pad_x;
      int box_h = 6 * line_h + pad_y;

      int hx0 = w + 16, hy0 = 14;
      int hx1 = std::min(img.cols - 8, hx0 + box_w);
      int hy1 = std::min(img.rows - 8, hy0 + box_h);

      cv::Mat roi = img(cv::Rect(hx0, hy0, hx1 - hx0, hy1 - hy0));
      cv::addWeighted(cv::Mat::zeros(roi.size(), roi.type()), 0.65, roi, 0.35, 0.0, roi);
      cv::rectangle(img, cv::Point(hx0, hy0), cv::Point(hx1, hy1), cv::Scalar(0, 220, 120), 2);

      for (int row_i = 0; row_i < 6; ++row_i) {
        int ty = hy0 + pad_y + (row_i + 1) * line_h - 8;
        cv::Scalar t_col = (row_i == 0 || row_i == 2) ? cv::Scalar(0, 255, 160) : cv::Scalar(245, 245, 245);
        cv::putText(img, buf[row_i], cv::Point(hx0 + pad_x, ty), font, f_scale, t_col, thick, cv::LINE_AA);
      }

      show_quarter("KITTI Stereo Tracking", img);

      // Trajectory map
      cv::circle(map_canvas, cv::Point(static_cast<int>(-x_coord * 0.5) + 300, static_cast<int>(z_coord * 0.5) + 100), 2, cv::Scalar(0, 165, 255), -1);

      size_t max_gt = std::min(frame_idx + 1, gt_poses.size());
      for (size_t g = 1; g < max_gt; ++g) {
        int x0 = static_cast<int>(-gt_poses[g - 1].at<float>(0, 3) * 0.5) + 300;
        int z0 = static_cast<int>(gt_poses[g - 1].at<float>(2, 3) * 0.5) + 100;
        int x1 = static_cast<int>(-gt_poses[g].at<float>(0, 3) * 0.5) + 300;
        int z1 = static_cast<int>(gt_poses[g].at<float>(2, 3) * 0.5) + 100;
        cv::line(map_canvas, cv::Point(x0, z0), cv::Point(x1, z1), cv::Scalar(0, 0, 255), 1);
      }
      cv::imshow("Stereo Trajectory Map", map_canvas);

      if ((cv::waitKey(1) & 0xFF) == 'q') {
        std::cout << "[EXIT] 'q'\n";
        stage_times["render"].push_back(now_sec() - t);
        total_times.push_back(now_sec() - t_frame);
        break;
      }
    }
    stage_times["render"].push_back(now_sec() - t);
    total_times.push_back(now_sec() - t_frame);

    if (MAX_FRAMES > 0 && static_cast<int>(frame_idx) >= MAX_FRAMES) {
      break;
    }
  }

  // ===========================================================================
  // CLEANUP & SAVE TRAJECTORY
  // ===========================================================================
  stop_ev.store(true);
  if (loader_thread.joinable()) {
    loader_thread.join();
  }

  if (!traj_log.empty()) {
    std::ofstream out_traj("est_traj.txt");
    out_traj << std::scientific << std::setprecision(18);
    for (const auto& row : traj_log) {
      for (int c = 0; c < 12; ++c) {
        out_traj << row.at<double>(0, c) << (c < 11 ? " " : "\n");
      }
    }
    std::cout << "[SAVE] " << traj_log.size() << " rows -> est_traj.txt\n";
  }
  cv::destroyAllWindows();

  // ===========================================================================
  // PROFILING SUMMARY
  // ===========================================================================
  if (SHOW_TIMING && !total_times.empty()) {
    std::string mode = std::string("det=") + (USE_GPU_DETECTOR ? "GPU" : "CPU") + " | sgbm=" + (USE_GPU_SGBM ? "GPU" : "CPU") + " | lk=" + (USE_GPU_LK ? "GPU" : "CPU");

    std::cout << "\n========================================================================\n";
    std::cout << "PROFILE  " << mode << "  --  " << total_times.size() << " frames\n";
    std::cout << "------------------------------------------------------------------------\n";
    printf("  %-9s  %7s  %7s  %7s  %8s\n", "stage", "mean", "min", "max", "total");

    const std::vector<std::string> STAGES = {"read", "upload", "detect", "stereo", "lk", "pnp", "merge", "render"};

    auto print_stats = [](const std::string& label, const std::vector<double>& times_sec) {
      if (times_sec.empty()) return;
      double sum_ms = 0.0;
      double min_ms = times_sec[0] * 1000.0;
      double max_ms = times_sec[0] * 1000.0;
      for (double s : times_sec) {
        double ms = s * 1000.0;
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
        if (ms > max_ms) max_ms = ms;
      }
      double mean_ms = sum_ms / times_sec.size();
      printf("  %-9s  %6.2f  %6.2f  %6.2f  %6.1fs\n", label.c_str(), mean_ms, min_ms, max_ms, sum_ms / 1000.0);
    };

    for (const auto& name : STAGES) {
      print_stats(name, stage_times[name]);
    }

    std::cout << "------------------------------------------------------------------------\n";
    print_stats("TOTAL", total_times);

    double total_sum_ms = std::accumulate(total_times.begin(), total_times.end(), 0.0) * 1000.0;
    double total_mean_ms = total_sum_ms / total_times.size();
    printf("  Throughput: %.1f fps\n", 1000.0 / total_mean_ms);
    std::cout << "========================================================================\n";
  }

  return 0;
}