import os
import glob
import cv2
import numpy as np

from vo_config import sequence_dir
from vo_utils import load_kitti_calib

from vo_config import image_0_dir, image_1_dir, sequence_dir
from vo_config import (
    GT_POSES_FILE,
)

def load_kitti_ground_truth():
    """Loads ground truth trajectories to extract true physical movement scales."""
    if not os.path.exists(GT_POSES_FILE):
        print(f"Warning: Ground truth poses not found at {GT_POSES_FILE}. Using flat scale factor.")
        return None
    with open(GT_POSES_FILE, 'r') as f:
        lines = f.readlines()
    poses = []
    for line in lines:
        pose = np.fromstring(line, sep=' ').reshape(3, 4)
        poses.append(pose)
    return poses


image_files = sorted(glob.glob(os.path.join(sequence_dir, '*.png')))
if len(image_files) == 0:
    raise FileNotFoundError(f"No images found in {sequence_dir}.")

P0, P1, baseline = load_kitti_calib()
K = np.ascontiguousarray(P0[:3, :3], dtype=np.float64)

fx, fy = K[0, 0], K[1, 1]
cx, cy = K[0, 2], K[1, 2]
print(f"Successfully loaded Stereo Config.\nBaseline: {baseline:.4f} meters\nIntrinsic Matrix K:\n{K}")


gt_poses = load_kitti_ground_truth()
img0_files = sorted(glob.glob(os.path.join(image_0_dir, '*.png')))
img1_files = sorted(glob.glob(os.path.join(image_1_dir, '*.png')))

if len(img0_files) == 0 or len(img1_files) == 0:
    raise FileNotFoundError("Could not find sequential frames inside image_0 or image_1.")

lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
detector = cv2.GFTTDetector_create(maxCorners=1500, qualityLevel=0.01, minDistance=10)

R_global = np.eye(3, dtype=np.float64)
t_global = np.zeros((3, 1), dtype=np.float64)
map_canvas = np.zeros((600, 600, 3), dtype=np.uint8)

prev_l = cv2.imread(img0_files[0], cv2.IMREAD_GRAYSCALE)
prev_r = cv2.imread(img1_files[0], cv2.IMREAD_GRAYSCALE)
h, w = prev_l.shape

kp_prev_l = detector.detect(prev_l, None)
pts_prev_l = np.array([kp.pt for kp in kp_prev_l], dtype=np.float32).reshape(-1, 1, 2)

print("\nProcessing Stereo Pipelines. Press 'q' to stop.")

# =========================================================================
# 3. MAIN LOOP
# =========================================================================
for frame_idx in range(1, len(img0_files)):
    curr_l = cv2.imread(img0_files[frame_idx], cv2.IMREAD_GRAYSCALE)
    curr_r = cv2.imread(img1_files[frame_idx], cv2.IMREAD_GRAYSCALE)
    if curr_l is None or curr_r is None: continue

    # 1. Feature Replenishment target check
    if len(pts_prev_l) < 800:
        new_kp = detector.detect(prev_l, None)
        if new_kp:
            pts_prev_l = np.array([kp.pt for kp in new_kp], dtype=np.float32).reshape(-1, 1, 2)

    pts_prev_r, status_stereo, _ = cv2.calcOpticalFlowPyrLK(prev_l, prev_r, pts_prev_l, None, **lk_params)
    
    pts_curr_l, status_motion, _ = cv2.calcOpticalFlowPyrLK(prev_l, curr_l, pts_prev_l, None, **lk_params)

    valid_mask = ((status_stereo == 1) & (status_motion == 1)).reshape(-1)
    
    good_prev_l = pts_prev_l[valid_mask].reshape(-1, 2)
    good_prev_r = pts_prev_r[valid_mask].reshape(-1, 2)
    good_curr_l = pts_curr_l[valid_mask].reshape(-1, 2)

    if len(good_prev_l) > 15:
        points_3d = []
        valid_indices = []
        
        for i in range(len(good_prev_l)):
            disparity = good_prev_l[i, 0] - good_prev_r[i, 0]
            if disparity > 0.5: 
                Z = (fx * baseline) / disparity
                X = (good_prev_l[i, 0] - cx) * Z / fx
                Y = (good_prev_l[i, 1] - cy) * Z / fy
                points_3d.append([X, Y, Z])
                valid_indices.append(i)

        points_3d = np.array(points_3d, dtype=np.float32)
        curr_2d_tracked = good_curr_l[valid_indices]

        if len(points_3d) > 6:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                points_3d, curr_2d_tracked, K, distCoeffs=None, 
                iterationsCount=100, reprojectionError=2.0, flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success and inliers is not None:
                R_matrix, _ = cv2.Rodrigues(rvec)
                
                R_delta = R_matrix.T
                t_delta = -R_matrix.T.dot(tvec)

                t_global = t_global + R_global.dot(t_delta)
                R_global = R_global.dot(R_delta)

    side_by_side = np.hstack((curr_l, curr_r))
    display_frame = cv2.cvtColor(side_by_side, cv2.COLOR_GRAY2BGR)
    
    for pt in good_curr_l:
        cv2.circle(display_frame, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1)

    cv2.putText(display_frame, "LEFT CAMERA (image_0)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(display_frame, "RIGHT CAMERA (image_1)", (w + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    from vo_utils import show_scaled
    show_scaled("KITTI Stereo Tracking Stream", display_frame)

    t_flat = t_global.ravel()
    x_coord = float(t_flat[0])
    z_coord = float(t_flat[2])

    draw_x = int(-x_coord * 0.5) + 300
    draw_y = int(z_coord * 0.5) + 100
    
    cv2.circle(map_canvas, (draw_x, draw_y), 2, (0, 165, 255), -1) # Orange path
    info_canvas = map_canvas.copy()
    
    cv2.putText(info_canvas, f"Stereo Global X: {x_coord:.2f}m", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(info_canvas, f"Stereo Global Z: {z_coord:.2f}m", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    from vo_utils import show_scaled
    show_scaled("Stereo Trajectory Map", info_canvas)

    prev_l = curr_l.copy()
    prev_r = curr_r.copy()
    pts_prev_l = good_curr_l.reshape(-1, 1, 2)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
