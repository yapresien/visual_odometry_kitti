# python_source/vo_utils.py
import os
import cv2
import numpy as np
from vo_config import calib_file

_MAX_WIN_W: int | None = None

def load_kitti_calib(
    calib_file_path: str= calib_file,
    return_projections: bool = True,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, np.ndarray, float]:
    """Unified KITTI calibration loader for both Odometry (P0/P1) and Raw (P_rect_00/P_rect_01).

    Args:
        calib_file_path: Path to calib.txt.
        return_projections: If False (default), returns (K_3x3, baseline_m).
                            If True, returns (P0_3x4, P1_3x4, baseline_m).
    """
    if not os.path.isfile(calib_file_path):
        raise FileNotFoundError(f"Calibration file not found at: {calib_file_path}")

    mats: dict[str, np.ndarray] = {}
    with open(calib_file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, val_str = line.split(":", 1)
            key = key.strip()
            try:
                vals = [float(x) for x in val_str.strip().split()]
                if len(vals) == 12:
                    mats[key] = np.array(vals, dtype=np.float64).reshape(3, 4)
            except ValueError:
                continue

    P0 = mats.get("P0") if "P0" in mats else mats.get("P_rect_00")
    P1 = mats.get("P1") if "P1" in mats else mats.get("P_rect_01")

    if P0 is None or P1 is None:
        raise ValueError(f"Could not find 3x4 P0/P_rect_00 and P1/P_rect_01 in {calib_file_path}")

    K = np.ascontiguousarray(P0[:3, :3], dtype=np.float64)
    baseline = abs(float(P1[0, 3]) - float(P0[0, 3])) / float(P0[0, 0])

    if return_projections:
        return P0, P1, baseline
    return K, baseline


# Backward-compatible alias for stereo scripts (06-09)
load_kitti_stereo_calib = load_kitti_calib

def load_poses(path):
    return np.loadtxt(path).reshape(-1, 3, 4)

def umeyama_align(est, gt):
    """Align est → gt via Umeyama (rigid + uniform scale).
       Reference: Umeyama 1991, eq. 32-34.
       Returns points in the GT frame."""
    mu_e, mu_g = est.mean(0), gt.mean(0)
    e, g = est - mu_e, gt - mu_g

    # Sigma_xy in Umeyama notation: (1/N) * sum (y - mu_y)(x - mu_x)^T
    # Here x = est, y = gt, so this is g.T @ e / N
    W = g.T @ e / len(est)

    U, S, Vt = np.linalg.svd(W)

    # S_fix = diag(1, 1, ..., 1, sgn) with sgn = +1 if det(U)det(V) > 0, else -1
    sgn = 1.0 if np.linalg.det(U) * np.linalg.det(Vt) > 0 else -1.0
    S_fix = np.ones(3)
    S_fix[-1] = sgn
    R = U @ np.diag(S_fix) @ Vt

    # Scale: trace(D @ S_fix) / sigma_x^2
    scale = (S * S_fix).sum() / (e ** 2).sum() * len(est)

    t = mu_g - scale * R @ mu_e
    return (scale * R @ est.T).T + t

def ate(est_xyz, gt_xyz):
    err = np.linalg.norm(umeyama_align(est_xyz, gt_xyz) - gt_xyz, axis=1)
    return err.mean(), np.sqrt((err**2).mean()), err.max()

def rpe(est_poses, gt_poses, delta_m=100):
    gt_xyz = gt_poses[:, :, 3]
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1))])
    t_err, r_err = [], []
    for i in range(len(gt_poses) - 1):
        j = np.searchsorted(cum, cum[i] + delta_m)
        if j >= len(gt_poses): break
        def dT(P):
            return np.linalg.inv(np.vstack([P[i], [0,0,0,1]])) @ np.vstack([P[j], [0,0,0,1]])
        dE = np.linalg.inv(dT(gt_poses)) @ dT(est_poses)
        t_err.append(np.linalg.norm(dE[:3, 3]))
        ca = (np.trace(dE[:3, :3]) - 1) / 2
        r_err.append(np.degrees(np.arccos(np.clip(ca, -1, 1))))
    return np.mean(t_err), np.mean(r_err)


import cv2

_MAX_DISPLAY_W: int | None = None


def _get_max_display_width(ratio: float = 0.85, fallback: int = 1600) -> int:
    global _MAX_DISPLAY_W
    if _MAX_DISPLAY_W is None:
        try:
            import tkinter as tk
            root = tk.Tk()
            root.withdraw()
            _MAX_DISPLAY_W = int(root.winfo_screenwidth() * ratio)
            root.destroy()
        except Exception:
            _MAX_DISPLAY_W = fallback
    return _MAX_DISPLAY_W


def show_scaled(win_name: str, frame, max_width: int | None = None) -> None:
    """Scale wide side-by-side stereo frames proportionally to fit within screen width."""
    target_w = max_width or _get_max_display_width()
    h, w = frame.shape[:2]
    if w > target_w:
        scale = target_w / float(w)
        preview = cv2.resize(frame, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        preview = frame
    cv2.imshow(win_name, preview)

def show_quarter(win_name: str, frame, linear_scale: float = 0.5) -> None:
    """Scale preview window down (0.5 = 1/4 pixel area -> 1241x188, 0.25 = 1/4 width -> 620x94)."""
    preview = cv2.resize(frame, (0, 0), fx=linear_scale, fy=linear_scale, interpolation=cv2.INTER_AREA)
    cv2.imshow(win_name, preview)
