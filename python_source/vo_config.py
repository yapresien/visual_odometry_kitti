# python_source/vo_config.py
"""Single source of truth. Every value here was debugged — see README.md."""

import argparse
import glob
import os
from pathlib import Path
import cv2

NUM_DISP        = 128              # CUDA StereoSGM: 128 max (192 crashes)
P1_SGBM         = 200
P2_SGBM         = 400              # ← CRITICAL: 800 rejects mid-field (160m ATE)
UNIQUENESS      = 3                # ← CRITICAL: 10 rejects mid-field
BLOCK_SIZE      = 5
LK_WIN          = (21, 21)
LK_LEVELS       = 4                # ← 3 under-tracks 30-70px road flow
LK_ITERS        = 40
LK_EPS          = 0.01
Z_MIN           = 3.0              # ← 0.5 includes planar road trap
Z_MAX           = 200.0
RANSAC_ITERS    = 300
RANSAC_REPROJ   = 3.5              # ← 2.0 too tight for SGBM noise
RANSAC_CONF     = 0.99
RANSAC_FLAGS    = cv2.SOLVEPNP_SQPNP          # ← ITERATIVE + planar → 62° rot flips
MERGE_THRESHOLD = 15.0
POOL_MIN_POINTS = 100
USE_Y_CLAMP     = False            # ← True worsens RPE 2.3% → 5.3%

DEFAULT_KITTI_ROOT = "/dataset_kitti"
DEFAULT_SEQUENCE   = "00"


def resolve_kitti_paths(
    cli_basedir: str | None = None,
    cli_sequence: str | None = None,
    require_stereo: bool = False,
) -> tuple[str, str, str, str, str, str]:
    """Resolve and validate KITTI paths from CLI args -> Env Vars -> Defaults.

    Returns:
        (kitti_root, sequence, seq_dir, image_0_dir, calib_file, gt_poses_file)
    """
    # 1. Resolve dataset root (CLI --basedir > KITTI_DATASET_DIR > KITTI_SEQ_DIR > default)
    seq_from_env = None
    if cli_basedir:
        p = Path(cli_basedir).expanduser().resolve()
        if p.parent.name == "sequences":
            kitti_root = p.parent.parent
            seq_from_env = p.name
        else:
            kitti_root = p
    elif os.environ.get("KITTI_DATASET_DIR"):
        kitti_root = Path(os.environ["KITTI_DATASET_DIR"]).expanduser().resolve()
    elif os.environ.get("KITTI_SEQ_DIR"):
        p = Path(os.environ["KITTI_SEQ_DIR"]).expanduser().resolve()
        if p.parent.name == "sequences":
            kitti_root = p.parent.parent
            seq_from_env = p.name
        else:
            kitti_root = p
    else:
        kitti_root = Path(DEFAULT_KITTI_ROOT).expanduser().resolve()

    # 2. Resolve sequence ID (CLI --sequence > KITTI_SEQUENCE > derived > '00')
    seq = (
        cli_sequence
        or os.environ.get("KITTI_SEQUENCE")
        or seq_from_env
        or DEFAULT_SEQUENCE
    )

    seq_path = kitti_root / "sequences" / seq
    img0_dir = seq_path / "image_0"
    img1_dir = seq_path / "image_1"
    calib_file = seq_path / "calib.txt"
    gt_poses_file = kitti_root / "poses" / f"{seq}.txt"

    # 3. Validate dataset and image_0 images
    if not kitti_root.is_dir():
        raise FileNotFoundError(
            f"KITTI dataset root not found: {kitti_root}\n"
            "Set KITTI_DATASET_DIR=/path/to/dataset_kitti or pass --basedir /path/to/dataset_kitti"
        )
    if not img0_dir.is_dir() or len(glob.glob(str(img0_dir / "*.png"))) == 0:
        raise FileNotFoundError(
            f"Invalid or empty KITTI image_0 directory: {img0_dir}"
        )
    if require_stereo:
        if not img1_dir.is_dir() or len(glob.glob(str(img1_dir / "*.png"))) == 0:
            raise FileNotFoundError(
                f"Invalid or empty KITTI image_1 directory: {img1_dir}"
            )
        if not calib_file.is_file():
            raise FileNotFoundError(f"Missing KITTI calibration file: {calib_file}")

    return (
        str(kitti_root),
        seq,
        str(seq_path),
        str(img0_dir),
        str(img1_dir),
        str(calib_file),
        str(gt_poses_file),
    )


def _parse_cli() -> tuple[str | None, str | None]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--basedir", type=str, default=None)
    parser.add_argument("--sequence", type=str, default=None)
    args, _ = parser.parse_known_args()
    return args.basedir, args.sequence


_cli_base, _cli_seq = _parse_cli()
KITTI_ROOT, SEQUENCE, BASEDIR, IMAGE_0_DIR, IMAGE_1_DIR, CALIB_FILE, GT_POSES_FILE = resolve_kitti_paths(
    _cli_base, _cli_seq
)

# Lowercase aliases for scripts using (basedir, sequence, seq_dir, sequence_dir)
basedir = KITTI_ROOT
sequence = SEQUENCE
seq_dir = BASEDIR
sequence_dir = IMAGE_0_DIR
image_0_dir = IMAGE_0_DIR
image_1_dir = IMAGE_1_DIR
calib_file = CALIB_FILE
