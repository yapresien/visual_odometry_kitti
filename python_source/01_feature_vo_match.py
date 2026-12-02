import cv2
import numpy as np
import os

import os
import cv2
from vo_config import sequence_dir

# 1. Initialize the ORB Detector
min_features_needed = 1000
detector = cv2.ORB_create(nfeatures=3000)
bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# Load consecutive grayscale driving frames from KITTI sequence (validated by vo_config)
img1 = cv2.imread(os.path.join(sequence_dir, '000000.png'), cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread(os.path.join(sequence_dir, '000001.png'), cv2.IMREAD_GRAYSCALE)

# 2. Detect and Compute Features
kp1, des1 = detector.detectAndCompute(img1, None)
kp2, des2 = detector.detectAndCompute(img2, None)

# 3. Robust Feature Matching
matches = bf_matcher.match(des1, des2)
# Sort them in the order of their distance (best matches first)
matches = sorted(matches, key=lambda x: x.distance)

# 4. Outlier Rejection Framework (Crucial step before Essential Matrix / PnP calculation)
# Retain only reliable top-tier matches to minimize trajectory drift
good_matches = matches[:500] 

# Draw the detected, matched features across the road frames
matched_img = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

from vo_utils import show_quarter
show_quarter("KITTI Feature Tracks X", matched_img)

cv2.waitKey(0)
