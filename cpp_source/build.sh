#!/usr/bin/env bash
set -euo pipefail

# 1. Configure & Build Release
rm -rf build-pkg && mkdir build-pkg && cd build-pkg
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr \
      -DSGBM_ENABLE_HIP=ON \
      -DOPENCL_KITTI_DEMO_RUN=ON \
      -DOPENCL_SGBM_BUILD_TESTS=OFF ..
cmake --build . -j"$(nproc)"

# 2. Generate .tar.gz and .deb packages via CPack
cpack -G "TGZ;DEB"

# 3. Install into an AppDir staging tree
rm -rf AppDir
DESTDIR="$(pwd)/AppDir" cmake --install .

# 4. Create Desktop Entry & Icon required by linuxdeploy
mkdir -p AppDir/usr/share/applications AppDir/usr/share/icons/hicolor/256x256/apps
cat > AppDir/usr/share/applications/opencl_sgbm_kitti.desktop << 'EOF'
[Desktop Entry]
Type=Application
Name=OpenCL & HIP SGBM KITTI VO
Exec=opencl_sgbm_kitti
Icon=opencl_sgbm_kitti
Categories=Science;Graphics;
Terminal=true
EOF

# Generate a simple 256x256 PNG icon using Python (or copy your own PNG icon)
python3 -c "
import numpy as np, cv2
img = np.zeros((256, 256, 3), dtype=np.uint8)
img[:] = (30, 35, 45)
cv2.putText(img, 'SGBM', (38, 145), cv2.FONT_HERSHEY_SIMPLEX, 2.1, (0, 255, 160), 6)
cv2.imwrite('AppDir/usr/share/icons/hicolor/256x256/apps/opencl_sgbm_kitti.png', img)
"

# 5. Download linuxdeploy (if not already cached) and bundle into AppImage
if [ ! -x ./linuxdeploy-x86_64.AppImage ]; then
  wget -q https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage
  chmod +x ./linuxdeploy-x86_64.AppImage
fi

# Exclude host GPU driver libraries so target systems use their own OpenCL/ROCm runtime
./linuxdeploy-x86_64.AppImage \
  --appdir AppDir \
  --desktop-file AppDir/usr/share/applications/opencl_sgbm_kitti.desktop \
  --icon-file AppDir/usr/share/icons/hicolor/256x256/apps/opencl_sgbm_kitti.png \
  --executable AppDir/usr/bin/opencl_sgbm_kitti \
  --executable AppDir/usr/bin/opencl_sgbm_profile \
  --exclude-library "libOpenCL.so*" \
  --exclude-library "libamdhip64.so*" \
  --exclude-library "libhsa-runtime64.so*" \
  --output appimage

ls -lh *.AppImage *.deb *.tar.gz
