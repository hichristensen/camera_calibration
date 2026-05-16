# USB Camera Calibration Tool
A fully automated chessboard-based camera calibration application built with
OpenCV and tkinter.

## Install
```bash
pip install opencv-python numpy pillow
python camera_calibration.py
```

## Quick-start workflow
1. **Print** a chessboard pattern (9×6 inner corners, 25 mm squares recommended).
   Free patterns: https://calib.io/pages/camera-calibration-pattern-generator
2. **Run** the script and pick your USB camera from the dropdown.
3. Click **▶ Auto capture** and slowly move the board around — vary:
   - distance (near / mid / far)
   - tilt (left / right / up / down)
   - corner position (all four quadrants of the frame)
4. Collect **20–40 frames** (progress bar fills up).
5. Click **⚙ Run calibration**.
6. Check the RMS reprojection error:
   - < 0.5 px → Excellent
   - 0.5–1.0  → Good
   - 1.0–2.0  → Acceptable
   - > 2.0    → Recapture recommended
7. Toggle **👁 Undistort preview** to see the corrected feed live.
8. **💾 Save** the result as `.npz` + `.json` for use in other projects.

## Board settings (edit the constants at the top of the script)
| Setting       | Default | Meaning                                      |
|---------------|---------|----------------------------------------------|
| `BOARD_W`     | 9       | Inner corners, horizontal (columns − 1)      |
| `BOARD_H`     | 6       | Inner corners, vertical (rows − 1)           |
| `SQUARE_MM`   | 25.0    | Physical square size in millimetres          |
| `MIN_FRAMES`  | 20      | Minimum frames before calibration is allowed |
| `MAX_FRAMES`  | 40      | Auto-stop auto-capture at this count         |

## Using the saved calibration in your own code
```python
import numpy as np, cv2

data = np.load("calibration.npz")
K    = data["camera_matrix"]   # 3×3 intrinsic matrix
dist = data["dist_coeffs"]     # (1,5) k1 k2 p1 p2 k3

# Undistort any frame
frame = cv2.imread("frame.jpg")
h, w  = frame.shape[:2]
new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
undistorted = cv2.undistort(frame, K, dist, None, new_K)
```
