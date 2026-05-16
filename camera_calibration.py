"""
Automated USB Camera Calibration Tool
======================================
Uses a chessboard pattern to compute the camera matrix, distortion
coefficients, and reprojection error, then lets you preview the
corrected (undistorted) live feed.

Dependencies:
    pip install opencv-python numpy pillow

Usage:
    python camera_calibration.py

Chessboard:
    Print or display the pattern and set BOARD_W / BOARD_H below to
    match your board's *inner corner* count (cols-1 × rows-1).
"""

import cv2
import numpy as np
import json
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")
log = logging.getLogger(__name__)

# ── Calibration settings ──────────────────────────────────────────────────────
BOARD_W: int = 9          # inner corners, horizontal
BOARD_H: int = 6          # inner corners, vertical
SQUARE_MM: float = 22.5   # physical square size in millimetres
MIN_FRAMES: int = 20      # frames needed before calibration is allowed
MAX_FRAMES: int = 40      # auto-stop capture at this count
CAPTURE_INTERVAL_S: float = 0.8   # minimum seconds between auto-captures
PREVIEW_W: int = 640
PREVIEW_H: int = 480

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class CalibrationResult:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    rms_error: float
    image_size: tuple[int, int]
    rvecs: list = field(default_factory=list)
    tvecs: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "rms_error": self.rms_error,
            "image_size": list(self.image_size),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationResult":
        return cls(
            camera_matrix=np.array(d["camera_matrix"]),
            dist_coeffs=np.array(d["dist_coeffs"]),
            rms_error=d["rms_error"],
            image_size=tuple(d["image_size"]),
        )

    def save(self, path: Path) -> None:
        np.savez(
            str(path.with_suffix(".npz")),
            camera_matrix=self.camera_matrix,
            dist_coeffs=self.dist_coeffs,
            rms_error=self.rms_error,
            image_size=np.array(self.image_size),
        )
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        log.info("Calibration saved → %s", path.stem)

    @classmethod
    def load(cls, path: Path) -> "CalibrationResult":
        data = np.load(str(path.with_suffix(".npz")))
        return cls(
            camera_matrix=data["camera_matrix"],
            dist_coeffs=data["dist_coeffs"],
            rms_error=float(data["rms_error"]),
            image_size=tuple(data["image_size"].tolist()),
        )


# ── Camera detection ──────────────────────────────────────────────────────────

def _preferred_backends() -> list[int]:
    """Return capture backends to try, most likely first for the current OS."""
    import sys
    if sys.platform == "win32":
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    if sys.platform == "darwin":
        return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    # Linux / other
    return [cv2.CAP_V4L2, cv2.CAP_GSTREAMER, cv2.CAP_ANY]


def detect_cameras(max_index: int = 10) -> list[tuple[int, int]]:
    """
    Probe indices 0-max_index with multiple backends.
    Returns a list of (index, backend) pairs for cameras that deliver frames.
    """
    found: list[tuple[int, int]] = []
    backends = _preferred_backends()

    for i in range(max_index):
        for backend in backends:
            try:
                cap = cv2.VideoCapture(i, backend)
            except Exception:
                continue
            if not cap.isOpened():
                cap.release()
                continue
            # Warmup: some cameras need several frames before the first real one
            ret = False
            for _ in range(5):
                ret, _ = cap.read()
                if ret:
                    break
            cap.release()
            if ret:
                found.append((i, backend))
                break   # don't try other backends for the same index
    return found


# ── Calibration logic ─────────────────────────────────────────────────────────

class Calibrator:
    """Collects corner detections and runs cv2.calibrateCamera."""

    def __init__(self, board_w: int = BOARD_W, board_h: int = BOARD_H,
                 square_mm: float = SQUARE_MM):
        self.board_size = (board_w, board_h)
        self.square_mm = square_mm
        self.obj_points: list[np.ndarray] = []
        self.img_points: list[np.ndarray] = []

        # 3D world coords for one board (z=0 plane)
        self._obj_template = np.zeros((board_w * board_h, 3), np.float32)
        self._obj_template[:, :2] = (
            np.mgrid[0:board_w, 0:board_h].T.reshape(-1, 2) * square_mm
        )

    @property
    def frame_count(self) -> int:
        return len(self.obj_points)

    def reset(self):
        self.obj_points.clear()
        self.img_points.clear()

    def find_corners(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """Return refined corners if the chessboard is detected, else None."""
        ok, corners = cv2.findChessboardCorners(gray, self.board_size, None)
        if not ok:
            return None
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
        return refined

    def add_frame(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """Detect corners, add to pool, return corners (or None on failure)."""
        corners = self.find_corners(gray)
        if corners is not None:
            self.obj_points.append(self._obj_template.copy())
            self.img_points.append(corners)
        return corners

    def calibrate(self, image_size: tuple[int, int]) -> CalibrationResult:
        if self.frame_count < MIN_FRAMES:
            raise ValueError(f"Need at least {MIN_FRAMES} frames (have {self.frame_count}).")
        rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            self.obj_points, self.img_points, image_size, None, None
        )
        return CalibrationResult(
            camera_matrix=mtx,
            dist_coeffs=dist,
            rms_error=rms,
            image_size=image_size,
            rvecs=list(rvecs),
            tvecs=list(tvecs),
        )


# ── GUI Application ───────────────────────────────────────────────────────────

class CalibrationApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("USB Camera Calibration")
        self.resizable(False, False)
        self.configure(bg="#1a1a2e")

        self.cap: Optional[cv2.VideoCapture] = None
        self.calibrator = Calibrator()
        self.result: Optional[CalibrationResult] = None
        self._running = False
        self._auto_capture = False
        self._last_capture_time = 0.0
        self._undistort_mode = False
        self._current_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()

        self._build_ui()
        self._scan_cameras()
        self._poll_frame()

    # ── UI construction ────────────────────────────────────────────────────

    def _build_ui(self):
        PAD = dict(padx=8, pady=4)
        STYLE = {
            "bg": "#1a1a2e",
            "fg": "#e0e0f0",
            "font": ("Courier New", 10),
        }

        # ── left: video + status bar ──────────────────────────────────────
        left = tk.Frame(self, bg="#0f0f23")
        left.grid(row=0, column=0, sticky="nsew")

        self.canvas = tk.Canvas(left, width=PREVIEW_W, height=PREVIEW_H,
                                 bg="#000010", highlightthickness=0)
        self.canvas.pack()

        self._status_text = tk.StringVar(value="Ready — select a camera to begin.")
        status_bar = tk.Label(left, textvariable=self._status_text,
                              bg="#0a0a1a", fg="#7fbbff",
                              font=("Courier New", 9), anchor="w", padx=8)
        status_bar.pack(fill="x")

        # ── right: controls ───────────────────────────────────────────────
        right = tk.Frame(self, bg="#1a1a2e", width=280)
        right.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        right.grid_propagate(False)

        def section(title: str) -> tk.Frame:
            tk.Label(right, text=title, bg="#1a1a2e", fg="#9090cc",
                     font=("Courier New", 9, "bold")).pack(anchor="w", **PAD)
            f = tk.Frame(right, bg="#111128", bd=0, relief="flat",
                         highlightbackground="#303060", highlightthickness=1)
            f.pack(fill="x", padx=8, pady=(0, 8))
            return f

        # ── Camera section ────────────────────────────────────────────────
        cam_frame = section("CAMERA")
        tk.Label(cam_frame, text="Device", **STYLE).grid(row=0, column=0, sticky="w", **PAD)
        self.cam_var = tk.StringVar()
        self.cam_combo = ttk.Combobox(cam_frame, textvariable=self.cam_var,
                                       state="readonly", width=12)
        self.cam_combo.grid(row=0, column=1, **PAD)
        self.cam_combo.bind("<<ComboboxSelected>>", self._on_camera_selected)

        self.btn_scan = tk.Button(cam_frame, text="⟳ Scan", command=self._scan_cameras,
                                   bg="#2a2a50", fg="#c0c0ff", relief="flat",
                                   activebackground="#3a3a70")
        self.btn_scan.grid(row=0, column=2, **PAD)

        # Resolution
        tk.Label(cam_frame, text="Resolution", **STYLE).grid(row=1, column=0, sticky="w", **PAD)
        self.res_var = tk.StringVar(value="640×480")
        res_combo = ttk.Combobox(cam_frame, textvariable=self.res_var, state="readonly", width=12,
                                  values=["320×240", "640×480", "1280×720", "1920×1080"])
        res_combo.grid(row=1, column=1, columnspan=2, **PAD)

        # ── Board section ─────────────────────────────────────────────────
        board_frame = section("CHESSBOARD")
        for i, (label, var_name, default) in enumerate([
            ("Cols (W)",  "_bw_var", str(BOARD_W)),
            ("Rows (H)",  "_bh_var", str(BOARD_H)),
            ("Square mm", "_sq_var", str(int(SQUARE_MM))),
        ]):
            v = tk.StringVar(value=default)
            setattr(self, var_name, v)
            tk.Label(board_frame, text=label, **STYLE).grid(row=i, column=0, sticky="w", **PAD)
            tk.Entry(board_frame, textvariable=v, width=6,
                     bg="#0a0a1a", fg="#e0e0f0", insertbackground="white",
                     relief="flat", font=("Courier New", 10)).grid(row=i, column=1, **PAD)

        # ── Capture section ───────────────────────────────────────────────
        cap_frame = section("CAPTURE")
        self.frame_label = tk.Label(cap_frame,
            text=f"Frames: 0 / {MAX_FRAMES}  (need {MIN_FRAMES})",
            **STYLE)
        self.frame_label.pack(anchor="w", **PAD)

        self.progress = ttk.Progressbar(cap_frame, maximum=MAX_FRAMES, length=240)
        self.progress.pack(padx=8, pady=4)

        btn_row = tk.Frame(cap_frame, bg="#111128")
        btn_row.pack(fill="x")

        self.btn_auto = tk.Button(btn_row, text="▶ Auto capture",
                                   command=self._toggle_auto, width=14,
                                   bg="#1a3a1a", fg="#80ff80", relief="flat",
                                   activebackground="#2a5a2a")
        self.btn_auto.pack(side="left", padx=6, pady=6)

        self.btn_snap = tk.Button(btn_row, text="📷 Snap",
                                   command=self._manual_snap, width=8,
                                   bg="#2a2a50", fg="#c0c0ff", relief="flat",
                                   activebackground="#3a3a70")
        self.btn_snap.pack(side="left", padx=(0, 6), pady=6)

        self.btn_reset = tk.Button(cap_frame, text="✕ Reset frames",
                                    command=self._reset_frames, width=16,
                                    bg="#3a1a1a", fg="#ff9090", relief="flat",
                                    activebackground="#5a2a2a")
        self.btn_reset.pack(anchor="w", padx=6, pady=(0, 6))

        # ── Calibrate section ─────────────────────────────────────────────
        cal_frame = section("CALIBRATE")

        self.btn_calibrate = tk.Button(cal_frame, text="⚙  Run calibration",
                                        command=self._run_calibration, width=20,
                                        bg="#1a2a3a", fg="#80c0ff", relief="flat",
                                        activebackground="#2a3a5a", state="disabled")
        self.btn_calibrate.pack(**PAD)

        self.rms_label = tk.Label(cal_frame, text="RMS error: —", **STYLE)
        self.rms_label.pack(anchor="w", **PAD)
        self.fx_label  = tk.Label(cal_frame, text="fx / fy:   —", **STYLE)
        self.fx_label.pack(anchor="w", **PAD)
        self.cx_label  = tk.Label(cal_frame, text="cx / cy:   —", **STYLE)
        self.cx_label.pack(anchor="w", **PAD)
        self.dist_label = tk.Label(cal_frame, text="k1 / k2:   —", **STYLE)
        self.dist_label.pack(anchor="w", **PAD)

        # ── Preview / Save section ────────────────────────────────────────
        save_frame = section("OUTPUT")

        self.btn_undistort = tk.Button(save_frame, text="👁  Undistort preview: OFF",
                                        command=self._toggle_undistort, width=22,
                                        bg="#2a2a50", fg="#c0c0ff", relief="flat",
                                        activebackground="#3a3a70", state="disabled")
        self.btn_undistort.pack(**PAD)

        btn_row2 = tk.Frame(save_frame, bg="#111128")
        btn_row2.pack(fill="x")

        self.btn_save = tk.Button(btn_row2, text="💾 Save", command=self._save,
                                   width=10, bg="#1a2a1a", fg="#80ff80", relief="flat",
                                   activebackground="#2a4a2a", state="disabled")
        self.btn_save.pack(side="left", padx=6, pady=6)

        self.btn_load = tk.Button(btn_row2, text="📂 Load", command=self._load,
                                   width=10, bg="#2a2a50", fg="#c0c0ff", relief="flat",
                                   activebackground="#3a3a70")
        self.btn_load.pack(side="left", padx=(0, 6), pady=6)

        # ── Style ttk widgets ─────────────────────────────────────────────
        s = ttk.Style()
        s.theme_use("default")
        s.configure("TCombobox", fieldbackground="#0a0a1a", background="#0a0a1a",
                    foreground="#e0e0f0", selectbackground="#2a2a50",
                    selectforeground="#e0e0f0")
        s.configure("TProgressbar", troughcolor="#0a0a1a",
                    background="#4040c0", thickness=8)

    # ── Camera management ──────────────────────────────────────────────────

    def _scan_cameras(self):
        self._set_status("Scanning for cameras… (may take a few seconds)")
        self.update()
        pairs = detect_cameras()
        if not pairs:
            self._set_status("No cameras found. Check USB connection and try again.")
            messagebox.showwarning(
                "No cameras detected",
                "No USB cameras could be opened.\n\n"
                "• Make sure the camera is plugged in\n"
                "• On Linux, ensure your user is in the \'video\' group:\n"
                "  sudo usermod -aG video $USER  (then re-login)\n"
                "• Close any other app that may be using the camera",
            )
            return
        _bnames = {
            getattr(cv2, "CAP_DSHOW",        -1): "DSHOW",
            getattr(cv2, "CAP_MSMF",         -2): "MSMF",
            getattr(cv2, "CAP_V4L2",         -3): "V4L2",
            getattr(cv2, "CAP_AVFOUNDATION", -4): "AVF",
            getattr(cv2, "CAP_GSTREAMER",    -5): "GST",
            0: "ANY",
        }
        options = [
            f"Camera {idx}  [{_bnames.get(be, str(be))}]"
            for idx, be in pairs
        ]
        self.cam_combo["values"] = options
        self._camera_pairs = pairs
        self.cam_combo.set(options[0])
        self._set_status(f"Found {len(pairs)} camera(s). Opening first…")
        self._open_camera(*pairs[0])

    def _on_camera_selected(self, _event=None):
        idx, be = self._camera_pairs[self.cam_combo.current()]
        self._open_camera(idx, be)

    def _open_camera(self, index: int, backend: int = 0):
        if self.cap:
            self._running = False
            time.sleep(0.15)
            self.cap.release()
            self.cap = None
        w_str, h_str = self.res_var.get().split("×")
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  int(w_str))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h_str))
        if not self.cap.isOpened():
            messagebox.showerror("Error",
                f"Cannot open camera {index} (backend {backend}).\n"
                "Try a different backend or re-scan.")
            return
        # Warmup: discard first few frames that some cameras return blank
        for _ in range(5):
            self.cap.read()
        self._running = True
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._set_status(
            f"Camera {index} opened — actual resolution {actual_w}×{actual_h}."
        )

    # ── Frame loop ─────────────────────────────────────────────────────────

    def _poll_frame(self):
        """Runs in the main thread every ~33 ms via after()."""
        if self._running and self.cap:
            ret, frame = self.cap.read()
            if ret:
                with self._lock:
                    self._current_frame = frame.copy()
                display = self._process_frame(frame)
                self._show_frame(display)

                if self._auto_capture:
                    now = time.time()
                    if now - self._last_capture_time >= CAPTURE_INTERVAL_S:
                        self._try_capture(frame)

        self.after(33, self._poll_frame)

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Draw corners or undistortion overlay on a copy of the frame."""
        out = frame.copy()

        if self._undistort_mode and self.result:
            out = self._apply_undistort(out)
            cv2.putText(out, "UNDISTORTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 100), 2)
            return out

        # Live corner detection overlay
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        board = (self._bw_var.get() if hasattr(self, "_bw_var") else str(BOARD_W),
                 self._bh_var.get() if hasattr(self, "_bh_var") else str(BOARD_H))
        try:
            bw, bh = int(board[0]), int(board[1])
        except ValueError:
            bw, bh = BOARD_W, BOARD_H

        ok, corners = cv2.findChessboardCorners(gray, (bw, bh), None)
        if ok:
            cv2.drawChessboardCorners(out, (bw, bh), corners, ok)
            cv2.putText(out, "BOARD DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 120), 2)
        else:
            cv2.putText(out, "Searching…", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 80, 220), 2)

        cv2.putText(out, f"Frames: {self.calibrator.frame_count}/{MAX_FRAMES}",
                    (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 255), 1)
        return out

    def _show_frame(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        # Letterbox to canvas size
        scale = min(PREVIEW_W / w, PREVIEW_H / h)
        nw, nh = int(w * scale), int(h * scale)
        rgb = cv2.resize(rgb, (nw, nh))
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.create_image(PREVIEW_W // 2, PREVIEW_H // 2, image=img, anchor="center")
        self.canvas.image = img  # prevent GC

    def _apply_undistort(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        new_mtx, roi = cv2.getOptimalNewCameraMatrix(
            self.result.camera_matrix, self.result.dist_coeffs, (w, h), 1, (w, h)
        )
        dst = cv2.undistort(frame, self.result.camera_matrix,
                            self.result.dist_coeffs, None, new_mtx)
        x, y, rw, rh = roi
        if rw > 0 and rh > 0:
            dst = dst[y:y+rh, x:x+rw]
        return dst

    # ── Capture controls ───────────────────────────────────────────────────

    def _toggle_auto(self):
        self._auto_capture = not self._auto_capture
        if self._auto_capture:
            self.btn_auto.config(text="⏸ Pause auto", bg="#3a5a3a")
            self._set_status("Auto-capturing — vary board pose and distance.")
        else:
            self.btn_auto.config(text="▶ Auto capture", bg="#1a3a1a")
            self._set_status("Auto capture paused.")

    def _manual_snap(self):
        with self._lock:
            frame = self._current_frame
        if frame is None:
            return
        self._try_capture(frame, manual=True)

    def _try_capture(self, frame: np.ndarray, manual: bool = False):
        if self.calibrator.frame_count >= MAX_FRAMES:
            self._auto_capture = False
            return

        try:
            bw = int(self._bw_var.get())
            bh = int(self._bh_var.get())
        except ValueError:
            bw, bh = BOARD_W, BOARD_H

        # Temporarily override board size
        self.calibrator.board_size = (bw, bh)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = self.calibrator.add_frame(gray)

        if corners is not None:
            self._last_capture_time = time.time()
            n = self.calibrator.frame_count
            self._update_progress(n)
            self._set_status(f"✔ Captured frame {n}/{MAX_FRAMES}")
            if n >= MAX_FRAMES:
                self._auto_capture = False
                self.btn_auto.config(text="▶ Auto capture", bg="#1a3a1a")
                self._set_status(f"Captured {n} frames — ready to calibrate!")
            if n >= MIN_FRAMES:
                self.btn_calibrate.config(state="normal")
        elif manual:
            self._set_status("⚠ Board not detected in this frame.")

    def _reset_frames(self):
        self.calibrator.reset()
        self._update_progress(0)
        self.btn_calibrate.config(state="disabled")
        self._set_status("Frames reset.")

    def _update_progress(self, n: int):
        self.progress["value"] = n
        self.frame_label.config(
            text=f"Frames: {n} / {MAX_FRAMES}  (need {MIN_FRAMES})"
        )

    # ── Calibration ────────────────────────────────────────────────────────

    def _run_calibration(self):
        with self._lock:
            frame = self._current_frame
        if frame is None:
            messagebox.showerror("Error", "No frame available.")
            return

        h, w = frame.shape[:2]
        self._set_status("Running calibration…")
        self.update()

        try:
            sq = float(self._sq_var.get())
        except ValueError:
            sq = SQUARE_MM
        self.calibrator.square_mm = sq

        try:
            self.result = self.calibrator.calibrate((w, h))
        except Exception as exc:
            messagebox.showerror("Calibration failed", str(exc))
            self._set_status(f"Calibration failed: {exc}")
            return

        r = self.result
        self.rms_label.config(text=f"RMS error: {r.rms_error:.4f} px")
        fx = r.camera_matrix[0, 0]
        fy = r.camera_matrix[1, 1]
        cx = r.camera_matrix[0, 2]
        cy = r.camera_matrix[1, 2]
        self.fx_label.config(text=f"fx / fy:   {fx:.1f} / {fy:.1f}")
        self.cx_label.config(text=f"cx / cy:   {cx:.1f} / {cy:.1f}")
        k1 = r.dist_coeffs.flat[0]
        k2 = r.dist_coeffs.flat[1]
        self.dist_label.config(text=f"k1 / k2:   {k1:.5f} / {k2:.5f}")

        self.btn_undistort.config(state="normal")
        self.btn_save.config(state="normal")

        quality = "Excellent" if r.rms_error < 0.5 else \
                  "Good" if r.rms_error < 1.0 else \
                  "Acceptable" if r.rms_error < 2.0 else "Poor — recapture recommended"
        self._set_status(
            f"Calibration complete! RMS={r.rms_error:.4f} px  ({quality})"
        )

        self._print_report()

    def _print_report(self):
        r = self.result
        print("\n" + "═" * 52)
        print("  CAMERA CALIBRATION REPORT")
        print("═" * 52)
        print(f"  RMS reprojection error : {r.rms_error:.6f} px")
        print(f"  Image size             : {r.image_size[0]} × {r.image_size[1]}")
        print(f"\n  Camera matrix (K):")
        for row in r.camera_matrix:
            print("    " + "  ".join(f"{v:10.3f}" for v in row))
        print(f"\n  Distortion coefficients:")
        print("    " + "  ".join(f"{v:.6f}" for v in r.dist_coeffs.flat))
        print("═" * 52 + "\n")

    # ── Undistort toggle ───────────────────────────────────────────────────

    def _toggle_undistort(self):
        self._undistort_mode = not self._undistort_mode
        state = "ON " if self._undistort_mode else "OFF"
        self.btn_undistort.config(
            text=f"👁  Undistort preview: {state}",
            bg="#1a3a1a" if self._undistort_mode else "#2a2a50",
        )

    # ── Save / Load ────────────────────────────────────────────────────────

    def _save(self):
        if not self.result:
            return
        path = filedialog.asksaveasfilename(
            title="Save calibration",
            defaultextension=".npz",
            filetypes=[("NumPy archive", "*.npz"), ("JSON", "*.json")],
        )
        if path:
            self.result.save(Path(path))
            self._set_status(f"Saved → {Path(path).name}")

    def _load(self):
        path = filedialog.askopenfilename(
            title="Load calibration",
            filetypes=[("NumPy archive", "*.npz"), ("All files", "*.*")],
        )
        if path:
            try:
                self.result = CalibrationResult.load(Path(path))
            except Exception as exc:
                messagebox.showerror("Load failed", str(exc))
                return
            r = self.result
            self.rms_label.config(text=f"RMS error: {r.rms_error:.4f} px")
            fx, fy = r.camera_matrix[0, 0], r.camera_matrix[1, 1]
            cx, cy = r.camera_matrix[0, 2], r.camera_matrix[1, 2]
            self.fx_label.config(text=f"fx / fy:   {fx:.1f} / {fy:.1f}")
            self.cx_label.config(text=f"cx / cy:   {cx:.1f} / {cy:.1f}")
            k1, k2 = r.dist_coeffs.flat[0], r.dist_coeffs.flat[1]
            self.dist_label.config(text=f"k1 / k2:   {k1:.5f} / {k2:.5f}")
            self.btn_undistort.config(state="normal")
            self.btn_save.config(state="normal")
            self._set_status(f"Loaded calibration from {Path(path).name}")
            self._print_report()

    # ── Helpers ────────────────────────────────────────────────────────────

    def _set_status(self, msg: str):
        self._status_text.set(msg)
        log.info(msg)

    def destroy(self):
        self._running = False
        self._auto_capture = False
        if self.cap:
            self.cap.release()
        super().destroy()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = CalibrationApp()
    app.mainloop()
