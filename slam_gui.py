#!/usr/bin/env python3
"""
SLAM GUI — Step 2: Window + Tabs + Camera
Camera runs via camera_worker.py (depthai imported only in thread).
"""

import sys
import os
import threading
import time
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget,
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QComboBox, QSpinBox, QLineEdit, QGroupBox,
    QDoubleSpinBox, QTextEdit
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont

import cv2


# ============================================================
# Camera bridge — connects threading.Thread to Qt signals
# ============================================================

class CameraBridge(QObject):
    """Bridges camera_worker.py (plain thread) to Qt signals."""
    frame_ready = pyqtSignal(object, object)  # rgb, depth as numpy
    intrinsics_ready = pyqtSignal(float, float, float, float)
    status_msg = pyqtSignal(str)
    error_msg = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._thread = None
        self._stop_flag = [False]
        self.fx = self.fy = self.cx = self.cy = 0.0

    def start(self):
        self._stop_flag = [False]
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        # Import camera_worker HERE — depthai only loaded in this thread
        from camera_worker import run_camera
        run_camera(
            frame_callback=lambda rgb, dep: self.frame_ready.emit(rgb, dep),
            intrinsics_callback=self._on_intrinsics,
            status_callback=lambda m: self.status_msg.emit(m),
            error_callback=lambda e: self.error_msg.emit(e),
            stop_flag=self._stop_flag,
        )

    def _on_intrinsics(self, fx, fy, cx, cy):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.intrinsics_ready.emit(fx, fy, cx, cy)

    def stop(self):
        self._stop_flag[0] = True
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()


# ============================================================
# Main Window
# ============================================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SLAM Benchmark Suite")
        self.setMinimumSize(900, 550)

        self.camera = CameraBridge()
        self.camera.frame_ready.connect(self._on_frame)
        self.camera.intrinsics_ready.connect(self._on_intrinsics)
        self.camera.status_msg.connect(self._on_cam_status)
        self.camera.error_msg.connect(self._on_cam_error)

        tabs = QTabWidget()
        self.setCentralWidget(tabs)

        tabs.addTab(self._make_camera_tab(), "Camera")
        tabs.addTab(self._make_slam_tab(), "SLAM")
        tabs.addTab(self._make_record_tab(), "Record")
        tabs.addTab(self._make_benchmark_tab(), "Benchmark")
        tabs.addTab(self._make_viewer_tab(), "Viewer")

        self.statusBar().showMessage("Ready — Start camera from the Camera tab")

    # ---------- Camera Tab ----------

    def _make_camera_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)

        ctrl = QHBoxLayout()
        self.btn_cam = QPushButton("Start Camera"); self.btn_cam.setMinimumHeight(35)
        self.btn_cam.clicked.connect(self._toggle_camera)
        ctrl.addWidget(self.btn_cam)
        btn_snap = QPushButton("Save Snapshot"); btn_snap.setMinimumHeight(35)
        btn_snap.clicked.connect(self._save_snapshot)
        ctrl.addWidget(btn_snap)
        ctrl.addStretch()
        self.lbl_cam_status = QLabel("Camera stopped")
        self.lbl_cam_status.setStyleSheet("font-weight:bold;")
        ctrl.addWidget(self.lbl_cam_status)
        layout.addLayout(ctrl)

        imgs = QHBoxLayout()
        for name in ["RGB", "Depth"]:
            g = QGroupBox(name); gl = QVBoxLayout(g)
            lbl = QLabel("No feed"); lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumSize(320, 200); lbl.setStyleSheet("background:#222; color:#888;")
            gl.addWidget(lbl)
            if name == "RGB": self.lbl_rgb = lbl
            else: self.lbl_depth = lbl
            imgs.addWidget(g)
        layout.addLayout(imgs)

        info = QGroupBox("Camera Info"); il = QHBoxLayout(info)
        self.lbl_intr = QLabel("Intrinsics: —"); il.addWidget(self.lbl_intr)
        self.lbl_dstat = QLabel("Depth: —"); il.addWidget(self.lbl_dstat)
        layout.addWidget(info)

        self._latest_rgb = None
        self._latest_depth = None

        return w

    def _toggle_camera(self):
        if self.camera.is_running():
            self.camera.stop()
            self.btn_cam.setText("Start Camera")
            self.lbl_cam_status.setText("Camera stopped")
        else:
            self.camera.start()
            self.btn_cam.setText("Stop Camera")
            self.lbl_cam_status.setText("Starting...")

    def _on_frame(self, rgb, depth):
        self._latest_rgb = rgb
        self._latest_depth = depth

        # Display RGB
        h, w, c = rgb.shape
        qimg = QImage(rgb.data, w, h, c * w, QImage.Format_BGR888)
        self.lbl_rgb.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.lbl_rgb.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        # Display Depth
        dv = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        dc = cv2.applyColorMap(dv, cv2.COLORMAP_JET)
        dc[depth == 0] = [0, 0, 0]
        h, w, c = dc.shape
        qimg_d = QImage(dc.data, w, h, c * w, QImage.Format_BGR888)
        self.lbl_depth.setPixmap(QPixmap.fromImage(qimg_d).scaled(
            self.lbl_depth.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        # Depth stats
        v = depth[depth > 0]
        if len(v) > 0:
            self.lbl_dstat.setText(
                f"Depth: {v.min()/1000:.2f}–{v.max()/1000:.2f}m (avg {v.mean()/1000:.2f}m)")

    def _on_intrinsics(self, fx, fy, cx, cy):
        self.lbl_intr.setText(f"fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}")

    def _on_cam_status(self, msg):
        self.lbl_cam_status.setText(msg)

    def _on_cam_error(self, msg):
        self.lbl_cam_status.setText(f"ERROR: {msg}")
        self.lbl_cam_status.setStyleSheet("font-weight:bold; color:red;")

    def _save_snapshot(self):
        if self._latest_rgb is not None:
            ts = int(time.time())
            cv2.imwrite(f"snapshot_{ts}.png", self._latest_rgb)
            self.lbl_cam_status.setText(f"Saved snapshot_{ts}.png")

    # ---------- SLAM Tab ----------

    def _make_slam_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)

        ctrl = QGroupBox("SLAM Controls"); cl = QHBoxLayout(ctrl)
        cl.addWidget(QLabel("Algorithm:"))
        self.combo_algo = QComboBox()
        for a in ["icp", "gicp", "colored_icp", "ndt", "fpfh_ransac"]:
            self.combo_algo.addItem(a)
        cl.addWidget(self.combo_algo)
        cl.addWidget(QLabel("Voxel(m):"))
        self.spin_voxel = QDoubleSpinBox(); self.spin_voxel.setRange(0.005, 0.1)
        self.spin_voxel.setValue(0.01); self.spin_voxel.setSingleStep(0.005); self.spin_voxel.setDecimals(3)
        cl.addWidget(self.spin_voxel)
        cl.addWidget(QLabel("Max frames:"))
        self.spin_max = QSpinBox(); self.spin_max.setRange(0, 99999); self.spin_max.setValue(0)
        self.spin_max.setSpecialValueText("Unlimited")
        cl.addWidget(self.spin_max)
        cl.addWidget(QLabel("Output:"))
        self.txt_slam_out = QLineEdit("slam_output"); self.txt_slam_out.setMaximumWidth(150)
        cl.addWidget(self.txt_slam_out)
        layout.addWidget(ctrl)

        btn_row = QHBoxLayout()
        self.btn_slam = QPushButton("Start SLAM"); self.btn_slam.setMinimumHeight(40)
        self.btn_slam.setStyleSheet("font-weight:bold; font-size:14px;")
        btn_row.addWidget(self.btn_slam)
        self.btn_open_map = QPushButton("Open Final Map"); self.btn_open_map.setEnabled(False)
        self.btn_open_map.setMinimumHeight(40)
        btn_row.addWidget(self.btn_open_map)
        layout.addLayout(btn_row)

        stats = QGroupBox("Live Stats"); sl = QHBoxLayout(stats)
        self.slam_stats = {}
        for name in ["Fitness", "RMSE", "ms/frame", "Map Points", "Keyframes", "Good", "Skip"]:
            v = QVBoxLayout(); v.addWidget(QLabel(name))
            lbl = QLabel("—"); lbl.setFont(QFont("Monospace", 11)); lbl.setStyleSheet("font-weight:bold;")
            v.addWidget(lbl); sl.addLayout(v); self.slam_stats[name] = lbl
        layout.addWidget(stats)

        self.slam_log = QTextEdit(); self.slam_log.setReadOnly(True)
        self.slam_log.setMaximumHeight(120); self.slam_log.setFont(QFont("Monospace", 9))
        layout.addWidget(self.slam_log)
        self.slam_log.append("[SLAM tab ready — functionality coming in Step 3]")

        return w

    # ---------- Record Tab ----------

    def _make_record_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)
        ctrl = QGroupBox("Recording Controls"); cl = QHBoxLayout(ctrl)
        cl.addWidget(QLabel("Duration (s):"))
        self.spin_dur = QSpinBox(); self.spin_dur.setRange(5, 300); self.spin_dur.setValue(30)
        cl.addWidget(self.spin_dur)
        cl.addWidget(QLabel("Output folder:"))
        self.txt_rec_out = QLineEdit("recording"); self.txt_rec_out.setMaximumWidth(200)
        cl.addWidget(self.txt_rec_out)
        layout.addWidget(ctrl)

        self.btn_rec = QPushButton("Start Recording"); self.btn_rec.setMinimumHeight(40)
        self.btn_rec.setStyleSheet("font-weight:bold; font-size:14px;")
        layout.addWidget(self.btn_rec)

        self.rec_log = QTextEdit(); self.rec_log.setReadOnly(True)
        self.rec_log.setFont(QFont("Monospace", 9))
        layout.addWidget(self.rec_log)
        self.rec_log.append("[Record tab ready — functionality coming in Step 4]")

        return w

    # ---------- Benchmark Tab ----------

    def _make_benchmark_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)
        ctrl = QGroupBox("Benchmark"); cl = QHBoxLayout(ctrl)
        cl.addWidget(QLabel("Input folder:"))
        self.txt_bench_in = QLineEdit("recording"); self.txt_bench_in.setMaximumWidth(200)
        cl.addWidget(self.txt_bench_in)
        cl.addWidget(QLabel("Output:"))
        self.txt_bench_out = QLineEdit("benchmark_results"); self.txt_bench_out.setMaximumWidth(200)
        cl.addWidget(self.txt_bench_out)
        layout.addWidget(ctrl)

        self.btn_bench = QPushButton("Run Benchmark"); self.btn_bench.setMinimumHeight(40)
        self.btn_bench.setStyleSheet("font-weight:bold; font-size:14px;")
        layout.addWidget(self.btn_bench)

        self.bench_log = QTextEdit(); self.bench_log.setReadOnly(True)
        self.bench_log.setFont(QFont("Monospace", 9))
        layout.addWidget(self.bench_log)
        self.bench_log.append("[Benchmark tab ready — functionality coming in Step 5]")

        return w

    # ---------- Viewer Tab ----------

    def _make_viewer_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)
        btn_row = QHBoxLayout()
        self.btn_open_ply = QPushButton("Open .ply File"); self.btn_open_ply.setMinimumHeight(35)
        btn_row.addWidget(self.btn_open_ply)
        self.btn_open_bench = QPushButton("Open Benchmark Folder"); self.btn_open_bench.setMinimumHeight(35)
        btn_row.addWidget(self.btn_open_bench)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.viewer_log = QTextEdit(); self.viewer_log.setReadOnly(True)
        self.viewer_log.setFont(QFont("Monospace", 9))
        layout.addWidget(self.viewer_log)
        self.viewer_log.append("[Viewer tab ready — functionality coming in Step 6]")

        return w

    # ---------- Cleanup ----------

    def closeEvent(self, event):
        self.camera.stop()
        event.accept()
        os._exit(0)  # Clean exit, avoid depthai destructor crash


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    app.exec_()


if __name__ == "__main__":
    main()
