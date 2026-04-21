#!/usr/bin/env python3
"""
SLAM Benchmark Suite — Complete GUI (PyQt5)
=============================================
All 5 tabs fully functional.
Requires: slam_worker.py in the same directory.

Setup:
    source ~/slam_venv/bin/activate
    python3 slam_gui.py
"""

import sys
import os
import threading
import time
import json
import numpy as np
from pathlib import Path

import open3d as o3d
import depthai as dai
import cv2

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget,
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QComboBox, QSpinBox, QLineEdit, QTextEdit,
    QGroupBox, QFileDialog, QDoubleSpinBox,
    QProgressBar, QCheckBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont

from slam_worker import ALGORITHMS, run_slam, frame_to_pcd_reg, frame_to_pcd_map


# ============================================================
# CAMERA MANAGER
# ============================================================

class CameraManager:
    """OAK-D S2 camera in a background thread."""

    def __init__(self):
        self.fx = self.fy = self.cx = self.cy = 0.0
        self.latest_rgb = None
        self.latest_depth = None
        self._thread = None
        self._stop = False
        self.frame_count = 0
        self.fps = 0.0

    def start(self):
        if self.is_running():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def _run(self):
        W, H = 640, 400
        try:
            pipeline = dai.Pipeline()
            camRgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            lc = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
            rc = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
            rO = camRgb.requestOutput((W, H), type=dai.ImgFrame.Type.BGR888p)
            lO = lc.requestFullResolutionOutput()
            rRO = rc.requestFullResolutionOutput()
            st = pipeline.create(dai.node.StereoDepth)
            lO.link(st.left); rRO.link(st.right)
            st.setRectification(True); st.setLeftRightCheck(True)
            st.setDepthAlign(dai.CameraBoardSocket.CAM_A)
            st.setOutputSize(W, H)
            rQ = rO.createOutputQueue()
            dQ = st.depth.createOutputQueue()

            with pipeline:
                pipeline.start()
                cal = pipeline.getDefaultDevice().readCalibration()
                try:
                    K = cal.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, W, H)
                    self.fx, self.fy = K[0][0], K[1][1]
                    self.cx, self.cy = K[0][2], K[1][2]
                except:
                    self.fx, self.fy = 500.0, 500.0
                    self.cx, self.cy = W / 2, H / 2

                self.frame_count = 0
                t0 = time.time()

                while pipeline.isRunning() and not self._stop:
                    rm = rQ.tryGet()
                    dm = dQ.tryGet()
                    if rm is not None and dm is not None:
                        self.latest_rgb = rm.getCvFrame()
                        self.latest_depth = dm.getFrame()
                        self.frame_count += 1
                        elapsed = time.time() - t0
                        if elapsed > 0:
                            self.fps = self.frame_count / elapsed
                    else:
                        time.sleep(0.001)

                if pipeline.isRunning():
                    pipeline.stop()
        except Exception as e:
            print(f"Camera error: {e}")


# ============================================================
# MAIN WINDOW
# ============================================================

class MainWindow(QMainWindow):
    # Thread-safe signals
    _slam_update_sig = pyqtSignal(dict)
    _slam_log_sig = pyqtSignal(str)
    _rec_progress_sig = pyqtSignal(int, float)
    _rec_log_sig = pyqtSignal(str)
    _bench_progress_sig = pyqtSignal(str, int, int)
    _bench_result_sig = pyqtSignal(str, dict)
    _bench_log_sig = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SLAM Benchmark Suite")
        self.setMinimumSize(950, 620)

        self.camera = CameraManager()

        # Thread state
        self._slam_thread = None
        self._slam_stop = [False]
        self._slam_output = None
        self._rec_thread = None
        self._rec_stop = [False]
        self._bench_thread = None
        self._bench_stop = [False]

        # Connect signals
        self._slam_update_sig.connect(self._on_slam_update)
        self._slam_log_sig.connect(self._on_slam_log)
        self._rec_progress_sig.connect(self._on_rec_progress)
        self._rec_log_sig.connect(self._on_rec_log)
        self._bench_progress_sig.connect(self._on_bench_progress)
        self._bench_result_sig.connect(self._on_bench_result)
        self._bench_log_sig.connect(self._on_bench_log)

        # Build tabs
        tabs = QTabWidget()
        self.setCentralWidget(tabs)
        tabs.addTab(self._build_camera_tab(), "Camera")
        tabs.addTab(self._build_slam_tab(), "SLAM")
        tabs.addTab(self._build_record_tab(), "Record")
        tabs.addTab(self._build_benchmark_tab(), "Benchmark")
        tabs.addTab(self._build_viewer_tab(), "Viewer")

        self.statusBar().showMessage("Ready — Start camera from the Camera tab")

        # UI refresh timer
        self._timer = QTimer()
        self._timer.timeout.connect(self._refresh_camera_display)
        self._timer.start(100)  # 10 FPS UI update

    # ==================== CAMERA TAB ====================

    def _build_camera_tab(self):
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
            if name == "RGB":
                self.lbl_rgb = lbl
            else:
                self.lbl_depth = lbl
            imgs.addWidget(g)
        layout.addLayout(imgs)

        info = QGroupBox("Camera Info"); il = QHBoxLayout(info)
        self.lbl_intr = QLabel("Intrinsics: —"); il.addWidget(self.lbl_intr)
        self.lbl_dstat = QLabel("Depth: —"); il.addWidget(self.lbl_dstat)
        layout.addWidget(info)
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

    def _save_snapshot(self):
        if self.camera.latest_rgb is not None:
            ts = int(time.time())
            cv2.imwrite(f"snapshot_{ts}.png", self.camera.latest_rgb)
            self.statusBar().showMessage(f"Saved snapshot_{ts}.png")

    def _refresh_camera_display(self):
        if not self.camera.is_running() or self.camera.latest_rgb is None:
            return

        # RGB
        rgb = self.camera.latest_rgb
        h, w, c = rgb.shape
        qimg = QImage(rgb.data, w, h, c * w, QImage.Format_BGR888)
        self.lbl_rgb.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.lbl_rgb.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        # Depth
        dep = self.camera.latest_depth
        dv = cv2.normalize(dep, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        dc = cv2.applyColorMap(dv, cv2.COLORMAP_JET)
        dc[dep == 0] = [0, 0, 0]
        h2, w2, c2 = dc.shape
        qimg_d = QImage(dc.data, w2, h2, c2 * w2, QImage.Format_BGR888)
        self.lbl_depth.setPixmap(QPixmap.fromImage(qimg_d).scaled(
            self.lbl_depth.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        # Info
        self.lbl_cam_status.setText(f"Camera: {self.camera.fps:.1f} FPS | Frame {self.camera.frame_count}")
        if self.camera.fx > 0:
            self.lbl_intr.setText(f"fx={self.camera.fx:.1f}  fy={self.camera.fy:.1f}  "
                                  f"cx={self.camera.cx:.1f}  cy={self.camera.cy:.1f}")
        v = dep[dep > 0]
        if len(v) > 0:
            self.lbl_dstat.setText(f"Depth: {v.min()/1000:.2f}–{v.max()/1000:.2f}m (avg {v.mean()/1000:.2f}m)")

    # ==================== SLAM TAB ====================

    def _build_slam_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)

        ctrl = QGroupBox("SLAM Controls"); cl = QHBoxLayout(ctrl)
        cl.addWidget(QLabel("Algorithm:"))
        self.combo_algo = QComboBox()
        for a in ALGORITHMS:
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
        self.btn_slam = QPushButton("▶ Start SLAM"); self.btn_slam.setMinimumHeight(40)
        self.btn_slam.setStyleSheet("font-weight:bold; font-size:14px;")
        self.btn_slam.clicked.connect(self._toggle_slam)
        btn_row.addWidget(self.btn_slam)
        self.btn_open_map = QPushButton("Open Final Map"); self.btn_open_map.setEnabled(False)
        self.btn_open_map.setMinimumHeight(40)
        self.btn_open_map.clicked.connect(self._open_final_map)
        btn_row.addWidget(self.btn_open_map)
        layout.addLayout(btn_row)

        stats = QGroupBox("Live Stats"); sl = QHBoxLayout(stats)
        self.slam_stats = {}
        for name in ["Fitness", "RMSE", "ms/frame", "Map Pts", "Keyframes", "Good", "Skip"]:
            v = QVBoxLayout()
            v.addWidget(QLabel(name))
            lbl = QLabel("—"); lbl.setFont(QFont("Monospace", 11)); lbl.setStyleSheet("font-weight:bold;")
            v.addWidget(lbl); sl.addLayout(v)
            self.slam_stats[name] = lbl
        layout.addWidget(stats)

        self.slam_log = QTextEdit(); self.slam_log.setReadOnly(True)
        self.slam_log.setMaximumHeight(150); self.slam_log.setFont(QFont("Monospace", 9))
        layout.addWidget(self.slam_log)
        return w

    def _toggle_slam(self):
        if self._slam_thread and self._slam_thread.is_alive():
            self._slam_stop[0] = True
            self.btn_slam.setText("Stopping...")
        else:
            self._start_slam()

    def _start_slam(self):
        if not self.camera.is_running():
            QMessageBox.warning(self, "Camera", "Start the camera first (Camera tab)"); return
        if self.camera.fx == 0:
            QMessageBox.warning(self, "Camera", "Wait for intrinsics to load"); return

        self._slam_stop = [False]
        algo = self.combo_algo.currentText()
        voxel = self.spin_voxel.value()
        maxf = self.spin_max.value()
        output = self.txt_slam_out.text()

        self._slam_thread = threading.Thread(
            target=self._run_slam_thread, args=(algo, voxel, output, maxf), daemon=True)
        self._slam_thread.start()
        self.btn_slam.setText("■ Stop SLAM")
        self.btn_slam.setStyleSheet("font-weight:bold; font-size:14px; background:#c44;")
        self.btn_open_map.setEnabled(False)
        self.slam_log.append(f"Starting SLAM: {algo} | voxel={voxel}m")

    def _run_slam_thread(self, algo, voxel, output, maxf):
        def get_frame():
            rgb = self.camera.latest_rgb
            dep = self.camera.latest_depth
            if rgb is not None and dep is not None:
                return rgb.copy(), dep.copy()
            return None, None

        self._slam_output = run_slam(
            algo_name=algo, voxel=voxel, output_dir=output, max_frames=maxf,
            fx=self.camera.fx, fy=self.camera.fy,
            cx=self.camera.cx, cy=self.camera.cy,
            get_frame_fn=get_frame,
            update_fn=lambda d: self._slam_update_sig.emit(d),
            log_fn=lambda m: self._slam_log_sig.emit(m),
            stop_flag=self._slam_stop,
        )

    def _on_slam_update(self, d):
        if d["status"] == "ok":
            self.slam_stats["Fitness"].setText(f"{d['fitness']:.3f}")
            self.slam_stats["RMSE"].setText(f"{d.get('rmse', 0):.4f}")
            self.slam_stats["ms/frame"].setText(f"{d['ms']:.0f}")
        self.slam_stats["Map Pts"].setText(f"{d['map_pts']}")
        self.slam_stats["Keyframes"].setText(f"{d['kf']}")
        self.slam_stats["Good"].setText(f"{d['good']}")
        self.slam_stats["Skip"].setText(f"{d['skip']}")

    def _on_slam_log(self, msg):
        self.slam_log.append(msg)
        sb = self.slam_log.verticalScrollBar()
        sb.setValue(sb.maximum())
        if "SLAM complete" in msg or "Final map" in msg:
            self.btn_slam.setText("▶ Start SLAM")
            self.btn_slam.setStyleSheet("font-weight:bold; font-size:14px;")
            self.btn_open_map.setEnabled(True)

    def _open_final_map(self):
        if self._slam_output:
            fp = Path(self._slam_output) / "final_map.ply"
            if fp.exists():
                self.slam_log.append(f"Opening {fp}...")
                pcd = o3d.io.read_point_cloud(str(fp))
                coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
                o3d.visualization.draw_geometries([pcd, coord],
                    window_name="SLAM Map", width=1024, height=720)
            else:
                QMessageBox.warning(self, "File", f"Not found: {fp}")

    # ==================== RECORD TAB ====================

    def _build_record_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)

        ctrl = QGroupBox("Recording Controls"); cl = QHBoxLayout(ctrl)
        cl.addWidget(QLabel("Duration (s):"))
        self.spin_dur = QSpinBox(); self.spin_dur.setRange(5, 300); self.spin_dur.setValue(30)
        cl.addWidget(self.spin_dur)
        cl.addWidget(QLabel("Output folder:"))
        self.txt_rec_out = QLineEdit("recording"); self.txt_rec_out.setMaximumWidth(200)
        cl.addWidget(self.txt_rec_out)
        layout.addWidget(ctrl)

        self.btn_rec = QPushButton("● Start Recording"); self.btn_rec.setMinimumHeight(40)
        self.btn_rec.setStyleSheet("font-weight:bold; font-size:14px;")
        self.btn_rec.clicked.connect(self._toggle_record)
        layout.addWidget(self.btn_rec)

        self.rec_progress = QProgressBar(); self.rec_progress.setMaximum(100)
        layout.addWidget(self.rec_progress)

        self.rec_status = QLabel("Ready to record")
        self.rec_status.setFont(QFont("Monospace", 11))
        self.rec_status.setStyleSheet("font-weight:bold;")
        layout.addWidget(self.rec_status)

        self.rec_log = QTextEdit(); self.rec_log.setReadOnly(True)
        self.rec_log.setFont(QFont("Monospace", 9))
        layout.addWidget(self.rec_log)
        return w

    def _toggle_record(self):
        if self._rec_thread and self._rec_thread.is_alive():
            self._rec_stop[0] = True
            self.btn_rec.setText("Stopping...")
        else:
            self._start_record()

    def _start_record(self):
        if not self.camera.is_running():
            QMessageBox.warning(self, "Camera", "Start the camera first"); return

        self._rec_stop = [False]
        self._rec_thread = threading.Thread(target=self._run_record, daemon=True)
        self._rec_thread.start()
        self.btn_rec.setText("■ Stop Recording")
        self.btn_rec.setStyleSheet("font-weight:bold; font-size:14px; background:#c44;")

    def _run_record(self):
        out = Path(self.txt_rec_out.text())
        out.mkdir(parents=True, exist_ok=True)
        dur = self.spin_dur.value()

        np.savez(str(out / "intrinsics.npz"),
                 fx=self.camera.fx, fy=self.camera.fy,
                 cx=self.camera.cx, cy=self.camera.cy, width=640, height=400)
        self._rec_log_sig.emit(f"Recording to {out}/ for {dur}s...")
        self._rec_log_sig.emit("Move camera slowly!")

        fc = 0
        start = time.time()
        while not self._rec_stop[0] and (time.time() - start) < dur:
            rgb = self.camera.latest_rgb
            dep = self.camera.latest_depth
            if rgb is None or dep is None:
                time.sleep(0.01); continue

            np.savez_compressed(str(out / f"frame_{fc:06d}.npz"),
                                rgb=rgb, depth=dep, timestamp=np.array([time.time()]))
            fc += 1
            elapsed = time.time() - start
            pct = int(min(100, elapsed / dur * 100))
            self._rec_progress_sig.emit(pct, elapsed)

            if fc % 30 == 0:
                self._rec_log_sig.emit(f"  {fc} frames | {elapsed:.0f}s / {dur}s")
            time.sleep(0.03)

        self._rec_log_sig.emit(f"\nDone! {fc} frames saved to {out}/")
        self._rec_log_sig.emit(f"Use this in Benchmark tab: Input = {out}")
        self._rec_progress_sig.emit(100, time.time() - start)

    def _on_rec_progress(self, pct, elapsed):
        self.rec_progress.setValue(pct)
        dur = self.spin_dur.value()
        self.rec_status.setText(f"Recording: {pct}% | {elapsed:.0f}s / {dur}s")
        if pct >= 100:
            self.btn_rec.setText("● Start Recording")
            self.btn_rec.setStyleSheet("font-weight:bold; font-size:14px;")
            self.rec_status.setText("Recording complete!")

    def _on_rec_log(self, msg):
        self.rec_log.append(msg)

    # ==================== BENCHMARK TAB ====================

    def _build_benchmark_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)

        ctrl = QGroupBox("Benchmark Controls"); cl = QHBoxLayout(ctrl)
        cl.addWidget(QLabel("Input folder:"))
        self.txt_bench_in = QLineEdit("recording"); self.txt_bench_in.setMaximumWidth(200)
        cl.addWidget(self.txt_bench_in)
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(lambda: self.txt_bench_in.setText(
            QFileDialog.getExistingDirectory() or self.txt_bench_in.text()))
        cl.addWidget(btn_browse)
        cl.addWidget(QLabel("Output:"))
        self.txt_bench_out = QLineEdit("benchmark_results"); self.txt_bench_out.setMaximumWidth(200)
        cl.addWidget(self.txt_bench_out)
        layout.addWidget(ctrl)

        algo_grp = QGroupBox("Algorithms to Run"); al = QHBoxLayout(algo_grp)
        self.algo_checks = {}
        for a in ALGORITHMS:
            cb = QCheckBox(a); cb.setChecked(True); al.addWidget(cb)
            self.algo_checks[a] = cb
        layout.addWidget(algo_grp)

        self.btn_bench = QPushButton("▶ Run Benchmark"); self.btn_bench.setMinimumHeight(40)
        self.btn_bench.setStyleSheet("font-weight:bold; font-size:14px;")
        self.btn_bench.clicked.connect(self._toggle_benchmark)
        layout.addWidget(self.btn_bench)

        self.bench_progress = QProgressBar(); layout.addWidget(self.bench_progress)

        self.bench_table = QTableWidget(0, 8)
        self.bench_table.setHorizontalHeaderLabels(
            ["Algorithm", "Fitness", "RMSE", "ms/frame", "Quality", "Map Pts", "Traj(m)", "KF"])
        self.bench_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.bench_table.setMinimumHeight(130)
        layout.addWidget(self.bench_table)

        self.bench_log = QTextEdit(); self.bench_log.setReadOnly(True)
        self.bench_log.setMaximumHeight(150); self.bench_log.setFont(QFont("Monospace", 9))
        layout.addWidget(self.bench_log)
        return w

    def _toggle_benchmark(self):
        if self._bench_thread and self._bench_thread.is_alive():
            self._bench_stop[0] = True
            self.btn_bench.setText("Stopping...")
        else:
            self._start_benchmark()

    def _start_benchmark(self):
        algos = [a for a, cb in self.algo_checks.items() if cb.isChecked()]
        if not algos:
            QMessageBox.warning(self, "", "Select at least one algorithm"); return
        inp = self.txt_bench_in.text()
        if not Path(inp).exists():
            QMessageBox.warning(self, "", f"Input folder not found: {inp}"); return

        self.bench_table.setRowCount(0)
        self._bench_stop = [False]
        self._bench_thread = threading.Thread(
            target=self._run_benchmark, args=(inp, self.txt_bench_out.text(), algos), daemon=True)
        self._bench_thread.start()
        self.btn_bench.setText("■ Stop")
        self.btn_bench.setStyleSheet("font-weight:bold; font-size:14px; background:#c44;")

    def _run_benchmark(self, inp_dir, out_dir, algos):
        inp = Path(inp_dir); out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        ip = inp / "intrinsics.npz"
        if ip.exists():
            d = np.load(str(ip))
            fx, fy, cx, cy = float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"])
        else:
            fx, fy, cx, cy = 500., 500., 320., 200.

        ffs = sorted(inp.glob("frame_*.npz"))
        if not ffs:
            self._bench_log_sig.emit(f"No frames found in {inp}/"); return

        self._bench_log_sig.emit(f"Loading {len(ffs)} frames...")
        frames = []
        for f in ffs:
            d = np.load(str(f))
            frames.append((d["rgb"], d["depth"]))
        self._bench_log_sig.emit(f"Loaded {len(frames)} frames\n")

        all_metrics = {}
        for ai, aname in enumerate(algos):
            if self._bench_stop[0]:
                break
            self._bench_log_sig.emit(f"{'='*50}\nRunning: {aname} ({ai+1}/{len(algos)})")

            algo_fn = ALGORITHMS[aname]
            poses = [np.eye(4)]; cur = np.eye(4); prev = None
            gmap = o3d.geometry.PointCloud()
            reg_times = []; fits = []; rmses = []
            good = skip = kf = 0

            for i, (rgb, dep) in enumerate(frames):
                if self._bench_stop[0]:
                    break
                pcd = frame_to_pcd_reg(rgb, dep, fx, fy, cx, cy)
                if len(pcd.points) < 200:
                    continue
                if prev is None:
                    prev = pcd
                    pf = frame_to_pcd_map(rgb, dep, fx, fy, cx, cy)
                    gmap = o3d.geometry.PointCloud(pf); kf = 1; continue

                t0 = time.perf_counter()
                try:
                    result = algo_fn(pcd, prev)
                except:
                    continue
                el = time.perf_counter() - t0
                reg_times.append(el)
                fitness = result.fitness
                T = np.array(result.transformation)
                motion = np.linalg.norm(T[:3, 3])

                if fitness < 0.3 or motion > 0.2:
                    skip += 1
                    if fitness > 0.15:
                        prev = pcd
                    continue

                good += 1; fits.append(fitness); rmses.append(result.inlier_rmse)
                cur = cur @ T; poses.append(cur.copy()); prev = pcd

                if motion > 0.015:
                    pf = frame_to_pcd_map(rgb, dep, fx, fy, cx, cy)
                    pf.transform(cur); gmap += pf; kf += 1
                    if len(gmap.points) > 600000:
                        gmap = gmap.voxel_down_sample(0.015)
                    elif kf % 8 == 0:
                        gmap = gmap.voxel_down_sample(0.01)

                if (i + 1) % 30 == 0:
                    pct = int(((ai + (i + 1) / len(frames)) / len(algos)) * 100)
                    self._bench_progress_sig.emit(aname, pct, 100)
                    self._bench_log_sig.emit(
                        f"  {i+1}/{len(frames)} fit={fitness:.3f} {el*1000:.0f}ms")

            if len(gmap.points) > 0:
                gmap = gmap.voxel_down_sample(0.01)
            ad = out / aname; ad.mkdir(exist_ok=True)
            if len(gmap.points) > 0:
                o3d.io.write_point_cloud(str(ad / "map.ply"), gmap)

            total = good + skip
            td = np.sum(np.linalg.norm(
                np.diff([p[:3, 3] for p in poses], axis=0), axis=1)) if len(poses) > 1 else 0
            m = {
                "avg_fitness": float(np.mean(fits)) if fits else 0,
                "avg_rmse": float(np.mean(rmses)) if rmses else 0,
                "avg_ms": float(np.mean(reg_times) * 1000) if reg_times else 0,
                "quality": f"{100*good/max(total,1):.0f}%",
                "map_pts": len(gmap.points),
                "traj_m": float(td),
                "kf": kf
            }
            all_metrics[aname] = m
            self._bench_result_sig.emit(aname, m)
            self._bench_log_sig.emit(
                f"  Done: fit={m['avg_fitness']:.3f} | {m['avg_ms']:.0f}ms | "
                f"map={m['map_pts']} | quality={m['quality']}")

            if ai < len(algos) - 1:
                self._bench_log_sig.emit("  Cooldown 3s...")
                time.sleep(3)

        with open(str(out / "report.json"), "w") as f:
            json.dump(all_metrics, f, indent=2)
        self._bench_log_sig.emit(f"\nReport saved: {out}/report.json")
        self._bench_log_sig.emit(f"Maps saved: {out}/<algo>/map.ply")
        self._bench_progress_sig.emit("done", 100, 100)

    def _on_bench_progress(self, aname, cur, total):
        self.bench_progress.setValue(cur)
        if aname == "done":
            self.btn_bench.setText("▶ Run Benchmark")
            self.btn_bench.setStyleSheet("font-weight:bold; font-size:14px;")

    def _on_bench_result(self, aname, m):
        row = self.bench_table.rowCount()
        self.bench_table.insertRow(row)
        vals = [aname, f"{m['avg_fitness']:.3f}", f"{m['avg_rmse']:.4f}",
                f"{m['avg_ms']:.0f}", m['quality'], str(m['map_pts']),
                f"{m['traj_m']:.3f}", str(m['kf'])]
        for c, v in enumerate(vals):
            self.bench_table.setItem(row, c, QTableWidgetItem(v))

    def _on_bench_log(self, msg):
        self.bench_log.append(msg)
        sb = self.bench_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ==================== VIEWER TAB ====================

    def _build_viewer_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)

        btn_row = QHBoxLayout()
        btn_ply = QPushButton("Open .ply File"); btn_ply.setMinimumHeight(35)
        btn_ply.clicked.connect(self._open_ply)
        btn_row.addWidget(btn_ply)
        btn_bench = QPushButton("Open Benchmark Folder"); btn_bench.setMinimumHeight(35)
        btn_bench.clicked.connect(self._open_bench_folder)
        btn_row.addWidget(btn_bench)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.viewer_table = QTableWidget(0, 3)
        self.viewer_table.setHorizontalHeaderLabels(["Algorithm", "Points", "Action"])
        self.viewer_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.viewer_table)

        self.viewer_log = QTextEdit(); self.viewer_log.setReadOnly(True)
        self.viewer_log.setFont(QFont("Monospace", 9))
        layout.addWidget(self.viewer_log)
        return w

    def _open_ply(self):
        f, _ = QFileDialog.getOpenFileName(self, "Open Point Cloud", "",
                                            "PLY files (*.ply);;PCD files (*.pcd);;All (*)")
        if f:
            self.viewer_log.append(f"Loading {f}...")
            pcd = o3d.io.read_point_cloud(f)
            self.viewer_log.append(f"  {len(pcd.points)} points")
            coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
            o3d.visualization.draw_geometries([pcd, coord],
                window_name=Path(f).name, width=1024, height=720)

    def _open_bench_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Select benchmark output folder")
        if not d:
            return

        plys = list(Path(d).rglob("map.ply"))
        if not plys:
            QMessageBox.warning(self, "", "No map.ply files found in this folder"); return

        self.viewer_table.setRowCount(0)
        self.viewer_log.append(f"\nFound {len(plys)} maps in {Path(d).name}/")

        for ply in sorted(plys):
            pcd = o3d.io.read_point_cloud(str(ply))
            row = self.viewer_table.rowCount()
            self.viewer_table.insertRow(row)
            self.viewer_table.setItem(row, 0, QTableWidgetItem(ply.parent.name))
            self.viewer_table.setItem(row, 1, QTableWidgetItem(str(len(pcd.points))))
            btn = QPushButton("View")
            btn.clicked.connect(lambda checked, p=str(ply): self._view_ply(p))
            self.viewer_table.setCellWidget(row, 2, btn)
            self.viewer_log.append(f"  {ply.parent.name}: {len(pcd.points)} points")

    def _view_ply(self, path):
        self.viewer_log.append(f"Opening {Path(path).parent.name}...")
        pcd = o3d.io.read_point_cloud(path)
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        o3d.visualization.draw_geometries([pcd, coord],
            window_name=Path(path).parent.name, width=1024, height=720)

    # ==================== CLEANUP ====================

    def closeEvent(self, event):
        self.camera.stop()
        self._slam_stop[0] = True
        self._rec_stop[0] = True
        self._bench_stop[0] = True
        event.accept()
        os._exit(0)


# ============================================================
# ENTRY POINT
# ============================================================

def main(app=None):
    if app is None:
        app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    app.exec_()
    os._exit(0)


if __name__ == "__main__":
    main()
