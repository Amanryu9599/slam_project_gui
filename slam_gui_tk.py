#!/usr/bin/env python3
"""
SLAM Benchmark Suite — Tkinter GUI
=====================================
No PyQt5, no signal conflicts. Just works.

Usage:
    python3 slam_gui_tk.py
"""

import sys
import os
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from pathlib import Path
from PIL import Image, ImageTk

import cv2
import depthai as dai
import open3d as o3d


# ============================================================
# CAMERA
# ============================================================

class CameraManager:
    """Manages OAK-D S2 camera in a background thread."""
    
    def __init__(self):
        self.fx = self.fy = self.cx = self.cy = 0.0
        self.latest_rgb = None
        self.latest_depth = None
        self._thread = None
        self._stop = False
        self._running = False
        self.frame_count = 0
        self.fps = 0.0
        self.on_frame = None  # callback(rgb, depth)
        self.on_status = None  # callback(msg)
    
    def start(self):
        if self._running:
            return
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
    
    def stop(self):
        self._stop = True
        self._running = False
    
    def is_running(self):
        return self._running
    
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
                self._running = True
                
                cal = pipeline.getDefaultDevice().readCalibration()
                try:
                    K = cal.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, W, H)
                    self.fx, self.fy = K[0][0], K[1][1]
                    self.cx, self.cy = K[0][2], K[1][2]
                except:
                    self.fx, self.fy = 500.0, 500.0
                    self.cx, self.cy = W/2, H/2
                
                if self.on_status:
                    self.on_status(f"Camera started: {W}x{H} | fx={self.fx:.0f}")
                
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
            if self.on_status:
                self.on_status(f"Camera error: {e}")
        
        self._running = False


# ============================================================
# SLAM ENGINE (imported from slam_worker.py)
# ============================================================

from slam_worker import ALGORITHMS, run_slam, frame_to_pcd_reg, frame_to_pcd_map


# ============================================================
# MAIN GUI
# ============================================================

class SlamGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("SLAM Benchmark Suite")
        self.root.geometry("950x650")
        
        self.camera = CameraManager()
        
        # SLAM state
        self._slam_thread = None
        self._slam_stop = [False]
        self._slam_output = None
        
        # Record state
        self._rec_thread = None
        self._rec_stop = [False]
        
        # Benchmark state
        self._bench_thread = None
        self._bench_stop = [False]
        
        # Notebook (tabs)
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self._build_camera_tab()
        self._build_slam_tab()
        self._build_record_tab()
        self._build_benchmark_tab()
        self._build_viewer_tab()
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready — Start camera from the Camera tab")
        ttk.Label(root, textvariable=self.status_var, relief=tk.SUNKEN,
                  anchor=tk.W).pack(fill=tk.X, side=tk.BOTTOM)
        
        # Periodic UI update
        self._update_ui()
        
        # Clean exit
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
    
    # ---------- Camera Tab ----------
    
    def _build_camera_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Camera")
        
        # Controls
        ctrl = ttk.Frame(tab)
        ctrl.pack(fill=tk.X, padx=5, pady=5)
        
        self.btn_cam = ttk.Button(ctrl, text="Start Camera", command=self._toggle_camera)
        self.btn_cam.pack(side=tk.LEFT, padx=3)
        
        ttk.Button(ctrl, text="Save Snapshot", command=self._save_snapshot).pack(side=tk.LEFT, padx=3)
        
        self.cam_status = tk.StringVar(value="Camera stopped")
        ttk.Label(ctrl, textvariable=self.cam_status, font=("Sans", 10, "bold")).pack(side=tk.RIGHT, padx=5)
        
        # Images
        img_frame = ttk.Frame(tab)
        img_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # RGB
        rgb_lf = ttk.LabelFrame(img_frame, text="RGB")
        rgb_lf.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        self.rgb_label = ttk.Label(rgb_lf, text="No feed", anchor=tk.CENTER)
        self.rgb_label.pack(fill=tk.BOTH, expand=True)
        
        # Depth
        depth_lf = ttk.LabelFrame(img_frame, text="Depth")
        depth_lf.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        self.depth_label = ttk.Label(depth_lf, text="No feed", anchor=tk.CENTER)
        self.depth_label.pack(fill=tk.BOTH, expand=True)
        
        # Info
        info_lf = ttk.LabelFrame(tab, text="Camera Info")
        info_lf.pack(fill=tk.X, padx=5, pady=3)
        
        self.intr_var = tk.StringVar(value="Intrinsics: —")
        ttk.Label(info_lf, textvariable=self.intr_var).pack(side=tk.LEFT, padx=10)
        self.depth_var = tk.StringVar(value="Depth: —")
        ttk.Label(info_lf, textvariable=self.depth_var).pack(side=tk.LEFT, padx=10)
        
        # Store PhotoImage refs (prevent GC)
        self._rgb_photo = None
        self._depth_photo = None
    
    def _toggle_camera(self):
        if self.camera.is_running():
            self.camera.stop()
            self.btn_cam.config(text="Start Camera")
            self.cam_status.set("Camera stopped")
        else:
            self.camera.on_status = lambda m: self.cam_status.set(m)
            self.camera.start()
            self.btn_cam.config(text="Stop Camera")
            self.cam_status.set("Starting...")
    
    def _save_snapshot(self):
        if self.camera.latest_rgb is not None:
            ts = int(time.time())
            cv2.imwrite(f"snapshot_{ts}.png", self.camera.latest_rgb)
            self.status_var.set(f"Saved snapshot_{ts}.png")
    
    # ---------- SLAM Tab ----------
    
    def _build_slam_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="SLAM")
        
        # Controls
        ctrl = ttk.LabelFrame(tab, text="SLAM Controls")
        ctrl.pack(fill=tk.X, padx=5, pady=5)
        
        row1 = ttk.Frame(ctrl)
        row1.pack(fill=tk.X, padx=5, pady=3)
        
        ttk.Label(row1, text="Algorithm:").pack(side=tk.LEFT, padx=3)
        self.algo_var = tk.StringVar(value="icp")
        algo_cb = ttk.Combobox(row1, textvariable=self.algo_var,
                               values=list(ALGORITHMS.keys()), state="readonly", width=12)
        algo_cb.pack(side=tk.LEFT, padx=3)
        
        ttk.Label(row1, text="Voxel(m):").pack(side=tk.LEFT, padx=3)
        self.voxel_var = tk.StringVar(value="0.01")
        ttk.Entry(row1, textvariable=self.voxel_var, width=6).pack(side=tk.LEFT, padx=3)
        
        ttk.Label(row1, text="Max frames:").pack(side=tk.LEFT, padx=3)
        self.maxf_var = tk.StringVar(value="0")
        ttk.Entry(row1, textvariable=self.maxf_var, width=6).pack(side=tk.LEFT, padx=3)
        ttk.Label(row1, text="(0=unlimited)").pack(side=tk.LEFT)
        
        row2 = ttk.Frame(ctrl)
        row2.pack(fill=tk.X, padx=5, pady=3)
        
        ttk.Label(row2, text="Output:").pack(side=tk.LEFT, padx=3)
        self.slam_out_var = tk.StringVar(value="slam_output")
        ttk.Entry(row2, textvariable=self.slam_out_var, width=20).pack(side=tk.LEFT, padx=3)
        
        # Buttons
        btn_frame = ttk.Frame(tab)
        btn_frame.pack(fill=tk.X, padx=5, pady=3)
        
        self.btn_slam = ttk.Button(btn_frame, text="▶ Start SLAM", command=self._toggle_slam)
        self.btn_slam.pack(side=tk.LEFT, padx=5, ipadx=10, ipady=5)
        
        self.btn_open_map = ttk.Button(btn_frame, text="Open Final Map",
                                        command=self._open_final_map, state=tk.DISABLED)
        self.btn_open_map.pack(side=tk.LEFT, padx=5, ipadx=10, ipady=5)
        
        # Stats
        stats_lf = ttk.LabelFrame(tab, text="Live Stats")
        stats_lf.pack(fill=tk.X, padx=5, pady=3)
        
        self.slam_stats = {}
        stats_frame = ttk.Frame(stats_lf)
        stats_frame.pack(fill=tk.X, padx=5, pady=5)
        
        for i, name in enumerate(["Fitness", "RMSE", "ms/frame", "Map Pts", "Keyframes", "Good", "Skip"]):
            ttk.Label(stats_frame, text=name, font=("Sans", 8)).grid(row=0, column=i, padx=8)
            var = tk.StringVar(value="—")
            ttk.Label(stats_frame, textvariable=var, font=("Monospace", 11, "bold")).grid(row=1, column=i, padx=8)
            self.slam_stats[name] = var
        
        # Log
        self.slam_log = tk.Text(tab, height=8, font=("Monospace", 9), state=tk.DISABLED)
        self.slam_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=3)
    
    def _slam_log_append(self, msg):
        self.slam_log.config(state=tk.NORMAL)
        self.slam_log.insert(tk.END, msg + "\n")
        self.slam_log.see(tk.END)
        self.slam_log.config(state=tk.DISABLED)
    
    def _toggle_slam(self):
        if self._slam_thread and self._slam_thread.is_alive():
            self._slam_stop[0] = True
            self.btn_slam.config(text="Stopping...")
        else:
            self._start_slam()
    
    def _start_slam(self):
        if not self.camera.is_running():
            messagebox.showwarning("Camera", "Start the camera first (Camera tab)")
            return
        if self.camera.fx == 0:
            messagebox.showwarning("Camera", "Wait for camera intrinsics to load")
            return
        
        self._slam_stop = [False]
        algo = self.algo_var.get()
        voxel = float(self.voxel_var.get())
        maxf = int(self.maxf_var.get())
        output = self.slam_out_var.get()
        
        self._slam_thread = threading.Thread(
            target=self._run_slam,
            args=(algo, voxel, output, maxf),
            daemon=True
        )
        self._slam_thread.start()
        self.btn_slam.config(text="■ Stop SLAM")
        self.btn_open_map.config(state=tk.DISABLED)
        self._slam_log_append(f"Starting SLAM: {algo} | voxel={voxel}m")
    
    def _run_slam(self, algo, voxel, output, maxf):
        def get_frame():
            rgb = self.camera.latest_rgb
            dep = self.camera.latest_depth
            if rgb is not None and dep is not None:
                return rgb.copy(), dep.copy()
            return None, None
        
        self._slam_output = run_slam(
            algo_name=algo, voxel=voxel, output_dir=output,
            max_frames=maxf,
            fx=self.camera.fx, fy=self.camera.fy,
            cx=self.camera.cx, cy=self.camera.cy,
            get_frame_fn=get_frame,
            update_fn=self._slam_update,
            log_fn=self._slam_log_append,
            stop_flag=self._slam_stop,
        )
        
        # Update UI from main thread
        self.root.after(100, self._slam_finished)
    
    def _slam_update(self, d):
        if d["status"] == "ok":
            self.slam_stats["Fitness"].set(f"{d['fitness']:.3f}")
            self.slam_stats["RMSE"].set(f"{d.get('rmse',0):.4f}")
            self.slam_stats["ms/frame"].set(f"{d['ms']:.0f}")
        self.slam_stats["Map Pts"].set(f"{d['map_pts']}")
        self.slam_stats["Keyframes"].set(f"{d['kf']}")
        self.slam_stats["Good"].set(f"{d['good']}")
        self.slam_stats["Skip"].set(f"{d['skip']}")
    
    def _slam_finished(self):
        self.btn_slam.config(text="▶ Start SLAM")
        self.btn_open_map.config(state=tk.NORMAL)
        self._slam_log_append("SLAM finished!")
    
    def _open_final_map(self):
        if self._slam_output:
            fp = Path(self._slam_output) / "final_map.ply"
            if fp.exists():
                self._slam_log_append(f"Opening {fp}...")
                pcd = o3d.io.read_point_cloud(str(fp))
                coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
                o3d.visualization.draw_geometries([pcd, coord],
                    window_name="SLAM Map", width=1024, height=720)
            else:
                messagebox.showwarning("File", f"Not found: {fp}")
    
    # ---------- Record Tab ----------
    
    def _build_record_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Record")
        
        ctrl = ttk.LabelFrame(tab, text="Recording Controls")
        ctrl.pack(fill=tk.X, padx=5, pady=5)
        
        row = ttk.Frame(ctrl)
        row.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(row, text="Duration (s):").pack(side=tk.LEFT, padx=3)
        self.rec_dur_var = tk.StringVar(value="30")
        ttk.Entry(row, textvariable=self.rec_dur_var, width=5).pack(side=tk.LEFT, padx=3)
        
        ttk.Label(row, text="Output:").pack(side=tk.LEFT, padx=3)
        self.rec_out_var = tk.StringVar(value="recording")
        ttk.Entry(row, textvariable=self.rec_out_var, width=20).pack(side=tk.LEFT, padx=3)
        
        self.btn_rec = ttk.Button(tab, text="● Start Recording", command=self._toggle_record)
        self.btn_rec.pack(padx=5, pady=5, ipadx=10, ipady=5)
        
        self.rec_progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(tab, variable=self.rec_progress_var, maximum=100).pack(fill=tk.X, padx=5, pady=3)
        
        self.rec_status = tk.StringVar(value="Ready to record")
        ttk.Label(tab, textvariable=self.rec_status, font=("Monospace", 10, "bold")).pack(padx=5, pady=3)
        
        self.rec_log = tk.Text(tab, height=10, font=("Monospace", 9), state=tk.DISABLED)
        self.rec_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=3)
    
    def _rec_log_append(self, msg):
        self.rec_log.config(state=tk.NORMAL)
        self.rec_log.insert(tk.END, msg + "\n")
        self.rec_log.see(tk.END)
        self.rec_log.config(state=tk.DISABLED)
    
    def _toggle_record(self):
        if self._rec_thread and self._rec_thread.is_alive():
            self._rec_stop[0] = True
            self.btn_rec.config(text="Stopping...")
        else:
            self._start_record()
    
    def _start_record(self):
        if not self.camera.is_running():
            messagebox.showwarning("Camera", "Start the camera first")
            return
        
        self._rec_stop = [False]
        dur = int(self.rec_dur_var.get())
        out = self.rec_out_var.get()
        
        self._rec_thread = threading.Thread(target=self._run_record, args=(dur, out), daemon=True)
        self._rec_thread.start()
        self.btn_rec.config(text="■ Stop Recording")
        self._rec_log_append(f"Recording to {out}/ for {dur}s...")
    
    def _run_record(self, duration, output):
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        
        np.savez(str(out / "intrinsics.npz"),
                 fx=self.camera.fx, fy=self.camera.fy,
                 cx=self.camera.cx, cy=self.camera.cy, width=640, height=400)
        
        fc = 0
        start = time.time()
        
        while not self._rec_stop[0] and (time.time() - start) < duration:
            rgb = self.camera.latest_rgb
            dep = self.camera.latest_depth
            if rgb is None or dep is None:
                time.sleep(0.01)
                continue
            
            np.savez_compressed(str(out / f"frame_{fc:06d}.npz"),
                                rgb=rgb, depth=dep, timestamp=np.array([time.time()]))
            fc += 1
            
            elapsed = time.time() - start
            pct = min(100, elapsed / duration * 100)
            self.rec_progress_var.set(pct)
            self.rec_status.set(f"Recording: {fc} frames | {elapsed:.0f}s / {duration}s")
            
            if fc % 30 == 0:
                self._rec_log_append(f"  {fc} frames | {elapsed:.0f}s / {duration}s")
            
            time.sleep(0.03)
        
        self.rec_progress_var.set(100)
        self._rec_log_append(f"\nDone! {fc} frames saved to {output}/")
        self.rec_status.set(f"Complete: {fc} frames in {output}/")
        self.root.after(100, lambda: self.btn_rec.config(text="● Start Recording"))
    
    # ---------- Benchmark Tab ----------
    
    def _build_benchmark_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Benchmark")
        
        ctrl = ttk.LabelFrame(tab, text="Benchmark Controls")
        ctrl.pack(fill=tk.X, padx=5, pady=5)
        
        row = ttk.Frame(ctrl)
        row.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(row, text="Input:").pack(side=tk.LEFT, padx=3)
        self.bench_in_var = tk.StringVar(value="recording")
        ttk.Entry(row, textvariable=self.bench_in_var, width=20).pack(side=tk.LEFT, padx=3)
        ttk.Button(row, text="Browse...",
                   command=lambda: self.bench_in_var.set(
                       filedialog.askdirectory() or self.bench_in_var.get()
                   )).pack(side=tk.LEFT, padx=3)
        
        ttk.Label(row, text="Output:").pack(side=tk.LEFT, padx=3)
        self.bench_out_var = tk.StringVar(value="benchmark_results")
        ttk.Entry(row, textvariable=self.bench_out_var, width=20).pack(side=tk.LEFT, padx=3)
        
        # Algorithm checkboxes
        algo_lf = ttk.LabelFrame(tab, text="Algorithms")
        algo_lf.pack(fill=tk.X, padx=5, pady=3)
        
        algo_row = ttk.Frame(algo_lf)
        algo_row.pack(padx=5, pady=5)
        
        self.algo_checks = {}
        for a in ALGORITHMS:
            var = tk.BooleanVar(value=True)
            ttk.Checkbutton(algo_row, text=a, variable=var).pack(side=tk.LEFT, padx=8)
            self.algo_checks[a] = var
        
        self.btn_bench = ttk.Button(tab, text="▶ Run Benchmark", command=self._toggle_benchmark)
        self.btn_bench.pack(padx=5, pady=5, ipadx=10, ipady=5)
        
        self.bench_progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(tab, variable=self.bench_progress_var, maximum=100).pack(fill=tk.X, padx=5, pady=3)
        
        self.bench_log = tk.Text(tab, height=15, font=("Monospace", 9), state=tk.DISABLED)
        self.bench_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=3)
    
    def _bench_log_append(self, msg):
        self.bench_log.config(state=tk.NORMAL)
        self.bench_log.insert(tk.END, msg + "\n")
        self.bench_log.see(tk.END)
        self.bench_log.config(state=tk.DISABLED)
    
    def _toggle_benchmark(self):
        if self._bench_thread and self._bench_thread.is_alive():
            self._bench_stop[0] = True
            self.btn_bench.config(text="Stopping...")
        else:
            self._start_benchmark()
    
    def _start_benchmark(self):
        algos = [a for a, v in self.algo_checks.items() if v.get()]
        if not algos:
            messagebox.showwarning("", "Select at least one algorithm")
            return
        
        inp = self.bench_in_var.get()
        if not Path(inp).exists():
            messagebox.showwarning("", f"Input folder not found: {inp}")
            return
        
        self._bench_stop = [False]
        out = self.bench_out_var.get()
        
        self._bench_thread = threading.Thread(
            target=self._run_benchmark, args=(inp, out, algos), daemon=True)
        self._bench_thread.start()
        self.btn_bench.config(text="■ Stop")
    
    def _run_benchmark(self, inp_dir, out_dir, algos):
        import json
        
        inp = Path(inp_dir)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        # Load intrinsics
        ip = inp / "intrinsics.npz"
        if ip.exists():
            d = np.load(str(ip))
            fx, fy, cx, cy = float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"])
        else:
            fx, fy, cx, cy = 500., 500., 320., 200.
        
        # Load frames
        ffs = sorted(inp.glob("frame_*.npz"))
        self._bench_log_append(f"Loading {len(ffs)} frames...")
        frames = []
        for ff in ffs:
            d = np.load(str(ff))
            frames.append((d["rgb"], d["depth"]))
        self._bench_log_append(f"Loaded {len(frames)} frames\n")
        
        all_metrics = {}
        
        for ai, aname in enumerate(algos):
            if self._bench_stop[0]:
                break
            
            self._bench_log_append(f"{'='*50}")
            self._bench_log_append(f"Running: {aname} ({ai+1}/{len(algos)})")
            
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
                    gmap = o3d.geometry.PointCloud(pf); kf = 1
                    continue
                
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
                    if fitness > 0.15: prev = pcd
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
                    pct = ((ai + (i+1)/len(frames)) / len(algos)) * 100
                    self.bench_progress_var.set(pct)
                    self._bench_log_append(
                        f"  Frame {i+1}/{len(frames)} | fit={fitness:.3f} | {el*1000:.0f}ms")
            
            # Save map
            if len(gmap.points) > 0:
                gmap = gmap.voxel_down_sample(0.01)
            ad = out / aname; ad.mkdir(exist_ok=True)
            if len(gmap.points) > 0:
                o3d.io.write_point_cloud(str(ad / "map.ply"), gmap)
            
            total = good + skip
            td = np.sum(np.linalg.norm(np.diff([p[:3,3] for p in poses], axis=0), axis=1)) if len(poses) > 1 else 0
            m = {
                "good": good, "skip": skip,
                "quality": f"{100*good/max(total,1):.0f}%",
                "kf": kf, "map_pts": len(gmap.points),
                "avg_fitness": float(np.mean(fits)) if fits else 0,
                "avg_rmse": float(np.mean(rmses)) if rmses else 0,
                "avg_ms": float(np.mean(reg_times)*1000) if reg_times else 0,
                "traj_m": float(td),
            }
            all_metrics[aname] = m
            
            self._bench_log_append(
                f"  Done: fit={m['avg_fitness']:.3f} | {m['avg_ms']:.0f}ms | "
                f"map={m['map_pts']} | quality={m['quality']}")
            
            if ai < len(algos) - 1:
                self._bench_log_append("  Cooldown 3s...")
                time.sleep(3)
        
        # Report
        self._bench_log_append(f"\n{'='*70}")
        self._bench_log_append(f"{'Algorithm':<15} {'Fitness':>8} {'RMSE':>8} {'ms/frm':>8} {'Quality':>8} {'Map':>9} {'Traj(m)':>8}")
        self._bench_log_append("-" * 70)
        for n in algos:
            m = all_metrics.get(n, {})
            if not m: continue
            self._bench_log_append(
                f"{n:<15} {m['avg_fitness']:>8.3f} {m['avg_rmse']:>8.4f} "
                f"{m['avg_ms']:>8.1f} {m['quality']:>8} {m['map_pts']:>9} {m['traj_m']:>8.3f}")
        self._bench_log_append(f"{'='*70}")
        
        with open(str(out / "report.json"), "w") as f:
            json.dump(all_metrics, f, indent=2)
        
        self._bench_log_append(f"\nReport: {out}/report.json")
        self._bench_log_append(f"Maps: {out}/<algo>/map.ply")
        
        self.bench_progress_var.set(100)
        self.root.after(100, lambda: self.btn_bench.config(text="▶ Run Benchmark"))
    
    # ---------- Viewer Tab ----------
    
    def _build_viewer_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Viewer")
        
        btn_frame = ttk.Frame(tab)
        btn_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(btn_frame, text="Open .ply File", command=self._open_ply).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Open Benchmark Folder", command=self._open_bench_folder).pack(side=tk.LEFT, padx=5)
        
        self.viewer_log = tk.Text(tab, height=15, font=("Monospace", 9), state=tk.DISABLED)
        self.viewer_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    def _viewer_log_append(self, msg):
        self.viewer_log.config(state=tk.NORMAL)
        self.viewer_log.insert(tk.END, msg + "\n")
        self.viewer_log.see(tk.END)
        self.viewer_log.config(state=tk.DISABLED)
    
    def _open_ply(self):
        f = filedialog.askopenfilename(filetypes=[("PLY files", "*.ply"), ("All", "*.*")])
        if f:
            self._viewer_log_append(f"Loading {f}...")
            pcd = o3d.io.read_point_cloud(f)
            self._viewer_log_append(f"  {len(pcd.points)} points")
            coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
            o3d.visualization.draw_geometries([pcd, coord],
                window_name=Path(f).name, width=1024, height=720)
    
    def _open_bench_folder(self):
        d = filedialog.askdirectory()
        if not d:
            return
        
        plys = list(Path(d).rglob("map.ply"))
        if not plys:
            messagebox.showwarning("", "No map.ply files found")
            return
        
        self._viewer_log_append(f"Found {len(plys)} maps in {Path(d).name}/")
        
        for ply in sorted(plys):
            pcd = o3d.io.read_point_cloud(str(ply))
            self._viewer_log_append(f"  {ply.parent.name}: {len(pcd.points)} points")
        
        self._viewer_log_append(f"\nOpening maps one by one...")
        for ply in sorted(plys):
            self._viewer_log_append(f"  Viewing: {ply.parent.name}")
            pcd = o3d.io.read_point_cloud(str(ply))
            coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
            o3d.visualization.draw_geometries([pcd, coord],
                window_name=ply.parent.name, width=1024, height=720)
    
    # ---------- UI Update Loop ----------
    
    def _update_ui(self):
        """Periodic UI update — refresh camera images."""
        if self.camera.is_running() and self.camera.latest_rgb is not None:
            # Update RGB
            rgb = self.camera.latest_rgb
            img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (400, 250))
            photo = ImageTk.PhotoImage(Image.fromarray(img))
            self.rgb_label.config(image=photo, text="")
            self._rgb_photo = photo
            
            # Update Depth
            dep = self.camera.latest_depth
            dv = cv2.normalize(dep, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            dc = cv2.applyColorMap(dv, cv2.COLORMAP_JET)
            dc[dep == 0] = [0, 0, 0]
            dc = cv2.cvtColor(dc, cv2.COLOR_BGR2RGB)
            dc = cv2.resize(dc, (400, 250))
            photo_d = ImageTk.PhotoImage(Image.fromarray(dc))
            self.depth_label.config(image=photo_d, text="")
            self._depth_photo = photo_d
            
            # Update info
            self.cam_status.set(f"Camera: {self.camera.fps:.1f} FPS | Frame {self.camera.frame_count}")
            if self.camera.fx > 0:
                self.intr_var.set(f"fx={self.camera.fx:.1f}  fy={self.camera.fy:.1f}  "
                                 f"cx={self.camera.cx:.1f}  cy={self.camera.cy:.1f}")
            v = dep[dep > 0]
            if len(v) > 0:
                self.depth_var.set(f"Depth: {v.min()/1000:.2f}–{v.max()/1000:.2f}m (avg {v.mean()/1000:.2f}m)")
        
        self.root.after(100, self._update_ui)  # 10 FPS UI update
    
    def _on_close(self):
        self.camera.stop()
        if self._slam_thread:
            self._slam_stop[0] = True
        if self._rec_thread:
            self._rec_stop[0] = True
        if self._bench_thread:
            self._bench_stop[0] = True
        self.root.destroy()


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    root = tk.Tk()
    app = SlamGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
