#!/usr/bin/env python3
"""
SLAM Benchmark Suite — Unified System
=======================================
Three modes:
  1. SLAM:      Live SLAM with algorithm choice, auto-save, viewer
  2. RECORD:    Record RGB-D feed for benchmark replay
  3. BENCHMARK: Run all algorithms on recorded data, compare

Usage:
  python slam.py slam --algo icp --max-frames 300
  python slam.py slam --algo gicp --voxel 0.01
  python slam.py record --duration 30 --output recording1
  python slam.py benchmark --input recording1
  python slam.py benchmark --input recording1 --algos icp fpfh_ransac

Tested on: Jetson Nano 8GB + OAK-D S2 + DepthAI v3.5
"""

import sys
import argparse
import time
import signal
import json
import numpy as np
from pathlib import Path

import depthai as dai
import cv2
import open3d as o3d


# ============================================================
# POINT CLOUD HELPERS
# ============================================================

def frame_to_pcd_reg(rgb_bgr, depth_mm, fx, fy, cx, cy,
                      voxel_size=0.05, max_points=15000):
    """Coarse point cloud for registration (fast)."""
    h, w = depth_mm.shape
    depth_m = depth_mm.astype(np.float32) / 1000.0
    valid = (depth_m > 0.3) & (depth_m < 3.5)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m[valid].astype(np.float64)
    x = (u[valid].astype(np.float64) - cx) * z / fx
    y = (v[valid].astype(np.float64) - cy) * z / fy
    points = np.stack([x, y, z], axis=-1)
    colors = rgb_bgr[valid][:, ::-1].astype(np.float64) / 255.0
    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        points, colors = points[idx], colors[idx]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*3, max_nn=20))
    return pcd


def frame_to_pcd_map(rgb_bgr, depth_mm, fx, fy, cx, cy,
                      voxel_size=0.01, max_points=50000):
    """Fine point cloud for map building (detailed)."""
    h, w = depth_mm.shape
    depth_m = depth_mm.astype(np.float32) / 1000.0
    valid = (depth_m > 0.3) & (depth_m < 3.5)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m[valid].astype(np.float64)
    x = (u[valid].astype(np.float64) - cx) * z / fx
    y = (v[valid].astype(np.float64) - cy) * z / fy
    points = np.stack([x, y, z], axis=-1)
    colors = rgb_bgr[valid][:, ::-1].astype(np.float64) / 255.0
    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        points, colors = points[idx], colors[idx]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    pcd = pcd.voxel_down_sample(voxel_size)
    return pcd


# ============================================================
# REGISTRATION ALGORITHMS
# ============================================================

def reg_icp(src, tgt, init=None):
    """Multi-scale Point-to-Plane ICP."""
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_icp(
        src, tgt, 0.20, init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    r = o3d.pipelines.registration.registration_icp(
        src, tgt, 0.08, r.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return r

def reg_gicp(src, tgt, init=None):
    """Multi-scale Generalized ICP."""
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_generalized_icp(
        src, tgt, 0.20, init,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    r = o3d.pipelines.registration.registration_generalized_icp(
        src, tgt, 0.08, r.transformation,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return r

def reg_colored_icp(src, tgt, init=None):
    """Color-aware ICP — uses both geometry and RGB."""
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_colored_icp(
        src, tgt, 0.05, init,
        o3d.pipelines.registration.TransformationEstimationForColoredICP(0.968),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    r = o3d.pipelines.registration.registration_colored_icp(
        src, tgt, 0.02, r.transformation,
        o3d.pipelines.registration.TransformationEstimationForColoredICP(0.968),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return r

def reg_ndt(src, tgt, init=None):
    """NDT-inspired multi-scale ICP (coarse→medium→fine)."""
    if init is None: init = np.eye(4)
    current = init
    for max_corr in [0.30, 0.15, 0.06]:
        r = o3d.pipelines.registration.registration_icp(
            src, tgt, max_corr, current,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20))
        current = r.transformation
    return r

def _compute_fpfh(pcd, voxel_size=0.05):
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*5, max_nn=100))

def reg_fpfh_ransac(src, tgt, init=None):
    """FPFH + RANSAC global registration → ICP refinement."""
    voxel_size = 0.05
    src_fpfh = _compute_fpfh(src, voxel_size)
    tgt_fpfh = _compute_fpfh(tgt, voxel_size)
    dist = voxel_size * 1.5
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src, tgt, src_fpfh, tgt_fpfh,
        mutual_filter=True, max_correspondence_distance=dist,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist)],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    refined = o3d.pipelines.registration.registration_icp(
        src, tgt, 0.08, result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return refined

ALGORITHMS = {
    "icp":         reg_icp,
    "gicp":        reg_gicp,
    "colored_icp": reg_colored_icp,
    "ndt":         reg_ndt,
    "fpfh_ransac": reg_fpfh_ransac,
}


# ============================================================
# CAMERA (DepthAI v3)
# ============================================================

def build_camera_pipeline():
    """Build OAK-D S2 pipeline using DepthAI v3 API."""
    WIDTH, HEIGHT = 640, 400
    pipeline = dai.Pipeline()
    camRgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left_c = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right_c = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    rgbOut = camRgb.requestOutput((WIDTH, HEIGHT), type=dai.ImgFrame.Type.BGR888p)
    leftOut = left_c.requestFullResolutionOutput()
    rightOut = right_c.requestFullResolutionOutput()
    stereo = pipeline.create(dai.node.StereoDepth)
    leftOut.link(stereo.left)
    rightOut.link(stereo.right)
    stereo.setRectification(True)
    stereo.setLeftRightCheck(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setOutputSize(WIDTH, HEIGHT)
    rgbQueue = rgbOut.createOutputQueue()
    depthQueue = stereo.depth.createOutputQueue()
    return pipeline, rgbQueue, depthQueue, WIDTH, HEIGHT


def get_intrinsics(pipeline, width, height):
    calib = pipeline.getDefaultDevice().readCalibration()
    try:
        K = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, width, height)
        return K[0][0], K[1][1], K[0][2], K[1][2]
    except:
        return 500.0, 500.0, width/2, height/2


def save_trajectory(poses, filepath):
    from scipy.spatial.transform import Rotation
    with open(filepath, 'w') as f:
        for i, pose in enumerate(poses):
            tx, ty, tz = pose[:3, 3]
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            f.write(f"{float(i):.1f} {tx:.6f} {ty:.6f} {tz:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


# ============================================================
# SYSTEM 1: LIVE SLAM
# ============================================================

def cmd_slam(args):
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    VOXEL = args.voxel
    MAP_MAX = 1000000
    MAP_VOXEL = VOXEL
    MIN_FITNESS = 0.4
    KF_MOTION = 0.015
    MAX_MOTION = 0.15
    register_fn = ALGORITHMS[args.algo]
    
    print(f"\n{'='*60}")
    print(f"  SLAM — {args.algo} | voxel={VOXEL}m")
    print(f"  Move camera SLOWLY (~2-3 cm/s)")
    print(f"{'='*60}\n")
    
    pipeline, rgbQueue, depthQueue, W, H = build_camera_pipeline()
    
    global_map = o3d.geometry.PointCloud()
    poses = []
    current_pose = np.eye(4)
    prev_pcd = None
    prev_transform = np.eye(4)
    raw_count = proc_count = kf_count = good_count = skip_count = 0
    last_save = time.time()
    save_n = 0
    running = True
    recent_fitness = []
    
    def sig(s, f):
        nonlocal running; running = False
    signal.signal(signal.SIGINT, sig)
    
    with pipeline:
        pipeline.start()
        fx, fy, cx, cy = get_intrinsics(pipeline, W, H)
        print(f"  Intrinsics: fx={fx:.0f} fy={fy:.0f}")
        
        while pipeline.isRunning() and running:
            if args.max_frames and proc_count >= args.max_frames:
                break
            
            rgb_msg = rgbQueue.tryGet()
            depth_msg = depthQueue.tryGet()
            if rgb_msg is None or depth_msg is None:
                time.sleep(0.001); continue
            
            rgb = rgb_msg.getCvFrame()
            depth_raw = depth_msg.getFrame()
            raw_count += 1
            
            if raw_count <= 20:
                cv2.putText(rgb, f"Settling {raw_count}/20", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                cv2.imshow("SLAM", rgb); cv2.waitKey(1); continue
            
            t0 = time.perf_counter()
            pcd_reg = frame_to_pcd_reg(rgb, depth_raw, fx, fy, cx, cy, voxel_size=0.05)
            if len(pcd_reg.points) < 200: continue
            proc_count += 1
            
            if prev_pcd is None:
                prev_pcd = pcd_reg
                current_pose = np.eye(4)
                poses.append(current_pose.copy())
                pcd_fine = frame_to_pcd_map(rgb, depth_raw, fx, fy, cx, cy, voxel_size=VOXEL)
                global_map = o3d.geometry.PointCloud(pcd_fine)
                kf_count = 1; continue
            
            try:
                result = register_fn(pcd_reg, prev_pcd, init=prev_transform)
            except: continue
            
            ms = (time.perf_counter() - t0) * 1000
            fitness = result.fitness
            transform = np.array(result.transformation)
            motion = np.linalg.norm(transform[:3, 3])
            recent_fitness.append(fitness)
            if len(recent_fitness) > 20: recent_fitness.pop(0)
            
            if fitness < MIN_FITNESS or motion > MAX_MOTION:
                skip_count += 1
                if fitness > 0.2: prev_pcd = pcd_reg
                display = rgb.copy()
                cv2.putText(display, "SLOW DOWN!", (W//2-80, H//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                cv2.imshow("SLAM", display)
                if cv2.waitKey(1) & 0xFF == ord('q'): break
                continue
            
            good_count += 1
            current_pose = current_pose @ transform
            poses.append(current_pose.copy())
            prev_pcd = pcd_reg
            prev_transform = transform
            
            if motion > KF_MOTION and ms < 800:
                pcd_fine = frame_to_pcd_map(rgb, depth_raw, fx, fy, cx, cy, voxel_size=VOXEL)
                pcd_fine.transform(current_pose)
                global_map += pcd_fine
                kf_count += 1
                if len(global_map.points) > MAP_MAX:
                    global_map = global_map.voxel_down_sample(MAP_VOXEL * 1.5)
                elif kf_count % 8 == 0:
                    global_map = global_map.voxel_down_sample(MAP_VOXEL)
            elif motion > KF_MOTION:
                pcd_w = o3d.geometry.PointCloud(pcd_reg)
                pcd_w.transform(current_pose)
                global_map += pcd_w; kf_count += 1
            
            if (time.time() - last_save) >= 30:
                sp = output_dir / f"map_{save_n:04d}.ply"
                o3d.io.write_point_cloud(str(sp), global_map)
                save_n += 1; last_save = time.time()
                print(f"  [SAVED] {sp} ({len(global_map.points)} pts)")
            
            # HUD
            display = rgb.copy()
            pos = current_pose[:3, 3]
            col = (0,255,0) if fitness > 0.8 else (0,200,200) if fitness > 0.6 else (0,100,255)
            q_label = "GREAT" if fitness > 0.8 else "GOOD" if fitness > 0.6 else "OK"
            cv2.putText(display, q_label, (W-80,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            cv2.putText(display, f"F:{fitness:.2f} {ms:.0f}ms Map:{len(global_map.points)} KF:{kf_count}",
                        (10,22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
            cv2.putText(display, f"[{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}] skip:{skip_count}",
                        (10,42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1)
            if np.mean(recent_fitness) < 0.5 and len(recent_fitness) > 5:
                cv2.putText(display, "SLOW DOWN!", (W//2-60, H-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            if len(poses) > 2:
                traj = np.array([p[:3,3] for p in poses[-80:]])
                tmn, tmx = traj[:,[0,2]].min(0), traj[:,[0,2]].max(0)
                tr = np.maximum(tmx-tmn, 0.01)
                tn = (traj[:,[0,2]]-tmn)/tr
                ox, oy = W-85, 50
                cv2.rectangle(display, (ox,oy), (ox+80,oy+80), (30,30,30), -1)
                for j in range(1,len(tn)):
                    p1 = (int(ox+tn[j-1,0]*70+5), int(oy+tn[j-1,1]*70+5))
                    p2 = (int(ox+tn[j,0]*70+5), int(oy+tn[j,1]*70+5))
                    cv2.line(display, p1, p2, (0,0,255), 1)
                cv2.circle(display, (int(ox+tn[-1,0]*70+5), int(oy+tn[-1,1]*70+5)), 3, (0,255,0), -1)
            cv2.imshow("SLAM", display)
            if proc_count % 15 == 0:
                print(f"  #{proc_count:4d} fit={fitness:.3f} map={len(global_map.points):6d} "
                      f"kf={kf_count:3d} {ms:.0f}ms [{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}]")
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        
        if pipeline.isRunning(): pipeline.stop()
    cv2.destroyAllWindows()
    
    # Save final
    if len(global_map.points) > 0:
        fp = output_dir / "final_map.ply"
        o3d.io.write_point_cloud(str(fp), global_map)
        print(f"\n  Map: {fp} ({len(global_map.points)} pts)")
    if poses:
        save_trajectory(poses, str(output_dir / "trajectory.txt"))
    
    total = good_count + skip_count
    print(f"\n{'='*60}")
    print(f"  SLAM Complete — {args.algo}")
    print(f"  Processed: {proc_count} | Good: {good_count} | Skip: {skip_count}")
    if total > 0: print(f"  Quality: {100*good_count/total:.0f}%")
    print(f"  Keyframes: {kf_count} | Map: {len(global_map.points)} pts")
    if len(poses) > 1:
        dist = np.sum(np.linalg.norm(np.diff([p[:3,3] for p in poses], axis=0), axis=1))
        print(f"  Distance: {dist:.3f}m")
    print(f"  Output: {output_dir}/")
    print(f"{'='*60}")
    
    if len(global_map.points) > 100:
        try:
            if input("\nOpen viewer? [y/n]: ").strip().lower() == 'y':
                geoms = [global_map, o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)]
                if len(poses) > 1:
                    ls = o3d.geometry.LineSet()
                    ls.points = o3d.utility.Vector3dVector([p[:3,3] for p in poses])
                    ls.lines = o3d.utility.Vector2iVector([[i,i+1] for i in range(len(poses)-1)])
                    ls.colors = o3d.utility.Vector3dVector([[1,0,0]]*(len(poses)-1))
                    geoms.append(ls)
                o3d.visualization.draw_geometries(geoms, window_name="SLAM Map", width=1024, height=720)
        except (EOFError, KeyboardInterrupt): pass


# ============================================================
# SYSTEM 2: RECORD
# ============================================================

def cmd_record(args):
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*50}")
    print(f"  Record RGB-D Feed — {args.duration}s")
    print(f"  Output: {output_dir}/")
    print(f"{'='*50}\n")
    
    pipeline, rgbQueue, depthQueue, W, H = build_camera_pipeline()
    running = True
    def sig(s,f):
        nonlocal running; running = False
    signal.signal(signal.SIGINT, sig)
    
    frame_count = 0
    
    with pipeline:
        pipeline.start()
        fx, fy, cx, cy = get_intrinsics(pipeline, W, H)
        np.savez(str(output_dir / "intrinsics.npz"), fx=fx, fy=fy, cx=cx, cy=cy, width=W, height=H)
        
        # Settle
        settle = 0
        while pipeline.isRunning() and settle < 20:
            if rgbQueue.tryGet(): depthQueue.tryGet(); settle += 1
        
        print("  Recording... move camera slowly!\n")
        start = time.time()
        
        while pipeline.isRunning() and running:
            elapsed = time.time() - start
            if elapsed >= args.duration: break
            
            rgb_msg = rgbQueue.tryGet()
            depth_msg = depthQueue.tryGet()
            if rgb_msg is None or depth_msg is None:
                time.sleep(0.001); continue
            
            rgb = rgb_msg.getCvFrame()
            depth = depth_msg.getFrame()
            np.savez_compressed(str(output_dir / f"frame_{frame_count:06d}.npz"),
                                rgb=rgb, depth=depth, timestamp=np.array([time.time()]))
            frame_count += 1
            
            cv2.putText(rgb, f"REC {frame_count} | {args.duration-elapsed:.0f}s left",
                        (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            cv2.circle(rgb, (W-20,20), 8, (0,0,255), -1)
            cv2.imshow("Recording", rgb)
            if frame_count % 30 == 0:
                print(f"  {frame_count} frames | {elapsed:.0f}s / {args.duration}s")
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        
        if pipeline.isRunning(): pipeline.stop()
    cv2.destroyAllWindows()
    
    dur = time.time() - start
    print(f"\n{'='*50}")
    print(f"  Done: {frame_count} frames in {dur:.1f}s ({frame_count/dur:.1f} FPS)")
    print(f"  Output: {output_dir}/")
    print(f"{'='*50}")
    print(f"\nNext: python slam.py benchmark --input {output_dir}")


# ============================================================
# SYSTEM 3: BENCHMARK
# ============================================================

def run_single_benchmark(algo_name, algo_fn, frames, fx, fy, cx, cy, output_dir):
    print(f"\n  {'='*50}")
    print(f"  Running: {algo_name}")
    print(f"  {'='*50}")
    
    poses = [np.eye(4)]; current_pose = np.eye(4)
    prev_pcd = None; global_map = o3d.geometry.PointCloud()
    reg_times = []; fitnesses = []; rmses = []
    good = skip = kf = 0
    MAP_MAX = 600000; MAP_VOXEL = 0.01
    
    for i, (rgb, depth) in enumerate(frames):
        pcd = frame_to_pcd_reg(rgb, depth, fx, fy, cx, cy)
        if len(pcd.points) < 200: continue
        if prev_pcd is None:
            prev_pcd = pcd
            pcd_fine = frame_to_pcd_map(rgb, depth, fx, fy, cx, cy)
            global_map = o3d.geometry.PointCloud(pcd_fine); kf = 1; continue
        
        t0 = time.perf_counter()
        try: result = algo_fn(pcd, prev_pcd)
        except: continue
        elapsed = time.perf_counter() - t0
        reg_times.append(elapsed)
        
        fitness = result.fitness
        transform = np.array(result.transformation)
        motion = np.linalg.norm(transform[:3, 3])
        
        if fitness < 0.3 or motion > 0.2:
            skip += 1
            if fitness > 0.15: prev_pcd = pcd
            continue
        
        good += 1; fitnesses.append(fitness); rmses.append(result.inlier_rmse)
        current_pose = current_pose @ transform
        poses.append(current_pose.copy()); prev_pcd = pcd
        
        if motion > 0.015:
            pcd_fine = frame_to_pcd_map(rgb, depth, fx, fy, cx, cy)
            pcd_fine.transform(current_pose); global_map += pcd_fine; kf += 1
            if len(global_map.points) > MAP_MAX:
                global_map = global_map.voxel_down_sample(MAP_VOXEL * 1.5)
            elif kf % 8 == 0:
                global_map = global_map.voxel_down_sample(MAP_VOXEL)
        
        if (i+1) % 30 == 0:
            print(f"    Frame {i+1}/{len(frames)} | fit={fitness:.3f} | {elapsed*1000:.0f}ms")
    
    if len(global_map.points) > 0:
        global_map = global_map.voxel_down_sample(MAP_VOXEL)
    
    algo_dir = output_dir / algo_name; algo_dir.mkdir(exist_ok=True)
    if len(global_map.points) > 0:
        o3d.io.write_point_cloud(str(algo_dir / "map.ply"), global_map)
    if len(poses) > 1:
        np.save(str(algo_dir / "trajectory.npy"), np.array(poses))
    
    total = good + skip
    traj_dist = np.sum(np.linalg.norm(np.diff([p[:3,3] for p in poses], axis=0), axis=1)) if len(poses) > 1 else 0
    
    metrics = {
        "algorithm": algo_name, "good_frames": good, "skipped": skip,
        "quality": f"{100*good/max(total,1):.0f}%", "keyframes": kf,
        "map_points": len(global_map.points),
        "avg_fitness": float(np.mean(fitnesses)) if fitnesses else 0,
        "avg_rmse": float(np.mean(rmses)) if rmses else 0,
        "avg_ms": float(np.mean(reg_times)*1000) if reg_times else 0,
        "median_ms": float(np.median(reg_times)*1000) if reg_times else 0,
        "trajectory_m": float(traj_dist), "poses": len(poses),
    }
    with open(str(algo_dir / "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"    Done: fit={metrics['avg_fitness']:.3f} | {metrics['avg_ms']:.0f}ms | "
          f"map={metrics['map_points']} | quality={metrics['quality']}")
    return metrics


def cmd_benchmark(args):
    input_dir = Path(args.input)
    output_dir = Path(args.output) if args.output else Path(f"benchmark_{input_dir.name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    algo_names = args.algos or list(ALGORITHMS.keys())
    
    # Load intrinsics
    ip = input_dir / "intrinsics.npz"
    if ip.exists():
        d = np.load(str(ip))
        fx, fy, cx, cy = float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"])
    else:
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 200.0
    
    frame_files = sorted(input_dir.glob("frame_*.npz"))
    if not frame_files:
        print(f"No frames in {input_dir}/"); sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"  Benchmark — {len(frame_files)} frames")
    print(f"  Algorithms: {', '.join(algo_names)}")
    print(f"{'='*60}")
    
    print(f"\n  Loading frames...")
    frames = []
    for ff in frame_files:
        d = np.load(str(ff)); frames.append((d["rgb"], d["depth"]))
    print(f"  Loaded {len(frames)} frames")
    
    all_metrics = {}
    for i, name in enumerate(algo_names):
        if i > 0: print(f"\n  Cooldown {args.cooldown}s..."); time.sleep(args.cooldown)
        all_metrics[name] = run_single_benchmark(
            name, ALGORITHMS[name], frames, fx, fy, cx, cy, output_dir)
    
    # Report
    print(f"\n\n{'='*90}")
    print(f"  BENCHMARK COMPARISON")
    print(f"{'='*90}")
    hdr = f"{'Algorithm':<15} {'Fitness':>8} {'RMSE':>8} {'ms/frm':>8} {'Quality':>8} {'Map':>9} {'Traj(m)':>8}"
    print(hdr); print("-"*len(hdr))
    for n in algo_names:
        m = all_metrics.get(n, {})
        if not m: print(f"{n:<15} FAILED"); continue
        print(f"{n:<15} {m['avg_fitness']:>8.3f} {m['avg_rmse']:>8.4f} "
              f"{m['avg_ms']:>8.1f} {m['quality']:>8} {m['map_points']:>9} {m['trajectory_m']:>8.3f}")
    print(f"{'='*90}")
    
    valid = {k:v for k,v in all_metrics.items() if v.get("avg_fitness",0) > 0.01}
    if valid:
        print(f"\n  Best fitness: {max(valid, key=lambda k: valid[k]['avg_fitness'])}")
        print(f"  Fastest:      {min(valid, key=lambda k: valid[k]['avg_ms'])}")
    
    with open(str(output_dir / "report.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n  Report: {output_dir}/report.json")
    print(f"  Maps:   {output_dir}/<algo>/map.ply")
    
    # View commands
    print(f"\n  View maps:")
    for n in algo_names:
        mp = output_dir / n / "map.ply"
        if mp.exists():
            print(f"    python3 -c \"import open3d as o3d; "
                  f"o3d.visualization.draw_geometries([o3d.io.read_point_cloud('{mp}')])\"")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="SLAM Benchmark Suite — OAK-D S2 + Jetson Nano",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", help="System to run")
    
    # SLAM
    p_slam = sub.add_parser("slam", help="Live SLAM with chosen algorithm")
    p_slam.add_argument("--algo", choices=list(ALGORITHMS.keys()), default="icp")
    p_slam.add_argument("--max-frames", type=int, default=None)
    p_slam.add_argument("--voxel", type=float, default=0.01, help="Map voxel size (default: 0.01)")
    p_slam.add_argument("--output", default="slam_output")
    
    # RECORD
    p_rec = sub.add_parser("record", help="Record RGB-D feed for benchmarking")
    p_rec.add_argument("--duration", type=int, default=30)
    p_rec.add_argument("--output", "-o", default="recording")
    
    # BENCHMARK
    p_bench = sub.add_parser("benchmark", help="Run all algorithms on recorded data")
    p_bench.add_argument("--input", "-i", required=True)
    p_bench.add_argument("--output", "-o", default=None)
    p_bench.add_argument("--algos", nargs="+", choices=list(ALGORITHMS.keys()), default=None)
    p_bench.add_argument("--cooldown", type=int, default=3)
    
    args = parser.parse_args()
    
    if args.command == "slam":
        cmd_slam(args)
    elif args.command == "record":
        cmd_record(args)
    elif args.command == "benchmark":
        cmd_benchmark(args)
    else:
        parser.print_help()
        print(f"\nAvailable algorithms: {', '.join(ALGORITHMS.keys())}")
        print(f"\nExamples:")
        print(f"  python slam.py slam --algo icp --max-frames 300")
        print(f"  python slam.py record --duration 30 --output my_recording")
        print(f"  python slam.py benchmark --input my_recording")


if __name__ == "__main__":
    main()
