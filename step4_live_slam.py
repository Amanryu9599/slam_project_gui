#!/usr/bin/env python3
"""
Step 4: Live SLAM v3 (Jetson Nano — quality focused)
======================================================
Key changes from v2:
  - Process EVERY frame (not every 3rd) but with only 5k points
  - Stricter fitness threshold (0.4 not 0.15)
  - Warns you on-screen when moving too fast
  - Better keyframe selection
  - Voxel 0.05m default

Usage:
    python step4_live_slam.py
    python step4_live_slam.py --algo gicp --max-frames 300
    
TIP: Move the camera SLOWLY. Like 2-3 cm per second.
     Smooth, steady motion. No jerky movements.
"""

import sys
import argparse
import time
import signal
import numpy as np
from pathlib import Path

import depthai as dai
import cv2
import open3d as o3d


def frame_to_pcd_for_registration(rgb_bgr, depth_mm, fx, fy, cx, cy,
                                    voxel_size=0.05, max_points=15000):
    """Coarse cloud for fast ICP registration."""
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
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 3, max_nn=20
        )
    )
    return pcd


def frame_to_pcd_for_map(rgb_bgr, depth_mm, fx, fy, cx, cy,
                          voxel_size=0.01, max_points=50000):
    """Fine cloud for detailed map building — 1.5cm voxels."""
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


def register_icp(source, target, init=None):
    """Multi-scale ICP: coarse pass then fine pass."""
    if init is None:
        init = np.eye(4)
    # Coarse pass — wide search, gets close
    result = o3d.pipelines.registration.registration_icp(
        source, target, 0.20, init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )
    # Fine pass — tight search, refines
    result = o3d.pipelines.registration.registration_icp(
        source, target, 0.08, result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )
    return result

def register_gicp(source, target, init=None):
    """Multi-scale GICP."""
    if init is None:
        init = np.eye(4)
    result = o3d.pipelines.registration.registration_generalized_icp(
        source, target, 0.20, init,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )
    result = o3d.pipelines.registration.registration_generalized_icp(
        source, target, 0.08, result.transformation,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )
    return result

ALGOS = {"icp": register_icp, "gicp": register_gicp}


def save_trajectory(poses, filepath):
    from scipy.spatial.transform import Rotation
    with open(filepath, 'w') as f:
        for i, pose in enumerate(poses):
            tx, ty, tz = pose[:3, 3]
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            f.write(f"{float(i):.1f} {tx:.6f} {ty:.6f} {tz:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGOS.keys()), default="icp")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--voxel", type=float, default=0.05)
    parser.add_argument("--output", type=str, default="slam_output")
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    VOXEL = args.voxel
    MAP_MAX = 1000000      # 1M points
    MAP_VOXEL = 0.01       # Map downsample voxel (1cm)
    MIN_FITNESS = 0.4      # Stricter — reject bad registrations
    KF_MOTION = 0.015      # 1.5cm min movement for keyframe
    MAX_MOTION = 0.15      # 15cm max — if more, something is wrong
    register_fn = ALGOS[args.algo]
    
    print(f"\n{'='*60}")
    print(f"  Step 4: Live SLAM v3")
    print(f"  Algo: {args.algo} | Voxel: {VOXEL}m")
    print(f"  ")
    print(f"  >>> IMPORTANT: Move camera VERY SLOWLY <<<")
    print(f"  >>> ~2-3 cm per second, smooth steady motion <<<")
    print(f"{'='*60}\n")
    
    # ---- Camera ----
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
    
    # ---- State ----
    global_map = o3d.geometry.PointCloud()
    poses = []
    current_pose = np.eye(4)
    prev_pcd = None
    
    raw_count = 0
    proc_count = 0
    kf_count = 0
    skip_count = 0
    good_count = 0
    last_save = time.time()
    save_n = 0
    running = True
    
    # For motion warning
    recent_fitness = []
    
    def sig(s, f):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, sig)
    
    print("Press 'q' to stop\n")
    
    with pipeline:
        pipeline.start()
        
        calib = pipeline.getDefaultDevice().readCalibration()
        try:
            K = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, WIDTH, HEIGHT)
            fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
        except:
            fx, fy, cx, cy = 500.0, 500.0, WIDTH/2, HEIGHT/2
        
        print(f"  Settling auto-exposure...")
        
        while pipeline.isRunning() and running:
            if args.max_frames and proc_count >= args.max_frames:
                break
            
            rgb_msg = rgbQueue.tryGet()
            depth_msg = depthQueue.tryGet()
            
            if rgb_msg is None or depth_msg is None:
                time.sleep(0.001)
                continue
            
            rgb = rgb_msg.getCvFrame()
            depth_raw = depth_msg.getFrame()
            raw_count += 1
            
            # Settle
            if raw_count <= 20:
                cv2.putText(rgb, f"Settling {raw_count}/20", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("SLAM", rgb)
                cv2.waitKey(1)
                continue
            
            if raw_count == 21:
                print("  Ready! Move camera VERY SLOWLY.\n")
            
            # ---- Process every frame ----
            t0 = time.perf_counter()
            
            # Coarse cloud for registration (fast)
            pcd_reg = frame_to_pcd_for_registration(rgb, depth_raw, fx, fy, cx, cy,
                                                      voxel_size=VOXEL)
            
            if len(pcd_reg.points) < 200:
                continue
            
            proc_count += 1
            
            # First frame
            if prev_pcd is None:
                prev_pcd = pcd_reg
                current_pose = np.eye(4)
                poses.append(current_pose.copy())
                # Use fine cloud for initial map
                pcd_fine = frame_to_pcd_for_map(rgb, depth_raw, fx, fy, cx, cy)
                global_map = o3d.geometry.PointCloud(pcd_fine)
                kf_count = 1
                print(f"  Init: {len(pcd_fine.points)} fine pts ({len(pcd_reg.points)} reg pts)")
                continue
            
            # Register (using coarse clouds)
            pcd = pcd_reg  # alias for rest of loop
            try:
                result = register_fn(pcd, prev_pcd)
            except Exception as e:
                print(f"  Reg error: {e}")
                continue
            
            ms = (time.perf_counter() - t0) * 1000
            fitness = result.fitness
            transform = np.array(result.transformation)
            motion = np.linalg.norm(transform[:3, 3])
            
            # Track recent fitness for warnings
            recent_fitness.append(fitness)
            if len(recent_fitness) > 20:
                recent_fitness.pop(0)
            
            # ---- Quality gate ----
            bad_frame = False
            warn_msg = ""
            
            if fitness < MIN_FITNESS:
                bad_frame = True
                warn_msg = f"LOW FITNESS ({fitness:.2f})"
                skip_count += 1
            elif motion > MAX_MOTION:
                bad_frame = True
                warn_msg = f"TOO FAST ({motion*100:.1f}cm)"
                skip_count += 1
            
            if bad_frame:
                # DON'T update pose or map — skip this frame entirely
                # But DO update prev_pcd so we don't get stuck
                if fitness > 0.2:
                    prev_pcd = pcd  # Update reference if somewhat OK
                
                # Show warning
                display = rgb.copy()
                cv2.putText(display, f"SKIP: {warn_msg}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.putText(display, ">>> SLOW DOWN <<<", (WIDTH//2 - 100, HEIGHT//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("SLAM", display)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # ---- Good frame — update everything ----
            good_count += 1
            current_pose = current_pose @ transform
            poses.append(current_pose.copy())
            prev_pcd = pcd
            
            # Keyframe: add FINE points to map if enough movement
            # Skip fine cloud if registration was slow (prevents freeze)
            if motion > KF_MOTION and ms < 800:
                # Build fine cloud for map detail
                pcd_fine = frame_to_pcd_for_map(rgb, depth_raw, fx, fy, cx, cy)
                pcd_fine.transform(current_pose)
                global_map += pcd_fine
                kf_count += 1
                
                if len(global_map.points) > MAP_MAX:
                    global_map = global_map.voxel_down_sample(MAP_VOXEL * 1.5)
                elif kf_count % 8 == 0:
                    global_map = global_map.voxel_down_sample(MAP_VOXEL)
            elif motion > KF_MOTION:
                # Registration was slow — use coarse cloud instead of freezing
                pcd_w = o3d.geometry.PointCloud(pcd)
                pcd_w.transform(current_pose)
                global_map += pcd_w
                kf_count += 1
            
            # Auto-save
            if (time.time() - last_save) >= 30:
                sp = output_dir / f"map_{save_n:04d}.ply"
                o3d.io.write_point_cloud(str(sp), global_map)
                save_n += 1
                last_save = time.time()
                print(f"  [SAVED] {sp} ({len(global_map.points)} pts)")
            
            # ---- HUD ----
            display = rgb.copy()
            pos = current_pose[:3, 3]
            
            # Quality indicator color
            if fitness > 0.8:
                color = (0, 255, 0)      # Green = great
                quality = "GREAT"
            elif fitness > 0.6:
                color = (0, 200, 200)    # Yellow = good
                quality = "GOOD"
            else:
                color = (0, 100, 255)    # Orange = marginal
                quality = "OK"
            
            cv2.putText(display, quality, (WIDTH - 80, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            cv2.putText(display,
                f"F:{fitness:.2f} {ms:.0f}ms Map:{len(global_map.points)} KF:{kf_count}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
            cv2.putText(display,
                f"[{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}] skip:{skip_count}",
                (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1)
            
            # Warn if average fitness is dropping
            avg_fit = np.mean(recent_fitness) if recent_fitness else 1.0
            if avg_fit < 0.5:
                cv2.putText(display, "SLOW DOWN!", (WIDTH//2 - 60, HEIGHT - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Mini trajectory
            if len(poses) > 2:
                traj = np.array([p[:3, 3] for p in poses[-80:]])
                tmn = traj[:,[0,2]].min(0)
                tmx = traj[:,[0,2]].max(0)
                tr = np.maximum(tmx - tmn, 0.01)
                tn = (traj[:,[0,2]] - tmn) / tr
                ox, oy = WIDTH-85, 50
                cv2.rectangle(display, (ox,oy), (ox+80,oy+80), (30,30,30), -1)
                for j in range(1, len(tn)):
                    p1 = (int(ox+tn[j-1,0]*70+5), int(oy+tn[j-1,1]*70+5))
                    p2 = (int(ox+tn[j,0]*70+5), int(oy+tn[j,1]*70+5))
                    cv2.line(display, p1, p2, (0,0,255), 1)
                cp = (int(ox+tn[-1,0]*70+5), int(oy+tn[-1,1]*70+5))
                cv2.circle(display, cp, 3, (0,255,0), -1)
            
            cv2.imshow("SLAM", display)
            
            if proc_count % 15 == 0:
                print(f"  #{proc_count:4d} fit={fitness:.3f} "
                      f"map={len(global_map.points):6d} kf={kf_count:3d} "
                      f"{ms:.0f}ms good={good_count} skip={skip_count}")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        if pipeline.isRunning():
            pipeline.stop()
    
    cv2.destroyAllWindows()
    
    # Save
    print(f"\nSaving...")
    if len(global_map.points) > 0:
        fp = output_dir / "final_map.ply"
        o3d.io.write_point_cloud(str(fp), global_map)
        print(f"  {fp} ({len(global_map.points)} pts)")
    if poses:
        save_trajectory(poses, str(output_dir / "trajectory.txt"))
        print(f"  trajectory.txt ({len(poses)} poses)")
    
    # Summary
    total = good_count + skip_count
    print(f"\n{'='*60}")
    print(f"  SLAM Complete — {args.algo}")
    print(f"  Processed: {proc_count} | Good: {good_count} | Skipped: {skip_count}")
    if total > 0:
        print(f"  Quality rate: {100*good_count/total:.0f}%")
    print(f"  Keyframes: {kf_count} | Map: {len(global_map.points)} pts")
    if len(poses) > 1:
        traj = np.array([p[:3, 3] for p in poses])
        dist = np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))
        print(f"  Distance: {dist:.3f}m")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}")
    
    if len(global_map.points) > 100:
        try:
            if input("\nOpen viewer? [y/n]: ").strip().lower() == 'y':
                coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
                geoms = [global_map, coord]
                if len(poses) > 1:
                    tp = [p[:3,3] for p in poses]
                    ln = [[i,i+1] for i in range(len(tp)-1)]
                    ls = o3d.geometry.LineSet()
                    ls.points = o3d.utility.Vector3dVector(tp)
                    ls.lines = o3d.utility.Vector2iVector(ln)
                    ls.colors = o3d.utility.Vector3dVector([[1,0,0]]*len(ln))
                    geoms.append(ls)
                o3d.visualization.draw_geometries(geoms, window_name="SLAM Map",
                                                  width=1024, height=720)
        except (EOFError, KeyboardInterrupt):
            pass
    
    print("\n[STEP 4 COMPLETE]")


if __name__ == "__main__":
    main()