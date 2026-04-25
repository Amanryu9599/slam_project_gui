#!/usr/bin/env python3
"""
Step 5b: Benchmark All Algorithms
===================================
Runs ICP, GICP, Colored ICP, and multi-scale NDT on the SAME recorded
feed and compares metrics side by side. Saves each algorithm's map as PLY.

Usage:
    python step5b_benchmark.py --input recording1
    python step5b_benchmark.py --input recording1 --algos icp gicp
"""

import sys
import argparse
import time
import json
import numpy as np
from pathlib import Path

import open3d as o3d


# ========================================
# Point cloud helper (same as SLAM)
# ========================================
def frame_to_pcd(rgb_bgr, depth_mm, fx, fy, cx, cy, voxel_size=0.05, max_points=15000):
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
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3, max_nn=20)
    )
    return pcd


def frame_to_pcd_fine(rgb_bgr, depth_mm, fx, fy, cx, cy, voxel_size=0.01, max_points=50000):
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


# ========================================
# Algorithms
# ========================================
def reg_icp(src, tgt, init=None):
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_icp(
        src, tgt, 0.20, init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    r2 = o3d.pipelines.registration.registration_icp(
        src, tgt, 0.08, r.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return r2

def reg_gicp(src, tgt, init=None):
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_generalized_icp(
        src, tgt, 0.20, init,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    r2 = o3d.pipelines.registration.registration_generalized_icp(
        src, tgt, 0.08, r.transformation,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return r2

def reg_colored_icp(src, tgt, init=None):
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_colored_icp(
        src, tgt, 0.05, init,
        o3d.pipelines.registration.TransformationEstimationForColoredICP(0.968),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    r2 = o3d.pipelines.registration.registration_colored_icp(
        src, tgt, 0.02, r.transformation,
        o3d.pipelines.registration.TransformationEstimationForColoredICP(0.968),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return r2

def reg_ndt_multiscale(src, tgt, init=None):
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
    """Compute FPFH features for a point cloud."""
    radius_feature = voxel_size * 5
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    return fpfh

def reg_feature_ransac(src, tgt, init=None):
    """FPFH + RANSAC global registration, then ICP refinement.
    
    Does NOT need a good initial guess — finds correspondences via
    feature matching. Slower but handles large displacements.
    """
    voxel_size = 0.05
    
    # Compute FPFH features
    src_fpfh = _compute_fpfh(src, voxel_size)
    tgt_fpfh = _compute_fpfh(tgt, voxel_size)
    
    distance_threshold = voxel_size * 1.5
    
    # RANSAC global registration
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src, tgt, src_fpfh, tgt_fpfh,
        mutual_filter=True,
        max_correspondence_distance=distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
    )
    
    # Refine with ICP
    refined = o3d.pipelines.registration.registration_icp(
        src, tgt, 0.08, result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    
    return refined

ALGORITHMS = {
    "icp":            reg_icp,
    "gicp":           reg_gicp,
    "colored_icp":    reg_colored_icp,
    "ndt":            reg_ndt_multiscale,
    "fpfh_ransac":    reg_feature_ransac,
}


# ========================================
# Run one algorithm on all frames
# ========================================
def run_algorithm(algo_name, algo_fn, frames, fx, fy, cx, cy, output_dir):
    """Run a single algorithm on all recorded frames."""
    print(f"\n  {'='*50}")
    print(f"  Running: {algo_name}")
    print(f"  {'='*50}")
    
    poses = [np.eye(4)]
    current_pose = np.eye(4)
    prev_pcd = None
    global_map = o3d.geometry.PointCloud()
    
    reg_times = []
    fitnesses = []
    rmses = []
    good_count = 0
    skip_count = 0
    kf_count = 0
    
    MAP_MAX = 600000
    MAP_VOXEL = 0.01
    
    for i, (rgb, depth) in enumerate(frames):
        pcd = frame_to_pcd(rgb, depth, fx, fy, cx, cy)
        
        if len(pcd.points) < 200:
            continue
        
        if prev_pcd is None:
            prev_pcd = pcd
            pcd_fine = frame_to_pcd_fine(rgb, depth, fx, fy, cx, cy)
            global_map = o3d.geometry.PointCloud(pcd_fine)
            kf_count = 1
            continue
        
        t0 = time.perf_counter()
        try:
            result = algo_fn(pcd, prev_pcd)
        except Exception as e:
            print(f"    Frame {i}: error {e}")
            continue
        elapsed = time.perf_counter() - t0
        reg_times.append(elapsed)
        
        fitness = result.fitness
        transform = np.array(result.transformation)
        motion = np.linalg.norm(transform[:3, 3])
        
        if fitness < 0.3 or motion > 0.2:
            skip_count += 1
            if fitness > 0.15:
                prev_pcd = pcd
            continue
        
        good_count += 1
        fitnesses.append(fitness)
        rmses.append(result.inlier_rmse)
        
        current_pose = current_pose @ transform
        poses.append(current_pose.copy())
        prev_pcd = pcd
        
        # Add keyframe to map
        if motion > 0.015:
            pcd_fine = frame_to_pcd_fine(rgb, depth, fx, fy, cx, cy)
            pcd_fine.transform(current_pose)
            global_map += pcd_fine
            kf_count += 1
            
            if len(global_map.points) > MAP_MAX:
                global_map = global_map.voxel_down_sample(MAP_VOXEL * 1.5)
            elif kf_count % 8 == 0:
                global_map = global_map.voxel_down_sample(MAP_VOXEL)
        
        if (i + 1) % 30 == 0:
            print(f"    Frame {i+1}/{len(frames)} | fit={fitness:.3f} | {elapsed*1000:.0f}ms")
    
    # Final downsample
    if len(global_map.points) > 0:
        global_map = global_map.voxel_down_sample(MAP_VOXEL)
    
    # Save map
    algo_dir = output_dir / algo_name
    algo_dir.mkdir(exist_ok=True)
    
    if len(global_map.points) > 0:
        map_path = algo_dir / "map.ply"
        o3d.io.write_point_cloud(str(map_path), global_map)
    
    # Save trajectory
    if len(poses) > 1:
        traj_path = algo_dir / "trajectory.npy"
        np.save(str(traj_path), np.array([p for p in poses]))
    
    # Compute metrics
    total = good_count + skip_count
    traj_points = np.array([p[:3, 3] for p in poses])
    traj_dist = np.sum(np.linalg.norm(np.diff(traj_points, axis=0), axis=1)) if len(poses) > 1 else 0
    
    metrics = {
        "algorithm": algo_name,
        "total_frames": len(frames),
        "good_frames": good_count,
        "skipped_frames": skip_count,
        "quality_rate": f"{100*good_count/max(total,1):.0f}%",
        "keyframes": kf_count,
        "map_points": len(global_map.points),
        "avg_fitness": float(np.mean(fitnesses)) if fitnesses else 0,
        "avg_rmse": float(np.mean(rmses)) if rmses else 0,
        "avg_reg_ms": float(np.mean(reg_times) * 1000) if reg_times else 0,
        "median_reg_ms": float(np.median(reg_times) * 1000) if reg_times else 0,
        "max_reg_ms": float(np.max(reg_times) * 1000) if reg_times else 0,
        "trajectory_m": float(traj_dist),
        "num_poses": len(poses),
    }
    
    # Save metrics
    with open(str(algo_dir / "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"    Done: fitness={metrics['avg_fitness']:.3f} | "
          f"{metrics['avg_reg_ms']:.0f}ms | map={metrics['map_points']} pts | "
          f"quality={metrics['quality_rate']}")
    
    return metrics


# ========================================
# Main
# ========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", type=str, required=True, help="Recording folder")
    parser.add_argument("--output", "-o", type=str, default=None, help="Benchmark output folder")
    parser.add_argument("--algos", nargs="+", default=None,
                        choices=list(ALGORITHMS.keys()),
                        help=f"Algorithms to test (default: all)")
    parser.add_argument("--cooldown", type=int, default=3,
                        help="Seconds between runs (thermal management)")
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = Path(f"benchmark_{input_dir.name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    algo_names = args.algos or list(ALGORITHMS.keys())
    
    # Load intrinsics
    intr_path = input_dir / "intrinsics.npz"
    if intr_path.exists():
        intr = np.load(str(intr_path))
        fx, fy, cx, cy = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    else:
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 200.0
        print("[WARN] No intrinsics.npz found, using defaults")
    
    # Load all frames into memory
    frame_files = sorted(input_dir.glob("frame_*.npz"))
    if not frame_files:
        print(f"[FAIL] No frame_*.npz files in {input_dir}/")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"  Step 5b: Benchmark All Algorithms")
    print(f"  Input:      {input_dir}/ ({len(frame_files)} frames)")
    print(f"  Output:     {output_dir}/")
    print(f"  Algorithms: {', '.join(algo_names)}")
    print(f"  Cooldown:   {args.cooldown}s between runs")
    print(f"{'='*60}")
    
    print(f"\n  Loading {len(frame_files)} frames...")
    frames = []
    for ff in frame_files:
        data = np.load(str(ff))
        frames.append((data["rgb"], data["depth"]))
    print(f"  Loaded {len(frames)} frames")
    
    # Run each algorithm
    all_metrics = {}
    
    for i, algo_name in enumerate(algo_names):
        if i > 0 and args.cooldown > 0:
            print(f"\n  Cooling down {args.cooldown}s...")
            time.sleep(args.cooldown)
        
        metrics = run_algorithm(
            algo_name, ALGORITHMS[algo_name],
            frames, fx, fy, cx, cy, output_dir
        )
        all_metrics[algo_name] = metrics
    
    # ========================================
    # Comparison report
    # ========================================
    print(f"\n\n{'='*90}")
    print(f"  BENCHMARK COMPARISON REPORT")
    print(f"{'='*90}")
    
    # Header
    header = f"{'Algorithm':<15} {'Fitness':>8} {'RMSE':>8} {'ms/frame':>9} {'Quality':>8} {'Map pts':>9} {'Traj(m)':>8} {'KF':>5}"
    print(header)
    print("-" * len(header))
    
    for name in algo_names:
        m = all_metrics.get(name, {})
        if not m:
            print(f"{name:<15} FAILED")
            continue
        print(f"{name:<15} {m['avg_fitness']:>8.3f} {m['avg_rmse']:>8.4f} "
              f"{m['avg_reg_ms']:>9.1f} {m['quality_rate']:>8} "
              f"{m['map_points']:>9} {m['trajectory_m']:>8.3f} {m['keyframes']:>5}")
    
    print(f"{'='*90}")
    
    # Rankings
    valid = {k: v for k, v in all_metrics.items() if v.get("avg_fitness", 0) > 0.01}
    if valid:
        best_fitness = max(valid, key=lambda k: valid[k]["avg_fitness"])
        best_speed = min(valid, key=lambda k: valid[k]["avg_reg_ms"])
        best_quality = max(valid, key=lambda k: int(valid[k]["quality_rate"].rstrip("%")))
        
        print(f"\n  Best fitness:  {best_fitness} ({valid[best_fitness]['avg_fitness']:.3f})")
        print(f"  Fastest:       {best_speed} ({valid[best_speed]['avg_reg_ms']:.0f}ms)")
        print(f"  Best quality:  {best_quality} ({valid[best_quality]['quality_rate']})")
    
    # Save report
    report = {"metrics": all_metrics, "input": str(input_dir), "num_frames": len(frames)}
    with open(str(output_dir / "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"\n  Report saved: {output_dir}/report.json")
    print(f"  Maps saved:   {output_dir}/<algo>/map.ply")
    
    # View maps
    print(f"\n  View individual maps:")
    for name in algo_names:
        mp = output_dir / name / "map.ply"
        if mp.exists():
            print(f"    python3 -c \"import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('{mp}')])\"")
    
    print(f"\n[STEP 5 COMPLETE]")


if __name__ == "__main__":
    main()