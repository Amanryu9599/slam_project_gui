"""
SLAM worker — runs point cloud registration in a thread.
Receives RGB-D frames, runs ICP/GICP/etc, builds a map.
"""

import time
import numpy as np
import open3d as o3d


# ============================================================
# Algorithms
# ============================================================

def reg_icp(src, tgt, init=None):
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_icp(
        src, tgt, 0.20, init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return o3d.pipelines.registration.registration_icp(
        src, tgt, 0.08, r.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))

def reg_gicp(src, tgt, init=None):
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_generalized_icp(
        src, tgt, 0.20, init,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return o3d.pipelines.registration.registration_generalized_icp(
        src, tgt, 0.08, r.transformation,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))

def reg_colored_icp(src, tgt, init=None):
    if init is None: init = np.eye(4)
    r = o3d.pipelines.registration.registration_colored_icp(
        src, tgt, 0.05, init,
        o3d.pipelines.registration.TransformationEstimationForColoredICP(0.968),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
    return o3d.pipelines.registration.registration_colored_icp(
        src, tgt, 0.02, r.transformation,
        o3d.pipelines.registration.TransformationEstimationForColoredICP(0.968),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))

def reg_ndt(src, tgt, init=None):
    if init is None: init = np.eye(4)
    current = init
    for mc in [0.30, 0.15, 0.06]:
        r = o3d.pipelines.registration.registration_icp(
            src, tgt, mc, current,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20))
        current = r.transformation
    return r

def _compute_fpfh(pcd, vs=0.05):
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=vs*5, max_nn=100))

def reg_fpfh_ransac(src, tgt, init=None):
    vs = 0.05
    sf, tf = _compute_fpfh(src, vs), _compute_fpfh(tgt, vs)
    d = vs * 1.5
    r = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src, tgt, sf, tf, mutual_filter=True, max_correspondence_distance=d,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3, checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(d)],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    return o3d.pipelines.registration.registration_icp(
        src, tgt, 0.08, r.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))

ALGORITHMS = {
    "icp": reg_icp, "gicp": reg_gicp, "colored_icp": reg_colored_icp,
    "ndt": reg_ndt, "fpfh_ransac": reg_fpfh_ransac,
}


# ============================================================
# Point cloud helpers
# ============================================================

def frame_to_pcd_reg(rgb, depth_mm, fx, fy, cx, cy, voxel=0.05, maxp=15000):
    h, w = depth_mm.shape
    dm = depth_mm.astype(np.float32) / 1000.0
    ok = (dm > 0.3) & (dm < 3.5)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = dm[ok].astype(np.float64)
    pts = np.stack([(u[ok].astype(np.float64)-cx)*z/fx,
                    (v[ok].astype(np.float64)-cy)*z/fy, z], -1)
    cols = rgb[ok][:,::-1].astype(np.float64)/255.0
    if len(pts) > maxp:
        idx = np.random.choice(len(pts), maxp, replace=False)
        pts, cols = pts[idx], cols[idx]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    pcd = pcd.voxel_down_sample(voxel)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel*3, max_nn=20))
    return pcd

def frame_to_pcd_map(rgb, depth_mm, fx, fy, cx, cy, voxel=0.01, maxp=50000):
    h, w = depth_mm.shape
    dm = depth_mm.astype(np.float32) / 1000.0
    ok = (dm > 0.3) & (dm < 3.5)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = dm[ok].astype(np.float64)
    pts = np.stack([(u[ok].astype(np.float64)-cx)*z/fx,
                    (v[ok].astype(np.float64)-cy)*z/fy, z], -1)
    cols = rgb[ok][:,::-1].astype(np.float64)/255.0
    if len(pts) > maxp:
        idx = np.random.choice(len(pts), maxp, replace=False)
        pts, cols = pts[idx], cols[idx]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    return pcd.voxel_down_sample(voxel)


# ============================================================
# SLAM runner
# ============================================================

def run_slam(algo_name, voxel, output_dir, max_frames,
             fx, fy, cx, cy,
             get_frame_fn, update_fn, log_fn, stop_flag):
    """Run SLAM loop.
    
    Args:
        algo_name: key into ALGORITHMS
        voxel: map voxel size
        output_dir: where to save maps
        max_frames: stop after N frames (0=unlimited)
        fx,fy,cx,cy: camera intrinsics
        get_frame_fn(): returns (rgb, depth) or (None, None)
        update_fn(stats_dict): called each good frame with stats
        log_fn(msg): called with log messages
        stop_flag: [False] — set [True] to stop
    """
    from pathlib import Path
    
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    reg_fn = ALGORITHMS[algo_name]
    MAP_MAX = 1000000
    MAP_V = voxel
    MIN_FITNESS = 0.4
    KF_MOTION = 0.015
    MAX_MOTION = 0.15
    
    gmap = o3d.geometry.PointCloud()
    poses = []
    cur_pose = np.eye(4)
    prev_pcd = None
    prev_transform = np.eye(4)
    proc = good = skip = kf = 0
    last_save = time.time()
    save_n = 0
    
    log_fn(f"SLAM started: {algo_name} | voxel={voxel}m | output={output_dir}")
    
    while not stop_flag[0]:
        if max_frames > 0 and proc >= max_frames:
            break
        
        rgb, depth = get_frame_fn()
        if rgb is None:
            time.sleep(0.01)
            continue
        
        t0 = time.perf_counter()
        pcd_r = frame_to_pcd_reg(rgb, depth, fx, fy, cx, cy)
        if len(pcd_r.points) < 200:
            continue
        proc += 1
        
        # First frame
        if prev_pcd is None:
            prev_pcd = pcd_r
            cur_pose = np.eye(4)
            poses.append(cur_pose.copy())
            pf = frame_to_pcd_map(rgb, depth, fx, fy, cx, cy, voxel=voxel)
            gmap = o3d.geometry.PointCloud(pf)
            kf = 1
            log_fn(f"Initialized: {len(pf.points)} map pts")
            continue
        
        # Register
        try:
            result = reg_fn(pcd_r, prev_pcd, init=prev_transform)
        except Exception as e:
            log_fn(f"Reg error: {e}")
            continue
        
        ms = (time.perf_counter() - t0) * 1000
        fitness = result.fitness
        T = np.array(result.transformation)
        motion = np.linalg.norm(T[:3, 3])
        
        # Quality gate
        if fitness < MIN_FITNESS or motion > MAX_MOTION:
            skip += 1
            if fitness > 0.2:
                prev_pcd = pcd_r
            update_fn({"proc": proc, "good": good, "skip": skip, "kf": kf,
                        "map_pts": len(gmap.points), "fitness": 0, "rmse": 0,
                        "ms": ms, "pos": [0, 0, 0], "status": "skip"})
            continue
        
        # Good frame
        good += 1
        cur_pose = cur_pose @ T
        poses.append(cur_pose.copy())
        prev_pcd = pcd_r
        prev_transform = T
        
        # Keyframe
        if motion > KF_MOTION and ms < 800:
            pf = frame_to_pcd_map(rgb, depth, fx, fy, cx, cy, voxel=voxel)
            pf.transform(cur_pose)
            gmap += pf
            kf += 1
            if len(gmap.points) > MAP_MAX:
                gmap = gmap.voxel_down_sample(MAP_V * 1.5)
            elif kf % 8 == 0:
                gmap = gmap.voxel_down_sample(MAP_V)
        elif motion > KF_MOTION:
            pw = o3d.geometry.PointCloud(pcd_r)
            pw.transform(cur_pose)
            gmap += pw
            kf += 1
        
        # Auto-save
        if (time.time() - last_save) >= 30:
            sp = out / f"map_{save_n:04d}.ply"
            o3d.io.write_point_cloud(str(sp), gmap)
            save_n += 1
            last_save = time.time()
            log_fn(f"[SAVED] {sp.name} ({len(gmap.points)} pts)")
        
        pos = cur_pose[:3, 3].tolist()
        update_fn({"proc": proc, "good": good, "skip": skip, "kf": kf,
                    "map_pts": len(gmap.points), "fitness": fitness,
                    "rmse": result.inlier_rmse, "ms": ms, "pos": pos, "status": "ok"})
        
        if proc % 15 == 0:
            log_fn(f"#{proc:4d} fit={fitness:.3f} map={len(gmap.points):6d} "
                   f"kf={kf:3d} {ms:.0f}ms [{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}]")
    
    # Save final
    if len(gmap.points) > 0:
        fp = out / "final_map.ply"
        o3d.io.write_point_cloud(str(fp), gmap)
        log_fn(f"Final map: {fp} ({len(gmap.points)} pts)")
    
    if poses:
        try:
            from scipy.spatial.transform import Rotation
            with open(str(out / "trajectory.txt"), 'w') as f:
                for i, p in enumerate(poses):
                    t = p[:3, 3]
                    q = Rotation.from_matrix(p[:3, :3]).as_quat()
                    f.write(f"{i:.1f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                            f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
            log_fn(f"Trajectory: {len(poses)} poses saved")
        except Exception as e:
            log_fn(f"Trajectory save error: {e}")
    
    total = good + skip
    log_fn(f"\nSLAM complete: {algo_name}")
    log_fn(f"  Good: {good} | Skip: {skip} | Quality: {100*good/max(total,1):.0f}%")
    log_fn(f"  Keyframes: {kf} | Map: {len(gmap.points)} pts")
    log_fn(f"  Output: {output_dir}")
    
    return str(out)
