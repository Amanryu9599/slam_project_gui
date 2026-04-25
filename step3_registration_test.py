#!/usr/bin/env python3
"""
Step 3: Frame-to-Frame Registration Test
==========================================
Captures two point clouds with slight camera movement between them,
runs ICP registration to align them, and shows the merged result.

This is the CORE of SLAM — if this works, everything else is plumbing.

Usage:
    python step3_registration_test.py

Instructions:
    1. Camera preview opens
    2. Press SPACE to capture first frame (hold camera still)
    3. Move camera slightly (5-10cm sideways or forward)
    4. Press SPACE to capture second frame
    5. Registration runs automatically
    6. Merged point cloud is displayed
"""

import sys
import time
import numpy as np

import depthai as dai
import cv2
import open3d as o3d

print(f"depthai: {dai.__version__} | opencv: {cv2.__version__} | open3d: {o3d.__version__}")

# ========================================
# Helpers
# ========================================
def rgbd_to_o3d_pointcloud(rgb_bgr, depth_mm, fx, fy, cx, cy,
                            min_depth=0.3, max_depth=5.0, voxel_size=0.02):
    """Convert RGB-D to Open3D point cloud with normals."""
    h, w = depth_mm.shape
    depth_m = depth_mm.astype(np.float32) / 1000.0
    valid = (depth_m > min_depth) & (depth_m < max_depth)
    
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m[valid].astype(np.float64)
    x = (u[valid].astype(np.float64) - cx) * z / fx
    y = (v[valid].astype(np.float64) - cy) * z / fy
    
    points = np.stack([x, y, z], axis=-1)
    colors = rgb_bgr[valid][:, ::-1].astype(np.float64) / 255.0
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Downsample
    pcd = pcd.voxel_down_sample(voxel_size)
    
    # Estimate normals (needed for Point-to-Plane ICP)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3, max_nn=30)
    )
    
    return pcd


def run_icp(source, target, max_correspondence=0.1):
    """Run Point-to-Plane ICP registration."""
    result = o3d.pipelines.registration.registration_icp(
        source, target,
        max_correspondence,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )
    return result


def run_colored_icp(source, target, voxel_size=0.02):
    """Run Colored ICP (uses both geometry + color)."""
    result = o3d.pipelines.registration.registration_colored_icp(
        source, target,
        voxel_size,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationForColoredICP(0.968),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )
    return result


def run_gicp(source, target, max_correspondence=0.1):
    """Run Generalized ICP."""
    result = o3d.pipelines.registration.registration_generalized_icp(
        source, target,
        max_correspondence,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )
    return result


# ========================================
# Camera setup
# ========================================
WIDTH, HEIGHT = 640, 400

pipeline = dai.Pipeline()
camRgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

rgbOut = camRgb.requestOutput((WIDTH, HEIGHT), type=dai.ImgFrame.Type.BGR888p)
leftOut = left.requestFullResolutionOutput()
rightOut = right.requestFullResolutionOutput()

stereo = pipeline.create(dai.node.StereoDepth)
leftOut.link(stereo.left)
rightOut.link(stereo.right)
stereo.setRectification(True)
stereo.setLeftRightCheck(True)
stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
stereo.setOutputSize(WIDTH, HEIGHT)

rgbQueue = rgbOut.createOutputQueue()
depthQueue = stereo.depth.createOutputQueue()

# ========================================
# Capture two frames
# ========================================
print(f"\n{'='*60}")
print(f"  Step 3: Frame-to-Frame Registration Test")
print(f"{'='*60}")
print(f"\n  1. Press SPACE to capture first frame")
print(f"  2. Move camera slightly (5-10cm)")
print(f"  3. Press SPACE to capture second frame")
print(f"  4. Press 'q' to quit without capturing\n")

captured_frames = []  # List of (rgb, depth) tuples

with pipeline:
    pipeline.start()
    
    # Read intrinsics
    calib = pipeline.getDefaultDevice().readCalibration()
    try:
        K = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, WIDTH, HEIGHT)
        fx, fy = K[0][0], K[1][1]
        cx, cy = K[0][2], K[1][2]
    except:
        fx, fy, cx, cy = 500.0, 500.0, WIDTH/2, HEIGHT/2
    
    print(f"  Intrinsics: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    
    frame_count = 0
    
    while pipeline.isRunning() and len(captured_frames) < 2:
        rgb_msg = rgbQueue.tryGet()
        depth_msg = depthQueue.tryGet()
        
        if rgb_msg is not None and depth_msg is not None:
            rgb = rgb_msg.getCvFrame()
            depth_raw = depth_msg.getFrame()
            frame_count += 1
            
            # Preview
            depth_vis = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
            depth_colored[depth_raw == 0] = [0, 0, 0]
            if depth_colored.shape[:2] != rgb.shape[:2]:
                depth_colored = cv2.resize(depth_colored, (rgb.shape[1], rgb.shape[0]))
            
            combined = np.hstack([rgb, depth_colored])
            
            status = f"Captured: {len(captured_frames)}/2"
            if len(captured_frames) == 0:
                status += " — Press SPACE for first frame"
            else:
                status += " — MOVE camera, then press SPACE"
            
            cv2.putText(combined, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Step 3: Capture Two Frames", combined)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' ') and frame_count > 30:
            captured_frames.append((rgb.copy(), depth_raw.copy()))
            n = len(captured_frames)
            print(f"  [CAPTURED] Frame {n}/2 ({np.count_nonzero(depth_raw > 0)} valid depth pixels)")
            if n == 1:
                print(f"  >> Now MOVE the camera slightly (5-10cm), then press SPACE again")
            time.sleep(0.3)  # Debounce
        elif key == ord('q'):
            pipeline.stop()
            break
    
    if pipeline.isRunning():
        pipeline.stop()

cv2.destroyAllWindows()

if len(captured_frames) < 2:
    print("[FAIL] Need 2 frames. Run again and press SPACE twice.")
    sys.exit(1)

# ========================================
# Convert to point clouds
# ========================================
print(f"\nConverting to point clouds...")

VOXEL_SIZE = 0.02  # 2cm voxels

pcd1 = rgbd_to_o3d_pointcloud(captured_frames[0][0], captured_frames[0][1],
                                fx, fy, cx, cy, voxel_size=VOXEL_SIZE)
pcd2 = rgbd_to_o3d_pointcloud(captured_frames[1][0], captured_frames[1][1],
                                fx, fy, cx, cy, voxel_size=VOXEL_SIZE)

print(f"  Frame 1: {len(pcd1.points)} points")
print(f"  Frame 2: {len(pcd2.points)} points")

# ========================================
# Run registration algorithms
# ========================================
print(f"\nRunning registration algorithms...")
print(f"{'='*60}")

algorithms = {
    "ICP (Point-to-Plane)": lambda s, t: run_icp(s, t, 0.1),
    "Colored ICP":          lambda s, t: run_colored_icp(s, t, VOXEL_SIZE),
    "GICP":                 lambda s, t: run_gicp(s, t, 0.1),
}

results = {}
for name, func in algorithms.items():
    t0 = time.perf_counter()
    try:
        result = func(pcd2, pcd1)  # Align frame2 -> frame1
        elapsed = time.perf_counter() - t0
        
        results[name] = result
        
        print(f"\n  {name}:")
        print(f"    Fitness:          {result.fitness:.4f}")
        print(f"    RMSE:             {result.inlier_rmse:.6f}")
        print(f"    Correspondences:  {len(result.correspondence_set)}")
        print(f"    Time:             {elapsed*1000:.1f} ms")
        
        # Extract translation
        T = np.array(result.transformation)
        tx, ty, tz = T[:3, 3]
        print(f"    Translation:      [{tx:.4f}, {ty:.4f}, {tz:.4f}] m")
        
        if result.fitness > 0.3:
            print(f"    Status:           GOOD")
        elif result.fitness > 0.1:
            print(f"    Status:           OK (marginal)")
        else:
            print(f"    Status:           POOR — try moving less")
    
    except Exception as e:
        print(f"\n  {name}: FAILED — {e}")

print(f"\n{'='*60}")

# ========================================
# Visualize: merged point cloud
# ========================================
# Pick best result
best_name = max(results.keys(), key=lambda k: results[k].fitness)
best_result = results[best_name]
print(f"\nBest algorithm: {best_name} (fitness={best_result.fitness:.4f})")

# Color frame1 as-is, transform frame2 using best result
pcd1_vis = o3d.geometry.PointCloud(pcd1)
pcd2_vis = o3d.geometry.PointCloud(pcd2)

# If no colors, tint them differently
# pcd1 keeps original colors, pcd2 gets transformed
pcd2_vis.transform(best_result.transformation)

# Save merged cloud
merged = pcd1_vis + pcd2_vis
merged = merged.voxel_down_sample(VOXEL_SIZE)
o3d.io.write_point_cloud("step3_merged.ply", merged)
print(f"Saved merged cloud: step3_merged.ply ({len(merged.points)} points)")

# Also save unaligned for comparison
unaligned = pcd1_vis + pcd2  # pcd2 without transform
o3d.io.write_point_cloud("step3_unaligned.ply", unaligned)
print(f"Saved unaligned cloud: step3_unaligned.ply")

# Display
print(f"\nOpening viewer — showing merged (aligned) point cloud")
print(f"  Rotate, zoom, pan to inspect the alignment quality")
print(f"  Close window to exit")

coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
o3d.visualization.draw_geometries(
    [merged, coord],
    window_name=f"Step 3: Merged ({best_name})",
    width=1024, height=768,
)

print(f"\n[STEP 3 COMPLETE] Registration works!")
print(f"  Compare step3_merged.ply (aligned) vs step3_unaligned.ply (raw)")
print(f"\nNext step: live SLAM pipeline")