#!/usr/bin/env python3
"""
Step 2: Point Cloud Generation Test
=====================================
Captures a few RGB-D frames from OAK-D S2, converts them to a colored
point cloud, saves it as a .ply file, and displays it.

Usage:
    python step2_pointcloud_test.py

What success looks like:
    - Terminal shows point cloud stats (num points, depth range)
    - A .ply file is saved that you can open in MeshLab/CloudCompare
    - An Open3D or matplotlib window shows the 3D point cloud

Press 'q' to quit the camera preview.
Then the point cloud viewer opens.
"""

import sys
import time
import numpy as np

try:
    import depthai as dai
    print(f"[OK] depthai: {dai.__version__}")
except ImportError:
    print("[FAIL] depthai not installed"); sys.exit(1)

try:
    import cv2
    print(f"[OK] opencv: {cv2.__version__}")
except ImportError:
    print("[FAIL] opencv not installed"); sys.exit(1)

try:
    import open3d as o3d
    print(f"[OK] open3d: {o3d.__version__}")
    HAS_OPEN3D = True
except ImportError:
    print("[WARN] open3d not installed — will use matplotlib fallback")
    HAS_OPEN3D = False

# ========================================
# Point cloud conversion function
# ========================================
def rgbd_to_pointcloud(rgb, depth_mm, fx, fy, cx, cy, 
                        min_depth_m=0.3, max_depth_m=5.0, max_points=30000):
    """Convert RGB image + depth map to colored 3D point cloud.
    
    Args:
        rgb: (H, W, 3) uint8 BGR image
        depth_mm: (H, W) uint16 depth in millimeters
        fx, fy, cx, cy: Camera intrinsics
        min_depth_m, max_depth_m: Valid depth range in meters
        max_points: Max points to keep
    
    Returns:
        points: (N, 3) float64 XYZ coordinates
        colors: (N, 3) float64 RGB colors [0, 1]
    """
    h, w = depth_mm.shape
    
    # Convert to meters
    depth_m = depth_mm.astype(np.float32) / 1000.0
    
    # Valid depth mask
    valid = (depth_m > min_depth_m) & (depth_m < max_depth_m)
    
    # Pixel grid
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    
    # Back-project valid pixels to 3D
    u_valid = u[valid].astype(np.float64)
    v_valid = v[valid].astype(np.float64)
    z = depth_m[valid].astype(np.float64)
    
    x = (u_valid - cx) * z / fx
    y = (v_valid - cy) * z / fy
    
    points = np.stack([x, y, z], axis=-1)
    
    # Get colors (BGR -> RGB, normalize to [0, 1])
    colors_bgr = rgb[valid]
    colors = colors_bgr[:, ::-1].astype(np.float64) / 255.0
    
    # Subsample if too many
    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        points = points[idx]
        colors = colors[idx]
    
    return points, colors


def display_pointcloud_open3d(points, colors, save_path=None):
    """Display point cloud using Open3D."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    if save_path:
        o3d.io.write_point_cloud(save_path, pcd)
        print(f"[OK] Saved point cloud to {save_path}")
    
    print(f"\nOpening Open3D viewer...")
    print(f"  - Left click + drag to rotate")
    print(f"  - Scroll to zoom")
    print(f"  - Middle click + drag to pan")
    print(f"  - Press 'q' or close window to exit")
    
    # Coordinate frame for reference
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    
    o3d.visualization.draw_geometries(
        [pcd, coord_frame],
        window_name="Step 2: Point Cloud from OAK-D S2",
        width=1024, height=768,
        point_show_normal=False,
    )


def display_pointcloud_matplotlib(points, colors, save_path=None):
    """Fallback: display point cloud with matplotlib."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    # Subsample for matplotlib (it's slow with many points)
    if len(points) > 5000:
        idx = np.random.choice(len(points), 5000, replace=False)
        points = points[idx]
        colors = colors[idx]
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c=colors, s=0.5, alpha=0.6)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Point Cloud ({len(points)} points)')
    
    if save_path:
        # Save as PLY manually
        with open(save_path, 'w') as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for p, c in zip(points, colors):
                r, g, b = (c * 255).astype(int)
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {r} {g} {b}\n")
        print(f"[OK] Saved point cloud to {save_path}")
    
    plt.show()


# ========================================
# Main: Capture frames then make point cloud
# ========================================
print(f"\n{'='*50}")
print(f"  Step 2: Point Cloud Generation Test")
print(f"{'='*50}\n")

WIDTH, HEIGHT = 640, 400
FPS = 15

RGB_SOCKET = dai.CameraBoardSocket.CAM_A
LEFT_SOCKET = dai.CameraBoardSocket.CAM_B
RIGHT_SOCKET = dai.CameraBoardSocket.CAM_C

pipeline = dai.Pipeline()

camRgb = pipeline.create(dai.node.Camera).build(RGB_SOCKET)
left = pipeline.create(dai.node.Camera).build(LEFT_SOCKET)
right = pipeline.create(dai.node.Camera).build(RIGHT_SOCKET)

rgbOut = camRgb.requestOutput((WIDTH, HEIGHT), type=dai.ImgFrame.Type.BGR888p)
leftOut = left.requestFullResolutionOutput()
rightOut = right.requestFullResolutionOutput()

stereo = pipeline.create(dai.node.StereoDepth)
leftOut.link(stereo.left)
rightOut.link(stereo.right)
stereo.setRectification(True)
stereo.setLeftRightCheck(True)
stereo.setDepthAlign(RGB_SOCKET)
stereo.setOutputSize(WIDTH, HEIGHT)

rgbQueue = rgbOut.createOutputQueue()
depthQueue = stereo.depth.createOutputQueue()

# Capture frames
captured_rgb = None
captured_depth = None
intrinsics = None

print("Capturing frames... (press 'q' in preview window to capture & stop)\n")

with pipeline:
    pipeline.start()
    
    # Read intrinsics
    calib = pipeline.getDefaultDevice().readCalibration()
    try:
        K = calib.getCameraIntrinsics(RGB_SOCKET, WIDTH, HEIGHT)
        fx, fy = K[0][0], K[1][1]
        cx, cy = K[0][2], K[1][2]
        print(f"[OK] Intrinsics: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    except Exception as e:
        fx, fy = 500.0, 500.0
        cx, cy = WIDTH / 2, HEIGHT / 2
        print(f"[WARN] Using default intrinsics: {e}")
    
    frame_count = 0
    # Skip first 30 frames (auto-exposure settling)
    print("Waiting for auto-exposure to settle (30 frames)...")
    
    while pipeline.isRunning():
        rgb_msg = rgbQueue.tryGet()
        depth_msg = depthQueue.tryGet()
        
        if rgb_msg is not None and depth_msg is not None:
            rgb = rgb_msg.getCvFrame()
            depth_raw = depth_msg.getFrame()
            frame_count += 1
            
            # Show preview
            depth_vis = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
            depth_colored[depth_raw == 0] = [0, 0, 0]
            
            if depth_colored.shape[:2] != rgb.shape[:2]:
                depth_colored = cv2.resize(depth_colored, (rgb.shape[1], rgb.shape[0]))
            
            combined = np.hstack([rgb, depth_colored])
            cv2.putText(combined, f"Frame {frame_count} - Press 'q' to capture", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if frame_count <= 30:
                cv2.putText(combined, "Settling...", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                cv2.putText(combined, "Ready! Press 'q' to capture point cloud", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("Step 2: Capture", combined)
            
            # Always keep latest frame after settling
            if frame_count >= 30:
                captured_rgb = rgb.copy()
                captured_depth = depth_raw.copy()
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') and frame_count >= 30:
            pipeline.stop()
            break

cv2.destroyAllWindows()

if captured_rgb is None or captured_depth is None:
    print("[FAIL] No frames captured!")
    sys.exit(1)

# ========================================
# Convert to point cloud
# ========================================
print(f"\nConverting to point cloud...")

valid_depth = captured_depth[captured_depth > 0]
print(f"  RGB shape:     {captured_rgb.shape}")
print(f"  Depth shape:   {captured_depth.shape}")
print(f"  Valid pixels:  {len(valid_depth)} / {captured_depth.size} ({100*len(valid_depth)/captured_depth.size:.1f}%)")
print(f"  Depth range:   {valid_depth.min()/1000:.2f}m — {valid_depth.max()/1000:.2f}m")

points, colors = rgbd_to_pointcloud(
    captured_rgb, captured_depth,
    fx, fy, cx, cy,
    min_depth_m=0.3, max_depth_m=5.0,
    max_points=50000,
)

print(f"  Point cloud:   {len(points)} points")
print(f"  XYZ range:     X=[{points[:,0].min():.2f}, {points[:,0].max():.2f}]")
print(f"                 Y=[{points[:,1].min():.2f}, {points[:,1].max():.2f}]")
print(f"                 Z=[{points[:,2].min():.2f}, {points[:,2].max():.2f}]")

# ========================================
# Save and display
# ========================================
save_path = "step2_pointcloud.ply"

if HAS_OPEN3D:
    display_pointcloud_open3d(points, colors, save_path=save_path)
else:
    display_pointcloud_matplotlib(points, colors, save_path=save_path)

print(f"\n[STEP 2 COMPLETE] Point cloud generation works!")
print(f"  Saved: {save_path}")
print(f"  You can view it in MeshLab or CloudCompare too.")
print(f"\nNext step: frame-to-frame registration test")