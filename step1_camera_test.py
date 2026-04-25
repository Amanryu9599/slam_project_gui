#!/usr/bin/env python3
"""
Step 1: OAK-D S2 Camera Test (DepthAI v3 API)
===============================================
Tests that your OAK-D S2 is connected and streaming RGB + Depth.
Shows a live window with RGB on the left and depth colormap on the right.

Usage:
    python step1_camera_test.py

Press 'q' to quit.
"""

import sys
import time

# ---- Check dependencies ----
try:
    import depthai as dai
    print(f"[OK] depthai version: {dai.__version__}")
except ImportError:
    print("[FAIL] depthai not installed. Run: pip install depthai")
    sys.exit(1)

try:
    import cv2
    print(f"[OK] opencv version: {cv2.__version__}")
except ImportError:
    print("[FAIL] opencv not installed. Run: pip install opencv-python")
    sys.exit(1)

import numpy as np

# ---- Configuration ----
WIDTH, HEIGHT = 640, 400
FPS = 15

RGB_SOCKET = dai.CameraBoardSocket.CAM_A
LEFT_SOCKET = dai.CameraBoardSocket.CAM_B
RIGHT_SOCKET = dai.CameraBoardSocket.CAM_C

# ---- Build pipeline (DepthAI v3 style) ----
print(f"\nBuilding pipeline: {WIDTH}x{HEIGHT} @ {FPS}fps...")

pipeline = dai.Pipeline()

# Camera nodes (v3 uses dai.node.Camera instead of ColorCamera/MonoCamera)
camRgb = pipeline.create(dai.node.Camera).build(RGB_SOCKET)
left = pipeline.create(dai.node.Camera).build(LEFT_SOCKET)
right = pipeline.create(dai.node.Camera).build(RIGHT_SOCKET)

# Request outputs from camera nodes
rgbOut = camRgb.requestOutput((WIDTH, HEIGHT), type=dai.ImgFrame.Type.BGR888p)
leftOut = left.requestFullResolutionOutput()
rightOut = right.requestFullResolutionOutput()

# Stereo depth
stereo = pipeline.create(dai.node.StereoDepth)
leftOut.link(stereo.left)
rightOut.link(stereo.right)

stereo.setRectification(True)
stereo.setLeftRightCheck(True)
stereo.setSubpixel(False)
stereo.setDepthAlign(RGB_SOCKET)
stereo.setOutputSize(WIDTH, HEIGHT)

# Create output queues (v3 style — no XLinkOut needed)
rgbQueue = rgbOut.createOutputQueue()
depthQueue = stereo.depth.createOutputQueue()

# ---- Run ----
print(f"Starting camera...")
print(f"Press 'q' in the window to quit\n")

frame_count = 0
start_time = time.time()

with pipeline:
    pipeline.start()
    
    while pipeline.isRunning():
        rgbFrame = rgbQueue.tryGet()
        depthFrame = depthQueue.tryGet()
        
        if rgbFrame is not None:
            rgb = rgbFrame.getCvFrame()
            
            # Build display
            display = rgb.copy()
            
            if depthFrame is not None:
                depth_raw = depthFrame.getFrame()  # uint16 millimeters
                
                # Colorize depth for display
                depth_vis = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX)
                depth_vis = depth_vis.astype(np.uint8)
                depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
                # Make invalid depth (0) black
                depth_colored[depth_raw == 0] = [0, 0, 0]
                
                # Resize depth to match RGB if needed
                if depth_colored.shape[:2] != rgb.shape[:2]:
                    depth_colored = cv2.resize(depth_colored, (rgb.shape[1], rgb.shape[0]))
                
                # Side by side
                display = np.hstack([rgb, depth_colored])
                
                # Depth stats
                valid = depth_raw[depth_raw > 0]
                if len(valid) > 0:
                    min_d = valid.min() / 1000.0
                    max_d = valid.max() / 1000.0
                    mean_d = valid.mean() / 1000.0
                    cv2.putText(display, f"Depth: {min_d:.2f}-{max_d:.2f}m",
                                (WIDTH + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # FPS counter
            frame_count += 1
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(display, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(display, "RGB", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            if depthFrame is not None:
                cv2.putText(display, "Depth", (WIDTH + 10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow("OAK-D S2 Test", display)
            
            if frame_count % 30 == 0:
                depth_info = ""
                if depthFrame is not None:
                    depth_info = f" | Depth: {depth_raw.shape}"
                print(f"  Frame {frame_count:4d} | FPS: {fps:.1f} | RGB: {rgb.shape}{depth_info}")
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            pipeline.stop()
            break

cv2.destroyAllWindows()

elapsed = time.time() - start_time
fps = frame_count / elapsed if elapsed > 0 else 0
print(f"\nDone! {frame_count} frames in {elapsed:.1f}s ({fps:.1f} FPS)")
print("\n[STEP 1 COMPLETE] Camera is working!")
print("Next step: point cloud generation test")