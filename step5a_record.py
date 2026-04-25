#!/usr/bin/env python3
"""
Step 5a: Record RGB-D Feed
===========================
Records raw RGB-D frames from OAK-D S2 for benchmark replay.
All algorithms will run on the SAME recorded data for fair comparison.

Usage:
    python step5a_record.py --duration 30 --output recording1
    python step5a_record.py --duration 60 --output recording_desk
    
TIP: Move camera slowly and steadily during recording.
     Cover a small area (desk, corner of room).
"""

import sys
import argparse
import time
import signal
import numpy as np
from pathlib import Path

import depthai as dai
import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=30, help="Seconds to record")
    parser.add_argument("--output", "-o", type=str, default="recording", help="Output folder name")
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    WIDTH, HEIGHT = 640, 400
    
    print(f"\n{'='*50}")
    print(f"  Step 5a: Record RGB-D Feed")
    print(f"  Duration: {args.duration}s")
    print(f"  Output:   {output_dir}/")
    print(f"{'='*50}\n")
    
    # Camera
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
    
    running = True
    def sig(s, f):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, sig)
    
    frame_count = 0
    
    print("Press 'q' to stop early\n")
    
    with pipeline:
        pipeline.start()
        
        # Save intrinsics
        calib = pipeline.getDefaultDevice().readCalibration()
        try:
            K = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, WIDTH, HEIGHT)
            fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
        except:
            fx, fy, cx, cy = 500.0, 500.0, WIDTH/2, HEIGHT/2
        
        np.savez(str(output_dir / "intrinsics.npz"),
                 fx=fx, fy=fy, cx=cx, cy=cy, width=WIDTH, height=HEIGHT)
        print(f"  Intrinsics saved: fx={fx:.0f} fy={fy:.0f}")
        
        # Settle
        print("  Settling auto-exposure...")
        settle = 0
        while pipeline.isRunning() and settle < 20:
            if rgbQueue.tryGet() is not None:
                depthQueue.tryGet()
                settle += 1
        
        print(f"  Recording... move camera slowly!\n")
        start_time = time.time()
        
        while pipeline.isRunning() and running:
            elapsed = time.time() - start_time
            if elapsed >= args.duration:
                break
            
            rgb_msg = rgbQueue.tryGet()
            depth_msg = depthQueue.tryGet()
            
            if rgb_msg is None or depth_msg is None:
                time.sleep(0.001)
                continue
            
            rgb = rgb_msg.getCvFrame()
            depth_raw = depth_msg.getFrame()
            
            # Save frame
            np.savez_compressed(
                str(output_dir / f"frame_{frame_count:06d}.npz"),
                rgb=rgb, depth=depth_raw, timestamp=np.array([time.time()])
            )
            frame_count += 1
            
            # Preview
            remaining = args.duration - elapsed
            cv2.putText(rgb, f"REC {frame_count} frames | {remaining:.0f}s left",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.circle(rgb, (WIDTH - 20, 20), 8, (0, 0, 255), -1)  # Red dot
            cv2.imshow("Recording", rgb)
            
            if frame_count % 30 == 0:
                print(f"  {frame_count} frames | {elapsed:.0f}s / {args.duration}s")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        if pipeline.isRunning():
            pipeline.stop()
    
    cv2.destroyAllWindows()
    
    duration = time.time() - start_time
    fps = frame_count / duration if duration > 0 else 0
    
    print(f"\n{'='*50}")
    print(f"  Recording Complete")
    print(f"  Frames: {frame_count} | Duration: {duration:.1f}s | FPS: {fps:.1f}")
    print(f"  Output: {output_dir}/")
    print(f"{'='*50}")
    print(f"\nNext: python3 step5b_benchmark.py --input {output_dir}")


if __name__ == "__main__":
    main()
