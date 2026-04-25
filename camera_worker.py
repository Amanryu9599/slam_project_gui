"""
Camera worker — runs in a separate thread.
This file is imported ONLY inside the camera thread to avoid
depthai signal handler conflicts with PyQt5.
"""

import time
import numpy as np
import depthai as dai


def run_camera(frame_callback, intrinsics_callback, status_callback, error_callback, stop_flag):
    """Run camera loop. Called from a thread.
    
    Args:
        frame_callback(rgb, depth): called with each frame
        intrinsics_callback(fx, fy, cx, cy): called once with intrinsics
        status_callback(msg): called with status messages
        error_callback(msg): called on error
        stop_flag: list with one bool — [False]. Set [True] to stop.
    """
    WIDTH, HEIGHT = 640, 400
    
    try:
        pipeline = dai.Pipeline()
        camRgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        lc = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        rc = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        
        rO = camRgb.requestOutput((WIDTH, HEIGHT), type=dai.ImgFrame.Type.BGR888p)
        lO = lc.requestFullResolutionOutput()
        rRO = rc.requestFullResolutionOutput()
        
        st = pipeline.create(dai.node.StereoDepth)
        lO.link(st.left)
        rRO.link(st.right)
        st.setRectification(True)
        st.setLeftRightCheck(True)
        st.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        st.setOutputSize(WIDTH, HEIGHT)
        
        rQ = rO.createOutputQueue()
        dQ = st.depth.createOutputQueue()
        
        with pipeline:
            pipeline.start()
            
            cal = pipeline.getDefaultDevice().readCalibration()
            try:
                K = cal.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, WIDTH, HEIGHT)
                fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
            except:
                fx, fy, cx, cy = 500.0, 500.0, WIDTH / 2, HEIGHT / 2
            
            intrinsics_callback(fx, fy, cx, cy)
            status_callback(f"Camera started: {WIDTH}x{HEIGHT}")
            
            fc = 0
            t0 = time.time()
            
            while pipeline.isRunning() and not stop_flag[0]:
                rm = rQ.tryGet()
                dm = dQ.tryGet()
                if rm is not None and dm is not None:
                    frame_callback(rm.getCvFrame(), dm.getFrame())
                    fc += 1
                    if fc % 30 == 0:
                        fps = fc / (time.time() - t0)
                        status_callback(f"Camera: {fps:.1f} FPS | Frame {fc}")
                else:
                    time.sleep(0.001)
            
            if pipeline.isRunning():
                pipeline.stop()
    
    except Exception as e:
        error_callback(str(e))
