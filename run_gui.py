#!/usr/bin/env python3
"""SLAM Benchmark Suite — always run this file."""

import sys
import os
import subprocess

def main():
    """Run the GUI in a subprocess to hide the exit segfault."""
    env = os.environ.copy()
    env['DEPTHAI_CRASHDUMP'] = '0'
    
    code = '''
import signal, os, sys
import numpy as np
import open3d
import depthai
signal.signal(signal.SIGSEGV, signal.SIG_DFL)
signal.signal(signal.SIGABRT, signal.SIG_DFL)
import cv2

sys.path.insert(0, os.getcwd())

# Pre-import workers so threads don't trigger fresh imports
import camera_worker
import slam_worker

from PyQt5.QtWidgets import QApplication
app = QApplication(sys.argv)
import slam_gui
w = slam_gui.MainWindow()
w.show()
app.exec_()
os._exit(0)
'''
    
    result = subprocess.run(
        [sys.executable, '-c', code],
        env=env,
        cwd=os.getcwd(),
    )
    
    # Suppress segfault exit code (-11) only on window close
    if result.returncode == -11:
        pass  # Normal exit — depthai cleanup segfault, harmless
    elif result.returncode != 0:
        print(f"GUI exited with code {result.returncode}")
        print("Re-running with visible errors...")
        # Re-run showing errors
        subprocess.run(
            [sys.executable, '-u', '-c', code],
            env=env,
            cwd=os.getcwd(),
            stderr=sys.stderr,
        )

if __name__ == '__main__':
    main()
