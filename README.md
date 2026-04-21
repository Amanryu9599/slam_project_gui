# SLAM Benchmark Suite

**OAK-D S2 + Jetson Nano 8GB + DepthAI 3.5 + Open3D 0.14.1**

A complete SLAM system with GUI and CLI for running, recording, and benchmarking multiple point cloud registration algorithms on edge hardware.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Hardware Requirements](#hardware-requirements)
3. [Build Guide (Step by Step)](#build-guide)
4. [Usage — GUI Mode](#gui-mode)
5. [Usage — CLI Mode](#cli-mode)
6. [Algorithms](#algorithms)
7. [Output Files & Formats](#output-files)
8. [Troubleshooting & Known Issues](#troubleshooting)
9. [Lessons Learned](#lessons-learned)
10. [Version Control](#version-control)
11. [Future Work](#future-work)

---

## Project Structure

```
slam_project_gui/
│
├── slam_gui.py               # GUI — PyQt5 version (main GUI)
├── slam_gui_tk.py            # GUI — Tkinter version (fallback)
├── slam_worker.py            # SLAM engine (algorithms + registration)
├── camera_worker.py          # Camera thread helper (used by Tkinter GUI)
├── slam.py                   # CLI application (no GUI)
├── run_gui.py                # Launcher for PyQt5 GUI (signal fix)
│
├── step1_camera_test.py      # Test: OAK-D S2 camera connection
├── step2_pointcloud_test.py  # Test: RGB-D → point cloud conversion
├── step3_registration_test.py # Test: frame-to-frame ICP/GICP
├── step4_live_slam.py        # Test: full live SLAM pipeline
├── step5a_record.py          # Test: recording RGB-D frames
├── step5b_benchmark.py       # Test: benchmark all algorithms
│
├── README.md                 # This file
├── .gitignore                # Git exclusions
│
├── slam_output/              # (generated) SLAM maps & trajectories
├── recording/                # (generated) Recorded RGB-D frames
└── benchmark_results/        # (generated) Benchmark comparison data
```

---

## Hardware Requirements

| Component | Specification |
|-----------|--------------|
| **Board** | Jetson Nano 8GB (JetPack 5.x/6.x) |
| **Camera** | OAK-D S2 (Luxonis) via USB3 |
| **OS** | Ubuntu 22.04 (aarch64) |
| **Display** | Monitor connected (for GUI + Open3D viewer) |

---

## Build Guide

### Step 1: System Dependencies

These should already be on your Jetson with JetPack:

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv python3-pyqt5 \
    libgl1-mesa-glx libglib2.0-0
```

### Step 2: Verify System Packages

Before creating the venv, check that the system has the required packages:

```bash
# These come pre-installed on Jetson or via apt
python3 -c "import open3d; print(f'open3d {open3d.__version__}')"   # Should be 0.14.1
python3 -c "import depthai; print(f'depthai {depthai.__version__}')" # Should be 3.5.0
python3 -c "from PyQt5.QtWidgets import QApplication; print('PyQt5 OK')"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"      # Should be 1.x
```

If depthai is missing:
```bash
pip install depthai --break-system-packages
```

If open3d is missing:
```bash
sudo apt install python3-open3d
# Or: pip install open3d --break-system-packages
```

### Step 3: Create Virtual Environment

**CRITICAL:** The venv MUST use `--system-site-packages` to access system PyQt5, open3d, and depthai. And numpy MUST stay below version 2.0.

```bash
# Create venv with system package access
python3 -m venv ~/slam_venv --system-site-packages

# Activate
source ~/slam_venv/bin/activate

# Install ONLY these — and pin numpy to 1.x
pip install "numpy<2" opencv-python-headless Pillow

# VERIFY everything works
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"         # Must be 1.x NOT 2.x
python3 -c "import open3d; print(f'open3d {open3d.__version__}')"       # 0.14.1
python3 -c "import depthai; print(f'depthai {depthai.__version__}')"     # 3.5.0
python3 -c "import cv2; print(f'opencv {cv2.__version__}')"             # headless version
python3 -c "from PyQt5.QtWidgets import QApplication; print('PyQt5 OK')"
```

**Why these specific constraints:**
- `--system-site-packages`: PyQt5, open3d 0.14.1, and depthai 3.5.0 are system installs that can't easily be pip-installed on aarch64
- `"numpy<2"`: Open3D 0.14.1 was built against numpy 1.x ABI. Numpy 2.x changes the C ABI and causes **segfaults** in open3d's ICP registration
- `opencv-python-headless`: The regular `opencv-python` bundles its own Qt which conflicts with PyQt5, causing `qt.qpa.plugin: Could not load the Qt platform plugin "xcb"` crash
- `Pillow`: Required by the Tkinter GUI for image display

### Step 4: Verify ICP Works

This is the critical test — if this fails, nothing else will work:

```bash
source ~/slam_venv/bin/activate
python3 -c "
import numpy as np, open3d as o3d
pcd1 = o3d.geometry.PointCloud()
pcd1.points = o3d.utility.Vector3dVector(np.random.randn(1000,3))
pcd1.estimate_normals()
pcd2 = o3d.geometry.PointCloud()
pcd2.points = o3d.utility.Vector3dVector(np.random.randn(1000,3)+0.1)
pcd2.estimate_normals()
r = o3d.pipelines.registration.registration_icp(
    pcd1, pcd2, 0.5, np.eye(4),
    o3d.pipelines.registration.TransformationEstimationPointToPlane())
print(f'ICP OK: fitness={r.fitness:.3f}')
"
```

If this prints `ICP OK: fitness=0.9xx` you're good. If it segfaults, your numpy version is wrong (check with `python3 -c "import numpy; print(numpy.__version__)"`).

### Step 5: Test Camera

```bash
python3 step1_camera_test.py
```

You should see a live RGB + Depth window. Press 'q' to quit.

**If camera doesn't connect:**
- Check USB3 cable (USB2 may not work)
- Run `lsusb | grep Movidius`
- Ensure only one DepthAI application is running

### Step 6: Test Step by Step

Run each step in order — don't skip ahead:

```bash
python3 step1_camera_test.py           # Camera connection
python3 step2_pointcloud_test.py       # Point cloud from single frame
python3 step3_registration_test.py     # Two-frame ICP alignment
python3 step4_live_slam.py --max-frames 100  # Full SLAM pipeline
python3 step5a_record.py --duration 15 --output test_rec  # Record
python3 step5b_benchmark.py --input test_rec --algos icp gicp  # Benchmark
```

### Step 7: Run the GUI

```bash
python3 slam_gui.py    # PyQt5 version
# OR
python3 slam_gui_tk.py  # Tkinter version (if PyQt5 has issues)
```

---

## GUI Mode

### PyQt5 GUI (`slam_gui.py`)

```bash
source ~/slam_venv/bin/activate
python3 slam_gui.py
```

### Tkinter GUI (`slam_gui_tk.py`)

```bash
source ~/slam_venv/bin/activate
python3 slam_gui_tk.py
```

Both GUIs have the same 5 tabs:

### Camera Tab
- **Start Camera**: Opens OAK-D S2 stream
- **Save Snapshot**: Saves current RGB frame as PNG
- Shows live RGB + Depth side by side
- Displays intrinsics (fx, fy, cx, cy) and depth range

### SLAM Tab
- **Algorithm**: Choose ICP, GICP, Colored ICP, NDT, or FPFH+RANSAC
- **Voxel**: Map detail level (0.01m = 1cm recommended, 0.008 for finer)
- **Max frames**: Set to 0 for unlimited, or a number to auto-stop
- **Output**: Folder name for saving maps
- **Start SLAM**: Begins live mapping (camera must be running)
- **Open Final Map**: Opens the saved .ply in Open3D viewer after SLAM stops
- **Live Stats**: Fitness, RMSE, ms/frame, map points, keyframes, good/skip count

### Record Tab
- **Duration**: Recording length in seconds
- **Output folder**: Where to save frames
- **Start Recording**: Records RGB-D frames for benchmark replay
- Shows progress bar and frame count

### Benchmark Tab
- **Input folder**: Path to recorded frames
- **Browse**: File dialog to select folder
- **Algorithms**: Checkboxes to select which to run
- **Run Benchmark**: Processes all selected algorithms on the same data
- Shows results table with metrics for comparison

### Viewer Tab
- **Open .ply File**: Load and view any point cloud file
- **Open Benchmark Folder**: Browse benchmark results, view each algorithm's map

---

## CLI Mode

```bash
source ~/slam_venv/bin/activate

# Live SLAM
python3 slam.py slam --algo icp --max-frames 300
python3 slam.py slam --algo gicp --voxel 0.008

# Record RGB-D feed
python3 slam.py record --duration 30 --output desk_scan

# Benchmark all algorithms on recorded data
python3 slam.py benchmark --input desk_scan
python3 slam.py benchmark --input desk_scan --algos icp gicp colored_icp
```

---

## Algorithms

| Key | Name | Speed | Accuracy | Best For |
|-----|------|-------|----------|----------|
| `icp` | Multi-scale Point-to-Plane ICP | Fast | High | General purpose (**recommended**) |
| `gicp` | Generalized ICP | Medium | High | Structured environments (walls, floors) |
| `colored_icp` | Color-aware ICP | Medium | High | Textured/colorful scenes |
| `ndt` | NDT multi-scale | Fast | Good | Large environments |
| `fpfh_ransac` | FPFH + RANSAC + ICP | Slow | Very High | Large motion between frames |

### Algorithm Selection Guide
- **Start with `icp`** — fastest, most reliable on Jetson Nano
- **Use `colored_icp`** if your scene has distinct colors/textures
- **Use `fpfh_ransac`** if you need to handle fast/jerky camera motion
- **Avoid `gicp`** for real-time on Jetson — it's heavier than ICP for marginal benefit

---

## Output Files

### SLAM Output (`slam_output/`)
| File | Format | Description |
|------|--------|-------------|
| `final_map.ply` | PLY point cloud | Final accumulated 3D map |
| `trajectory.txt` | TUM format | Camera poses (timestamp tx ty tz qx qy qz qw) |
| `map_0000.ply` | PLY | Auto-saved snapshot (every 30s) |

### Recording Output (`recording/`)
| File | Format | Description |
|------|--------|-------------|
| `intrinsics.npz` | NumPy compressed | Camera calibration (fx, fy, cx, cy) |
| `frame_NNNNNN.npz` | NumPy compressed | RGB + depth + timestamp per frame |

### Benchmark Output (`benchmark_results/`)
| File | Format | Description |
|------|--------|-------------|
| `report.json` | JSON | All metrics for all algorithms |
| `<algo>/map.ply` | PLY | Point cloud map built by each algorithm |

### Viewing Point Clouds
```bash
# Open3D viewer
python3 -c "import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('slam_output/final_map.ply')])"

# MeshLab (install: sudo apt install meshlab)
meshlab slam_output/final_map.ply

# CloudCompare
cloudcompare.CloudCompare slam_output/final_map.ply
```

**Open3D viewer controls:** Left drag = rotate, Scroll = zoom, Middle drag = pan, Q = quit

---

## Troubleshooting

### Segfault on import or ICP

**Symptom:** `Segmentation fault (core dumped)` when running any script.

**Cause:** numpy 2.x is installed. Open3D 0.14.1 was built against numpy 1.x ABI.

**Fix:**
```bash
source ~/slam_venv/bin/activate
pip install "numpy<2" --force-reinstall
python3 -c "import numpy; print(numpy.__version__)"  # Must be 1.x
```

### Qt platform plugin error

**Symptom:** `qt.qpa.plugin: Could not load the Qt platform plugin "xcb"`

**Cause:** `opencv-python` (non-headless) bundles its own Qt that conflicts with system PyQt5.

**Fix:**
```bash
pip install opencv-python-headless --force-reinstall
```

### Camera not found

**Symptom:** `No DepthAI device found` or device crashes.

**Fix:**
- Ensure USB3 cable (not USB2)
- `lsusb | grep Movidius` to check connection
- Kill any other depthai processes: `pkill -f depthai`
- Unplug and replug the camera
- Check `dmesg | tail` for USB errors

### DepthAI API errors (PresetMode, getMxId)

**Symptom:** `AttributeError: 'depthai.node.PresetMode' has no attribute 'HIGH_DENSITY'`

**Cause:** DepthAI v3.5 has a completely different API from v2.x.

**Solution:** All scripts in this project use the v3 API:
- `dai.node.Camera` (not `ColorCamera`/`MonoCamera`)
- `.build(socket)` + `.requestOutput()` (not property setters)
- `.createOutputQueue()` (not `XLinkOut` nodes)
- `pipeline.start()` / `pipeline.stop()` (not `dai.Device(pipeline)`)

### Clock sync errors (apt)

**Symptom:** `Release file is not valid yet (invalid for another Xh)`

**Cause:** Jetson Nano has no battery-backed RTC.

**Fix:**
```bash
sudo date -s "2026-04-27 12:00:00"  # Set to current time
sudo apt install fake-hwclock        # Persist across reboots
```

### GUI closes when starting SLAM (PyQt5)

**Symptom:** Window closes immediately when clicking "Start SLAM" with no error message.

**Cause:** depthai's signal handler conflicts with open3d in threads. Only happens with numpy 2.x.

**Fix:** Ensure numpy is 1.x (see first troubleshooting item).

### Exit segfault message

**Symptom:** `Segmentation fault (core dumped)` printed when closing the GUI.

**Cause:** depthai's destructor conflicts with Qt cleanup. Harmless — the app works fine, this only happens on exit.

**Note:** The `os._exit(0)` in closeEvent prevents this in most cases. The Tkinter GUI (`slam_gui_tk.py`) does not have this issue.

---

## Lessons Learned

These are the critical things we discovered during development:

### 1. numpy version is EVERYTHING
Open3D 0.14.1 on aarch64 was compiled against numpy 1.x C ABI. Installing numpy 2.x causes silent segfaults in ICP registration — no error message, just `Segmentation fault`. Always pin `"numpy<2"`.

### 2. opencv-python vs opencv-python-headless
Regular `opencv-python` bundles Qt5 libraries that conflict with system PyQt5. Always use `opencv-python-headless` when PyQt5 is needed.

### 3. DepthAI v3 API is completely different from v2
If you see examples using `ColorCamera`, `MonoCamera`, `XLinkOut`, or `dai.Device(pipeline)` — those are v2 examples and won't work with depthai 3.5.0. Use the v3 API as shown in our scripts.

### 4. --system-site-packages is mandatory
On Jetson, PyQt5, open3d, and depthai are system installs that are very hard to pip-install into a venv. Using `--system-site-packages` when creating the venv lets them be shared.

### 5. pip will silently upgrade numpy
When you `pip install opencv-python-headless`, pip may upgrade numpy to 2.x as a dependency. Always install with `pip install "numpy<2" opencv-python-headless` to prevent this.

### 6. Voxel size tuning matters enormously
- Registration: 0.05m voxels (coarse, fast)
- Map display: 0.01m voxels (fine, detailed)
- Using the same fine voxels for both causes OOM on Jetson Nano
- Solution: two-pass approach — coarse cloud for ICP, fine cloud for map

### 7. Move the camera SLOWLY
Frame-to-frame ICP needs ~80% overlap between consecutive frames. Normal hand movement is too fast. Move at 2-3 cm/second for best results. The GUI shows "SLOW DOWN!" warnings when fitness drops.

### 8. Jetson Nano thermal throttling
Running all benchmark algorithms back-to-back causes thermal throttling. The benchmark system includes a 3-second cooldown between algorithms.

### 9. Multi-scale ICP is essential
Single-pass ICP with tight correspondence distance fails on large motions. Two-pass (coarse 0.20m → fine 0.08m) with 30 iterations each gives much better results.

### 10. depthai signal handler conflicts
depthai installs a custom SIGSEGV handler for crash dumps. This conflicts with both PyQt5 and Tkinter during cleanup. The Tkinter GUI avoids this entirely. The PyQt5 GUI uses `os._exit(0)` to force-quit before destructors run.

---

## Version Control

### Initial Setup
```bash
cd ~/slam_project_gui
git init
git add slam_gui.py slam_gui_tk.py slam_worker.py camera_worker.py slam.py
git add step1_camera_test.py step2_pointcloud_test.py step3_registration_test.py
git add step4_live_slam.py step5a_record.py step5b_benchmark.py
git add run_gui.py README.md .gitignore
git commit -m "Complete SLAM Benchmark Suite

- PyQt5 + Tkinter GUIs with 5 tabs (Camera, SLAM, Record, Benchmark, Viewer)
- CLI with slam/record/benchmark modes
- 5 algorithms: ICP, GICP, ColoredICP, NDT, FPFH+RANSAC
- Tested on Jetson Nano 8GB + OAK-D S2 + DepthAI 3.5"
```

### Push to GitHub
```bash
# Create repo on github.com first (don't add README)
git remote add origin https://github.com/YOUR_USERNAME/slam-benchmark.git
git branch -M main
git push -u origin main
```

### After Making Changes
```bash
git add -A
git commit -m "description of changes"
git push
```

### Useful Git Commands
```bash
git status                # See what changed
git diff                  # See exact changes
git log --oneline         # View commit history
git stash                 # Temporarily shelve changes
git stash pop             # Restore shelved changes
```

### What's in .gitignore
Large generated files are excluded from git:
- Point clouds (`.ply`, `.pcd`) — regenerate with SLAM
- Recordings (`frame_*.npz`) — re-record with camera
- Benchmark results — re-run benchmark
- Virtual environments — rebuild per machine
- Python cache (`__pycache__/`)

---

## Future Work

- [ ] **Web viewer** — Flask + Three.js to view point clouds from laptop browser
- [ ] **Loop closure detection** — Fix drift when camera returns to starting position
- [ ] **IMU integration** — Use OAK-D S2's IMU for better pose estimation
- [ ] **Mesh reconstruction** — Convert point clouds to solid triangle meshes

---

## Tips for Best Results

1. **Move SLOWLY** — 2-3 cm/second, smooth and steady
2. **Good lighting** — depth quality drops in dark areas
3. **Textured scenes** — plain white walls are hard for registration
4. **Start with ICP** — fastest and most reliable on Jetson
5. **Voxel 0.01** for good detail/speed balance
6. **Watch fitness** — stay above 0.6 for good map quality
7. **Record first, then benchmark** — ensures fair comparison
8. **Commit often** — git helps track what works
