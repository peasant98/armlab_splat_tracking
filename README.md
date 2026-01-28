# Gaussian Splat Tracking

Real-time camera pose tracking in Gaussian Splats using differentiable rendering.

## Features

- **6D Rotation Representation**: Smooth, singularity-free pose optimization
- **Motion Model**: Constant velocity prediction for fast initialization
- **RGB + Depth Loss**: Robust pose estimation using photometric and geometric cues
- **Viser Visualization**: Interactive 3D visualization with animated camera frustums
- **Sub-degree Accuracy**: ~0.1-0.4 degree rotation error on test trajectories

## Installation

### 1. Create conda environment

```bash
conda create -n splat_tracking python=3.10
conda activate splat_tracking
```

### 2. Install PyTorch (with CUDA)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install gsplat (differentiable Gaussian splatting)

```bash
pip install gsplat
```

### 4. Install other dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Quick Test (6D Rotation Tracking)

```bash
python test_tracking_6d_rotation.py
```

This runs tracking on a 20-frame rotation trajectory and outputs:
- Mean/max rotation error
- Visualization: `tracking_6d_rotation.png`

### Viser Visualization

```bash
python visualize_tracking_viser.py
```

Opens interactive visualization at http://localhost:8080 showing:
- Gaussian splat
- Ground truth camera poses (green frustums)
- Tracked camera poses (blue frustums)
- Playback controls

### Real-time Tracking

```bash
python visualize_tracking_viser_realtime.py
```

Faster version with reduced iterations (~1 FPS tracking).

## Project Structure

```
armlab_splat_tracking/
├── data/
│   └── ankush_room/
│       ├── splat_with_dino.pt      # Gaussian splat with DINO features
│       └── view_database_nerfstudio.pt  # View database for coarse localization
├── splat_localization/
│   ├── database.py                 # View database for coarse matching
│   ├── localizer.py                # Coarse + fine localization
│   ├── renderer.py                 # Differentiable Gaussian splat renderer
│   └── camera_utils.py             # Pose parameterization utilities
├── sequential_tracker.py           # Sequential tracking with motion model
├── test_tracking_6d_rotation.py    # Test script for rotation tracking
├── test_tracking_walk_and_turn.py  # Test script for walk+turn trajectory
├── visualize_tracking_viser.py     # Viser visualization
├── visualize_tracking_viser_realtime.py  # Real-time version
├── requirements.txt
└── README.md
```

## Method

### Pose Representation

Uses 6D rotation representation (first two columns of rotation matrix) which is:
- Continuous and smooth everywhere
- No gimbal lock or singularities
- Better optimization landscape than axis-angle or quaternions

### Tracking Pipeline

1. **Frame 0**: Coarse localization via feature matching to database views
2. **Frame 1+**: Motion model prediction (constant velocity)
3. **All frames**: Differentiable optimization with RGB + Depth loss

### Loss Function

```
L = 0.7 * L1(rendered_rgb, query_rgb) + 0.3 * L1(rendered_depth, query_depth)
```

## Results

| Trajectory | Frames | Rotation Error (mean) | Rotation Error (max) |
|------------|--------|----------------------|---------------------|
| Rotation in place | 20 | 0.08° | 0.14° |
| Walk + turn | 30 | 0.07° | 0.21° |
| Walk + turn + forward | 45 | 0.38° | 1.05° |

## License

MIT
