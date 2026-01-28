# Splat Localization System

Visual localization against Gaussian splats trained with nerfstudio/DIG.

## Installation

### Prerequisites

1. **Conda environment** with nerfstudio and DIG installed:
```bash
conda activate semantic_splatting
```

2. **Required packages** (should already be installed in semantic_splatting env):
```bash
pip install torch torchvision numpy pillow matplotlib scikit-image opencv-python
pip install gsplat  # For Gaussian splatting rendering
```

3. **DINOv3** (optional, for semantic features):
   - The system uses DINOv3 for feature extraction
   - Loaded via torch hub from local path at `/home/arm-beast/Downloads/test_vfm/dinov3`

## Quick Start

### Step 1: Export Splat from DIG Training

If you have a trained DIG model (nerfstudio checkpoint), export it to `.pt` format:

```bash
python export_dig_splat.py \
    --load-config outputs/your_scene/dig/config.yml \
    --output outputs/your_scene/splat_with_dino.pt
```

This exports:
- Gaussian parameters (means, scales, quats, opacities, colors)
- DINO features (64D compressed)
- MLP decoder (to decompress to 1024D)

### Step 2: Build View Database

Build a database of training views for coarse localization:

```python
from splat_localization import SplatRenderer, ViewDatabase

# Load the exported splat
renderer = SplatRenderer('outputs/your_scene/splat_with_dino.pt')

# Build database from nerfstudio config
database = ViewDatabase(renderer)
database.build_from_nerfstudio(
    'outputs/your_scene/dig/config.yml',
    extract_features=False,  # Set True for DINO features (slower)
    max_images=100,          # Limit number of images (None for all)
)

# Save for later use
database.save('outputs/your_scene/view_database.pt')
```

**Important:** Use `build_from_nerfstudio()` instead of `build_from_dataset()` for DIG-trained splats. This ensures correct coordinate system transformations.

### Step 3: Localize Query Images

```python
from splat_localization import SplatRenderer, ViewDatabase, SplatLocalizer
from PIL import Image
import numpy as np

# Load splat and database
renderer = SplatRenderer('outputs/your_scene/splat_with_dino.pt')
database = ViewDatabase.load('outputs/your_scene/view_database.pt', renderer=renderer)

# Create localizer
localizer = SplatLocalizer(renderer, database)

# Load and localize query image
query = np.array(Image.open('query.jpg').convert('RGB'))
result = localizer.localize(
    query,
    intrinsics=database.intrinsics,
    use_coarse=True,
    use_fine=False,  # Set True for pose refinement
)

# Results
print(f"Best match: {result.best_match_image}")
print(f"Confidence: {result.confidence:.3f}")
print(f"Estimated pose:\n{result.pose}")
```

## Example Scripts

### Full Localization Example

```bash
python examples/localization_example.py \
    --splat outputs/ankush_room/splat_with_dino.pt \
    --dataset /home/arm-beast/Downloads/ankush_room \
    --query /path/to/query.jpg \
    --output-dir localization_output
```

### Test with Training Image

```bash
python test_nerfstudio_localization.py
```

This tests that localization correctly identifies training images and returns accurate poses.

## API Reference

### SplatRenderer

Renders Gaussian splats at arbitrary camera poses.

```python
renderer = SplatRenderer(splat_path, device="cuda")

# Render at a specific pose
output = renderer.render(viewmat, intrinsics, render_semantic=True)
# output.rgb: (H, W, 3) RGB image [0, 1]
# output.depth: (H, W) depth map
# output.alpha: (H, W) alpha/opacity
# output.semantic: (H, W, 1024) DINO features (if render_semantic=True)

# Render from spherical coordinates (useful for visualization)
output = renderer.render_from_spherical(
    elevation_deg=30,
    azimuth_deg=45,
    intrinsics=intrinsics,
)
```

### ViewDatabase

Stores training views for fast image retrieval.

```python
database = ViewDatabase(renderer)

# Build from nerfstudio (recommended for DIG splats)
database.build_from_nerfstudio(config_path, extract_features=True)

# Or build from raw dataset (for non-nerfstudio splats)
database.build_from_dataset(dataset_dir, extract_features=True)

# Save/load
database.save('views.pt')
database = ViewDatabase.load('views.pt', renderer=renderer)

# Query nearest views
results = database.query_nearest(query_image, k=5)
for r in results:
    print(f"{r.image_path}: score={r.score:.3f}")
```

### SplatLocalizer

Full localization pipeline.

```python
localizer = SplatLocalizer(renderer, database)

result = localizer.localize(
    query_image,
    intrinsics=intrinsics,
    use_coarse=True,   # Image retrieval
    use_fine=False,    # Pose refinement (requires DINO)
    coarse_k=5,        # Top-k candidates for coarse stage
)

# LocalizationResult fields:
# - pose: (4, 4) estimated world-to-camera matrix
# - confidence: similarity score [0, 1]
# - best_match_image: path to best matching training image
# - coarse_candidates: list of top-k candidates
```

### CameraIntrinsics

Camera parameters.

```python
from splat_localization import CameraIntrinsics

# From explicit values
intrinsics = CameraIntrinsics(
    fx=674.2, fy=675.7,
    cx=360.0, cy=480.0,
    width=720, height=960
)

# From field of view
intrinsics = CameraIntrinsics.from_fov(fov_deg=60, width=800, height=600)

# From transforms.json
with open('transforms.json') as f:
    data = json.load(f)
intrinsics = CameraIntrinsics.from_transforms_json(data)
```

## Coordinate Systems

**Important:** Nerfstudio and gsplat use different coordinate conventions:

| System | Convention |
|--------|------------|
| Nerfstudio | OpenGL: Y up, -Z forward |
| gsplat | OpenCV: Y down, Z forward |

The `build_from_nerfstudio()` method handles this automatically by applying:
```python
# OpenGL to OpenCV conversion
rotation_opencv = rotation_opengl @ diag([1, -1, -1])
```

If you're building from raw `transforms.json`, you may need to apply this conversion manually using `nerfstudio_c2w_to_gsplat_w2c()`.

## Troubleshooting

### Low PSNR / Wrong renders

- **Cause:** Coordinate system mismatch
- **Fix:** Use `build_from_nerfstudio()` instead of `build_from_dataset()`

### "No DINO features found"

- **Cause:** Splat exported without DINO features
- **Fix:** Ensure you're exporting from a DIG checkpoint (not plain 2DGS)

### CUDA out of memory

- **Fix:** Reduce `max_images` when building database
- **Fix:** Set `extract_features=False` to skip DINO extraction

### Localization returns wrong image

- **Cause:** Query image very different from training views
- **Fix:** Ensure query is from similar viewpoint as training data
- **Fix:** Enable DINO features for better semantic matching

## File Structure

```
splat_localization/
├── __init__.py          # Public exports
├── camera_utils.py      # Camera intrinsics, pose utilities
├── dino_utils.py        # DINOv3 feature extraction
├── renderer.py          # SplatRenderer class
├── database.py          # ViewDatabase class
├── localizer.py         # SplatLocalizer class
├── demo.py              # Command-line demo
└── README.md            # This file

# Supporting scripts
export_dig_splat.py              # Export DIG checkpoint to .pt
test_nerfstudio_localization.py  # Test localization
verify_pose_render.py            # Verify coordinate systems
examples/
├── localization_example.py      # Full example script
└── SPLAT_TRAINING_GUIDE.md      # How to train splats
```

## Citation

This system builds on:
- [gsplat](https://github.com/nerfstudio-project/gsplat) - Gaussian splatting library
- [nerfstudio](https://github.com/nerfstudio-project/nerfstudio) - NeRF training framework
- [DIG](https://github.com/jefftan969/dig) - Distilled Feature Fields
- [DINOv2/v3](https://github.com/facebookresearch/dinov2) - Self-supervised vision features
