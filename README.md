# pts3d-utils

Point cloud + Camera view data structure and alignment tools for 3D vision tasks.

## Features

- **Pts3dCamView**: Data class holding point cloud, camera intrinsics/extrinsics, and RGB image
- **align_to_view**: Core alignment function (returns aligned Pts3dCamView)
- **compute_similarity_transform**: SVD-based similarity transform (s, R, t)
- **backproject_pts3d**: Back-project pixel coordinates + depth to 3D points
- **Data Loaders**: Support for Flow3r and MASt3R prediction outputs

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from pts3d_utils import Pts3dCamView, align_to_view, load_flow3r_prediction

# Load views from Flow3r prediction
views = load_flow3r_prediction("path/to/prediction.npz")

# Align source view to target view
aligned = align_to_view(views[0], views[1])

# Access aligned points in world coordinates
pts_world = aligned.pts3d_world
```

## API Reference

### Core Classes

#### `Pts3dCamView`

Data class representing a complete 3D observation from one camera.

**Core Data:**
- `pts3d`: 3D points in camera local coordinates [N, 3]
- `pts_pixel_coords`: Pixel coordinates for each point [N, 2] (x, y)
- `fov`: Vertical field of view in radians
- `extrinsic`: Camera extrinsic matrix (camera -> world) [4, 4]
- `rgb`: Original RGB image [H, W, 3]
- `depth`: Depth map [H, W]
- `height`, `width`: Image dimensions
- `metadata`: User-defined key-value pairs

**Properties:**
- `R`: Rotation matrix [3, 3] from extrinsic
- `t`: Translation vector [3, 1] from extrinsic
- `camera_position`: Camera center in world coordinates [3]
- `pts3d_world`: 3D points in world coordinates [N, 3]
- `aspect`: Width / Height ratio
- `pts_color`: RGB colors sampled from image [N, 3]

### Alignment Functions

#### `align_to_view(source, target, confidence_threshold=0.01)`

Align source view to target view coordinates using similarity transform.

#### `compute_similarity_transform(A, B)`

Compute optimal similarity transform (s, R, t) to align B to A using SVD.

#### `backproject_pts3d(pts3d, rgb, fx, fy, cx, cy)`

Back-project pixel coordinates + depth to 3D points using camera intrinsics.

### Data Loaders

#### `load_flow3r_prediction(prediction_path, confidence_threshold=0.01)`

Load all camera views from a Flow3r prediction.npz file.

#### `load_flow3r_frame(frame_dir, rack_name, confidence_threshold=0.01, fov=None)`

Load a single camera view from a Flow3r output frame directory.

#### `load_mast3r_frame(output_dir, rack_name, confidence_threshold=0.01, K=None, orig_image_size=None)`

Load a single camera view from a MASt3R output directory.

## Project Structure

```
pts3d_utils/
├── pyproject.toml          # Project configuration
├── README.md               # This file
├── src/
│   └── pts3d_utils/
│       ├── __init__.py     # Public API exports
│       ├── view.py         # Pts3dCamView data class
│       ├── align.py        # Alignment functions
│       └── loader/
│           ├── __init__.py
│           ├── flow3r.py   # Flow3r data loader
│           └── mast3r.py   # MASt3R data loader
```
