"""Load Pts3dCamView from MASt3R outputs."""

from pathlib import Path
from typing import Optional

import numpy as np

from ..view import Pts3dCamView


def _load_confidence(output_dir: Path, rack_name: str) -> Optional[np.ndarray]:
    """Load confidence map for a rack, handling both [H,W] and [1,H,W] shapes."""
    conf_path = output_dir / f"conf_{rack_name}.npy"
    if not conf_path.exists():
        return None
    conf = np.load(conf_path)
    # Handle [1, H, W] -> squeeze to [H, W]
    if conf.ndim == 3 and conf.shape[0] == 1:
        conf = conf[0]
    return conf


def load_mast3r_frame(
    output_dir: str,
    rack_name: str,
    confidence_threshold: float = 0.01,
    K: Optional[np.ndarray] = None,
    orig_image_size: Optional[tuple] = None,
) -> Pts3dCamView:
    """Load a single camera view from a MASt3R output directory.

    Points are filtered by confidence threshold (when conf file exists) to
    produce a sparse, scene-relevant point cloud similar to Flow3r output.

    Args:
        output_dir: Path to output directory (e.g., "mast3r_outputs/frame_0000")
        rack_name: Rack name (e.g., "rack_132")
        confidence_threshold: Filter points below this confidence (default: 0.01).
            Only applied when conf file exists.
        K: Camera intrinsic matrix [3, 3] for the resized image. If None, FOV defaults to 60°.
        orig_image_size: Original image size (W, H) before resize, used to scale K.

    Returns:
        Pts3dCamView with points in camera local coordinates.
    """
    output_dir = Path(output_dir)

    pts3d_path = output_dir / f"pts3d_{rack_name}.npy"
    pts3d = np.load(pts3d_path)  # [H, W, 3]

    H, W = pts3d.shape[:2]
    pts_flat = pts3d.reshape(-1, 3)

    # Build validity mask: Z > 0
    valid = pts_flat[:, 2] > 0

    # Apply confidence filtering if conf file exists
    conf = _load_confidence(output_dir, rack_name)
    if conf is not None:
        conf_flat = conf.reshape(-1)
        valid = valid & (conf_flat > confidence_threshold)

    valid_indices = np.where(valid)[0]

    # Pixel coordinates from flat indices
    xs = valid_indices % W
    ys = valid_indices // W
    pixel_coords = np.stack([xs, ys], axis=1).astype(np.float32)

    # Camera is identity (points already in view-centric coords)
    extrinsic = np.eye(4, dtype=np.float64)

    return Pts3dCamView(
        pts3d=pts_flat[valid].astype(np.float32),
        pts_pixel_coords=pixel_coords,
        fov=np.deg2rad(60),  # default, override with set_fov_from_intrinsics
        extrinsic=extrinsic,
        height=H,
        width=W,
        metadata={
            "rack_name": rack_name,
            "source": "mast3r",
        },
    )
