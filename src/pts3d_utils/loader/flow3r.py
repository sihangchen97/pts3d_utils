"""Load Pts3dCamView from Flow3r prediction outputs."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..view import Pts3dCamView


def load_flow3r_prediction(
    prediction_path: str,
    confidence_threshold: float = 0.01,
) -> List[Pts3dCamView]:
    """Load all camera views from a Flow3r prediction.

    Args:
        prediction_path: Path to prediction.npz (e.g., "flow3r_outputs/frame_0000/prediction.npz")
        confidence_threshold: Filter points below this confidence.

    Returns:
        List of Pts3dCamView, one per camera.
    """
    prediction_path = Path(prediction_path)

    data = np.load(prediction_path)
    local_points = data["local_points"]  # [N, H, W, 3] cam
    conf = data["conf"]                 # [N, H, W]
    camera_poses = data["camera_poses"]  # [N, 4, 4]

    n_cam = local_points.shape[0]
    views = []

    for i in range(n_cam):
        pts_local = local_points[i]
        conf_map = conf[i]
        extrinsic = camera_poses[i]
        H, W = pts_local.shape[:2]

        pts_flat = pts_local.reshape(-1, 3)
        conf_flat = conf_map.reshape(-1)

        valid = conf_flat > confidence_threshold
        valid_indices = np.where(valid)[0]
        
        # Pixel coordinates from flat indices
        xs = valid_indices % W
        ys = valid_indices // W
        pixel_coords = np.stack([xs, ys], axis=1).astype(np.float32)

        views.append(Pts3dCamView(
            pts3d=pts_flat[valid].astype(np.float32),
            pts_pixel_coords=pixel_coords,
            fov=np.deg2rad(60),  # Default FOV, override with set_fov_from_intrinsics if K available
            extrinsic=extrinsic.astype(np.float64),
            height=H,
            width=W,
            metadata={
                "source": "flow3r",
            },
        ))

    return views


def load_flow3r_frame(
    frame_dir: str,
    rack_name: str,
    confidence_threshold: float = 0.01,
    fov: Optional[float] = None,
) -> Pts3dCamView:
    """Load a single camera view from a Flow3r output frame directory.

    Args:
        frame_dir: Path to frame directory (e.g., "flow3r_outputs/frame_0000")
        rack_name: Rack name (e.g., "rack_132")
        confidence_threshold: Filter points below this confidence.
        fov: Vertical field of view in radians. If None, defaults to 60 degrees.

    Returns:
        Pts3dCamView with points in camera local coordinates.
    """
    frame_dir = Path(frame_dir)

    # Load prediction
    prediction_path = frame_dir / "prediction.npz"
    data = np.load(prediction_path)
    local_points = data["local_points"]  # [N, H, W, 3]
    conf = data["conf"]                  # [N, H, W]
    camera_poses = data["camera_poses"]  # [N, 4, 4]

    # Find rack index from meta.json
    rack_to_idx: Dict[str, int] = {}
    meta_path = frame_dir / "meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        rack_names = meta.get("rack_names") or meta.get("racks", [])
        rack_to_idx = {name: i for i, name in enumerate(rack_names)}

    if rack_name in rack_to_idx:
        idx = rack_to_idx[rack_name]
    else:
        # Try to infer from file order
        all_racks = sorted(frame_dir.glob("rgb_*.png"))
        rack_files = [f.stem.replace("rgb_", "") for f in all_racks]
        assert rack_name in rack_files, f"Rack '{rack_name}' not found in {frame_dir}"
        idx = rack_files.index(rack_name)

    pts_local = local_points[idx]
    conf_map = conf[idx]
    extrinsic = camera_poses[idx]
    H, W = pts_local.shape[:2]

    pts_flat = pts_local.reshape(-1, 3)
    conf_flat = conf_map.reshape(-1)

    valid = conf_flat > confidence_threshold
    valid_indices = np.where(valid)[0]

    # Pixel coordinates from flat indices
    xs = valid_indices % W
    ys = valid_indices // W
    pixel_coords = np.stack([xs, ys], axis=1).astype(np.float32)

    return Pts3dCamView(
        pts3d=pts_flat[valid].astype(np.float32),
        pts_pixel_coords=pixel_coords,
        fov=fov if fov is not None else np.deg2rad(60),
        extrinsic=extrinsic.astype(np.float64),
        height=H,
        width=W,
        metadata={
            "rack_name": rack_name,
            "source": "flow3r",
        },
    )
