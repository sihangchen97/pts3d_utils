"""Pts3d Utils: Point cloud + Camera view data structure and alignment tools.

Provides:
- Pts3dCamView: Data class holding point cloud, camera intrinsics/extrinsics, and RGB image
- align_to_view: Core alignment function (returns aligned Pts3dCamView)
- load_flow3r_prediction, load_flow3r_frame, load_mast3r_frame: Data loaders
"""

from .view import Pts3dCamView
from .align import align_to_view, compute_similarity_transform, backproject_pts3d
from .loader import load_flow3r_prediction, load_flow3r_frame, load_mast3r_frame

__all__ = [
    "Pts3dCamView",
    "align_to_view",
    "compute_similarity_transform",
    "backproject_pts3d",
    "load_flow3r_prediction",
    "load_flow3r_frame",
    "load_mast3r_frame",
]
