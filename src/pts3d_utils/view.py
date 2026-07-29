"""Pts3dCamView data class."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image


@dataclass
class Pts3dCamView:
    """3D point cloud + Camera view: a complete observation from one camera.

    Core data stored:
        - pts3d: 3D points in camera local coordinates [N, 3]
        - pts_pixel_coords: Pixel coordinates for each point [N, 2] (x, y)
        - fov: Vertical field of view in radians (for camera frustum visualization)
        - extrinsic: Camera extrinsic matrix (camera -> world) [4, 4]
        - rgb: Original RGB image [H, W, 3] (lazy-loaded via load_rgb)
        - depth: Depth map [H, W] (lazy-loaded via load_depth)
        - height: Image height
        - width: Image width
        - metadata: User-defined key-value pairs

    Derived properties:
        - R: Rotation matrix [3, 3] from extrinsic
        - t: Translation vector [3, 1] from extrinsic
        - camera_position: Camera center in world coordinates [3]
        - aspect: Width / Height ratio
        - pts_color: RGB colors sampled from rgb using pts_pixel_coords [N, 3]
    """

    pts3d: np.ndarray
    pts_pixel_coords: np.ndarray
    fov: float  # Vertical field of view in radians
    extrinsic: np.ndarray
    rgb: Optional[np.ndarray] = None
    depth: Optional[np.ndarray] = None
    height: int = 0
    width: int = 0
    metadata: Dict = field(default_factory=dict)

    @property
    def R(self) -> np.ndarray:
        """Rotation matrix [3, 3] from extrinsic (camera-to-world)."""
        return self.extrinsic[:3, :3].copy()

    @property
    def t(self) -> np.ndarray:
        """Translation vector [3, 1] from extrinsic (camera-to-world)."""
        return self.extrinsic[:3, 3:4].copy()

    @property
    def camera_position(self) -> np.ndarray:
        """Camera center in world coordinates [3].

        Extrinsic is camera-to-world, so t is directly the camera position.
        """
        return self.t.ravel()

    @property
    def pts3d_world(self) -> np.ndarray:
        """3D points in world coordinates [N, 3].

        Transforms local points using camera-to-world extrinsic.
        P_world = R @ P_local + t
        """
        return (self.R @ self.pts3d.T).T + self.t.ravel()

    @property
    def aspect(self) -> float:
        """Aspect ratio (width / height)."""
        assert self.height > 0 and self.width > 0, f"height={self.height}, width={self.width}"
        return self.width / self.height

    @property
    def pts_color(self) -> np.ndarray:
        """RGB colors sampled from rgb image using pts_pixel_coords [N, 3].

        Returns gray (128) if rgb is not loaded.
        """
        if self.rgb is None:
            return np.full((len(self.pts3d), 3), 128, dtype=np.uint8)
        x = self.pts_pixel_coords[:, 0].astype(int)
        y = self.pts_pixel_coords[:, 1].astype(int)
        x = np.clip(x, 0, self.width - 1)
        y = np.clip(y, 0, self.height - 1)
        return self.rgb[y, x]

    def set_fov(self, fov: float) -> "Pts3dCamView":
        """Set vertical field of view in radians.

        Args:
            fov: Vertical field of view in radians.

        Returns:
            Self for chaining.
        """
        self.fov = float(fov)
        return self

    def set_fov_from_intrinsics(self, K: np.ndarray) -> "Pts3dCamView":
        """Set FOV from intrinsic matrix K.

        Args:
            K: Camera intrinsic matrix [3, 3].

        Returns:
            Self for chaining.
        """
        fy = K[1, 1]
        if self.height > 0 and fy > 10:
            self.fov = 2 * np.arctan2(self.height / 2, fy)
        return self

    def load_rgb(self, rgb_path: str) -> "Pts3dCamView":
        """Load RGB image from path.

        Args:
            rgb_path: Path to RGB image file.

        Returns:
            Self for chaining.
        """
        self.rgb = np.array(Image.open(rgb_path))
        if self.height == 0 and self.width == 0:
            self.height, self.width = self.rgb.shape[:2]
        return self

    def get_pts3d_at_pixels(
        self, pixels: np.ndarray
    ) -> np.ndarray:
        """Look up 3D points at given pixel coordinates.

        Uses ``pts_pixel_coords`` to build a (u,v) -> index mapping,
        then returns the corresponding rows from ``pts3d``.

        Args:
            pixels: [M, 2] array of (x, y) pixel coordinates.

        Returns:
            [M, 3] 3D points in camera local coordinates.
            Points whose pixel is not found are returned as zeros.
        """
        pixels = np.asarray(pixels, dtype=np.int64)
        if pixels.ndim == 1:
            pixels = pixels.reshape(1, -1)

        # Build hash lookup: (x, y) -> index in pts3d
        lookup = {}
        for idx, (px, py) in enumerate(self.pts_pixel_coords):
            lookup[(int(px), int(py))] = idx

        pts = np.zeros((len(pixels), 3), dtype=self.pts3d.dtype)
        for i, (x, y) in enumerate(pixels):
            j = lookup.get((int(x), int(y)))
            if j is not None:
                pts[i] = self.pts3d[j]
        return pts

    def copy(self) -> "Pts3dCamView":
        """Create a deep copy of this view."""
        return Pts3dCamView(
            pts3d=self.pts3d.copy(),
            pts_pixel_coords=self.pts_pixel_coords.copy(),
            fov=self.fov,
            extrinsic=self.extrinsic.copy(),
            rgb=self.rgb.copy() if self.rgb is not None else None,
            depth=self.depth.copy() if self.depth is not None else None,
            height=self.height,
            width=self.width,
            metadata={**self.metadata},
        )

    def load_depth(self, depth_path: str) -> "Pts3dCamView":
        """Load depth map from path.

        Args:
            depth_path: Path to depth map file (npz/npy/png).

        Returns:
            Self for chaining.
        """
        depth_path = str(depth_path)
        if depth_path.endswith(".npz"):
            self.depth = np.load(depth_path)["depth"]
        elif depth_path.endswith(".npy"):
            self.depth = np.load(depth_path)
        else:
            self.depth = np.array(Image.open(depth_path))
        if self.height == 0 and self.width == 0:
            self.height, self.width = self.depth.shape[:2]
        return self
