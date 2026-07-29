"""Alignment tools for Pts3dCamView.

Core functionality:
- align_to_view: Align source view to target view coordinates
- compute_similarity_transform: SVD-based similarity transform (s, R, t)
- backproject_pts3d: Back-project pixel coordinates + depth to 3D points
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .view import Pts3dCamView


# ============================================================
# Back-projection
# ============================================================

def backproject_pts3d(
    pts3d: np.ndarray,
    rgb: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project using pixel coords + Z depth + real K.

    Args:
        pts3d: [H, W, 3] or [N, 3] point map
        rgb: [H, W, 3] RGB image
        fx, fy, cx, cy: Camera intrinsic parameters

    Returns:
        pts_valid: [N, 3] Valid 3D points (reconstructed with real K)
        cols_valid: [N, 3] RGB colors
        indices: [N] Flat indices of valid points
    """
    if pts3d.ndim == 3:
        H, W = pts3d.shape[:2]
        pts_flat = pts3d.reshape(-1, 3)
        cols_flat = rgb.reshape(-1, 3)
    else:
        # Already flat [N, 3]
        pts_flat = pts3d
        cols_flat = rgb
        H, W = 0, 0

    # Filter valid points (Z > 0)
    valid = pts_flat[:, 2] > 0
    pts_valid = pts_flat[valid].copy()
    cols_valid = cols_flat[valid]

    # Get pixel coordinates
    indices = np.where(valid)[0]
    if H > 0 and W > 0:
        ys = indices // W
        xs = indices % W
    else:
        # No pixel info, use existing X, Y
        return pts_valid, cols_valid, indices

    # Reconstruct: X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy
    Z = pts_valid[:, 2]
    pts_valid[:, 0] = (xs.astype(np.float32) - cx) * Z / fx
    pts_valid[:, 1] = (ys.astype(np.float32) - cy) * Z / fy

    return pts_valid, cols_valid, indices


# ============================================================
# Similarity Transform (SVD)
# ============================================================

def compute_similarity_transform(
    A: np.ndarray,
    B: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute optimal similarity transform (s, R, t) to align B to A.

    Solves: min ||A - (s * R @ B + t)||^2

    Args:
        A: [N, 3] Target points (e.g., frame0 static points in world coords)
        B: [N, 3] Source points (e.g., frame1 static points in cam coords)

    Returns:
        R: [3, 3] Rotation matrix
        t: [3] Translation vector
        s: Scale factor
    """
    assert A.shape == B.shape, f"Shape mismatch: A={A.shape}, B={B.shape}"

    # Centroids
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    # Centered points
    A0 = A - centroid_A
    B0 = B - centroid_B

    # Optimal scale
    scale_A = np.sum(A0 ** 2)
    scale_B = np.sum(B0 ** 2)
    s = np.sqrt(scale_A / scale_B)

    # Covariance matrix for column-vector convention: A = R @ B
    # H = A.T @ B gives R such that R @ B.T ≈ A.T (i.e. R @ b_i ≈ a_i)
    H = A0.T @ B0

    # SVD
    U, S, Vt = np.linalg.svd(H)

    # Rotation
    R = U @ Vt
    # Check for reflection
    if np.linalg.det(R) < 0:
        U[:, -1] = -U[:, -1]
        R = U @ Vt

    # Translation
    t = centroid_A - s * R @ centroid_B

    return R, t, s


def estimate_pose_similarity(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    n_iterations: int = 200,
    n_min: int = 20,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """RANSAC-style similarity transform estimation.

    Args:
        src_pts: [N, 3] Target points (frame0 static points in world coords)
        dst_pts: [N, 3] Source points (frame1 static points in cam coords)
        n_iterations: Number of RANSAC iterations
        n_min: Minimum sample size per iteration

    Returns:
        R: [3, 3] Best rotation matrix
        t: [3] Best translation vector
        s: Best scale factor
        error: Mean alignment error
    """
    n_min = min(n_min, len(src_pts))
    best_R, best_t, best_s = None, None, None
    best_error = float('inf')

    for _ in range(n_iterations):
        indices = np.random.choice(len(src_pts), n_min, replace=False)
        A_sub = src_pts[indices]
        B_sub = dst_pts[indices]

        R, t, s = compute_similarity_transform(A_sub, B_sub)

        # Evaluate on all points
        transformed = s * (dst_pts @ R.T) + t
        error = np.mean(np.linalg.norm(src_pts - transformed, axis=1))

        if error < best_error:
            best_error = error
            best_R, best_t, best_s = R, t, s

    return best_R, best_t, best_s, best_error


# ============================================================
# Point Transformation
# ============================================================

def transform_points(
    pts: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    s: float = 1.0,
) -> np.ndarray:
    """Apply similarity transform to points.

    Args:
        pts: [N, 3] Input points
        R: [3, 3] Rotation matrix
        t: [3] or [3, 1] Translation vector
        s: Scale factor

    Returns:
        [N, 3] Transformed points: s * R @ pts + t
    """
    t = t.ravel()
    return s * (pts @ R.T) + t


def transform_extrinsic(
    R_cam: np.ndarray,
    t_cam: np.ndarray,
    R_world: np.ndarray,
    t_world: np.ndarray,
    s: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform camera extrinsic to world coordinates.

    Given:
        - Camera local extrinsic: (R_cam, t_cam)
        - World transform: (R_world, t_world, s)

    Returns:
        R_new: [3, 3] Rotation in world coordinates
        t_new: [3, 1] Translation in world coordinates
    """
    t_cam = t_cam.ravel()
    t_world = t_world.ravel()

    # The camera pose in world is composed with the similarity transform
    R_new = R_world @ R_cam
    t_new = (s * R_world @ t_cam + t_world).reshape(3, 1)

    return R_new, t_new


def make_extrinsic(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Create a 4x4 extrinsic matrix from R and t.

    Args:
        R: [3, 3] Rotation matrix
        t: [3] or [3, 1] Translation vector

    Returns:
        [4, 4] Extrinsic matrix
    """
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :3] = R
    extrinsic[:3, 3] = t.ravel()
    return extrinsic


# ============================================================
# Main Alignment Function
# ============================================================

def align_to_view(
    src_view: Pts3dCamView,
    target_view: Pts3dCamView,
    pixel_pairs: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    static_pairs: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    use_ransac: bool = True,
    ransac_iterations: int = 200,
    ransac_min_samples: int = 20,
) -> Tuple[Pts3dCamView, Dict[str, Any]]:
    """Align source view to target view coordinates.

    Aligns in world space: converts static pairs to world coords,
    computes similarity transform, updates extrinsic, keeps pts3d in local space.

    Args:
        src_view: Source view to align (e.g., frame1 in local coords)
        target_view: Target/reference view (e.g., frame0 in world coords)
        pixel_pairs: (pixels_target, pixels_src) pixel correspondence [N, 2].
                     3D points are looked up from view.pts3d via pixel coords.
                     Preferred interface - automatically follows scale/transform.
        static_pairs: (pts_target_local, pts_src_local) 3D correspondence [N, 3].
                      Deprecated - use pixel_pairs instead.
        use_ransac: Whether to use RANSAC for robust estimation
        ransac_iterations: Number of RANSAC iterations
        ransac_min_samples: Minimum samples per RANSAC iteration

    Returns:
        aligned_view: Source view with updated extrinsic (pts3d still in local coords)
        info: Dict with 'alignment_error', 'inlier_count', 'R', 't', 's'
    """
    if pixel_pairs is not None:
        pixels_target, pixels_src = pixel_pairs
        pts_target_local = target_view.get_pts3d_at_pixels(pixels_target)
        pts_src_local = src_view.get_pts3d_at_pixels(pixels_src)
    elif static_pairs is not None:
        pts_target_local, pts_src_local = static_pairs
    else:
        raise ValueError(
            "Either pixel_pairs or static_pairs must be provided for alignment. "
            "Use feature matching to find corresponding points between views."
        )

    # Convert both to world coords using their respective extrinsics
    pts_target_world = (target_view.R @ pts_target_local.T).T + target_view.t.ravel()
    pts_src_world = (src_view.R @ pts_src_local.T).T + src_view.t.ravel()

    # Estimate similarity transform in world space
    if use_ransac and len(pts_target_world) > ransac_min_samples:
        R, t, s, error = estimate_pose_similarity(
            pts_target_world, pts_src_world,
            n_iterations=ransac_iterations,
            n_min=ransac_min_samples,
        )
    else:
        R, t, s = compute_similarity_transform(pts_target_world, pts_src_world)
        transformed = s * (pts_src_world @ R.T) + t
        error = np.mean(np.linalg.norm(pts_target_world - transformed, axis=1))

    # Copy source view to preserve all original data
    aligned_view = src_view.copy()

    # Apply scale to pts3d (local coords)
    aligned_view.pts3d = s * src_view.pts3d

    # Update extrinsic:
    # Similarity transform in world space: P_new_world = s * R @ P_old_world + t
    # With P_new_local = s * P_old_local:
    # P_new_world = R_new @ P_new_local + t_new = R_new @ s * P_old_local + t_new
    # = s * R @ P_old_world + t = s * R @ (src_R @ P_old_local + src_t) + t
    # = s * R @ src_R @ P_old_local + s * R @ src_t + t
    # So: R_new = R @ src_R, t_new = s * R @ src_t + t
    R_new = R @ src_view.R
    t_new = s * (R @ src_view.t.ravel()) + t.ravel()
    aligned_view.extrinsic = make_extrinsic(R_new, t_new)

    # Count inliers: compare world coords
    aligned_pts_world = (aligned_view.R @ aligned_view.pts3d.T).T + aligned_view.t.ravel()
    target_pts_world = (target_view.R @ target_view.pts3d.T).T + target_view.t.ravel()
    inlier_count = int(np.sum(np.linalg.norm(aligned_pts_world - target_pts_world, axis=1) < 1.0))

    # Update metadata with alignment info
    aligned_view.metadata["alignment_error"] = float(error)
    aligned_view.metadata["inlier_count"] = inlier_count

    info = {
        "alignment_error": float(error),
        "inlier_count": inlier_count,
        "R": R,
        "t": t.reshape(3, 1),
        "s": float(s),
    }

    return aligned_view, info
