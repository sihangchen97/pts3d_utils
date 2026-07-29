"""Quick test script for pts3d_utils."""

import numpy as np

from pts3d_utils import Pts3dCamView, align_to_view, compute_similarity_transform, backproject_pts3d


def test_view():
    """Test Pts3dCamView creation and properties."""
    pts3d = np.random.randn(100, 3).astype(np.float32)
    pts_pixel_coords = np.random.randint(0, 100, size=(100, 2)).astype(np.float32)
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, 3] = [1.0, 2.0, 3.0]

    view = Pts3dCamView(
        pts3d=pts3d,
        pts_pixel_coords=pts_pixel_coords,
        fov=np.deg2rad(60),
        extrinsic=extrinsic,
        height=480,
        width=640,
    )

    assert view.R.shape == (3, 3)
    assert view.t.shape == (3, 1)
    assert np.allclose(view.camera_position, [1.0, 2.0, 3.0])
    assert view.pts3d_world.shape == (100, 3)
    assert view.aspect == 640 / 480
    print("  [PASS] Pts3dCamView creation and properties")


def test_similarity_transform():
    """Test compute_similarity_transform."""
    # Create known transform
    R_true = np.eye(3)
    t_true = np.array([1.0, 2.0, 3.0])
    s_true = 2.0

    pts = np.random.randn(100, 3)
    A = pts  # target
    B = (pts - t_true) / s_true @ R_true.T  # source: A = s * R @ B + t

    R, t, s = compute_similarity_transform(A, B)
    transformed = s * (B @ R.T) + t

    error = np.mean(np.linalg.norm(A - transformed, axis=1))
    assert error < 1e-10, f"Transform error too large: {error}"
    print("  [PASS] compute_similarity_transform")


def test_backproject():
    """Test backproject_pts3d."""
    H, W = 480, 640
    fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0

    # Create synthetic depth map
    depth = np.random.rand(H, W).astype(np.float32) * 10.0
    pts3d = np.zeros((H, W, 3), dtype=np.float32)
    pts3d[:, :, 2] = depth  # Z = depth

    rgb = np.random.randint(0, 256, size=(H, W, 3), dtype=np.uint8)

    pts_valid, cols_valid, indices = backproject_pts3d(pts3d, rgb, fx, fy, cx, cy)

    assert len(pts_valid) > 0
    assert pts_valid.shape == (len(pts_valid), 3)
    assert cols_valid.shape == (len(pts_valid), 3)
    print("  [PASS] backproject_pts3d")


def test_align():
    """Test align_to_view."""
    # Create target view (identity)
    pts3d_target = np.random.randn(100, 3).astype(np.float32)
    target_view = Pts3dCamView(
        pts3d=pts3d_target,
        pts_pixel_coords=np.random.randint(0, 100, size=(100, 2)).astype(np.float32),
        fov=np.deg2rad(60),
        extrinsic=np.eye(4, dtype=np.float64),
        height=480,
        width=640,
    )

    # Create source view (same points, different pose)
    R_cam = np.eye(3)
    t_cam = np.array([0.5, 0.3, -1.0])
    src_extrinsic = np.eye(4, dtype=np.float64)
    src_extrinsic[:3, :3] = R_cam
    src_extrinsic[:3, 3] = t_cam

    src_view = Pts3dCamView(
        pts3d=pts3d_target.copy(),
        pts_pixel_coords=np.random.randint(0, 100, size=(100, 2)).astype(np.float32),
        fov=np.deg2rad(60),
        extrinsic=src_extrinsic,
        height=480,
        width=640,
    )

    aligned_view, info = align_to_view(
        src_view, target_view,
        static_pairs=(pts3d_target, pts3d_target),
        use_ransac=False,
    )

    assert aligned_view is not None
    assert "alignment_error" in info
    print("  [PASS] align_to_view")


if __name__ == "__main__":
    print("Running pts3d_utils tests...")
    test_view()
    test_similarity_transform()
    test_backproject()
    test_align()
    print("All tests passed!")
