import numpy as np


def depth_to_points_and_colors(
    depth_mm: np.ndarray,
    rgb_bgr: np.ndarray,
    camera_intrinsic: np.ndarray,
    stride: int,
    depth_scale: float,
    z_min: float,
    z_max: float,
):
    """
    Build point cloud in camera optical frame from aligned depth image.

    Returns
    -------
    points_optical : np.ndarray, shape (N, 3), float32
    colors_rgb_u8 : np.ndarray, shape (N, 3), uint8
    """
    if depth_mm is None:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
    if depth_mm.ndim == 3:
        depth_mm = depth_mm[..., 0]

    h, w = depth_mm.shape[:2]
    u = np.arange(0, w, stride, dtype=np.int32)
    v = np.arange(0, h, stride, dtype=np.int32)
    uu, vv = np.meshgrid(u, v)

    z = depth_mm[vv, uu].astype(np.float32) * float(depth_scale)
    valid = np.isfinite(z) & (z > float(z_min)) & (z < float(z_max))
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    fx = float(camera_intrinsic[0, 0])
    fy = float(camera_intrinsic[1, 1])
    cx = float(camera_intrinsic[0, 2])
    cy = float(camera_intrinsic[1, 2])

    x = (uu.astype(np.float32) - cx) * z / fx
    y = (vv.astype(np.float32) - cy) * z / fy

    points = np.stack([x, y, z], axis=-1)[valid].astype(np.float32)

    if rgb_bgr is None:
        colors = np.full((points.shape[0], 3), 200, dtype=np.uint8)
    else:
        sampled_bgr = rgb_bgr[vv, uu, :]
        sampled_rgb = sampled_bgr[..., ::-1]
        colors = sampled_rgb[valid].astype(np.uint8)

    return points, colors


def transform_points(T_target_source: np.ndarray, points_source: np.ndarray) -> np.ndarray:
    """
    Transform points with matrix ^target T_source.
    """
    if points_source.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    R = T_target_source[:3, :3].astype(np.float32)
    t = T_target_source[:3, 3].astype(np.float32)
    return (points_source @ R.T) + t


def downsample_points(points: np.ndarray, colors: np.ndarray, max_points: int):
    if points.shape[0] <= max_points:
        return points, colors
    idx = np.linspace(0, points.shape[0] - 1, max_points, dtype=np.int32)
    return points[idx], colors[idx]
