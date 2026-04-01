import numpy as np


def depth_to_points_and_colors(
    depth_mm: np.ndarray,
    rgb_bgr: np.ndarray,
    camera_intrinsic: np.ndarray,
    stride: int,
    depth_scale: float,
    z_min: float,
    z_max: float,
    return_scores: bool = False,
):
    """
    Build point cloud in camera optical frame from aligned depth image.

    Returns
    -------
    points_optical : np.ndarray, shape (N, 3), float32
    colors_rgb_u8 : np.ndarray, shape (N, 3), uint8
    edge_scores : np.ndarray, shape (N,), float32 (only when return_scores=True)
    """
    if depth_mm is None:
        empty_p = np.empty((0, 3), dtype=np.float32)
        empty_c = np.empty((0, 3), dtype=np.uint8)
        if return_scores:
            return empty_p, empty_c, np.empty((0,), dtype=np.float32)
        return empty_p, empty_c
    if depth_mm.ndim == 3:
        depth_mm = depth_mm[..., 0]

    h, w = depth_mm.shape[:2]
    u = np.arange(0, w, stride, dtype=np.int32)
    v = np.arange(0, h, stride, dtype=np.int32)
    uu, vv = np.meshgrid(u, v)

    z = depth_mm[vv, uu].astype(np.float32) * float(depth_scale)
    valid = np.isfinite(z) & (z > float(z_min)) & (z < float(z_max))
    if not np.any(valid):
        empty_p = np.empty((0, 3), dtype=np.float32)
        empty_c = np.empty((0, 3), dtype=np.uint8)
        if return_scores:
            return empty_p, empty_c, np.empty((0,), dtype=np.float32)
        return empty_p, empty_c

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

    if return_scores:
        # Structure score proxy: local depth variation on sampled grid.
        # High score means likely edge/corner/geometry change.
        gx = np.abs(np.diff(z, axis=1, prepend=z[:, :1]))
        gy = np.abs(np.diff(z, axis=0, prepend=z[:1, :]))
        scores = (gx + gy)[valid].astype(np.float32)
        return points, colors, scores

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


def hybrid_feature_downsample(
    points: np.ndarray,
    colors: np.ndarray,
    scores: np.ndarray,
    max_points: int,
    voxel_size: float,
    feature_ratio: float,
):
    """
    Hybrid sampler:
    1) voxel grouping for scene coverage
    2) keep high-score (edge/structure) points
    """
    n = int(points.shape[0])
    if n <= max_points:
        return points, colors
    if n == 0:
        return points, colors

    feature_ratio = float(np.clip(feature_ratio, 0.0, 1.0))
    voxel_size = float(max(1e-6, voxel_size))
    if scores is None or scores.shape[0] != n:
        scores = np.zeros((n,), dtype=np.float32)
    else:
        scores = np.asarray(scores, dtype=np.float32)

    # Group points into voxels.
    keys = np.floor(points / voxel_size).astype(np.int32)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    num_vox = int(inverse.max()) + 1

    # Keep one representative per voxel (highest score).
    best_idx = np.full((num_vox,), -1, dtype=np.int32)
    best_score = np.full((num_vox,), -np.inf, dtype=np.float32)
    for i in range(n):
        g = int(inverse[i])
        s = scores[i]
        if s > best_score[g]:
            best_score[g] = s
            best_idx[g] = i
    base_idx = best_idx[best_idx >= 0]

    if base_idx.shape[0] > max_points:
        sel_order = np.argsort(scores[base_idx])[::-1][:max_points]
        idx = base_idx[sel_order]
        return points[idx], colors[idx]

    # Fill remaining budget with top-score points outside base set.
    remain = max_points - int(base_idx.shape[0])
    target_feature = int(max_points * feature_ratio)
    need_feature = max(0, target_feature - int(base_idx.shape[0]))
    fill_k = min(remain, max(need_feature, remain))
    if fill_k <= 0:
        return points[base_idx], colors[base_idx]

    mask = np.ones((n,), dtype=bool)
    mask[base_idx] = False
    cand_idx = np.nonzero(mask)[0]
    if cand_idx.shape[0] == 0:
        return points[base_idx], colors[base_idx]
    if cand_idx.shape[0] > fill_k:
        extra_order = np.argsort(scores[cand_idx])[::-1][:fill_k]
        extra_idx = cand_idx[extra_order]
    else:
        extra_idx = cand_idx

    idx = np.concatenate([base_idx, extra_idx], axis=0)
    return points[idx], colors[idx]
