from dataclasses import dataclass
import os


def _get_env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


def _get_env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None:
        return default
    return int(val)


def _get_env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None:
        return default
    return float(val)


@dataclass
class PointCloudConfig:
    """
    Algorithm-focused point cloud config.

    Keep this dataclass independent from runtime/system integration details
    so the point cloud algorithm can be reused across robot platforms.
    """

    enabled: bool = True
    fps: float = 4.0
    source_frame: str = "head_camera_link"
    target_frame: str = "base_link"
    enforce_base_origin: bool = True
    stride: int = 6
    depth_scale: float = 0.001
    z_min: float = 0.15
    z_max: float = 3.00
    sample_mode: str = "hybrid"
    voxel_size: float = 0.03
    feature_ratio: float = 0.35
    max_points: int = 25000
    export_raw: bool = False
    raw_max_points: int = 120000

    @staticmethod
    def from_env() -> "PointCloudConfig":
        return PointCloudConfig(
            enabled=_get_env_bool("MMK2_PC_ENABLE", True),
            fps=max(0.5, _get_env_float("MMK2_PC_FPS", 4.0)),
            source_frame=os.environ.get("MMK2_PC_SOURCE_FRAME", "head_camera_link"),
            target_frame=os.environ.get("MMK2_PC_TARGET_FRAME", "base_link"),
            enforce_base_origin=_get_env_bool("MMK2_PC_ENFORCE_BASE_ORIGIN", True),
            stride=max(1, _get_env_int("MMK2_PC_STRIDE", 6)),
            depth_scale=max(1e-6, _get_env_float("MMK2_PC_DEPTH_SCALE", 0.001)),
            z_min=max(0.0, _get_env_float("MMK2_PC_Z_MIN", 0.15)),
            z_max=max(0.05, _get_env_float("MMK2_PC_Z_MAX", 3.0)),
            sample_mode=os.environ.get("MMK2_PC_SAMPLE_MODE", "hybrid").strip().lower(),
            voxel_size=max(1e-4, _get_env_float("MMK2_PC_VOXEL_SIZE", 0.03)),
            feature_ratio=float(min(1.0, max(0.0, _get_env_float("MMK2_PC_FEATURE_RATIO", 0.35)))),
            max_points=max(1000, _get_env_int("MMK2_PC_MAX_POINTS", 25000)),
            export_raw=_get_env_bool("MMK2_PC_EXPORT_RAW", False),
            raw_max_points=max(1000, _get_env_int("MMK2_PC_RAW_MAX_POINTS", 120000)),
        )
