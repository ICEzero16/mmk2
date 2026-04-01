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
    enabled: bool = True
    fps: float = 4.0
    stride: int = 6
    depth_scale: float = 0.001
    z_min: float = 0.15
    z_max: float = 3.00
    max_points: int = 25000
    tf_url: str = "http://127.0.0.1:8765/tf"
    tf_timeout_s: float = 0.8
    tf_cache_ttl_s: float = 0.2
    target_frame: str = "base_link"
    # Query ^target T_source from TF server and transform points from source->target.
    source_frame: str = "head_camera_link"
    enforce_base_origin: bool = True

    @staticmethod
    def from_env() -> "PointCloudConfig":
        return PointCloudConfig(
            enabled=_get_env_bool("MMK2_PC_ENABLE", True),
            fps=max(0.5, _get_env_float("MMK2_PC_FPS", 4.0)),
            stride=max(1, _get_env_int("MMK2_PC_STRIDE", 6)),
            depth_scale=max(1e-6, _get_env_float("MMK2_PC_DEPTH_SCALE", 0.001)),
            z_min=max(0.0, _get_env_float("MMK2_PC_Z_MIN", 0.15)),
            z_max=max(0.05, _get_env_float("MMK2_PC_Z_MAX", 3.0)),
            max_points=max(1000, _get_env_int("MMK2_PC_MAX_POINTS", 25000)),
            tf_url=os.environ.get("MMK2_PC_TF_URL", os.environ.get("MMK2_TF_URL", "http://127.0.0.1:8765/tf")),
            tf_timeout_s=max(0.1, _get_env_float("MMK2_PC_TF_TIMEOUT", 0.8)),
            tf_cache_ttl_s=max(0.0, _get_env_float("MMK2_PC_TF_CACHE_TTL", 0.2)),
            target_frame=os.environ.get("MMK2_PC_TARGET_FRAME", "base_link"),
            source_frame=os.environ.get("MMK2_PC_SOURCE_FRAME", "head_camera_link"),
            enforce_base_origin=_get_env_bool("MMK2_PC_ENFORCE_BASE_ORIGIN", True),
        )
