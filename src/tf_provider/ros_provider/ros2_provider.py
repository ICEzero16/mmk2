from dataclasses import dataclass
import os
import time

import numpy as np

from .common import transform_to_matrix


def _get_env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None:
        return default
    return float(val)


@dataclass
class Ros2ProviderConfig:
    timeout_s: float = 0.3
    cache_ttl_s: float = 0.1
    buffer_cache_s: float = 5.0
    node_name: str = "tf_provider_ros2"

    @staticmethod
    def from_env() -> "Ros2ProviderConfig":
        return Ros2ProviderConfig(
            timeout_s=max(
                0.01,
                _get_env_float(
                    "MMK2_TF_ROS2_TIMEOUT",
                    _get_env_float("MMK2_PC_ROS2_TIMEOUT", 0.3),
                ),
            ),
            cache_ttl_s=max(
                0.0,
                _get_env_float(
                    "MMK2_TF_ROS2_CACHE_TTL",
                    _get_env_float("MMK2_PC_ROS2_CACHE_TTL", 0.1),
                ),
            ),
            buffer_cache_s=max(
                0.1,
                _get_env_float(
                    "MMK2_TF_ROS2_BUFFER_CACHE",
                    _get_env_float("MMK2_PC_ROS2_BUFFER_CACHE", 5.0),
                ),
            ),
            node_name=os.environ.get(
                "MMK2_TF_ROS2_NODE_NAME",
                os.environ.get("MMK2_PC_ROS2_NODE_NAME", "tf_provider_ros2"),
            ),
        )


class Ros2TransformProvider:
    def __init__(self, config: Ros2ProviderConfig):
        self.config = config
        self._cache = {}

        try:
            import rclpy
            from rclpy.duration import Duration
            from rclpy.time import Time
            import tf2_ros
        except Exception as e:
            raise RuntimeError(
                "ROS2 provider requires rclpy + tf2_ros. "
                f"Import failed: {e}"
            )

        self._rclpy = rclpy
        self._Duration = Duration
        self._Time = Time

        if not rclpy.ok():
            rclpy.init(args=None)

        self._node = rclpy.create_node(config.node_name)
        self._buffer = tf2_ros.Buffer(cache_time=Duration(seconds=config.buffer_cache_s))
        self._listener = tf2_ros.TransformListener(self._buffer, self._node, spin_thread=True)

    def get_transform(self, target_frame: str, source_frame: str) -> np.ndarray:
        key = (target_frame, source_frame)
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None:
            cached_ts, cached_mat = cached
            if now - cached_ts <= self.config.cache_ttl_s:
                return cached_mat

        try:
            tf_msg = self._buffer.lookup_transform(
                target_frame,
                source_frame,
                self._Time(),
                timeout=self._Duration(seconds=self.config.timeout_s),
            )
            tr = tf_msg.transform.translation
            q = tf_msg.transform.rotation
            T = transform_to_matrix(
                translation=(tr.x, tr.y, tr.z),
                rotation_quat_xyzw=(q.x, q.y, q.z, q.w),
            )
            self._cache[key] = (now, T)
            return T
        except Exception:
            if cached is not None:
                return cached[1]
            raise
