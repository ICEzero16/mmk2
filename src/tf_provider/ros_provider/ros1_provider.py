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
class Ros1ProviderConfig:
    timeout_s: float = 0.3
    cache_ttl_s: float = 0.1
    buffer_cache_s: float = 5.0
    node_name: str = "tf_provider_ros1"

    @staticmethod
    def from_env() -> "Ros1ProviderConfig":
        return Ros1ProviderConfig(
            timeout_s=max(
                0.01,
                _get_env_float(
                    "MMK2_TF_ROS1_TIMEOUT",
                    _get_env_float("MMK2_PC_ROS1_TIMEOUT", 0.3),
                ),
            ),
            cache_ttl_s=max(
                0.0,
                _get_env_float(
                    "MMK2_TF_ROS1_CACHE_TTL",
                    _get_env_float("MMK2_PC_ROS1_CACHE_TTL", 0.1),
                ),
            ),
            buffer_cache_s=max(
                0.1,
                _get_env_float(
                    "MMK2_TF_ROS1_BUFFER_CACHE",
                    _get_env_float("MMK2_PC_ROS1_BUFFER_CACHE", 5.0),
                ),
            ),
            node_name=os.environ.get(
                "MMK2_TF_ROS1_NODE_NAME",
                os.environ.get("MMK2_PC_ROS1_NODE_NAME", "tf_provider_ros1"),
            ),
        )


class Ros1TransformProvider:
    def __init__(self, config: Ros1ProviderConfig):
        self.config = config
        self._cache = {}

        try:
            import rospy
            import tf2_ros
        except Exception as e:
            raise RuntimeError(
                "ROS1 provider requires rospy + tf2_ros. "
                f"Import failed: {e}"
            )

        self._rospy = rospy
        self._tf2_ros = tf2_ros

        if not rospy.core.is_initialized():
            rospy.init_node(config.node_name, anonymous=True, disable_signals=True)

        self._buffer = tf2_ros.Buffer(cache_time=rospy.Duration(config.buffer_cache_s))
        self._listener = tf2_ros.TransformListener(self._buffer)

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
                self._rospy.Time(0),
                timeout=self._rospy.Duration(self.config.timeout_s),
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
