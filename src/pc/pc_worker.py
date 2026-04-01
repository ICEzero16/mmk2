import base64
import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np

from .pc_config import PointCloudConfig
from .pc_geometry import (
    depth_to_points_and_colors,
    downsample_points,
    hybrid_feature_downsample,
    transform_points,
)
from tf_provider import TfProviderConfig, TransformProvider, build_tf_provider


class PointCloudWorker:
    """
    Build point cloud in background from latest RGBD frame and transform provider.
    """

    def __init__(
        self,
        frame_provider: Callable[[], Optional[Tuple[int, np.ndarray, np.ndarray]]],
        camera_intrinsic: np.ndarray,
        config: PointCloudConfig,
        transform_provider: Optional[TransformProvider] = None,
        tf_provider_config: Optional[TfProviderConfig] = None,
        provider_wrapper_config: Optional[TfProviderConfig] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ):
        self.frame_provider = frame_provider
        self.K = np.array(camera_intrinsic, dtype=np.float64)
        self.config = config
        self.log_fn = log_fn or (lambda _: None)

        if transform_provider is not None:
            self.transform_provider = transform_provider
        else:
            tf_cfg = tf_provider_config or provider_wrapper_config or TfProviderConfig.from_env()
            self.transform_provider = build_tf_provider(
                tf_config=tf_cfg,
                source_frame=self.config.source_frame,
                target_frame=self.config.target_frame,
            )

        self._payload_lock = threading.Lock()
        self._latest_payload = None
        self._latest_raw_payload = None
        self._latest_error = None
        self._last_frame_id = -1
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()

    def get_latest_payload(self):
        with self._payload_lock:
            if self._latest_payload is None:
                return None
            return dict(self._latest_payload)

    def get_latest_raw_payload(self):
        with self._payload_lock:
            if self._latest_raw_payload is None:
                return None
            return dict(self._latest_raw_payload)

    def get_latest_error(self):
        with self._payload_lock:
            return self._latest_error

    def _set_latest_payload(self, payload):
        with self._payload_lock:
            self._latest_payload = payload
            self._latest_error = None

    def _set_latest_raw_payload(self, payload):
        with self._payload_lock:
            self._latest_raw_payload = payload
            self._latest_error = None

    def _set_error(self, msg: str):
        with self._payload_lock:
            self._latest_error = msg

    @staticmethod
    def _to_base64(arr: np.ndarray) -> str:
        return base64.b64encode(arr.tobytes()).decode("ascii")

    def _run_loop(self):
        period_s = 1.0 / max(self.config.fps, 0.5)
        self.log_fn(
            f"PointCloud worker started: fps={self.config.fps}, stride={self.config.stride}, "
            f"mode={self.config.sample_mode}, source={self.config.source_frame}, target={self.config.target_frame}, "
            f"max_points={self.config.max_points}, export_raw={self.config.export_raw}"
        )

        last_error_log_t = 0.0
        while not self._stop_event.is_set():
            tic = time.monotonic()
            try:
                snap = self.frame_provider()
                if snap is None:
                    time.sleep(0.02)
                    continue

                frame_id, rgb, depth = snap
                if frame_id == self._last_frame_id:
                    time.sleep(0.005)
                    continue
                self._last_frame_id = frame_id

                if self.config.sample_mode == "hybrid":
                    points_optical, colors_rgb, edge_scores = depth_to_points_and_colors(
                        depth_mm=depth,
                        rgb_bgr=rgb,
                        camera_intrinsic=self.K,
                        stride=self.config.stride,
                        depth_scale=self.config.depth_scale,
                        z_min=self.config.z_min,
                        z_max=self.config.z_max,
                        return_scores=True,
                    )
                else:
                    points_optical, colors_rgb = depth_to_points_and_colors(
                        depth_mm=depth,
                        rgb_bgr=rgb,
                        camera_intrinsic=self.K,
                        stride=self.config.stride,
                        depth_scale=self.config.depth_scale,
                        z_min=self.config.z_min,
                        z_max=self.config.z_max,
                        return_scores=False,
                    )
                    edge_scores = None
                if points_optical.shape[0] == 0:
                    self._set_error("no valid depth points")
                    time.sleep(0.05)
                    continue

                # Query ^target T_source, then source -> target.
                T_target_source = self.transform_provider.get_transform(
                    target_frame=self.config.target_frame,
                    source_frame=self.config.source_frame,
                )
                points_target = transform_points(T_target_source, points_optical)
                raw_points = points_target
                raw_colors = colors_rgb

                if self.config.export_raw:
                    raw_pub_points, raw_pub_colors = downsample_points(
                        raw_points, raw_colors, self.config.raw_max_points
                    )
                    payload_raw = {
                        "ok": True,
                        "raw": True,
                        "frame_id": int(frame_id),
                        "num_points": int(raw_pub_points.shape[0]),
                        "target_frame": self.config.target_frame,
                        "source_frame": self.config.source_frame,
                        "origin_frame": "base_link"
                        if self.config.target_frame == "base_link"
                        else self.config.target_frame,
                        "origin_xyz": [0.0, 0.0, 0.0],
                        "sample_mode": "raw",
                        "points_f32_b64": self._to_base64(raw_pub_points.astype(np.float32, copy=False)),
                        "colors_u8_b64": self._to_base64(raw_pub_colors.astype(np.uint8, copy=False)),
                        "ts_unix": time.time(),
                    }
                    self._set_latest_raw_payload(payload_raw)
                else:
                    self._set_latest_raw_payload(None)

                if self.config.sample_mode == "hybrid":
                    points_pub, colors_pub = hybrid_feature_downsample(
                        raw_points,
                        raw_colors,
                        edge_scores,
                        self.config.max_points,
                        self.config.voxel_size,
                        self.config.feature_ratio,
                    )
                else:
                    points_pub, colors_pub = downsample_points(
                        raw_points, raw_colors, self.config.max_points
                    )

                payload = {
                    "ok": True,
                    "frame_id": int(frame_id),
                    "num_points": int(points_pub.shape[0]),
                    "num_points_raw": int(raw_points.shape[0]),
                    "target_frame": self.config.target_frame,
                    "source_frame": self.config.source_frame,
                    "origin_frame": "base_link"
                    if self.config.target_frame == "base_link"
                    else self.config.target_frame,
                    "origin_xyz": [0.0, 0.0, 0.0],
                    "sample_mode": self.config.sample_mode,
                    "points_f32_b64": self._to_base64(points_pub.astype(np.float32, copy=False)),
                    "colors_u8_b64": self._to_base64(colors_pub.astype(np.uint8, copy=False)),
                    "ts_unix": time.time(),
                }
                self._set_latest_payload(payload)
            except Exception as e:
                msg = str(e)
                self._set_error(msg)
                now = time.monotonic()
                if now - last_error_log_t > 1.5:
                    self.log_fn(f"PointCloud worker error: {msg}")
                    last_error_log_t = now

            dt = time.monotonic() - tic
            time.sleep(max(0.001, period_s - dt))
