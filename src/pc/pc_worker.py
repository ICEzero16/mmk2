import base64
import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np

from .pc_config import PointCloudConfig
from .pc_geometry import depth_to_points_and_colors, downsample_points, transform_points
from .pc_tf_client import TfHttpClient


class PointCloudWorker:
    """
    Build point cloud in background from latest RGBD frame and TF.
    """

    def __init__(
        self,
        frame_provider: Callable[[], Optional[Tuple[int, np.ndarray, np.ndarray]]],
        camera_intrinsic: np.ndarray,
        config: PointCloudConfig,
        log_fn: Optional[Callable[[str], None]] = None,
    ):
        self.frame_provider = frame_provider
        self.K = np.array(camera_intrinsic, dtype=np.float64)
        self.config = config
        self.log_fn = log_fn or (lambda _: None)

        self.tf_client = TfHttpClient(
            tf_url=config.tf_url,
            timeout_s=config.tf_timeout_s,
            cache_ttl_s=config.tf_cache_ttl_s,
        )

        self._payload_lock = threading.Lock()
        self._latest_payload = None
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

    def get_latest_error(self):
        with self._payload_lock:
            return self._latest_error

    def _set_latest_payload(self, payload):
        with self._payload_lock:
            self._latest_payload = payload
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
            f"source={self.config.source_frame}, target={self.config.target_frame}"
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

                points_optical, colors_rgb = depth_to_points_and_colors(
                    depth_mm=depth,
                    rgb_bgr=rgb,
                    camera_intrinsic=self.K,
                    stride=self.config.stride,
                    depth_scale=self.config.depth_scale,
                    z_min=self.config.z_min,
                    z_max=self.config.z_max,
                )
                if points_optical.shape[0] == 0:
                    self._set_error("no valid depth points")
                    time.sleep(0.05)
                    continue

                # Query ^target T_source, then source -> target.
                T_target_source = self.tf_client.get_transform(
                    target_frame=self.config.target_frame,
                    source_frame=self.config.source_frame,
                )
                points_target = transform_points(T_target_source, points_optical)
                points_target, colors_rgb = downsample_points(
                    points_target, colors_rgb, self.config.max_points
                )

                payload = {
                    "ok": True,
                    "frame_id": int(frame_id),
                    "num_points": int(points_target.shape[0]),
                    "target_frame": self.config.target_frame,
                    "source_frame": self.config.source_frame,
                    "origin_frame": "base_link" if self.config.target_frame == "base_link" else self.config.target_frame,
                    "origin_xyz": [0.0, 0.0, 0.0],
                    "points_f32_b64": self._to_base64(points_target.astype(np.float32, copy=False)),
                    "colors_u8_b64": self._to_base64(colors_rgb.astype(np.uint8, copy=False)),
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
