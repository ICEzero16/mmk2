from dataclasses import dataclass
import os
import time

import numpy as np
import requests


def _get_env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None:
        return default
    return float(val)


@dataclass
class HttpProviderConfig:
    tf_url: str = "http://127.0.0.1:8765/tf"
    timeout_s: float = 0.8
    cache_ttl_s: float = 0.2

    @staticmethod
    def from_env() -> "HttpProviderConfig":
        return HttpProviderConfig(
            tf_url=os.environ.get(
                "MMK2_TF_HTTP_URL",
                os.environ.get(
                    "MMK2_PC_HTTP_TF_URL",
                    os.environ.get("MMK2_PC_TF_URL", os.environ.get("MMK2_TF_URL", "http://127.0.0.1:8765/tf")),
                ),
            ),
            timeout_s=max(
                0.1,
                _get_env_float(
                    "MMK2_TF_HTTP_TIMEOUT",
                    _get_env_float(
                        "MMK2_PC_HTTP_TIMEOUT",
                        _get_env_float("MMK2_PC_TF_TIMEOUT", 0.8),
                    ),
                ),
            ),
            cache_ttl_s=max(
                0.0,
                _get_env_float(
                    "MMK2_TF_HTTP_CACHE_TTL",
                    _get_env_float(
                        "MMK2_PC_HTTP_CACHE_TTL",
                        _get_env_float("MMK2_PC_TF_CACHE_TTL", 0.2),
                    ),
                ),
            ),
        )


class HttpTransformProvider:
    def __init__(self, config: HttpProviderConfig):
        self.config = config
        self._cache = {}

    def get_transform(self, target_frame: str, source_frame: str) -> np.ndarray:
        key = (target_frame, source_frame)
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None:
            cached_ts, cached_mat = cached
            if now - cached_ts <= self.config.cache_ttl_s:
                return cached_mat

        try:
            resp = requests.get(
                self.config.tf_url,
                params={"target": target_frame, "source": source_frame},
                timeout=self.config.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            if not data.get("ok", False):
                raise RuntimeError(data.get("error", "tf service returned ok=false"))
            T = np.array(data["matrix_4x4"], dtype=np.float64)
            if T.shape != (4, 4):
                raise RuntimeError(f"invalid matrix shape: {T.shape}")
            self._cache[key] = (now, T)
            return T
        except Exception:
            if cached is not None:
                return cached[1]
            raise
