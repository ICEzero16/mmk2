import time
import numpy as np
import requests


class TfHttpClient:
    def __init__(self, tf_url: str, timeout_s: float = 0.8, cache_ttl_s: float = 0.2):
        self.tf_url = tf_url
        self.timeout_s = float(timeout_s)
        self.cache_ttl_s = float(cache_ttl_s)
        self._cache = {}

    def get_transform(self, target_frame: str, source_frame: str) -> np.ndarray:
        """
        Return ^target T_source from TF HTTP server.
        """
        key = (target_frame, source_frame)
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None:
            cached_ts, cached_mat = cached
            if now - cached_ts <= self.cache_ttl_s:
                return cached_mat

        try:
            resp = requests.get(
                self.tf_url,
                params={"target": target_frame, "source": source_frame},
                timeout=self.timeout_s,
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
            # Graceful degradation: use stale cache if available.
            if cached is not None:
                return cached[1]
            raise
