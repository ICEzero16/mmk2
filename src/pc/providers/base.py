from typing import Protocol

import numpy as np


class TransformProvider(Protocol):
    """Common transform provider protocol."""

    def get_transform(self, target_frame: str, source_frame: str) -> np.ndarray:
        """Return 4x4 transform matrix: ^target T_source."""


class IdentityTransformProvider:
    """Transform provider for already-aligned frames."""

    def get_transform(self, target_frame: str, source_frame: str) -> np.ndarray:
        if target_frame != source_frame:
            raise RuntimeError(
                "IdentityTransformProvider requires target_frame == source_frame"
            )
        return np.eye(4, dtype=np.float64)
