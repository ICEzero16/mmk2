from typing import Dict, Optional, Sequence

import cv2

from .config import DEFAULT_MANUAL_BBOX_CONFIG


class ManualBBoxDetector:
    """手动框选检测器：通过 selectROI 在 RGB 图像上画框，输出统一 detections。"""

    def __init__(
        self,
        class_name=None,
        confidence=None,
        persist_selection=None,
        window_name=None,
        show_crosshair=None,
        from_center=None,
        default_bbox=None,
        enable_interactive_select=None,
    ):
        if class_name is None:
            class_name = DEFAULT_MANUAL_BBOX_CONFIG["class_name"]
        if confidence is None:
            confidence = DEFAULT_MANUAL_BBOX_CONFIG["confidence"]
        if persist_selection is None:
            persist_selection = DEFAULT_MANUAL_BBOX_CONFIG["persist_selection"]
        if window_name is None:
            window_name = DEFAULT_MANUAL_BBOX_CONFIG["window_name"]
        if show_crosshair is None:
            show_crosshair = DEFAULT_MANUAL_BBOX_CONFIG["show_crosshair"]
        if from_center is None:
            from_center = DEFAULT_MANUAL_BBOX_CONFIG["from_center"]
        if enable_interactive_select is None:
            enable_interactive_select = bool(DEFAULT_MANUAL_BBOX_CONFIG.get("enable_interactive_select", True))

        self.class_name = str(class_name)
        self.confidence = float(confidence)
        self.persist_selection = bool(persist_selection)
        self.window_name = str(window_name)
        self.show_crosshair = bool(show_crosshair)
        self.from_center = bool(from_center)
        self.enable_interactive_select = bool(enable_interactive_select)
        self._bbox = self._normalize_bbox(default_bbox)

    @staticmethod
    def _normalize_bbox(
        bbox: Optional[Sequence[int]],
    ) -> Optional[Dict[str, int]]:
        if bbox is None:
            return None

        if isinstance(bbox, dict):
            if not all(k in bbox for k in ("x1", "y1", "x2", "y2")):
                return None
            return {
                "x1": int(bbox["x1"]),
                "y1": int(bbox["y1"]),
                "x2": int(bbox["x2"]),
                "y2": int(bbox["y2"]),
            }

        try:
            if len(bbox) != 4:
                return None
            x1, y1, x2, y2 = [int(v) for v in bbox]
        except Exception:
            return None
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    @staticmethod
    def _clip_bbox(
        bbox: Dict[str, int],
        width: int,
        height: int,
    ) -> Optional[Dict[str, int]]:
        x1 = int(max(0, min(width - 1, int(bbox["x1"]))))
        y1 = int(max(0, min(height - 1, int(bbox["y1"]))))
        x2 = int(max(0, min(width, int(bbox["x2"]))))
        y2 = int(max(0, min(height, int(bbox["y2"]))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    def set_bbox(self, bbox: Sequence[int]) -> bool:
        normalized = self._normalize_bbox(bbox)
        if normalized is None:
            return False
        self._bbox = normalized
        return True

    def clear_bbox(self) -> None:
        self._bbox = None

    def _select_bbox(self, frame) -> Optional[Dict[str, int]]:
        # OpenCV selectROI controls:
        # - Drag with mouse to draw.
        # - ENTER / SPACE to confirm.
        # - ESC to cancel.
        x, y, w, h = cv2.selectROI(
            self.window_name,
            frame,
            showCrosshair=self.show_crosshair,
            fromCenter=self.from_center,
        )
        if w < 2 or h < 2:
            return None
        return {"x1": int(x), "y1": int(y), "x2": int(x + w), "y2": int(y + h)}

    def detect(self, frame):
        height, width = frame.shape[:2]
        bbox = self._bbox
        if bbox is None:
            if not self.enable_interactive_select:
                return []
            bbox = self._select_bbox(frame)
            if bbox is None:
                return []

        clipped = self._clip_bbox(bbox, width=width, height=height)
        if clipped is None:
            self._bbox = None
            return []

        if self.persist_selection:
            self._bbox = dict(clipped)
        else:
            self._bbox = None

        return [
            {
                "class": self.class_name,
                "confidence": self.confidence,
                "id": None,
                "bbox": clipped,
            }
        ]
