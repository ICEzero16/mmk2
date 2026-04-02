from typing import Dict, List, Optional, Sequence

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
        multi_select_enabled=None,
        max_boxes=None,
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
        if multi_select_enabled is None:
            multi_select_enabled = bool(DEFAULT_MANUAL_BBOX_CONFIG.get("multi_select_enabled", True))
        if max_boxes is None:
            max_boxes = DEFAULT_MANUAL_BBOX_CONFIG.get("max_boxes")

        self.class_name = str(class_name)
        self.confidence = float(confidence)
        self.persist_selection = bool(persist_selection)
        self.window_name = str(window_name)
        self.show_crosshair = bool(show_crosshair)
        self.from_center = bool(from_center)
        self.enable_interactive_select = bool(enable_interactive_select)
        self.multi_select_enabled = bool(multi_select_enabled)
        self.max_boxes = None if max_boxes in (None, "") else max(1, int(max_boxes))
        self._bboxes = self._normalize_bboxes(default_bbox)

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

    def _normalize_bboxes(self, raw) -> List[Dict[str, int]]:
        if raw is None:
            return []

        if isinstance(raw, dict) and all(k in raw for k in ("x1", "y1", "x2", "y2")):
            one = self._normalize_bbox(raw)
            return [one] if one is not None else []

        if isinstance(raw, (list, tuple)):
            # Case 1: one bbox [x1,y1,x2,y2]
            if len(raw) == 4 and not isinstance(raw[0], dict):
                one = self._normalize_bbox(raw)
                return [one] if one is not None else []

            # Case 2: list of bboxes
            out = []
            for item in raw:
                one = self._normalize_bbox(item)
                if one is not None:
                    out.append(one)
            return out

        return []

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
        self._bboxes = [normalized]
        return True

    def set_bboxes(self, bboxes: Sequence[Sequence[int]]) -> bool:
        normalized = self._normalize_bboxes(bboxes)
        if len(normalized) == 0:
            return False
        self._bboxes = normalized
        return True

    def add_bbox(self, bbox: Sequence[int]) -> bool:
        normalized = self._normalize_bbox(bbox)
        if normalized is None:
            return False
        self._bboxes.append(normalized)
        return True

    def clear_bbox(self) -> None:
        self._bboxes = []

    def clear_bboxes(self) -> None:
        self._bboxes = []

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

    def _select_bboxes(self, frame) -> List[Dict[str, int]]:
        if self.multi_select_enabled and hasattr(cv2, "selectROIs"):
            rois = cv2.selectROIs(
                self.window_name,
                frame,
                showCrosshair=self.show_crosshair,
                fromCenter=self.from_center,
            )
            out = []
            try:
                for roi in rois:
                    x, y, w, h = [int(v) for v in roi]
                    if w >= 2 and h >= 2:
                        out.append({"x1": x, "y1": y, "x2": x + w, "y2": y + h})
            finally:
                try:
                    cv2.destroyWindow(self.window_name)
                except Exception:
                    pass
            return out

        one = self._select_bbox(frame)
        return [] if one is None else [one]

    def detect(self, frame):
        height, width = frame.shape[:2]
        bboxes = list(self._bboxes)
        if len(bboxes) == 0:
            if not self.enable_interactive_select:
                return []
            bboxes = self._select_bboxes(frame)
            if len(bboxes) == 0:
                return []

        clipped_bboxes = []
        for bbox in bboxes:
            clipped = self._clip_bbox(bbox, width=width, height=height)
            if clipped is not None:
                clipped_bboxes.append(clipped)

        if len(clipped_bboxes) == 0:
            self._bboxes = []
            return []

        if self.max_boxes is not None:
            clipped_bboxes = clipped_bboxes[: self.max_boxes]

        if self.persist_selection:
            self._bboxes = [dict(item) for item in clipped_bboxes]
        else:
            self._bboxes = []

        detections = []
        for idx, bbox in enumerate(clipped_bboxes):
            detections.append(
                {
                "class": self.class_name,
                "confidence": self.confidence,
                "id": idx,
                "bbox": bbox,
                }
            )
        return detections
