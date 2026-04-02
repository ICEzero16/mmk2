import cv2


class ManualBBoxVisualizer:
    """手动画框可视化：绘制 bbox、class、confidence。"""

    def __init__(self, color=(0, 200, 255), thickness=2):
        self.color = color
        self.thickness = thickness

    def draw(self, frame, detections, **kwargs):
        vis = frame.copy()
        if not detections:
            cv2.putText(vis, "No manual bbox", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.color, 2, cv2.LINE_AA)
            return vis

        for det in detections:
            bbox = det.get("bbox", {})
            x1 = bbox.get("x1")
            y1 = bbox.get("y1")
            x2 = bbox.get("x2")
            y2 = bbox.get("y2")
            if None in (x1, y1, x2, y2):
                continue

            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), self.color, self.thickness)
            label = f"{det.get('class')} {det.get('confidence', 0.0):.2f}"
            cv2.putText(
                vis,
                label,
                (int(x1), max(0, int(y1) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.color,
                1,
                cv2.LINE_AA,
            )
        return vis
