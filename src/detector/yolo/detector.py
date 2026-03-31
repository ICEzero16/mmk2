import cv2

from .config import DEFAULT_YOLO_CONFIG


class YoloDetector:
    """YOLO 检测器，统一输出 detect(frame) 接口（纯2D）。"""

    def __init__(self, model_path=None):
        from ultralytics import YOLO

        if model_path is None:
            model_path = DEFAULT_YOLO_CONFIG["model_path"]
        self.model = YOLO(model_path)

    def detect(self, frame):
        result = self.model(frame)[0]
        vis_frame = result.plot()
        names = result.names
        data = result.boxes.data.cpu().numpy()

        detections = []
        if data is None or len(data) == 0:
            cv2.putText(vis_frame, "No Ids", (0, 64), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            return vis_frame, detections

        for i in range(len(data)):
            object_type_int = int(data[i][-1])
            object_type_str = names[object_type_int]

            x1 = int(data[i][0])
            x2 = int(data[i][2])
            y1 = int(data[i][1])
            y2 = int(data[i][3])

            detections.append(
                {
                    "class": object_type_str,
                    "confidence": float(data[i][-2]),
                    "id": None,
                    "bbox": {"x1": x1, "x2": x2, "y1": y1, "y2": y2},
                }
            )

        return vis_frame, detections
