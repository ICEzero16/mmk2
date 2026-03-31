import cv2
import numpy as np

from .config import DEFAULT_ARUCO_CONFIG


class ArucoDepthDetector:
    """Aruco 检测器，统一输出 detect(frame) 接口（纯2D）。"""

    def __init__(self, aruco_dict=None):
        if aruco_dict is None:
            aruco_dict = DEFAULT_ARUCO_CONFIG["aruco_dict"]
        aruco_dict_pre = cv2.aruco.getPredefinedDictionary(aruco_dict)
        self._detector = cv2.aruco.ArucoDetector(aruco_dict_pre, cv2.aruco.DetectorParameters())

    def detect(self, frame):
        vis_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)

        detections = []
        if ids is None or len(ids) == 0:
            cv2.putText(vis_frame, "No Ids", (0, 64), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            return vis_frame, detections

        corners_int = np.array(corners).astype(np.int32)
        cv2.drawContours(vis_frame, corners_int, -1, (0, 255, 0), 3)
        cv2.aruco.drawDetectedMarkers(vis_frame, corners, ids)

        for i in range(len(ids)):
            marker_id = int(ids[i][0])
            x_coords = corners[i][0][:, 0].astype(int)
            y_coords = corners[i][0][:, 1].astype(int)
            x1, x2 = int(np.min(x_coords)), int(np.max(x_coords))
            y1, y2 = int(np.min(y_coords)), int(np.max(y_coords))

            detections.append(
                {
                    "class": "aruco",
                    "confidence": 1.0,
                    "id": marker_id,
                    "bbox": {
                        "x1": x1,
                        "x2": x2,
                        "y1": y1,
                        "y2": y2,
                    },
                    # 给后处理使用（Aruco 6D 位姿求解）
                    "_corners": corners[i][0].astype(float).tolist(),
                }
            )
        return vis_frame, detections

