import cv2
import numpy as np


class ArucoVisualizer:
    """Aruco 可视化：bbox、id、可选 3D axis。"""

    def __init__(self, color=(0, 255, 0), thickness=2, draw_axis=True, axis_length=0.03):
        self.color = color
        self.thickness = thickness
        self.draw_axis = draw_axis
        self.axis_length = axis_length

    def draw(self, frame, detections, camera_intrinsic=None, camera_dist_coeffs=None):
        vis = frame.copy()
        if not detections:
            cv2.putText(vis, "No Aruco detections", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.color, 2, cv2.LINE_AA)
            return vis

        for det in detections:
            bbox = det.get("bbox", {})
            x1 = bbox.get("x1")
            y1 = bbox.get("y1")
            x2 = bbox.get("x2")
            y2 = bbox.get("y2")
            if None in (x1, y1, x2, y2):
                continue

            corners = det.get("corners") or det.get("_corners")
            if corners is not None and len(corners) == 4:
                corners_np = np.array(corners, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis, [corners_np], isClosed=True, color=self.color, thickness=self.thickness)
            else:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), self.color, self.thickness)
            label = f"id:{det.get('id')} class:{det.get('class')}"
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

            if not self.draw_axis:
                continue
            if camera_intrinsic is None or camera_dist_coeffs is None:
                continue

            pose = det.get("pose_6d")
            if not pose:
                continue

            rvec = np.array(pose.get("rvec", []), dtype=np.float32).reshape(3, 1)
            tvec = np.array(pose.get("tvec", []), dtype=np.float32).reshape(3, 1)
            if rvec.shape != (3, 1) or tvec.shape != (3, 1):
                continue
            cv2.drawFrameAxes(vis, camera_intrinsic, camera_dist_coeffs, rvec, tvec, self.axis_length)

        return vis
