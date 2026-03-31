import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def default_pcam2base(target):
    position = np.array([0.283, 0.035, 1.5775])
    rotation = Rotation.from_euler("xyz", [-3.14, 1.2408, 1.5707], degrees=False).as_matrix()
    tmat_cam_head = np.eye(4)
    tmat_cam_head[:3, :3] = rotation
    tmat_cam_head[:3, 3] = position

    point3d = np.array([target[0], target[1], target[2], 1.0])
    posi_world = tmat_cam_head @ point3d
    return posi_world[:3]


class YoloDepthDetector:
    """YOLO 检测器，统一输出 detect(frame, depth, K, dist) 接口。"""

    def __init__(self, model_path="yolo11x.onnx", camera_to_base_fn=None):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.camera_to_base_fn = camera_to_base_fn or default_pcam2base

    def detect(self, frame, img_depth, camera_intrinsic, camera_dist_coeffs):
        result = self.model(frame)[0]
        vis_frame = result.plot()
        names = result.names
        data = result.boxes.data.cpu().numpy()

        detections = []
        if data is None or len(data) == 0:
            cv2.putText(vis_frame, "No Ids", (0, 64), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            return vis_frame, detections

        fx = camera_intrinsic[0, 0]
        fy = camera_intrinsic[1, 1]
        cx = camera_intrinsic[0, 2]
        cy = camera_intrinsic[1, 2]

        for i in range(len(data)):
            object_type_int = int(data[i][-1])
            object_type_str = names[object_type_int]

            center_x = int((data[i][0] + data[i][2]) / 2)
            center_y = int((data[i][1] + data[i][3]) / 2)
            depth_m = img_depth[center_y, center_x] / 1000.0

            z_val = depth_m
            x_val = (center_x - cx) * z_val / fx
            y_val = (center_y - cy) * z_val / fy
            base_xyz = self.camera_to_base_fn([x_val, y_val, z_val])

            w = int(abs(data[i][2] - data[i][0]))
            h = int(abs(data[i][3] - data[i][1]))

            detections.append(
                {
                    "class": "yolo",
                    "confidence": float(data[i][-2]),
                    "id": object_type_str,
                    "x": center_x,
                    "y": center_y,
                    "w": w,
                    "h": h,
                    "XW": (round(base_xyz[0], 4),),
                    "YW": (round(base_xyz[1], 4),),
                    "ZW": (round(base_xyz[2], 4),),
                    "X": x_val,
                    "Y": y_val,
                    "Z": z_val,
                    "R": np.eye(3),
                }
            )

        return vis_frame, detections

