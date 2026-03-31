import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .config import DEFAULT_ARUCO_CONFIG


class ArucoPostProcessor:
    """Aruco 后处理：基于相机参数计算 6D 位姿。"""

    def __init__(self, marker_size=None):
        if marker_size is None:
            marker_size = DEFAULT_ARUCO_CONFIG["marker_size"]
        self.marker_size = marker_size

    def _marker_points(self):
        s = self.marker_size / 2.0
        return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)

    def process(self, detections, camera_intrinsic=None, camera_dist_coeffs=None):
        if camera_intrinsic is None or camera_dist_coeffs is None:
            return detections

        marker_points = self._marker_points()
        processed = []
        for det in detections:
            item = dict(det)
            corners = item.get("_corners")
            if corners is None:
                item["pose_6d"] = None
                item.pop("_corners", None)
                processed.append(item)
                continue

            item["corners"] = corners
            corners_np = np.array(corners, dtype=np.float32)
            ok, rvec, tvec = cv2.solvePnP(
                marker_points, corners_np, camera_intrinsic, camera_dist_coeffs, False, cv2.SOLVEPNP_IPPE_SQUARE
            )
            if not ok:
                item["pose_6d"] = None
                item.pop("_corners", None)
                processed.append(item)
                continue

            rmat, _ = cv2.Rodrigues(rvec)
            quat = Rotation.from_matrix(rmat).as_quat()
            item["pose_6d"] = {
                "tvec": tvec.reshape(-1).tolist(),
                "rvec": rvec.reshape(-1).tolist(),
                "rotation_matrix": rmat.tolist(),
                "quaternion_xyzw": quat.tolist(),
            }
            item.pop("_corners", None)
            processed.append(item)
        return processed
