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


class ArucoDepthDetector:
    """Aruco 检测器，统一输出 detect(frame, depth, K, dist) 接口。"""

    def __init__(self, marker_size=0.04, aruco_dict=cv2.aruco.DICT_4X4_1000, camera_to_base_fn=None):
        self.marker_size = marker_size
        self.camera_to_base_fn = camera_to_base_fn or default_pcam2base
        aruco_dict_pre = cv2.aruco.getPredefinedDictionary(aruco_dict)
        self._detector = cv2.aruco.ArucoDetector(aruco_dict_pre, cv2.aruco.DetectorParameters())

    def _estimate_pose_single_markers(self, corners, mtx, distortion):
        marker_points = np.array(
            [
                [-self.marker_size / 2, self.marker_size / 2, 0],
                [self.marker_size / 2, self.marker_size / 2, 0],
                [self.marker_size / 2, -self.marker_size / 2, 0],
                [-self.marker_size / 2, -self.marker_size / 2, 0],
            ],
            dtype=np.float32,
        )
        rmats, rvecs, tvecs = [], [], []
        for c in corners:
            _, r, t = cv2.solvePnP(marker_points, c, mtx, distortion, False, cv2.SOLVEPNP_IPPE_SQUARE)
            rmat, _ = cv2.Rodrigues(r)
            rvecs.append(r)
            tvecs.append(t)
            rmats.append(rmat)
        return rmats, rvecs, tvecs

    def detect(self, frame, img_depth, camera_intrinsic, camera_dist_coeffs):
        vis_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)

        detections = []
        if ids is None or len(ids) == 0:
            cv2.putText(vis_frame, "No Ids", (0, 64), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            return vis_frame, detections

        rmats, rvecs, tvecs = self._estimate_pose_single_markers(corners, camera_intrinsic, camera_dist_coeffs)
        corners_int = np.array(corners).astype(np.int32)
        cv2.drawContours(vis_frame, corners_int, -1, (0, 255, 0), 3)
        cv2.aruco.drawDetectedMarkers(vis_frame, corners, ids)

        fx = camera_intrinsic[0, 0]
        fy = camera_intrinsic[1, 1]
        cx = camera_intrinsic[0, 2]
        cy = camera_intrinsic[1, 2]

        for i in range(len(ids)):
            marker_id = int(ids[i][0])
            cv2.drawFrameAxes(vis_frame, camera_intrinsic, camera_dist_coeffs, rvecs[i], tvecs[i], 0.02)

            center_x = int(np.mean(corners[i][0][:, 0]))
            center_y = int(np.mean(corners[i][0][:, 1]))
            depth_m = img_depth[center_y, center_x] / 1000.0

            z_val = depth_m
            x_val = (center_x - cx) * z_val / fx
            y_val = (center_y - cy) * z_val / fy

            base_xyz = self.camera_to_base_fn([x_val, y_val, z_val])
            x_coords = corners[i][0][:, 0]
            y_coords = corners[i][0][:, 1]
            w = int(np.max(x_coords) - np.min(x_coords))
            h = int(np.max(y_coords) - np.min(y_coords))

            detections.append(
                {
                    "class": "aruco",
                    "confidence": 1.0,
                    "id": marker_id,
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
                    "R": rmats[i],
                }
            )
        return vis_frame, detections

