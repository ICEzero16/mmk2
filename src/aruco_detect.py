import cv2
import numpy as np
from cam_calib import load_camera_params
from mmk2_robot import MMK2RealRobot
from scipy.spatial.transform import Rotation


class ArucoDetector:
    def __init__(self, aruco_dict, camera_matrix, dist_coeffs, marker_size):
        aruco_dict_pre = cv2.aruco.getPredefinedDictionary(aruco_dict)
        parameters = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(aruco_dict_pre, parameters)
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.marker_size = marker_size

    def estimatePoseSingleMarkers(self, corners, marker_size, mtx, distortion):
        marker_points = np.array(
            [
                [-marker_size / 2, marker_size / 2, 0],
                [marker_size / 2, marker_size / 2, 0],
                [marker_size / 2, -marker_size / 2, 0],
                [-marker_size / 2, -marker_size / 2, 0],
            ],
            dtype=np.float32,
        )
        rvecs = []
        Rmats = []
        tvecs = []
        for c in corners:
            _, r, t = cv2.solvePnP(marker_points, c, mtx, distortion, False, cv2.SOLVEPNP_IPPE_SQUARE)
            R, _ = cv2.Rodrigues(r)
            rvecs.append(r)
            Rmats.append(R)
            tvecs.append(t)
        return rvecs, Rmats, tvecs

    def draw_aruco_axis(self, image, corners_int, ids, rvecs, tvecs):
        cv2.drawContours(image, corners_int, -1, (0, 255, 0), 3)
        for i in range(len(rvecs)):
            cv2.drawFrameAxes(image, self.camera_matrix, self.dist_coeffs, rvecs[i], tvecs[i], 0.02)
            # cv2.putText(image, str(ids[i][0]), tuple(corners_int[i][0][0]), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        return image

    def detect(self, image, putAxis=True):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if len(corners) > 0:
            # Estimate the pose of each marker
            rvecs, Rmats, tvecs = self.estimatePoseSingleMarkers(
                corners, self.marker_size, self.camera_matrix, self.dist_coeffs
            )
            if putAxis:
                corners_int = np.array(corners).astype(np.int32)
                self.draw_aruco_axis(image, corners_int, ids, rvecs, tvecs)
            return image, Rmats, rvecs, tvecs, ids, corners
        else:
            return image, [], [], [], ids, corners


def pcam2base(target):
    # cam 相对于 head <body name='head_cam' pos="-0.035 0 0" euler="-0.33 0 0">
    position = np.array([0.283, 0.035, 1.5775])  # 相机在base坐标系下的位置
    rotation = Rotation.from_euler("xyz", [-3.14, 1.2408, 1.5707], degrees=False).as_matrix()  # 相机在base坐标系下的旋转矩阵
    tmat_cam_head = np.eye(4)
    tmat_cam_head[:3, :3] = rotation
    tmat_cam_head[:3, 3] = position

    tmat_mmk2 = np.eye(4)
    point3d = np.array([target[0], target[1], target[2], 1.0])
    posi_world = tmat_cam_head @ point3d
    posi_local = (np.linalg.inv(tmat_mmk2) @ posi_world.reshape(4, 1))[:3]
    return posi_world.squeeze(), posi_local.flatten()


def detect_frame(frame, img_depth, camera_intrinsic, camera_distCoeffs, marker_size=0.04):
    det = ArucoDetector(cv2.aruco.DICT_4X4_1000, camera_intrinsic, camera_distCoeffs, marker_size) #原来是6*6_100的二维码规格
    frame, Rmats, rvecs, tvecs, ids, corners = det.detect(frame)

    detected_objects = []
    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        for i in range(len(ids)):
            marker_id = int(ids[i][0]) # 这里获取每个标记的ID
            print(f"检测到 ArUco 标记 ID: {marker_id}")

            center_x = int(np.mean(corners[i][0][:, 0]))
            center_y = int(np.mean(corners[i][0][:, 1]))
            depth_m = img_depth[center_y, center_x] / 1000.0  # 转换为米

            # 使用相机内参反投影计算三维坐标
            fx = camera_intrinsic[0, 0]
            fy = camera_intrinsic[1, 1]
            cx = camera_intrinsic[0, 2]
            cy = camera_intrinsic[1, 2]

            # 三维坐标计算公式 (X,Y,Z)
            Z = depth_m
            X = (center_x - cx) * Z / fx
            Y = (center_y - cy) * Z / fy
            obj_cam_pose = [X, Y, Z]
            posi_world, posi_local = pcam2base(obj_cam_pose)  ## 转换到base坐标系
            XW = (round(posi_world[0], 4),)
            YW = (round(posi_world[1], 4),)
            ZW = (round(posi_world[2], 4),)

            # 计算包围框宽高 ▼▼▼▼▼▼▼▼▼▼▼
            x_coords = corners[i][0][:, 0]  # 提取所有角点的x坐标
            y_coords = corners[i][0][:, 1]  # 提取所有角点的y坐标
            w = int(np.max(x_coords) - np.min(x_coords))  # 宽度 = 最大x - 最小x
            h = int(np.max(y_coords) - np.min(y_coords))  # 高度 = 最大y - 最小y

            obj_info = {
                "class": "aruco",
                "confidence": 1.0,
                "id": marker_id,
                "x": center_x,
                "y": center_y,
                "w": w,  #
                "h": h,  #
                "XW": XW,
                "YW": YW,
                "ZW": ZW,
                "X": X,  # camera坐标系下的X坐标
                "Y": Y,  # camera坐标系下的Y坐标
                "Z": Z,  # camera坐标系下的Z坐标
                "R": Rmats[i],  # camera坐标系下的旋转矩阵
            }
            detected_objects.append(obj_info)

            # 显示修正后的坐标（X向右，Y向下，Z向前）
            # cv2.putText(frame, f"p: ({X:.2f}, {Y:.2f}, {Z:.2f})",
            #             (center_x+20, center_y+20),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    else:
        cv2.putText(frame, "No Ids", (0, 64), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    return frame, detected_objects  # 返回处理后的图像


if __name__ == "__main__":
    calib_txt = "./calib/camera_params.txt"
    camera_intrinsic, camera_distCoeffs = load_camera_params(calib_txt)
    print(f"相机内参: {camera_intrinsic}")

    marker_size = 0.04  # !!! 根据需要修改
    # mmk2 = MMK2RealRobot(ip="192.168.11.200")
    mmk2 = MMK2RealRobot(ip="192.168.11.200")
    mmk2.set_robot_head_pose(0, -30)

    for img_head, img_depth, _, _ in mmk2.camera:
        detected_image, detected_objects = detect_frame(img_head, img_depth, camera_intrinsic, camera_distCoeffs)
        for obj in detected_objects:
            point_Tmat = np.eye(4)
            point_Tmat[:3, :3] = detected_objects[0]["R"]
            point_Tmat[:3, 3] = [obj["X"], obj["Y"], obj["Z"]]
            # posi_world = tmat_cam_head @ point_Tmat
            rmat = point_Tmat[:3, :3]
            # 打印和显示欧拉角
            print(
                "camera to aruco eular degree: ", np.round(Rotation.from_matrix(rmat).as_euler("xyz", degrees=True), 4)
            )
            print("camera to aruco eular rad: ", np.round(Rotation.from_matrix(rmat).as_euler("xyz", degrees=False), 4))

            cv2.putText(
                detected_image,
                "Euler: {}".format(np.round(Rotation.from_matrix(rmat).as_euler("xyz", degrees=True), 4)),
                (obj["x"], obj["y"] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Head Camera Aruco detect", detected_image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            import time

            timestamp = time.strftime("%Y%m%d-%H%M%S")
            cv2.imwrite(f"{timestamp}.jpg", detected_image)
            print(f"截图已保存: {timestamp}.jpg")

        if key == ord("q"):
            break
