import cv2
import numpy as np
from ultralytics import YOLO
from cam_calib import load_camera_params
from mmk2_robot import MMK2RealRobot
from scipy.spatial.transform import Rotation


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


def yolo_detect_frame(
    frame, img_depth, camera_intrinsic, camera_distCoeffs, marker_size=0.04, model_path="yolo11x.onnx"
):
    model = YOLO(model_path)
    result = model(frame)[0]
    frame = result.plot()
    names = result.names
    data = result.boxes.data.cpu().numpy()

    detected_objects = []
    if data is not None and len(data) > 0:
        for i in range(len(data)):
            object_type_int = int(data[i][-1])
            object_type_str = names[object_type_int]

            center_x = int((data[i][0] + data[i][2]) / 2)
            center_y = int((data[i][1] + data[i][3]) / 2)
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
            w = int(abs(data[i][2] - data[i][0]))  # 宽度 = 最大x - 最小x
            h = int(abs(data[i][3] - data[i][1]))  # 高度 = 最大y - 最小y

            obj_info = {
                "class": "yolo",
                "confidence": data[-2],
                "id": object_type_str,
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
                "R": np.eye(3),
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
    # mmk2 = MMK2RealRobot(ip="172.25.14.1")
    mmk2 = MMK2RealRobot(ip="192.168.11.200")
    # mmk2.set_robot_head_pose(0, 0)

    for img_head, img_depth, _, _ in mmk2.camera:
        detected_image, detected_objects = yolo_detect_frame(img_head, img_depth, camera_intrinsic, camera_distCoeffs)
        for obj in detected_objects:
            point_Tmat = np.eye(4)
            point_Tmat[:3, :3] = detected_objects[0]["R"]
            point_Tmat[:3, 3] = [obj["X"], obj["Y"], obj["Z"]]
            # posi_world = tmat_cam_head @ point_Tmat
            rmat = point_Tmat[:3, :3]

            cv2.putText(detected_image, f"o", (obj["x"], obj["y"]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Head Camera Aruco detect", detected_image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            import time

            timestamp = time.strftime("%Y%m%d-%H%M%S")
            cv2.imwrite(f"{timestamp}.jpg", detected_image)
            print(f"截图已保存: {timestamp}.jpg")

        if key == ord("q"):
            break
