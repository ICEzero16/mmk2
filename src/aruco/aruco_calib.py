# 使用aruco码进行校验相机外参
# aruco码在A4张上，一共5个，id分别为0,1,2,3,4，1-4个aruco码组成一个正方形，ID0的aruco码在中心，其他aruco码的距离为 150mm,二维码类型为 6x6，大小为 40mm
# 相机内参和畸变系数已经在calib/camera_params.txt中保存
# base坐标系是 X朝前Y朝右Z朝上； camera的坐标系是 相机坐标系，X朝左Y朝上Z朝前，需要变换一下
# 程序功能： 检测aruco码，使用相机外参将其坐标转换到世界坐标系下，验证4个aruco码的距离是否和实际距离一致；

import cv2
import numpy as np
import cv2.aruco as aruco
from aruco_detect import detect_frame
from mmk2_robot import MMK2RealRobot
from scipy.spatial.transform import Rotation
from cam_calib import load_camera_params


def get_tmat_cam_head(move_head_height, head_pitch):
    # 头部电机相对于base_link的初始位置
    head_rel_base_pos = np.array([0.23144, 0.0, 1.3925])

    # 头部电机Z轴移动后的位置
    head_rel_base_pos[2] += move_head_height

    # 头部电机旋转后的变换矩阵
    tmat_head = np.eye(4)
    tmat_head[:3, :3] = Rotation.from_euler("x", head_pitch).as_matrix()
    tmat_head[:3, 3] = head_rel_base_pos

    # 零位时头部相机相对于head_pitch_link的固定变换 （base坐标系）
    cam_rel_head_pos = np.array([0.0755, -0.035, 0.1855])
    cam_rel_head_pitch = -0.33  # 弧度

    tmat_cam_rel_head = np.eye(4)
    tmat_cam_rel_head[:3, :3] = Rotation.from_euler("x", cam_rel_head_pitch).as_matrix()
    tmat_cam_rel_head[:3, 3] = cam_rel_head_pos

    # 相机坐标系到base坐标系的旋转矩阵
    # 相机坐标系: X左, Y上, Z前 → base坐标系: X前, Y右, Z上
    R_cam2base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])  # 相机Z轴(base X轴)  # 相机X轴(base Y轴)  # 相机Y轴(base Z轴)

    # 构建完整的相机到base的变换矩阵
    tmat_cam2base = np.eye(4)
    tmat_cam2base[:3, :3] = R_cam2base

    # 相机到base_link的最终变换矩阵
    tmat_cam_head = tmat_head @ tmat_cam_rel_head @ tmat_cam2base

    # 提取位置和欧拉角
    pos = tmat_cam_head[:3, 3]
    euler = Rotation.from_matrix(tmat_cam_head[:3, :3]).as_euler("xyz")

    print(f"相机位置(base坐标系): {np.around(pos, 4)} m")
    print(f"相机欧拉角(base坐标系): {np.around(euler, 4)} rad")
    return tmat_cam_head


def calculate_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2)) * 1000


def verify_aruco_posi(frame, detected_objects):
    target_pose = [0.48, 0.185, 0.76]
    if len(detected_objects) >= 1:
        # 存储检测到的坐标和图像位置
        positions = {}
        corners = {}
        ids = []

        # 从detected_objects提取信息
        for obj in detected_objects:
            marker_id = obj["id"]
            print(marker_id)
            # positions[marker_id] = [obj['x'], obj['y'], obj['X'], obj['Y'], obj['Z']]
            positions[marker_id] = [obj["x"], obj["y"], obj["XW"], obj["YW"], obj["ZW"]]

            if marker_id == 4:
                # 计算ID4标记与目标位置的误差
                detected_pos = positions[marker_id][2:]
                errors = [abs(detected_pos[i] - target_pose[i]) for i in range(3)]

                # 在图像上显示误差信息
                error_text = f"ID4 Error X:{errors[0]*1000:.1f}mm Y:{errors[1]*1000:.1f}mm Z:{errors[2]*1000:.1f}mm"
                cv2.putText(frame, error_text, (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # 在控制台打印误差信息
                print(f"ID4 位置误差 - X: {errors[0]*1000:.1f}mm, Y: {errors[1]*1000:.1f}mm, Z: {errors[2]*1000:.1f}mm")
                print(f"检测位置: {np.around(detected_pos, 4)} m")
                print(f"目标位置: {target_pose} m")

    return frame


def verify_aruco_distances(frame, detected_objects):
    if len(detected_objects) >= 5:
        # 存储检测到的坐标和图像位置
        positions = {}
        corners = {}
        ids = []

        # 从detected_objects提取信息
        for obj in detected_objects:
            marker_id = obj["id"]
            print(marker_id)
            # positions[marker_id] = [obj['x'], obj['y'], obj['X'], obj['Y'], obj['Z']]
            positions[marker_id] = [obj["x"], obj["y"], obj["XW"], obj["YW"], obj["ZW"]]
            corners[marker_id] = [
                [obj["x"] - obj["w"] / 2, obj["y"] - obj["h"] / 2],  # 左上
                [obj["x"] + obj["w"] / 2, obj["y"] - obj["h"] / 2],  # 右上
                [obj["x"] + obj["w"] / 2, obj["y"] + obj["h"] / 2],  # 右下
                [obj["x"] - obj["w"] / 2, obj["y"] + obj["h"] / 2],  # 左下
            ]
            ids.append(marker_id)

            # 在图像上标注ID
            cv2.putText(
                frame, f"ID:{marker_id}", (obj["x"] + 40, obj["y"] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

        # 验证距离并准备可视化数据
        expected_side = 150
        connections = [
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 1),  # 正方形边
            # (1,3), (2,4)  # 对角线
        ]

        errors = []

        for idx, (id1, id2) in enumerate(connections):
            if id1 in positions and id2 in positions:
                pt1 = (int(positions[id1][0]), int(positions[id1][1]))
                pt2 = (int(positions[id2][0]), int(positions[id2][1]))

                color = (0, 165, 255) if idx < 4 else (255, 0, 0)
                cv2.line(frame, pt1, pt2, color, 2)

                # 计算实际距离和误差
                actual_dist = calculate_distance(positions[id1][2:], positions[id2][2:])
                error = actual_dist - (expected_side if idx < 4 else expected_side * np.sqrt(2))
                errors.append(error)

                # 显示距离信息
                mid_pt = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
                text = f"{actual_dist:.1f}mm ({'+' if error>0 else ''}{error:.1f}mm)"
                cv2.putText(frame, text, mid_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 显示平均误差
        avg_error = np.mean([abs(e) for e in errors]) if errors else 0
        cv2.putText(
            frame, f"Camera Avg Error: {avg_error:.2f}mm", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
        )

    return frame  # 返回添加了可视化效果的画面


if __name__ == "__main__":
    # mmk2 = MMK2RealRobot(ip="192.168.11.200")
    mmk2 = MMK2RealRobot(ip="192.168.11.200")

    mmk2.set_robot_head_pose(0, -1.08)
    camera_intrinsic, camera_distCoeffs = load_camera_params("./calib/camera_params.txt")

    for img_head, img_depth, _, _ in mmk2.camera:
        frame, detected_objects = detect_frame(img_head, img_depth, camera_intrinsic, camera_distCoeffs)
        vis_frame = verify_aruco_distances(frame, detected_objects)
        cv2.imshow("Aruco Verification", vis_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
