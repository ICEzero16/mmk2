from cook.app import PhoneController
import time
import cv2
import os
import numpy as np
from datetime import datetime
from cook.cook_process import run_cook_process_third
from detector import create_detector
from robot.mmk2_controller import MMK2Controller

line_id_map = {"near": [10, 6, 14, 12], "far": [0, 5, 13, 9]}

def detect_target_positions_once(controller, detector, target_ids=None, display=False):
    """
    使用 detector + controller 检测单帧 ArUco 并返回 base 坐标:
    {id: {"X": x, "Y": y, "Z": z}}
    """
    camera_data = next(controller.mmk2.camera)
    if camera_data is None:
        return {}

    img_head, _, _, _ = camera_data
    vis_frame, detections = detector.run(
        img_head,
        camera_intrinsic=controller.camera_intrinsic,
        camera_dist_coeffs=controller.camera_distCoeffs,
    )
    tmat_cam2base = controller.tmat_headcam2base

    target_positions = {}
    for det in detections:
        marker_id = int(det.get("id", -1))
        if target_ids is not None and marker_id not in target_ids:
            continue
        pose_6d = det.get("pose_6d")
        if not pose_6d or "tvec" not in pose_6d:
            continue

        tvec = np.asarray(pose_6d["tvec"], dtype=np.float64).reshape(3,)
        point3d_cam = np.array([tvec[0], tvec[1], tvec[2], 1.0], dtype=np.float64)
        point3d_base = tmat_cam2base @ point3d_cam
        target_positions[marker_id] = {
            "X": float(point3d_base[0]),
            "Y": float(point3d_base[1]),
            "Z": float(point3d_base[2]),
        }

    if display:
        cv2.imshow("Detect Once", vis_frame)
        cv2.waitKey(1)

    return target_positions


def bowl_to_cooker_and_back(controller, detector, bowl_world_pose, aruco_id):
    arm_type = "left_arm"
    grasp_angle = {"x": 0.0, "y": 90.0, "z": 0.0}

    bowl_medium_world_y = bowl_world_pose[1] - 0.1  # 根据实际情况调整这个偏移量
    bowl_medium_world_x = far_x if aruco_id in line_id_map["far"] else near_x

    # 1. 移动到碗中间附近
    # controller.move_by_base("backward", duration=1000)  # 根据实际情况调整移动指令和时长，或者直接使用 move_to 
    # time.sleep(1)
    print("BOWL WORLD POSE:", bowl_world_pose, "ARUCO ID:", aruco_id)
    print(bowl_medium_world_x, 
          bowl_medium_world_y)
    
    controller.move_to([bowl_medium_world_x, bowl_medium_world_y, 0])  # 这里需要根据实际情况调整目标位置，或者直接使用相对移动指令
    time.sleep(2)
    current_detected = detect_target_positions_once(
        controller=controller,
        detector=detector,
        target_ids=[aruco_id],
        display=False,
    )
    if aruco_id not in current_detected:
        raise ValueError(f"未找到目标ID {aruco_id} 的位置")
    current_bowl_pose = current_detected[aruco_id]

    # 2. 机械臂-抓碗
    controller.grasp_single_target(
            target_pose=current_bowl_pose,
            arm_type="left_arm",
            angle_deg_dict=grasp_angle,
            gripper_val=0.01
        )

    print("[INFO] GRASP DONE")
    controller.mmk2.set_robot_spine(-0.13)
    controller.set_head_pose(0.0, 0.0)
    controller.mmk2.back_arm(arm_type="left_arm")
    controller.move_by_base("backward", duration=1000)  # 根据实际情况调整移动指令和时长，或者直接使用 move_to 指令
    time.sleep(1)

    # 3. 底盘-到炒菜机
    controller.move_to(cooker_point)

    # 5. 抓夹-倒菜
    controller.mmk2.set_robot_spine(0.08)
    controller.mmk2.pour_low()
    time.sleep(1)
    controller.mmk2.pour_rotate()
    time.sleep(3)
    controller.mmk2.back_arm(arm_type="left_arm")


    # 7. 底盘-回碗位置 
    controller.move_to([bowl_medium_world_x, bowl_medium_world_y, 0])  # 这里需要根据实际情况调整目标位置，或者直接使用相对移动指令
    controller.set_head_pose(0, -1.08)

    place_pose = {}
    place_pose['X'] = current_bowl_pose['X'] + 0.03
    place_pose['Y'] = current_bowl_pose['Y'] - 0.03
    place_pose['Z'] = current_bowl_pose['Z'] - 0.08

    # 8. 机械臂-放回碗
    controller.place_single_target(
        place_pose, arm_type, grasp_angle, gripper_val=1.0
    )
    controller.move_by_base("backward", duration=1000)  # 根据实际情况调整移动指令和时长，或者直接使用 move_to 指令
    time.sleep(1)




if __name__ == "__main__":
    table_point = [1.2119938117168298, 0.4697417770343299, 0.0]  # 根据实际情况调整这个位置
    cooker_point = [0.659216330943435, 3.345175121951315, 3.101628228026731]
    far_x = 1.2119
    near_x = 1.3536

    target_ids=[17, 30, 16]
        
    controller = MMK2Controller()
    detector = create_detector(
        "aruco",
        aruco_dict=cv2.aruco.DICT_4X4_1000,
        post_kwargs={"marker_size": 0.019},
    )

    controller.mmk2.reset_start("all_arm")
    # grasp_system.controller.set_head_pose(0, 0)
    controller.set_head_pose(0, -1.08)
    controller.mmk2.set_robot_spine(0)
    time.sleep(1)
    

    # 开始操作炒菜机
    phonectl = PhoneController()
    phonectl.start_free_cook()
    phonectl.open_weight_popup()

    controller.move_to(table_point)  # 移动到桌子附近的一个位置，准备开始检测和抓取
    time.sleep(1)

    done_status_list = [0] * len(target_ids)  # 用于记录每个碗的完成状态，0表示未完成，1表示已完成

    filted_target_positions = detect_target_positions_once(
        controller=controller,
        detector=detector,
        target_ids=target_ids,
        display=True,
    )
    tmat_base2world = controller.tmat_base2world
    weight_results = []   # 用于保存 (id, weight)

    # time.sleep(100)
    for idx in range(len(target_ids)):
        target_id = target_ids[idx]
        current_target_position = filted_target_positions.get(target_id, None)

        if current_target_position is None:
            raise ValueError(f"未找到目标ID {target_id} 的位置")

        current_target_world_position = (
            tmat_base2world @ np.array([
                current_target_position['X'],
                current_target_position['Y'],
                current_target_position['Z'],
                1.0
            ])
        )[:3]

        print(f"找到ID为 {target_id} 的碗")

        bowl_to_cooker_and_back(
            controller,
            detector,
            current_target_world_position,
            target_id
        )

        done_status_list[idx] = 1

        # ==============================
        # ⭐ 1️⃣ 读取重量
        # ==============================
        try:
            weight = phonectl.read_weight()
            print(f"ID {target_id} 重量: {weight} g")
        except Exception as e:
            print(f"读取重量失败: {e}")
            weight = 0

        # 保存结果
        weight_results.append((target_id, weight))

        # ==============================
        # ⭐ 2️⃣ 归零
        # ==============================
        phonectl.zero_weight()

    # =====================================
    # ⭐ 保存文件（带时间 + weights文件夹）
    # =====================================

    # 当前脚本所在目录
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 创建 weights 文件夹
    weights_dir = os.path.join(base_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)

    # 生成时间戳文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"weight_results_{timestamp}.txt"

    file_path = os.path.join(weights_dir, filename)

    # 写入文件
    with open(file_path, "w", encoding="utf-8") as f:
        for target_id, weight in weight_results:
            f.write(f"ID: {target_id}, Weight: {weight} g\n")

    print(f"称重结果已保存到: {file_path}")

    controller.move_by_base("backward", duration=2000)
    time.sleep(2)
    controller.mmk2.reset_stop()
    phonectl.close_weight_popup()

    run_cook_process_third(phonectl)
