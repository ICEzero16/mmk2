import numpy as np
from scipy.spatial.transform import Rotation
import time
from time import sleep
import sys
import math

from .mmk2_robot import MMK2RealRobot
from .ROS2Interface import ROS2Node
from aruco_detect import detect_frame
from yolo_detect import yolo_detect_frame


def load_camera_params(file_path):
    camera_intrinsic = None
    camera_distCoeffs = None

    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            if "[Intrinsic Matrix]" in line:
                f.readline()  # 跳过"fx, fy, cx, cy"标题行
                matrix = []
                for _ in range(3):
                    row = f.readline().strip().split()
                    matrix.append([float(x) for x in row])
                camera_intrinsic = np.array(matrix)

            elif "[Distortion Coefficients]" in line:
                f.readline()  # 跳过"k1, k2, p1, p2, k3"标题行
                dist_coeffs = []
                for _ in range(5):
                    coeff = float(f.readline().strip())
                    dist_coeffs.append(coeff)
                camera_distCoeffs = np.array(dist_coeffs)

    return camera_intrinsic, camera_distCoeffs

class MMK2Controller:
    def __init__(self):
        self.mmk2 = MMK2RealRobot(ip="192.168.11.200")
        self.ros2_node = None

        self.robot_status = "IDLE"
        self.task_in_progress = False

        self.camera_intrinsic, self.camera_distCoeffs = load_camera_params("./calib/camera_params.txt")

        # 添加点击位置存储
        self.click_target_base_position = None
        self.click_target_base_position_with_fixed_mat = None
        self.display_height = 360

    def reset_node(self):
        # if self.ros2_node is not None:
        #     self.ros2_node.destroy_node()
        self.ros2_node = ROS2Node()
        print("Node reset")

    def move_by_base(self, direction_str: str, duration: int = 500):
        self.mmk2.control_base_move_by(direction_str=direction_str, duration=duration)

    def move_to(self, target_point):
        self.mmk2.control_base_move_to(target_point[0], target_point[1], target_point[2])

    def pcam2world(self, target):
        self.reset_node()
        point3d = np.array([target["X"], target["Y"], target["Z"], 1.0])
        # self.tmat_headcam2base = self.ros2_node.try_get_tf_matrix("head_camera_link", "base_link")
        print("tmat_cam_head:", self.tmat_headcam2base)
        posi_base = self.tmat_headcam2base @ point3d
        print("posi_base:", posi_base)
        tmat_mmk2 = self.tmat_base2world()
        posi_world = (np.linalg.inv(tmat_mmk2) @ posi_base)[:3]
        return posi_world

    def _nav2obj(self, target_obj):  # 移动底盘到物体附近
        print("_nav2obj")
        target_pose = target_obj
        print("target_pose:", target_pose)
        base_pose = self.mmk2.base_pose

        hand2body_dist = 0  # 机械臂末端到底盘中心的距离（沿机器人前方）

        # 计算物体相对于底盘的位置（不考虑手部偏移）
        dx_raw = target_pose["X"] - base_pose[0]
        dy_raw = target_pose["Y"] - base_pose[1]

        # 计算物体相对于底盘的角度（全局坐标系）
        desired_angle = math.atan2(dy_raw, dx_raw)

        # 计算底盘应该到达的位置：物体位置减去手部偏移（沿desired_angle方向）
        target_x = target_pose["X"] - hand2body_dist * math.cos(desired_angle)
        target_y = target_pose["Y"] - hand2body_dist * math.sin(desired_angle)
        print("target:", target_x, target_y)

        # 计算底盘需要移动的相对距离
        dx = target_x - base_pose[0]
        dy = target_y - base_pose[1]

        # 计算到目标点的距离
        distance = math.sqrt(dx**2 + dy**2)

        # 如果距离已经很近，则不移动
        if distance < 0.1:
            dx = 0
            dy = 0
            new_angle = base_pose[2]  # 保持当前角度
        else:
            # 计算当前朝向与目标方向的角度差
            angle_diff = desired_angle - base_pose[2]
            # 将角度差规范化到[-π, π]范围内
            angle_diff = (angle_diff + math.pi) % (2 * math.pi) - math.pi

            # 如果角度差较大，先转向
            if abs(angle_diff) > 0.3:
                new_angle = desired_angle
                # 只转向，不移动
                print("move to:", [base_pose[0], base_pose[1], new_angle])
                self.mmk2.control_move_base_pose([base_pose[0], base_pose[1], new_angle])
            else:
                new_angle = desired_angle  # 小角度差可以直接移动

        # 移动底盘并调整角度
        if dx == 0 and dy == 0:
            return
        else:
            print("move to:", [base_pose[0] + dx, base_pose[1] + dy, new_angle])
            self.mmk2.control_move_base_pose([base_pose[0] + dx, base_pose[1] + dy, new_angle])

    def move_arm_position(self, arm_type: str, move_type: str, move_distance: float = 0.01):
        """
        控制机械臂移动到指定位置，支持上下左右前后移动。
        Args:
            arm_type (str): 机械臂类型，取值为 "left_arm" 或 "right_arm"
            move_type (str): 移动方向，取值为 "up", "down", "left", "right", "forward", "backward"
            delta (float): 移动的距离，默认值为 0.01 米
        """
        assert arm_type in ["left_arm", "right_arm"], "Invalid arm type"

        # 获取当前机械臂的位姿
        current_pose = self.mmk2.get_arm_ee_pose(arm_type)
        current_position = np.array(current_pose[0])  # 位置 [X, Y, Z]
        current_ee_rotation_quaternion = np.array(current_pose[1])  # 四元数 [qx, qy, qz, qw]

        # 根据移动方向更新位置
        new_position = current_position.copy()
        if move_type == "up":
            new_position[2] += move_distance  # Z 轴正方向
        elif move_type == "down":
            new_position[2] -= move_distance  # Z 轴负方向
        elif move_type == "left":
            new_position[1] += move_distance  # Y 轴正方向
        elif move_type == "right":
            new_position[1] -= move_distance  # Y 轴负方向
        elif move_type == "forward":
            new_position[0] += move_distance  # X 轴正方向
        elif move_type == "backward":
            new_position[0] -= move_distance  # X 轴负方向
        else:
            raise ValueError("move_arm_position: Invalid move type")

        # 组合新的位姿
        new_pose = np.concatenate([new_position, current_ee_rotation_quaternion])

        # 控制机械臂移动到新的位姿
        self.mmk2.control_arm_pose(arm_type, new_pose)

    def move_base_position(self, move_type: str, move_distance: float = 0.25):
        current_pose = self.mmk2.base_pose  # x,y,yaw

        new_pose = current_pose.copy()
        if move_type == "right":
            new_pose[1] -= move_distance  # Y 轴负方向
        elif move_type == "left":
            new_pose[1] += move_distance  # Y 轴正方向
        elif move_type == "forward":
            new_pose[0] += move_distance  # X 轴正方向
        elif move_type == "backward":
            new_pose[0] -= move_distance  # X 轴负方向

        self.mmk2.control_move_base_pose(new_pose)

    def set_arm_orientation(self, arm_type: str, angle_deg_dict: dict = None):
        """
        设置机械臂末端执行器的旋转四元组。
        Args:
            arm_type (str): 机械臂类型，取值为 "left_arm" 或 "right_arm"
            angle_deg_dict (np.ndarray): 新的旋转角
        """
        # 获取新的旋转角
        angle_x_rad = np.pi * (angle_deg_dict["x"] / 180.0)
        angle_y_rad = np.pi * (angle_deg_dict["y"] / 180.0)
        angle_z_rad = np.pi * (angle_deg_dict["z"] / 180.0)
        rotation = Rotation.from_euler("zyx", [angle_z_rad, angle_y_rad, angle_x_rad])
        new_quaternion = rotation.as_quat()

        # 获取当前机械臂的位姿
        current_pose = self.mmk2.get_arm_ee_pose(arm_type)
        current_position = np.array(current_pose[0])  # 位置 [X, Y, Z]

        # 组合新的位姿，保持位置不变，更新旋转四元组
        new_pose = np.concatenate([current_position, new_quaternion])

        # 控制机械臂移动到新的位姿
        self.mmk2.control_arm_pose(arm_type, new_pose)

    @property
    def tmat_headcam2base(self):
        """获取相机坐标系到基座坐标系的变换矩阵"""
        self.reset_node()
        return self.ros2_node.try_get_tf_matrix("head_camera_link", "base_link")

    @property
    def tmat_base2world(self):
        current_pose = self.mmk2.base_pose
        x = current_pose[0]
        y = current_pose[1]
        yaw = current_pose[2]
        # print(x,y,yaw)
        tmat_mmk2 = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0, x], [np.sin(yaw), np.cos(yaw), 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]
        )
        return tmat_mmk2

    def convert_camera_to_base(self, target_cam):
        # target_cam 是相机坐标系的值
        point3d = np.array([target_cam["X"], target_cam["Y"], target_cam["Z"], 1.0])
        posi_base = self.tmat_headcam2base @ point3d
        print(posi_base[:3])
        return posi_base[:3]

    def convert_camera_to_base_with_fixed_mat(self, target_cam):
        # target_cam 是相机坐标系的值
        fixed_mat = np.array(
            [[0.003, -0.962, 0.273, 0.406], [-1, -0.003, 0.001, 0.037], [0, -0.273, -0.962, 1.454], [0, 0, 0, 1.0]]
        )
        point3d = np.array([target_cam["X"], target_cam["Y"], target_cam["Z"], 1.0])
        posi_base = fixed_mat @ point3d
        posi_base[2] -= self.mmk2.spine_position
        return posi_base[:3]

    def set_spine_pose(self, delta_spine_pos):
        spine_pos = self.mmk2.spine_position + delta_spine_pos
        self.mmk2.set_robot_spine(spine_pos)

    def set_head_pose(self, yaw=0, pitch=-1.08):
        self.mmk2.set_robot_head_pose(yaw=yaw, pitch=pitch)

    def _trigger_select_grasp_flow(self, arm_type: str, gripper_val: float = 0.5, angle_deg_dict: dict = None):
        if self.task_in_progress:
            print("已有流程正在执行，请等待完成")
            return

        if self.click_target_base_position is None:
            print("未设置点击位置，请先点击图像选择抓取位置")
            return
        self.robot_status = "TASKING"
        self.task_in_progress = True

        try:
            print("启动点击位置抓取流程...")
            print("使用固定矩阵抓取")

            # 执行抓取
            # self.grasp_single_target_with_fixed_mat(
            #     target_pose=self.click_target_base_position_with_fixed_mat,
            #     arm_type=arm_type,
            #     angle_deg_dict=angle_deg_dict,
            #     gripper_val=gripper_val,
            # )

            self.grasp_single_target(
                target_pose=self.click_target_base_position,
                arm_type=arm_type,
                angle_deg_dict=angle_deg_dict,
                gripper_val=gripper_val,
            )

        except Exception as e:
            print(f"点击位置抓取流程异常: {str(e)}")
        finally:
            self.task_in_progress = False
            self.robot_status = "IDLE"

    def _trigger_place_flow(self, arm_type: str, gripper_val: float = 0.5, angle_deg_dict: dict = None):
        if self.task_in_progress:
            print("已有流程正在执行，请等待完成")
            return

        if self.click_target_base_position is None:
            print("未设置点击位置，请先点击图像选择抓取位置")
            return
        self.robot_status = "TASKING"
        self.task_in_progress = True

        try:
            print("启动点击位置抓取流程...")
            print("使用固定矩阵抓取")

            # 执行抓取
            self.place_single_target(
                target_pose=self.click_target_base_position,
                arm_type=arm_type,
                angle_deg_dict=angle_deg_dict,
                gripper_val=gripper_val,
            )

            # self.grasp_single_target(
            #     target_pose=self.click_target_base_position,
            #     arm_type=arm_type,
            #     angle_deg_dict=angle_deg_dict,
            #     gripper_val=gripper_val,
            # )

        except Exception as e:
            print(f"点击位置抓取流程异常: {str(e)}")
        finally:
            self.task_in_progress = False
            self.robot_status = "IDLE"

    def _trigger_move_flow(self, arm_type: str, gripper_val: float = 0.5, angle_deg_dict: dict = None):
        if self.task_in_progress:
            print("已有流程正在执行，请等待完成")
            return

        if self.click_target_base_position is None:
            print("未设置点击位置，请先点击图像选择抓取位置")
            return
        self.robot_status = "TASKING"
        self.task_in_progress = True

        try:
            print("启动点击位置移动流程...")

            target_pose = self.click_target_base_position
            print("target_pose:", target_pose)
            point3d = np.array([target_pose["X"], target_pose["Y"], target_pose["Z"], 1.0])
            print("point3d:", point3d)
            tmat_mmk2 = self.tmat_base2world()
            print("tmat_mmk2:", tmat_mmk2)
            posi_world = (tmat_mmk2 @ point3d)[:3]
            # posi_world = (np.linalg.inv(tmat_mmk2) @ point3d)[:3]
            print("posi_world", posi_world)
            base_obj = {
                "X": round(posi_world[0], 4),
                "Y": round(posi_world[1], 4),
                "Z": round(posi_world[2], 4),
            }
            self._nav2obj(base_obj)

        except Exception as e:
            print(f"点击位置移动流程异常: {str(e)}")
        finally:
            self.task_in_progress = False
            self.robot_status = "IDLE"

    def _trigger_open_door_flow(self):
        if self.task_in_progress:
            print("已有流程正在执行，请等待完成")
            return

        if self.click_target_base_position is None:
            print("未设置点击位置，请先点击图像选择抓取位置")
            return
        self.robot_status = "TASKING"
        self.task_in_progress = True

        try:
            print("启动开门流程...")

            # 执行抓取
            self.mmk2.reset_start("all_arm")
            self.open_door(self.click_target_base_position)

        except Exception as e:
            print(f"抓取流程异常: {str(e)}")
        finally:
            self.task_in_progress = False
            self.robot_status = "IDLE"

    def _trigger_aruco_grasp_flow(self):
        if self.task_in_progress:
            print("已有流程正在执行，请等待完成")
            return

        self.robot_status = "TASKING"
        self.task_in_progress = True
        try:
            print("启动抓取流程...")
            self.aruco_grasp_workflow()
        except Exception as e:
            print(f"抓取流程异常: {str(e)}")
        finally:
            self.task_in_progress = False
            self.robot_status = "IDLE"  # 恢复空闲状态

    def _trigger_yolo_grasp_flow(self):
        object_type = "banana"
        if self.task_in_progress:
            print("已有流程正在执行，请等待完成")
            return

        self.robot_status = "TASKING"
        self.task_in_progress = True

        try:
            print("启动YOLO抓取流程...")

            # 执行抓取
            img_head, img_depth, _, _ = next(self.mmk2.camera)
            target_dict = None
            detected_start_time = time.time()
            while target_dict is None:
                print("正在检测中...")
                frame, detected_objects = yolo_detect_frame(
                    img_head, img_depth, self.camera_intrinsic, self.camera_distCoeffs
                )
                for itm in detected_objects:
                    if itm["id"] == object_type:
                        target_dict = itm
                        detected_objects = [target_dict]

                if time.time() - detected_start_time > 30:
                    raise TimeoutError("超时,未检测到任何目标")

            print(f"检测到 {len(detected_objects)} 个 {object_type}")
            current_objs = []
            for obj in detected_objects:
                print(f"目标信息: {obj}")
                obj_base_pose = self.convert_camera_to_base(obj)  ## 转换到base坐标系
                print(f"目标姿态: {obj_base_pose}")
                base_obj = {
                    "class": obj["class"],
                    "X": round(obj_base_pose[0], 4),
                    "Y": round(obj_base_pose[1], 4),
                    "Z": round(obj_base_pose[2], 4),
                }
                current_objs.append(base_obj)

            # 确定使用哪只手臂
            arm_type = "left_arm" if current_objs[0]["Y"] > 0 else "right_arm"
            print(f" {arm_type} 开始抓取")

            self.mmk2.reset_start("all_arm")
            self.grasp_single_target(current_objs[0], arm_type)

        except Exception as e:
            print(f"YOLO抓取流程异常: {str(e)}")
        finally:
            self.task_in_progress = False
            self.robot_status = "IDLE"

    def update_aruco_target_pose(self):
        img_head, img_depth, _, _ = next(self.mmk2.camera)
        frame, detected_objects = detect_frame(img_head, img_depth, self.camera_intrinsic, self.camera_distCoeffs)

        current_objs = []
        if len(detected_objects) > 0:
            print(f"检测到 {len(detected_objects)} 个目标")
            for obj in detected_objects:
                print(f"目标信息: {obj}")
                obj_base_pose = self.convert_camera_to_base(obj)  ## 转换到base坐标系
                print(f"目标姿态: {obj_base_pose}")
                base_obj = {
                    "class": obj["class"],
                    "X": round(obj_base_pose[0], 4),
                    "Y": round(obj_base_pose[1], 4),
                    "Z": round(obj_base_pose[2], 4),
                }
                current_objs.append(base_obj)
            return current_objs[0]
        else:
            print("******** 未检测到目标")
            return None

    def aruco_grasp_workflow(self):
        self.mmk2.reset_start("all_arm")
        # 增加一个循环等待3s，没有检测到目标就退出循环
        target_valid = False
        for _ in range(30):
            current_target = self.update_aruco_target_pose()
            if current_target is not None:
                target_valid = True
                break
            sleep(0.1)

        if target_valid:
            print("valid target")
            # spine_pos = self.mmk2.spine_position
            # print(f"当前脊柱姿态: {spine_pos}")
            # spine_height = 1.4143 - spine_pos
            # difference = spine_height - current_target['Z']
            # adjust_height = 0
            # if difference > 0.7 or difference < 0.4:
            #     adjust_height = (spine_height - current_target['Z']) - 0.6
            #     self.mmk2.set_robot_spine(adjust_height)

            # current_target["Z"] = current_target["Z"] - adjust_height
            arm_type = "left_arm" if current_target["Y"] > 0 else "right_arm"
            print(f" {arm_type}  开始抓取目标")
            if self.grasp_single_target(current_target, arm_type):
                print("任务流程完成")
            else:
                print("任务流程完成")
        else:
            print("没有检测到目标，任务流程结束")

    def move_to_click_ready_position(self, arm_type: str, ready_distance: float, angle_deg_dict: dict):
        if self.task_in_progress:
            print("已有流程正在执行，请等待完成")
            return
        self.move_to_ready_position(
            arm_type=arm_type,
            target_pose=self.click_target_base_position,
            ready_distance=ready_distance,
            angle_deg_dict=angle_deg_dict,
        )

    def move_to_ready_position(self, arm_type: str, target_pose, ready_distance, angle_deg_dict):
        """
        移动机械臂到准备抓取的位置，其位于 target_pose 的关于 angle_deg_dict 修正的 ready_distance 距离处

        Args:
            arm_type (str): 机械臂类型，取值为 "left_arm" 或 "right_arm"
            target_pose (dict): 目标位置的字典，包含 "X", "Y", "Z" 键
            ready_distance (float): 机械臂到达准备位置的距离，单位为米
            angle_deg_dict (dict): 机械臂的旋转角度，键为 "x",单位为度
        """
        assert arm_type in ["left_arm", "right_arm"], "Invalid arm type"
        assert all(angle in angle_deg_dict for angle in ["x", "y", "z"]), "Missing angle in angle_deg_dict"

        # 如果和目标距离太远，就要移动 spine_position
        self.mmk2.set_robot_spine(1.407 - target_pose["Z"] - 0.45)

        # 将角度从度转换为弧度
        angle_x_rad = np.pi * (angle_deg_dict["x"] / 180.0)
        angle_y_rad = np.pi * (angle_deg_dict["y"] / 180.0)
        angle_z_rad = np.pi * (angle_deg_dict["z"] / 180.0)

        # 计算准备位置的偏移量（考虑所有三个角度）
        # 初始偏移向量（沿负 x 轴方向）
        initial_offset = np.array([-ready_distance, 0, 0])

        # 创建旋转矩阵（使用 ZYX 顺序，即先绕z轴，再绕y轴，最后绕x轴）
        rotation = Rotation.from_euler("zyx", [angle_z_rad, angle_y_rad, angle_x_rad])
        rotated_offset = rotation.apply(initial_offset)
        x_offset = 0.01 if arm_type == "left_arm" else 0.02
        y_offset = -0.015 if arm_type == "left_arm" else 0.01
        # 计算准备位置 
        ready_pose = [
            target_pose["X"] + rotated_offset[0] + x_offset,
            target_pose["Y"] + rotated_offset[1] + y_offset,
            target_pose["Z"] + rotated_offset[2],
        ]

        # 计算准备姿态（使用相同的旋转）
        ready_quat = rotation.as_quat()
        ready_waypoint = ready_pose + ready_quat.tolist()

        # 到达 ready 位置
        self.mmk2.control_arm_pose(arm_type, ready_waypoint)

    def move_to_grasp_position(self, arm_type: str, forward_distance=0.05):
        """
        根据 arm 的当前角度向前一定距离并抓握，设置负值时可以向后

        Args:
            arm_type (str): 机械臂类型，取值为 "left_arm" 或 "right_arm"
            gripper_val (float, optional): 抓握时的夹爪值，范围为 0 到 1。0 表示完全闭合, 1 表示完全张开。默认为 0.5。
            forward_distance (float, optional): 向前移动的距离，单位为米。默认为 0.05。
        Returns:
            list or None: 若操作成功，返回新的路点列表；若执行过程中出错，返回 None。
        """
        # 获取当前 arm 的位置和姿态
        current_ee_pose = self.mmk2.get_arm_ee_pose(arm_type)
        current_position = current_ee_pose[0]  # [X, Y, Z]
        current_quaternion = current_ee_pose[1]  # [qx, qy, qz, qw]

        # 将 quaternion 转换为旋转矩阵并计算前进方向
        rotation_matrix = self.mmk2.quaternion_to_rotation_matrix(current_quaternion)
        forward_vector = rotation_matrix[:3, 0]

        # 根据 arm 角度向前移动一定距离
        new_pos = np.array(current_position) + forward_vector * forward_distance
        new_waypoint = list(new_pos) + current_quaternion

        try:
            # 到达新位置并抓握
            self.mmk2.control_arm_pose(arm_type, new_waypoint)
            # self.mmk2.set_robot_eef(arm_type, gripper_val)
            return new_waypoint
        except Exception as e:
            print(f"rush_and_grasp 执行时出错: {e}")
            return None

    def set_gripper_val(self, arm_type: str, gripper_val=0.5):
        self.mmk2.set_robot_eef(arm_type, gripper_val)

    def grasp_single_target(
        self, target_pose, arm_type: str, angle_deg_dict, gripper_val=0.5, ready_distance=0.10, forward_distance=0.16
    ):
        """
        自动化抓取单个物体，到达 ready_position 后进行抓取，然后返回 ready_position
        """
        assert arm_type in ["left_arm", "right_arm"], "Invalid arm type"
        assert all(angle in angle_deg_dict for angle in ["x", "y", "z"]), "Missing angle in angle_deg_dict"

        self.set_gripper_val(arm_type=arm_type, gripper_val=1.0)

        self.move_to_ready_position(
            arm_type=arm_type, target_pose=target_pose, ready_distance=ready_distance, angle_deg_dict=angle_deg_dict
        )

        self.move_to_grasp_position(
            arm_type=arm_type,
            # gripper_val=gripper_val,
            forward_distance=forward_distance,
        )

        self.set_gripper_val(arm_type=arm_type, gripper_val=gripper_val)

        self.move_to_ready_position(
            arm_type=arm_type, target_pose=target_pose, ready_distance=ready_distance, angle_deg_dict=angle_deg_dict
        )
    
    def place_single_target(
        self, target_pose, arm_type: str, angle_deg_dict, gripper_val=0.5, ready_distance=0.10, forward_distance=0.25
    ):
        """
        自动化抓取单个物体，到达 ready_position 后进行抓取，然后返回 ready_position
        """
        assert arm_type in ["left_arm", "right_arm"], "Invalid arm type"
        assert all(angle in angle_deg_dict for angle in ["x", "y", "z"]), "Missing angle in angle_deg_dict"


        target_pose["Z"] += 0.2

        self.move_to_ready_position(
            arm_type=arm_type, target_pose=target_pose, ready_distance=ready_distance, angle_deg_dict=angle_deg_dict
        )

        self.move_to_grasp_position(
            arm_type=arm_type,
            # gripper_val=gripper_val,
            forward_distance=forward_distance,
        )

        self.set_gripper_val(arm_type=arm_type, gripper_val=gripper_val)

        self.move_to_ready_position(
            arm_type=arm_type, target_pose=target_pose, ready_distance=ready_distance, angle_deg_dict=angle_deg_dict
        )

        self.mmk2.back_arm(arm_type=arm_type)

    def grasp_single_target_with_fixed_mat(
        self, target_pose, arm_type: str, angle_deg_dict, gripper_val=0.5, ready_distance=0.10, forward_distance=0.13
    ):
        """
        自动化抓取单个物体，到达 ready_position 后进行抓取，然后返回 ready_position
        """
        assert arm_type in ["left_arm", "right_arm"], "Invalid arm type"
        assert all(angle in angle_deg_dict for angle in ["x", "y", "z"]), "Missing angle in angle_deg_dict"

        # 为了精度的微调
        if arm_type == "left_arm":
            target_pose["Y"] += 0.02
        #     target_pose["Z"] += 0.02
        elif arm_type == "right_arm":
            target_pose["X"] += 0.01
            target_pose["Y"] += 0.03
            target_pose["Z"] -= 0.02

        self.move_to_ready_position(
            arm_type=arm_type, target_pose=target_pose, ready_distance=ready_distance, angle_deg_dict=angle_deg_dict
        )

        self.move_to_grasp_position(
            arm_type=arm_type,
            # gripper_val=gripper_val,
            forward_distance=forward_distance,
        )

        self.set_gripper_val(arm_type=arm_type, gripper_val=gripper_val)

        self.move_to_ready_position(
            arm_type=arm_type, target_pose=target_pose, ready_distance=ready_distance, angle_deg_dict=angle_deg_dict
        )

    def open_door(self, target_pose):
        self.mmk2.set_robot_spine(1.407 - target_pose["Z"] - 0.45)

        target_pose["Z"] += 0.05
        ready_pose = [target_pose["X"] - 0.10, target_pose["Y"], target_pose["Z"]]
        ready_quat = Rotation.from_euler("zyx", [0, 0, -np.pi / 2]).as_quat()

        ready_quat = list(ready_quat)
        ready_waypoint = ready_pose + ready_quat

        grasp_pose = [target_pose["X"] + 0.02, target_pose["Y"], target_pose["Z"]]
        grasp_quat = list(ready_quat)
        grasp_waypoint = grasp_pose + grasp_quat

        # 精度微调 left arm
        ready_waypoint[1] += 0.03
        ready_waypoint[2] += 0.01
        grasp_waypoint[1] += 0.03
        grasp_waypoint[2] += 0.01
        self.mmk2.control_arm_pose("left_arm", ready_waypoint)
        self.mmk2.control_arm_pose("left_arm", grasp_waypoint)

    def throw_trash(self):
        self.mmk2.throw_trash_arm()
    
    def calculate_gripper_pose_in_marker_frame(
        self, 
        arm_type: str, 
        target_pose: dict,  # 二维码在底盘坐标系的位置
        marker_orientation: dict,  # 二维码在底盘坐标系的姿态（旋转矩阵）
        ready_distance: float = 0.10,
        angle_deg_dict: dict = None
    ):
        """
        计算爪子末端在二维码坐标系下的位置
        
        参数:
            arm_type: "left_arm" 或 "right_arm"
            target_pose: 二维码在底盘坐标系的位置 {"X": x, "Y": y, "Z": z}
            marker_orientation: 二维码在底盘坐标系的姿态，包含 rotation_matrix
            ready_distance: 准备距离
            angle_deg_dict: 机械臂的旋转角度
        
        返回:
            POT_X, POT_Y, POT_Z: 爪子末端在二维码坐标系下的位置
        """
        if angle_deg_dict is None:
            angle_deg_dict = {"x": 0.0, "y": 90.0, "z": 0.0}
        
        # ========== 1. 计算爪子末端在底盘坐标系下的位姿 ==========
        
        # 1.1 将角度从度转换为弧度
        angle_x_rad = np.pi * (angle_deg_dict["x"] / 180.0)
        angle_y_rad = np.pi * (angle_deg_dict["y"] / 180.0)
        angle_z_rad = np.pi * (angle_deg_dict["z"] / 180.0)
        
        # 1.2 计算准备位置的偏移量
        initial_offset = np.array([-ready_distance, 0, 0])
        rotation = Rotation.from_euler("zyx", [angle_z_rad, angle_y_rad, angle_x_rad])
        rotated_offset = rotation.apply(initial_offset)
        
        # 1.3 手臂偏移微调
        x_offset = 0 if arm_type == "left_arm" else 0
        y_offset = -0.015 if arm_type == "left_arm" else 0
        
        # 1.4 爪子末端在底盘坐标系下的位置
        gripper_position_base = np.array([
            target_pose["X"] + rotated_offset[0] + x_offset,
            target_pose["Y"] + rotated_offset[1] + y_offset,
            target_pose["Z"] + rotated_offset[2]
        ])
        
        # 1.5 爪子末端在底盘坐标系下的姿态（旋转矩阵）
        gripper_rotation_base = rotation.as_matrix()  # 3x3 旋转矩阵
        
        print(f"爪子末端在底盘坐标系下的位置: {gripper_position_base}")
        print(f"爪子末端在底盘坐标系下的姿态:\n{gripper_rotation_base}")
        
        # ========== 2. 将爪子末端位置从底盘坐标系转换到二维码坐标系 ==========
        
        # 2.1 二维码在底盘坐标系下的位姿
        marker_position_base = np.array([
            target_pose["X"],
            target_pose["Y"],
            target_pose["Z"]
        ])
        
        marker_rotation_base = np.array(marker_orientation["rotation_matrix"])  # 3x3
        
        # 2.2 构建二维码坐标系到底盘坐标系的变换矩阵
        T_marker_to_base = np.eye(4)
        T_marker_to_base[:3, :3] = marker_rotation_base
        T_marker_to_base[:3, 3] = marker_position_base
        
        # 2.3 构建爪子末端在底盘坐标系下的齐次坐标
        gripper_in_base = np.ones(4)
        gripper_in_base[:3] = gripper_position_base
        
        # 2.4 计算爪子末端在二维码坐标系下的位置
        # 公式: P_marker = inv(T_marker_to_base) * P_base
        T_base_to_marker = np.linalg.inv(T_marker_to_base)
        gripper_in_marker = T_base_to_marker @ gripper_in_base
        
        # 提取在二维码坐标系下的位置 (POT_X, POT_Y, POT_Z)
        POT_X = gripper_in_marker[0]
        POT_Y = gripper_in_marker[1]
        POT_Z = gripper_in_marker[2]
        
        print("\n========== 最终结果 ==========")
        print(f"爪子末端在二维码坐标系下的位置:")
        print(f"  POT_X = {POT_X:.4f} 米")
        print(f"  POT_Y = {POT_Y:.4f} 米")
        print(f"  POT_Z = {POT_Z:.4f} 米")
        print("==============================\n")
        
        return POT_X, POT_Y, POT_Z



def cli_demo():
    controller = MMK2Controller()
    print("MMK2 ROBOT 命令行控制模式")
    print("可用命令:")
    print("  g - 启动二维码抓取流程")
    print("  o - 双臂复位")
    print("  [ - 左臂复位")
    print("  ] - 右臂复位")
    print("  q - 退出程序")

    try:
        while True:
            cmd = input("请输入命令: ").strip().lower()
            if cmd == "q":
                break
            elif cmd == "g":
                controller._trigger_yolo_grasp_flow()
            elif cmd == "o":
                controller.mmk2.reset_start("all_arm")
                print("双臂已复位")
            elif cmd == "[":
                controller.mmk2.reset_start("left_arm")
                print("左臂已复位")
            elif cmd == "]":
                controller.mmk2.reset_start("right_arm")
                print("右臂已复位")
            else:
                print("无效命令，请重新输入")
    except KeyboardInterrupt:
        print("\n程序终止")


if __name__ == "__main__":
    cli_demo()
