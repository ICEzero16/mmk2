import os
import bz2
import cv2
import pickle
import numpy as np
from cam_calib import load_camera_params
from mmk2_controller import MMK2Controller


class SemanticMap:
    def __init__(
        self, camera_intrinsic=None, fixed_map_size=2000, resolution=0.01, z_min_threshold=0.2, z_max_threshold=1.0
    ):
        self.fixed_map_size = fixed_map_size
        self.resolution = resolution
        self.z_min_threshold = z_min_threshold
        self.z_max_threshold = z_max_threshold
        self.map_center_x = 0
        self.map_center_y = 0

        if camera_intrinsic is None:
            self.camera_intrinsic, _ = load_camera_params("./calib/camera_params.txt")
        else:
            self.camera_intrinsic = camera_intrinsic

        self.semantic_map = np.zeros((self.fixed_map_size, self.fixed_map_size), dtype=np.float32)
        self.update_times = np.zeros((self.fixed_map_size, self.fixed_map_size), dtype=np.uint32)
        self.save_dir = "./debug_data"  # 新增保存目录
        os.makedirs(self.save_dir, exist_ok=True)
        self.frame_count = 0

    def _project_points_to_camera(self, img_depth):
        """将深度图像反投影到相机坐标系"""
        height, width = img_depth.shape
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        u = u.flatten()
        v = v.flatten()

        depth = img_depth.flatten() / 1000.0
        fx = self.camera_intrinsic[0, 0]
        fy = self.camera_intrinsic[1, 1]
        cx = self.camera_intrinsic[0, 2]
        cy = self.camera_intrinsic[1, 2]

        x_camera = (u - cx) * depth / fx
        y_camera = (v - cy) * depth / fy
        z_camera = depth

        return np.vstack([x_camera, y_camera, z_camera, np.ones_like(x_camera)])

    def _transform_points_to_world(self, points_camera, tmat_head2base, tmat_base2world):
        """将点从相机坐标系转换到世界坐标系"""
        points_base = np.dot(tmat_head2base, points_camera)
        points_world = np.dot(tmat_base2world, points_base)
        return points_world[:3, :].T

    def _world_to_map_coords(self, points_world):
        """将世界坐标转换为地图坐标"""
        map_coords = np.zeros_like(points_world[:, :2])
        map_coords[:, 0] = (points_world[:, 0] - self.map_center_x) / self.resolution + self.fixed_map_size / 2
        map_coords[:, 1] = (points_world[:, 1] - self.map_center_y) / self.resolution + self.fixed_map_size / 2
        return map_coords.astype(int)

    def _update_semantic_map(self, points_world_xyz, pixel_weights):
        """更新语义地图"""
        # 把所有点云都进行处理
        visible_coords = self._world_to_map_coords(points_world_xyz)
        visible_map_range_mask = (
            (visible_coords[:, 0] < self.fixed_map_size)
            & (visible_coords[:, 1] < self.fixed_map_size)
            & (visible_coords[:, 0] >= 0)
            & (visible_coords[:, 1] >= 0)
        )
        visible_coords = visible_coords[visible_map_range_mask]
        visible_weights = pixel_weights[visible_map_range_mask]

        # 过滤特定的高度范围的点
        too_low_fillter = points_world_xyz[:, 2] >= self.z_min_threshold
        too_high_fillter = points_world_xyz[:, 2] <= self.z_max_threshold
        filtered_mask = too_low_fillter & too_high_fillter
        filtered_points = points_world_xyz[filtered_mask]
        filtered_weights = pixel_weights[filtered_mask]
        filtered_map_coords = self._world_to_map_coords(filtered_points)
        filtered_map_range_mask = (
            (filtered_map_coords[:, 0] < self.fixed_map_size)
            & (filtered_map_coords[:, 1] < self.fixed_map_size)
            & (filtered_map_coords[:, 0] >= 0)
            & (filtered_map_coords[:, 1] >= 0)
        )
        filtered_coords = filtered_map_coords[filtered_map_range_mask]
        filtered_weights = filtered_weights[filtered_map_range_mask]

        # 计算 local map
        local_map = np.zeros_like(self.semantic_map)
        filtered_px = filtered_coords[:, 0]
        filtered_py = filtered_coords[:, 1]
        # np.maximum.at 原地操作，保留每个位置的最大 weight 值
        np.maximum.at(local_map, (filtered_py, filtered_px), filtered_weights)

        # 计算 globaly map
        """
        这里优化空间很多
        1. 仿照 VLFM 设置置信度衰减
        2. 使用计数权重的更新
        3. 使用固定权重的更新，比如 0.5
        """
        semantic_map_last = self.semantic_map.copy()
        visible_px = visible_coords[:, 0]
        visible_py = visible_coords[:, 1]
        self.semantic_map[visible_py, visible_px] = (
            semantic_map_last[visible_py, visible_px] * self.update_times[visible_py, visible_px]
            + local_map[visible_py, visible_px]
        ) / (self.update_times[visible_py, visible_px] + 1)

        # 更新 count
        self.update_times[semantic_map_last != self.semantic_map] += 1

    def _create_visualization(self, base_pose, transformed_path=None):
        """创建可视化地图"""
        semantic_map = self.semantic_map.copy()

        semantic_map_vis = (semantic_map * 255).astype(np.uint8)
        semantic_map_vis = cv2.cvtColor(semantic_map_vis, cv2.COLOR_GRAY2BGR)

        # 绘制机器人位置和朝向
        base_x, base_y, base_yaw = base_pose
        base_px = int((base_x - self.map_center_x) / self.resolution + self.fixed_map_size / 2)
        base_py = int((base_y - self.map_center_y) / self.resolution + self.fixed_map_size / 2)

        cv2.circle(semantic_map_vis, (base_px, base_py), 5, (0, 0, 255), -1)

        arrow_length = 20
        arrow_end_px = int(base_px + arrow_length * np.cos(base_yaw))
        arrow_end_py = int(base_py + arrow_length * np.sin(base_yaw))
        cv2.arrowedLine(semantic_map_vis, (base_px, base_py), (arrow_end_px, arrow_end_py), (0, 255, 0), 2)

        # 绘制转换后的路径
        if transformed_path is not None:
            for i in range(1, len(transformed_path)):
                cv2.line(
                    semantic_map_vis,
                    tuple(transformed_path[i - 1]),
                    tuple(transformed_path[i]),
                    (0, 255, 255),  # 改为亮黄色
                    4,
                )  # 加粗线宽

        return semantic_map_vis

    def process_frame(self, pixel_weights, img_depth, base_pose, tmat_head2base, tmat_base2world):
        """处理一帧深度图像，更新语义地图"""
        # 1. 反投影到相机坐标系
        points_camera = self._project_points_to_camera(img_depth)

        # 2. 转换到世界坐标系
        points_world_xyz = self._transform_points_to_world(points_camera, tmat_head2base, tmat_base2world)

        # 3. 生成像素权重
        pixel_weights = pixel_weights.flatten()

        # 4. 更新语义地图
        self._update_semantic_map(points_world_xyz, pixel_weights)

        # 5. 创建可视化
        return self._create_visualization(base_pose)

    def visualize(self, semantic_map_vis):
        """可视化语义地图。

        Args:
            semantic_map_vis (np.ndarray): 可视化后的语义地图，形状为 (fixed_map_size, fixed_map_size, 3)，类型为 np.uint8。
        """
        semantic_map_vis = np.flipud(semantic_map_vis)
        cv2.imshow("Global Map", semantic_map_vis)
        cv2.waitKey(1)

    def close_visualization(self):
        """关闭所有 OpenCV 窗口。"""
        cv2.destroyAllWindows()

    def save_debug_data(self, img_rgb, img_depth, base_pose, tmat_head2base, tmat_base2world):
        """保存调试数据到pbz2文件

        Args:
            img_rgb: RGB图像 (H,W,3)
            img_depth: 深度图像 (H,W)
            base_pose: 机器人位姿 [x, y, yaw]
            tmat_head2base: 相机到头部的变换矩阵
            tmat_base2world: 基座到世界的变换矩阵
        """
        # 准备数据字典
        frame_data = {
            "rgb": img_rgb,
            "depth": img_depth,
            "base_pose": base_pose,
            "tmat_head2base": tmat_head2base,
            "tmat_base2world": tmat_base2world,
            "camera_intrinsic": self.camera_intrinsic,
        }

        # 保存为pbz2文件
        save_path = os.path.join(self.save_dir, f"frame_{self.frame_count:04d}.pbz2")
        with bz2.BZ2File(save_path, "wb") as f:
            pickle.dump(frame_data, f)

        self.frame_count += 1
        print(f"Debug data saved to {save_path}")

    def register_to_prior_map(self, prior_map):
        """
        地图配准核心方法
        :param prior_map: 历史先验地图 (numpy数组)
        :return: 配准变换矩阵 (3x3 齐次矩阵)
        """
        # 二值化处理（假设非零值表示有效区域）
        current_map = (self.semantic_map > 0).astype(np.uint8) * 255
        prior_map = (prior_map > 0).astype(np.uint8) * 255

        # 计算图像矩
        m_current = cv2.moments(current_map)
        m_prior = cv2.moments(prior_map)

        # 计算质心（图像坐标系）
        cx_current = m_current["m10"] / m_current["m00"] if m_current["m00"] != 0 else 0
        cy_current = m_current["m01"] / m_current["m00"] if m_current["m00"] != 0 else 0
        cx_prior = m_prior["m10"] / m_prior["m00"] if m_prior["m00"] != 0 else 0
        cy_prior = m_prior["m01"] / m_prior["m00"] if m_prior["m00"] != 0 else 0

        # 计算主轴方向（使用二阶中心矩）
        theta_current = (
            0.5 * np.arctan2(2 * m_current["mu11"], m_current["mu20"] - m_current["mu02"])
            if m_current["m00"] != 0
            else 0
        )
        theta_prior = (
            0.5 * np.arctan2(2 * m_prior["mu11"], m_prior["mu20"] - m_prior["mu02"]) if m_prior["m00"] != 0 else 0
        )

        # 构建变换矩阵（旋转+平移）
        delta_theta = theta_current - theta_prior
        tx = cx_current - (cx_prior * np.cos(delta_theta) - cy_prior * np.sin(delta_theta))
        ty = cy_current - (cx_prior * np.sin(delta_theta) + cy_prior * np.cos(delta_theta))

        transform_matrix = np.array(
            [[np.cos(delta_theta), -np.sin(delta_theta), tx], [np.sin(delta_theta), np.cos(delta_theta), ty], [0, 0, 1]]
        )

        # 调试输出
        print(f"配准参数: 平移({tx:.1f}, {ty:.1f}) 旋转角度: {np.degrees(delta_theta):.1f}°")

        return transform_matrix

    def transform_path_to_current(self, prior_path, transform_matrix):
        """路径坐标转换（像素级对齐）"""
        # 转换齐次坐标
        homogenous_path = np.hstack([prior_path, np.ones((len(prior_path), 1))])
        transformed = np.dot(homogenous_path, transform_matrix.T)

        # 直接使用像素坐标转换
        current_path = []
        for x, y, _ in transformed:
            map_x = int(x)
            map_y = int(y)
            current_path.append([map_x, map_y])
        return np.array(current_path)


def bulid_from_robot():
    controller = MMK2Controller()
    head_camera_intrinsic = controller.camera_intrinsic
    semantic_map = SemanticMap(camera_intrinsic=head_camera_intrinsic)

    cv2.namedWindow("Global Map", cv2.WINDOW_NORMAL)

    # 初始化状态
    paused = True
    print("按 's' 键执行一次建图，'p' 键切换连续/单步模式，'q' 键退出")

    for img_head, img_depth, img_left, img_right in controller.mmk2.camera:
        if img_depth is None:
            print("Waiting for new image...")
            continue

        # 检查按键输入
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
            print(f"模式切换为: {'单步模式' if paused else '连续模式'}")
        elif not paused or key == ord("s"):
            # 获得实时的转换矩阵
            base_pose = controller.mmk2.base_pose  # [X, Y, Yaw]
            tmat_head2base = controller.tmat_headcam2base
            tmat_base2world = controller.tmat_base2world

            semantic_map.save_debug_data(img_head, img_depth, base_pose, tmat_head2base, tmat_base2world)
            img_depth[img_depth > 3000] = 1000000
            pixel_weights = np.ones_like(img_depth)
            semantic_map_vis = semantic_map.process_frame(
                pixel_weights, img_depth, base_pose, tmat_head2base, tmat_base2world
            )
            semantic_map.visualize(semantic_map_vis)

            if paused:
                print("建图完成，等待下次's'键指令...")

    semantic_map.close_visualization()


def bulid_from_files():
    semantic_map = SemanticMap()
    cv2.namedWindow("Global Map", cv2.WINDOW_NORMAL)

    # 初始化状态
    print("按 's' 键执行一次建图，'q' 键退出")
    debug_files = sorted([f for f in os.listdir(semantic_map.save_dir) if f.endswith(".pbz2")])
    frame_idx = 0

    while frame_idx < len(debug_files):
        # 读取pbz2文件
        file_path = os.path.join(semantic_map.save_dir, debug_files[frame_idx])
        with bz2.BZ2File(file_path, "rb") as f:
            frame_data = pickle.load(f)

            img_head = frame_data["rgb"]
            img_depth = frame_data["depth"]
            base_pose = frame_data["base_pose"]
            tmat_head2base = frame_data["tmat_head2base"]
            tmat_base2world = frame_data["tmat_base2world"]

            # 检查按键输入
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                img_depth[img_depth > 3000] = 10000
                pixel_weights = np.ones_like(img_depth)
                semantic_map_vis = semantic_map.process_frame(
                    pixel_weights, img_depth, base_pose, tmat_head2base, tmat_base2world
                )
                semantic_map.visualize(semantic_map_vis)
                print(f"{frame_idx} 建图完成，当前 pose 为 {base_pose}，等待下次's'键指令...")
                frame_idx += 1

    semantic_map.close_visualization()


def test_mapping():
    def test_map_registration():
        # 创建两个不同位置的地图（模拟历史地图和当前地图）
        prior_map = np.zeros((1000, 1000), dtype=np.float32)
        prior_map[400:600, 400:600] = 0.8  # 历史地图中的矩形区域

        current_map = SemanticMap()
        current_map.semantic_map[600:800, 600:800] = 0.8  # 当前地图中的矩形区域（偏移200像素）
        current_map.semantic_map[100:200, 600:800] = 0.8  # 当前地图中的矩形区域（偏移200像素）

        # 定义历史路径（在历史地图坐标系中的路径）
        prior_path = np.array(
            [
                [400, 400],  # 路径起点
                [500, 500],
                [600, 600],
            ]
        )

        # 执行地图配准
        transform_matrix = current_map.register_to_prior_map(prior_map)
        print("配准变换矩阵:\n", transform_matrix)

        # 转换路径到当前坐标系
        transformed_path = current_map.transform_path_to_current(prior_path, transform_matrix)
        print("转换后的路径坐标:", transformed_path)

        # 可视化结果
        vis = current_map._create_visualization((0, 0, 0), transformed_path)
        cv2.imshow("Registration Test", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # 运行测试
    cv2.namedWindow("Registration Test", cv2.WINDOW_NORMAL)
    test_map_registration()


if __name__ == "__main__":
    test_mapping()
