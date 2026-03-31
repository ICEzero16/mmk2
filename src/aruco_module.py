# aruco_module.py
import cv2
import numpy as np


class ArucoModule:
    def __init__(self, aruco_dict, camera_matrix, dist_coeffs, marker_size):
        aruco_dict_pre = cv2.aruco.getPredefinedDictionary(aruco_dict)
        parameters = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(aruco_dict_pre, parameters)
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.marker_size = marker_size

    def detect(self, image, putAxis=True):
        """检测图像中的ArUco标记"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        
        if ids is not None and len(ids) > 0:
            # 复制图像用于绘制
            result_image = image.copy() if putAxis else image
            
            # 如果需要绘制坐标轴
            if putAxis:
                # 绘制检测到的标记
                cv2.aruco.drawDetectedMarkers(result_image, corners, ids)
                
                # 估计每个标记的姿态（使用新的OpenCV API）
                for i in range(len(ids)):
                    # 定义标记点的3D坐标
                    marker_points = np.array([
                        [-self.marker_size/2, self.marker_size/2, 0],
                        [self.marker_size/2, self.marker_size/2, 0],
                        [self.marker_size/2, -self.marker_size/2, 0],
                        [-self.marker_size/2, -self.marker_size/2, 0]
                    ], dtype=np.float32)
                    
                    # 使用solvePnP估计姿态
                    success, rvec, tvec = cv2.solvePnP(
                        marker_points, 
                        corners[i], 
                        self.camera_matrix, 
                        self.dist_coeffs
                    )
                    
                    if success:
                        # 绘制坐标轴
                        cv2.drawFrameAxes(
                            result_image, 
                            self.camera_matrix, 
                            self.dist_coeffs, 
                            rvec, 
                            tvec, 
                            self.marker_size * 0.5
                        )
                
                return result_image, ids, corners
            
            return image, ids, corners
        
        return image, ids, corners


def detect_with_controller(frame, img_depth, camera_intrinsic, camera_distCoeffs, 
                           controller, marker_size=0.04, aruco_dict=cv2.aruco.DICT_4X4_1000):
    """
    检测ArUco码并使用控制器的convert_camera_to_base函数计算底盘坐标
    
    参数:
    - frame: RGB图像
    - img_depth: 深度图像
    - camera_intrinsic: 相机内参矩阵
    - camera_distCoeffs: 相机畸变系数
    - controller: MMK2Controller实例
    - marker_size: ArUco码物理尺寸（米）
    - aruco_dict: ArUco字典类型
    
    返回:
    - detected_image: 处理后的图像
    - detected_objects: 检测到的对象列表
    """
    # 初始化检测器
    detector = ArucoModule(aruco_dict, camera_intrinsic, camera_distCoeffs, marker_size)

    # 获取相机到底盘的变换矩阵
    tmat_cam2base = controller.tmat_headcam2base  # 4x4 变换矩阵
    
    # 检测ArUco码
    detected_image, ids, corners = detector.detect(frame.copy(), putAxis=True)
    
    detected_objects = []
    
    if ids is not None and len(ids) > 0:
        for i in range(len(ids)):
            marker_id = int(ids[i][0])
            
            # 获取中心点像素坐标
            center_x = int(np.mean(corners[i][0][:, 0]))
            center_y = int(np.mean(corners[i][0][:, 1]))
            
            # 获取深度值
            depth_m = 0.0
            if img_depth is not None and 0 <= center_y < img_depth.shape[0] and 0 <= center_x < img_depth.shape[1]:
                depth_m = img_depth[center_y, center_x] / 1000.0
            
            # 计算相机坐标系下的3D坐标
            fx = camera_intrinsic[0, 0]
            fy = camera_intrinsic[1, 1]
            cx = camera_intrinsic[0, 2]
            cy = camera_intrinsic[1, 2]
            
            Z = depth_m
            X = (center_x - cx) * Z / fx if Z > 0 else 0
            Y = (center_y - cy) * Z / fy if Z > 0 else 0
            
            marker_points = np.array([
                        [-marker_size/2, marker_size/2, 0],
                        [marker_size/2, marker_size/2, 0],
                        [marker_size/2, -marker_size/2, 0],
                        [-marker_size/2, -marker_size/2, 0]
                    ], dtype=np.float32)
            
            # 使用solvePnP估计姿态
            success, rvec, tvec = cv2.solvePnP(
                marker_points, 
                corners[i], 
                camera_intrinsic, 
                camera_distCoeffs
            )
            
            if success:
                
                # 转换为旋转矩阵
                rotation_matrix_cam, _ = cv2.Rodrigues(rvec)  # 旋转矩阵 (3,3)
                
                # 转换为欧拉角（需要scipy）
                from scipy.spatial.transform import Rotation as R
                euler_angles_cam = R.from_matrix(rotation_matrix_cam).as_euler('xyz', degrees=True)  # 欧拉角（度）
                
                # ========== 位置转换：相机坐标系 -> 底盘坐标系 ==========
                # 构建相机坐标系下的位置字典
                camera_position = {"X": X, "Y": Y, "Z": Z}
                
                # 使用 controller.convert_camera_to_base 转换位置
                point3d = np.array([camera_position["X"], camera_position["Y"], camera_position["Z"], 1.0])
                base_position_array = tmat_cam2base @ point3d
                base_position = {
                    "X": round(base_position_array[0], 4),
                    "Y": round(base_position_array[1], 4),
                    "Z": round(base_position_array[2], 4)
                }
                
                # ========== 姿态转换：相机坐标系 -> 底盘坐标系 ==========
                # 通过TF变换转换旋转矩阵
                
                
                # 将3x3旋转矩阵扩展为4x4齐次变换矩阵
                cam_pose_matrix = np.eye(4)
                cam_pose_matrix[:3, :3] = rotation_matrix_cam
                cam_pose_matrix[:3, 3] = [X, Y, Z]
                # 转换到底盘坐标系
                base_pose_matrix = tmat_cam2base @ cam_pose_matrix
                
                # 提取底盘坐标系下的旋转矩阵
                rotation_matrix_base = base_pose_matrix[:3, :3]
                
                # 计算底盘坐标系下的欧拉角
                euler_angles_base = R.from_matrix(rotation_matrix_base).as_euler('xyz', degrees=True)

                                # 计算法向量（垂直于二维码平面）
                normal_vector_cam = rotation_matrix_cam[:, 2]  # 相机坐标系下的法向量
                
                # 将法向量转换到底盘坐标系
                normal_vector_base = (tmat_cam2base[:3, :3] @ normal_vector_cam)
                
                # 确定二维码的朝向（基于法向量）
                # 法向量的主要方向决定了二维码面向哪个方向
                if abs(normal_vector_base[0]) > abs(normal_vector_base[1]) and abs(normal_vector_base[0]) > abs(normal_vector_base[2]):
                    facing_direction = "X" + ("+" if normal_vector_base[0] > 0 else "-")
                elif abs(normal_vector_base[1]) > abs(normal_vector_base[0]) and abs(normal_vector_base[1]) > abs(normal_vector_base[2]):
                    facing_direction = "Y" + ("+" if normal_vector_base[1] > 0 else "-")
                else:
                    facing_direction = "Z" + ("+" if normal_vector_base[2] > 0 else "-")
            
            else:
                rotation_matrix_cam = None
                euler_angles_cam = None
                base_position = {"X": 0, "Y": 0, "Z": 0}
                rotation_matrix_base = None
                euler_angles_base = None
                normal_vector_cam = None
                normal_vector_base = None
                facing_direction = "unknown"


            # 计算包围框尺寸
            x_coords = corners[i][0][:, 0]
            y_coords = corners[i][0][:, 1]
            w = int(np.max(x_coords) - np.min(x_coords))
            h = int(np.max(y_coords) - np.min(y_coords))
            
            # 确定使用哪只手臂（根据Y坐标）
            # arm_type = "left_arm" if base_position["Y"] > 0 else "right_arm"
            arm_type = "left_arm"
            
            # 整理对象信息
            obj_info = {
                "class": "aruco",
                "confidence": 1.0,
                "id": marker_id,
                "pixel_coords": (center_x, center_y),  # 像素坐标
                "w": w,
                "h": h,
                
                # 深度信息
                "depth": depth_m,
                
                # 相机坐标系坐标
                "camera_coords": {
                    "X": X,
                    "Y": Y,
                    "Z": Z
                },
                "camera_orientation": {
                    "rotation_matrix": rotation_matrix_cam.tolist() if rotation_matrix_cam is not None else None,
                    "euler_angles_deg": {
                        "roll": round(euler_angles_cam[0], 2) if euler_angles_cam is not None else None,
                        "pitch": round(euler_angles_cam[1], 2) if euler_angles_cam is not None else None,
                        "yaw": round(euler_angles_cam[2], 2) if euler_angles_cam is not None else None
                    },
                    "normal_vector": normal_vector_cam.tolist() if normal_vector_cam is not None else None
                },
                
                # 底盘坐标系坐标（使用控制器计算）
                "base_coords": base_position,
                "base_orientation": {  # 姿态
                    "rotation_matrix": rotation_matrix_base.tolist() if rotation_matrix_base is not None else None,
                    "euler_angles_deg": {
                        "roll": round(euler_angles_base[0], 2) if euler_angles_base is not None else None,
                        "pitch": round(euler_angles_base[1], 2) if euler_angles_base is not None else None,
                        "yaw": round(euler_angles_base[2], 2) if euler_angles_base is not None else None
                    },
                    "normal_vector": normal_vector_base.tolist() if normal_vector_base is not None else None,
                    "facing_direction": facing_direction  # 二维码朝向
                },
                
                # 推荐使用的手臂
                "recommended_arm": arm_type,
                
                # 原始角点
                "corners": corners[i][0].tolist()
            }
            
            detected_objects.append(obj_info)
            
            # 在图像上显示详细信息
            info_text = f"ID:{marker_id} ({center_x},{center_y})"
            cv2.putText(detected_image, info_text, (center_x + 20, center_y - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 显示基于底盘坐标
            coord_text = f"Base:({obj_info['base_coords']['X']},{obj_info['base_coords']['Y']})"
            cv2.putText(detected_image, coord_text, (center_x + 20, center_y + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # 显示手臂类型
            arm_text = f"Arm:{arm_type}"
            cv2.putText(detected_image, arm_text, (center_x + 20, center_y + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    else:
        cv2.putText(detected_image, "No ArUco Markers Detected", (50, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    return detected_image, detected_objects


def get_aruco_coordinates(frame, img_depth, camera_intrinsic, camera_distCoeffs,
                         controller, marker_size=0.04, aruco_dict=cv2.aruco.DICT_4X4_1000):
    """
    只获取ArUco码的坐标信息（不绘制图像），使用控制器的convert_camera_to_base函数
    
    返回:
    - detected_objects: 检测到的对象列表
    """
    # 初始化检测器
    detector = ArucoModule(aruco_dict, camera_intrinsic, camera_distCoeffs, marker_size)
    
    # 检测（不绘制）
    _, ids, corners = detector.detect(frame.copy(), putAxis=False)
    
    detected_objects = []
    
    if ids is not None and len(ids) > 0:
        for i in range(len(ids)):
            marker_id = int(ids[i][0])
            
            # 获取中心点像素坐标
            center_x = int(np.mean(corners[i][0][:, 0]))
            center_y = int(np.mean(corners[i][0][:, 1]))
            
            # 获取深度值
            depth_m = 0.0
            if img_depth is not None and 0 <= center_y < img_depth.shape[0] and 0 <= center_x < img_depth.shape[1]:
                depth_m = img_depth[center_y, center_x] / 1000.0
            
            # 计算相机坐标系下的3D坐标
            fx = camera_intrinsic[0, 0]
            fy = camera_intrinsic[1, 1]
            cx = camera_intrinsic[0, 2]
            cy = camera_intrinsic[1, 2]
            
            Z = depth_m
            X = (center_x - cx) * Z / fx if Z > 0 else 0
            Y = (center_y - cy) * Z / fy if Z > 0 else 0
            
            # 使用控制器的convert_camera_to_base计算底盘坐标
            camera_coords = {"X": X, "Y": Y, "Z": Z}
            try:
                base_coords = controller.convert_camera_to_base(camera_coords)
                base_coords_rounded = {
                    "X": round(base_coords[0], 4),
                    "Y": round(base_coords[1], 4),
                    "Z": round(base_coords[2], 4)
                }
            except Exception as e:
                print(f"坐标转换失败: {e}")
                base_coords_rounded = {"X": 0, "Y": 0, "Z": 0}
            
            # 确定使用哪只手臂
            arm_type = "left_arm" if base_coords_rounded["Y"] > 0 else "right_arm"
            
            # 整理信息
            obj_info = {
                "id": marker_id,
                "pixel_coords": (center_x, center_y),
                "depth": depth_m,
                "camera_coords": {"X": X, "Y": Y, "Z": Z},
                "base_coords": base_coords_rounded,
                "recommended_arm": arm_type
            }
            
            detected_objects.append(obj_info)
    
    return detected_objects


# 保持向后兼容的函数
def detect_frame(frame, img_depth, camera_intrinsic, camera_distCoeffs, marker_size=0.04):
    """
    原有的检测函数（向后兼容）
    """
    from scipy.spatial.transform import Rotation
    
    def pcam2base(target):
        """旧的坐标转换函数"""
        position = np.array([0.283, 0.035, 1.5775])
        rotation = Rotation.from_euler("xyz", [-3.14, 1.2408, 1.5707], degrees=False).as_matrix()
        
        tmat_cam_head = np.eye(4)
        tmat_cam_head[:3, :3] = rotation
        tmat_cam_head[:3, 3] = position

        tmat_mmk2 = np.eye(4)
        point3d = np.array([target[0], target[1], target[2], 1.0])
        posi_world = tmat_cam_head @ point3d
        posi_local = (np.linalg.inv(tmat_mmk2) @ posi_world.reshape(4, 1))[:3]
        return posi_world.squeeze(), posi_local.flatten()
    
    # 使用新的ArucoModule
    detector = ArucoModule(cv2.aruco.DICT_4X4_1000, camera_intrinsic, camera_distCoeffs, marker_size)
    frame, ids, corners = detector.detect(frame)

    detected_objects = []
    if ids is not None and len(ids) > 0:
        for i in range(len(ids)):
            marker_id = int(ids[i][0])

            center_x = int(np.mean(corners[i][0][:, 0]))
            center_y = int(np.mean(corners[i][0][:, 1]))
            depth_m = img_depth[center_y, center_x] / 1000.0 if img_depth is not None else 0.0

            fx = camera_intrinsic[0, 0]
            fy = camera_intrinsic[1, 1]
            cx = camera_intrinsic[0, 2]
            cy = camera_intrinsic[1, 2]

            Z = depth_m
            X = (center_x - cx) * Z / fx if Z > 0 else 0
            Y = (center_y - cy) * Z / fy if Z > 0 else 0
            
            obj_cam_pose = [X, Y, Z]
            posi_world, posi_local = pcam2base(obj_cam_pose)
            XW = (round(posi_world[0], 4),)
            YW = (round(posi_world[1], 4),)
            ZW = (round(posi_world[2], 4),)

            x_coords = corners[i][0][:, 0]
            y_coords = corners[i][0][:, 1]
            w = int(np.max(x_coords) - np.min(x_coords))
            h = int(np.max(y_coords) - np.min(y_coords))

            obj_info = {
                "class": "aruco",
                "confidence": 1.0,
                "id": marker_id,
                "x": center_x,
                "y": center_y,
                "w": w,
                "h": h,
                "XW": XW,
                "YW": YW,
                "ZW": ZW,
                "X": X,
                "Y": Y,
                "Z": Z,
                "R": np.eye(3),  # 简化的旋转矩阵
            }
            detected_objects.append(obj_info)

    else:
        cv2.putText(frame, "No Ids", (0, 64), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    return frame, detected_objects


# 测试函数
if __name__ == "__main__":
    from cam_calib import load_camera_params
    from mmk2_controller import MMK2Controller
    
    calib_txt = "./calib/camera_params.txt"
    camera_intrinsic, camera_distCoeffs = load_camera_params(calib_txt)
    print(f"相机内参: {camera_intrinsic}")
    
    # 创建控制器实例
    controller = MMK2Controller()
    
    marker_size = 0.04
    
    print("测试ArucoModule...")
    print("按 's' 保存图像, 'p' 打印坐标, 'q' 退出")
    
    try:
        # 设置头部姿势
        #controller.set_head_pose(0, -30)
        
        # 获取摄像头数据
        img_head, img_depth, _, _ = next(controller.mmk2.camera)
        
        # 使用新的检测函数（带控制器）
        detected_image, detected_objects = detect_with_controller(
            img_head, img_depth, camera_intrinsic, camera_distCoeffs, 
            controller, marker_size
        )
        
        # 显示图像
        cv2.imshow("ArUco Detection", detected_image)
        
        # 按键处理
        key = cv2.waitKey(0) & 0xFF
        if key == ord("s"):
            import time
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            cv2.imwrite(f"aruco_detection_{timestamp}.jpg", detected_image)
            print(f"截图已保存: aruco_detection_{timestamp}.jpg")
        
        elif key == ord("p"):
            print("\n" + "="*50)
            print("检测结果:")
            print("="*50)
            for obj in detected_objects:
                print(f"ID: {obj['id']}")
                print(f"  像素坐标: {obj['pixel_coords']}")
                print(f"  相机坐标: {obj['camera_coords']}")
                print(f"  底盘坐标: {obj['base_coords']}")
                print(f"  推荐手臂: {obj['recommended_arm']}")
                print("-" * 30)
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    cv2.destroyAllWindows()