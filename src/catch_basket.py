# catch_basket.py
import cv2
import numpy as np
import time
import json
from aruco_module import detect_with_controller
from robot.mmk2_controller import MMK2Controller


class ArucoGraspSystemUpdate:
    def __init__(self, target_ids=[20, 40], marker_size=0.04, 
                 aruco_dict=cv2.aruco.DICT_4X4_1000):
        """
        基于MMK2Controller的ArUco抓取系统
        
        参数:
        - target_ids: 目标二维码ID列表，默认[20, 40]
        - marker_size: ArUco码物理尺寸（米）
        - aruco_dict: ArUco字典类型
        """
        # 使用现有的MMK2Controller
        self.controller = MMK2Controller()
        
        # 从控制器获取相机参数
        self.camera_intrinsic = self.controller.camera_intrinsic
        self.camera_distCoeffs = self.controller.camera_distCoeffs
        
        # 配置参数
        self.target_ids = target_ids
        self.marker_size = marker_size
        self.aruco_dict = aruco_dict
        
        # 抓取配置
        self.grasp_config = {
            "gripper_val": 0.05,      # 抓取时夹爪开合度
            "ready_distance": 0.10,  # 准备位置距离
            "forward_distance": 0.16, # 前移距离
            "angle_deg": {"x": 0.0, "y": 90.0, "z": 0.0},  # 末端角度
            "arm_type": "left_arm"   # 固定使用左臂
        }
        
        # 状态变量
        self.running = False
        self.frame_count = 0
        self.is_grasping = False
        self.detection_history = []
        self.target_positions = {}  # 存储目标位置 {id: {'X': x, 'Y': y, 'Z': z}}
        
        print("="*60)
        print("ArUco二维码抓取系统初始化")
        print("="*60)
        print(f"目标ID: {self.target_ids}")
        print(f"使用手臂: {self.grasp_config['arm_type']}")
        print(f"使用模块: aruco_module.ArucoModule")
        print("="*60)
    
    def start_detection(self, display=False, auto_mode="manual"):
        """
        开始ArUco检测并返回目标位置
        
        参数:
        - display: 是否显示图像
        - auto_mode: 自动模式 ("manual"-手动, "auto"-自动)
        
        返回:
        - 包含目标ID和对应底盘坐标的字典 {id: {'X': x, 'Y': y, 'Z': z}}
        """
        if self.controller.task_in_progress:
            print("控制器已有任务在执行，请等待完成")
            return {}
        
        self.running = True
        print("开始ArUco检测...")
        print(f"模式: {auto_mode}")
        print("快捷键: g-抓取, s-保存, p-打印, q-退出")
        print("-" * 50)
        
        # 重置目标位置
        self.target_positions = {}
        
        try:
            # 设置机器人头部姿势
            # self.controller.set_head_pose(0, 0)
            
            while self.running:
                try:
                    # 通过控制器获取摄像头数据
                    camera_data = next(self.controller.mmk2.camera)
                    if camera_data is None:
                        print("摄像头数据获取失败")
                        time.sleep(0.1)
                        continue
                    
                    img_head, img_depth, _, _ = camera_data
                    self.frame_count += 1
                    
                    # 检测ArUco码（使用控制器的坐标转换）
                    detected_image, detected_objects = detect_with_controller(
                        img_head, 
                        img_depth, 
                        self.camera_intrinsic, 
                        self.camera_distCoeffs,
                        self.controller,  # 传递控制器实例
                        self.marker_size,
                        self.aruco_dict
                    )

                    # 保存检测历史
                    if detected_objects:
                        self.detection_history.extend(detected_objects)
                    
                    # 筛选目标二维码
                    target_objects = self._filter_targets(detected_objects)
                    
                    # 更新目标位置字典
                    self.target_positions = {}
                    for obj in target_objects:
                        self.target_positions[obj['id']] = {
                            'X': float(obj['base_coords']['X']),
                            'Y': float(obj['base_coords']['Y']),
                            'Z': float(obj['base_coords']['Z'])
                        }

                    
                    
                    # 绘制检测结果
                    if display:
                        self._draw_detection_results(detected_image, detected_objects, target_objects)
                        
                        # 显示系统状态
                        self._display_system_status(detected_image, auto_mode, target_objects)
                    
                        cv2.imshow("ArUco Detection", detected_image)
                        
                        # 按键处理
                        key = cv2.waitKey(1) & 0xFF
                        
                        if key == ord('g') and target_objects and not self.is_grasping:
                            # 手动抓取
                            self._execute_grasp(target_objects[0])
                        
                        elif key == ord('s'):
                            self._save_current_data(img_head, detected_objects)
                        
                        elif key == ord('p'):
                            self._print_detailed_info(detected_objects)
                        
                        elif key == ord('q'):
                            print("退出检测...")
                            self.running = False
                            break
                        
                    # 自动模式
                    if auto_mode == "auto" and target_objects and not self.is_grasping:
                        self._execute_grasp(target_objects[0])
                    
                except StopIteration:
                    print("摄像头迭代器结束")
                    break
                except Exception as e:
                    print(f"检测循环错误: {type(e).__name__}: {str(e)[:100]}")
                    time.sleep(0.1)
                
                # 返回当前目标位置
                yield self.target_positions
        
        except KeyboardInterrupt:
            print("\n用户中断检测")
        except Exception as e:
            print(f"系统错误: {e}")
        finally:
            self._cleanup()
            
        # 检测结束后返回空字典
        return {}
    
    def end_detection(self):
        """
        结束检测
        """
        print("正在结束检测...")
        self.running = False
        self._cleanup()
        print("检测已结束")
        return self.target_positions  # 返回最后检测到的目标位置
    
    def detect_once(self, target_ids=None, display=False):
        """
        只检测一帧图像
        
        参数:
            target_ids: 需要筛选的aruco id列表，例如 [10,20]
            display: 是否显示图像
            
        返回:
            target_positions: {id: {'X':x, 'Y':y, 'Z':z}}
        """

        target_positions = {}

        try:
            # 1️⃣ 获取一帧图像
            camera_data = next(self.controller.mmk2.camera)
            if camera_data is None:
                print("摄像头数据获取失败")
                return {}

            img_head, img_depth, _, _ = camera_data

            # 2️⃣ 调用你的检测函数
            detected_image, detected_objects = detect_with_controller(
                img_head,
                img_depth,
                self.camera_intrinsic,
                self.camera_distCoeffs,
                self.controller,
                self.marker_size,
                self.aruco_dict
            )
            print("DONE")

            # 3️⃣ 筛选目标ID
            for obj in detected_objects:
                marker_id = obj['id']

                if (target_ids is None) or (marker_id in target_ids):

                    target_positions[marker_id] = {
                        'X': float(obj['base_coords']['X']),
                        'Y': float(obj['base_coords']['Y']),
                        'Z': float(obj['base_coords']['Z'])
                    }

            # 4️⃣ 显示图像（可选）
            if display:
                cv2.imshow("Detect Once", detected_image)
                cv2.waitKey(1)

            return target_positions

        except StopIteration:
            print("摄像头停止")
            return {}
        except Exception as e:
            print(f"detect_once错误: {e}")
            return {}

    
    def get_target_positions(self):
        """
        获取当前检测到的目标位置
        
        返回:
        - 包含目标ID和对应底盘坐标的字典 {id: {'X': x, 'Y': y, 'Z': z}}
        """
        return self.target_positions.copy()  # 返回副本
    
    def _filter_targets(self, detected_objects):
        """筛选目标二维码"""
        if not detected_objects:
            return []
        return [obj for obj in detected_objects if obj['id'] in self.target_ids]
    
    def _draw_detection_results(self, image, all_objects, target_objects):
        """在图像上绘制检测结果"""
        # 绘制所有检测到的二维码
        for obj in all_objects:
            center_x, center_y = obj['pixel_coords']
            color = (100, 100, 100)  # 灰色
            cv2.circle(image, (center_x, center_y), 6, color, 2)
            cv2.putText(image, str(obj['id']), (center_x + 10, center_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # 高亮显示目标二维码
        for obj in target_objects:
            center_x, center_y = obj['pixel_coords']
            color = (0, 0, 255) if obj['id'] == 20 else (255, 0, 0)  # 红色ID20，蓝色ID40
            cv2.circle(image, (center_x, center_y), 10, color, -1)
            cv2.circle(image, (center_x, center_y), 15, color, 2)
            cv2.putText(image, f"TARGET {obj['id']}", (center_x - 30, center_y - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # 显示底盘坐标
            coord_text = f"Base:({obj['base_coords']['X']:.3f},{obj['base_coords']['Y']:.3f})"
            cv2.putText(image, coord_text, (center_x - 30, center_y + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    def _display_system_status(self, image, auto_mode, target_objects):
        """显示系统状态"""
        # 显示帧数
        cv2.putText(image, f"Frame: {self.frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 显示目标状态
        if target_objects:
            target_text = f"Targets: {[obj['id'] for obj in target_objects]}"
            cv2.putText(image, target_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(image, "No Target", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # 显示模式
        mode_color = (255, 255, 0) if auto_mode == "manual" else (0, 255, 0)
        mode_text = "MANUAL" if auto_mode == "manual" else "AUTO"
        cv2.putText(image, f"Mode: {mode_text}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
        
        # 显示抓取状态
        if self.is_grasping:
            cv2.putText(image, "GRASPING...", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # 显示目标位置数量
        pos_count = len(self.target_positions)
        cv2.putText(image, f"Positions: {pos_count}", (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    def _execute_grasp(self, target_object):
        """执行抓取操作"""
        if self.controller.task_in_progress:
            print("控制器已有任务在执行，请等待完成")
            return
        
        try:
            self.is_grasping = True
            print(f"\n开始抓取 ID {target_object['id']}...")
            
            # 获取目标位置（已经是底盘坐标）
            target_pose = target_object['base_coords']
            
            print(f"目标位置: {target_pose}")
            print(f"抓取配置: {self.grasp_config}")
            
            # 使用控制器的抓取方法
            self.controller.grasp_single_target(
                target_pose=target_pose,
                arm_type=self.grasp_config["arm_type"],
                angle_deg_dict=self.grasp_config["angle_deg"],
                gripper_val=self.grasp_config["gripper_val"],
                ready_distance=self.grasp_config["ready_distance"],
                forward_distance=self.grasp_config["forward_distance"]
            )
            
            print(f"✅ 抓取完成! ID: {target_object['id']}")
            
        except Exception as e:
            print(f"抓取错误: {type(e).__name__}: {e}")
        finally:
            self.is_grasping = False
    
    def _save_current_data(self, image, detected_objects):
        """保存当前帧数据"""
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        frame_id = self.frame_count
        
        try:
            # 保存图像
            image_filename = f"aruco_frame_{timestamp}_f{frame_id}.jpg"
            cv2.imwrite(image_filename, image)
            print(f"✅ 图像已保存: {image_filename}")
            
            # 保存检测数据
            if detected_objects:
                data_filename = f"aruco_data_{timestamp}_f{frame_id}.json"
                with open(data_filename, 'w') as f:
                    json.dump(detected_objects, f, indent=2, default=self._json_serializer)
                print(f"✅ 检测数据已保存: {data_filename}")
            
            # 保存目标位置
            if self.target_positions:
                pos_filename = f"target_positions_{timestamp}_f{frame_id}.json"
                with open(pos_filename, 'w') as f:
                    json.dump(self.target_positions, f, indent=2)
                print(f"✅ 目标位置已保存: {pos_filename}")
                
        except Exception as e:
            print(f"保存数据失败: {e}")
    
    def _json_serializer(self, obj):
        """JSON序列化辅助函数"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    
    def _print_detailed_info(self, detected_objects):
        """打印详细检测信息"""
        print("\n" + "="*60)
        print(f"帧 {self.frame_count} 检测结果:")
        print("="*60)
        
        if detected_objects:
            target_objects = self._filter_targets(detected_objects)
            
            if target_objects:
                print("【目标二维码】:")
                for obj in target_objects:
                    print(f"  ID {obj['id']}:")
                    print(f"    像素坐标: {obj['pixel_coords']}")
                    print(f"    相机坐标: {obj['camera_coords']}")
                    print(f"    底盘坐标: {obj['base_coords']}")
                    print(f"    深度: {obj['depth']:.3f}m")
            
            # 其他二维码
            other_objects = [obj for obj in detected_objects if obj['id'] not in self.target_ids]
            if other_objects:
                print(f"\n【其他二维码 ({len(other_objects)}个)】:")
                for obj in other_objects[:3]:  # 只显示前3个
                    print(f"  ID {obj['id']}: 位置{obj['pixel_coords']}")
        else:
            print("未检测到二维码")
        
        print("="*60)
        
        # 打印目标位置字典
        if self.target_positions:
            print("目标位置字典:")
            for target_id, coords in self.target_positions.items():
                print(f"  ID {target_id}: X={coords['X']:.3f}, Y={coords['Y']:.3f}, Z={coords['Z']:.3f}")
            print("="*60)
    
    def _cleanup(self):
        """清理资源"""
        print("\n清理资源...")
        cv2.destroyAllWindows()
        print("系统退出完成")


def main():
    """主函数"""
    try:
        # 创建抓取系统
        grasp_system = ArucoGraspSystemUpdate(
            target_ids=[5],  # 只抓取ID为5的二维码
            marker_size=0.019,
            aruco_dict=cv2.aruco.DICT_4X4_1000
        )
        
        print("="*60)
        print("ArUco二维码抓取系统")
        print("="*60)
        print("1. 手动模式 (按'g'键抓取)")
        print("2. 自动模式 (检测到目标自动抓取)")
        print("3. 退出")
        print("="*60)
        
        while True:
            choice = input("请选择模式 (1/2/3): ").strip()
            
            if choice == "1":
                print("\n手动模式 - 按'g'键抓取, 'q'键退出")
                print("目标位置会实时返回为字典格式: {id: {'X': x, 'Y': y, 'Z': z}}")
                print("-" * 50)
                
                # 启动检测（作为生成器）
                for target_positions in grasp_system.start_detection(
                    display=True,
                    auto_mode="manual"
                ):
                    # 这里可以处理返回的目标位置字典
                    # 例如：保存、打印或传递给其他函数
                    if target_positions:
                        print(f"\r当前检测到目标: {list(target_positions.keys())}", end="")
                        print("位置是：", target_positions, end="")
                    
                # 检测结束后获取最终位置
                final_positions = grasp_system.get_target_positions()
                print(f"\n检测结束，最终目标位置: {final_positions}")
                
            elif choice == "2":
                print("\n自动模式 - 检测到目标自动抓取，按'q'键退出")
                print("目标位置会实时返回为字典格式: {id: {'X': x, 'Y': y, 'Z': z}}")
                print("-" * 50)
                
                # 启动检测（作为生成器）
                for target_positions in grasp_system.start_detection(
                    display=True,
                    auto_mode="auto"
                ):
                    # 这里可以处理返回的目标位置字典
                    if target_positions:
                        print(f"\r当前检测到目标: {list(target_positions.keys())}", end="")
                    
                # 检测结束后获取最终位置
                final_positions = grasp_system.get_target_positions()
                print(f"\n检测结束，最终目标位置: {final_positions}")
                
            elif choice == "3":
                print("退出系统...")
                break
            else:
                print("无效选择，请重新输入")
        
    except Exception as e:
        print(f"系统启动失败: {e}")
        import traceback
        traceback.print_exc()


# 简单的使用示例函数
def example_simple_usage():
    """
    简单的使用示例：
    1. 启动检测并获取目标位置
    2. 使用目标位置进行其他操作
    3. 结束检测
    """
    system = ArucoGraspSystemUpdate()
    
    print("示例1: 单次获取目标位置")
    positions = system.get_target_positions()
    print(f"初始位置: {positions}")
    
    print("\n示例2: 启动检测并实时获取位置")
    # 启动检测（作为生成器）
    detection_generator = system.start_detection(display=True, auto_mode="manual")
    
    # 运行检测10秒
    start_time = time.time()
    try:
        while time.time() - start_time < 10:
            # 获取当前帧的目标位置
            positions = next(detection_generator)
            if positions:
                print(f"目标位置: {positions}")
            time.sleep(0.5)  # 每0.5秒获取一次
    except StopIteration:
        pass  # 生成器结束
    
    # 结束检测
    final_positions = system.end_detection()
    print(f"\n最终检测到的目标位置: {final_positions}")
    
    return final_positions


if __name__ == "__main__":
    # 运行主函数
    # main()
    
    # 或者运行简单示例
    positions = example_simple_usage()
    print(f"获取到的目标位置: {positions}")