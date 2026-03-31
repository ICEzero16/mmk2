import io
import sys
import cv2
import queue
# import rclpy
import threading
import tkinter as tk
from robot.mmk2_controller import MMK2Controller
import threading
# from rclpy.executors import SingleThreadedExecutor


class MMK2GUI:
    def __init__(self):
        # 设置日志重定向到队列
        self.log_queue = queue.Queue()
        sys.stdout = self.StdoutRedirector(self.log_queue)

        self.controller = MMK2Controller()

        # 机器人状态参数默认值
        self.arm_type = "left_arm"
        self.gripper_value = 30  # 0 ~ 55
        self.angle_x_deg = 0.0
        self.angle_y_deg = 90.0
        self.angle_z_deg = 0.0
        self.ready_distance = 0.10
        self.forward_distance = 0.13

        # 初始化 CV2 窗口
        self.image_window = "Image Viewer"
        self.display_height = 360
        self._init_cv2_gui()

        # 以独立线程初始化 Tkinter GUI
        self.tk_thread = threading.Thread(target=self._init_tk_gui, daemon=True)
        self.tk_thread.start()

    # def _run_ros_spin(self, camera_node):
    #     executor = SingleThreadedExecutor()
    #     executor.add_node(camera_node)
    #     try:
    #         while rclpy.ok():
    #             executor.spin_once(timeout_sec=0.05)
    #     finally:
    #         executor.shutdown()
    #         camera_node.destroy_node()

    class StdoutRedirector(io.TextIOBase):
        def __init__(self, queue):
            self.queue = queue

        def write(self, msg):
            if msg.strip():
                self.queue.put(msg)

        def flush(self):
            pass

    def _on_arm_type_changed(self, *args):
        self.arm_type = self.arm_type_button.get()
        print(f"[Radio] Arm selection changed: {self.arm_type}")

    def _init_cv2_gui(self):
        cv2.namedWindow(self.image_window)
        cv2.setMouseCallback(self.image_window, self.mouse_callback)

    def _init_tk_gui(self):
        self.root = tk.Tk()
        self.root.title("MMK2 Control Panel")

        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # === 控制面板 Frame ===
        control_frame = tk.Frame(self.root)
        control_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=10)

        # === Gripper Frame ===
        gripper_frame = tk.Frame(control_frame)
        gripper_frame.grid(row=0, column=0, sticky="w")

        tk.Label(gripper_frame, text="Gripper Val:").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        self.gripper_value_button = tk.IntVar(value=30)
        self.gripper_value_button.trace_add("write", self._on_gripper_change)

        for i, val in enumerate([0, 10, 30, 55]):
            tk.Radiobutton(gripper_frame, text=str(val), variable=self.gripper_value_button, value=val).grid(
                row=0, column=i + 1, padx=5, sticky="w"
            )

        # === Angle Frame ===
        angle_frame = tk.Frame(control_frame)
        angle_frame.grid(row=1, column=0, sticky="w")

        angle_labels = ["Angle X:", "Angle Y:", "Angle Z:"]
        angle_vars = [self.angle_x_deg, self.angle_y_deg, self.angle_z_deg]
        self.angle_entries = []

        for i, (label, val) in enumerate(zip(angle_labels, angle_vars)):
            tk.Label(angle_frame, text=label).grid(row=0, column=i * 2, padx=5, pady=5, sticky="e")
            entry = tk.Entry(angle_frame, width=6)
            entry.grid(row=0, column=i * 2 + 1, padx=5, pady=5, sticky="w")
            entry.insert(0, str(val))
            self.angle_entries.append(entry)

        self.angle_entry_x, self.angle_entry_y, self.angle_entry_z = self.angle_entries

        # === Command Frame ===
        command_frame = tk.Frame(control_frame)
        command_frame.grid(row=2, column=0, columnspan=10, sticky="w")

        tk.Button(command_frame, text="Click Grasp", command=self._click_grasp).grid(row=0, column=0, padx=5, pady=5)
        tk.Button(command_frame, text="Place", command=self._place).grid(row=0, column=1, padx=5, pady=5)

        tk.Label(command_frame, text="Spine Shift:").grid(row=0, column=2, padx=5, pady=5, sticky="e")
        self.delta_spine = tk.Entry(command_frame, width=6)
        self.delta_spine.grid(row=0, column=3, padx=5, pady=5)
        self.delta_spine.insert(0, str(0.0))

        tk.Button(command_frame, text="Set Spine", command=self._apply_spine_shift).grid(
            row=0, column=4, padx=5, pady=5
        )

        tk.Label(command_frame, text="Head Pose:").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        # self.head_pose = tk.Entry(command_frame, width=6)
        # self.head_pose.grid(row=0, column=6, padx=5, pady=5)
        # self.head_pose.insert(0, str(0.0))

        # tk.Button(command_frame, text="Set Head", command=self._apply_head).grid(row=0, column=7, padx=5, pady=5)
        # tk.Button(command_frame, text="Set Head", command=self._apply_head).grid(row=0, column=7, padx=5, pady=5)
        tk.Button(command_frame, text="Reset", command=lambda: self.controller.set_head_pose(0, -1.08)).grid(
            row=1, column=1, padx=5, pady=2
        )
        tk.Button(command_frame, text="45°", command=lambda: self.controller.set_head_pose(0, -0.7854)).grid(
            row=1, column=2, padx=5, pady=2
        )
        tk.Button(command_frame, text="25°", command=lambda: self.controller.set_head_pose(0, -0.45)).grid(
            row=1, column=3, padx=5, pady=2
        )
        tk.Button(command_frame, text="0°", command=lambda: self.controller.set_head_pose(0, 0)).grid(
            row=1, column=4, padx=5, pady=2
        )

        for i in range(10):
            command_frame.grid_columnconfigure(i, weight=1)

        # === Action Commands Frame ===
        action_frame = tk.LabelFrame(control_frame, text="Action Commands", padx=5, pady=5)
        action_frame.grid(row=3, column=0, columnspan=10, pady=5, sticky="ew")

        tk.Button(action_frame, text="Ready", command=self._move_ready_pose).grid(row=0, column=0, padx=10, pady=2)
        tk.Button(action_frame, text="Rush", command=self._move_grasp_pose).grid(row=0, column=1, padx=10, pady=2)
        tk.Button(action_frame, text="Grasp", command=self._grasp_target).grid(row=0, column=2, padx=10, pady=2)

        tk.Label(action_frame, text="ready distance:").grid(row=0, column=3, padx=5)
        self.ready_dis_entry = tk.Entry(action_frame, width=10)
        self.ready_dis_entry.insert(0, str(self.ready_distance))
        self.ready_dis_entry.grid(row=0, column=4, padx=5)

        tk.Label(action_frame, text="rush distance:").grid(row=0, column=5, padx=5)
        self.rush_dis_entry = tk.Entry(action_frame, width=10)
        self.rush_dis_entry.insert(0, str(self.forward_distance))
        self.rush_dis_entry.grid(row=0, column=6, padx=5)

        # === Pose Frame ===
        pose_frame = tk.LabelFrame(control_frame, text="Control Arm Pose", padx=5, pady=5)
        pose_frame.grid(row=4, column=0, columnspan=10, pady=5, sticky="ew")

        self.arm_type_button = tk.StringVar(value="left_arm")
        self.arm_type = self.arm_type_button.get()
        self.arm_type_button.trace_add("write", self._on_arm_type_changed)

        tk.Radiobutton(pose_frame, text="Left Arm", variable=self.arm_type_button, value="left_arm").grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        tk.Radiobutton(pose_frame, text="Right Arm", variable=self.arm_type_button, value="right_arm").grid(
            row=0, column=2, columnspan=2, sticky="w"
        )
        tk.Button(pose_frame, text="Pour Low", command=self._pour_low).grid(row=1, column=3, padx=10, pady=2)
        tk.Button(pose_frame, text="Pour high", command=self._pour_high).grid(row=1, column=4, padx=10, pady=2)
        tk.Button(pose_frame, text="Pour rotate", command=self._pour_rotate).grid(row=1, column=4, padx=10, pady=2)

        directions = [
            ("Up", 1, 0),
            ("Down", 1, 2),
            ("Left", 2, 0),
            ("Right", 2, 2),
            ("Forward", 1, 1),
            ("Backward", 2, 1),
        ]

        for text, r, c in directions:
            tk.Button(pose_frame, text=text, command=lambda t=text.lower(): self._move_arm(t)).grid(
                row=r, column=c, padx=5, pady=2
            )

        # === Reset Frame ===
        reset_frame = tk.LabelFrame(control_frame, text="Use Preset Pose", padx=5, pady=5)
        reset_frame.grid(row=5, column=0, columnspan=10, pady=5, sticky="ew")

        tk.Button(reset_frame, text="Down All", command=lambda: self._down_arm()).grid(row=0, column=0, padx=5, pady=2)
        tk.Button(reset_frame, text="Reset Arms", command=lambda: self._reset_arm("all_arm")).grid(
            row=0, column=1, padx=5, pady=2
        )
        tk.Button(reset_frame, text="Back Left", command=lambda: self._back_arm("left_arm")).grid(
            row=0, column=2, padx=5, pady=2
        )
        tk.Button(reset_frame, text="Back Right", command=lambda: self._back_arm("right_arm")).grid(
            row=0, column=3, padx=5, pady=2
        )
        # tk.Button(reset_frame, text="Reset Head", command=lambda: self.controller.set_head_pose(0, -1.08)).grid(row=0, column=4, padx=5, pady=2)
        tk.Button(reset_frame, text="Reset Spine", command=lambda: self.controller.mmk2.set_robot_spine(0.0)).grid(
            row=0, column=4, padx=5, pady=2
        )
        tk.Button(reset_frame, text="Throw", command=lambda: self.controller.throw_trash()).grid(
            row=0, column=5, padx=5, pady=2
        )

        # === Base Frame ===
        base_frame = tk.LabelFrame(control_frame, text="Base Commands", padx=5, pady=5)
        base_frame.grid(row=6, column=0, columnspan=10, pady=5, sticky="ew")

        # tk.Button(base_frame, text="Forward", command=lambda: self.move_by_base("forward")).grid(row=1, column=0, padx=5, pady=2)
        # tk.Button(base_frame, text="Backward", command=lambda: self.move_by_base("backward")).grid(row=1, column=1, padx=5, pady=2)
        # tk.Button(base_frame, text="Left", command=lambda: self.move_by_base("left")).grid(row=1, column=2, padx=5, pady=2)
        # tk.Button(base_frame, text="Right", command=lambda: self.move_by_base("right")).grid(row=1, column=3, padx=5, pady=2)
        # tk.Button(base_frame, text="Move", command=lambda: self._click_move()).grid(row=1, column=4, padx=5, pady=2)
        # tk.Label(base_frame, text="duration:").grid(row=1, column=5, padx=5)
        # self.duration_entry = tk.Entry(base_frame, width=5)
        # self.duration_entry.insert(0, str(0.5))
        # self.duration_entry.grid(row=1, column=6, padx=5)
        tk.Button(base_frame, text="Move", command=lambda: self._click_move()).grid(row=1, column=0, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Forward 0.5s",
            command=lambda: self.controller.move_by_base(direction_str="forward", duration=500),
        ).grid(row=2, column=0, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Forward 1s",
            command=lambda: self.controller.move_by_base(direction_str="forward", duration=1000),
        ).grid(row=2, column=1, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Forward 2s",
            command=lambda: self.controller.move_by_base(direction_str="forward", duration=2000),
        ).grid(row=2, column=2, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Backward 0.5s",
            command=lambda: self.controller.move_by_base(direction_str="backward", duration=500),
        ).grid(row=2, column=3, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Backward 1s",
            command=lambda: self.controller.move_by_base(direction_str="backward", duration=1000),
        ).grid(row=2, column=4, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Backward 2s",
            command=lambda: self.controller.move_by_base(direction_str="backward", duration=2000),
        ).grid(row=2, column=5, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Left 0.2s",
            command=lambda: self.controller.move_by_base(direction_str="left", duration=200),
        ).grid(row=3, column=0, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Left 0.5s",
            command=lambda: self.controller.move_by_base(direction_str="left", duration=500),
        ).grid(row=3, column=1, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Left 1s",
            command=lambda: self.controller.move_by_base(direction_str="left", duration=1000),
        ).grid(row=3, column=2, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Right 0.2s",
            command=lambda: self.controller.move_by_base(direction_str="right", duration=200),
        ).grid(row=3, column=3, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Right 0.5s",
            command=lambda: self.controller.move_by_base(direction_str="right", duration=500),
        ).grid(row=3, column=4, padx=5, pady=2)
        tk.Button(
            base_frame,
            text="Right 1s",
            command=lambda: self.controller.move_by_base(direction_str="right", duration=1000),
        ).grid(row=3, column=5, padx=5, pady=2)

        # === 日志区域 ===
        self.log_text = tk.Text(self.root, height=15, wrap=tk.WORD)
        self.log_text.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

        self._update_log()
        self.root.mainloop()

    def _move_arm(self, move_type: str):
        print(f"[Button] Move {self.arm_type} {move_type}")
        arm_type = self.arm_type_button.get()
        # self.controller.move_arm_position(arm_type, move_type)
        threading.Thread(target=self.controller.move_arm_position, args=(arm_type, move_type), daemon=True).start()

    def move_by_base(self, direction_str: str):
        duration = float(self.duration_entry.get())
        duration = int(duration * 1000)
        print(f"准备调用底盘移动方法，方向: {direction_str}，执行时长: {duration} 毫秒")
        self.controller.move_by_base(direction_str=direction_str, duration=duration)

    def _update_log(self):
        try:
            while not self.log_queue.empty():
                msg = self.log_queue.get_nowait()
                self.log_text.insert(tk.END, msg + "\n")
                self.log_text.see(tk.END)
        except queue.Empty:
            pass
        self.root.after(100, self._update_log)

    # def _on_gripper_change(self, val):
    #     self.gripper_value = int(val)
    def _on_gripper_change(self, *args):
        val = self.gripper_value_button.get()
        print(f"Gripper value changed to {val}")
        self.gripper_value = int(val)

    def _click_grasp(self):
        arm_type = self.arm_type
        try:
            angle_x = float(self.angle_entry_x.get())
            angle_y = float(self.angle_entry_y.get())
            angle_z = float(self.angle_entry_z.get())
        except ValueError:
            angle_x = 0.0
            angle_y = 90.0
            angle_z = 0.0
        angle_deg_dict = {"x": angle_x, "y": angle_y, "z": angle_z}

        gripper_val = self.gripper_value / 55.0
        self.controller.trigger_select_grasp_flow(arm_type, gripper_val, angle_deg_dict)

    def _click_move(self):
        print("已点click move")
        arm_type = self.arm_type
        try:
            angle_x = float(self.angle_entry_x.get())
            angle_y = float(self.angle_entry_y.get())
            angle_z = float(self.angle_entry_z.get())
        except ValueError:
            angle_x = 0.0
            angle_y = 90.0
            angle_z = 0.0
        angle_deg_dict = {"x": angle_x, "y": angle_y, "z": angle_z}

        gripper_val = self.gripper_value / 55.0
        self.controller.trigger_move_flow(arm_type, gripper_val, angle_deg_dict)

    def _pour_low(self):
        self.controller.mmk2.pour_low()

    def _pour_high(self):
        self.controller.mmk2.pour_high()
    
    def _pour_rotate(self):
        self.controller.mmk2.pour_rotate()

    def _place(self):
        arm_type = self.arm_type
        try:
            angle_x = float(self.angle_entry_x.get())
            angle_y = float(self.angle_entry_y.get())
            angle_z = float(self.angle_entry_z.get())
        except ValueError:
            angle_x = 0.0
            angle_y = 90.0
            angle_z = 0.0
        angle_deg_dict = {"x": angle_x, "y": angle_y, "z": angle_z}

        gripper_val = 1.0
        self.controller.trigger_place_flow(arm_type, gripper_val, angle_deg_dict)

    def _open_door(self):
        self.controller.trigger_open_door_flow()

    def _reset_arm(self, arm):
        self.controller.mmk2.reset_start(arm)

    def _back_arm(self, arm):
        self.controller.mmk2.back_arm(arm)

    def _down_arm(self):
        self.controller.mmk2.reset_stop()

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            img_head, img_depth, _, _ = next(self.controller.mmk2.camera)
            h, w = img_head.shape[:2]
            display_width = int(w * (self.display_height / h))
            original_x = int(x * (w / display_width))
            original_y = int(y * (h / self.display_height))
            click_depth = img_depth[original_y, original_x] / 1000.0

            fx = self.controller.camera_intrinsic[0, 0]
            fy = self.controller.camera_intrinsic[1, 1]
            cx = self.controller.camera_intrinsic[0, 2]
            cy = self.controller.camera_intrinsic[1, 2]

            Z = click_depth
            X = (original_x - cx) * Z / fx
            Y = (original_y - cy) * Z / fy
            target = {"X": X, "Y": Y, "Z": Z}
            obj_base_position_with_fixed_mat = self.controller.convert_camera_to_base_with_fixed_mat(target)
            self.controller.click_target_base_position_with_fixed_mat = {
                "class": "click_point",
                "X": round(obj_base_position_with_fixed_mat[0], 4),
                "Y": round(obj_base_position_with_fixed_mat[1], 4),
                "Z": round(obj_base_position_with_fixed_mat[2], 4),
            }

            obj_base_pose = self.controller.convert_camera_to_base(target)
            self.controller.click_target_base_position = {
                "class": "click_point",
                "X": round(obj_base_pose[0], 4),
                "Y": round(obj_base_pose[1], 4),
                "Z": round(obj_base_pose[2], 4),
            }
            self.arm_type = "left_arm" if self.controller.click_target_base_position["Y"] > 0 else "right_arm"
            if self.arm_type == "left_arm":
                self.arm_type_button.set("left_arm")
            else:
                self.arm_type_button.set("right_arm")
            print(f"[Click] image point (X, Y, Z): {target}")
            print(f"[Click] base point (X,Y,Z): {obj_base_pose}")
            print(f"[Click] FIXED MAT base point (X,Y,Z): {obj_base_position_with_fixed_mat}")
            print(f"[Click] selected arm: {self.arm_type}")

    def _move_ready_pose(self):
        arm_type = self.arm_type
        print(f"[Button] Move {arm_type} to ready pose")
        ready_distance = float(self.ready_dis_entry.get())

        try:
            angle_x = float(self.angle_entry_x.get())
            angle_y = float(self.angle_entry_y.get())
            angle_z = float(self.angle_entry_z.get())
        except ValueError:
            angle_x = 0.0
            angle_y = 90.0
            angle_z = 0.0
        angle = {"x": angle_x, "y": angle_y, "z": angle_z}
        self.controller.move_to_ready_position(arm_type, target_pose=None, ready_distance=ready_distance, angle_deg_dict=angle, use_click_target=True)

    def _move_grasp_pose(self):
        arm_type = self.arm_type
        print(f"[Button] Move {arm_type} to grasp pose")
        # gripper_val = self.gripper_value / 55.0
        rush_distance = float(self.rush_dis_entry.get())
        # self.controller.move_and_grasp(arm_type, gripper_val, rush_distance)
        self.controller.move_to_grasp_position(arm_type, forward_distance=rush_distance)

    def _grasp_target(self):
        arm_type = self.arm_type
        print(f"grasp target value {self.gripper_value} {arm_type}")
        gripper_val = self.gripper_value / 55.0
        # print("gripper val",self.gripper_value)
        self.controller.set_gripper_val(arm_type=arm_type, gripper_val=gripper_val)

    def _apply_spine_shift(self):
        spine_shift = float(self.delta_spine.get())
        spine_shift = spine_shift * (-1)
        self.controller.set_spine_pose(spine_shift)

    def _apply_head(self):
        head_pose = float(self.head_pose.get())
        self.controller.set_head_pose(pitch=head_pose)

    def run(self):
        while True:
            for img_head, img_depth, img_left, img_right in self.controller.mmk2.camera:
                h, w = img_head.shape[:2]
                width = int(w * (self.display_height / h))

                # Head 图像处理并显示
                img_resized = cv2.resize(img_head, (width, self.display_height))
                _, img_encoded = cv2.imencode(".jpg", img_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
                img_decoded = cv2.imdecode(img_encoded, 1)

                cv2.putText(img_decoded, "'m': click grasp", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(
                    img_decoded, f"Arm: {self.arm_type}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
                )
                # cv2.imshow("Head Camera", img_decoded)
                cv2.imshow(self.image_window, img_decoded)

                # 左手相机显示
                # img_left_resized = cv2.resize(img_left, (width, self.display_height))
                # cv2.imshow("Left Camera", img_left_resized)
                # # 右手相机显示
                # img_right_resized = cv2.resize(img_right, (width, self.display_height))
                # cv2.imshow("Right Camera", img_right_resized)

                # 按键检测
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    cv2.destroyAllWindows()
                    return


if __name__ == "__main__":
    gui = MMK2GUI()
    gui.run()
