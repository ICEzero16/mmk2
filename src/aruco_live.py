import cv2
import time
from mmk2_controller import MMK2Controller
from aruco_detect import detect_frame


def main():

    controller = MMK2Controller()

    print("开始实时ArUco检测，按 q 退出")

    while True:
        # =========================
        # 1. 获取 RealSense 图像
        # =========================
        img_head, img_depth, _, _ = next(controller.mmk2.camera)

        # =========================
        # 2. ArUco检测
        # =========================
        frame, detected_objects = detect_frame(
            img_head,
            img_depth,
            controller.camera_intrinsic,
            controller.camera_distCoeffs
        )

        # =========================
        # 3. 输出检测结果
        # =========================
        if len(detected_objects) > 0:
            print(f"检测到 {len(detected_objects)} 个目标")

            for obj in detected_objects:
                print("相机坐标系:", obj)

                # 转换到 base 坐标系
                obj_base = controller.convert_camera_to_base(obj)

                print(
                    f"ID:{obj['class']} "
                    f"Base X:{obj_base[0]:.3f} "
                    f"Y:{obj_base[1]:.3f} "
                    f"Z:{obj_base[2]:.3f}"
                )
            print("-" * 50)

        # =========================
        # 4. 显示画面
        # =========================
        cv2.imshow("MMK2 ArUco Live", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        time.sleep(0.03)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()