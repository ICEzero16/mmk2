import cv2
import time
from mmk2_controller import MMK2Controller
from detector import create_detector


def main():

    controller = MMK2Controller()
    detector = create_detector("aruco", post_kwargs={"marker_size": 0.04})

    print("开始实时ArUco检测，按 q 退出")

    while True:
        # =========================
        # 1. 获取 RealSense 图像
        # =========================
        img_head, img_depth, _, _ = next(controller.mmk2.camera)

        # =========================
        # 2. ArUco检测
        # =========================
        frame, detected_objects = detector.detect_and_postprocess(
            img_head,
            camera_intrinsic=controller.camera_intrinsic,
            camera_dist_coeffs=controller.camera_distCoeffs,
        )

        # =========================
        # 3. 输出检测结果
        # =========================
        if len(detected_objects) > 0:
            print(f"检测到 {len(detected_objects)} 个目标")

            for obj in detected_objects:
                print(
                    f"ID:{obj['id']} "
                    f"Class:{obj['class']} "
                    f"bbox:{obj['bbox']} "
                    f"pose6d:{obj.get('pose_6d') is not None}"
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
