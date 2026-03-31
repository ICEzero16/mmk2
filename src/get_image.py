import cv2, os
import argparse
import datetime

from mmk2_robot import MMK2RealRobot


def show_image(ip_address, calib_dir):
    if not os.path.exists(calib_dir):
        os.makedirs(calib_dir)

    mmk2 = MMK2RealRobot(ip=ip_address)
    mmk2.set_robot_head_pose(0, -1.08)

    for img_head, img_depth, _, _ in mmk2.camera:
        cv2.imshow("Head Camera", img_head)
        key = cv2.waitKey(1) & 0xFF

        # 按's'保存截图
        if key == ord("s"):
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"{calib_dir}/{timestamp}.jpg"
            cv2.imwrite(filename, img_head)
            print(f"已保存截图：{filename}")

        # 按q或ESC退出
        if key == ord("q") or key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Run server with specified parameters. \ne.g. python3 get_image.py --ip "192.168.11.200" --dir "./calib2"'
    )
    parser.add_argument("--ip", type=str, help="mmk2 ip  address")
    parser.add_argument("--dir", type=str, default="./calib2", help="image store dir")
    args = parser.parse_args()

    show_image("192.168.11.200", args.dir)
