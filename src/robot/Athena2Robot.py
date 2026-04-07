import requests
import math
import time
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger("urllib3").setLevel(logging.WARNING)

class Athena2Robot:
    """
    基于 HTTP 通信获取底盘信息、控制底盘
    参考 <https://docs.slamtec.com>
    """

    def __init__(self, ip="192.168.11.1", port=1448):
        self.base_url = f"http://{ip}:{port}"

    def wait_for_action(self, action_id: str):
        """
        阻塞地循环等待指定的动作完成
        action_id: 动作的唯一标识符
        参考 <https://docs.slamtec.com/#/motion/getActionResult>
        """
        last_print_time = time.time()
        while True:
            
            response = requests.get(f"{self.base_url}/api/core/motion/v1/actions/{action_id}", timeout=1.0)
            if response.status_code == 200:
                data = response.json()
                if data["state"]["status"] == 4:  # state.status 为 4 表示 action 已结束
                    # 通过 result 判断成功与否，猜测 result 为 0 时表示成功
                    print(f"Action {action_id} Stoped, result value is {data['state']['result']}")
                    break

            # 每1秒打印一次
        if time.time() - last_print_time >= 1.0:
            print("底盘运行中")
            last_print_time = time.time()
            
            time.sleep(0.1)

    def get_pose(self):
        """
        获取底盘当前 2D 位姿 [x, y, yaw]
        参考 <https://docs.slamtec.com/#/slam/getOdoPose>
        """
        try:
            response = requests.get(f"{self.base_url}/api/core/slam/v1/localization/pose", timeout=1.0)
            if response.status_code == 200:
                data = response.json()
                pose = [data["x"], data["y"], data["yaw"]]
                print(pose)
                return pose
            else:
                print(f"Error: Received status code {response.status_code}")
                return None
        except requests.exceptions.RequestException as e:
            print(f"Connection error: {e}")
            return None

    def move_to(self, x: float, y: float, yaw: float):
        """
        有避障地导航到 2D 位姿 [x, y, yaw]
        参考 <https://docs.slamtec.com/#/motion/createAction>
        """
        try:
            url = f"{self.base_url}/api/core/motion/v1/actions"
            headers = {"accept": "application/json", "Content-Type": "application/json"}
            payload = {
                "action_name": "slamtec.agent.actions.MoveToAction",
                "options": {
                    "target": {
                        "x": x,
                        "y": y,
                    },
                    "move_options": {
                        # "mode": 0,
                        "flags": [
                            "precise",  # 导航时的精度要求高
                            "with_yaw",  # 导航到特定地 yaw
                            "find_path_ignoring_dynamic_obstacles",  # 忽略动态障碍物
                        ],
                        "yaw": yaw,
                        # "acceptable_precision": 0,
                        # "fail_retry_count": 0,
                        # "speed_ratio": 0
                    },
                },
            }
            response = requests.post(url, headers=headers, json=payload, timeout=1.0)
            if response.status_code == 200:
                data = response.json()
                print(data)
                self.wait_for_action(data["action_id"])
            else:
                print(f"Error: Received status code {response.status_code}")
                return None
        except requests.exceptions.RequestException as e:
            print(f"Connection error: {e}")
            return None

    def move_to_rel_pose(self, dx: float, dy: float, dyaw: float = 0):
        """
        基于当前坐标的相对移动
        dx: x轴方向位移量（米）
        dy: y轴方向位移量（米）
        dyaw: 偏航角变化量（弧度，可选，默认为0）
        """
        current_pose = self.get_pose()
        if current_pose is None:
            print("Error: Failed to get current pose")
            return

        current_x, current_y, current_yaw = current_pose
        target_x = current_x + dx
        target_y = current_y + dy
        target_yaw = (current_yaw + dyaw) % (2 * math.pi)  # 保持角度在0-2π范围内

        self.move_to(target_x, target_y, target_yaw)

    def reset_pose(self):
        """
        将当前底盘的 2D 位姿设成原点零朝向
        参考 <https://docs.slamtec.com/#/slam/setPose>
        """
        try:
            url = f"{self.base_url}/api/core/slam/v1/localization/pose"
            headers = {"accept": "application/json", "Content-Type": "application/json"}
            payload = {"x": 0, "y": 0, "z": 0, "yaw": 0, "pitch": 0, "roll": 0}
            response = requests.put(url, headers=headers, json=payload, timeout=1.0)
            if response.status_code == 200:
                data = response.json()
                print(data)
            else:
                print(f"Error: Received status code {response.status_code}")
                return None
        except requests.exceptions.RequestException as e:
            print(f"Connection error: {e}")
            return None

    def move_by(self, direction_str: str, duration: int = 500):
        """
        使用 HTTP 向底盘发送 MoveBy 指令
        参考 <https://docs.slamtec.com/> 中对于 MoveByActionOptions 的介绍
        direction_str: ["forward", "backward", "left", "right"]
        duration: 执行时长，单位是毫秒，默认值是 500
        """
        direction_id_mapping_dict = {
            "forward": 0,
            "backward": 1,
            "right": 2,
            "left": 3,
        }
        assert direction_str in direction_id_mapping_dict, f"{direction_str} 不在映射字典中"
        try:
            url = f"{self.base_url}/api/core/motion/v1/actions"
            headers = {"accept": "application/json", "Content-Type": "application/json"}
            payload = {
                "action_name": "slamtec.agent.actions.MoveByAction",
                "options": {"direction": direction_id_mapping_dict[direction_str], "duration": duration},
            }
            response = requests.post(url, headers=headers, json=payload, timeout=1.0)
            if response.status_code == 200:
                data = response.json()
                return data
            else:
                print(f"Error: Received status code {response.status_code}")
                return None
        except requests.exceptions.RequestException as e:
            print(f"Connection error: {e}")
            return None


if __name__ == "__main__":
    athena2 = Athena2Robot(ip="192.168.11.1")
    # athena2.reset_pose()    
    athena2.get_pose()
    # athena2.move_to(1.2119938117168298, 0.4697417770343299, -0.04396574483598892)
    # athena2.move_to(0.659216330943435, 3.345175121951315, 3.101628228026731)