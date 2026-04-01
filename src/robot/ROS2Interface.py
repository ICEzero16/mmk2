import subprocess
import json
import os
import numpy as np
import requests


def get_tf_matrix_from_http(
    tf_url=None,
    source_frame="head_camera_link",
    target_frame="base_link",
    timeout_s=1.0,
):
    """
    Query TF via HTTP service and return ^target T_source.

    Expected API:
      GET {tf_url}?target=<target_frame>&source=<source_frame>
    """
    if tf_url is None:
        tf_url = os.environ.get("MMK2_TF_URL", "http://127.0.0.1:8765/tf")

    resp = requests.get(
        tf_url,
        params={"target": target_frame, "source": source_frame},
        timeout=timeout_s,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("ok", False):
        raise RuntimeError(data.get("error", "unknown tf error"))

    if "matrix_4x4" not in data:
        raise RuntimeError("TF HTTP response missing matrix_4x4")

    T = np.array(data["matrix_4x4"], dtype=np.float64)
    if T.shape != (4, 4):
        raise RuntimeError(f"TF matrix shape invalid: {T.shape}, expected (4, 4)")
    return T


def get_tf_matrix_from_docker(
    container_name=None,
    script_path=None,
    ros_setup=None,
    ros_domain_id=None,
    rmw_impl=None,
    source_frame="head_camera_link",
    target_frame="base_link"
):
    """
    Execute a ROS2 TF query script inside a running Docker container
    and return the 4x4 transform matrix as a numpy array.

    Returns
    -------
    T : np.ndarray
        Shape (4, 4)
    """

    if container_name is None:
        container_name = os.environ.get("MMK2_TF_DOCKER_CONTAINER", "ros_jazzy")
    if script_path is None:
        script_path = os.environ.get("MMK2_TF_SCRIPT_PATH", "/home/ubuntu/get_matrix.py")
    if ros_setup is None:
        ros_setup = os.environ.get("MMK2_ROS_SETUP", "/opt/ros/jazzy/setup.bash")
    if ros_domain_id is None:
        ros_domain_id = int(os.environ.get("ROS_DOMAIN_ID", "99"))
    if rmw_impl is None:
        rmw_impl = os.environ.get("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")

    cmd = [
        "docker", "exec", container_name,
        "bash", "-c",
        (
            f"source {ros_setup} && "
            f"export ROS_DOMAIN_ID={ros_domain_id} && "
            f"export RMW_IMPLEMENTATION={rmw_impl} && "
            f"python3 {script_path} --source {source_frame} --target {target_frame}"
        )
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True
    )

    stdout = result.stdout

    # ===== 提取 JSON 矩阵 =====
    json_line = None
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("[[") and line.endswith("]]"):
            json_line = line
            break

    if json_line is None:
        raise RuntimeError(
            f"TF matrix JSON not found in container output:\n{stdout}"
        )

    T = np.array(json.loads(json_line))
    return T

class ROS2Node():
    def __init__(self):
        # 默认：直接访问 docker 内 TF HTTP 服务
        # 可用环境变量覆盖，比如:
        #   export MMK2_TF_URL=http://192.168.11.200:8765/tf
        self.tf_url = os.environ.get("MMK2_TF_URL", "http://127.0.0.1:8765/tf")
        self.http_timeout_s = float(os.environ.get("MMK2_TF_HTTP_TIMEOUT", "1.0"))
        # 若确实需要回退 docker exec，可显式开启:
        #   export MMK2_TF_ALLOW_DOCKER_FALLBACK=1
        allow_fallback_env = os.environ.get("MMK2_TF_ALLOW_DOCKER_FALLBACK", "0").strip().lower()
        self.allow_docker_fallback = allow_fallback_env in ("1", "true", "yes")

    def try_get_tf_matrix(self, source_frame, target_frame):
        try:
            return get_tf_matrix_from_http(
                tf_url=self.tf_url,
                source_frame=source_frame,
                target_frame=target_frame,
                timeout_s=self.http_timeout_s,
            )
        except Exception as e:
            if not self.allow_docker_fallback:
                raise RuntimeError(f"http: {e}")

        try:
            return get_tf_matrix_from_docker(
                source_frame=source_frame,
                target_frame=target_frame,
            )
        except Exception as e:
            raise RuntimeError(f"http+docker fallback failed: {e}")

if __name__ == "__main__" :
    ros2_node = ROS2Node()
    print("MMK2_TF_URL =", ros2_node.tf_url)
    print(ros2_node.try_get_tf_matrix(source_frame="head_camera_link", target_frame="base_link"))
