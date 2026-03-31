import subprocess
import json
import numpy as np


def get_tf_matrix_from_docker(
    container_name="priceless_mccarthy",
    script_path="/home/ubuntu/get_matrix.py",
    ros_setup="/opt/ros/jazzy/setup.bash",
    ros_domain_id=99,
    rmw_impl="rmw_cyclonedds_cpp",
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
        ros = 2

    def try_get_tf_matrix(self, source_frame, target_frame):
        matrix = get_tf_matrix_from_docker(source_frame=source_frame, target_frame=target_frame)
        return matrix

if __name__ == "__main__" :
    ros2_node = ROS2Node()
    print(ros2_node.try_get_tf_matrix(source_frame="head_camera_link", target_frame="base_link"))
    print(get_tf_matrix_from_docker(source_frame="head_camera_link", target_frame="base_link"))