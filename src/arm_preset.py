from mmk2_types.types import MMK2Components, ImageTypes
from mmk2_types.grpc_msgs import (
    JointState,
    TrajectoryParams,
    MoveServoParams,
    GoalStatus,
    BaseControlParams,
    BuildMapParams,
    Pose3D,
    Twist3D,
    Pose,
    Position,
    Orientation,
)
from robot.mmk2_robot import MMK2RealRobot

POUR_LOW_JOINT_ACTION = {
    MMK2Components.LEFT_ARM: JointState(position=[0.0265, -1.521, 0.7059, 1.30, 1.5475, 0.2726]),
    MMK2Components.HEAD: JointState(position=[0.0, 0.18]),
    MMK2Components.LEFT_ARM_EEF: JointState(position=[0.0]),
    }

POUR_HIGH_JOINT_ACTION = {
    MMK2Components.LEFT_ARM: JointState(position=[0.0265, -1.521, 0.7059, 2.30, 1.5475, 0.2726]),
    MMK2Components.HEAD: JointState(position=[0.0, 0.18]),
    MMK2Components.LEFT_ARM_EEF: JointState(position=[0.0]),
    }

BACK_LEFT_JOINT_ACTION = {
    MMK2Components.LEFT_ARM: JointState(position=[0.0, 0.0, 0.324, 0.0, 0.724, 0.0]),
}

BACK_RIGHT_JOINT_ACTION = {
    MMK2Components.RIGHT_ARM: JointState(position=[0.0, 0.0,1.124, 0.0, -0.724, 0.0]),
}

if __name__ == "__main__":
    mmk2 = MMK2RealRobot(ip="192.168.11.200")
    # mmk2.control_trajectory_full(BACK_LEFT_JOINT_ACTION)
    mmk2.control_trajectory_full(BACK_RIGHT_JOINT_ACTION)
