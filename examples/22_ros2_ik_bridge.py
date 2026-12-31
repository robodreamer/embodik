#!/usr/bin/env python3
"""Optional ROS 2 IK bridge example. Kept outside the core package.

Subscribes to pose targets, runs ``IK.step``, and would publish joint commands
plus ``S0Status`` diagnostics. ``--dry-run`` exercises the same conversion
without ROS 2. The node never talks to hardware drivers directly.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from embodik import IK, load_robot
from embodik.task_spec import TaskSpec

PANDA_SPEC = {
    "schema_version": 1,
    "dt": 0.01,
    "tasks": [
        {"type": "frame", "name": "ee", "frame": "panda_hand"},
        {"type": "posture", "weight": 0.1, "priority": 10},
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Run without ROS 2.")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--spec", default=None, help="Optional TaskSpec JSON path.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be greater than zero")
    return args


def _panda():
    from robot_descriptions.panda_description import URDF_PATH

    robot = load_robot(URDF_PATH)
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    return robot, q


def run_dry(args: argparse.Namespace) -> None:
    robot, q = _panda()
    spec = TaskSpec.from_mapping(args.spec or PANDA_SPEC)
    ik = IK.from_spec(robot, spec)
    pose = robot.get_frame_pose("panda_hand")
    target = np.eye(4, dtype=float)
    target[:3, :3] = np.asarray(pose.rotation, dtype=float)
    target[:3, 3] = np.asarray(pose.translation, dtype=float)
    last = None
    for _ in range(args.steps):
        last = ik.step(q, {"ee": target})
        q = last.q
    print(
        json.dumps(
            {
                "mode": "dry-run",
                "steps": args.steps,
                "accepted": bool(last.accepted) if last is not None else False,
                "report": None if last is None else last.report().to_dict(),
                "hardware_commanded": False,
            }
        )
    )


def run_ros(args: argparse.Namespace) -> None:
    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
    except ImportError as exc:
        raise SystemExit(
            "ROS 2 bridge requires rclpy, geometry_msgs, sensor_msgs, and std_msgs. "
            "Re-run with --dry-run if ROS 2 is not installed."
        ) from exc

    robot, q = _panda()
    spec = TaskSpec.from_mapping(args.spec or PANDA_SPEC)
    ik = IK.from_spec(robot, spec)

    class IkBridge(Node):
        def __init__(self) -> None:
            super().__init__("embodik_ik_bridge")
            self.q = q
            self.create_subscription(PoseStamped, "embodik/target_pose", self._on_pose, 10)
            self.joint_pub = self.create_publisher(JointState, "embodik/joint_command", 10)
            self.diag_pub = self.create_publisher(String, "embodik/step_report", 10)

        def _on_pose(self, msg: PoseStamped) -> None:
            target = np.eye(4, dtype=float)
            target[0, 3] = float(msg.pose.position.x)
            target[1, 3] = float(msg.pose.position.y)
            target[2, 3] = float(msg.pose.position.z)
            # ROS poses are xyzw; convert to a rotation matrix through embodik.pose.
            from embodik.utils import q2r

            quat_xyzw = np.array(
                [
                    msg.pose.orientation.x,
                    msg.pose.orientation.y,
                    msg.pose.orientation.z,
                    msg.pose.orientation.w,
                ],
                dtype=float,
            )
            target[:3, :3] = q2r(quat_xyzw, order="xyzw")
            result = ik.step(self.q, {"ee": target})
            self.q = result.q
            joints = JointState()
            joints.name = [str(name) for name in robot.get_joint_names()]
            joints.position = [float(v) for v in self.q]
            self.joint_pub.publish(joints)
            report = String()
            report.data = json.dumps(result.report().to_dict())
            self.diag_pub.publish(report)

    rclpy.init()
    node = IkBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_dry(args)
        return
    run_ros(args)


if __name__ == "__main__":
    main()
