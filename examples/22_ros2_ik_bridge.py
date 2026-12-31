#!/usr/bin/env python3
"""Optional ROS 2 IK bridge example. Kept outside the core package.

Subscribes to pose targets, runs ``IK.step``, and publishes joint previews
plus ``S0Status`` diagnostics. ``--dry-run`` exercises the same conversion
without ROS 2. The node never talks to hardware drivers directly.

By default the live node publishes ``sensor_msgs/JointState`` on
``embodik/joint_preview``. Publishing on a command topic requires an
explicit opt-in: ``--publish-commands``, ``--command-topic``, or the ROS
parameters ``publish_commands:=true`` / ``command_topic:=...``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass

import numpy as np

from embodik import IK, load_robot
from embodik.task_spec import TaskSpec

LOGGER = logging.getLogger("embodik.ros2_ik_bridge")

DEFAULT_PREVIEW_TOPIC = "embodik/joint_preview"
DEFAULT_COMMAND_TOPIC = "embodik/joint_command"
COMMAND_PUBLISH_WARNING = (
    "Command publishing is enabled on %s. A controller subscribed to this "
    "JointState topic can receive motion commands. Default output is the "
    "preview topic %s."
)

PANDA_SPEC = {
    "schema_version": 1,
    "dt": 0.01,
    "tasks": [
        {"type": "frame", "name": "ee", "frame": "panda_hand"},
        {"type": "posture", "weight": 0.1, "priority": 10},
    ],
}


@dataclass(frozen=True)
class JointPublishConfig:
    """Resolved JointState output for the ROS 2 bridge."""

    topic: str
    publish_commands: bool


def _clean_topic(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def resolve_joint_publish_config(
    *,
    publish_commands: bool = False,
    command_topic: str | None = None,
    preview_topic: str = DEFAULT_PREVIEW_TOPIC,
) -> JointPublishConfig:
    """Return the JointState topic. Command output requires explicit opt-in."""

    preview = _clean_topic(preview_topic) or DEFAULT_PREVIEW_TOPIC
    command = _clean_topic(command_topic)
    if command is not None:
        return JointPublishConfig(topic=command, publish_commands=True)
    if publish_commands:
        return JointPublishConfig(topic=DEFAULT_COMMAND_TOPIC, publish_commands=True)
    return JointPublishConfig(topic=preview, publish_commands=False)


def parse_args(
    argv: list[str] | None = None,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Run without ROS 2.")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--spec", default=None, help="Optional TaskSpec JSON path.")
    parser.add_argument(
        "--preview-topic",
        default=DEFAULT_PREVIEW_TOPIC,
        help=(
            "JointState preview topic used when command publishing is off "
            f"(default: {DEFAULT_PREVIEW_TOPIC})."
        ),
    )
    parser.add_argument(
        "--publish-commands",
        action="store_true",
        help=(
            "Opt in to publishing JointState on the command topic "
            f"{DEFAULT_COMMAND_TOPIC}. Logs a warning when enabled."
        ),
    )
    parser.add_argument(
        "--command-topic",
        default=None,
        help=("Opt in to publishing JointState on this command topic. " "Logs a warning when set."),
    )
    args, ros_args = parser.parse_known_args(argv)
    if args.steps < 1:
        parser.error("--steps must be greater than zero")
    return args, ros_args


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
    publish = resolve_joint_publish_config(
        publish_commands=bool(args.publish_commands),
        command_topic=args.command_topic,
        preview_topic=args.preview_topic,
    )
    print(
        json.dumps(
            {
                "mode": "dry-run",
                "steps": args.steps,
                "accepted": bool(last.accepted) if last is not None else False,
                "report": None if last is None else last.report().to_dict(),
                "hardware_commanded": False,
                "joint_topic": publish.topic,
                "publish_commands": publish.publish_commands,
            }
        )
    )


def _cli_publish_config(args: argparse.Namespace) -> JointPublishConfig:
    return resolve_joint_publish_config(
        publish_commands=bool(args.publish_commands),
        command_topic=args.command_topic,
        preview_topic=args.preview_topic,
    )


def run_ros(args: argparse.Namespace, ros_args: list[str]) -> None:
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
    cli_publish = _cli_publish_config(args)

    class IkBridge(Node):
        def __init__(self) -> None:
            super().__init__("embodik_ik_bridge")
            self.q = q
            self.declare_parameter("publish_commands", False)
            self.declare_parameter("command_topic", "")
            self.declare_parameter("preview_topic", DEFAULT_PREVIEW_TOPIC)
            self.publish = self._resolve_publish_config()
            self.create_subscription(PoseStamped, "embodik/target_pose", self._on_pose, 10)
            self.joint_pub = self.create_publisher(JointState, self.publish.topic, 10)
            self.diag_pub = self.create_publisher(String, "embodik/step_report", 10)
            if self.publish.publish_commands:
                warning = COMMAND_PUBLISH_WARNING % (
                    self.publish.topic,
                    DEFAULT_PREVIEW_TOPIC,
                )
                self.get_logger().warning(warning)
                LOGGER.warning(warning)
            else:
                self.get_logger().info(
                    "Publishing JointState previews on %s. Command topics stay "
                    "off until --publish-commands, --command-topic, or "
                    "publish_commands:=true.",
                    self.publish.topic,
                )

        def _resolve_publish_config(self) -> JointPublishConfig:
            if cli_publish.publish_commands:
                return cli_publish
            preview = _clean_topic(args.preview_topic) or DEFAULT_PREVIEW_TOPIC
            param_preview = _clean_topic(str(self.get_parameter("preview_topic").value or ""))
            if preview == DEFAULT_PREVIEW_TOPIC and param_preview is not None:
                preview = param_preview
            return resolve_joint_publish_config(
                publish_commands=bool(self.get_parameter("publish_commands").value),
                command_topic=_clean_topic(str(self.get_parameter("command_topic").value or "")),
                preview_topic=preview,
            )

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

    rclpy.init(args=[sys.argv[0], *ros_args] if ros_args else None)
    node = IkBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    args, ros_args = parse_args(argv)
    if args.dry_run:
        run_dry(args)
        return
    run_ros(args, ros_args)


if __name__ == "__main__":
    main()
