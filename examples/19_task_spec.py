#!/usr/bin/env python3
"""Build a Panda IK loop from a JSON TaskSpec."""

from __future__ import annotations

import argparse

import numpy as np

from embodik import IK, load_robot
from embodik.task_spec import TaskSpec

PANDA_SPEC = {
    "schema_version": 1,
    "dt": 0.01,
    "backend": "cpu",
    "tasks": [
        {"type": "frame", "name": "ee", "frame": "panda_hand"},
        {"type": "posture", "weight": 0.1, "priority": 10},
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be greater than zero")
    return args


def main() -> None:
    args = parse_args()
    from robot_descriptions.panda_description import URDF_PATH

    robot = load_robot(URDF_PATH)
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    spec = TaskSpec.from_mapping(PANDA_SPEC)
    print(spec.to_json())
    ik = IK.from_spec(robot, spec)
    target = np.eye(4, dtype=float)
    pose = robot.get_frame_pose("panda_hand")
    target[:3, :3] = np.asarray(pose.rotation, dtype=float)
    target[:3, 3] = np.asarray(pose.translation, dtype=float)
    accepted = 0
    for _ in range(args.steps):
        result = ik.step(q, {"ee": target})
        q = result.q
        accepted += int(result.accepted)
    print(f"steps={args.steps} accepted={accepted}")


if __name__ == "__main__":
    main()
