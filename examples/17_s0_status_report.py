#!/usr/bin/env python3
"""Print structured S0Status reports from a short Panda IK loop."""

from __future__ import annotations

import argparse
import json

import numpy as np

from embodik import IK, load_robot
from embodik.status import S0EventQueue

PANDA_HAND = "panda_hand"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=12)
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
    ik = IK(robot, dt=0.01).frame("ee", PANDA_HAND).posture()
    home = np.eye(4, dtype=float)
    pose = robot.get_frame_pose(PANDA_HAND)
    home[:3, :3] = np.asarray(pose.rotation, dtype=float)
    home[:3, 3] = np.asarray(pose.translation, dtype=float)
    queue = S0EventQueue()
    last = None
    for step in range(args.steps):
        target = home.copy()
        target[0, 3] += 0.01 * np.sin(0.2 * step)
        result = ik.step(q, {"ee": target})
        q = result.q
        last = result.report()
        queue.observe(last, 0.01 * step)
        robot.update_configuration(q)
    events = [event.to_dict() for event in queue.drain()]
    print(json.dumps({"report": last.to_dict(), "events": events}, indent=2))


if __name__ == "__main__":
    main()
