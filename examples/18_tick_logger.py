#!/usr/bin/env python3
"""Log a short Panda IK loop to versioned JSONL ticks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodik import IK, load_robot
from embodik.tick_log import TickLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("/tmp/embodik_ticks.jsonl"))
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
    ik = IK(robot, dt=0.01).frame("ee", "panda_hand").posture()
    home = np.eye(4, dtype=float)
    pose = robot.get_frame_pose("panda_hand")
    home[:3, :3] = np.asarray(pose.rotation, dtype=float)
    home[:3, 3] = np.asarray(pose.translation, dtype=float)
    if args.out.exists():
        args.out.unlink()
    with TickLogger(args.out, source="example:tick_logger", episode_id="demo") as log:
        for step in range(args.steps):
            target = home.copy()
            target[1, 3] += 0.005 * step
            q_before = q.copy()
            result = ik.step(q, {"ee": target})
            log.record(0.01 * step, {"ee": target}, {"ee": target}, q_before, result)
            q = result.q
            robot.update_configuration(q)
    print(f"wrote {args.steps} ticks to {args.out}")


if __name__ == "__main__":
    main()
