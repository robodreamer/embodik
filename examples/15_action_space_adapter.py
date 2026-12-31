#!/usr/bin/env python3
"""Decode absolute and delta EE actions into ``IK.step`` targets.

Headless Panda loop: each tick converts a declared action vector with
``embodik.actions.decode_action`` and steps the existing convenience IK.
``--steps N`` is the deterministic smoke path.
"""

from __future__ import annotations

import argparse

import numpy as np

from embodik import IK, load_robot
from embodik.actions import ActionSpace, decode_action

PANDA_HAND = "panda_hand"
DT = 0.01


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20, help="Number of IK ticks.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be greater than zero")
    return args


def _panda_urdf() -> str:
    try:
        from robot_descriptions.panda_description import URDF_PATH
    except ImportError as exc:
        raise SystemExit(
            "Loading the Panda URDF requires robot_descriptions. "
            "Install it with `pip install robot_descriptions` or `pip install embodik[examples]`."
        ) from exc
    return str(URDF_PATH)


def main() -> None:
    args = parse_args()
    robot = load_robot(_panda_urdf())
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    ik = IK(robot, dt=DT).frame("ee", PANDA_HAND).posture()
    space = ActionSpace(
        mode="delta_ee",
        rotation="rotvec",
        frames={"ee": PANDA_HAND},
        task="ee",
        scale=1.0,
    )
    print("action space:", space.to_dict())
    for step in range(args.steps):
        robot.update_configuration(q)
        current = robot.get_frame_pose(PANDA_HAND)
        # Small EE-frame +x translation, zero rotation.
        action = np.array([0.002, 0.0, 0.0, 0.0, 0.0, 0.0])
        targets = decode_action(space, action, current={"ee": current})
        result = ik.step(q, targets)
        q = result.q
        if step == 0 or step + 1 == args.steps:
            print(
                f"step={step + 1} accepted={result.accepted} "
                f"status={getattr(result.status, 'name', result.status)}"
            )


if __name__ == "__main__":
    main()
