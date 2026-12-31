#!/usr/bin/env python3
"""Call dry-run EmbodiK agent tools and print JSON results."""

from __future__ import annotations

import json

import numpy as np

from embodik import load_robot
from embodik.tools import check_feasibility, describe_robot

PANDA_SPEC = {
    "schema_version": 1,
    "dt": 0.01,
    "tasks": [
        {"type": "frame", "name": "ee", "frame": "panda_hand"},
        {"type": "posture", "weight": 0.1, "priority": 10},
    ],
}


def main() -> None:
    from robot_descriptions.panda_description import URDF_PATH

    robot = load_robot(URDF_PATH)
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    pose = robot.get_frame_pose("panda_hand")
    target = np.eye(4, dtype=float)
    target[:3, :3] = np.asarray(pose.rotation, dtype=float)
    target[:3, 3] = np.asarray(pose.translation, dtype=float)
    payload = {
        "robot": URDF_PATH,
        "spec": PANDA_SPEC,
        "q": q.tolist(),
        "targets": {"ee": target.tolist()},
        "max_steps": 30,
    }
    print(
        json.dumps(
            {
                "describe": describe_robot({"robot": URDF_PATH}),
                "feasibility": check_feasibility(payload),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
