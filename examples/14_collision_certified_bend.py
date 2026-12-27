#!/usr/bin/env python3
"""Collision-aware IK with opt-in certified bend on a stalled board scene.

SCALE holds the tool above the board. CERTIFIED_BEND certifies a bounded
detour, or rejects candidates and stays on the SCALE trajectory. Headless CPU.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

import embodik
from embodik import IK, load_robot, pose

START_Q = np.array([0.7, 0.15], dtype=float)
GOAL = np.array([0.7, 0.0, -0.15], dtype=float)
MIN_DISTANCE = 0.01
DT = 0.02
BOARD_URDF = """<?xml version="1.0"?>
<robot name="board_stage">
  <link name="base"/>
  <link name="board">
    <collision><geometry><box size="0.55 0.4 0.02"/></geometry></collision>
  </link>
  <joint name="board_mount" type="fixed">
    <parent link="base"/>
    <child link="board"/>
    <origin xyz="0.725 0 0"/>
  </joint>
  <link name="x_stage"/>
  <link name="tool">
    <collision><geometry><sphere radius="0.03"/></geometry></collision>
  </link>
  <joint name="slide_x" type="prismatic">
    <parent link="base"/>
    <child link="x_stage"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="1.5" effort="10" velocity="2"/>
  </joint>
  <joint name="slide_z" type="prismatic">
    <parent link="x_stage"/>
    <child link="tool"/>
    <axis xyz="0 0 1"/>
    <limit lower="-0.5" upper="0.5" effort="10" velocity="2"/>
  </joint>
</robot>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--reject-budget",
        action="store_true",
        help="Use a tiny bend epsilon so certificates are rejected.",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    return args


def _write_urdf() -> Path:
    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".urdf", delete=False)
    handle.write(BOARD_URDF)
    handle.close()
    return Path(handle.name)


def _goal_pose() -> np.ndarray:
    target = np.eye(4, dtype=float)
    target[:3, 3] = GOAL
    return target


def _tool_error(robot: object, q: np.ndarray) -> float:
    robot.update_configuration(q)
    return float(np.linalg.norm(robot.get_frame_pose("tool").translation - GOAL))


def _make_ik(robot: object, *, bend: bool, epsilon: float) -> IK:
    ik = (
        IK(robot, dt=DT)
        .frame(
            "tool",
            "tool",
            task_type=embodik.TaskType.FRAME_POSITION,
            position_gain=10.0,
            orientation_gain=0.0,
        )
        .avoid_collisions(min_distance=MIN_DISTANCE)
    )
    ik.solver.enable_position_limits(True)
    ik.solver.enable_velocity_limits(True)
    if bend:
        ik.certified_bend(epsilon=epsilon, duration=3.0, total_budget=1.0, horizon=3.0, task="tool")
    return ik


def _rollout(ik: IK, steps: int) -> tuple[np.ndarray, list[object]]:
    q = START_Q.copy()
    trace = [q.copy()]
    results = []
    target = pose(_goal_pose())
    for _ in range(steps):
        result = ik.step(q, {"tool": target})
        q = result.q
        trace.append(q.copy())
        results.append(result.raw)
    return np.asarray(trace), results


def main() -> int:
    args = parse_args()
    urdf_path = _write_urdf()
    try:
        robot = load_robot(urdf_path)
        scale_trace, _ = _rollout(_make_ik(robot, bend=False, epsilon=0.2), args.steps)
        scale_error = _tool_error(robot, scale_trace[-1])
        print(f"SCALE: stalled={scale_error > 0.15} final_error_m={scale_error:.4f}")

        epsilon = 0.02 if args.reject_budget else 0.2
        bend_robot = load_robot(urdf_path)
        bend_trace, bend_results = _rollout(
            _make_ik(bend_robot, bend=True, epsilon=epsilon), args.steps
        )
        accepted = [i for i, result in enumerate(bend_results) if result.certified_bend_certificate_ok]
        evaluated = any(result.certified_bend_candidates_evaluated > 0 for result in bend_results)
        bend_error = _tool_error(bend_robot, bend_trace[-1])
        if accepted:
            print(
                f"CERTIFIED_BEND: accepted at step {accepted[0]} "
                f"final_error_m={bend_error:.4f} epsilon={epsilon}"
            )
        else:
            reason = "rejected" if evaluated else "no search"
            print(
                f"CERTIFIED_BEND: {reason} final_error_m={bend_error:.4f} "
                f"epsilon={epsilon} (trajectory stays on SCALE)"
            )
        return 0
    finally:
        urdf_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
