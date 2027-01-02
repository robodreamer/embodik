#!/usr/bin/env python3
"""MuJoCo teleop-style IK loop using embodik.easy.

A streaming Cartesian target is tracked with ``load_robot``, ``IK``, and
``pose``. Joint positions are written into MuJoCo and visualized when a
display is available. ``--headless --steps N`` is the deterministic smoke path.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np
from example_helpers.mujoco_urdf import materialize_mujoco_urdf

import embodik
from embodik import IK, load_robot, pose

PANDA_HAND = "panda_hand"
DT = 0.01
MISSING_MUJOCO = (
    "This example requires the optional 'mujoco' package. "
    "Install it with `pip install mujoco` or `pixi run -e mjviser python "
    "examples/12_mujoco_teleop_loop.py --headless --steps 20`."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Skip the MuJoCo viewer.")
    parser.add_argument("--steps", type=int, default=0, help="Stop after N steps (0 = until close).")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    if args.headless and args.steps < 1:
        parser.error("--headless requires --steps greater than zero")
    return args


def _require_mujoco() -> Any:
    try:
        import mujoco
    except ImportError as exc:
        raise SystemExit(MISSING_MUJOCO) from exc
    return mujoco


def _panda_urdf() -> str:
    try:
        from robot_descriptions.panda_description import URDF_PATH
    except ImportError as exc:
        raise SystemExit(
            "Loading the Panda URDF requires robot_descriptions. "
            "Install it with `pip install robot_descriptions` or `pip install embodik[examples]`."
        ) from exc
    return str(URDF_PATH)


def _joint_maps(mujoco: Any, model: Any, robot: Any) -> list[tuple[int, int]]:
    mapping: list[tuple[int, int]] = []
    for name in robot.get_joint_names():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
        if joint_id < 0:
            continue
        mapping.append((int(robot.get_joint_config_index(name)), int(model.jnt_qposadr[joint_id])))
    if not mapping:
        raise SystemExit("MuJoCo model has no joints matching the EmbodiK Panda model.")
    return mapping


def _apply_q(data: Any, q: np.ndarray, mapping: list[tuple[int, int]]) -> None:
    for q_index, qpos_index in mapping:
        data.qpos[qpos_index] = float(q[q_index])


def _stream_target(home: np.ndarray, step: int) -> np.ndarray:
    target = home.copy()
    phase = 0.15 * step * DT
    target[0, 3] += 0.03 * np.sin(phase)
    target[1, 3] += 0.03 * np.cos(phase)
    target[2, 3] += 0.015 * np.sin(2.0 * phase)
    return target


def run_loop(args: argparse.Namespace, mujoco: Any) -> int:
    urdf_path = _panda_urdf()
    mujoco_urdf = str(materialize_mujoco_urdf(urdf_path))
    robot = load_robot(urdf_path)
    q = robot.home_configuration()
    robot.update_configuration(q)
    ik = (
        IK(robot, dt=DT)
        .frame("ee", PANDA_HAND, position_gain=10.0, orientation_gain=10.0)
        .posture()
    )
    home_target = pose(robot.get_frame_pose(PANDA_HAND))

    model = mujoco.MjModel.from_xml_path(mujoco_urdf)
    data = mujoco.MjData(model)
    mapping = _joint_maps(mujoco, model, robot)
    _apply_q(data, q, mapping)
    mujoco.mj_forward(model, data)

    viewer = None
    if not args.headless:
        try:
            import mujoco.viewer
        except ImportError as exc:
            raise SystemExit(
                "MuJoCo viewer support is unavailable. Re-run with `--headless --steps N`."
            ) from exc
        viewer = mujoco.viewer.launch_passive(model, data)

    step = 0
    last_error = 0.0
    accepted_last = False
    try:
        while args.steps == 0 or step < args.steps:
            if viewer is not None and not viewer.is_running():
                break
            target = _stream_target(home_target, step)
            result = ik.step(q, {"ee": target})
            accepted_last = bool(result.accepted)
            q = result.q
            _apply_q(data, q, mapping)
            mujoco.mj_forward(model, data)
            robot.update_configuration(q)
            last_error = float(
                np.linalg.norm(robot.get_frame_pose(PANDA_HAND).translation - target[:3, 3])
            )
            if viewer is not None:
                viewer.sync()
                time.sleep(DT)
            step += 1
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()

    print(f"steps={step} ee_error_mm={last_error * 1e3:.2f} accepted_last={accepted_last}")
    return 0


def main() -> int:
    args = parse_args()
    mujoco = _require_mujoco()
    return run_loop(args, mujoco)


if __name__ == "__main__":
    sys.exit(main())
