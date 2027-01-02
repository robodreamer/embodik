#!/usr/bin/env python3
"""Concise Panda Viser transform-gizmo IK quickstart on embodik.easy.

Drag the transform gizmo; each loop packs the control with ``pose()`` and
steps ``IK``. ``--bimanual`` runs two independent Panda arms. ``--headless``
runs a short CPU smoke path without Viser.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np
from example_helpers.ik_common import DEFAULT_VISER_PORT
from example_helpers.visualization_helpers import make_visual_config_mapper

import embodik
from embodik import IK, load_robot, pose, r2q

PANDA_HAND = "panda_hand"
DT = 0.01
POS_GAIN = 10.0
ROT_GAIN = 10.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bimanual", action="store_true", help="Track two Panda arms.")
    parser.add_argument("--headless", action="store_true", help="Run without Viser.")
    parser.add_argument("--steps", type=int, default=0, help="Stop after N steps (0 = until Ctrl+C).")
    parser.add_argument("--port", type=int, default=DEFAULT_VISER_PORT)
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    if args.headless and args.steps < 1:
        parser.error("--headless requires --steps greater than zero")
    return args


def _make_ik(robot: Any) -> IK:
    return (
        IK(robot, dt=DT)
        .frame("ee", PANDA_HAND, position_gain=POS_GAIN, orientation_gain=ROT_GAIN)
        .posture()
    )


def _offset_target(robot: Any, delta: np.ndarray) -> np.ndarray:
    target = pose(robot.get_frame_pose(PANDA_HAND))
    target[:3, 3] = target[:3, 3] + delta
    return target


def run_headless(args: argparse.Namespace) -> int:
    robot = load_robot("panda")
    q = robot.home_configuration()
    robot.update_configuration(q)
    ik = _make_ik(robot)
    target = _offset_target(robot, np.array([0.04, 0.0, 0.02]))
    arms = [("panda", robot, q, ik, target)]
    if args.bimanual:
        arms = [("left", robot, q, ik, target)]
        right = load_robot("panda")
        q_right = right.home_configuration()
        right.update_configuration(q_right)
        arms.append(
            ("right", right, q_right, _make_ik(right), _offset_target(right, [0.04, 0.0, 0.02]))
        )

    for _ in range(args.steps):
        next_arms = []
        for name, model, q_i, ik_i, target_i in arms:
            result = ik_i.step(q_i, {"ee": target_i})
            next_arms.append((name, model, result.q, ik_i, target_i))
        arms = next_arms

    for name, model, q_i, _ik, target_i in arms:
        model.update_configuration(q_i)
        err = float(np.linalg.norm(model.get_frame_pose(PANDA_HAND).translation - target_i[:3, 3]))
        print(f"{name}: ee error {err * 1e3:.2f} mm after {args.steps} steps")
    return 0


def _require_viser() -> tuple[Any, Any, Any]:
    try:
        import viser
        from robot_descriptions.loaders.yourdfpy import load_robot_description
        from viser.extras import ViserUrdf
    except ImportError as exc:
        raise SystemExit(
            "This example requires Viser and yourdfpy. Install them with "
            "`pip install embodik[examples]` or use `--headless --steps N`."
        ) from exc
    return viser, load_robot_description, ViserUrdf


def run_interactive(args: argparse.Namespace) -> int:
    viser, load_robot_description, ViserUrdf = _require_viser()
    server = viser.ViserServer(port=args.port)
    server.scene.add_grid("/ground", width=2.0, height=2.0)
    urdf = load_robot_description("panda_description")

    layouts = [("panda", (0.0, 0.0, 0.0))]
    if args.bimanual:
        layouts = [("left", (0.0, 0.35, 0.0)), ("right", (0.0, -0.35, 0.0))]

    arms: list[tuple[Any, np.ndarray, IK, Any, Any, np.ndarray]] = []
    for name, offset in layouts:
        robot = load_robot("panda")
        q = robot.home_configuration()
        robot.update_configuration(q)
        server.scene.add_frame(f"/{name}", position=offset, show_axes=False)
        visual = ViserUrdf(server, urdf, root_node_name=f"/{name}/robot")
        # EmbodiK's panda q includes finger joints; ViserUrdf expects actuated
        # joints only (typically 8). Map by joint name before update_cfg.
        map_q = make_visual_config_mapper(robot, visual)
        visual.update_cfg(map_q(q))
        ee = robot.get_frame_pose(PANDA_HAND)
        gizmo = server.scene.add_transform_controls(
            f"/{name}/target",
            scale=0.2,
            position=tuple(np.asarray(ee.translation, dtype=float) + np.asarray(offset)),
            wxyz=tuple(r2q(ee.rotation)),
        )
        arms.append(
            (robot, q, _make_ik(robot), visual, map_q, gizmo, np.asarray(offset, dtype=float))
        )

    print(f"Viser listening on http://localhost:{args.port}")
    step = 0
    try:
        while args.steps == 0 or step < args.steps:
            next_arms = []
            for robot, q, ik, visual, map_q, gizmo, offset in arms:
                target = pose(gizmo)
                target[:3, 3] = target[:3, 3] - offset
                result = ik.step(q, {"ee": target})
                visual.update_cfg(map_q(result.q))
                next_arms.append((robot, result.q, ik, visual, map_q, gizmo, offset))
            arms = next_arms
            step += 1
            time.sleep(DT)
    except KeyboardInterrupt:
        pass
    return 0


def main() -> int:
    args = parse_args()
    if args.headless:
        return run_headless(args)
    return run_interactive(args)


if __name__ == "__main__":
    sys.exit(main())
