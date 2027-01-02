#!/usr/bin/env python3
"""Replay synthetic SetpointChunk sequences through the IK control loop.

Chunks arrive at 20 Hz. The consumer interpolates at the 100 Hz control rate
and never extrapolates after ``t_valid``. ``--steps N`` is the headless smoke
path. Pass ``--mujoco`` to write the accepted ``q`` into example 12's MuJoCo
playback when the optional ``mujoco`` package is installed.
"""

from __future__ import annotations

import argparse

import numpy as np
from example_helpers.mujoco_urdf import materialize_mujoco_urdf

from embodik import IK, load_robot
from embodik.stream import SetpointChunk, TargetStream

PANDA_HAND = "panda_hand"
CONTROL_DT = 0.01
CHUNK_DT = 0.05  # 20 Hz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40, help="Control ticks to run.")
    parser.add_argument(
        "--mujoco",
        action="store_true",
        help="Also play the accepted configuration in MuJoCo (optional dependency).",
    )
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


def _chunk_poses(home: np.ndarray, seq: int, horizon: int = 4) -> np.ndarray:
    poses = []
    for index in range(horizon):
        pose = home.copy()
        phase = 0.4 * (seq + index / horizon)
        pose[0, 3] += 0.02 * np.sin(phase)
        pose[1, 3] += 0.02 * np.cos(phase)
        poses.append(pose)
    return np.stack(poses, axis=0)


def _maybe_mujoco(enabled: bool, urdf_path: str):
    if not enabled:
        return None
    try:
        import mujoco
    except ImportError as exc:
        raise SystemExit(
            "MuJoCo playback requires the optional 'mujoco' package. "
            "Install it with `pip install mujoco` or omit `--mujoco`."
        ) from exc
    model = mujoco.MjModel.from_xml_path(str(materialize_mujoco_urdf(urdf_path)))
    data = mujoco.MjData(model)
    return mujoco, model, data


def main() -> None:
    args = parse_args()
    urdf_path = _panda_urdf()
    robot = load_robot(urdf_path)
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    ik = IK(robot, dt=CONTROL_DT).frame("ee", PANDA_HAND).posture()
    home = np.eye(4, dtype=float)
    home[:3, :3] = np.asarray(robot.get_frame_pose(PANDA_HAND).rotation, dtype=float)
    home[:3, 3] = np.asarray(robot.get_frame_pose(PANDA_HAND).translation, dtype=float)

    stream = TargetStream(
        ["ee"],
        interp="se3",
        filter="slew",
        max_speed=0.4,
        max_angular_speed=1.5,
        stale_after=0.08,
        hold_s=0.04,
        decay_s=0.12,
        control_dt=CONTROL_DT,
        safe_hold={"ee": home},
    )
    playback = _maybe_mujoco(args.mujoco, urdf_path)
    seq = 0
    last_status = "empty"
    accepted = 0
    for step in range(args.steps):
        t = step * CONTROL_DT
        if step % int(round(CHUNK_DT / CONTROL_DT)) == 0:
            chunk = SetpointChunk.from_samples(
                {"ee": _chunk_poses(home, seq)},
                seq=seq,
                t_start=t,
                dt_chunk=CHUNK_DT,
                frame="base",
                t_valid=t + 0.25,
                protected_prefix=2,
            )
            stream.push_chunk(chunk, now=t)
            seq += 1
        targets = stream.sample(t)
        result = ik.step(q, targets)
        q = result.q
        accepted += int(result.accepted)
        last_status = stream.last_status
        robot.update_configuration(q)
        if playback is not None:
            mujoco, model, data = playback
            data.qpos[: min(len(q), model.nq)] = q[: min(len(q), model.nq)]
            mujoco.mj_forward(model, data)

    # After the last chunk expires, sampling holds and then decays.
    expire_t = args.steps * CONTROL_DT + 0.3
    stream.sample(expire_t)
    print(
        f"steps={args.steps} accepted={accepted} "
        f"chunks={seq} last_status={last_status} expire_status={stream.last_status}"
    )


if __name__ == "__main__":
    main()
