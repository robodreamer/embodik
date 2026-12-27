#!/usr/bin/env python3
"""Headless batched Unitree G1 GPU IK with torso-relative wrist frames.

Uses ``embodik.IK(..., backend="gpu")`` so callers pass full configurations and
dict pose targets. CUDA / GPU WBC support is required; this script never falls
back to the CPU solver.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

import embodik
from embodik import pose

FRAMES = {
    "torso": ("torso_link", None),
    "left": ("left_wrist_yaw_link", "torso_link"),
    "right": ("right_wrist_yaw_link", "torso_link"),
}
G1_URDF = (
    Path(__file__).resolve().parent
    / "assets/g1/generated/g1_29dof_rev_1_0_with_inspire_hand_FTP_box_collision.urdf"
)
MISSING_GPU = (
    "CUDA / GPU solver support is unavailable. This example requires an NVIDIA "
    "GPU, Torch with CUDA, Warp, and Newton. It does not fall back to the CPU "
    "solver. Install the GPU stack with `pixi run setup-gpu-wbc` and re-run "
    "with `pixi run -e cuda python examples/13_gpu_batched_relative_frames.py`."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--cache-dir", type=Path, default=Path("build/gpu-wbc-cache"))
    args = parser.parse_args()
    if args.worlds < 1 or args.steps < 1:
        parser.error("--worlds and --steps must be positive")
    return args


def _relative_pose(robot: Any, frame: str, reference: str | None) -> np.ndarray:
    world = pose(robot.get_frame_pose(frame))
    if reference is None:
        return world
    return np.linalg.inv(pose(robot.get_frame_pose(reference))) @ world


def _base_targets(robot: Any) -> dict[str, np.ndarray]:
    return {
        name: _relative_pose(robot, frame, reference)
        for name, (frame, reference) in FRAMES.items()
    }


def run(args: argparse.Namespace) -> int:
    if not G1_URDF.is_file():
        raise SystemExit(f"G1 URDF not found: {G1_URDF}")

    robot = embodik.load_robot(G1_URDF)
    q0 = np.asarray(robot.neutral_configuration(), dtype=float)
    robot.update_configuration(q0)
    try:
        ik = embodik.IK(
            robot,
            dt=args.dt,
            backend="gpu",
            batch_size=args.worlds,
            cache_dir=args.cache_dir,
        )
        for name, (frame, reference) in FRAMES.items():
            ik.frame(name, frame, reference_frame=reference)
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(MISSING_GPU) from exc
    except Exception as exc:
        raise SystemExit(f"{MISSING_GPU} Construction failed: {type(exc).__name__}: {exc}") from exc

    q = np.tile(q0, (args.worlds, 1))
    base = _base_targets(robot)
    world_index = np.arange(args.worlds, dtype=float)

    last_accepted = False
    for step in range(args.steps):
        targets = {name: np.tile(matrix, (args.worlds, 1, 1)) for name, matrix in base.items()}
        phase = 0.2 * step + 0.15 * world_index
        targets["left"][:, 0, 3] += 0.02 * np.sin(phase)
        targets["right"][:, 0, 3] += 0.02 * np.cos(phase)
        try:
            result = ik.step(q, targets)
        except (ImportError, RuntimeError) as exc:
            raise SystemExit(f"{MISSING_GPU} Solve failed: {exc}") from exc
        q = result.q
        last_accepted = bool(result.accepted)

    references = tuple(reference for _frame, reference in FRAMES.values())
    device = getattr(ik.solver, "device_label", "cuda")
    print(
        f"device={device} worlds={args.worlds} steps={args.steps} "
        f"accepted={last_accepted} references={references}"
    )
    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
