#!/usr/bin/env python3
"""Headless batched Unitree G1 GPU IK with torso-relative wrist frames.

Uses ``GpuWbcMultiFrameSolver.from_robot`` and
``frame_reference_names=(None, "torso_link", "torso_link")``. CUDA / GPU WBC
support is required; this script never falls back to the CPU solver.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

import embodik
from embodik import pose, r2q

FRAMES = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
FRAME_REFERENCE_NAMES = (None, "torso_link", "torso_link")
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


def _require_cuda_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(MISSING_GPU) from exc
    if not torch.cuda.is_available():
        raise SystemExit(MISSING_GPU)
    return torch


def _require_gpu_solver() -> Any:
    try:
        from embodik.gpu.wbc import GpuWbcMultiFrameSolver
    except ImportError as exc:
        raise SystemExit(MISSING_GPU) from exc
    return GpuWbcMultiFrameSolver


def _pose_wxyz(matrix: np.ndarray) -> np.ndarray:
    rotation = np.asarray(matrix[:3, :3], dtype=float)
    return np.concatenate(
        (np.asarray(matrix[:3, 3], dtype=np.float32), np.asarray(r2q(rotation), dtype=np.float32))
    )


def _relative_pose(robot: Any, frame: str, reference: str | None) -> np.ndarray:
    world = pose(robot.get_frame_pose(frame))
    if reference is None:
        return world
    return np.linalg.inv(pose(robot.get_frame_pose(reference))) @ world


def _base_targets(robot: Any) -> np.ndarray:
    rows = [
        _pose_wxyz(_relative_pose(robot, frame, reference))
        for frame, reference in zip(FRAMES, FRAME_REFERENCE_NAMES, strict=True)
    ]
    return np.asarray(rows, dtype=np.float32)


def run(args: argparse.Namespace) -> int:
    torch = _require_cuda_torch()
    GpuWbcMultiFrameSolver = _require_gpu_solver()
    if not G1_URDF.is_file():
        raise SystemExit(f"G1 URDF not found: {G1_URDF}")

    robot = embodik.RobotModel(str(G1_URDF), floating_base=False)
    q0 = np.asarray(robot.neutral_configuration(), dtype=float)
    robot.update_configuration(q0)
    try:
        solver = GpuWbcMultiFrameSolver.from_robot(
            G1_URDF,
            args.cache_dir,
            robot=robot,
            robot_name="g1",
            frames=FRAMES,
            frame_task_dimensions=(6, 6, 6),
            frame_reference_names=FRAME_REFERENCE_NAMES,
            default_configuration=q0,
            solver_backend="warp_srinv",
            batch_size=args.worlds,
            iterations=2,
            dt=args.dt,
        )
    except Exception as exc:
        raise SystemExit(f"{MISSING_GPU} Construction failed: {type(exc).__name__}: {exc}") from exc

    active_q = np.asarray(solver.extract_active_configuration(q0), dtype=np.float32)
    q = torch.as_tensor(np.tile(active_q, (args.worlds, 1)), device="cuda", dtype=torch.float32)
    base = _base_targets(robot)
    world_index = torch.arange(args.worlds, device="cuda", dtype=torch.float32)

    last_status = None
    for step in range(args.steps):
        targets = torch.as_tensor(
            np.tile(base, (args.worlds, 1, 1)), device="cuda", dtype=torch.float32
        )
        phase = 0.2 * step + 0.15 * world_index
        targets[:, 1, 0] += 0.02 * torch.sin(phase)
        targets[:, 2, 0] += 0.02 * torch.cos(phase)
        result = solver.solve_device_batch(q, targets)
        if result.fallback_used or not str(result.actual_device).startswith("cuda"):
            raise SystemExit("GPU attribution contract failed; refusing CPU fallback.")
        q = result.q_solution
        last_status = result.world_status.detach().cpu().numpy()

    success = int(np.sum(last_status == solver.WORLD_STATUS_SUCCESS)) if last_status is not None else 0
    print(
        f"device={solver.device_label} worlds={args.worlds} steps={args.steps} "
        f"success_worlds={success} references={FRAME_REFERENCE_NAMES}"
    )
    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
