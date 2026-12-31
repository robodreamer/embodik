#!/usr/bin/env python3
"""Characterize easy-API IK tick latency. Measurement only; no hard RT claim.

Reports p50, p99, p99.9, max tick time, deadline misses at 50/100/200 Hz, and
allocation behaviour on the machine that runs the script.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from embodik import IK, load_robot

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("panda", "g1", "rby1"), default="panda")
    parser.add_argument("--rates", default="50,100,200", help="Comma-separated Hz values.")
    parser.add_argument("--ticks", type=int, default=200, help="Measured ticks after warmup.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.ticks < 1 or args.warmup < 0:
        parser.error("--ticks must be positive and --warmup nonnegative")
    return args


def _load(robot_name: str) -> tuple[Any, str]:
    if robot_name == "panda":
        from robot_descriptions.panda_description import URDF_PATH

        return load_robot(URDF_PATH), "panda_hand"
    if robot_name == "g1":
        urdf = (
            REPO_ROOT
            / "examples/assets/g1/generated/g1_29dof_rev_1_0_with_inspire_hand_FTP_box_collision.urdf"
        )
        return load_robot(urdf), "right_wrist_yaw_link"
    from embodik.models.rby1 import resolve_rby1_urdf

    return load_robot(str(resolve_rby1_urdf("m"))), "ee_left"


def _percentile(values: np.ndarray, pct: float) -> float:
    return float(np.percentile(values, pct))


def run(args: argparse.Namespace) -> dict[str, Any]:
    robot, frame = _load(args.robot)
    q = np.asarray(robot.neutral_configuration(), dtype=float)
    if hasattr(robot, "home_configuration"):
        q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    ik = IK(robot, dt=0.01).frame("ee", frame).posture()
    pose = robot.get_frame_pose(frame)
    target = np.eye(4, dtype=float)
    target[:3, :3] = np.asarray(pose.rotation, dtype=float)
    target[:3, 3] = np.asarray(pose.translation, dtype=float)

    for _ in range(args.warmup):
        result = ik.step(q, {"ee": target})
        q = result.q

    gc.collect()
    tracemalloc.start()
    snapshot_before = tracemalloc.take_snapshot()
    times_ms: list[float] = []
    for _ in range(args.ticks):
        start = time.perf_counter()
        result = ik.step(q, {"ee": target})
        times_ms.append((time.perf_counter() - start) * 1e3)
        q = result.q
    snapshot_after = tracemalloc.take_snapshot()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    allocated = sum(stat.size_diff for stat in snapshot_after.compare_to(snapshot_before, "lineno"))

    samples = np.asarray(times_ms, dtype=float)
    rates = [float(item) for item in str(args.rates).split(",") if item.strip()]
    misses = {}
    for rate in rates:
        budget_ms = 1000.0 / rate
        misses[str(int(rate) if rate.is_integer() else rate)] = {
            "budget_ms": budget_ms,
            "misses": int(np.sum(samples > budget_ms)),
            "miss_fraction": float(np.mean(samples > budget_ms)),
        }

    return {
        "robot": args.robot,
        "frame": frame,
        "ticks": int(args.ticks),
        "warmup": int(args.warmup),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
        },
        "tick_ms": {
            "p50": _percentile(samples, 50),
            "p99": _percentile(samples, 99),
            "p99_9": _percentile(samples, 99.9),
            "max": float(np.max(samples)),
            "mean": float(np.mean(samples)),
        },
        "deadline_misses": misses,
        "allocation": {
            "traced_current_bytes": int(current),
            "traced_peak_bytes": int(peak),
            "snapshot_diff_bytes": int(allocated),
        },
        "claim": (
            "Measured numbers only. EmbodiK does not claim hard 100 Hz control "
            "or a deterministic allocation/jitter contract. See docs/release_scope.md."
        ),
    }


def main() -> None:
    args = parse_args()
    payload = run(args)
    text = json.dumps(payload, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
