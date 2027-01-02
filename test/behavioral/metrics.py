"""Metric helpers for deterministic example behavioral tests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RunMetrics:
    pose_errors: list[float] = field(default_factory=list)
    clearances: list[float] = field(default_factory=list)
    com_slacks: list[float] = field(default_factory=list)
    joint_limit_violations: list[float] = field(default_factory=list)
    step_jumps: list[float] = field(default_factory=list)
    extra: dict[str, float] = field(default_factory=dict)

    def add_pose_error(self, value: float) -> None:
        self.pose_errors.append(float(value))

    def add_clearance(self, value: float) -> None:
        self.clearances.append(float(value))

    def add_com_slack(self, value: float) -> None:
        self.com_slacks.append(float(value))

    def add_joint_limit_violation(self, value: float) -> None:
        self.joint_limit_violations.append(float(value))

    def add_step_jump(self, value: float) -> None:
        self.step_jumps.append(float(value))

    @property
    def final_error(self) -> float:
        return float(self.pose_errors[-1]) if self.pose_errors else float("nan")

    @property
    def p95_error(self) -> float:
        if not self.pose_errors:
            return float("nan")
        return float(np.percentile(np.asarray(self.pose_errors, dtype=float), 95))

    @property
    def max_jump(self) -> float:
        return float(max(self.step_jumps)) if self.step_jumps else 0.0

    @property
    def flip_count(self) -> int:
        if not self.step_jumps:
            return 0
        arr = np.asarray(self.step_jumps, dtype=float)
        median = float(np.median(arr)) if arr.size else 0.0
        threshold = max(0.5, 10.0 * median)
        return int(np.count_nonzero(arr > threshold))

    @property
    def max_joint_limit_violation(self) -> float:
        return float(max(self.joint_limit_violations)) if self.joint_limit_violations else 0.0

    @property
    def min_clearance(self) -> float:
        return float(min(self.clearances)) if self.clearances else float("inf")

    @property
    def min_com_slack(self) -> float:
        return float(min(self.com_slacks)) if self.com_slacks else float("inf")


def joint_limit_violation(robot, q: np.ndarray) -> float:
    """Return the max absolute joint-limit overshoot in configuration units."""
    q = np.asarray(q, dtype=float).reshape(-1)
    lower, upper = robot.get_joint_limits()
    lower = np.asarray(lower, dtype=float).reshape(-1)
    upper = np.asarray(upper, dtype=float).reshape(-1)
    below = np.maximum(lower - q, 0.0)
    above = np.maximum(q - upper, 0.0)
    return float(np.max(np.maximum(below, above)))


def configuration_jump(robot, q_prev: np.ndarray, q_next: np.ndarray) -> float:
    """Max per-coordinate configuration change; uses difference() when available."""
    q_prev = np.asarray(q_prev, dtype=float).reshape(-1)
    q_next = np.asarray(q_next, dtype=float).reshape(-1)
    if hasattr(robot, "difference"):
        delta = np.asarray(robot.difference(q_next, q_prev), dtype=float).reshape(-1)
    else:
        delta = q_next - q_prev
    return float(np.max(np.abs(delta))) if delta.size else 0.0


def min_collision_clearance(robot, exclude_pairs=()) -> float:
    excluded = {frozenset(pair) for pair in exclude_pairs}
    pairs = (
        list(robot.get_collision_pair_names()) if hasattr(robot, "get_collision_pair_names") else []
    )
    raw = None
    if hasattr(robot, "get_collision_distances"):
        raw = robot.get_collision_distances()
    elif hasattr(robot, "compute_collision_distances"):
        raw = robot.compute_collision_distances()
    if raw is None:
        return float("inf")
    distances = []
    # Some bindings return a flat float array aligned with pair names.
    if hasattr(raw, "__len__") and pairs and len(raw) == len(pairs):
        for pair, distance in zip(pairs, raw, strict=False):
            if frozenset(pair) in excluded:
                continue
            distances.append(float(distance))
    else:
        for item in raw:
            if (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and isinstance(item[0], (tuple, list))
            ):
                pair, distance = item
                if frozenset(pair) in excluded:
                    continue
                distances.append(float(distance))
            else:
                distances.append(float(item))
    return float(min(distances)) if distances else float("inf")
