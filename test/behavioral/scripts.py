"""Seeded target scripts used by the example behavioral suite.

Motions are closed-form in the iteration index. No RNG.
Relative offsets are metres from each example's default target pose.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

Vec3 = np.ndarray
ScriptFn = Callable[[int], Vec3]


def _ease01(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def circle(iteration: int, *, hold: int = 20, period: int = 150, radius: float = 0.08) -> Vec3:
    """Hold, then an xy circle eased in over the first 30 moving iterations."""
    if iteration < hold:
        return np.zeros(3, dtype=float)
    step = iteration - hold
    ease = _ease01(step / 30.0)
    phase = 2.0 * math.pi * (step / period)
    return np.array(
        [ease * radius * math.cos(phase), ease * radius * math.sin(phase), 0.0],
        dtype=float,
    )


def far_reach(iteration: int) -> Vec3:
    """Ramp to +[0.25, 0.20, -0.10], hold, ramp back, hold."""
    target = np.array([0.25, 0.20, -0.10], dtype=float)
    if iteration < 100:
        return target * _ease01(iteration / 100.0)
    if iteration < 180:
        return target
    if iteration < 280:
        return target * (1.0 - _ease01((iteration - 180) / 100.0))
    return np.zeros(3, dtype=float)


def inward_collision(iteration: int) -> Vec3:
    """Smooth ramp of [-0.25, 0, -0.30] over 200 iterations."""
    target = np.array([-0.25, 0.0, -0.30], dtype=float)
    return target * _ease01(min(iteration, 200) / 200.0)


def com_shift(iteration: int) -> Vec3:
    """Smooth ramp of [+0.30, +0.25, 0] over 200 iterations."""
    target = np.array([0.30, 0.25, 0.0], dtype=float)
    return target * _ease01(min(iteration, 200) / 200.0)


def dual_shift(iteration: int) -> Vec3:
    """Both ECTS markers ramp +0.10 m in z over 150 iterations."""
    return np.array([0.0, 0.0, 0.10 * _ease01(min(iteration, 150) / 150.0)], dtype=float)


def circle_bimanual(iteration: int, *, side: str = "left") -> Vec3:
    """6 cm xz circle starting on-path (no 60 mm first-step jump).

    Phase is written so iteration 0 is the home pose (offset 0). The circle is
    centered at home - [radius, 0, 0]; left and right run opposite in z.
    """
    period = 150
    radius = 0.06
    phase = 2.0 * math.pi * (iteration / period)
    sign = 1.0 if side == "left" else -1.0
    return np.array(
        [radius * (math.cos(phase) - 1.0), 0.0, sign * radius * math.sin(phase)],
        dtype=float,
    )


def g1_arms(iteration: int, *, side: str = "right") -> Vec3:
    """Palm offsets ramped over 150 iterations; feet/pelvis stay put elsewhere."""
    if side == "right":
        target = np.array([0.10, -0.10, 0.10], dtype=float)
    else:
        target = np.array([0.10, 0.10, 0.10], dtype=float)
    return target * _ease01(min(iteration, 150) / 150.0)


def spot_forward(iteration: int) -> Vec3:
    """Gripper target +[0.15, 0, 0.05] over 150 iterations."""
    target = np.array([0.15, 0.0, 0.05], dtype=float)
    return target * _ease01(min(iteration, 150) / 150.0)
