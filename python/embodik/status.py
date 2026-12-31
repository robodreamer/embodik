"""Structured System 0 status, reason codes, and edge-triggered events.

This module is additive. It serializes fields that the solver already
returns. A successful solve is not a motion or hardware certificate; see
``docs/release_scope.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "SCHEMA_VERSION",
    "ReasonCode",
    "S0Event",
    "S0EventQueue",
    "S0Status",
    "build_s0_status",
]

SCHEMA_VERSION = 1


class ReasonCode:
    """Typed reason codes for per-step and per-chunk status."""

    TRACKED = "tracked"
    CLIPPED = "clipped"
    INFEASIBLE = "infeasible"
    STALLED = "stalled"
    NO_PROGRESS = "no_progress"
    COLLISION = "collision"
    LIMITS = "limits"
    EXPIRED = "expired"
    HOLDING = "holding"
    SAFE_HOLD = "safe_hold"
    SUCCESS = "success"


def _status_name(status: Any) -> str:
    name = getattr(status, "name", None)
    if name is not None:
        return str(name)
    return str(status).split(".")[-1]


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _joint_names(robot: Any, indices: Sequence[Any]) -> list[str]:
    names: list[str] = []
    getter = getattr(robot, "get_joint_names", None)
    joint_names = list(getter()) if callable(getter) else []
    for index in indices:
        try:
            idx = int(index)
        except (TypeError, ValueError):
            names.append(str(index))
            continue
        if 0 <= idx < len(joint_names):
            names.append(str(joint_names[idx]))
        else:
            names.append(str(idx))
    return names


def _reason_from_status(status_name: str, accepted: bool, raw: Any) -> str:
    if accepted and status_name == "SUCCESS":
        if bool(getattr(raw, "limits_applied", False)):
            return ReasonCode.CLIPPED
        return ReasonCode.TRACKED
    mapping = {
        "INFEASIBLE": ReasonCode.INFEASIBLE,
        "NO_PROGRESS": ReasonCode.NO_PROGRESS,
        "COLLISION_VIOLATED": ReasonCode.COLLISION,
    }
    if status_name in mapping:
        return mapping[status_name]
    if int(getattr(raw, "stall_escape_count", 0) or 0) > 0:
        return ReasonCode.STALLED
    return status_name.lower()


def _chunk_status(reason: str) -> str:
    if reason in {ReasonCode.TRACKED, ReasonCode.SUCCESS}:
        return "tracked"
    if reason == ReasonCode.CLIPPED:
        return "clipped"
    if reason in {ReasonCode.STALLED, ReasonCode.NO_PROGRESS}:
        return "stalled"
    return "infeasible"


@dataclass
class S0Status:
    """JSON-serializable per-step feasibility and safety summary."""

    status: str
    accepted: bool
    reason: str
    chunk_status: str
    residuals: dict[str, dict[str, float]]
    task_scales: list[float]
    saturated_joints: list[str]
    limits_applied: bool
    min_collision_distance_m: float | None
    collision_rejection_count: int
    stall_escape_count: int
    solve_ms: float
    active_constraint: str | None
    status_message: str | None
    schema_version: int = SCHEMA_VERSION
    certificate: str = (
        "A successful solve is not a motion or hardware certificate. " "See docs/release_scope.md."
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""

        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "accepted": self.accepted,
            "reason": self.reason,
            "chunk_status": self.chunk_status,
            "residuals": self.residuals,
            "task_scales": self.task_scales,
            "saturated_joints": self.saturated_joints,
            "limits_applied": self.limits_applied,
            "min_collision_distance_m": self.min_collision_distance_m,
            "collision_rejection_count": self.collision_rejection_count,
            "stall_escape_count": self.stall_escape_count,
            "solve_ms": self.solve_ms,
            "active_constraint": self.active_constraint,
            "status_message": self.status_message,
            "certificate": self.certificate,
        }


@dataclass
class S0Event:
    """Edge-triggered System 0 event. Queues never drop events."""

    kind: str
    reason: str
    t: float
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "reason": self.reason,
            "t": float(self.t),
            "payload": dict(self.payload),
            "schema_version": SCHEMA_VERSION,
        }


class S0EventQueue:
    """Append-only edge-triggered event queue.

    Events are recorded when ``kind`` or ``reason`` changes. ``drain`` returns
    every queued event; nothing is dropped.
    """

    def __init__(self) -> None:
        self._events: list[S0Event] = []
        self._last_key: tuple[str, str] | None = None

    def observe(self, status: S0Status, t: float) -> S0Event | None:
        key = (status.chunk_status, status.reason)
        if key == self._last_key:
            return None
        event = S0Event(
            kind=status.chunk_status,
            reason=status.reason,
            t=float(t),
            payload={"status": status.status, "accepted": status.accepted},
        )
        self._events.append(event)
        self._last_key = key
        return event

    def drain(self) -> list[S0Event]:
        events = list(self._events)
        self._events.clear()
        return events

    def __len__(self) -> int:
        return len(self._events)


def build_s0_status(
    result: Any,
    *,
    solver: Any | None = None,
    robot: Any | None = None,
    task_names: Sequence[str] | None = None,
) -> S0Status:
    """Build an ``S0Status`` from a convenience ``StepResult`` or raw solver result."""

    raw = getattr(result, "raw", result)
    accepted = bool(getattr(result, "accepted", False))
    status_name = _status_name(getattr(result, "status", getattr(raw, "status", "UNKNOWN")))
    names = list(task_names) if task_names is not None else []
    task_errors = [float(v) for v in _as_list(getattr(raw, "task_errors", []))]
    residuals: dict[str, dict[str, float]] = {}
    position_error = getattr(raw, "position_error", None)
    orientation_error = getattr(raw, "orientation_error", None)
    if names:
        for index, name in enumerate(names):
            entry: dict[str, float] = {}
            if index == 0 and position_error is not None:
                entry["pos_m"] = float(position_error)
            if index == 0 and orientation_error is not None:
                entry["rot_rad"] = float(orientation_error)
            if index < len(task_errors):
                entry["task_error"] = float(task_errors[index])
            residuals[str(name)] = entry
    elif position_error is not None or orientation_error is not None:
        residuals["primary"] = {
            "pos_m": float(position_error or 0.0),
            "rot_rad": float(orientation_error or 0.0),
        }

    saturated = _joint_names(robot, _as_list(getattr(raw, "saturated_joints", [])))
    min_distance = None
    active_constraint = None
    configured_min = None
    if solver is not None and hasattr(solver, "get_collision_min_distance"):
        try:
            configured = float(solver.get_collision_min_distance())
        except Exception:
            configured = -1.0
        if configured >= 0.0:
            configured_min = configured
    if solver is not None and hasattr(solver, "evaluate_min_collision_distance"):
        try:
            queried = solver.evaluate_min_collision_distance(getattr(result, "q", []))
        except Exception:
            queried = None
        if queried is not None:
            min_distance = float(queried)
    # Distance queries can succeed from robot geometry alone. Report collision
    # as the active constraint only when avoidance is configured and the
    # measured clearance is at or below that configured minimum.
    if configured_min is not None and min_distance is not None and min_distance <= configured_min:
        active_constraint = "collision"
    limits_applied = bool(getattr(raw, "limits_applied", False))
    if limits_applied and active_constraint is None:
        active_constraint = "joint_limits"
    if saturated and active_constraint is None:
        active_constraint = "joint_limits"

    reason = _reason_from_status(status_name, accepted, raw)
    message = getattr(raw, "status_message", None)
    return S0Status(
        status=status_name,
        accepted=accepted,
        reason=reason,
        chunk_status=_chunk_status(reason),
        residuals=residuals,
        task_scales=[float(v) for v in _as_list(getattr(raw, "task_scales", []))],
        saturated_joints=saturated,
        limits_applied=limits_applied,
        min_collision_distance_m=min_distance,
        collision_rejection_count=int(getattr(raw, "collision_rejection_count", 0) or 0),
        stall_escape_count=int(getattr(raw, "stall_escape_count", 0) or 0),
        solve_ms=float(getattr(raw, "computation_time_ms", 0.0) or 0.0),
        active_constraint=active_constraint,
        status_message=None if message is None else str(message),
    )
