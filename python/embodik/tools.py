"""JSON-in / JSON-out agent tools. Dry-run only; never commands hardware.

These functions sit outside the control loop. They are generated from the
typed request dictionaries below and validated with the TaskSpec checker.
An optional MCP extra can wrap the same functions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .easy import IK, as_homogeneous, load_robot
from .task_spec import TaskSpecError, check_task_spec

__all__ = [
    "TOOL_SCHEMAS",
    "check_feasibility",
    "describe_robot",
    "dispatch_tool",
    "retarget_clip",
    "solve_ik",
]

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "describe_robot": {
        "type": "object",
        "required": ["robot"],
        "properties": {"robot": {"type": "string"}},
    },
    "check_feasibility": {
        "type": "object",
        "required": ["robot", "spec", "q", "targets"],
        "properties": {
            "robot": {"type": "string"},
            "spec": {"type": "object"},
            "q": {"type": "array"},
            "targets": {"type": "object"},
            "max_steps": {"type": "integer", "minimum": 1},
        },
    },
    "solve_ik": {
        "type": "object",
        "required": ["robot", "spec", "q", "targets"],
        "properties": {
            "robot": {"type": "string"},
            "spec": {"type": "object"},
            "q": {"type": "array"},
            "targets": {"type": "object"},
            "max_steps": {"type": "integer", "minimum": 1},
        },
    },
    "retarget_clip": {
        "type": "object",
        "required": ["clip"],
        "properties": {
            "clip": {},
            "mapping": {"type": "string"},
        },
    },
}


def _robot_from_payload(payload: Mapping[str, Any]) -> Any:
    robot = payload.get("robot")
    if robot is None:
        raise ValueError("robot is required")
    if hasattr(robot, "nq"):
        return robot
    return load_robot(str(robot))


def _targets_from_payload(payload: Mapping[str, Any]) -> dict[str, np.ndarray]:
    raw = payload.get("targets")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("targets must be a non-empty object")
    return {str(name): as_homogeneous(value) for name, value in raw.items()}


def describe_robot(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return joint names, nq, and frames for a public robot model."""

    robot = _robot_from_payload(payload)
    frames = []
    getter = getattr(robot, "get_frame_names", None)
    if callable(getter):
        frames = [str(name) for name in getter()]
    return {
        "nq": int(robot.nq),
        "nv": int(getattr(robot, "nv", robot.nq)),
        "joint_names": [str(name) for name in robot.get_joint_names()],
        "frame_names": frames,
        "hardware_commanded": False,
    }


def _run_offline(payload: Mapping[str, Any], *, dry_run: bool) -> dict[str, Any]:
    robot = _robot_from_payload(payload)
    spec = check_task_spec(payload["spec"])
    q = np.asarray(payload["q"], dtype=float).reshape(-1)
    targets = _targets_from_payload(payload)
    max_steps = int(payload.get("max_steps", 200))
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    ik = IK.from_spec(robot, spec)
    reports = []
    accepted_steps = 0
    min_distance = None
    last = None
    for _ in range(max_steps):
        last = ik.step(q, targets)
        report = last.report()
        reports.append(report.to_dict())
        if report.min_collision_distance_m is not None:
            min_distance = (
                report.min_collision_distance_m
                if min_distance is None
                else min(min_distance, report.min_collision_distance_m)
            )
        if last.accepted:
            q = last.q
            accepted_steps += 1
        residual = report.residuals.get(next(iter(targets)), {})
        pos = float(residual.get("pos_m", 1.0))
        if last.accepted and pos < 1e-3:
            break
    reachable = bool(last is not None and last.accepted and accepted_steps > 0)
    return {
        "reachable": reachable,
        "steps_used": len(reports),
        "accepted_steps": accepted_steps,
        "q": q.tolist(),
        "final_report": None if last is None else last.report().to_dict(),
        "min_collision_distance_m": min_distance,
        "dry_run": dry_run,
        "hardware_commanded": False,
        "reports": reports if payload.get("include_reports") else None,
    }


def check_feasibility(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Run IK offline for N steps and return reports. Moves nothing on hardware."""

    result = _run_offline(payload, dry_run=True)
    result.pop("q", None)
    return result


def solve_ik(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Solve IK offline and return the final configuration. Does not command hardware."""

    return _run_offline(payload, dry_run=True)


def retarget_clip(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a recorded clip payload into per-frame pose targets."""

    clip = payload.get("clip")
    mapping = str(payload.get("mapping", "identity"))
    try:
        from .retarget import load_clip
    except ImportError:
        load_clip = None
    if load_clip is not None and not isinstance(clip, Mapping):
        loaded = load_clip(clip, mapping=mapping)
        return {
            "mapping": mapping,
            "frames": loaded,
            "targets": loaded,
            "hardware_commanded": False,
        }
    if load_clip is not None and isinstance(clip, Mapping):
        loaded = load_clip(clip, mapping=mapping)
        return {
            "mapping": mapping,
            "frames": loaded,
            "targets": loaded,
            "hardware_commanded": False,
        }
    if isinstance(clip, Mapping) and "frames" in clip:
        frames = clip["frames"]
    else:
        frames = clip
    if not isinstance(frames, list):
        raise ValueError("clip must be a list of frames or an object with 'frames'")
    targets = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise ValueError(f"clip frame {index} must be an object")
        targets.append({str(name): as_homogeneous(value).tolist() for name, value in frame.items()})
    return {
        "mapping": mapping,
        "frames": targets,
        "hardware_commanded": False,
    }


def dispatch_tool(name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch a named tool after checking that the tool exists."""

    tools = {
        "describe_robot": describe_robot,
        "check_feasibility": check_feasibility,
        "solve_ik": solve_ik,
        "retarget_clip": retarget_clip,
    }
    if name not in tools:
        raise KeyError(f"unknown tool {name!r}; expected one of {sorted(tools)}")
    try:
        return tools[name](payload)
    except TaskSpecError as exc:
        return {"error": str(exc), "hardware_commanded": False}
