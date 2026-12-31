"""Machine-readable TaskSpec for the convenience IK API.

Validation uses the standard library only. The spec declares frames,
relative frames, posture, priorities, weights, gains, collision settings,
and ``dt``. It does not add solver behaviour.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "TASK_SPEC_SCHEMA",
    "TASK_SPEC_SCHEMA_VERSION",
    "TaskSpec",
    "TaskSpecError",
    "check_task_spec",
    "load_task_spec",
]

TASK_SPEC_SCHEMA_VERSION = 1

TASK_SPEC_SCHEMA: dict[str, Any] = {
    "schema_version": TASK_SPEC_SCHEMA_VERSION,
    "type": "object",
    "required": ["schema_version", "tasks"],
    "properties": {
        "schema_version": {"type": "integer", "const": TASK_SPEC_SCHEMA_VERSION},
        "dt": {"type": "number", "exclusiveMinimum": 0},
        "backend": {"type": "string", "enum": ["cpu", "gpu"]},
        "tasks": {"type": "array"},
        "collision": {"type": "object"},
    },
}

_TASK_TYPES = {"frame", "relative_frame", "posture"}


class TaskSpecError(ValueError):
    """Raised when a TaskSpec fails validation."""


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TaskSpecError(f"{label} must be an object")
    return dict(value)


def check_task_spec(spec: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Validate a TaskSpec mapping or JSON path and return a normalized dict."""

    if isinstance(spec, (str, Path)) and Path(spec).exists():
        payload = json.loads(Path(spec).read_text(encoding="utf-8"))
    elif isinstance(spec, str):
        payload = json.loads(spec)
    else:
        payload = spec
    data = _require_mapping(payload, "TaskSpec")
    version = data.get("schema_version")
    if version != TASK_SPEC_SCHEMA_VERSION:
        raise TaskSpecError(f"schema_version must be {TASK_SPEC_SCHEMA_VERSION}, got {version!r}")
    dt = float(data.get("dt", 0.01))
    if not dt > 0.0:
        raise TaskSpecError("dt must be positive")
    backend = str(data.get("backend", "cpu")).lower()
    if backend not in {"cpu", "gpu"}:
        raise TaskSpecError("backend must be 'cpu' or 'gpu'")
    tasks_raw = data.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise TaskSpecError("tasks must be a non-empty array")
    tasks: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, item in enumerate(tasks_raw):
        task = _require_mapping(item, f"tasks[{index}]")
        task_type = str(task.get("type", ""))
        if task_type not in _TASK_TYPES:
            raise TaskSpecError(f"tasks[{index}].type must be one of {sorted(_TASK_TYPES)}")
        name = str(task.get("name") or task_type)
        if name in names:
            raise TaskSpecError(f"duplicate task name {name!r}")
        names.add(name)
        normalized = {
            "type": task_type,
            "name": name,
            "priority": int(task.get("priority", 0 if task_type != "posture" else 10)),
            "weight": float(task.get("weight", 1.0 if task_type != "posture" else 0.1)),
        }
        if task_type == "frame":
            frame = task.get("frame")
            if not frame:
                raise TaskSpecError(f"tasks[{index}] frame task requires 'frame'")
            normalized["frame"] = str(frame)
            if task.get("reference_frame"):
                normalized["reference_frame"] = str(task["reference_frame"])
            normalized["position_gain"] = float(task.get("position_gain", 1.0))
            normalized["orientation_gain"] = float(task.get("orientation_gain", 1.0))
        elif task_type == "relative_frame":
            if not task.get("frame_a") or not task.get("frame_b"):
                raise TaskSpecError(f"tasks[{index}] relative_frame requires frame_a and frame_b")
            normalized["frame_a"] = str(task["frame_a"])
            normalized["frame_b"] = str(task["frame_b"])
            normalized["position_gain"] = float(task.get("position_gain", 1.0))
            normalized["orientation_gain"] = float(task.get("orientation_gain", 1.0))
        else:
            if "q_ref" in task:
                normalized["q_ref"] = [float(v) for v in task["q_ref"]]
        tasks.append(normalized)
    collision = None
    if "collision" in data and data["collision"] is not None:
        collision_raw = _require_mapping(data["collision"], "collision")
        collision = {
            "min_distance": float(collision_raw.get("min_distance", 0.05)),
        }
        if collision["min_distance"] < 0.0:
            raise TaskSpecError("collision.min_distance must be nonnegative")
    return {
        "schema_version": TASK_SPEC_SCHEMA_VERSION,
        "dt": dt,
        "backend": backend,
        "tasks": tasks,
        "collision": collision,
    }


@dataclass
class TaskSpec:
    """Validated, round-trippable task declaration."""

    schema_version: int = TASK_SPEC_SCHEMA_VERSION
    dt: float = 0.01
    backend: str = "cpu"
    tasks: list[dict[str, Any]] = field(default_factory=list)
    collision: dict[str, Any] | None = None

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Any] | str | Path) -> TaskSpec:
        data = check_task_spec(spec)
        return cls(
            schema_version=int(data["schema_version"]),
            dt=float(data["dt"]),
            backend=str(data["backend"]),
            tasks=list(data["tasks"]),
            collision=data["collision"],
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "dt": self.dt,
            "backend": self.backend,
            "tasks": list(self.tasks),
        }
        if self.collision is not None:
            payload["collision"] = dict(self.collision)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def load_task_spec(path: str | Path) -> TaskSpec:
    """Load and validate a TaskSpec JSON file."""

    return TaskSpec.from_mapping(path)


def apply_task_spec(robot: Any, spec: TaskSpec | Mapping[str, Any] | str | Path) -> Any:
    """Build an ``IK`` instance from a robot and TaskSpec."""

    from .easy import IK

    parsed = spec if isinstance(spec, TaskSpec) else TaskSpec.from_mapping(spec)
    ik = IK(robot, dt=parsed.dt, backend=parsed.backend)
    for task in parsed.tasks:
        if task["type"] == "frame":
            ik.frame(
                task["name"],
                task["frame"],
                priority=task["priority"],
                weight=task["weight"],
                position_gain=task.get("position_gain", 1.0),
                orientation_gain=task.get("orientation_gain", 1.0),
                reference_frame=task.get("reference_frame"),
            )
        elif task["type"] == "relative_frame":
            ik.relative_frame(
                task["name"],
                task["frame_a"],
                task["frame_b"],
                priority=task["priority"],
                weight=task["weight"],
                position_gain=task.get("position_gain", 1.0),
                orientation_gain=task.get("orientation_gain", 1.0),
            )
        else:
            ik.posture(
                task["name"],
                q_ref=task.get("q_ref"),
                weight=task["weight"],
                priority=task["priority"],
            )
    if parsed.collision is not None:
        ik.avoid_collisions(parsed.collision["min_distance"])
    ik.task_spec = parsed
    return ik
