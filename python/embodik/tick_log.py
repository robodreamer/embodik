"""Versioned tick log for data flywheels.

JSONL records keep raw and filtered targets side by side with the solver
command and ``S0Status``. The schema is intentionally simple so episodes can
be converted to other dataset formats later.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .status import SCHEMA_VERSION, build_s0_status

__all__ = ["TICK_SCHEMA_VERSION", "TickLogger"]

TICK_SCHEMA_VERSION = 1


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


class TickLogger:
    """Append-only JSONL logger for control ticks."""

    def __init__(
        self,
        path: str | Path,
        *,
        schema_version: int = TICK_SCHEMA_VERSION,
        source: str = "unknown",
        episode_id: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.schema_version = int(schema_version)
        self.source = str(source)
        self.episode_id = episode_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")
        self._count = 0

    def record(
        self,
        t: float,
        targets_raw: Mapping[str, Any] | None,
        targets_used: Mapping[str, Any] | None,
        q_before: Any,
        result: Any,
        *,
        command: Any | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write one tick and return the recorded dictionary."""

        report = None
        if hasattr(result, "report"):
            report = result.report()
        elif result is not None:
            report = build_s0_status(result)
        q_after = getattr(result, "q", command)
        payload = {
            "schema_version": self.schema_version,
            "status_schema_version": SCHEMA_VERSION,
            "t": float(t),
            "source": self.source,
            "episode_id": self.episode_id,
            "targets_raw": _jsonable(targets_raw),
            "targets_used": _jsonable(targets_used),
            "q_before": _jsonable(np.asarray(q_before, dtype=float).reshape(-1)),
            "q_after": _jsonable(np.asarray(q_after, dtype=float).reshape(-1)),
            "command": _jsonable(q_after if command is None else command),
            "accepted": bool(getattr(result, "accepted", False)),
            "report": None if report is None else report.to_dict(),
        }
        if extra:
            payload["extra"] = _jsonable(extra)
        self._handle.write(json.dumps(payload, sort_keys=True) + "\n")
        self._handle.flush()
        self._count += 1
        return payload

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> TickLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def count(self) -> int:
        return self._count
