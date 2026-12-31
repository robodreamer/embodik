"""Load recorded keypoint or body-pose clips into per-frame IK targets.

The loader accepts ``.npz`` or ``.json`` clips. It does not require a motion
capture SDK. Mappings name public robot frames only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .easy import as_homogeneous

__all__ = ["G1_BODY_MAP", "load_clip"]

G1_BODY_MAP: dict[str, str] = {
    "right_hand": "right_wrist_yaw_link",
    "left_hand": "left_wrist_yaw_link",
    "right_foot": "right_ankle_roll_link",
    "left_foot": "left_ankle_roll_link",
    "pelvis": "pelvis",
}

_MAPPINGS = {
    "g1_body_map": G1_BODY_MAP,
    "identity": None,
}


def _pose_from_value(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape == (4, 4):
        return array
    if array.size == 16:
        return array.reshape(4, 4)
    if array.size == 3:
        return as_homogeneous(array)
    if array.size == 7:
        return as_homogeneous((array[:3], array[3:]))
    raise ValueError(f"unsupported pose value with shape {array.shape}")


def _load_raw(clip: Any) -> list[dict[str, Any]]:
    if isinstance(clip, Mapping) and "frames" in clip:
        frames = clip["frames"]
    elif isinstance(clip, list):
        frames = clip
    else:
        path = Path(str(clip))
        if not path.exists():
            raise FileNotFoundError(f"clip not found: {path}")
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            frames = payload["frames"] if isinstance(payload, Mapping) else payload
        elif path.suffix.lower() == ".npz":
            data = np.load(path, allow_pickle=False)
            if "frames" in data:
                frames = data["frames"].tolist()
            else:
                keys = [key for key in data.files if key != "timestamps"]
                horizon = int(np.asarray(data[keys[0]]).shape[0])
                frames = []
                for index in range(horizon):
                    frames.append({key: np.asarray(data[key][index]) for key in keys})
        else:
            raise ValueError("clip must be a .json or .npz file, a mapping, or a frame list")
    if not isinstance(frames, list) or not frames:
        raise ValueError("clip contains no frames")
    return [dict(frame) for frame in frames]


def load_clip(
    clip: Any,
    mapping: str = "g1_body_map",
) -> list[dict[str, list[list[float]]]]:
    """Convert a recorded clip into a list of ``{frame_name: 4x4 list}`` targets."""

    if mapping not in _MAPPINGS:
        raise ValueError(f"unknown mapping {mapping!r}; expected one of {sorted(_MAPPINGS)}")
    rename = _MAPPINGS[mapping]
    frames = _load_raw(clip)
    out: list[dict[str, list[list[float]]]] = []
    for frame in frames:
        converted: dict[str, list[list[float]]] = {}
        for name, value in frame.items():
            if name in {"time", "t", "timestamp"}:
                continue
            target_name = str(name) if rename is None else rename.get(str(name), str(name))
            converted[target_name] = _pose_from_value(value).tolist()
        if not converted:
            raise ValueError("clip frame has no pose entries")
        out.append(converted)
    return out
