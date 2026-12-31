"""Action-space adapter: policy and teleop actions to ``IK.step`` pose targets.

This module is additive. It does not change solver defaults or ``IK.step``.
Decoded targets are absolute 4x4 poses (or relative-frame poses) that the
existing convenience API already accepts.

Declared conventions (unit-tested):

- Positions are metres. Angles and rotation vectors are radians.
- Default quaternion order is ``wxyz`` (EmbodiK / Viser). ``xyzw`` is ROS.
- ``absolute`` actions are poses in the task frame already used by ``IK.step``.
- ``delta`` / ``delta_base`` translations are in the robot base frame.
  Rotations left-multiply the current orientation (``R_delta @ R``).
- ``delta_ee`` translations are in the end-effector frame at prediction time
  and are rotated into the base: ``t + R @ (scale * dt)``. Rotations
  right-multiply (``R @ R_delta``).
- Deltas are anchored to the EE (or current) pose supplied by the caller.
  Callers must pass the pose from prediction time, not a later pose.
- ``relative`` actions are the tracked frame expressed in ``reference_frame``,
  matching ``IK.relative_frame``.
- Optional gripper channels are unit-interval values. ``open_positive`` means
  0 = closed and 1 = open. ``closed_positive`` is the opposite.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .easy import as_homogeneous
from .transforms import Rotation
from .utils import q2r

__all__ = [
    "ADAPTER_CONVENTIONS",
    "ActionSpace",
    "DecodedAction",
    "apply_pose_delta",
    "decode_action",
    "rot6d_to_matrix",
]

ADAPTER_CONVENTIONS: dict[str, str] = {
    "position_unit": "metre",
    "angle_unit": "radian",
    "quaternion_order_default": "wxyz",
    "quaternion_order_ros": "xyzw",
    "delta_base_translation": "robot_base_frame",
    "delta_ee_translation": "end_effector_frame_at_prediction_time",
    "delta_anchor": "caller_supplied_pose_at_prediction_time",
    "absolute_pose": "task_frame_used_by_IK.step",
    "relative_pose": "tracked_frame_expressed_in_reference_frame",
    "rot6d": "first_two_columns_of_rotation_matrix",
    "gripper_open_positive": "0_closed_1_open",
    "gripper_closed_positive": "0_open_1_closed",
}

_MODE_ALIASES = {
    "absolute": ("absolute", None),
    "delta": ("delta", None),
    "delta_base": ("delta", "base"),
    "delta_ee": ("delta", "ee"),
    "relative": ("relative", None),
}
_ROTATIONS = {"rotvec", "rot6d", "quat", "wxyz", "xyzw", "matrix", "none"}
_QUAT_ORDERS = {"wxyz", "xyzw"}
_FRAMES = {"base", "ee"}
_GRIPPERS = {None, "none", "open_positive", "closed_positive"}


def _as_float_vector(value: Any, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != size:
        raise ValueError(f"{name} must have length {size}, got {array.size}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _pose_rt(pose: Any) -> tuple[np.ndarray, np.ndarray]:
    matrix = as_homogeneous(pose)
    return matrix[:3, :3].copy(), matrix[:3, 3].copy()


def _homogeneous(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    matrix[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return matrix


def rot6d_to_matrix(rot6d: Any) -> np.ndarray:
    """Convert a 6D rotation (first two matrix columns) to a 3x3 matrix."""

    values = _as_float_vector(rot6d, 6, "rot6d")
    first = values[:3]
    second = values[3:]
    first_norm = float(np.linalg.norm(first))
    if first_norm < 1e-12:
        raise ValueError("rot6d first column is degenerate")
    basis_x = first / first_norm
    residual = second - basis_x * float(np.dot(basis_x, second))
    residual_norm = float(np.linalg.norm(residual))
    if residual_norm < 1e-12:
        raise ValueError("rot6d second column is degenerate")
    basis_y = residual / residual_norm
    basis_z = np.cross(basis_x, basis_y)
    return np.column_stack((basis_x, basis_y, basis_z))


def _rotation_from_action(
    values: np.ndarray,
    *,
    rotation: str,
    quaternion_order: str,
) -> np.ndarray:
    if rotation == "none":
        return np.eye(3, dtype=float)
    if rotation == "rotvec":
        return np.asarray(Rotation.from_rotvec(values).as_matrix(), dtype=float)
    if rotation == "rot6d":
        return rot6d_to_matrix(values)
    if rotation == "matrix":
        matrix = np.asarray(values, dtype=float).reshape(3, 3)
        return matrix
    order = "wxyz" if rotation == "wxyz" else "xyzw" if rotation == "xyzw" else quaternion_order
    return np.asarray(q2r(values, order=order), dtype=float)


def _rotation_width(rotation: str) -> int:
    if rotation == "none":
        return 0
    if rotation == "rotvec":
        return 3
    if rotation == "rot6d":
        return 6
    if rotation == "matrix":
        return 9
    return 4


def apply_pose_delta(
    base_pose: Any,
    delta_pos: Any,
    delta_rotation: Any,
    *,
    frame: str = "base",
    scale: float = 1.0,
    rotation: str = "quat",
    quaternion_order: str = "wxyz",
) -> np.ndarray:
    """Apply a translation/rotation delta to a pose and return a 4x4 matrix.

    ``frame="base"`` matches the Seer teleop helper: world/base translation
    plus a left-multiplied rotation. ``frame="ee"`` applies the translation in
    the current end-effector frame and right-multiplies the rotation.
    """

    if frame not in _FRAMES:
        raise ValueError(f"frame must be 'base' or 'ee', got {frame!r}")
    current_R, current_t = _pose_rt(base_pose)
    translation = _as_float_vector(delta_pos, 3, "delta_pos")
    if rotation in {"quat", "wxyz", "xyzw"}:
        delta_values = _as_float_vector(delta_rotation, 4, "delta_rotation")
    elif rotation == "rotvec":
        delta_values = _as_float_vector(delta_rotation, 3, "delta_rotation")
    elif rotation == "rot6d":
        delta_values = _as_float_vector(delta_rotation, 6, "delta_rotation")
    elif rotation == "matrix":
        delta_values = np.asarray(delta_rotation, dtype=float).reshape(-1)
    elif rotation == "none":
        delta_values = np.zeros(0, dtype=float)
    else:
        raise ValueError(f"Unsupported rotation encoding {rotation!r}")
    delta_R = _rotation_from_action(
        delta_values, rotation=rotation, quaternion_order=quaternion_order
    )
    scaled = float(scale) * translation
    if frame == "ee":
        next_t = current_t + current_R @ scaled
        next_R = current_R @ delta_R
    else:
        next_t = current_t + scaled
        next_R = delta_R @ current_R
    return _homogeneous(next_R, next_t)


@dataclass
class ActionSpace:
    """Declared layout for one policy or teleop action vector."""

    mode: str = "absolute"
    frame: str = "base"
    rotation: str = "quat"
    quaternion_order: str = "wxyz"
    frames: dict[str, str] = field(default_factory=dict)
    task: str = "ee"
    scale: float = 1.0
    gripper: str | None = None
    reference_frame: str | None = None

    def __post_init__(self) -> None:
        alias = _MODE_ALIASES.get(str(self.mode))
        if alias is None:
            raise ValueError(
                "mode must be one of absolute, delta, delta_base, delta_ee, relative; "
                f"got {self.mode!r}"
            )
        canonical, implied_frame = alias
        self.mode = canonical
        if implied_frame is not None:
            self.frame = implied_frame
        self.frame = str(self.frame)
        if self.frame not in _FRAMES:
            raise ValueError(f"frame must be 'base' or 'ee', got {self.frame!r}")
        self.rotation = str(self.rotation)
        if self.rotation not in _ROTATIONS:
            raise ValueError(f"Unsupported rotation encoding {self.rotation!r}")
        self.quaternion_order = str(self.quaternion_order)
        if self.quaternion_order not in _QUAT_ORDERS:
            raise ValueError("quaternion_order must be 'wxyz' or 'xyzw'")
        if self.gripper in {"none", ""}:
            self.gripper = None
        if self.gripper not in _GRIPPERS:
            raise ValueError("gripper must be None, 'open_positive', or 'closed_positive'")
        self.frames = {str(key): str(value) for key, value in dict(self.frames).items()}
        self.task = str(self.task)
        self.scale = float(self.scale)
        if self.mode == "relative" and not self.reference_frame:
            raise ValueError("relative action spaces require reference_frame")

    @property
    def pose_dim(self) -> int:
        """Length of the pose portion of a packed action vector."""

        if self.mode == "absolute" and self.rotation == "matrix":
            return 16
        return 3 + _rotation_width(self.rotation)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable declaration of this action space."""

        return {
            "mode": self.mode,
            "frame": self.frame,
            "rotation": self.rotation,
            "quaternion_order": self.quaternion_order,
            "frames": dict(self.frames),
            "task": self.task,
            "scale": self.scale,
            "gripper": self.gripper,
            "reference_frame": self.reference_frame,
            "conventions": dict(ADAPTER_CONVENTIONS),
        }


@dataclass
class DecodedAction:
    """Absolute pose targets plus an optional gripper command."""

    targets: dict[str, np.ndarray]
    gripper: float | None = None


def _lookup_current(current: Mapping[str, Any] | None, task: str, space: ActionSpace) -> Any:
    if current is None:
        raise ValueError("delta and relative decoding require current poses")
    if task in current:
        return current[task]
    frame_name = space.frames.get(task)
    if frame_name is not None and frame_name in current:
        return current[frame_name]
    raise KeyError(f"current pose for task {task!r} is missing; pass current={{'{task}': pose}}")


def _decode_absolute_pose(action: Any, space: ActionSpace) -> np.ndarray:
    if isinstance(action, Mapping) or hasattr(action, "homogeneous") or hasattr(action, "rotation"):
        return as_homogeneous(action)
    array = np.asarray(action, dtype=float)
    if array.shape == (4, 4):
        return array.copy()
    flat = array.reshape(-1)
    if space.rotation == "matrix" and flat.size >= 16:
        return flat[:16].reshape(4, 4).copy()
    width = space.pose_dim
    if flat.size < width:
        raise ValueError(f"absolute action needs at least {width} values, got {flat.size}")
    translation = flat[:3]
    rotation = _rotation_from_action(
        flat[3:width], rotation=space.rotation, quaternion_order=space.quaternion_order
    )
    return _homogeneous(rotation, translation)


def _decode_delta_pose(action: Any, current_pose: Any, space: ActionSpace) -> np.ndarray:
    flat = np.asarray(action, dtype=float).reshape(-1)
    width = space.pose_dim
    if flat.size < width:
        raise ValueError(f"delta action needs at least {width} values, got {flat.size}")
    return apply_pose_delta(
        current_pose,
        flat[:3],
        flat[3:width] if width > 3 else np.zeros(0),
        frame=space.frame,
        scale=space.scale,
        rotation=space.rotation,
        quaternion_order=space.quaternion_order,
    )


def _gripper_from_action(action: Any, space: ActionSpace) -> float | None:
    if space.gripper is None:
        return None
    if isinstance(action, Mapping):
        if "gripper" not in action:
            return None
        raw = float(action["gripper"])
    else:
        flat = np.asarray(action, dtype=float).reshape(-1)
        if flat.size <= space.pose_dim:
            return None
        raw = float(flat[space.pose_dim])
    clipped = float(np.clip(raw, 0.0, 1.0))
    if space.gripper == "closed_positive":
        return 1.0 - clipped
    return clipped


def decode_action(
    space: ActionSpace,
    action: Any,
    current: Mapping[str, Any] | None = None,
    *,
    include_gripper: bool = False,
) -> dict[str, np.ndarray] | DecodedAction:
    """Convert a policy or teleop action into ``IK.step`` pose targets.

    ``action`` may be a packed vector, a 4x4 pose, a pose-like object, or a
    mapping keyed by task name. Delta modes require ``current`` poses at the
    prediction-time configuration.
    """

    if not isinstance(space, ActionSpace):
        raise TypeError("space must be an ActionSpace")

    targets: dict[str, np.ndarray] = {}
    if isinstance(action, Mapping):
        pose_items = [(key, value) for key, value in action.items() if key != "gripper"]
        if space.task in action and len(pose_items) == 1:
            items = [(space.task, action[space.task])]
        elif pose_items:
            items = pose_items
        else:
            items = [(space.task, action)]
    else:
        items = [(space.task, action)]

    for task, value in items:
        task_name = str(task)
        if space.mode == "absolute" or space.mode == "relative":
            targets[task_name] = _decode_absolute_pose(value, space)
        else:
            targets[task_name] = _decode_delta_pose(
                value, _lookup_current(current, task_name, space), space
            )

    gripper = _gripper_from_action(action, space)
    if include_gripper:
        return DecodedAction(targets=targets, gripper=gripper)
    return targets
