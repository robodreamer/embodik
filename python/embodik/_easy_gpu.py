"""GPU backend helpers for the additive ``embodik.easy.IK`` facade.

Heavy GPU imports stay lazy. ``backend="gpu"`` fails closed when CUDA or the
GPU WBC stack is missing and never falls back to the CPU solver.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .utils import r2q

GPU_BACKEND_MISSING = (
    "CUDA / GPU WBC support is unavailable. IK(..., backend='gpu') requires an "
    "NVIDIA GPU, Torch with CUDA, Warp, and Newton. It does not fall back to "
    "the CPU solver. Install the GPU stack with `pixi run setup-gpu-wbc`."
)


def normalize_backend(backend: Any) -> str:
    """Return ``'cpu'`` or ``'gpu'``. Values are case-insensitive."""

    if not isinstance(backend, str):
        raise ValueError(
            "backend must be the string 'cpu' or 'gpu' (case-insensitive); "
            f"got {type(backend).__name__}"
        )
    value = backend.strip().lower()
    if value not in {"cpu", "gpu"}:
        raise ValueError("backend must be 'cpu' or 'gpu' (case-insensitive); " f"got {backend!r}")
    return value


def require_gpu_wbc() -> tuple[Any, Any]:
    """Import the GPU WBC stack or raise a fail-closed error.

    Returns ``(torch, GpuWbcMultiFrameSolver)``. Missing packages raise
    ``ImportError``; a present stack without CUDA raises ``RuntimeError``.
    """

    try:
        import torch
    except ImportError as exc:
        raise ImportError(GPU_BACKEND_MISSING) from exc
    try:
        from embodik.gpu.wbc import GpuWbcMultiFrameSolver
    except ImportError as exc:
        raise ImportError(GPU_BACKEND_MISSING) from exc
    if not bool(torch.cuda.is_available()):
        raise RuntimeError(GPU_BACKEND_MISSING)
    return torch, GpuWbcMultiFrameSolver


def default_gpu_solver_factory(
    urdf_path: Path,
    cache_dir: Path,
    **options: Any,
) -> Any:
    """Construct ``GpuWbcMultiFrameSolver.from_robot`` after a fail-closed check."""

    _torch, solver_cls = require_gpu_wbc()
    return solver_cls.from_robot(urdf_path, cache_dir, **options)


def active_configuration_indices(robot: Any) -> tuple[int, ...]:
    """Return configuration indices for GPU WBC scalar active joints."""

    from embodik.gpu.wbc.solver import derive_supported_active_joint_names

    names = derive_supported_active_joint_names(robot)
    return tuple(int(robot.get_joint_config_index(name)) for name in names)


def gather_active_configuration(
    q: np.ndarray,
    indices: Sequence[int],
) -> np.ndarray:
    """Gather full-model ``q`` into the GPU active-joint subset.

    ``q`` may be ``(nq,)`` or ``(batch, nq)``. The result keeps that rank.
    """

    array = np.asarray(q, dtype=float)
    index = np.asarray(tuple(indices), dtype=int)
    if array.ndim == 1:
        return array[index].copy()
    if array.ndim == 2:
        return array[:, index].copy()
    raise ValueError(f"configuration must have shape (nq,) or (batch, nq); got {array.shape}")


def scatter_active_configuration(
    q: np.ndarray,
    active: np.ndarray,
    indices: Sequence[int],
) -> np.ndarray:
    """Write an active-joint solution back into a copy of the full configuration."""

    result = np.asarray(q, dtype=float).copy()
    values = np.asarray(active, dtype=float)
    index = np.asarray(tuple(indices), dtype=int)
    if result.ndim == 1:
        result[index] = values.reshape(-1)
        return result
    if result.ndim == 2:
        result[:, index] = values.reshape(result.shape[0], -1)
        return result
    raise ValueError(f"configuration must have shape (nq,) or (batch, nq); got {result.shape}")


def as_offset_matrix(offset: Any | None) -> np.ndarray:
    """Convert an optional local-frame offset to a 4x4 matrix."""

    if offset is None:
        return np.eye(4, dtype=float)
    from .easy import as_homogeneous

    return as_homogeneous(offset)


def apply_local_offset(target: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Map a TCP/target pose to the tracked model-frame pose.

    ``offset`` is ``T_frame_tcp``. The returned pose is ``T_target * offset^{-1}``.
    """

    matrix = np.asarray(target, dtype=float).reshape(4, 4)
    local = np.asarray(offset, dtype=float).reshape(4, 4)
    if np.allclose(local, np.eye(4)):
        return matrix.copy()
    return matrix @ np.linalg.inv(local)


def homogeneous_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Pack a 4x4 pose as position plus a WXYZ quaternion."""

    pose = np.asarray(matrix, dtype=float).reshape(4, 4)
    quat = np.asarray(r2q(pose[:3, :3]), dtype=np.float32)
    return np.concatenate((pose[:3, 3].astype(np.float32), quat))


def pose_batch_wxyz(value: Any, batch_size: int) -> np.ndarray:
    """Convert a pose or pose batch to ``(batch, 7)`` WXYZ rows."""

    from .easy import as_homogeneous

    array = None
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        array = None

    rows: list[np.ndarray] = []
    if array is not None and array.shape == (batch_size, 4, 4):
        rows = [homogeneous_to_wxyz(array[i]) for i in range(batch_size)]
    elif array is not None and array.shape == (batch_size, 7):
        rows = [np.asarray(array[i], dtype=np.float32).reshape(7) for i in range(batch_size)]
    elif array is not None and array.ndim == 3 and array.shape[-2:] == (4, 4):
        raise ValueError(
            f"batched pose targets must have shape ({batch_size}, 4, 4); got {array.shape}"
        )
    elif array is not None and array.ndim == 2 and array.shape[-1] == 7:
        raise ValueError(
            f"batched WXYZ targets must have shape ({batch_size}, 7); got {array.shape}"
        )
    else:
        packed = homogeneous_to_wxyz(as_homogeneous(value))
        rows = [packed.copy() for _ in range(batch_size)]
    return np.stack(rows, axis=0)


def apply_offset_to_wxyz_batch(targets: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Apply a local-frame offset to each WXYZ row."""

    if np.allclose(offset, np.eye(4)):
        return np.asarray(targets, dtype=np.float32)
    packed = []
    for row in np.asarray(targets, dtype=float):
        matrix = np.eye(4, dtype=float)
        matrix[:3, 3] = row[:3]
        # Reconstruct rotation from WXYZ via the existing pose helper.
        from .utils import q2r

        matrix[:3, :3] = q2r(row[3:])
        packed.append(homogeneous_to_wxyz(apply_local_offset(matrix, offset)))
    return np.stack(packed, axis=0)


def configuration_batch(q: Any, nq: int, batch_size: int) -> tuple[np.ndarray, bool]:
    """Normalize ``q`` to ``(batch, nq)``. Returns ``(batch_q, squeezed)``."""

    array = np.asarray(q, dtype=float)
    if array.ndim == 1:
        if array.size != nq:
            raise ValueError(f"configuration length {array.size} does not match robot nq={nq}")
        if batch_size != 1:
            raise ValueError(
                f"configuration shape (nq,) requires batch_size=1; GPU batch_size is {batch_size}. "
                "Pass q with shape (batch, nq) for batched solves."
            )
        return array.reshape(1, nq), True
    if array.ndim == 2:
        if array.shape[1] != nq:
            raise ValueError(
                f"batched configuration width {array.shape[1]} does not match robot nq={nq}"
            )
        if array.shape[0] != batch_size:
            raise ValueError(
                f"batched configuration has {array.shape[0]} rows; GPU batch_size is {batch_size}"
            )
        return array.copy(), False
    raise ValueError(f"configuration must have shape (nq,) or (batch, nq); got {array.shape}")


def to_device_array(solver: Any, values: np.ndarray) -> Any:
    """Move a host array onto the solver device when Torch CUDA is available."""

    host = np.asarray(values, dtype=np.float32)
    torch_mod = getattr(solver, "_torch", None)
    if torch_mod is None:
        return host
    device = getattr(getattr(solver, "_solver", None), "device", None)
    if device is None:
        label = str(getattr(solver, "device_label", "cuda"))
        device = label
    return torch_mod.as_tensor(host, device=device, dtype=torch_mod.float32)


def host_array(value: Any) -> np.ndarray:
    """Copy a tensor or array to a host NumPy array."""

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def reject_gpu_cpu_only(option: str, detail: str) -> None:
    """Raise an actionable error for a CPU-only option on the GPU backend."""

    raise ValueError(
        f"IK(..., backend='gpu') does not support {option}. {detail} "
        "Use backend='cpu' for this option, or omit it on the GPU backend."
    )


@dataclass
class GpuFrameTask:
    """Registered GPU frame slot used by the convenience facade."""

    name: str
    frame_name: str
    reference_frame: str | None
    task_dimension: int
    position_gain: float
    orientation_gain: float
    offset: np.ndarray
    priority: int = 0
    weight: float = 1.0


@dataclass
class GpuPostureTask:
    """Registered GPU posture regularization."""

    name: str
    q_ref: np.ndarray
    weight: float
    priority: int
    controlled_joints: tuple[int, ...] | None = None


@dataclass
class GpuCollisionConfig:
    """Collision pairs forwarded to the GPU WBC solver."""

    min_distance: float
    include_pairs: tuple[tuple[str, str], ...]
    max_constraints: int


@dataclass
class GpuEasyState:
    """Mutable GPU-side state for ``IK(..., backend='gpu')``."""

    robot: Any
    dt: float
    batch_size: int
    cache_dir: Path
    solver_factory: Any
    frames: list[GpuFrameTask] = field(default_factory=list)
    posture: GpuPostureTask | None = None
    collision: GpuCollisionConfig | None = None
    solver: Any | None = None
    built: bool = False

    def task_map(self) -> dict[str, Any]:
        mapping: dict[str, Any] = {task.name: task for task in self.frames}
        if self.posture is not None:
            mapping[self.posture.name] = self.posture
        return mapping

    def ensure_solver(self) -> Any:
        if self.solver is not None:
            return self.solver
        if not self.frames:
            raise ValueError(
                "IK(..., backend='gpu') requires at least one frame task before step()"
            )
        if bool(getattr(self.robot, "is_floating_base", False)):
            reject_gpu_cpu_only(
                "floating-base models",
                "The convenience GPU backend currently wraps the fixed-base "
                "GpuWbcMultiFrameSolver.",
            )

        frame_names = tuple(task.frame_name for task in self.frames)
        if len(set(frame_names)) != len(frame_names):
            raise ValueError(
                "IK(..., backend='gpu') requires unique tracked frame names; " f"got {frame_names}"
            )

        urdf_path = Path(str(getattr(self.robot, "urdf_path")))
        default_configuration = np.asarray(self.robot.neutral_configuration(), dtype=float).reshape(
            -1
        )
        options: dict[str, Any] = {
            "robot": self.robot,
            "robot_name": "easy",
            "frames": frame_names,
            "frame_task_dimensions": tuple(task.task_dimension for task in self.frames),
            "frame_reference_names": tuple(task.reference_frame for task in self.frames),
            "frame_position_gains": tuple(task.position_gain for task in self.frames),
            "frame_orientation_gains": tuple(task.orientation_gain for task in self.frames),
            "default_configuration": default_configuration,
            "solver_backend": "warp_srinv",
            "batch_size": int(self.batch_size),
            "iterations": 2,
            "dt": float(self.dt),
        }
        if self.posture is not None:
            indices = active_configuration_indices(self.robot)
            options["posture_target_configuration"] = tuple(
                float(v) for v in gather_active_configuration(self.posture.q_ref, indices)
            )
            options["posture_weights"] = (float(self.posture.weight),) * len(indices)
        if self.collision is not None:
            options["collision_pairs"] = self.collision.include_pairs
            options["collision_min_distance_m"] = float(self.collision.min_distance)
            options["collision_max_constraints"] = int(self.collision.max_constraints)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.solver = self.solver_factory(urdf_path, self.cache_dir, **options)
        self.built = True
        return self.solver

    def solver_indices(self, solver: Any) -> tuple[int, ...]:
        indices = getattr(solver, "active_configuration_indices", None)
        if indices is None:
            return active_configuration_indices(self.robot)
        return tuple(int(i) for i in indices)

    def pack_targets(self, targets: Mapping[str, Any], batch_size: int) -> np.ndarray:
        known = self.task_map()
        rows = []
        missing = [task.name for task in self.frames if task.name not in targets]
        if missing:
            raise ValueError(
                "IK.step(..., backend='gpu') requires a target for every frame task; "
                f"missing: {', '.join(missing)}"
            )
        extra = [name for name in targets if name not in known]
        if extra:
            raise ValueError(
                "IK.step target names must match registered GPU tasks; "
                f"unknown: {', '.join(extra)}"
            )
        for task in self.frames:
            packed = pose_batch_wxyz(targets[task.name], batch_size)
            packed = apply_offset_to_wxyz_batch(packed, task.offset)
            rows.append(packed)
        if self.posture is not None and self.posture.name in targets:
            self.posture.q_ref = np.asarray(targets[self.posture.name], dtype=float).reshape(-1)
        stacked = np.stack(rows, axis=1)
        return stacked.astype(np.float32)

    def step(
        self,
        q: Any,
        targets: Mapping[str, Any],
        options: Any | None,
    ) -> tuple[np.ndarray, bool, Any, Any]:
        if options is not None:
            reject_gpu_cpu_only(
                "CPU PositionStepOptions",
                "Pass options=None and configure GPU gains on .frame() / .posture().",
            )
        solver = self.ensure_solver()
        nq = int(self.robot.nq)
        batch_q, squeezed = configuration_batch(q, nq, int(self.batch_size))
        indices = self.solver_indices(solver)
        active = gather_active_configuration(batch_q, indices)
        packed = self.pack_targets(targets, int(self.batch_size))
        if (
            self.posture is not None
            and self.posture.name in targets
            and hasattr(solver, "configure_runtime")
        ):
            solver.configure_runtime(
                posture_target_configuration=tuple(
                    float(v) for v in gather_active_configuration(self.posture.q_ref, indices)
                )
            )

        q_device = to_device_array(solver, active.astype(np.float32))
        target_device = to_device_array(solver, packed)
        raw = solver.solve_device_batch(q_device, target_device)
        fallback_used = bool(getattr(raw, "fallback_used", False))
        actual_device = str(getattr(raw, "actual_device", getattr(solver, "device_label", "")))
        if fallback_used or (actual_device and not actual_device.startswith("cuda")):
            raise RuntimeError(
                "GPU attribution contract failed; refusing CPU fallback. "
                f"fallback_used={fallback_used}, actual_device={actual_device!r}."
            )

        solved_active = host_array(raw.q_solution)
        world_status = host_array(getattr(raw, "world_status", np.zeros(self.batch_size)))
        success_code = int(getattr(solver, "WORLD_STATUS_SUCCESS", 0))
        accepted_mask = world_status.reshape(-1) == success_code
        q_next = batch_q.copy()
        scattered = scatter_active_configuration(batch_q, solved_active, indices)
        q_next[accepted_mask] = scattered[accepted_mask]
        accepted = bool(np.all(accepted_mask))
        status: Any = world_status.reshape(-1)
        if squeezed:
            return q_next.reshape(-1), bool(accepted_mask[0]), status[0], raw
        return q_next, accepted, status, raw
