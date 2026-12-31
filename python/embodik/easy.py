"""Convenience helpers for loading robots and stepping prioritized IK.

This module is an additive Python layer over ``RobotModel`` and
``KinematicsSolver``. Existing solver defaults and class APIs are unchanged.
``IK(..., backend="gpu")`` is an explicit opt-in that fails closed when CUDA
or GPU WBC support is missing.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._easy_gpu import (
    GpuCollisionConfig,
    GpuEasyState,
    GpuFrameTask,
    GpuPostureTask,
    apply_local_offset,
    as_offset_matrix,
    default_gpu_solver_factory,
    normalize_backend,
    reject_gpu_cpu_only,
    require_gpu_wbc,
)
from .utils import q2r

__all__ = [
    "IK",
    "StepResult",
    "home_configuration",
    "load_robot",
    "pack_task_targets",
    "pose",
]

_ROBOT_DESCRIPTIONS_HINT = (
    "Loading a robot by description name requires the optional "
    "'robot_descriptions' package. Install it with "
    "`pip install robot_descriptions` or `pip install embodik[descriptions]`."
)

# Short aliases used by the public examples, plus the robot_descriptions module names.
_DESCRIPTION_ALIASES: dict[str, str] = {
    "panda": "panda_description",
    "panda_description": "panda_description",
    "iiwa": "iiwa14_description",
    "iiwa14": "iiwa14_description",
    "iiwa14_description": "iiwa14_description",
}

# Home postures from the example presets. Extra trailing joints (for example
# Panda finger joints) are filled from the model's neutral configuration.
_HOME_CONFIGURATIONS: dict[str, np.ndarray] = {
    "panda_description": np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=float),
    "iiwa14_description": np.array([0.0, 0.7854, 0.0, -1.5708, 0.0, 0.7854, 0.0], dtype=float),
}

_LOADED_ROBOT_CLASS: type[Any] | None = None


def _native() -> Any:
    from . import _embodik_impl as native

    return native


def _as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _looks_like_path(name_or_path: str | Path) -> bool:
    if isinstance(name_or_path, Path):
        return True
    text = str(name_or_path)
    if not text:
        return False
    suffix = Path(text).suffix.lower()
    return (
        suffix in {".urdf", ".xacro", ".xml"} or "/" in text or "\\" in text or Path(text).exists()
    )


def _canonical_description_name(name: str) -> str:
    key = name.strip()
    return _DESCRIPTION_ALIASES.get(key, _DESCRIPTION_ALIASES.get(key.lower(), key))


def _resolve_description_urdf(description_name: str) -> Path:
    try:
        module = importlib.import_module(f"robot_descriptions.{description_name}")
    except ImportError as exc:
        raise ImportError(
            f"Could not import robot description '{description_name}'. {_ROBOT_DESCRIPTIONS_HINT}"
        ) from exc

    urdf_path = getattr(module, "URDF_PATH", None)
    if urdf_path is None:
        raise ValueError(
            f"Robot description '{description_name}' does not expose URDF_PATH. "
            "Pass a URDF file path instead."
        )
    path = Path(str(urdf_path))
    if not path.exists():
        raise FileNotFoundError(
            f"URDF file from robot_descriptions not found: {path}. "
            "Try clearing the robot_descriptions cache and loading again."
        )
    return path


def _fit_home_configuration(robot: Any, home: np.ndarray | None) -> np.ndarray:
    neutral = _as_float_array(robot.neutral_configuration()).reshape(-1)
    if home is None:
        return neutral.copy()
    home_q = _as_float_array(home).reshape(-1)
    if home_q.size == neutral.size:
        return home_q.copy()
    if home_q.size < neutral.size:
        fitted = neutral.copy()
        fitted[: home_q.size] = home_q
        return fitted
    raise ValueError(
        f"Home configuration length {home_q.size} does not match robot nq={neutral.size}"
    )


def _loaded_robot_class() -> type[Any]:
    """Return a RobotModel subclass that adds ``home_configuration()``.

    Nanobind ``RobotModel`` instances reject extra attributes, so a thin Python
    subclass is the compatible way to attach the helper. Instances remain
    ``RobotModel`` objects and can be passed to ``KinematicsSolver``.
    """

    global _LOADED_ROBOT_CLASS
    if _LOADED_ROBOT_CLASS is not None:
        return _LOADED_ROBOT_CLASS

    native = _native()

    class LoadedRobot(native.RobotModel):
        def __init__(
            self,
            urdf_path: str,
            *args: Any,
            home_q: np.ndarray | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(urdf_path, *args, **kwargs)
            fitted = _fit_home_configuration(self, home_q)
            self._easy_home_configuration = fitted

        def home_configuration(self) -> np.ndarray:
            stored = getattr(self, "_easy_home_configuration", None)
            if stored is None:
                return _as_float_array(self.neutral_configuration()).reshape(-1)
            return np.asarray(stored, dtype=float).reshape(-1).copy()

    LoadedRobot.__name__ = "RobotModel"
    LoadedRobot.__qualname__ = "RobotModel"
    _LOADED_ROBOT_CLASS = LoadedRobot
    return LoadedRobot


def home_configuration(robot: Any) -> np.ndarray:
    """Return the preset home configuration for ``robot``, or neutral if unknown."""

    method = getattr(robot, "home_configuration", None)
    if callable(method):
        return _as_float_array(method()).reshape(-1)
    return _as_float_array(robot.neutral_configuration()).reshape(-1)


def load_robot(
    name_or_path: str | Path,
    *,
    floating_base: bool = False,
    actuated_joint_names: Sequence[str] | None = None,
    home: np.ndarray | Sequence[float] | None = None,
) -> Any:
    """Load a ``RobotModel`` from a URDF path or a ``robot_descriptions`` name.

    Parameters
    ----------
    name_or_path:
        Filesystem path to a URDF/XACRO file, or a description name such as
        ``"panda_description"`` / ``"panda"``.
    floating_base:
        Forwarded to ``RobotModel``.
    actuated_joint_names:
        Optional reduced-model joint list forwarded to ``RobotModel``.
    home:
        Optional explicit home configuration. When omitted, a known preset is
        used for recognized description names; otherwise ``neutral_configuration()``.

    Returns
    -------
    RobotModel
        A ``RobotModel`` subclass instance. ``isinstance(robot, RobotModel)`` is
        true, ``KinematicsSolver(robot)`` continues to work, and
        ``robot.home_configuration()`` returns the preset or neutral posture.
    """

    description_name: str | None = None
    if _looks_like_path(name_or_path):
        urdf_path = Path(name_or_path)
        if not urdf_path.exists():
            raise FileNotFoundError(f"URDF file not found: {urdf_path}")
    else:
        description_name = _canonical_description_name(str(name_or_path))
        urdf_path = _resolve_description_urdf(description_name)

    loaded_cls = _loaded_robot_class()
    preset = None if description_name is None else _HOME_CONFIGURATIONS.get(description_name)
    home_q = None if home is None else _as_float_array(home).reshape(-1)
    if home_q is None and preset is not None:
        home_q = preset
    if actuated_joint_names is None:
        return loaded_cls(str(urdf_path), floating_base, home_q=home_q)
    return loaded_cls(
        str(urdf_path),
        list(actuated_joint_names),
        floating_base,
        home_q=home_q,
    )


def _homogeneous_from_rotation_translation(rotation: Any, translation: Any) -> np.ndarray:
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = _as_float_array(rotation).reshape(3, 3)
    matrix[:3, 3] = _as_float_array(translation).reshape(3)
    return matrix


def as_homogeneous(target: Any) -> np.ndarray:
    """Convert a pose-like target to a 4x4 homogeneous matrix."""

    native = _native()
    if isinstance(target, native.TaskTarget):
        return _as_float_array(target.target_pose).reshape(4, 4)

    if hasattr(target, "homogeneous") and callable(target.homogeneous):
        return _as_float_array(target.homogeneous()).reshape(4, 4)
    if hasattr(target, "A"):
        homogeneous = target.A
        if callable(homogeneous):
            homogeneous = homogeneous()
        array = _as_float_array(homogeneous)
        if array.shape == (4, 4):
            return array

    if hasattr(target, "rotation") and hasattr(target, "translation"):
        return _homogeneous_from_rotation_translation(target.rotation, target.translation)
    if hasattr(target, "R") and hasattr(target, "t"):
        return _homogeneous_from_rotation_translation(target.R, target.t)

    # Duck-typed Viser transform controls expose .position and .wxyz.
    if hasattr(target, "position") and hasattr(target, "wxyz"):
        return _homogeneous_from_rotation_translation(q2r(target.wxyz), target.position)

    if isinstance(target, (tuple, list)) and len(target) == 2:
        position, wxyz = target
        position_array = _as_float_array(position).reshape(-1)
        wxyz_array = _as_float_array(wxyz).reshape(-1)
        if position_array.size == 3 and wxyz_array.size == 4:
            return _homogeneous_from_rotation_translation(q2r(wxyz_array), position_array)

    array = _as_float_array(target)
    if array.shape == (4, 4):
        return array
    if array.size == 3:
        matrix = np.eye(4, dtype=float)
        matrix[:3, 3] = array.reshape(3)
        return matrix
    raise TypeError(
        "Unsupported pose target. Expected a Viser control (.position/.wxyz), "
        "SE3/Rt, 4x4 matrix, (position, wxyz), TaskTarget, or a 3-vector position."
    )


def pose(
    target: Any,
    *extra: Any,
    task_name: str | None = None,
    position_gain: float = 1.0,
    orientation_gain: float = 1.0,
) -> Any:
    """Pack a pose-like target as a 4x4 matrix, or as a ``TaskTarget``.

    ``pose(target)`` returns a homogeneous matrix. ``pose(position, wxyz)`` is
    accepted as a shorthand for the ``(position, wxyz)`` pair. Passing
    ``task_name=`` returns a ``TaskTarget`` ready for ``solve_position_step``.
    """

    if extra:
        if len(extra) != 1:
            raise TypeError("pose() accepts pose(target) or pose(position, wxyz)")
        target = (target, extra[0])

    matrix = as_homogeneous(target)
    if task_name is None:
        return matrix
    native = _native()
    return native.TaskTarget(task_name, matrix, float(position_gain), float(orientation_gain))


def pack_task_targets(
    targets: Mapping[str, Any],
    *,
    position_gain: float = 1.0,
    orientation_gain: float = 1.0,
) -> list[Any]:
    """Convert a ``{task_name: target}`` mapping into ``TaskTarget`` objects."""

    native = _native()
    packed: list[Any] = []
    for name, value in targets.items():
        if isinstance(value, native.TaskTarget):
            target = native.TaskTarget(
                str(name),
                _as_float_array(value.target_pose).reshape(4, 4),
                float(value.position_gain),
                float(value.orientation_gain),
            )
            packed.append(target)
            continue
        packed.append(
            native.TaskTarget(
                str(name),
                as_homogeneous(value),
                float(position_gain),
                float(orientation_gain),
            )
        )
    return packed


def _is_configuration_vector(value: Any) -> bool:
    if isinstance(value, (str, bytes, Mapping)):
        return False
    if hasattr(value, "position") and hasattr(value, "wxyz"):
        return False
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return False
    return array.ndim == 1 and array.size not in {0, 3, 4}


@dataclass
class StepResult:
    """Outcome of one convenience-layer IK step."""

    q: np.ndarray
    accepted: bool
    status: Any
    raw: Any
    solver: Any | None = None
    robot: Any | None = None
    task_names: tuple[str, ...] | None = None

    def report(self) -> Any:
        """Return a JSON-serializable ``S0Status`` for this step.

        A successful solve is not a motion or hardware certificate.
        """

        from .status import build_s0_status

        return build_s0_status(
            self,
            solver=self.solver,
            robot=self.robot,
            task_names=self.task_names,
        )


class IK:
    """Fluent builder around ``KinematicsSolver`` or the GPU WBC solver.

    ``backend`` defaults to ``"cpu"`` and keeps the existing CPU behavior.
    Pass ``backend="gpu"`` to use ``GpuWbcMultiFrameSolver``. The value is
    case-insensitive. GPU mode fails closed when CUDA or GPU WBC support is
    missing and never falls back to the CPU solver.
    """

    def __init__(
        self,
        robot: Any,
        dt: float = 0.01,
        *,
        backend: str = "cpu",
        batch_size: int = 1,
        cache_dir: str | Path | None = None,
        gpu_solver_factory: Any | None = None,
    ) -> None:
        self.robot = robot
        self.backend = normalize_backend(backend)
        self._task_order: list[str] = []
        self._position_gains: dict[str, float] = {}
        self._orientation_gains: dict[str, float] = {}
        self._certified_bend_options: Any | None = None
        self._frame_offsets: dict[str, np.ndarray] = {}
        self._gpu: GpuEasyState | None = None

        if self.backend == "cpu":
            if int(batch_size) != 1:
                raise ValueError(
                    "batch_size is a GPU backend option. Use IK(..., backend='gpu', "
                    "batch_size=N) for batched solves."
                )
            if cache_dir is not None:
                raise ValueError(
                    "cache_dir is a GPU backend option. Use IK(..., backend='gpu', "
                    "cache_dir=...) when constructing a GPU solver."
                )
            if gpu_solver_factory is not None:
                raise ValueError(
                    "gpu_solver_factory is a GPU backend option. Use "
                    "IK(..., backend='gpu') to select the GPU solver."
                )
            native = _native()
            self.solver = native.KinematicsSolver(robot)
            self.solver.dt = float(dt)
            return

        if int(batch_size) < 1:
            raise ValueError("batch_size must be a positive integer")
        if gpu_solver_factory is None:
            require_gpu_wbc()
            factory = default_gpu_solver_factory
        else:
            factory = gpu_solver_factory
        self._gpu = GpuEasyState(
            robot=robot,
            dt=float(dt),
            batch_size=int(batch_size),
            cache_dir=Path("build/gpu-wbc-cache") if cache_dir is None else Path(cache_dir),
            solver_factory=factory,
        )
        self.solver = None

    @classmethod
    def from_spec(
        cls,
        robot: Any,
        spec: Any,
    ) -> IK:
        """Build an ``IK`` instance from a validated TaskSpec.

        Existing constructor defaults are unchanged. ``spec`` may be a mapping,
        JSON path, or ``TaskSpec``.
        """

        from .task_spec import apply_task_spec

        built = apply_task_spec(robot, spec)
        if not isinstance(built, cls):
            raise TypeError("TaskSpec builder returned an unexpected IK type")
        return built

    @property
    def tasks(self) -> dict[str, Any]:
        """Registered tasks keyed by name."""

        if self._gpu is not None:
            if self._gpu.solver is not None:
                self.solver = self._gpu.solver
            return self._gpu.task_map()
        mapping: dict[str, Any] = {}
        for task in self.solver.tasks:
            mapping[str(task.name)] = task
        return mapping

    def _remember_task(
        self,
        task: Any,
        *,
        position_gain: float | None = None,
        orientation_gain: float | None = None,
    ) -> None:
        name = str(task.name)
        if name not in self._task_order:
            self._task_order.append(name)
        if position_gain is not None:
            self._position_gains[name] = float(position_gain)
        if orientation_gain is not None:
            self._orientation_gains[name] = float(orientation_gain)

    def frame(
        self,
        name: str,
        frame_name: str | None = None,
        *,
        task_type: Any | None = None,
        priority: int = 0,
        weight: float = 1.0,
        position_gain: float = 1.0,
        orientation_gain: float = 1.0,
        offset: Any | None = None,
        reference_frame: str | None = None,
    ) -> IK:
        """Register a frame pose or position task and return ``self``.

        ``offset`` is an optional local TCP transform ``T_frame_tcp``. ``step``
        targets then refer to that offset frame. ``reference_frame`` tracks the
        pose of ``frame_name`` relative to that model frame, matching GPU
        ``frame_reference_names`` and CPU relative-frame conventions.
        """

        native = _native()
        if frame_name is None:
            frame_name = name
        if task_type is None:
            task_type = native.TaskType.FRAME_POSE
        offset_matrix = as_offset_matrix(offset)
        if reference_frame is not None and str(reference_frame) == str(frame_name):
            raise ValueError("reference_frame cannot equal the tracked frame")

        if self._gpu is not None:
            if self._gpu.built:
                raise ValueError(
                    "GPU IK tasks are fixed after the first step(); register every "
                    "frame before calling step()."
                )
            if int(priority) != 0:
                reject_gpu_cpu_only(
                    "non-zero frame priority",
                    "GPU WBC convenience tasks are primary pose slots.",
                )
            dimension = 3 if task_type == native.TaskType.FRAME_POSITION else 6
            if task_type not in {native.TaskType.FRAME_POSE, native.TaskType.FRAME_POSITION}:
                reject_gpu_cpu_only(
                    f"task_type={task_type!r}",
                    "GPU WBC convenience frames support FRAME_POSE and FRAME_POSITION.",
                )
            record = GpuFrameTask(
                name=str(name),
                frame_name=str(frame_name),
                reference_frame=None if reference_frame is None else str(reference_frame),
                task_dimension=int(dimension),
                position_gain=float(position_gain),
                orientation_gain=float(orientation_gain),
                offset=offset_matrix,
                priority=int(priority),
                weight=float(weight),
            )
            self._gpu.frames.append(record)
            self._remember_task(
                record, position_gain=position_gain, orientation_gain=orientation_gain
            )
            self._frame_offsets[str(name)] = offset_matrix
            return self

        if reference_frame is None:
            task = self.solver.add_frame_task(name, frame_name, task_type)
        else:
            if task_type != native.TaskType.FRAME_POSE:
                raise ValueError(
                    "reference_frame currently requires a FRAME_POSE task on the CPU backend"
                )
            task = self.solver.add_relative_frame_task(name, str(reference_frame), frame_name)
        task.priority = int(priority)
        task.weight = float(weight)
        self._remember_task(task, position_gain=position_gain, orientation_gain=orientation_gain)
        self._frame_offsets[str(name)] = offset_matrix
        return self

    def posture(
        self,
        name: str = "posture",
        *,
        q_ref: np.ndarray | Sequence[float] | None = None,
        weight: float = 0.1,
        priority: int = 10,
        controlled_joints: Sequence[int] | None = None,
    ) -> IK:
        """Register a posture regularization task and return ``self``."""

        if q_ref is None:
            q_ref = home_configuration(self.robot)
        q_ref_array = _as_float_array(q_ref).reshape(-1)
        if self._gpu is not None:
            if self._gpu.built:
                raise ValueError(
                    "GPU IK tasks are fixed after the first step(); register posture "
                    "before calling step()."
                )
            if controlled_joints is not None:
                reject_gpu_cpu_only(
                    "posture controlled_joints",
                    "GPU posture regularization uses the solver active-joint set.",
                )
            record = GpuPostureTask(
                name=str(name),
                q_ref=q_ref_array,
                weight=float(weight),
                priority=int(priority),
            )
            self._gpu.posture = record
            self._remember_task(record)
            return self

        if controlled_joints is None:
            task = self.solver.add_posture_task(name)
        else:
            task = self.solver.add_posture_task(name, list(controlled_joints))
        task.priority = int(priority)
        task.weight = float(weight)
        task.set_target_configuration(q_ref_array)
        self._remember_task(task)
        return self

    def relative_frame(
        self,
        name: str,
        frame_a: str,
        frame_b: str,
        *,
        priority: int = 0,
        weight: float = 1.0,
        position_gain: float = 1.0,
        orientation_gain: float = 1.0,
    ) -> IK:
        """Register a relative-frame task and return ``self``."""

        if self._gpu is not None:
            return self.frame(
                name,
                frame_b,
                priority=priority,
                weight=weight,
                position_gain=position_gain,
                orientation_gain=orientation_gain,
                reference_frame=frame_a,
            )

        task = self.solver.add_relative_frame_task(name, frame_a, frame_b)
        task.priority = int(priority)
        task.weight = float(weight)
        self._remember_task(task, position_gain=position_gain, orientation_gain=orientation_gain)
        return self

    def avoid_collisions(
        self,
        min_distance: float = 0.05,
        *,
        include_pairs: Sequence[tuple[str, str]] | None = None,
        exclude_pairs: Sequence[tuple[str, str]] | None = None,
        nearest_points_all_pairs: bool = True,
        max_constraints: int = 1,
    ) -> IK:
        """Enable collision avoidance using the existing solver API."""

        if self._gpu is not None:
            if exclude_pairs:
                reject_gpu_cpu_only(
                    "exclude_pairs",
                    "Pass the GPU collision pairs explicitly through include_pairs.",
                )
            if not include_pairs:
                reject_gpu_cpu_only(
                    "automatic collision-pair discovery",
                    "Pass include_pairs=[(geom_a, geom_b), ...] for GPU collision.",
                )
            if not nearest_points_all_pairs:
                reject_gpu_cpu_only(
                    "nearest_points_all_pairs=False",
                    "GPU collision uses the solver's default pair query.",
                )
            self._gpu.collision = GpuCollisionConfig(
                min_distance=float(min_distance),
                include_pairs=tuple((str(a), str(b)) for a, b in include_pairs),
                max_constraints=int(max_constraints),
            )
            return self

        self.solver.configure_collision_constraint(
            float(min_distance),
            list(include_pairs or []),
            list(exclude_pairs or []),
            bool(nearest_points_all_pairs),
            int(max_constraints),
        )
        return self

    def certified_bend(
        self,
        *,
        epsilon: float,
        duration: float,
        total_budget: float,
        horizon: float,
        task: str | None = None,
    ) -> IK:
        """Opt in to experimental CERTIFIED_BEND. All budgets must be > 0."""

        if self._gpu is not None:
            reject_gpu_cpu_only(
                "certified_bend",
                "CERTIFIED_BEND is a CPU solve_position_step mode.",
            )

        params = {
            "epsilon": float(epsilon),
            "duration": float(duration),
            "total_budget": float(total_budget),
            "horizon": float(horizon),
        }
        non_positive = [name for name, value in params.items() if not value > 0.0]
        if non_positive:
            raise ValueError(
                "certified_bend requires strictly positive epsilon, duration, "
                f"total_budget, and horizon; non-positive: {', '.join(non_positive)}"
            )

        native = _native()
        options = native.PositionStepOptions()
        options.primary_solve_mode = native.TaskSolveMode.CERTIFIED_BEND
        options.bend_epsilon = params["epsilon"]
        options.bend_duration = params["duration"]
        options.bend_total_budget = params["total_budget"]
        options.bend_horizon = params["horizon"]
        self._certified_bend_options = options

        targets = [task] if task is not None else list(self.tasks)
        if not targets:
            raise ValueError("certified_bend requires at least one registered task")
        for task_name in targets:
            registered = self.solver.get_task(task_name)
            registered.solve_mode = native.TaskSolveMode.CERTIFIED_BEND
            registered.bend_epsilon = params["epsilon"]
            registered.bend_duration = params["duration"]
            registered.bend_total_budget = params["total_budget"]
            registered.bend_horizon = params["horizon"]
        return self

    def _gains_for(self, name: str) -> tuple[float, float]:
        return (
            self._position_gains.get(name, 1.0),
            self._orientation_gains.get(name, 1.0),
        )

    def _pack_step_targets(self, targets: Mapping[str, Any]) -> list[Any]:
        native = _native()
        packed: list[Any] = []
        known = self.tasks
        for name, value in targets.items():
            task = known.get(name)
            if isinstance(value, native.TaskTarget):
                offset = self._frame_offsets.get(str(name))
                if offset is None or np.allclose(offset, np.eye(4)):
                    packed.append(value)
                    continue
                packed.append(
                    native.TaskTarget(
                        str(name),
                        apply_local_offset(
                            _as_float_array(value.target_pose).reshape(4, 4), offset
                        ),
                        float(value.position_gain),
                        float(value.orientation_gain),
                    )
                )
                continue
            task_type = None if task is None else task.get_type()
            if task is not None and task_type == native.TaskType.POSTURE:
                task.set_target_configuration(_as_float_array(value).reshape(-1))
                continue
            if (
                task is not None
                and _is_configuration_vector(value)
                and hasattr(task, "set_target_configuration")
            ):
                task.set_target_configuration(_as_float_array(value).reshape(-1))
                continue
            position_gain, orientation_gain = self._gains_for(name)
            target_pose = as_homogeneous(value)
            offset = self._frame_offsets.get(str(name))
            if offset is not None:
                target_pose = apply_local_offset(target_pose, offset)
            packed.append(
                native.TaskTarget(
                    str(name),
                    target_pose,
                    position_gain,
                    orientation_gain,
                )
            )
        if not packed:
            raise ValueError(
                "IK.step requires at least one pose, relative-frame, or TaskTarget entry"
            )
        return packed

    def step(
        self,
        q: np.ndarray | Sequence[float],
        targets: Mapping[str, Any],
        options: Any | None = None,
    ) -> StepResult:
        """Run one IK step and hold ``q`` when the status is not accepted.

        CPU mode calls ``solve_position_step``. GPU mode accepts ``q`` with
        shape ``(nq,)`` or ``(batch, nq)`` and dict targets keyed by task name.
        """

        if self._gpu is not None:
            q_next, accepted, status, raw = self._gpu.step(q, targets, options)
            self.solver = self._gpu.solver
            return StepResult(
                q=q_next,
                accepted=accepted,
                status=status,
                raw=raw,
                solver=self.solver,
                robot=self.robot,
                task_names=tuple(self._task_order),
            )

        native = _native()
        q_current = _as_float_array(q).reshape(-1)
        packed = self._pack_step_targets(targets)
        step_options = options
        if step_options is None:
            if self._certified_bend_options is not None:
                step_options = self._certified_bend_options
            else:
                step_options = native.PositionStepOptions()
        raw = self.solver.solve_position_step(q_current, packed, step_options)
        accepted = raw.status == native.SolverStatus.SUCCESS
        if accepted:
            q_next = _as_float_array(raw.q_solution).reshape(-1).copy()
        else:
            q_next = q_current.copy()
        return StepResult(
            q=q_next,
            accepted=accepted,
            status=raw.status,
            raw=raw,
            solver=self.solver,
            robot=self.robot,
            task_names=tuple(self._task_order),
        )
