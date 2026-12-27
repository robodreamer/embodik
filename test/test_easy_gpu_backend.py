"""Tests for the unified CPU/GPU ``embodik.easy.IK`` backend facade."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

import embodik
from embodik.easy import IK


def _write_two_link_urdf() -> str:
    urdf_content = """<?xml version="1.0"?>
<robot name="two_link">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <origin xyz="0 0 0"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  <link name="link1">
    <inertial>
      <mass value="0.5"/>
      <origin xyz="0 0 0.05"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="100"/>
  </joint>
  <link name="end_effector">
    <inertial>
      <mass value="0.2"/>
      <origin xyz="0 0 0"/>
      <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/>
    </inertial>
  </link>
  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="end_effector"/>
    <origin xyz="0.2 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="100"/>
  </joint>
</robot>
"""
    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".urdf", delete=False)
    handle.write(urdf_content)
    handle.close()
    return handle.name


def _pose_matrix(robot, frame_name: str, delta: np.ndarray | None = None) -> np.ndarray:
    pose = robot.get_frame_pose(frame_name)
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = np.asarray(pose.rotation, dtype=float)
    matrix[:3, 3] = np.asarray(pose.translation, dtype=float)
    if delta is not None:
        matrix[:3, 3] = matrix[:3, 3] + np.asarray(delta, dtype=float)
    return matrix


def _cuda_gpu_wbc_available() -> bool:
    try:
        import torch

        from embodik.gpu.wbc import GpuWbcMultiFrameSolver  # noqa: F401
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


class FakeGpuSolver:
    """CPU-only stand-in that records the arrays the facade sends to GPU WBC."""

    WORLD_STATUS_SUCCESS = 0

    def __init__(
        self,
        urdf_path,
        cache_dir,
        *,
        active_configuration_indices: tuple[int, ...] | None = None,
        **options,
    ) -> None:
        self.urdf_path = urdf_path
        self.cache_dir = cache_dir
        self.options = options
        self.frames = tuple(options["frames"])
        self.frame_reference_names = tuple(options["frame_reference_names"])
        robot = options["robot"]
        if active_configuration_indices is None:
            active_configuration_indices = tuple(range(int(robot.nq)))
        self.active_configuration_indices = tuple(active_configuration_indices)
        self.batch_size = int(options["batch_size"])
        self.device_label = "cuda:0"
        self.last_q = None
        self.last_target = None
        self.runtime_updates: list[dict] = []

    def configure_runtime(self, **options) -> None:
        self.runtime_updates.append(options)

    def solve_device_batch(self, q, target):
        self.last_q = np.asarray(q, dtype=np.float32)
        self.last_target = np.asarray(target, dtype=np.float32)
        q_solution = self.last_q + 0.05
        status = np.zeros((self.last_q.shape[0],), dtype=np.int8)
        return SimpleNamespace(
            q_solution=q_solution,
            world_status=status,
            fallback_used=False,
            actual_device="cuda:0",
        )


def _fake_factory(active_indices: tuple[int, ...] | None = None):
    created: list[FakeGpuSolver] = []

    def factory(urdf_path, cache_dir, **options):
        solver = FakeGpuSolver(
            urdf_path,
            cache_dir,
            active_configuration_indices=active_indices,
            **options,
        )
        created.append(solver)
        return solver

    factory.created = created  # type: ignore[attr-defined]
    return factory


@pytest.fixture
def two_link_urdf():
    path = _write_two_link_urdf()
    yield path
    os.unlink(path)


class TestCpuBackendDefault:
    def test_default_backend_is_cpu_and_matches_raw_solver(self, two_link_urdf):
        robot_easy = embodik.load_robot(two_link_urdf)
        robot_raw = embodik.RobotModel(two_link_urdf, floating_base=False)
        q = np.array([0.1, -0.2], dtype=float)
        robot_easy.update_configuration(q)
        robot_raw.update_configuration(q)
        target = _pose_matrix(robot_raw, "end_effector", delta=np.array([0.02, 0.0, 0.01]))

        ik = embodik.IK(robot_easy, dt=0.02).frame(
            "ee", "end_effector", position_gain=8.0, orientation_gain=8.0
        )
        assert ik.backend == "cpu"
        raw = embodik.KinematicsSolver(robot_raw)
        raw.dt = 0.02
        frame = raw.add_frame_task("ee", "end_effector")
        frame.priority = 0
        frame.weight = 1.0
        raw_result = raw.solve_position_step(
            q,
            [embodik.TaskTarget("ee", target, 8.0, 8.0)],
            embodik.PositionStepOptions(),
        )
        easy_result = ik.step(q, {"ee": target})
        np.testing.assert_allclose(easy_result.raw.q_solution, raw_result.q_solution, atol=1e-12)

    def test_explicit_cpu_backend_is_case_insensitive(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        ik = IK(robot, backend="CPU")
        assert ik.backend == "cpu"
        assert isinstance(ik.solver, embodik.KinematicsSolver)


class TestBackendValidation:
    def test_invalid_backend_raises_value_error(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        with pytest.raises(ValueError, match="backend must be 'cpu' or 'gpu'"):
            IK(robot, backend="tpu")
        with pytest.raises(ValueError, match="backend must be 'cpu' or 'gpu'"):
            IK(robot, backend="auto")
        with pytest.raises(ValueError, match="backend must be"):
            IK(robot, backend=1)  # type: ignore[arg-type]


class TestGpuFailClosed:
    def test_gpu_backend_fails_closed_without_cuda(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        if _cuda_gpu_wbc_available():
            pytest.skip(
                "CUDA / GPU WBC is available; fail-closed path is covered on CPU-only hosts"
            )
        with pytest.raises((ImportError, RuntimeError), match="does not fall back") as exc_info:
            IK(robot, backend="gpu")
        message = str(exc_info.value).lower()
        assert "cuda" in message or "gpu" in message
        assert "cpu" in message

    def test_gpu_backend_case_normalized_still_fails_closed(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        if _cuda_gpu_wbc_available():
            pytest.skip(
                "CUDA / GPU WBC is available; fail-closed path is covered on CPU-only hosts"
            )
        with pytest.raises((ImportError, RuntimeError), match="backend='gpu'"):
            IK(robot, backend="GPU")


class TestGpuFacadeMock:
    def test_active_joint_gather_scatter(self, two_link_urdf, tmp_path):
        robot = embodik.load_robot(two_link_urdf)
        factory = _fake_factory(active_indices=(1,))
        ik = IK(
            robot,
            backend="gpu",
            cache_dir=tmp_path / "cache",
            gpu_solver_factory=factory,
        ).frame("ee", "end_effector")
        q = np.array([0.3, -0.4], dtype=float)
        target = _pose_matrix(robot, "end_effector")
        result = ik.step(q, {"ee": target})
        solver = factory.created[0]
        np.testing.assert_allclose(solver.last_q.reshape(-1), np.array([-0.4], dtype=np.float32))
        np.testing.assert_allclose(result.q, np.array([0.3, -0.35], dtype=float), atol=1e-6)
        assert result.accepted is True

    def test_frame_offset_is_applied_to_targets(self, two_link_urdf, tmp_path):
        robot = embodik.load_robot(two_link_urdf)
        factory = _fake_factory()
        offset = np.eye(4, dtype=float)
        offset[0, 3] = 0.1
        ik = IK(
            robot,
            backend="gpu",
            cache_dir=tmp_path / "cache",
            gpu_solver_factory=factory,
        ).frame("ee", "end_effector", offset=offset)
        target = np.eye(4, dtype=float)
        ik.step(np.zeros(robot.nq), {"ee": target})
        packed = factory.created[0].last_target.reshape(7)
        np.testing.assert_allclose(packed[:3], np.array([-0.1, 0.0, 0.0]), atol=1e-6)
        np.testing.assert_allclose(packed[3:], np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-6)

    def test_relative_frame_and_reference_frame_wiring(self, two_link_urdf, tmp_path):
        robot = embodik.load_robot(two_link_urdf)
        factory = _fake_factory()
        ik = (
            IK(
                robot,
                backend="gpu",
                cache_dir=tmp_path / "cache",
                gpu_solver_factory=factory,
            )
            .frame("base", "link1")
            .relative_frame("tool", "link1", "end_effector")
        )
        q = np.zeros(robot.nq)
        relative = np.eye(4, dtype=float)
        ik.step(q, {"base": _pose_matrix(robot, "link1"), "tool": relative})
        solver = factory.created[0]
        assert solver.frames == ("link1", "end_effector")
        assert solver.frame_reference_names == (None, "link1")
        assert solver.last_target.shape == (1, 2, 7)

        factory_ref = _fake_factory()
        ik_ref = IK(
            robot,
            backend="gpu",
            cache_dir=tmp_path / "cache-ref",
            gpu_solver_factory=factory_ref,
        ).frame("tool", "end_effector", reference_frame="link1")
        ik_ref.step(q, {"tool": relative})
        assert factory_ref.created[0].frame_reference_names == ("link1",)

    def test_dict_target_packing_and_batch_shapes(self, two_link_urdf, tmp_path):
        robot = embodik.load_robot(two_link_urdf)
        factory = _fake_factory()
        ik = (
            IK(
                robot,
                dt=0.02,
                backend="gpu",
                batch_size=2,
                cache_dir=tmp_path / "cache",
                gpu_solver_factory=factory,
            )
            .frame("ee", "end_effector", position_gain=4.0, orientation_gain=2.0)
            .posture(q_ref=np.zeros(robot.nq), weight=0.2)
        )
        q = np.array([[0.1, -0.2], [0.0, 0.3]], dtype=float)
        targets = np.stack([np.eye(4), np.eye(4)], axis=0)
        targets[1, 2, 3] = 0.25
        result = ik.step(q, {"ee": targets, "posture": np.zeros(robot.nq)})
        solver = factory.created[0]
        assert solver.last_q.shape == (2, robot.nq)
        assert solver.last_target.shape == (2, 1, 7)
        np.testing.assert_allclose(solver.last_target[1, 0, 2], 0.25, atol=1e-6)
        assert solver.options["frame_position_gains"] == (4.0,)
        assert solver.options["frame_orientation_gains"] == (2.0,)
        assert solver.options["dt"] == pytest.approx(0.02)
        assert solver.options["batch_size"] == 2
        assert "posture_target_configuration" in solver.options
        assert result.q.shape == (2, robot.nq)
        assert result.accepted is True

        with pytest.raises(ValueError, match="batch_size"):
            ik.step(q[0], {"ee": np.eye(4)})

    def test_rejects_unsupported_cpu_only_options(self, two_link_urdf, tmp_path):
        robot = embodik.load_robot(two_link_urdf)
        factory = _fake_factory()
        ik = IK(
            robot,
            backend="gpu",
            cache_dir=tmp_path / "cache",
            gpu_solver_factory=factory,
        ).frame("ee", "end_effector")
        with pytest.raises(ValueError, match="certified_bend"):
            ik.certified_bend(epsilon=0.1, duration=1.0, total_budget=1.0, horizon=1.0)
        with pytest.raises(ValueError, match="include_pairs"):
            ik.avoid_collisions(min_distance=0.02)
        with pytest.raises(ValueError, match="controlled_joints"):
            ik.posture(controlled_joints=[0])
        with pytest.raises(ValueError, match="priority"):
            ik.frame("other", "link1", priority=1)
        with pytest.raises(ValueError, match="PositionStepOptions"):
            ik.step(np.zeros(robot.nq), {"ee": np.eye(4)}, options=embodik.PositionStepOptions())

    def test_gpu_refuses_cpu_fallback_attribution(self, two_link_urdf, tmp_path):
        robot = embodik.load_robot(two_link_urdf)

        class FallbackSolver(FakeGpuSolver):
            def solve_device_batch(self, q, target):
                result = super().solve_device_batch(q, target)
                result.fallback_used = True
                result.actual_device = "cpu"
                return result

        def factory(urdf_path, cache_dir, **options):
            return FallbackSolver(urdf_path, cache_dir, **options)

        ik = IK(
            robot,
            backend="gpu",
            cache_dir=tmp_path / "cache",
            gpu_solver_factory=factory,
        ).frame("ee", "end_effector")
        with pytest.raises(RuntimeError, match="refusing CPU fallback"):
            ik.step(np.zeros(robot.nq), {"ee": np.eye(4)})


class TestLiveGpuParity:
    def test_live_gpu_backend_steps_without_cpu_fallback(self, tmp_path):
        if not _cuda_gpu_wbc_available():
            pytest.skip("CUDA / GPU WBC is unavailable")
        pytest.importorskip("robot_descriptions.panda_description")
        robot = embodik.load_robot("panda")
        q = np.asarray(robot.home_configuration(), dtype=float)
        robot.update_configuration(q)
        target = _pose_matrix(robot, "panda_hand", delta=np.array([0.01, 0.0, 0.0]))
        ik = IK(
            robot,
            dt=0.02,
            backend="gpu",
            cache_dir=tmp_path / "gpu-wbc-cache",
        ).frame("ee", "panda_hand", position_gain=8.0, orientation_gain=4.0)
        result = ik.step(q, {"ee": target})
        assert result.q.shape == q.shape
        assert result.raw is not None
        actual_device = str(getattr(result.raw, "actual_device", ik.solver.device_label))
        assert actual_device.startswith("cuda")
        assert not bool(getattr(result.raw, "fallback_used", False))
