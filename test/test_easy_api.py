"""Tests for the additive embodik.easy convenience layer."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_ects import create_dual_arm_urdf

import embodik
from embodik.easy import home_configuration, pack_task_targets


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


def _write_collision_urdf(tmp_path: Path) -> Path:
    urdf_path = tmp_path / "prismatic_collision.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="prismatic_collision">
  <link name="world"/>
  <link name="obstacle">
    <collision>
      <geometry><sphere radius="0.05"/></geometry>
    </collision>
  </link>
  <joint name="obstacle_fixed" type="fixed">
    <parent link="world"/>
    <child link="obstacle"/>
  </joint>
  <link name="moving">
    <collision>
      <geometry><sphere radius="0.05"/></geometry>
    </collision>
  </link>
  <joint name="moving_slide" type="prismatic">
    <parent link="world"/>
    <child link="moving"/>
    <origin xyz="0.16 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.2" upper="0.2" effort="100" velocity="1"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    return urdf_path


def _pose_matrix(robot, frame_name: str, delta: np.ndarray | None = None) -> np.ndarray:
    pose = robot.get_frame_pose(frame_name)
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = np.asarray(pose.rotation, dtype=float)
    matrix[:3, 3] = np.asarray(pose.translation, dtype=float)
    if delta is not None:
        matrix[:3, 3] = matrix[:3, 3] + np.asarray(delta, dtype=float)
    return matrix


@pytest.fixture
def two_link_urdf():
    path = _write_two_link_urdf()
    yield path
    os.unlink(path)


class TestTopLevelExports:
    def test_top_level_convenience_exports(self):
        assert embodik.IK is embodik.easy.IK
        assert embodik.load_robot is embodik.easy.load_robot
        assert embodik.pose is embodik.easy.pose
        assert "IK" in embodik.__all__
        assert "load_robot" in embodik.__all__
        assert "pose" in embodik.__all__


class TestLoadRobot:
    def test_load_robot_from_urdf_path(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        assert isinstance(robot, embodik.RobotModel)
        solver = embodik.KinematicsSolver(robot)
        assert solver.robot.nq == robot.nq
        q_home = home_configuration(robot)
        np.testing.assert_allclose(q_home, robot.neutral_configuration())
        np.testing.assert_allclose(robot.home_configuration(), q_home)

    def test_load_robot_from_path_object(self, two_link_urdf):
        robot = embodik.load_robot(Path(two_link_urdf), floating_base=False)
        assert isinstance(robot, embodik.RobotModel)
        assert robot.nq == 2

    def test_load_robot_missing_robot_descriptions(self, monkeypatch):
        import embodik.easy as easy

        real_import_module = easy.importlib.import_module

        def _blocked_import_module(name, package=None):
            if name == "robot_descriptions" or name.startswith("robot_descriptions."):
                raise ImportError("blocked for test")
            return real_import_module(name, package)

        monkeypatch.setattr(easy.importlib, "import_module", _blocked_import_module)
        monkeypatch.delitem(sys.modules, "robot_descriptions", raising=False)
        for key in list(sys.modules):
            if key.startswith("robot_descriptions."):
                monkeypatch.delitem(sys.modules, key, raising=False)

        with pytest.raises(ImportError, match="robot_descriptions") as exc_info:
            embodik.load_robot("panda_description")
        message = str(exc_info.value)
        assert "pip install robot_descriptions" in message
        assert "embodik[descriptions]" in message

    def test_load_robot_description_name_when_available(self):
        pytest.importorskip("robot_descriptions.panda_description")
        robot = embodik.load_robot("panda")
        assert isinstance(robot, embodik.RobotModel)
        q_home = home_configuration(robot)
        assert q_home.shape == (robot.nq,)
        assert np.isfinite(q_home).all()


class TestPoseHelper:
    def test_pose_from_matrix_se3_rt_and_tuple(self):
        matrix = np.eye(4, dtype=float)
        matrix[:3, 3] = np.array([0.1, -0.2, 0.3])
        from_matrix = embodik.pose(matrix)
        np.testing.assert_allclose(from_matrix, matrix)

        se3 = embodik.Rt(R=np.eye(3), t=np.array([0.1, -0.2, 0.3]))
        np.testing.assert_allclose(embodik.pose(se3), matrix)
        native_se3 = embodik.SE3.Rt(np.eye(3), np.array([0.1, -0.2, 0.3]))
        np.testing.assert_allclose(embodik.pose(native_se3), matrix)

        wxyz = np.array([1.0, 0.0, 0.0, 0.0])
        from_tuple = embodik.pose((matrix[:3, 3], wxyz))
        np.testing.assert_allclose(from_tuple, matrix)
        from_args = embodik.pose(matrix[:3, 3], wxyz)
        np.testing.assert_allclose(from_args, matrix)

    def test_pose_from_duck_typed_viser_control(self):
        control = SimpleNamespace(
            position=np.array([0.4, 0.5, 0.6]),
            wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        packed = embodik.pose(control)
        expected = np.eye(4, dtype=float)
        expected[:3, 3] = control.position
        np.testing.assert_allclose(packed, expected)

    def test_pose_can_pack_task_target_and_target_dicts(self):
        matrix = np.eye(4, dtype=float)
        matrix[2, 3] = 0.25
        target = embodik.pose(matrix, task_name="ee", position_gain=4.0, orientation_gain=2.0)
        assert isinstance(target, embodik.TaskTarget)
        assert target.task_name == "ee"
        np.testing.assert_allclose(target.target_pose, matrix)
        assert target.position_gain == 4.0
        assert target.orientation_gain == 2.0

        packed = pack_task_targets({"ee": matrix, "other": target})
        assert [item.task_name for item in packed] == ["ee", "other"]
        np.testing.assert_allclose(packed[0].target_pose, matrix)


class TestIKConvenienceLayer:
    def test_frame_and_posture_match_raw_solver(self, two_link_urdf):
        robot_easy = embodik.load_robot(two_link_urdf)
        robot_raw = embodik.RobotModel(two_link_urdf, floating_base=False)
        q = np.array([0.1, -0.2], dtype=float)
        robot_easy.update_configuration(q)
        robot_raw.update_configuration(q)
        target = _pose_matrix(robot_raw, "end_effector", delta=np.array([0.02, 0.0, 0.01]))

        ik = (
            embodik.IK(robot_easy, dt=0.02)
            .frame("ee", "end_effector", position_gain=8.0, orientation_gain=8.0)
            .posture(q_ref=q, weight=0.1, priority=1)
        )
        raw = embodik.KinematicsSolver(robot_raw)
        raw.dt = 0.02
        frame = raw.add_frame_task("ee", "end_effector")
        frame.priority = 0
        frame.weight = 1.0
        posture = raw.add_posture_task("posture")
        posture.priority = 1
        posture.weight = 0.1
        posture.set_target_configuration(q)

        options = embodik.PositionStepOptions()
        raw_result = raw.solve_position_step(
            q,
            [embodik.TaskTarget("ee", target, 8.0, 8.0)],
            options,
        )
        easy_result = ik.step(q, {"ee": target, "posture": q})

        assert "ee" in ik.tasks and "posture" in ik.tasks
        assert easy_result.accepted == (raw_result.status == embodik.SolverStatus.SUCCESS)
        if easy_result.accepted:
            np.testing.assert_allclose(easy_result.q, raw_result.q_solution, atol=1e-12)
        np.testing.assert_allclose(easy_result.raw.q_solution, raw_result.q_solution, atol=1e-12)

    def test_relative_frame_matches_raw_solver(self):
        path = create_dual_arm_urdf()
        try:
            robot_easy = embodik.load_robot(path)
            robot_raw = embodik.RobotModel(path)
            q = np.array([0.3, 0.5, 0.1, -0.3, 0.5, -0.1], dtype=float)
            robot_easy.update_configuration(q)
            robot_raw.update_configuration(q)

            left = _pose_matrix(robot_raw, "left_ee")
            right = _pose_matrix(robot_raw, "right_ee")
            relative = np.linalg.inv(left) @ right

            ik = (
                embodik.IK(robot_easy, dt=0.01)
                .frame("left", "left_ee", priority=0, position_gain=10.0, orientation_gain=10.0)
                .relative_frame(
                    "grasp",
                    "left_ee",
                    "right_ee",
                    priority=0,
                    position_gain=20.0,
                    orientation_gain=20.0,
                )
            )
            raw = embodik.KinematicsSolver(robot_raw)
            raw.dt = 0.01
            left_task = raw.add_frame_task("left", "left_ee")
            left_task.priority = 0
            rel_task = raw.add_relative_frame_task("grasp", "left_ee", "right_ee")
            rel_task.priority = 0

            options = embodik.PositionStepOptions()
            raw_result = raw.solve_position_step(
                q,
                [
                    embodik.TaskTarget("left", left, 10.0, 10.0),
                    embodik.TaskTarget("grasp", relative, 20.0, 20.0),
                ],
                options,
            )
            easy_result = ik.step(q, {"left": left, "grasp": relative})
            np.testing.assert_allclose(
                easy_result.raw.q_solution, raw_result.q_solution, atol=1e-12
            )
        finally:
            os.unlink(path)

    def test_collision_avoidance_matches_raw_solver(self, tmp_path):
        urdf_path = _write_collision_urdf(tmp_path)
        robot_easy = embodik.load_robot(urdf_path)
        robot_raw = embodik.RobotModel(str(urdf_path), floating_base=False)
        q = np.array([0.0], dtype=float)
        target = _pose_matrix(robot_raw, "moving", delta=np.array([-0.04, 0.0, 0.0]))

        ik = (
            embodik.IK(robot_easy, dt=0.02)
            .frame(
                "slide",
                "moving",
                task_type=embodik.TaskType.FRAME_POSITION,
                position_gain=5.0,
                orientation_gain=0.0,
            )
            .avoid_collisions(min_distance=0.03)
        )
        raw = embodik.KinematicsSolver(robot_raw)
        raw.dt = 0.02
        task = raw.add_frame_task("slide", "moving", embodik.TaskType.FRAME_POSITION)
        raw.configure_collision_constraint(0.03)

        options = embodik.PositionStepOptions()
        raw_result = raw.solve_position_step(
            q, [embodik.TaskTarget("slide", target, 5.0, 0.0)], options
        )
        easy_result = ik.step(q, {"slide": target})
        np.testing.assert_allclose(easy_result.raw.q_solution, raw_result.q_solution, atol=1e-12)
        assert raw.get_collision_min_distance() == pytest.approx(0.03)
        assert ik.solver.get_collision_min_distance() == pytest.approx(0.03)

    def test_step_holds_previous_q_when_status_is_not_accepted(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        q = np.array([0.0, 0.0], dtype=float)
        ik = embodik.IK(robot, dt=0.01).frame("ee", "end_effector")
        result = ik.step(q, {"missing_task": np.eye(4)})
        assert result.accepted is False
        assert result.status != embodik.SolverStatus.SUCCESS
        np.testing.assert_allclose(result.q, q)
        assert result.raw is not None

    def test_certified_bend_rejects_non_positive_budgets(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        ik = embodik.IK(robot).frame("ee", "end_effector")
        with pytest.raises(ValueError, match="strictly positive"):
            ik.certified_bend(epsilon=0.0, duration=1.0, total_budget=1.0, horizon=1.0)
        with pytest.raises(ValueError, match="strictly positive"):
            ik.certified_bend(epsilon=0.1, duration=-1.0, total_budget=1.0, horizon=1.0)
        with pytest.raises(ValueError, match="strictly positive"):
            ik.certified_bend(epsilon=0.1, duration=1.0, total_budget=0.0, horizon=1.0)
        with pytest.raises(ValueError, match="strictly positive"):
            ik.certified_bend(epsilon=0.1, duration=1.0, total_budget=1.0, horizon=0.0)

        chained = ik.certified_bend(epsilon=0.2, duration=2.0, total_budget=0.5, horizon=1.5)
        assert chained is ik
        task = ik.tasks["ee"]
        assert task.solve_mode == embodik.TaskSolveMode.CERTIFIED_BEND
        assert task.bend_epsilon == pytest.approx(0.2)
        assert ik.solver.certified_bend_enabled() is True

    def test_fluent_methods_return_self(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        ik = embodik.IK(robot)
        assert ik.frame("ee", "end_effector") is ik
        assert ik.posture() is ik
        assert ik.avoid_collisions(min_distance=0.02) is ik

    def test_default_backend_remains_cpu(self, two_link_urdf):
        robot = embodik.load_robot(two_link_urdf)
        ik = embodik.IK(robot)
        assert ik.backend == "cpu"
        with pytest.raises(ValueError, match="backend must be 'cpu' or 'gpu'"):
            embodik.IK(robot, backend="metal")

    def test_cpu_frame_offset_matches_transformed_target(self, two_link_urdf):
        robot_easy = embodik.load_robot(two_link_urdf)
        robot_raw = embodik.RobotModel(two_link_urdf, floating_base=False)
        q = np.array([0.1, -0.2], dtype=float)
        robot_easy.update_configuration(q)
        robot_raw.update_configuration(q)
        offset = np.eye(4, dtype=float)
        offset[2, 3] = 0.05
        tcp_target = _pose_matrix(robot_raw, "end_effector", delta=np.array([0.01, 0.0, 0.02]))
        frame_target = tcp_target @ np.linalg.inv(offset)

        ik = embodik.IK(robot_easy, dt=0.02).frame(
            "ee",
            "end_effector",
            offset=offset,
            position_gain=8.0,
            orientation_gain=8.0,
        )
        raw = embodik.KinematicsSolver(robot_raw)
        raw.dt = 0.02
        raw.add_frame_task("ee", "end_effector")
        raw_result = raw.solve_position_step(
            q,
            [embodik.TaskTarget("ee", frame_target, 8.0, 8.0)],
            embodik.PositionStepOptions(),
        )
        easy_result = ik.step(q, {"ee": tcp_target})
        np.testing.assert_allclose(easy_result.raw.q_solution, raw_result.q_solution, atol=1e-12)


class TestPackagedExample:
    def test_basic_ik_example_runs(self, capsys):
        from embodik.examples.basic_ik import basic_ik_example

        basic_ik_example()
        captured = capsys.readouterr()
        assert "from_urdf" not in captured.out
        assert "End-effector position" in captured.out
        assert "Accepted: True" in captured.out
