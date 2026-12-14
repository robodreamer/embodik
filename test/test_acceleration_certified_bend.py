"""The acceleration solver rejects TaskSolveMode.CERTIFIED_BEND instead of treating it as SCALE."""

import numpy as np
import pytest

import embodik as eik


@pytest.fixture
def planar(tmp_path):
    path = tmp_path / "planar.xml"
    path.write_text(
        '<robot name="planar"><link name="base"/><link name="x"/><link name="hand"/>'
        '<joint name="x_joint" type="prismatic"><parent link="base"/><child link="x"/>'
        '<axis xyz="1 0 0"/><limit lower="-2" upper="2" effort="100" velocity="10"/></joint>'
        '<joint name="y_joint" type="prismatic"><parent link="x"/><child link="hand"/>'
        '<axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="100" velocity="10"/></joint>'
        "</robot>"
    )
    robot = eik.RobotModel(str(path), floating_base=False)
    solver = eik.AccelerationSolver(robot)
    task = solver.add_frame_task("hand", "hand", eik.TaskType.FRAME_POSITION)
    task.set_target_pose(np.array([0.3, 0.3, 0.0]), np.eye(3))
    reference = eik.AccelerationTaskReference()
    reference.proportional_gain, reference.derivative_gain = 100.0, 20.0
    solver.set_task_reference("hand", reference)
    options = eik.AccelerationSolveOptions()
    options.acceleration_limits_override = np.ones(2)
    return solver, task, options


def _solve(solver, options):
    return solver.solve(np.zeros(2), np.zeros(2), 0.01, options)


def test_frame_task_in_certified_bend_mode_is_rejected(planar):
    solver, task, options = planar
    task.solve_mode = eik.TaskSolveMode.CERTIFIED_BEND
    result = _solve(solver, options)
    assert result.status == eik.SolverStatus.INVALID_INPUT
    assert "CERTIFIED_BEND" in result.status_message
    assert "'hand'" in result.status_message
    assert np.asarray(result.joint_accelerations).size == 0
    assert task.solve_mode == eik.TaskSolveMode.CERTIFIED_BEND  # the solver does not rewrite it


def test_rejection_is_not_sticky_and_supported_modes_are_unchanged(planar):
    solver, task, options = planar
    task.solve_mode = eik.TaskSolveMode.SCALE
    baseline = _solve(solver, options)
    assert baseline.status == eik.SolverStatus.SUCCESS
    task.solve_mode = eik.TaskSolveMode.CERTIFIED_BEND
    assert _solve(solver, options).status == eik.SolverStatus.INVALID_INPUT
    task.solve_mode = eik.TaskSolveMode.SCALE
    restored = _solve(solver, options)
    assert restored.status == eik.SolverStatus.SUCCESS
    np.testing.assert_array_equal(restored.joint_accelerations, baseline.joint_accelerations)
    assert restored.task_modes_effective == [eik.TaskSolveMode.SCALE]
    for mode in (eik.TaskSolveMode.SCALE_ELASTIC, eik.TaskSolveMode.MIN_ERROR):
        task.solve_mode = mode
        assert _solve(solver, options).status == eik.SolverStatus.SUCCESS
