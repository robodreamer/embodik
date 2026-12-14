"""Tests for the experimental TaskSolveMode.CERTIFIED_BEND position-step mode."""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

import embodik as eik

_START_Q = np.array([0.7, 0.15], dtype=float)
_GOAL = np.array([0.7, 0.0, -0.15], dtype=float)
_MIN_DISTANCE = 0.01


def _write_board_stage_urdf(tmp_path, *, board: bool = True, x_lower: float = -0.5):
    """XZ stage whose tool starts above a thin board with the goal beneath it."""
    board_xml = (
        """
          <link name="board">
            <collision><geometry><box size="0.55 0.4 0.02"/></geometry></collision>
          </link>
          <joint name="board_mount" type="fixed">
            <parent link="base"/><child link="board"/><origin xyz="0.725 0 0"/>
          </joint>"""
        if board
        else ""
    )
    urdf = textwrap.dedent(f"""
        <robot name="board_stage">
          <link name="base"/>
          {board_xml}
          <link name="x_stage"/>
          <link name="tool">
            <collision><geometry><sphere radius="0.03"/></geometry></collision>
          </link>
          <joint name="slide_x" type="prismatic">
            <parent link="base"/><child link="x_stage"/><axis xyz="1 0 0"/>
            <limit lower="{x_lower}" upper="1.5" effort="10" velocity="2"/>
          </joint>
          <joint name="slide_z" type="prismatic">
            <parent link="x_stage"/><child link="tool"/><axis xyz="0 0 1"/>
            <limit lower="-0.5" upper="0.5" effort="10" velocity="2"/>
          </joint>
        </robot>
        """).strip()
    path = tmp_path / f"board_stage_{int(board)}_{x_lower:+.2f}.urdf"
    path.write_text(urdf)
    return path


def _make_solver(tmp_path, *, board: bool = True, x_lower: float = -0.5):
    robot = eik.RobotModel(
        str(_write_board_stage_urdf(tmp_path, board=board, x_lower=x_lower)),
        floating_base=False,
    )
    robot.update_configuration(_START_Q)
    solver = eik.KinematicsSolver(robot)
    solver.dt = 0.02
    solver.enable_position_limits(True)
    solver.enable_velocity_limits(True)
    task = solver.add_frame_task("tool", "tool", eik.TaskType.FRAME_POSITION)
    pairs = list(robot.get_collision_pair_names())
    if pairs:
        solver.configure_collision_constraint(min_distance=_MIN_DISTANCE, include_pairs=pairs)
    return robot, solver, task


def _options(mode, *, epsilon=0.2, duration=3.0, total_budget=1.0, horizon=3.0):
    options = eik.PositionStepOptions()
    options.max_steps = 1
    options.dt = 0.02
    options.position_gain = 10.0
    options.orientation_gain = 0.0
    options.max_linear_speed = 1.0
    options.primary_solve_mode = mode
    options.bend_epsilon = epsilon
    options.bend_duration = duration
    options.bend_total_budget = total_budget
    options.bend_horizon = horizon
    return options


def _goal_pose():
    pose = np.eye(4)
    pose[:3, 3] = _GOAL
    return pose


def _rollout(solver, options, ticks, on_tick=None):
    q = _START_Q.copy()
    trace = []
    results = []
    for k in range(ticks):
        if on_tick is not None:
            on_tick(k, options)
        result = solver.solve_position_step(q, _goal_pose(), "tool", options)
        q = np.asarray(result.q_solution, dtype=float).copy()
        trace.append(q)
        results.append(result)
    return np.asarray(trace), results


def _tool_error(robot, q):
    robot.update_configuration(q)
    return float(np.linalg.norm(robot.get_frame_pose("tool").translation - _GOAL))


def test_enum_and_bindings_round_trip(tmp_path):
    assert eik.TaskSolveMode.CERTIFIED_BEND.value == 3
    _, solver, task = _make_solver(tmp_path)
    task.solve_mode = eik.TaskSolveMode.CERTIFIED_BEND
    task.bend_epsilon = 0.1
    task.bend_duration = 2.0
    task.bend_total_budget = 0.5
    task.bend_horizon = 1.5
    assert task.solve_mode == eik.TaskSolveMode.CERTIFIED_BEND
    assert (task.bend_epsilon, task.bend_duration) == (0.1, 2.0)
    assert (task.bend_total_budget, task.bend_horizon) == (0.5, 1.5)
    task.bend_epsilon = -1.0
    assert task.bend_epsilon == 0.0
    assert solver.certified_bend_enabled() is False
    task.bend_epsilon = 0.1
    assert solver.certified_bend_enabled() is True

    options = eik.PositionStepOptions()
    assert options.bend_epsilon == 0.0
    assert options.bend_total_budget == 0.0
    task.solve_mode = eik.TaskSolveMode.SCALE
    assert solver.certified_bend_enabled() is False
    result = solver.solve_position_step(
        _START_Q, _goal_pose(), "tool", _options(eik.TaskSolveMode.SCALE)
    )
    assert result.certified_bend_enabled is False
    assert result.certified_bend_active is False
    assert result.certified_bend_candidates_evaluated == 0
    assert result.certified_bend_abort_reason == ""
    assert solver.certified_bend_max_delta() == 0.0
    assert solver.certified_bend_is_expanded() is False
    assert solver.certified_bend_budget_used() == 0.0
    solver.reset_certified_bend()


def test_zero_budget_is_bit_identical_to_scale(tmp_path):
    _, scale_solver, _ = _make_solver(tmp_path)
    scale_q, _ = _rollout(scale_solver, _options(eik.TaskSolveMode.SCALE), 120)
    _, bend_solver, bend_task = _make_solver(tmp_path)
    bend_q, bend_results = _rollout(
        bend_solver,
        _options(
            eik.TaskSolveMode.CERTIFIED_BEND,
            epsilon=0.0,
            duration=0.0,
            total_budget=0.0,
        ),
        120,
    )
    assert np.array_equal(scale_q, bend_q)
    assert not any(r.certified_bend_enabled for r in bend_results)
    assert bend_task.solve_mode == eik.TaskSolveMode.CERTIFIED_BEND


def test_uncertified_budget_is_bit_identical_to_scale(tmp_path):
    """Rollouts that never certify must leave the trajectory untouched."""
    _, scale_solver, _ = _make_solver(tmp_path)
    scale_q, _ = _rollout(scale_solver, _options(eik.TaskSolveMode.SCALE), 120)
    _, bend_solver, _ = _make_solver(tmp_path)
    bend_q, bend_results = _rollout(
        bend_solver, _options(eik.TaskSolveMode.CERTIFIED_BEND, epsilon=0.02), 120
    )
    assert any(r.certified_bend_candidates_evaluated > 0 for r in bend_results)
    assert not any(r.certified_bend_certificate_ok for r in bend_results)
    assert np.array_equal(scale_q, bend_q)


def test_free_space_budget_is_bit_identical_to_scale(tmp_path):
    _, scale_solver, _ = _make_solver(tmp_path, board=False)
    scale_q, _ = _rollout(scale_solver, _options(eik.TaskSolveMode.SCALE), 60)
    _, bend_solver, _ = _make_solver(tmp_path, board=False)
    bend_q, _ = _rollout(bend_solver, _options(eik.TaskSolveMode.CERTIFIED_BEND), 60)
    assert np.array_equal(scale_q, bend_q)


def test_solve_velocity_treats_certified_bend_as_scale(tmp_path):
    _, scale_solver, scale_task = _make_solver(tmp_path)
    _, bend_solver, bend_task = _make_solver(tmp_path)
    scale_task.set_target_position(_GOAL)
    bend_task.set_target_position(_GOAL)
    bend_task.solve_mode = eik.TaskSolveMode.CERTIFIED_BEND
    bend_task.bend_epsilon = bend_task.bend_duration = 1.0
    bend_task.bend_total_budget = 1.0
    scale_result = scale_solver.solve_velocity(_START_Q, apply_limits=True)
    bend_result = bend_solver.solve_velocity(_START_Q, apply_limits=True)
    assert np.array_equal(np.asarray(scale_result.solution), np.asarray(bend_result.solution))
    assert bend_task.solve_mode == eik.TaskSolveMode.CERTIFIED_BEND


def test_scale_stalls_and_certified_bend_reaches_goal_within_epsilon(tmp_path):
    robot, scale_solver, _ = _make_solver(tmp_path)
    scale_q, _ = _rollout(scale_solver, _options(eik.TaskSolveMode.SCALE), 200)
    assert _tool_error(robot, scale_q[-1]) > 0.15

    epsilon = 0.2
    robot, solver, _ = _make_solver(tmp_path)
    trace, results = _rollout(
        solver, _options(eik.TaskSolveMode.CERTIFIED_BEND, epsilon=epsilon), 200
    )
    commits = [k for k, r in enumerate(results) if r.certified_bend_certificate_ok]
    assert commits, "expected a certified bend on the stalled board scene"
    anchor = _tool_error(robot, trace[commits[0]])
    errors = np.array([_tool_error(robot, q) for q in trace])
    assert np.max(errors[commits[0] :] - anchor) <= epsilon + 1e-9
    assert all(r.certified_bend_delta <= epsilon + 1e-12 for r in results)
    assert not any(r.certified_bend_aborted for r in results)
    assert errors[-1] < 5e-3
    assert solver.certified_bend_budget_used() <= 1.0


def test_hard_constraints_never_relaxed(tmp_path):
    x_lower = 0.38
    robot, solver, _ = _make_solver(tmp_path, x_lower=x_lower)
    trace, results = _rollout(solver, _options(eik.TaskSolveMode.CERTIFIED_BEND), 200)
    assert any(r.certified_bend_certificate_ok for r in results)
    assert np.all(trace[:, 0] >= x_lower - 1e-9)
    clearances = [solver.evaluate_min_collision_distance(q) for q in trace]
    assert min(clearances) >= _MIN_DISTANCE - 1e-6
    assert _tool_error(robot, trace[-1]) < 5e-3


@pytest.mark.parametrize("reason", ["budget", "epsilon"])
def test_monitor_aborts_bend(tmp_path, reason):
    robot, solver, _ = _make_solver(tmp_path)
    state = {"committed": None}

    def tighten(k, options):
        if state["committed"] is not None and k == state["committed"] + 5:
            if reason == "budget":
                options.bend_total_budget = solver.certified_bend_budget_used() + 1e-9
            else:
                options.bend_epsilon = 1e-4

    q = _START_Q.copy()
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND)
    aborted = []
    for k in range(120):
        tighten(k, options)
        result = solver.solve_position_step(q, _goal_pose(), "tool", options)
        q = np.asarray(result.q_solution, dtype=float)
        if result.certified_bend_certificate_ok and state["committed"] is None:
            state["committed"] = k
        if result.certified_bend_aborted:
            aborted.append((k, result.certified_bend_abort_reason))
            assert result.certified_bend_active is False
            assert solver.certified_bend_is_expanded() is False
            break
    assert state["committed"] is not None
    assert aborted and aborted[0][1] == reason
    assert solver.certified_bend_budget_used() <= options.bend_total_budget + 1e-12
    assert solver.evaluate_min_collision_distance(q) >= _MIN_DISTANCE - 1e-6


def test_composes_with_elastic_band(tmp_path):
    robot, solver, task = _make_solver(tmp_path)
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND)
    options.elastic_band = True
    trace, results = _rollout(solver, options, 200)
    assert all(r.certified_bend_delta <= options.bend_epsilon + 1e-12 for r in results)
    clearances = [solver.evaluate_min_collision_distance(q) for q in trace]
    assert min(clearances) >= _MIN_DISTANCE - 1e-6
    assert task.solve_mode == eik.TaskSolveMode.CERTIFIED_BEND
    assert _tool_error(robot, trace[-1]) < 5e-3
