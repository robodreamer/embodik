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
    assert bend_task.solve_mode == eik.TaskSolveMode.SCALE  # the per-call option does not stick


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
    assert task.solve_mode == eik.TaskSolveMode.SCALE  # the per-call option does not stick
    assert _tool_error(robot, trace[-1]) < 5e-3


def _make_solver_with_workers(tmp_path, workers, **config):
    robot, solver, task = _make_solver(tmp_path)
    solver.configure_certified_bend(**config)
    if workers:
        solver.set_certified_bend_workers([_make_solver(tmp_path)[1] for _ in range(workers)])
    assert solver.certified_bend_worker_count() == workers
    return robot, solver


def _bend_trace(tmp_path, workers, ticks=200, **config):
    robot, solver = _make_solver_with_workers(tmp_path, workers, **config)
    trace, results = _rollout(solver, _options(eik.TaskSolveMode.CERTIFIED_BEND), ticks)
    return robot, trace, results


def test_threaded_workers_match_inline_workers_exactly(tmp_path):
    for delay in (0, 15):
        _, threaded, _ = _bend_trace(tmp_path, 3, commit_delay_ticks=delay, parallel=True)
        _, inline, _ = _bend_trace(tmp_path, 3, commit_delay_ticks=delay, parallel=False)
        assert np.array_equal(threaded, inline)


def test_synchronous_workers_reach_goal_like_sequential_search(tmp_path):
    robot, sequential, seq_results = _bend_trace(tmp_path, 0)
    _, workers, worker_results = _bend_trace(tmp_path, 2, parallel=True)
    assert any(r.certified_bend_certificate_ok for r in seq_results)
    assert any(r.certified_bend_certificate_ok for r in worker_results)
    assert _tool_error(robot, workers[-1]) < 5e-3
    assert _tool_error(robot, sequential[-1]) < 5e-3


def test_async_commit_delay_keeps_scale_until_commit(tmp_path):
    delay = 12
    robot, trace, results = _bend_trace(tmp_path, 2, commit_delay_ticks=delay, parallel=True)
    pending = [k for k, r in enumerate(results) if r.certified_bend_search_pending]
    commits = [k for k, r in enumerate(results) if r.certified_bend_certificate_ok]
    assert pending and commits
    assert commits[0] - pending[0] == delay
    assert all(
        not r.certified_bend_active for r in results[: commits[0] + 1]
    ), "SCALE only until the commit tick"
    assert max(r.certified_bend_delta for r in results) <= 0.2 + 1e-12
    assert _tool_error(robot, trace[-1]) < 5e-3
    assert min(solver_clear for solver_clear in _clearances(tmp_path, trace)) >= (
        _MIN_DISTANCE - 1e-6
    )


def _clearances(tmp_path, trace):
    _, solver, _ = _make_solver(tmp_path)
    return [solver.evaluate_min_collision_distance(q) for q in trace]


def test_zero_budget_with_workers_is_bit_identical_to_scale(tmp_path):
    _, scale_solver, _ = _make_solver(tmp_path)
    scale_q, _ = _rollout(scale_solver, _options(eik.TaskSolveMode.SCALE), 80)
    _, solver = _make_solver_with_workers(tmp_path, 2, commit_delay_ticks=5)
    bend_q, _ = _rollout(
        solver,
        _options(
            eik.TaskSolveMode.CERTIFIED_BEND,
            epsilon=0.0,
            duration=0.0,
            total_budget=0.0,
        ),
        80,
    )
    assert np.array_equal(scale_q, bend_q)


def test_resetting_with_pending_search_is_safe(tmp_path):
    _, solver = _make_solver_with_workers(tmp_path, 2, commit_delay_ticks=500, parallel=True)
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = _START_Q.copy()
    pending = False
    for _ in range(80):
        result = solver.solve_position_step(q, _goal_pose(), "tool", options)
        q = np.asarray(result.q_solution, dtype=float)
        pending = pending or result.certified_bend_search_pending
        if pending:
            break
    assert pending
    solver.reset_certified_bend()
    assert solver.certified_bend_is_expanded() is False


def test_nonblocking_commit_never_commits_before_delay_and_reaches_goal(tmp_path):
    import time

    delay = 3
    robot, solver = _make_solver_with_workers(
        tmp_path,
        2,
        commit_delay_ticks=delay,
        parallel=True,
        nonblocking_commit=True,
    )
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND)
    # Paced like a real controller so the worker threads can finish.
    q = _START_Q.copy()
    trace, results = [], []
    for _ in range(600):
        result = solver.solve_position_step(q, _goal_pose(), "tool", options)
        q = np.asarray(result.q_solution, dtype=float).copy()
        trace.append(q)
        results.append(result)
        time.sleep(0.002)
    pending = [k for k, r in enumerate(results) if r.certified_bend_search_pending]
    commits = [k for k, r in enumerate(results) if r.certified_bend_certificate_ok]
    assert pending and commits
    # Never earlier than the delay; later when the rollouts were not done yet.
    assert commits[0] - pending[0] >= delay
    assert all(not r.certified_bend_active for r in results[: commits[0] + 1])
    assert max(r.certified_bend_delta for r in results) <= 0.2 + 1e-12
    assert _tool_error(robot, trace[-1]) < 5e-3
    assert min(_clearances(tmp_path, trace)) >= _MIN_DISTANCE - 1e-6


def test_nonblocking_commit_does_not_wait_for_slow_rollouts(tmp_path):
    import time

    _, seq = _make_solver_with_workers(tmp_path, 0)
    _, seq_results = _rollout(seq, _options(eik.TaskSolveMode.CERTIFIED_BEND), 200)
    search_ms = max(r.certified_bend_search_time_ms for r in seq_results)
    if search_ms < 60.0:
        pytest.skip("search too fast on this machine to separate from step cost")

    _, solver = _make_solver_with_workers(
        tmp_path, 2, commit_delay_ticks=1, parallel=True, nonblocking_commit=True
    )
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = _START_Q.copy()
    worst = 0.0
    for _ in range(200):
        t0 = time.perf_counter()
        result = solver.solve_position_step(q, _goal_pose(), "tool", options)
        worst = max(worst, (time.perf_counter() - t0) * 1e3)
        q = np.asarray(result.q_solution, dtype=float).copy()
    assert worst < 0.5 * search_ms, (worst, search_ms)


@pytest.mark.parametrize("workers", [0, 2])
def test_pruned_search_selects_the_same_detour_as_exhaustive_search(tmp_path, workers):
    traces = []
    for prune in (True, False):
        _, solver = _make_solver_with_workers(
            tmp_path, workers, commit_delay_ticks=0, parallel=bool(workers)
        )
        solver.set_certified_bend_pruning(prune)
        trace, results = _rollout(solver, _options(eik.TaskSolveMode.CERTIFIED_BEND), 200)
        traces.append((trace, [r.certified_bend_certificate_ok for r in results]))
    assert any(traces[0][1]), "a detour must have been committed"
    assert np.array_equal(traces[0][0], traces[1][0])
    assert traces[0][1] == traces[1][1]


def test_plan_priority_only_changes_run_order_not_the_selection(tmp_path):
    traces = []
    for priority in ([], [3, 1, 2]):
        _, solver = _make_solver_with_workers(tmp_path, 0)
        solver.set_certified_bend_plan_priority(priority)
        trace, results = _rollout(solver, _options(eik.TaskSolveMode.CERTIFIED_BEND), 200)
        traces.append(trace)
    assert np.array_equal(traces[0], traces[1])


def test_accept_first_runs_fewer_rollout_steps_and_still_reaches_goal(tmp_path):
    steps = {}
    for accept in (False, True):
        robot, solver = _make_solver_with_workers(tmp_path, 0)
        solver.set_certified_bend_accept_first(accept)
        trace, results = _rollout(solver, _options(eik.TaskSolveMode.CERTIFIED_BEND), 300)
        steps[accept] = sum(r.certified_bend_rollout_steps for r in results)
        assert any(r.certified_bend_certificate_ok for r in results)
        assert _tool_error(robot, trace[-1]) < 5e-3
        assert min(_clearances(tmp_path, trace)) >= _MIN_DISTANCE - 1e-6
    assert steps[True] <= steps[False]


def test_multi_target_bends_the_stalled_task_even_when_it_is_not_first(tmp_path):
    """The stalled task of a multi-target command is bent, not just the first listed one."""
    text = _write_board_stage_urdf(tmp_path).read_text()
    free = """
          <link name="free_tool"/>
          <joint name="slide_y" type="prismatic">
            <parent link="base"/><child link="free_tool"/><axis xyz="0 1 0"/>
            <limit lower="-1" upper="1" effort="10" velocity="2"/>
          </joint>
        </robot>"""
    path = tmp_path / "two_tasks.urdf"
    path.write_text(text.replace("</robot>", free))
    robot = eik.RobotModel(str(path), floating_base=False)
    solver = eik.KinematicsSolver(robot)
    solver.dt = 0.02
    solver.enable_position_limits(True)
    solver.enable_velocity_limits(True)
    for name in ("free", "tool"):  # the free task is listed first
        solver.add_frame_task(
            name, "free_tool" if name == "free" else name, eik.TaskType.FRAME_POSITION
        )
    solver.configure_collision_constraint(
        min_distance=_MIN_DISTANCE, include_pairs=list(robot.get_collision_pair_names())
    )
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND)
    free_goal = np.eye(4)
    free_goal[:3, 3] = [0.0, 0.1, 0.0]  # reachable immediately, never stalls
    q = np.array([_START_Q[0], _START_Q[1], 0.0])
    committed = False
    for _ in range(250):
        goal = _goal_pose()
        targets = [
            eik.TaskTarget("free", free_goal, 10.0, 0.0),
            eik.TaskTarget("tool", goal, 10.0, 0.0),
        ]
        result = solver.solve_position_step(q, targets, options)
        committed = committed or result.certified_bend_certificate_ok
        q = np.asarray(result.q_solution, dtype=float).copy()
    assert committed
    robot.update_configuration(q)
    assert np.linalg.norm(robot.get_frame_pose("tool").translation - _GOAL) < 1e-2


def test_per_call_bend_option_does_not_stick_to_later_scale_calls(tmp_path):
    robot, scale_solver, _ = _make_solver(tmp_path)
    scale_q, _ = _rollout(scale_solver, _options(eik.TaskSolveMode.SCALE), 120)

    _, solver, task = _make_solver(tmp_path)
    q = _START_Q.copy()
    first = solver.solve_position_step(
        q, _goal_pose(), "tool", _options(eik.TaskSolveMode.CERTIFIED_BEND)
    )
    assert first.certified_bend_enabled
    assert task.solve_mode == eik.TaskSolveMode.SCALE  # restored after the call
    q = np.asarray(first.q_solution, dtype=float).copy()
    trace, results = [], []
    for _ in range(119):
        result = solver.solve_position_step(
            q, _goal_pose(), "tool", _options(eik.TaskSolveMode.SCALE)
        )
        q = np.asarray(result.q_solution, dtype=float).copy()
        trace.append(q)
        results.append(result)
    assert not any(r.certified_bend_enabled or r.certified_bend_active for r in results)
    assert not any(r.certified_bend_certificate_ok for r in results)
    assert not solver.certified_bend_enabled()
    assert np.array_equal(np.asarray(trace), scale_q[1:])


def test_switching_to_scale_mid_bend_stops_bending(tmp_path):
    _, solver, _ = _make_solver(tmp_path)
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = _START_Q.copy()
    active = False
    for _ in range(200):
        result = solver.solve_position_step(q, _goal_pose(), "tool", options)
        q = np.asarray(result.q_solution, dtype=float).copy()
        if result.certified_bend_active:
            active = True
            break
    assert active
    plain = _options(eik.TaskSolveMode.SCALE)
    for _ in range(30):
        result = solver.solve_position_step(q, _goal_pose(), "tool", plain)
        q = np.asarray(result.q_solution, dtype=float).copy()
        assert not result.certified_bend_active
        assert not result.certified_bend_enabled


def test_executed_bend_never_outlasts_the_certified_horizon(tmp_path):
    """Execution hands back to SCALE when the rolled-out horizon ends (no duration abort)."""
    horizon, dt = 0.8, 0.02
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND, duration=3.0, horizon=horizon)
    _, solver, _ = _make_solver(tmp_path)
    _, results = _rollout(solver, options, 300)
    run, longest = 0, 0
    for r in results:
        run = run + 1 if r.certified_bend_active else 0
        longest = max(longest, run)
    assert any(r.certified_bend_certificate_ok for r in results)
    assert longest <= int(round(horizon / dt)) + 1, longest
    assert not any(r.certified_bend_aborted for r in results)


def test_budget_is_kept_when_the_bent_task_changes(tmp_path):
    """A task's spent budget survives leaving and re-entering the bend slot."""
    text = _write_board_stage_urdf(tmp_path).read_text()
    free = """
          <link name="free_tool"/>
          <joint name="slide_y" type="prismatic">
            <parent link="base"/><child link="free_tool"/><axis xyz="0 1 0"/>
            <limit lower="-1" upper="1" effort="10" velocity="2"/>
          </joint>
        </robot>"""
    path = tmp_path / "two_tasks_budget.urdf"
    path.write_text(text.replace("</robot>", free))
    robot = eik.RobotModel(str(path), floating_base=False)
    solver = eik.KinematicsSolver(robot)
    solver.dt = 0.02
    solver.enable_position_limits(True)
    solver.enable_velocity_limits(True)
    solver.add_frame_task("tool", "tool", eik.TaskType.FRAME_POSITION)
    solver.add_frame_task("free", "free_tool", eik.TaskType.FRAME_POSITION)
    solver.configure_collision_constraint(
        min_distance=_MIN_DISTANCE, include_pairs=list(robot.get_collision_pair_names())
    )
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND)
    free_goal = np.eye(4)
    free_goal[:3, 3] = [0.0, 0.1, 0.0]
    both = [
        eik.TaskTarget("tool", _goal_pose(), 10.0, 0.0),
        eik.TaskTarget("free", free_goal, 10.0, 0.0),
    ]
    only_free = [eik.TaskTarget("free", free_goal, 10.0, 0.0)]
    q = np.array([_START_Q[0], _START_Q[1], 0.0])
    used = 0.0
    for _ in range(250):
        result = solver.solve_position_step(q, both, options)
        q = np.asarray(result.q_solution, dtype=float).copy()
        used = max(used, solver.certified_bend_budget_used())
    assert used > 0.0
    # The free task takes the slot for a few ticks, then the stage task returns.
    for _ in range(3):
        result = solver.solve_position_step(q, only_free, options)
        q = np.asarray(result.q_solution, dtype=float).copy()
    result = solver.solve_position_step(q, both, options)
    assert solver.certified_bend_budget_used() >= used - 1e-12


def test_goal_change_with_pending_search_does_not_block_the_control_thread(tmp_path):
    """Dropping a pending search (goal change) cancels it; it never waits for the rollouts."""
    import time

    dt = 0.005  # fine steps and a long horizon: a search takes ~150 ms of rollouts
    options = _options(eik.TaskSolveMode.CERTIFIED_BEND, horizon=2.0, duration=3.0)
    options.dt = dt

    _, seq = _make_solver_with_workers(tmp_path, 0)
    seq.dt = dt
    q = _START_Q.copy()
    search_ms = 0.0
    for _ in range(500):
        result = seq.solve_position_step(q, _goal_pose(), "tool", options)
        q = np.asarray(result.q_solution, dtype=float).copy()
        search_ms = max(search_ms, result.certified_bend_search_time_ms)
    if search_ms < 60.0:
        pytest.skip("search too fast on this machine to separate from step cost")

    _, solver = _make_solver_with_workers(
        tmp_path, 2, commit_delay_ticks=60, parallel=True, nonblocking_commit=True
    )
    solver.dt = dt
    q = _START_Q.copy()
    goal = _goal_pose()
    launched, worst, changed = None, 0.0, False
    for k in range(500):
        if launched is not None and k == launched + 3:
            goal = goal.copy()
            goal[2, 3] += 1e-3  # 1 mm goal change while the rollouts run
            changed = True
        t0 = time.perf_counter()
        result = solver.solve_position_step(q, goal, "tool", options)
        ms = (time.perf_counter() - t0) * 1e3
        if changed:
            worst = max(worst, ms)
            changed = False
        q = np.asarray(result.q_solution, dtype=float).copy()
        if launched is None and result.certified_bend_search_pending:
            launched = k
    assert launched is not None
    assert worst < 0.5 * search_ms, (worst, search_ms)


def test_executed_bend_keeps_the_collision_margin(tmp_path):
    """Detour steps are checked exactly after the first-order collision rows (clearance guard)."""
    _, solver, _ = _make_solver(tmp_path)
    trace, results = _rollout(solver, _options(eik.TaskSolveMode.CERTIFIED_BEND), 200)
    assert any(r.certified_bend_certificate_ok for r in results), "the bend never ran"
    lowest = min(_clearances(tmp_path, trace))
    assert lowest >= _MIN_DISTANCE - 2e-4


@pytest.mark.parametrize("mode", [eik.TaskSolveMode.SCALE, eik.TaskSolveMode.CERTIFIED_BEND])
def test_per_call_min_error_fallback_option_does_not_stick(tmp_path, mode):
    """primary_allow_min_error_fallback applies to one call; the task's own flag is restored."""
    _, solver, task = _make_solver(tmp_path)
    assert task.allow_min_error_fallback is False
    options = _options(mode)
    options.primary_allow_min_error_fallback = True
    solver.solve_position_step(_START_Q.copy(), _goal_pose(), "tool", options)
    assert task.allow_min_error_fallback is False
    solver.solve_position_step(
        _START_Q.copy(), [eik.TaskTarget("tool", _goal_pose(), 10.0, 0.0)], options
    )
    assert task.allow_min_error_fallback is False
    # A later call without the option behaves like plain SCALE from the same state.
    _, reference, _ = _make_solver(tmp_path)
    plain = _options(eik.TaskSolveMode.SCALE)
    a = solver.solve_position_step(_START_Q.copy(), _goal_pose(), "tool", plain)
    b = reference.solve_position_step(_START_Q.copy(), _goal_pose(), "tool", plain)
    np.testing.assert_array_equal(a.q_solution, b.q_solution)


def test_task_level_min_error_fallback_flag_is_kept(tmp_path):
    _, solver, task = _make_solver(tmp_path)
    task.allow_min_error_fallback = True
    solver.solve_position_step(
        _START_Q.copy(), _goal_pose(), "tool", _options(eik.TaskSolveMode.SCALE)
    )
    assert task.allow_min_error_fallback is True
