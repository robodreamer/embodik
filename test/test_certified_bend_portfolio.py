"""Tests for the CERTIFIED_BEND portfolio / recurrence detector / alarm / escalation port.

See docs/certified_bend_portfolio.md. Every new flag defaults to the existing behaviour;
test_defaults_reproduce_golden_traces pins that against traces recorded on the
pre-port binary (scripts/record_certified_bend_portfolio_golden.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import embodik as eik
from embodik import certified_bend_escalation as esc_mod

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

import test_certified_bend as tcb  # noqa: E402

cbp = eik._embodik_impl.certified_bend_portfolio
GOLDEN = json.loads((HERE / "data" / "certified_bend_portfolio_golden.json").read_text())


# --------------------------------------------------------------------------- helpers
def _trace(step, q0, ticks, snap_every=25):
    q = np.asarray(q0, dtype=float).copy()
    snaps, commits, aborts, selected, results = [], [], [], [], []
    for k in range(ticks):
        r = step(q)
        q = np.asarray(r.q_solution, dtype=float).copy()
        results.append(r)
        if k % snap_every == 0 or k == ticks - 1:
            snaps.append([k, q.tolist()])
        if r.certified_bend_certificate_ok:
            commits.append(k)
            selected.append(int(r.certified_bend_selected_plan))
        if r.certified_bend_aborted:
            aborts.append(k)
    return dict(snaps=snaps, commits=commits, aborts=aborts, selected=selected), results


def _assert_same(trace, golden):
    assert trace["commits"] == golden["commits"]
    assert trace["aborts"] == golden["aborts"]
    assert trace["selected"] == golden["selected"]
    assert [s[0] for s in trace["snaps"]] == [s[0] for s in golden["snaps"]]
    for (_, a), (_, b) in zip(trace["snaps"], golden["snaps"]):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-9)


def _board_case(tmp_path, name, configure=None):
    workers, delay = {"board_sync": (0, 0), "board_async10": (1, 10)}[name]
    robot, solver, _ = tcb._make_solver(tmp_path)
    if workers:
        solver.set_certified_bend_workers([tcb._make_solver(tmp_path)[1] for _ in range(workers)])
        solver.configure_certified_bend(1.0, delay, False, False, 0, True)
    if configure is not None:
        configure(solver)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    pose = tcb._goal_pose()
    return robot, solver, (lambda q: solver.solve_position_step(q, pose, "tool", opts))


def _observers_on(solver):
    solver.configure_certified_bend_recurrence(True)
    solver.configure_certified_bend_all_rejected_alarm(True)


# ------------------------------------------------------------- defaults regression
def test_new_flags_default_off(tmp_path):
    _, solver, _ = tcb._make_solver(tmp_path)
    assert solver.certified_bend_candidate_set() == eik.CertifiedBendCandidateSet.DEFAULT
    assert solver.certified_bend_recurrence_fired() is False
    assert solver.certified_bend_recurrence_count() == 0
    assert solver.certified_bend_alarm_count() == 0
    r = solver.solve_position_step(
        tcb._START_Q, tcb._goal_pose(), "tool", tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    )
    assert r.certified_bend_selected_family == ""
    assert (r.certified_bend_cone_used, r.certified_bend_recurrence_fired) == (False, False)
    assert (r.certified_bend_all_rejected_alarm, r.certified_bend_alarm_tested) == (False, 0)


@pytest.mark.parametrize("name", ["board_sync", "board_async10"])
@pytest.mark.parametrize("observers", [False, True], ids=["defaults", "detector+alarm"])
def test_defaults_reproduce_golden_traces(tmp_path, name, observers):
    """Defaults are bit-for-bit the pre-port behaviour; the detector and the LOG-ONLY
    alarm observe without changing a single tick."""
    _, _, step = _board_case(tmp_path, name, _observers_on if observers else None)
    trace, _ = _trace(step, tcb._START_Q, 300)
    _assert_same(trace, GOLDEN[name])


def test_rby1_defaults_reproduce_golden_trace():
    rb = pytest.importorskip("benchmark_certified_bend_rby1")
    reg = pytest.importorskip("test_certified_bend_rby1_regression")
    try:
        S = rb.make_solver(reg._SCENE)
    except Exception as exc:  # pragma: no cover - robot assets missing
        pytest.skip(f"RB-Y1 model unavailable: {exc}")
    solver = S["solver"]
    solver.configure_certified_bend_recurrence(True)  # observation only
    goal = rb.task_targets(rb.targets_of(reg._SCENE, rb.ready_pose(S)))
    opts = rb.options_for("CERTIFIED_BEND", solver)
    trace, results = _trace(lambda q: solver.solve_position_step(q, goal, opts), S["q0"], 400)
    _assert_same(trace, GOLDEN["rby1_2007_cb"])
    assert all(r.certified_bend_selected_family in ("", "direct", "radial") for r in results)


# ------------------------------------------------------------- recurrence detector
class _ToyRecur:
    """Reference: the PoC v2e Recur (K=2, W in ticks, 50-tick look-back)."""

    def __init__(self, W=25, K=2, look=50):
        self.W, self.K, self.look = W, K, look
        self.rows, self.pend, self.count, self.fired = [], [], 0, None

    def sample(self, idx, code):
        assert idx == len(self.rows)
        self.rows.append(code)
        if code >= 0:
            keep = []
            for row, end in self.pend:
                if end < idx <= end + self.W and row == code:
                    self.count += 1
                else:
                    keep.append((row, end))
            self.pend = keep
        self.pend = [(r, e) for r, e in self.pend if idx < e + self.W]
        if self.fired is None and self.count >= self.K:
            self.fired = idx

    def row_before(self, idx):
        for j in range(min(idx, len(self.rows) - 1), max(0, idx - self.look) - 1, -1):
            if self.rows[j] >= 0:
                return self.rows[j]
        return None

    def register(self, idx_a, idx_end):
        row = self.row_before(idx_a)
        if row is not None:
            self.pend.append((row, idx_end))


def test_recurrence_detector_matches_reference_on_random_streams():
    rng = np.random.default_rng(7)
    for trial in range(200):
        W, K = int(rng.integers(5, 40)), int(rng.integers(1, 4))
        det, ref = cbp.RecurrenceDetector(W, K), _ToyRecur(W, K)
        for idx in range(400):
            code = -2 if idx % 5 else int(rng.choice([-1, 0, 1, 2], p=[0.4, 0.3, 0.2, 0.1]))
            det.sample(idx, code)
            ref.sample(idx, code)
            if rng.random() < 0.03:
                a = int(rng.integers(max(0, idx - 30), idx + 1))
                det.register_attempt(a, idx)
                ref.register(a, idx)
            assert det.count == ref.count
            assert det.fired == ref.fired
        assert det.pending == len(ref.pend)


def test_recurrence_detector_firing_logic():
    det = cbp.RecurrenceDetector(window_ticks=25, k=2)
    for idx in range(10):
        det.sample(idx, 3)
    det.register_attempt(9, 10)  # row 3 bound before the attempt
    det.sample(10, 3)  # idx == end: not after the attempt, no count
    assert det.count == 0
    det.sample(11, 3)  # re-bind within W
    assert det.count == 1 and det.fired is None
    det.register_attempt(11, 20)
    for idx in range(12, 46):
        det.sample(idx, -1 if idx != 46 else 3)
    det.sample(46, 3)  # 26 ticks after the end: outside W, entry expired
    assert det.count == 1 and det.fired is None and det.pending == 0
    det.register_attempt(46, 50)
    for idx in range(47, 55):
        det.sample(idx, 4 if idx < 54 else 3)  # a different row does not count
    assert det.count == 2 and det.fired == 54
    with pytest.raises(ValueError):
        det.sample(99, 3)  # non-consecutive tick index


def test_recurrence_detector_no_row_no_entry():
    det = cbp.RecurrenceDetector()
    for idx in range(60):
        det.sample(idx, -1)
    det.register_attempt(59, 59)
    assert det.pending == 0 and det.row_before(59) is None


# ---------------------------------------------------------------- candidate plans
_P = np.array([0.1, -0.2, 0.3])
_G = np.array([0.5, 0.1, -0.1])


def _ug():
    return (_G - _P) / np.linalg.norm(_G - _P)


def test_radial_plans_are_the_default_family():
    anchor = float(np.linalg.norm(_G - _P))
    plans = cbp.radial_plans(_P, _G, anchor, 0.2)
    assert plans[0][0] == "direct" and len(plans[0][1]) == 1
    assert len(plans) == 1 + 7 * 2
    assert {f for f, _ in plans[1:]} == {"radial"}
    for _, w in plans[1:]:
        assert np.linalg.norm(w[0] - _G) <= anchor + 0.9 * 0.2 + 1e-9
        np.testing.assert_allclose(w[-1], _G)


def _v2a_reference(p, g, n):
    ug = (g - p) / np.linalg.norm(g - p)
    e1 = ug - ug.dot(n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    dirs = [e1, -e1, e2, -e2]
    out = []
    for a in (0.08, 0.16):
        for d in dirs:
            for b in (0.18, 0.35):
                w1 = p + a * n
                out.append([w1, w1 + b * d, g])
    for d in dirs:
        for b in (0.18, 0.35):
            w1 = p + 0.08 * n + b * d
            out.append([w1, w1 + 0.20 * ug, g])
    return out


def test_v2a_plans_match_reference_grammar():
    n = np.array([0.0, 0.0, 1.0])
    plans = cbp.v2a_plans(_P, _G, n)
    ref = _v2a_reference(_P, _G, n)
    assert len(plans) == len(ref) == 24
    for (fam, w), r in zip(plans, ref):
        assert fam == "v2a"
        np.testing.assert_allclose(np.array(w), np.array(r), atol=1e-12)
    e1, e2 = cbp.tangent_basis(n, _ug())
    assert abs(e1 @ n) < 1e-12 and abs(e2 @ n) < 1e-12 and abs(e1 @ e2) < 1e-12
    assert e1 @ _ug() > 0


def test_nnls_and_cone_qp_primitives():
    rng = np.random.default_rng(1)
    A, b = rng.normal(size=(6, 4)), rng.normal(size=6)
    x = cbp.nnls(A, b)
    assert np.all(x >= -1e-12)
    grad = A.T @ (A @ x - b)  # KKT: grad >= 0, grad_i = 0 where x_i > 0
    assert np.all(grad >= -1e-8) and np.all(np.abs(grad[x > 1e-10]) < 1e-8)
    C = np.array([[1.0, 0.0, 0.0]])
    tstar, peel = cbp.hull_min_norm(C)
    assert tstar == pytest.approx(1.0) and np.allclose(peel, [1.0, 0.0, 0.0])
    tstar, peel = cbp.hull_min_norm(np.array([[1.0, 0.0], [-1.0, 0.0]]))
    assert tstar < 1e-6 and peel is None  # opposing rows: no common peel
    J = np.eye(3)
    assert cbp.feasible_direction(C, J, np.array([1.0, 0.0, 0.0]))
    assert not cbp.feasible_direction(C, J, np.array([-1.0, 0.0, 0.0]))
    qdot, duals = cbp.project_direction(C, J, np.array([-1.0, 0.0, 0.0]))
    assert qdot[0] >= -1e-9 and duals[0] > 0


def test_portfolio_gate_cone_vs_v2a():
    _A = float(np.linalg.norm(_G - _P))
    J = np.eye(3)
    n = np.array([0.0, 0.0, 1.0])
    # One distinct key: radial + v2a, no cone.
    plans, info = cbp.portfolio_plans(_P, _G, _A, 0.2, n[None, :], 1, J, n)
    assert not info["cone_used"] and info["cone"] == 0 and info["v2a"] == 24
    assert [f for f, _ in plans].count("v2a") == 24 and len(plans) == 15 + 24
    # Two keys (a floor and a wall): cone block, then the v2a block (no hand-back filter).
    C = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    plans, info = cbp.portfolio_plans(_P, _G, _A, 0.2, C, 2, J, n)
    fams = [f for f, _ in plans]
    assert info["cone_used"] and info["cone"] > 0 and info["v2a"] == 24
    assert fams[:15] == ["direct"] + ["radial"] * 14
    assert fams[15 : 15 + info["cone"]] == ["cone"] * info["cone"]
    assert fams[15 + info["cone"] :] == ["v2a"] * 24
    # Every cone peel (the peel-slide plans' first waypoint) moves into the feasible
    # cone of both rows.
    peels = [np.asarray(w[0]) - _P for _, w in plans[15 : 15 + info["cone"]]]
    peels = [d for d in peels if min(abs(np.linalg.norm(d) - a) for a in (0.08, 0.16)) < 1e-9]
    assert peels
    for d in peels:
        assert np.all(C @ d >= -1e-9)


# ------------------------------------------------------------- hand-back alarm rule
def test_handback_windows_rule():
    rule = cbp.HandbackRule()
    assert (rule.horizon_ticks, rule.window_ticks, rule.min_windows) == (50, 25, 2)
    w = cbp.HandbackWindows(rule)
    w.observe(5, True)
    w.observe(30, True)
    assert w.bound_windows == 2 and w.rejected
    w = cbp.HandbackWindows(rule)
    w.observe(5, True)
    w.observe(10, True)
    w.observe(60, True)  # beyond the horizon H
    assert w.bound_windows == 1 and not w.rejected
    w = cbp.HandbackWindows(rule)
    w.observe(5, True)
    w.observe(30, True)
    w.goal_reached()
    assert not w.rejected


def test_all_rejected_alarm_is_log_only(tmp_path):
    """Alarm on vs off: identical trajectory, the alarm only appears in telemetry."""
    ticks = 300
    _, solver_off, step_off = _board_case(tmp_path, "board_sync")
    _, solver_on, step_on = _board_case(
        tmp_path,
        "board_sync",
        lambda s: s.configure_certified_bend_all_rejected_alarm(True, horizon=1.0),
    )
    off, _ = _trace(step_off, tcb._START_Q, ticks, snap_every=1)
    on, results = _trace(step_on, tcb._START_Q, ticks, snap_every=1)
    _assert_same(on, off)
    tested = [r.certified_bend_alarm_tested for r in results if r.certified_bend_certificate_ok]
    assert tested and all(t >= 1 for t in tested)
    raised = sum(r.certified_bend_all_rejected_alarm for r in results)
    assert raised == solver_on.certified_bend_alarm_count()
    assert solver_off.certified_bend_alarm_count() == 0


# --------------------------------------------------------- portfolio in the solver
def test_portfolio_candidate_set_on_board(tmp_path):
    robot, solver, step = _board_case(
        tmp_path,
        "board_sync",
        lambda s: s.set_certified_bend_candidate_set(eik.CertifiedBendCandidateSet.PORTFOLIO),
    )
    trace, results = _trace(step, tcb._START_Q, 300)
    committed = [r for r in results if r.certified_bend_certificate_ok]
    assert committed, "the portfolio should certify a bend around the board"
    assert committed[0].certified_bend_candidates_evaluated > 15  # radial + grammar
    assert all(r.certified_bend_selected_family in ("radial", "cone", "v2a") for r in committed)
    assert tcb._tool_error(robot, np.asarray(trace["snaps"][-1][1])) < 2e-2


# ------------------------------------------------------------------- escalation
def _escalation(tmp_path, **cfg):
    _, solver, _ = tcb._make_solver(tmp_path)
    _, planner, _ = tcb._make_solver(tmp_path)
    solver.configure_certified_bend_recurrence(True)
    config = esc_mod.WaypointEscalationConfig(mode="inline", **cfg)
    esc = esc_mod.WaypointEscalation(solver, planner, "tool", "tool", config)
    esc._goal = tcb._GOAL.copy()  # the goal the tests drive toward (no reset on step)
    return solver, esc


def test_escalation_overrun_aborts_to_portfolio(tmp_path):
    solver, esc = _escalation(tmp_path, cpu_budget=1e-9)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = tcb._START_Q.copy()
    esc._launch(q, tcb._goal_pose(), opts, 0)
    esc.tick = 1
    r = esc.step(q, tcb._goal_pose(), opts)
    assert esc.telemetry["overrun"] is True and esc.telemetry["outcome"] == "overrun"
    assert esc.state == "done"
    # Control continued through the portfolio (the CERTIFIED_BEND step) on that tick.
    ref = solver.solve_position_step(q, tcb._goal_pose(), "tool", opts)
    assert r.q_solution.shape == ref.q_solution.shape


def test_escalation_recertification_abort(tmp_path):
    """A path that was fine at the snapshot but crosses the board from the CURRENT
    configuration fails commit-time re-certification and is not executed."""
    solver, esc = _escalation(tmp_path)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = tcb._START_Q.copy()
    goal = tcb._GOAL
    straight_through = [(None, q), (np.array([0.7, 0.0, 0.0]), None), (goal, None)]
    esc.telemetry = dict(trigger_tick=0, outcome="pending")
    esc.state = "planning"
    esc._plan_result = dict(overrun=False, path=straight_through, plan_cpu=0.0)
    esc._commit_tick = 1
    esc.tick = 1
    esc.step(q, tcb._goal_pose(), opts)
    assert esc.telemetry["reval_ok"] is False
    assert esc.telemetry["outcome"] == "reval_fail" and esc.state == "done"
    assert esc.telemetry["reval_fail_edge"] >= 0


def test_escalation_valid_path_commits_and_reaches_goal(tmp_path):
    solver, esc = _escalation(tmp_path)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = tcb._START_Q.copy()
    around = [
        (None, q),
        (np.array([0.36, 0.0, 0.15]), None),
        (np.array([0.36, 0.0, -0.15]), None),
        (tcb._GOAL, None),
    ]
    esc.telemetry = dict(trigger_tick=0, outcome="pending")
    esc.state = "planning"
    esc._plan_result = dict(overrun=False, path=around, plan_cpu=0.0)
    esc._commit_tick = 1
    esc.tick = 1
    for _ in range(400):
        r = esc.step(q, tcb._goal_pose(), opts)
        q = np.asarray(r.q_solution, dtype=float).copy()
        if esc.state == "done":
            break
    assert esc.telemetry["reval_ok"] is True, esc.telemetry
    assert esc.telemetry["outcome"] == "goal", esc.telemetry


def test_escalation_waits_for_detector_flag(tmp_path):
    solver, esc = _escalation(tmp_path)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = tcb._START_Q.copy()
    for _ in range(20):
        r = esc.step(q, tcb._goal_pose(), opts)
        q = np.asarray(r.q_solution, dtype=float).copy()
        if r.certified_bend_recurrence_fired:
            break
    if not solver.certified_bend_recurrence_fired():
        assert not esc.escalated and esc.state == "idle"


def _trap_solver(tmp_path):
    """Board stage whose x travel stays above the board: the goal is unreachable."""
    path = tcb._write_board_stage_urdf(tmp_path, x_lower=0.5)
    trap = tmp_path / "board_trap.urdf"
    trap.write_text(path.read_text().replace('upper="1.5"', 'upper="0.95"'))
    robot = eik.RobotModel(str(trap), floating_base=False)
    robot.update_configuration(tcb._START_Q)
    solver = eik.KinematicsSolver(robot)
    solver.dt = 0.02
    solver.enable_position_limits(True)
    solver.enable_velocity_limits(True)
    solver.add_frame_task("tool", "tool", eik.TaskType.FRAME_POSITION)
    solver.configure_collision_constraint(
        min_distance=tcb._MIN_DISTANCE, include_pairs=list(robot.get_collision_pair_names())
    )
    return robot, solver


def test_detector_fires_in_trap_and_escalation_aborts_to_portfolio(tmp_path):
    _, solver = _trap_solver(tmp_path)
    _, planner = _trap_solver(tmp_path)
    solver.configure_certified_bend_recurrence(True)  # K=2, W=0.5 s
    solver.set_certified_bend_candidate_set(eik.CertifiedBendCandidateSet.PORTFOLIO)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    esc = esc_mod.WaypointEscalation(
        solver, planner, "tool", "tool", esc_mod.WaypointEscalationConfig(mode="inline")
    )
    q = tcb._START_Q.copy()
    counts = []
    for _ in range(120):
        r = esc.step(q, tcb._goal_pose(), opts)
        q = np.asarray(r.q_solution, dtype=float).copy()
        counts.append(r.certified_bend_recurrence_count)
    assert solver.certified_bend_recurrence_fired()
    assert max(counts) >= 2 and counts == sorted(counts)
    tele = esc.telemetry
    assert tele["trigger_tick"] == next(i for i, c in enumerate(counts) if c >= 2)
    assert tele["found"] is False and tele["outcome"] == "no_path"
    assert esc.state == "done"  # one escalation per goal; control is the portfolio again


# ------------------------------------------- off-tick re-check (thread mode)
def _thread_escalation_with_plan(tmp_path, path_points, **cfg):
    """Thread-mode escalation parked in 'planning' with a finished plan injected."""
    import threading

    _, solver, _ = tcb._make_solver(tmp_path)
    _, planner, _ = tcb._make_solver(tmp_path)
    config = esc_mod.WaypointEscalationConfig(mode="thread", **cfg)
    esc = esc_mod.WaypointEscalation(solver, planner, "tool", "tool", config)
    esc._goal = tcb._GOAL.copy()
    q = tcb._START_Q.copy()
    esc.telemetry = dict(trigger_tick=0, outcome="pending")
    esc.state = "planning"
    esc._plan_result = dict(
        overrun=False, path=[(None, q)] + [(p, None) for p in path_points], plan_cpu=0.0
    )
    esc._commit_tick = 1
    esc.tick = 1
    return solver, esc, threading


_AROUND = [
    np.array([0.36, 0.0, 0.15]),
    np.array([0.36, 0.0, -0.15]),
    tcb._GOAL,
]


def test_thread_mode_recheck_runs_off_the_control_tick(tmp_path, monkeypatch):
    solver, esc, threading = _thread_escalation_with_plan(tmp_path, _AROUND)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    pose = tcb._goal_pose()
    gate = threading.Event()
    real = esc_mod.revalidate_path
    calls = []

    def slow_revalidate(*args, **kwargs):
        calls.append(threading.current_thread().name)
        gate.wait(10.0)
        return real(*args, **kwargs)

    monkeypatch.setattr(esc_mod, "revalidate_path", slow_revalidate)
    q = tcb._START_Q.copy()
    esc.step(q, pose, opts)  # starts the background re-check
    assert esc.state == "revalidating"
    # Control ticks keep returning while the re-check is blocked in the background,
    # and they apply the portfolio step.
    for _ in range(5):
        r = esc.step(q, pose, opts)
        assert esc.state == "revalidating"
        ref = solver.solve_position_step(q, pose, "tool", opts)
        np.testing.assert_allclose(r.q_solution, ref.q_solution, rtol=0, atol=1e-12)
    gate.set()
    esc._reval_thread.join(10.0)
    esc.step(q, pose, opts)  # commit tick: drift 0 -> execute
    assert calls == ["embodik-waypoint-revalidation"]
    assert esc.telemetry["reval_ok"] is True, esc.telemetry
    assert esc.telemetry["commit_drift"] == 0.0
    assert esc.state == "executing"
    for _ in range(400):
        r = esc.step(q, pose, opts)
        q = np.asarray(r.q_solution, dtype=float).copy()
        if esc.state == "done":
            break
    assert esc.telemetry["outcome"] == "goal", esc.telemetry


def test_thread_mode_small_drift_commits_without_bridge(tmp_path):
    solver, esc, _ = _thread_escalation_with_plan(tmp_path, _AROUND)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    pose = tcb._goal_pose()
    q = tcb._START_Q.copy()
    esc.step(q, pose, opts)
    assert esc.state == "revalidating"
    esc._reval_thread.join(10.0)
    tiny = q + np.array([5e-4, 0.0])  # within commit_drift_tol (1e-3)
    esc.step(tiny, pose, opts)
    assert esc.telemetry["reval_ok"] is True
    assert esc.telemetry["bridge_attempted"] is False
    assert esc.state == "executing"


def test_thread_mode_moderate_drift_bridges_and_commits(tmp_path):
    solver, esc, _ = _thread_escalation_with_plan(tmp_path, _AROUND)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    pose = tcb._goal_pose()
    q = tcb._START_Q.copy()
    esc.step(q, pose, opts)
    assert esc.state == "revalidating"
    esc._reval_thread.join(10.0)
    moved = q + np.array([-0.05, 0.0])  # past commit_drift_tol, clear short bridge to q
    esc.step(moved, pose, opts)
    assert esc.telemetry["reval_ok"] is True
    assert esc.telemetry["commit_drift"] > esc.config.commit_drift_tol
    assert esc.telemetry["bridge_attempted"] is True
    assert esc.telemetry["bridge_ok"] is True, esc.telemetry
    assert esc.state == "executing"
    cur = moved.copy()
    for _ in range(400):
        r = esc.step(cur, pose, opts)
        cur = np.asarray(r.q_solution, dtype=float).copy()
        if esc.state == "done":
            break
    assert esc.telemetry["outcome"] == "goal", esc.telemetry


def test_thread_mode_blocked_bridge_aborts_to_portfolio(tmp_path):
    solver, esc, _ = _thread_escalation_with_plan(tmp_path, _AROUND, commit_bridge_max_drift=0.5)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    pose = tcb._goal_pose()
    q = tcb._START_Q.copy()
    esc.step(q, pose, opts)
    assert esc.state == "revalidating"
    esc._reval_thread.join(10.0)
    # Place q on the opposite side of the board so the straight bridge crosses the obstacle.
    across = np.array([0.7, -0.15])
    esc.step(across, pose, opts)
    assert esc.telemetry["reval_ok"] is True
    assert esc.telemetry["bridge_attempted"] is True
    assert esc.telemetry["bridge_ok"] is False
    assert esc.telemetry["outcome"] == "commit_drift" and esc.state == "done"


def test_thread_mode_excessive_drift_aborts_without_bridge(tmp_path):
    solver, esc, _ = _thread_escalation_with_plan(tmp_path, _AROUND, commit_bridge_max_drift=0.02)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    pose = tcb._goal_pose()
    q = tcb._START_Q.copy()
    esc.step(q, pose, opts)
    assert esc.state == "revalidating"
    esc._reval_thread.join(10.0)
    moved = q + np.array([0.05, 0.0])  # exceeds commit_bridge_max_drift
    esc.step(moved, pose, opts)
    assert esc.telemetry["reval_ok"] is True
    assert esc.telemetry["bridge_attempted"] is False
    assert esc.telemetry["bridge_ok"] is False
    assert esc.telemetry["outcome"] == "commit_drift" and esc.state == "done"


def test_thread_mode_tight_loop_does_not_starve_revalidation(tmp_path):
    import time

    solver, esc, _ = _thread_escalation_with_plan(tmp_path, _AROUND)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    pose = tcb._goal_pose()
    q = tcb._START_Q.copy()
    t0 = time.perf_counter()
    esc.step(q, pose, opts)
    assert esc.state == "revalidating"
    ticks = 0
    while esc.state == "revalidating" and (time.perf_counter() - t0) < 5.0:
        esc.step(q, pose, opts)
        ticks += 1
    elapsed = time.perf_counter() - t0
    assert esc.state != "revalidating", f"revalidation starved after {ticks} ticks / {elapsed:.2f}s"
    assert esc.telemetry["reval_ok"] is True
    assert esc.telemetry["reval_wall"] < 0.2, esc.telemetry


def test_thread_mode_recheck_failure_aborts_to_portfolio(tmp_path):
    solver, esc, _ = _thread_escalation_with_plan(tmp_path, [np.array([0.7, 0.0, 0.0]), tcb._GOAL])
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = tcb._START_Q.copy()
    esc.step(q, tcb._goal_pose(), opts)
    esc._reval_thread.join(10.0)
    esc.step(q, tcb._goal_pose(), opts)
    assert esc.telemetry["reval_ok"] is False
    assert esc.telemetry["outcome"] == "reval_fail" and esc.state == "done"


def test_thread_mode_recheck_overrun_aborts_to_portfolio(tmp_path):
    solver, esc, _ = _thread_escalation_with_plan(tmp_path, _AROUND, revalidation_budget=1e-9)
    opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
    q = tcb._START_Q.copy()
    esc.step(q, tcb._goal_pose(), opts)
    esc._reval_thread.join(10.0)
    esc.step(q, tcb._goal_pose(), opts)
    assert esc.telemetry["outcome"] == "reval_overrun" and esc.state == "done"
