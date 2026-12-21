"""Waypoint-planner escalation for CERTIFIED_BEND (EXPERIMENTAL, off unless used).

This is the "S1" layer of the certified-bend portfolio port
(see ``docs/certified_bend_portfolio.md``). It wraps ``solve_position_step`` for one
FrameTask and adds one global escalation per goal:

1. The only live trigger is the solver's recurrence detector
   (``KinematicsSolver.configure_certified_bend_recurrence``): the hard row that bound
   before a bend attempt binds again within W after it, K times
   (``PositionIKResult.certified_bend_recurrence_fired``).
2. On the flag, a waypoint planner runs from a snapshot of the configuration on a
   separate *planning* solver, under a CPU-time budget (default 2.5 s, measured with
   ``time.thread_time`` of the planning thread). The portfolio keeps acting meanwhile.
3. At commit the whole path is re-certified from the CURRENT configuration (first edge =
   current frame position -> first waypoint, then every later edge, each a tracked
   straight segment). If the planner overran, found no path, or the re-certification
   fails, the escalation is aborted and the portfolio simply continues.
4. A validated path is executed segment by segment through the unchanged SCALE position
   step (hard rows on every tick), with the bend certificate (epsilon, duration, integral
   budget) measured against each segment's subgoal; a broken certificate, a stall or the
   horizon aborts the escalation and hands control back to the portfolio.

Baffle-type escalation (deep traps that need long joint-space paths) is future work and
has no code path here; see the doc page.

Typical use::

    solver.configure_certified_bend_recurrence(True)           # K=2, W=0.5 s
    esc = WaypointEscalation(solver, planning_solver, "ee_task")
    for _ in range(ticks):
        result = esc.step(q, goal_pose, options)                  # options: CERTIFIED_BEND
        q = np.asarray(result.q_solution)
    esc.telemetry                                                 # what happened

``planning_solver`` must be a separate ``KinematicsSolver`` built exactly like ``solver``
(same robot model copy, task names, collision and limit configuration) and must not be a
certified-bend rollout worker or be used for anything else.
"""

from __future__ import annotations

import copy
import heapq
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "WaypointEscalationConfig",
    "WaypointEscalation",
    "SegmentTracker",
    "PlannerOverrun",
    "plan_waypoint_path",
    "revalidate_path",
]


class PlannerOverrun(Exception):
    """Raised when planning or re-certification exceeds its CPU-time budget."""


@dataclass
class WaypointEscalationConfig:
    """Tuning of the waypoint escalation. Defaults are the PoC (v2f) values."""

    # S1 budget (thread CPU seconds) and commit-time re-certification budget.
    cpu_budget: float = 2.5
    revalidation_budget: float = 2.5
    # Waypoint planner: task-space subgoals, lazy A* over edges shorter than edge_radius.
    n_subgoals: int = 120
    near_goal_fraction: float = 0.5
    goal_radius: float = 0.45
    edge_radius: float = 0.45
    # Free subgoals are drawn in a ball around the start/goal midpoint with this radius
    # (None: 0.5 * |start - goal| + goal_radius).
    sample_radius: Optional[float] = None
    # Tracked straight segment ("edge") check.
    substep: float = 0.02
    track_iterations: int = 4
    ik_residual: float = 3e-3
    max_joint_step: float = 0.25
    clearance_margin: float = 0.005
    # Execution certificate per segment (bend budget of the PoC: eps/D/B/H).
    epsilon: float = 0.35
    duration: float = 3.5
    total_budget: float = 1.2
    horizon: float = 5.0
    goal_tolerance: float = 0.01
    waypoint_tolerance: float = 0.03
    stall_ticks: int = 20
    stall_progress: float = 1e-3
    # "thread": plan on a background thread, commit on the first tick after it finished.
    # "virtual": plan inline at the flag, commit ceil(plan_cpu / tick) ticks later
    #            (the PoC's async-S1 accounting; deterministic apart from CPU time).
    # "inline": plan inline and commit on the next tick (zero-time planning, PoC arm A1i).
    mode: str = "thread"
    # Fixed commit delay in ticks (overrides the mode's own rule; >= 1). Useful in tests.
    commit_delay_ticks: Optional[int] = None
    seed: int = 0
    # Thread mode only: max joint drift (max |dq|, rad or m) allowed for direct
    # commit without a bridge check between the configuration snapshotted when
    # the background re-check started and the configuration on the commit tick.
    commit_drift_tol: float = 1e-3
    # Thread mode only: when drift exceeds commit_drift_tol but stays within
    # commit_bridge_max_drift, attempt a short bounded bridge re-check from
    # q_now to the revalidated path's start before committing.
    commit_bridge_max_drift: float = 0.25
    commit_bridge_budget: float = 0.01


def _clone_options(options):
    try:
        return copy.copy(options)
    except Exception:  # pragma: no cover - depends on the binding generator
        import embodik as eik

        out = eik.PositionStepOptions()
        for name in dir(options):
            if name.startswith("_"):
                continue
            try:
                setattr(out, name, getattr(options, name))
            except Exception:
                pass
        return out


def _scale_options(options):
    import embodik as eik

    out = _clone_options(options)
    out.primary_solve_mode = eik.TaskSolveMode.SCALE
    return out


def _tick_seconds(options, solver) -> float:
    dt = float(options.dt) if float(options.dt) > 0.0 else float(solver.dt)
    return dt * max(1, int(options.max_steps))


def _frame_of(solver, task_name: str) -> str:
    task = solver.get_task(task_name)
    for attr in ("frame_name", "getFrameName", "get_frame_name"):
        value = getattr(task, attr, None)
        if value is None:
            continue
        return value() if callable(value) else value
    raise ValueError("pass frame= explicitly: could not read the task's frame name")


class SegmentTracker:
    """Tracked straight task-space segments on a dedicated planning solver.

    Every substep (``config.substep``) must satisfy: frame position residual below
    ``ik_residual``, joint change below ``max_joint_step`` and clearance of at least
    ``min_distance + clearance_margin``; a substep that starts below that clearance may
    only keep or raise it (as the bend layer's own post-step guard). Joint limits and the
    collision rows are enforced by the planning solver's own position step.
    """

    def __init__(
        self,
        solver,
        task_name: str,
        frame: str,
        goal_pose: np.ndarray,
        options,
        config: WaypointEscalationConfig,
        min_distance: Optional[float],
        clock: Callable[[], float] = time.thread_time,
    ) -> None:
        self.solver = solver
        self.robot = solver.robot
        self.task_name = task_name
        self.frame = frame
        self.goal_pose = np.asarray(goal_pose, dtype=float).copy()
        self.options = _scale_options(options)
        # Tracking is a planning-time IK query, not a control step: use a dead-beat
        # position gain (one tick closes the error, still capped by the speed and joint
        # limits) so that track_iterations solves converge to ik_residual.
        tick = _tick_seconds(options, solver)
        self.options.position_gain = max(float(options.position_gain), 1.0 / tick)
        self.config = config
        self.min_distance = min_distance
        self.clock = clock
        self.edges = 0

    def position(self, q: np.ndarray) -> np.ndarray:
        self.robot.update_configuration(np.asarray(q, dtype=float))
        return np.asarray(self.robot.get_frame_pose(self.frame).translation, dtype=float).copy()

    def clearance(self, q: np.ndarray) -> Optional[float]:
        d = self.solver.evaluate_min_collision_distance(np.asarray(q, dtype=float))
        return None if d is None else float(d)

    def _pose(self, x: np.ndarray) -> np.ndarray:
        pose = self.goal_pose.copy()
        pose[:3, 3] = x
        return pose

    def _check(self, deadline: float) -> None:
        if self.clock() > deadline:
            raise PlannerOverrun()

    def track(self, q: np.ndarray, xa: np.ndarray, xb: np.ndarray, deadline: float):
        """Track xa -> xb from q. Returns (ok, q_end)."""
        cfg = self.config
        self.edges += 1
        q = np.asarray(q, dtype=float).copy()
        n = max(1, int(math.ceil(float(np.linalg.norm(xb - xa)) / cfg.substep)))
        floor = None if self.min_distance is None else self.min_distance + cfg.clearance_margin
        c_prev = self.clearance(q) if floor is not None else None
        for i in range(1, n + 1):
            self._check(deadline)
            x = xa + (xb - xa) * (i / n)
            q_prev = q.copy()
            for _ in range(max(1, cfg.track_iterations)):
                r = self.solver.solve_position_step(q, self._pose(x), self.task_name, self.options)
                q = np.asarray(r.q_solution, dtype=float).copy()
                if float(np.linalg.norm(self.position(q) - x)) < 0.5 * cfg.ik_residual:
                    break
            if float(np.linalg.norm(self.position(q) - x)) > cfg.ik_residual:
                return False, q
            if q.shape == q_prev.shape and float(np.max(np.abs(q - q_prev))) > cfg.max_joint_step:
                return False, q
            if floor is not None:
                c = self.clearance(q)
                if c is not None and c < floor and (c_prev is None or c < c_prev - 1e-9):
                    return False, q
                c_prev = c
        return True, q


def _sample_ball(rng: np.random.Generator, center: np.ndarray, radius: float) -> np.ndarray:
    d = rng.normal(size=3)
    d /= max(float(np.linalg.norm(d)), 1e-12)
    return center + radius * float(rng.random()) ** (1.0 / 3.0) * d


def plan_waypoint_path(
    tracker: SegmentTracker,
    q0: np.ndarray,
    goal: np.ndarray,
    rng: np.random.Generator,
    budget: float,
) -> Tuple[Optional[List[Tuple[np.ndarray, np.ndarray]]], Dict[str, Any]]:
    """Lazy A* over task-space subgoals (PoC ``plan_waypoint``).

    Nodes: start, ``n_subgoals`` subgoals (``near_goal_fraction`` of them within
    ``goal_radius`` of the goal, the rest in the sampling ball) and the goal. Edges join
    nodes closer than ``edge_radius``, plus one direct start -> goal attempt; an edge is
    only checked (tracked) when A* pops it, and configurations are carried forward.
    Returns ([(x, q), ...] from the start to the goal, stats) or (None, stats).
    Raises PlannerOverrun when the CPU budget is exceeded.
    """
    cfg = tracker.config
    t0 = tracker.clock()
    deadline = t0 + budget
    q0 = np.asarray(q0, dtype=float)
    goal = np.asarray(goal, dtype=float)
    x0 = tracker.position(q0)
    radius = cfg.sample_radius
    if radius is None:
        radius = 0.5 * float(np.linalg.norm(goal - x0)) + cfg.goal_radius
    center = 0.5 * (x0 + goal)
    n_near = int(round(cfg.n_subgoals * cfg.near_goal_fraction))
    subs = [
        (
            _sample_ball(rng, goal, cfg.goal_radius)
            if i < n_near
            else _sample_ball(rng, center, radius)
        )
        for i in range(cfg.n_subgoals)
    ]
    V = np.array([x0] + subs + [goal])
    gi = len(V) - 1
    h = np.linalg.norm(V - goal, axis=1)
    stats: Dict[str, Any] = dict(n_sub=len(subs), n_edge=0)
    reached: Dict[int, Tuple[np.ndarray, Optional[int], float]] = {0: (q0.copy(), None, 0.0)}
    heap: List[Tuple[float, int, float, int, int]] = []
    counter = 0

    def expand(u: int) -> None:
        nonlocal counter
        du = np.linalg.norm(V - V[u], axis=1)
        gu = reached[u][2]
        for v in np.where((du < cfg.edge_radius) | (np.arange(len(V)) == gi))[0]:
            v = int(v)
            if v == u or v in reached:
                continue
            if v == gi and du[v] >= cfg.edge_radius and u != 0:
                continue  # long goal edges are only tried from the start
            counter += 1
            heapq.heappush(heap, (gu + du[v] + h[v], counter, gu + du[v], u, v))

    expand(0)
    while heap:
        tracker._check(deadline)
        _, _, g, u, v = heapq.heappop(heap)
        if v in reached:
            continue
        stats["n_edge"] += 1
        ok, qv = tracker.track(reached[u][0], V[u], V[v], deadline)
        if not ok:
            continue
        reached[v] = (qv, u, g)
        if v == gi:
            path = []
            w: Optional[int] = v
            while w is not None:
                path.append((V[w].copy(), reached[w][0].copy()))
                w = reached[w][1]
            stats["plan_s"] = tracker.clock() - t0
            return path[::-1], stats
        expand(v)
    stats["plan_s"] = tracker.clock() - t0
    return None, stats


def revalidate_path(
    tracker: SegmentTracker,
    q_now: np.ndarray,
    waypoints: Sequence[np.ndarray],
    budget: float,
) -> Tuple[Optional[List[Tuple[np.ndarray, np.ndarray]]], Optional[int]]:
    """Forward re-certification from the current configuration.

    The first edge is current frame position -> waypoints[0], then every later edge.
    Returns (validated [(x, q), ...] including the current state, None) or
    (None, index of the failing edge). Raises PlannerOverrun past the budget.
    """
    deadline = tracker.clock() + budget
    q = np.asarray(q_now, dtype=float).copy()
    xs = [tracker.position(q)] + [np.asarray(x, dtype=float) for x in waypoints]
    out = [(xs[0], q.copy())]
    for k in range(1, len(xs)):
        ok, q = tracker.track(q, xs[k - 1], xs[k], deadline)
        if not ok:
            return None, k
        out.append((xs[k], q.copy()))
    return out, None


@dataclass
class _Execution:
    path: List[Tuple[np.ndarray, np.ndarray]]
    segment: int = 1
    ew0: Optional[float] = None
    integral: float = 0.0
    n: int = 0
    history: List[float] = field(default_factory=list)


class WaypointEscalation:
    """One recurrence-triggered waypoint escalation per goal on top of CERTIFIED_BEND."""

    def __init__(
        self,
        solver,
        planning_solver,
        task_name: str,
        frame: Optional[str] = None,
        config: Optional[WaypointEscalationConfig] = None,
    ) -> None:
        if planning_solver is solver or (
            getattr(planning_solver, "robot", None) is not None
            and getattr(planning_solver, "robot", None) is getattr(solver, "robot", None)
        ):
            raise ValueError(
                "planning_solver must be a separate KinematicsSolver with its own RobotModel"
            )
        self.solver = solver
        self.planning_solver = planning_solver
        self.task_name = task_name
        self.frame = frame or _frame_of(solver, task_name)
        self.config = config or WaypointEscalationConfig()
        if self.config.mode not in ("thread", "virtual", "inline"):
            raise ValueError("mode must be 'thread', 'virtual' or 'inline'")
        self._goal: Optional[np.ndarray] = None
        self._thread: Optional[threading.Thread] = None
        self._reval_thread: Optional[threading.Thread] = None
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Forget the escalation of the current goal (a new goal does this too)."""
        self._join()
        self.state = "idle"  # idle | planning | revalidating | executing | done
        self.tick = 0
        self.telemetry: Dict[str, Any] = {}
        self._plan_result: Optional[Dict[str, Any]] = None
        self._commit_tick: Optional[int] = None
        self._exec: Optional[_Execution] = None
        self._reval_q: Optional[np.ndarray] = None
        self._reval_result: Optional[Dict[str, Any]] = None

    @property
    def escalated(self) -> bool:
        """True once the escalation for the current goal has been triggered."""
        return bool(self.telemetry)

    # ------------------------------------------------------------- main step
    def step(self, q: np.ndarray, goal_pose: np.ndarray, options):
        """One control tick. Returns the PositionIKResult that was applied."""
        goal_pose = np.asarray(goal_pose, dtype=float)
        goal = goal_pose[:3, 3].copy()
        if self._goal is None or float(np.linalg.norm(goal - self._goal)) > 1e-9:
            self.reset()
            self._goal = goal
        tick = self.tick
        self.tick += 1

        if self.state == "planning" and self._ready(tick):
            if self.config.mode == "thread" and self._thread is None:
                # Thread mode: re-check the path on a background thread, off the control tick.
                self._start_revalidation(q, goal_pose, options, tick)
            else:
                # inline / virtual: deterministic synchronous re-check at commit.
                self._commit(q, goal_pose, options, tick)
        elif self.state == "revalidating":
            self._poll_revalidation(q, goal_pose, options, tick)
        if self.state == "executing":
            return self._execute_tick(q, goal_pose, options, tick)

        result = self.solver.solve_position_step(q, goal_pose, self.task_name, options)
        if (
            self.state == "idle"
            and not self.escalated
            and bool(getattr(result, "certified_bend_recurrence_fired", False))
        ):
            self._launch(np.asarray(result.q_solution, dtype=float), goal_pose, options, tick)
        return result

    # --------------------------------------------------------------- phases
    def _make_tracker(self, goal_pose, options, clock=time.thread_time) -> SegmentTracker:
        min_distance = None
        try:
            md = float(self.solver.get_collision_min_distance())
            min_distance = md if md >= 0.0 else None
        except Exception:
            min_distance = None
        return SegmentTracker(
            self.planning_solver,
            self.task_name,
            self.frame,
            goal_pose,
            options,
            self.config,
            min_distance,
            clock=clock,
        )

    def _launch(self, q_snap, goal_pose, options, tick) -> None:
        cfg = self.config
        dt = _tick_seconds(options, self.solver)
        self.telemetry = dict(
            trigger_tick=tick,
            trigger_time=tick * dt,
            mode=cfg.mode,
            planner="waypoint",
            outcome="pending",
        )
        self.state = "planning"
        rng = np.random.default_rng(int(cfg.seed) * 1000003 + tick)
        tracker = self._make_tracker(goal_pose, options)
        goal = np.asarray(goal_pose, dtype=float)[:3, 3].copy()

        def run() -> None:
            w0 = time.perf_counter()
            c0 = tracker.clock()
            out: Dict[str, Any] = dict(overrun=False, path=None, stats={})
            try:
                path, stats = plan_waypoint_path(tracker, q_snap, goal, rng, cfg.cpu_budget)
                out.update(path=path, stats=stats)
            except PlannerOverrun:
                out["overrun"] = True
            except Exception as exc:  # never let the planner kill the control loop
                out["error"] = repr(exc)
            out["plan_cpu"] = tracker.clock() - c0
            out["plan_wall"] = time.perf_counter() - w0
            out["edges_checked"] = tracker.edges
            self._plan_result = out

        if cfg.mode == "thread":
            self._thread = threading.Thread(
                target=run, name="embodik-waypoint-escalation", daemon=True
            )
            self._thread.start()
            if cfg.commit_delay_ticks is not None:
                self._commit_tick = tick + max(1, int(cfg.commit_delay_ticks))
        else:
            run()
            cpu = float(self._plan_result["plan_cpu"])
            if cfg.commit_delay_ticks is not None:
                delay = max(1, int(cfg.commit_delay_ticks))
            elif cfg.mode == "virtual":
                delay = max(1, int(math.ceil(cpu / dt)))
            else:
                delay = 1
            self._commit_tick = tick + delay
            self._record_plan()

    def _record_plan(self) -> None:
        res = self._plan_result or {}
        path = res.get("path")
        self.telemetry.update(
            plan_cpu=res.get("plan_cpu"),
            plan_wall=res.get("plan_wall"),
            overrun=bool(res.get("overrun", False)),
            found=path is not None,
            n_waypoints=None if path is None else len(path) - 1,
            edges_checked=res.get("edges_checked"),
        )
        if "error" in res:
            self.telemetry["error"] = res["error"]

    def _ready(self, tick: int) -> bool:
        if self._thread is not None:
            if self._thread.is_alive():
                return False
            self._thread = None
            self._record_plan()
        if self._plan_result is None:
            return False
        if self._commit_tick is not None and tick < self._commit_tick:
            return False
        return True

    def _join(self) -> None:
        for attr in ("_thread", "_reval_thread"):
            thread = getattr(self, attr, None)
            if thread is not None:
                thread.join()
            setattr(self, attr, None)

    def _revalidate(self, q_snap, goal_pose, options) -> Dict[str, Any]:
        """Run the commit-time re-check from ``q_snap`` (called on the worker thread)."""
        cfg = self.config
        path = (self._plan_result or {}).get("path") or []
        tracker = self._make_tracker(goal_pose, options)
        c0 = tracker.clock()
        w0 = time.perf_counter()
        out: Dict[str, Any] = dict(overrun=False, validated=None, failed_edge=None)
        try:
            validated, failed_edge = revalidate_path(
                tracker, q_snap, [x for x, _ in path[1:]], cfg.revalidation_budget
            )
            out.update(validated=validated, failed_edge=failed_edge)
        except PlannerOverrun:
            out.update(overrun=True, failed_edge=-1)
        except Exception as exc:  # never let the re-check kill the control loop
            out.update(failed_edge=-1, error=repr(exc))
        out["reval_cpu"] = tracker.clock() - c0
        out["reval_wall"] = time.perf_counter() - w0
        return out

    def _start_revalidation(self, q, goal_pose, options, tick) -> None:
        """Thread mode: snapshot q and re-check the planned path off the control tick."""
        res = self._plan_result or {}
        self.telemetry["reval_start_tick"] = tick
        if res.get("overrun"):
            return self._abort("overrun")
        if res.get("path") is None:
            return self._abort("no_path" if "error" not in res else "planner_error")
        q_snap = np.asarray(q, dtype=float).copy()
        self._reval_q = q_snap
        self._reval_result = None
        goal_pose = np.asarray(goal_pose, dtype=float).copy()

        def run() -> None:
            self._reval_result = self._revalidate(q_snap, goal_pose, options)

        self.state = "revalidating"
        self._reval_thread = threading.Thread(
            target=run, name="embodik-waypoint-revalidation", daemon=True
        )
        self._reval_thread.start()

    def _poll_revalidation(self, q, goal_pose, options, tick) -> None:
        """Thread mode: once the background re-check finished, commit or abort.

        If joint drift since the revalidation snapshot is within commit_drift_tol,
        commits directly in O(nq). If drift exceeds commit_drift_tol but stays within
        commit_bridge_max_drift, runs a short bounded bridge re-check from q to the
        revalidated start using the same SegmentTracker rules before committing;
        otherwise aborts with commit_drift.
        """
        thread = self._reval_thread
        if thread is not None:
            if thread.is_alive():
                return
            thread.join()
            self._reval_thread = None
        res = self._reval_result or dict(overrun=False, validated=None, failed_edge=-1)
        self.telemetry["commit_tick"] = tick
        self.telemetry["flag_to_commit_ticks"] = tick - int(self.telemetry["trigger_tick"])
        self.telemetry["reval_ticks"] = tick - int(self.telemetry["reval_start_tick"])
        self.telemetry["reval_cpu"] = res.get("reval_cpu")
        self.telemetry["reval_wall"] = res.get("reval_wall")
        if "error" in res:
            self.telemetry["error"] = res["error"]
        if res.get("overrun"):
            self.telemetry["reval_ok"] = False
            self.telemetry["reval_fail_edge"] = -1
            return self._abort("reval_overrun")
        validated = res.get("validated")
        if validated is None:
            self.telemetry["reval_ok"] = False
            self.telemetry["reval_fail_edge"] = res.get("failed_edge")
            return self._abort("reval_fail")
        self.telemetry["reval_ok"] = True
        q_now = np.asarray(q, dtype=float)
        drift = (
            float(np.max(np.abs(q_now - self._reval_q)))
            if self._reval_q is not None
            else float("inf")
        )
        self.telemetry["commit_drift"] = drift
        cfg = self.config
        if drift <= float(cfg.commit_drift_tol):
            self.telemetry["bridge_attempted"] = False
            self._begin_execution(validated)
            return
        if not (
            drift <= float(cfg.commit_bridge_max_drift) and float(cfg.commit_bridge_budget) > 0.0
        ):
            self.telemetry["bridge_attempted"] = False
            self.telemetry["bridge_ok"] = False
            return self._abort("commit_drift")
        # Short bounded bridge re-check from q_now to the revalidated path's start.
        self.telemetry["bridge_attempted"] = True
        tracker = self._make_tracker(goal_pose, options)
        w0 = time.perf_counter()
        c0 = tracker.clock()
        x_now = tracker.position(q_now)
        x_snap = np.asarray(validated[0][0], dtype=float)
        try:
            ok, _ = tracker.track(q_now, x_now, x_snap, c0 + float(cfg.commit_bridge_budget))
        except PlannerOverrun:
            ok = False
        except Exception as exc:
            self.telemetry["bridge_error"] = repr(exc)
            ok = False
        self.telemetry["bridge_wall"] = time.perf_counter() - w0
        self.telemetry["bridge_cpu"] = tracker.clock() - c0
        self.telemetry["bridge_ok"] = bool(ok)
        if not ok:
            return self._abort("commit_drift")
        self._begin_execution([(x_now, q_now.copy())] + list(validated))

    def _begin_execution(self, validated) -> None:
        self.telemetry["exec_ticks"] = 0
        self.telemetry["segments_done"] = 0
        interrupt = getattr(self.solver, "interrupt_certified_bend", None)
        if callable(interrupt):
            interrupt()  # the commit preempts a bend in progress
        self._exec = _Execution(path=validated)
        self.state = "executing"

    def _commit(self, q, goal_pose, options, tick) -> None:
        cfg = self.config
        res = self._plan_result or {}
        self.telemetry["commit_tick"] = tick
        self.telemetry["flag_to_commit_ticks"] = tick - int(self.telemetry["trigger_tick"])
        if res.get("overrun"):
            return self._abort("overrun")
        path = res.get("path")
        if path is None:
            return self._abort("no_path" if "error" not in res else "planner_error")
        tracker = self._make_tracker(goal_pose, options)
        c0 = tracker.clock()
        try:
            validated, failed_edge = revalidate_path(
                tracker, q, [x for x, _ in path[1:]], cfg.revalidation_budget
            )
        except PlannerOverrun:
            validated, failed_edge = None, -1
        self.telemetry["reval_cpu"] = tracker.clock() - c0
        if validated is None:
            self.telemetry["reval_ok"] = False
            self.telemetry["reval_fail_edge"] = failed_edge
            return self._abort("reval_fail")
        self.telemetry["reval_ok"] = True
        self._begin_execution(validated)

    def _abort(self, outcome: str) -> None:
        self.telemetry["outcome"] = outcome
        self.state = "done"
        self._exec = None

    def _execute_tick(self, q, goal_pose, options, tick):
        cfg = self.config
        ex = self._exec
        assert ex is not None
        dt = _tick_seconds(options, self.solver)
        final = ex.segment == len(ex.path) - 1
        xw = np.asarray(ex.path[ex.segment][0], dtype=float)
        tracker = self._make_tracker(goal_pose, options)
        q_now = np.asarray(q, dtype=float)
        if ex.ew0 is None:
            ex.ew0 = float(np.linalg.norm(tracker.position(q_now) - xw))
            ex.integral, ex.n, ex.history = 0.0, 0, []
        pose = np.asarray(goal_pose, dtype=float).copy()
        if not final:
            pose[:3, 3] = xw
        result = self.solver.solve_position_step(
            q_now, pose, self.task_name, _scale_options(options)
        )
        x = tracker.position(np.asarray(result.q_solution, dtype=float))
        ex.n += 1
        self.telemetry["exec_ticks"] += 1
        goal = np.asarray(goal_pose, dtype=float)[:3, 3]
        if float(np.linalg.norm(x - goal)) < cfg.goal_tolerance:
            self.telemetry["segments_done"] = ex.segment
            self.telemetry["commit_to_goal_ticks"] = tick + 1 - int(self.telemetry["commit_tick"])
            self._abort("goal")
            return result
        ew = float(np.linalg.norm(x - xw))
        delta = max(0.0, ew - ex.ew0)
        ex.integral += delta * dt
        if (
            delta > cfg.epsilon
            or (ex.n * dt > cfg.duration and delta > 0.0)
            or ex.integral > cfg.total_budget
        ):
            self.telemetry["segments_done"] = ex.segment - 1
            self._abort("cert_abort")
            return result
        if not final and ew < cfg.waypoint_tolerance:
            self.telemetry["segments_done"] = ex.segment
            ex.segment += 1
            ex.ew0 = None
            return result
        ex.history.append(ew)
        if (
            len(ex.history) > cfg.stall_ticks
            and ex.history[-cfg.stall_ticks - 1] - ew < cfg.stall_progress
        ):
            self.telemetry["segments_done"] = ex.segment - 1
            self._abort("stall")
            return result
        if ex.n * dt >= cfg.horizon:
            self.telemetry["segments_done"] = ex.segment - 1
            self._abort("horizon")
            return result
        return result
