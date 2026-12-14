"""Method registry and a plain weighted-QP baseline for the CERTIFIED_BEND benchmarks (Franka scenes)."""

from __future__ import annotations

import benchmark_certified_bend as b  # noqa: E402
import numpy as np

import embodik as eik

METHODS = [
    "SCALE",
    "SCALE_noWF",
    "SCALE_ELASTIC",
    "SCALE+band",
    "MIN_ERROR",
    "SCALE+MINERR_fb",
    "SCALE+posture_retry",
    "weighted_QP",
    "CERTIFIED_BEND",
    "CERTIFIED_BEND+band",
    "CB_async30",
    "CB_prior_accept1",
]
STRESS_METHODS = ["SCALE", "CERTIFIED_BEND", "CB_tight"]

# Plan indices that won most often on the tuning set (profile/winners.py: 13, 3, 11, 7, 1).
TUNING_PLAN_PRIOR = [13, 3, 11, 7, 1]


def configure(method, solver):
    """Return PositionStepOptions for `method` after applying solver-level configuration."""
    o = b.step_options("SCALE")
    if method == "SCALE_noWF":
        cfg = solver.runtime_config()
        cfg.weighted_fallback_enabled = False
        solver.configure_runtime(cfg)
    elif method == "SCALE_ELASTIC":
        o.primary_solve_mode = eik.TaskSolveMode.SCALE_ELASTIC
    elif method == "SCALE+band":
        solver.enable_elastic_band(0.05)
        solver.configure_elastic_band(0.05, 0.01, 0.2, 3, True)
    elif method == "MIN_ERROR":
        o.primary_solve_mode = eik.TaskSolveMode.MIN_ERROR
    elif method == "SCALE+MINERR_fb":
        o.primary_allow_min_error_fallback = True
    elif method == "SCALE+posture_retry":
        o.allow_best_effort_posture_retry = True
    elif method in (
        "CERTIFIED_BEND",
        "CERTIFIED_BEND+band",
        "CB_async30",
        "CB_prior_accept1",
        "CB_tight",
        "CB+MINERR_fb",
    ):
        o = b.step_options("CERTIFIED_BEND")
        if method == "CERTIFIED_BEND+band":
            o.elastic_band = True
        if method == "CB+MINERR_fb":  # exploratory: CB composed with the min-error fallback
            o.primary_allow_min_error_fallback = True
        if method == "CB_tight":
            o.bend_epsilon, o.bend_duration, o.bend_total_budget = 0.05, 1.0, 0.02
        if method in ("CB_async30", "CB_prior_accept1"):
            # Deterministic equivalent of 7 worker threads + 0.3 s asynchronous commit.
            solver.configure_certified_bend(1.0, 30, False, False, 0, True)
    return o


def attach_workers(method, solver, make_worker):
    """CB_async30 / CB_prior_accept1 use one inline worker (identical results to threads)."""
    if method in ("CB_async30", "CB_prior_accept1"):
        solver.set_certified_bend_workers([make_worker()])
        if method == "CB_prior_accept1":
            solver.set_certified_bend_plan_priority(TUNING_PLAN_PRIOR)
            solver.set_certified_bend_accept_first(True)


class WeightedQP:
    """Plain damped weighted least-squares IK with one linearised min-distance row.

    minimise ||W (J dq - v)||^2 + lam ||dq||^2 + mu ||q + dq - q_home||^2
    s.t.     joint limits, |dq| <= vmax dt, d0 + g.dq >= margin   (g: finite-difference gradient of the min distance)
    A backtracking check on the exact min distance halves dq until it is safe, else the step is held.
    Deliberately independent of EmbodiK's solver stack (no SCALE, no stall handler, no weighted fallback).
    """

    def __init__(
        self,
        robot,
        dist_solver,
        locked=(7, 8),
        gain=b.GAIN,
        lam=1e-3,
        mu=1e-4,
        margin=b.MIN_DIST + 0.003,
    ):
        self.robot, self.ds, self.gain, self.lam, self.mu, self.margin = (
            robot,
            dist_solver,
            gain,
            lam,
            mu,
            margin,
        )
        self.lo, self.hi = [np.asarray(x) for x in robot.get_joint_limits()]
        self.vmax = np.asarray(robot.get_velocity_limits())
        self.free = [i for i in range(robot.nq) if i not in locked]
        self.q_home = b.HOME_Q.copy()
        self.nq = robot.nq

    def error(self, q, goal_pos, goal_R):
        self.robot.update_configuration(q)
        p = self.robot.get_frame_pose(b.EE)
        e_pos = np.asarray(goal_pos) - np.asarray(p.translation)
        Rrel = np.asarray(goal_R) @ np.asarray(p.rotation).T
        c = np.clip((np.trace(Rrel) - 1) / 2, -1, 1)
        th = np.arccos(c)
        if th < 1e-9:
            e_rot = np.zeros(3)
        else:
            axis = np.array(
                [Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]]
            )
            n = np.linalg.norm(axis)
            e_rot = th * axis / n if n > 1e-9 else np.zeros(3)
        return np.concatenate([e_pos, e_rot])

    def dist(self, q):
        d = self.ds.evaluate_min_collision_distance(q)
        return float(d) if d is not None else 1e9

    def step(self, q, goal_pos, goal_R, dt=b.DT):
        from scipy.optimize import minimize

        e = self.error(q, goal_pos, goal_R)
        J = np.asarray(self.robot.get_frame_jacobian(b.EE))[:, self.free]
        v = self.gain * e
        idx = self.free
        lo = np.maximum(self.lo[idx] - q[idx], -self.vmax[idx] * dt)
        hi = np.minimum(self.hi[idx] - q[idx], self.vmax[idx] * dt)
        W = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
        A = W @ J
        y = W @ v * dt
        H = A.T @ A + (self.lam + self.mu) * np.eye(len(idx))
        f = -(A.T @ y) - self.mu * (self.q_home[idx] - q[idx])
        cons = []
        d0 = self.dist(q)
        if d0 < 0.15:
            g = np.zeros(len(idx))
            h = 1e-4
            for k, j in enumerate(idx):
                qp = q.copy()
                qp[j] += h
                g[k] = (self.dist(qp) - d0) / h
            cons.append(
                {
                    "type": "ineq",
                    "fun": lambda x, g=g, d0=d0: d0 + g @ x - self.margin,
                    "jac": lambda x, g=g: g,
                }
            )
        x0 = np.clip(np.zeros(len(idx)), lo, hi)
        res = minimize(
            lambda x: 0.5 * x @ H @ x + f @ x,
            x0,
            jac=lambda x: H @ x + f,
            bounds=list(zip(lo, hi)),
            constraints=cons,
            method="SLSQP",
            options=dict(maxiter=30, ftol=1e-10),
        )
        dq = np.zeros(self.nq)
        dq[idx] = res.x if np.all(np.isfinite(res.x)) else 0.0
        scale = 1.0
        for _ in range(8):
            qn = q + scale * dq
            if self.dist(qn) >= b.MIN_DIST - 1e-3 or d0 < b.MIN_DIST - 1e-3 and self.dist(qn) >= d0:
                return qn
            scale *= 0.5
        return q.copy()
