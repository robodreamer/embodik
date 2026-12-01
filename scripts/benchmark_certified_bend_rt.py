#!/usr/bin/env python3
"""Real-time (threaded, non-blocking) CERTIFIED_BEND benchmark: Franka and RB-Y1, one process, paced at 100 Hz.

Every method runs serially in ONE process, paced to the control period, so latency numbers are comparable
(background rollout threads only compete with the control thread for cores, never with other episodes).
Violation metrics are identical for both robots: a second solver's evaluate_min_collision_distance(q)
(the pairs the solver constrains) against margin - 1 mm; the stall handler's margin relaxation is reported
separately (ticks with stall_handler_is_relaxed()), as are ticks below the nominal margin.

  run    --robot franka|rby1 --scenes S.json --out DIR [--methods ...] [--limit N]
  nudge  --robot franka|rby1 --scenes S.json --out DIR      1 mm goal change while a search is pending
  report --results DIR/results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import embodik as eik  # noqa: E402

METHODS = ["SCALE", "SCALE+MINERR_fb", "CB_rt", "CB+fb_rt", "CB+fb_rt_eps05"]
N_WORKERS = 7
RT_CONFIG = (
    1.0,
    30,
    False,
    True,
    0,
    True,
    True,
)  # dt scale, commit delay, early stop, parallel, max cand, stall rec, nonblocking
MARGIN_SLACK = 1e-3
NOMINAL_SLACK = (
    2e-4  # solver holds the margin to ~1e-4 m; below-nominal = more than 0.2 mm under it
)
LAT_TARGET_MS = 10.0
SLOW_TICK_MS = 50.0


class Franka:
    name = "franka"

    def __init__(self):
        import benchmark_certified_bend as b
        import certified_bend_methods as M
        import certified_bend_scenes as S

        self.b, self.M, self.S = b, M, S
        self.dt, self.ticks, self.margin = b.DT, b.TICKS, b.MIN_DIST
        self.pos_tol, self.ori_tol = b.POS_TOL, b.ORI_TOL

    def build(self, scene):
        _, solver = self.S.make_solver(scene)
        _, mon = self.S.make_solver(scene)
        return dict(
            solver=solver,
            mon_solver=mon,
            mon_robot=self.S.make_solver(scene)[0],
            q0=np.asarray(scene["q_start"], float),
            make_worker=lambda: self.S.make_solver(scene)[1],
            R=np.asarray(scene["R"]),
            target=np.asarray(scene["target"], float),
        )

    def goal(self, ctx, shift=(0.0, 0.0, 0.0)):
        return eik.SE3(ctx["R"], ctx["target"] + np.asarray(shift))

    def step(self, ctx, q, goal, o):
        return ctx["solver"].solve_position_step(q, goal, "ee_task", o)

    def error(self, ctx, q, goal_shift=(0.0, 0.0, 0.0)):
        return self.S.tool_error(ctx["mon_robot"], q, ctx["target"], ctx["R"])

    def options(self, method):
        o = self.b.step_options("CERTIFIED_BEND" if method.startswith("CB") else "SCALE")
        self._apply(method, o)
        return o

    @staticmethod
    def _apply(method, o):
        if "fb" in method:
            o.primary_allow_min_error_fallback = True
        if method.endswith("eps05"):
            o.bend_epsilon = 0.05

    def extra_viol(self, ctx, q):
        return 0


class RbY1:
    name = "rby1"

    def __init__(self):
        import benchmark_certified_bend_rby1 as R

        self.R = R
        self.dt, self.ticks, self.margin = R.DT, 1000, R.MIN_DIST
        self.pos_tol, self.ori_tol = R.POS_TOL, R.ORI_TOL

    def build(self, scene):
        R = self.R
        S, Mn = R.make_solver(scene), R.make_solver(scene)
        T = R.targets_of(scene, R.ready_pose(S))
        return dict(
            solver=S["solver"],
            mon_solver=Mn["solver"],
            mon_robot=Mn["robot"],
            q0=S["q0"].copy(),
            make_worker=lambda: R.make_solver(scene)["solver"],
            T=T,
            poly=S["poly"],
        )

    def goal(self, ctx, shift=(0.0, 0.0, 0.0)):
        T = {t: m.copy() for t, m in ctx["T"].items()}
        for m in T.values():
            m[:3, 3] += np.asarray(shift)
        return self.R.task_targets(T)

    def step(self, ctx, q, goal, o):
        return ctx["solver"].solve_position_step(q, goal, o)

    def error(self, ctx, q, goal_shift=(0.0, 0.0, 0.0)):
        pe, oe, _ = self.R.errors(ctx["mon_robot"], q, ctx["T"])
        return pe, oe

    def options(self, method):
        R = self.R
        base = "CB_rt" if method.startswith("CB") else "SCALE"
        o = R.options_for(base, ctx_solver_stub)
        if "fb" in method:
            o.primary_allow_min_error_fallback = True
        if method.endswith("eps05"):
            o.bend_epsilon = 0.05
        return o

    def extra_viol(self, ctx, q):
        return int(self.R.com_margin(ctx["mon_robot"], q, ctx["poly"]) < -1e-3)


class _Stub:
    def configure_certified_bend(self, *a, **k):
        pass

    def enable_elastic_band(self, *a, **k):
        pass

    def configure_elastic_band(self, *a, **k):
        pass


ctx_solver_stub = _Stub()
ROBOTS = {"franka": Franka, "rby1": RbY1}


def attach_rt(ctx, method):
    if method.startswith("CB"):
        ctx["solver"].set_certified_bend_workers([ctx["make_worker"]() for _ in range(N_WORKERS)])
        ctx["solver"].configure_certified_bend(*RT_CONFIG)


def run_episode(rob, scene, method):
    ctx = rob.build(scene)
    attach_rt(ctx, method)
    o = rob.options(method)
    solver, mon = ctx["solver"], ctx["mon_solver"]
    goal = rob.goal(ctx)
    q = ctx["q0"].copy()
    ms, dmin, pe, oe = [], [], [], []
    viol = below = relaxed = viol_extra = commits = aborts = bend_ticks = first = 0
    first = None
    used = 0.0
    slow = []
    flag_relaxed = 0
    deadline = time.perf_counter()
    for k in range(rob.ticks):
        t0 = time.perf_counter()
        r = rob.step(ctx, q, goal, o)
        ms.append(1e3 * (time.perf_counter() - t0))
        if ms[-1] > SLOW_TICK_MS:  # per-tick evidence for outliers
            slow.append(
                dict(
                    tick=k,
                    ms=round(ms[-1], 1),
                    search_ms=round(float(r.certified_bend_search_time_ms), 2),
                    pending=bool(r.certified_bend_search_pending),
                    status=str(r.status),
                    candidates=int(r.certified_bend_candidates_evaluated),
                )
            )
        q = np.asarray(r.q_solution, float)
        flag_relaxed += int(solver.stall_handler_is_relaxed())
        # stall_handler_is_relaxed() stayed False while current_min_distance sat at 27 mm (see
        # known issues), so relaxation is read from the handler's current margin instead.
        relaxed += int(solver.stall_handler_current_min_distance() < rob.margin - NOMINAL_SLACK / 2)
        d = float(mon.evaluate_min_collision_distance(q))
        dmin.append(d)
        viol += int(d < rob.margin - MARGIN_SLACK)
        below += int(d < rob.margin - NOMINAL_SLACK)
        viol_extra += rob.extra_viol(ctx, q)
        p, a = rob.error(ctx, q)
        pe.append(p)
        oe.append(a)
        if first is None and p < rob.pos_tol and a < rob.ori_tol:
            first = k
        commits += int(r.certified_bend_certificate_ok)
        aborts += int(r.certified_bend_aborted)
        bend_ticks += int(r.certified_bend_active)
        used = max(used, float(r.certified_bend_budget_used))
        deadline += rob.dt
        slack = deadline - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        else:
            deadline = time.perf_counter()
    ms_a = np.asarray(ms)
    success = bool(pe[-1] < rob.pos_tol and oe[-1] < rob.ori_tol)
    return dict(
        idx=scene["idx"], family=scene["family"], robot=rob.name, method=method, success=success,
        time_to_goal=None if first is None else first * rob.dt, final_pos=float(pe[-1]),
        min_clearance=float(min(dmin)), viol_ticks=viol, below_nominal_ticks=below,
        relax_ticks=relaxed, relax_flag_ticks=flag_relaxed, slow_ticks=slow, viol_extra_ticks=viol_extra,
        ms_p50=float(np.percentile(ms_a, 50)), ms_p99=float(np.percentile(ms_a, 99)), ms_max=float(ms_a.max()),
        ms_over10=int((ms_a > LAT_TARGET_MS).sum()), ms_all=[round(x, 3) for x in ms_a],
        bend_commits=commits, bend_aborts=aborts, bend_ticks=bend_ticks, budget_used=used,
    )  # fmt: skip


def run_nudge(rob, scene, method="CB_rt", shift=(0.0, 0.0, 1e-3)):
    """1 mm goal change 3 ticks after a rollout search launches; per-tick latency at/after the change."""
    ctx = rob.build(scene)
    attach_rt(ctx, method)
    o = rob.options(method)
    goal = rob.goal(ctx)
    q = ctx["q0"].copy()
    launched = nudge_tick = None
    lat = []
    deadline = time.perf_counter()
    for k in range(min(rob.ticks, 400)):
        if launched is not None and nudge_tick is None and k == launched + 3:
            goal = rob.goal(ctx, shift)
            nudge_tick = k
        t0 = time.perf_counter()
        r = rob.step(ctx, q, goal, o)
        ms = 1e3 * (time.perf_counter() - t0)
        lat.append(ms)
        q = np.asarray(r.q_solution, float)
        if launched is None and r.certified_bend_search_pending:
            launched = k
        if nudge_tick is not None and k >= nudge_tick + 40:
            break
        deadline += rob.dt
        slack = deadline - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        else:
            deadline = time.perf_counter()
    if nudge_tick is None:
        return dict(idx=scene["idx"], robot=rob.name, launched=None)
    return dict(
        idx=scene["idx"], robot=rob.name, launched=launched, nudge_tick=nudge_tick,
        nudge_ms=lat[nudge_tick], max_ms=float(max(lat)), max_ms_after=float(max(lat[nudge_tick:])),
        median_ms=float(np.median(lat)),
    )  # fmt: skip


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def summarize(rows, methods):
    lines = [
        "| Robot | Method | n | Success | Latency ms p50 / p99 / max | % ticks > 10 ms | "
        "Violation ticks (< margin-1mm) / eps. | Below-nominal ticks | Stall-handler relaxed ticks | Min clearance m | "
        "Bends committed / aborted | extra (CoM) viol ticks |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for robot in sorted({r["robot"] for r in rows}):
        for m in methods:
            rs = [r for r in rows if r["method"] == m and r["robot"] == robot]
            if not rs:
                continue
            allms = np.concatenate([r["ms_all"] for r in rs])
            n = len(rs)
            succ = sum(r["success"] for r in rs)
            ve = sum(1 for r in rs if r["viol_ticks"] > 0)
            lines.append(
                f"| {robot} | {m} | {n} | {succ}/{n} ({100 * succ / n:.0f}%) | "
                f"{pct(allms, 50):.2f} / {pct(allms, 99):.2f} / {allms.max():.1f} | "
                f"{100 * (allms > LAT_TARGET_MS).mean():.2f} | "
                f"{sum(r['viol_ticks'] for r in rs)} / {ve} | {sum(r['below_nominal_ticks'] for r in rs)} | "
                f"{sum(r['relax_ticks'] for r in rs)} | {min(r['min_clearance'] for r in rs):.4f} | "
                f"{sum(r['bend_commits'] for r in rs)} / {sum(r['bend_aborts'] for r in rs)} | "
                f"{sum(r['viol_extra_ticks'] for r in rs)} |"
            )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "nudge"):
        p = sub.add_parser(name)
        p.add_argument("--robot", required=True, choices=list(ROBOTS))
        p.add_argument("--scenes", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--methods", default=",".join(METHODS))
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--idx", default="")
        p.add_argument("--repeat", type=int, default=1, help="repeat every episode (soak test)")
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    a = ap.parse_args()
    if a.cmd == "report":
        rows = json.loads(Path(a.results).read_text())
        print(summarize(rows, list(dict.fromkeys(r["method"] for r in rows))))
        return
    rob = ROBOTS[a.robot]()
    scenes = json.loads(Path(a.scenes).read_text())
    if a.idx:
        keep = {int(x) for x in a.idx.split(",")}
        scenes = [s for s in scenes if s["idx"] in keep]
    if a.limit:
        scenes = scenes[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    if a.cmd == "run":
        for m in a.methods.split(","):
            for sc in [sc for sc in scenes for _ in range(a.repeat)]:
                rows.append(run_episode(rob, sc, m))
                print(m, sc["idx"], rows[-1]["success"], f"{time.time() - t0:.0f}s", flush=True)
                (out / "results.json").write_text(json.dumps(rows))
        table = summarize(rows, a.methods.split(","))
        (out / "summary.md").write_text(table + "\n")
        print(table)
    else:
        for sc in scenes:
            rows.append(run_nudge(rob, sc))
            print(rows[-1], flush=True)
        (out / "nudge.json").write_text(json.dumps(rows))
        got = [r for r in rows if r.get("launched") is not None]
        if got:
            print(
                f"{a.robot}: {len(got)}/{len(rows)} episodes launched a search; nudge-tick latency max "
                f"{max(r['nudge_ms'] for r in got):.2f} ms, episode max {max(r['max_ms'] for r in got):.2f} ms"
            )


if __name__ == "__main__":
    main()
