#!/usr/bin/env python3
"""Held-out / full-method benchmark for CERTIFIED_BEND on Franka scenes (process-pool parallel).

  gen     build held-out scenes (frozen parameters) and filter them with an independent IK oracle
  run     run methods x scenes in a process pool
  report  markdown tables from results.json

Examples:
  python scripts/benchmark_certified_bend_suite.py gen --out heldout --per-family 40
  python scripts/benchmark_certified_bend_suite.py run --scenes heldout/scenes.json --out heldout/run
  python scripts/benchmark_certified_bend_suite.py run --scenes heldout/scenes.json --out heldout/stress --stress
  python scripts/benchmark_certified_bend_suite.py report --results heldout/run/results.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import benchmark_certified_bend as b
import certified_bend_methods as M
import certified_bend_scenes as S
import numpy as np

import embodik as eik


def goal_at(scene, k, stress):
    """Goal position/orientation at tick k. Stress scenes drift the goal away for 2 s after tick 100."""
    pos = np.asarray(scene["target"], float).copy()
    if stress and k >= 100:
        direction = float(stress) * np.array([0.04, 0.03 if scene["idx"] % 2 == 0 else -0.03, 0.0])
        pos += direction * min((k - 100) * b.DT, 2.0)
    return pos


def run_episode(args):
    scene, method, stress, noise = args
    nrng = np.random.default_rng(scene["idx"])
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    robot, solver = S.make_solver(scene)
    mon_robot, mon_solver = S.make_solver(scene)
    options = M.configure(method, solver)
    M.attach_workers(method, solver, lambda: S.make_solver(scene)[1])
    R = np.asarray(scene["R"])
    q = np.asarray(scene["q_start"], float)
    lo, hi = [np.asarray(x) for x in robot.get_joint_limits()]
    vlim = np.asarray(robot.get_velocity_limits())
    qp = M.WeightedQP(robot, solver) if method == "weighted_QP" else None
    pe, oe, ms, dmin = [], [], [], []
    commits = aborts = 0
    reasons = []
    used = 0.0
    viol_clear = viol_joint = viol_vel = 0
    first_goal = None
    for k in range(b.TICKS):
        gp = goal_at(scene, k, stress)
        goal = eik.SE3(R, gp)
        t0 = time.perf_counter()
        if qp is not None:
            qn = qp.step(q, gp, R)
            r = None
        else:
            r = solver.solve_position_step(q, goal, "ee_task", options)
            qn = np.asarray(r.q_solution, float)
        ms.append(1e3 * (time.perf_counter() - t0))
        if np.any(qn < lo - 1e-6) or np.any(qn > hi + 1e-6):
            viol_joint += 1
        if np.any(np.abs(qn - q) / b.DT > vlim * 1.05 + 1e-6):
            viol_vel += 1
        q = qn
        if (
            noise > 0.0
        ):  # tracking-disturbance stress: the bend monitor must catch deviations from the rollout
            q = np.clip(q + nrng.normal(0.0, noise, q.shape), lo, hi)
        mon_robot.update_configuration(q)
        p = mon_robot.get_frame_pose(b.EE)
        pe.append(float(np.linalg.norm(np.asarray(p.translation) - gp)))
        rel = np.asarray(p.rotation).T @ R
        oe.append(float(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))
        d = float(mon_robot.compute_min_collision_distance())
        dmin.append(d)
        if d < b.MIN_DIST - 1e-3:
            viol_clear += 1
        if first_goal is None and pe[-1] < b.POS_TOL and oe[-1] < b.ORI_TOL:
            first_goal = k
        if r is not None:
            commits += int(r.certified_bend_certificate_ok)
            if r.certified_bend_aborted:
                aborts += 1
                reasons.append(r.certified_bend_abort_reason)
            used = max(used, float(r.certified_bend_budget_used))
    pe_a, ms_a = np.asarray(pe), np.asarray(ms)
    success = bool(pe_a[-1] < b.POS_TOL and oe[-1] < b.ORI_TOL)
    window = int(round(1.0 / b.DT))
    stall = (not success) and abs(pe_a[-1] - pe_a[-1 - window]) < 0.002
    return dict(
        idx=scene["idx"], family=scene["family"], method=method, stress=stress, success=success, stall=bool(stall),
        time_to_goal=None if first_goal is None else first_goal * b.DT, final_pos=float(pe_a[-1]),
        max_regression=float(np.max(pe_a - np.minimum.accumulate(pe_a))), min_clearance=float(min(dmin)),
        viol_clearance_ticks=viol_clear, viol_joint_ticks=viol_joint, viol_velocity_ticks=viol_vel,
        ms_p50=float(np.percentile(ms_a, 50)), ms_p99=float(np.percentile(ms_a, 99)), ms_max=float(ms_a.max()),
        ms_all=[round(x, 3) for x in ms_a[::4]], bend_commits=commits, bend_aborts=aborts, abort_reasons=reasons,
        budget_used=used,
    )  # fmt: skip


def cmd_gen(a):
    if a.seed_base:
        S.SEED_BASE = (
            a.seed_base
        )  # build_one reads the module attribute; Pool workers fork after this
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "frozen_params.json").write_text(json.dumps(S.frozen_params(), indent=1))
    jobs = [(fi * 1000 + i, fam) for fi, fam in enumerate(S.FAMILIES) for i in range(a.per_family)]
    # idx encodes family and index; the seed is SEED_BASE + idx.
    with Pool(a.procs) as pool:
        rows = pool.map(S.build_one, jobs, chunksize=1)
    (out / "scenes_all.json").write_text(json.dumps(rows))
    keep = [r for r in rows if r["feasible"]]
    (out / "scenes.json").write_text(json.dumps(keep))
    print("family: generated / kept")
    for fam in S.FAMILIES:
        print(
            f"  {fam}: {sum(r['family'] == fam for r in rows)} / {sum(r['family'] == fam for r in keep)}"
        )


def pctl(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def summarize(rows, methods):
    lines = [
        "| Method | n | Success | Stall | Time to goal s (median, successes) | Max primary regression m (max / median) | "
        "Min clearance m | Hard violations (clear / joint / vel ticks) | Latency ms p50 / p99 / max | Bends committed / aborted | Budget used (mean of max) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        n = len(rs)
        succ = sum(r["success"] for r in rs)
        stall = sum(r["stall"] for r in rs)
        ttg = [r["time_to_goal"] for r in rs if r["success"] and r["time_to_goal"] is not None]
        reg = np.array([r["max_regression"] for r in rs])
        allms = np.concatenate([r["ms_all"] for r in rs])
        lines.append(
            f"| {m} | {n} | {succ}/{n} ({100 * succ / n:.0f}%) | {stall}/{n} ({100 * stall / n:.0f}%) | "
            f"{np.median(ttg) if ttg else float('nan'):.2f} | {reg.max():.3f} / {np.median(reg):.3f} | "
            f"{min(r['min_clearance'] for r in rs):.4f} | "
            f"{sum(r['viol_clearance_ticks'] for r in rs)} / {sum(r['viol_joint_ticks'] for r in rs)} / {sum(r['viol_velocity_ticks'] for r in rs)} | "
            f"{pctl(allms, 50):.2f} / {pctl(allms, 99):.2f} / {max(r['ms_max'] for r in rs):.1f} | "
            f"{sum(r['bend_commits'] for r in rs)} / {sum(r['bend_aborts'] for r in rs)} | {np.mean([r['budget_used'] for r in rs]):.3f} |"
        )
    return "\n".join(lines)


def cmd_run(a):
    scenes = json.loads(Path(a.scenes).read_text())
    if a.idx:
        keep = {int(x) for x in a.idx.split(",")}
        scenes = [sc for sc in scenes if sc["idx"] in keep]
    if a.limit:
        scenes = scenes[: a.limit]
    methods = a.methods.split(",") if a.methods else (M.STRESS_METHODS if a.stress else M.METHODS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(sc, m, a.stress_mag if a.stress else 0.0, a.noise) for m in methods for sc in scenes]
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = pool.map(run_episode, jobs, chunksize=1)
    (out / "results.json").write_text(json.dumps(rows))
    table = summarize(rows, methods)
    (out / "summary.md").write_text(table + "\n")
    print(table)
    print(f"{len(rows)} episodes in {time.time() - t0:.0f} s on {a.procs} processes")


def cmd_report(a):
    rows = json.loads(Path(a.results).read_text())
    methods = [m for m in dict.fromkeys(r["method"] for r in rows)]
    print(summarize(rows, methods))
    fams = sorted({r["family"] for r in rows})
    for fam in fams:
        print(f"\n### {fam}")
        print(summarize([r for r in rows if r["family"] == fam], methods))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", default="certified_bend_heldout")
    g.add_argument("--per-family", type=int, default=40)
    g.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    g.add_argument(
        "--seed-base", type=int, default=0, help="override the scene seed base (fresh held-out set)"
    )
    r = sub.add_parser("run")
    r.add_argument("--scenes", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--methods", default="")
    r.add_argument("--stress", action="store_true")
    r.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="per-tick joint disturbance std (rad) added after each step",
    )
    r.add_argument(
        "--stress-mag", type=float, default=1.0, help="goal drift multiplier (1 = 8 cm / 2 s)"
    )
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--idx", default="", help="comma-separated scene idx filter")
    r.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    a = ap.parse_args()
    {"gen": cmd_gen, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
