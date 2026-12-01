#!/usr/bin/env python3
"""Benchmark the experimental CERTIFIED_BEND mode on Franka corner scenes.

Panda + one injected box obstacle (a shelf slab with the target underneath, or
a low wall with the target behind it), gripper pointing down. Every method runs
solve_position_step with the same collision constraint and stall handler:

  SCALE            primary_solve_mode=SCALE
  SCALE_ELASTIC    primary_solve_mode=SCALE_ELASTIC
  SCALE+fallback   SCALE with primary_allow_min_error_fallback=True
  CERTIFIED_BEND   primary_solve_mode=CERTIFIED_BEND with a bend budget

Metrics per episode: success (pos < 1 cm and ori < 3 deg at the end), stall
(not successful and < 2 mm progress over the last second), max primary
regression (largest rise of the position error above its running best) and
per-tick solve_position_step wall time.

Usage:
  python scripts/benchmark_certified_bend.py --out certified_bend_results
  python scripts/benchmark_certified_bend.py --only 8,12,26 --methods SCALE,CERTIFIED_BEND
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import embodik as eik

HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.02, 0.02])
EE = "panda_hand"
MIN_DIST = 0.03
DT = 0.01
TICKS = 600
GAIN = 5.0
POS_TOL = 0.01
ORI_TOL = np.deg2rad(3.0)
LOCKED = [7, 8]  # fingers
R_DOWN = np.diag([1.0, -1.0, -1.0])

# Bend budget used for CERTIFIED_BEND.
BEND_EPSILON = 0.25  # m
BEND_DURATION = 2.5  # s
BEND_TOTAL_BUDGET = 0.6  # m*s
BEND_HORIZON = 1.5  # s

# Scenario ids (of 200 generated with seed 0) for which a 16-seed collision-
# aware IK oracle found a collision-free goal configuration.
GOAL_FEASIBLE_IDS = [
    2, 3, 4, 5, 7, 8, 9, 11, 12, 17, 19, 21, 24, 25, 26, 31, 33, 39, 41, 43,
    45, 47, 49, 50, 57, 63, 65, 66, 67, 69, 71, 72, 81, 85, 86, 89, 90, 91, 93,
    97, 98, 105, 111, 113, 115, 116, 117, 119, 121, 123, 131, 133, 135, 137,
    141, 142, 144, 150, 153, 155, 157, 161, 162, 163, 165, 166, 167, 169, 171,
    172, 179, 180, 181, 185, 189, 193, 194, 195, 199,
]  # fmt: skip

METHODS = ["SCALE", "SCALE_ELASTIC", "SCALE+fallback", "CERTIFIED_BEND"]


def make_scenarios(n=200, seed=0):
    """Shelf (even ids) and wall (odd ids) corner scenes."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if i % 2 == 0:
            h = rng.uniform(0.45, 0.55)
            x0 = rng.uniform(0.38, 0.48)
            depth = rng.uniform(0.25, 0.40)
            width = rng.uniform(0.40, 0.80)
            yc = rng.uniform(-0.15, 0.15)
            box = dict(
                name="obstacle_shelf", center=(x0 + depth / 2, yc, h), size=(depth, width, 0.02)
            )
            target = np.array(
                [
                    x0 + rng.uniform(0.05, 0.5) * depth,
                    yc + rng.uniform(-0.3, 0.3) * width,
                    h - rng.uniform(0.18, 0.25),
                ]
            )
            family = "shelf"
        else:
            xw = rng.uniform(0.40, 0.50)
            hw = rng.uniform(0.25, 0.38)
            width = rng.uniform(0.50, 0.90)
            yc = rng.uniform(-0.15, 0.15)
            box = dict(name="obstacle_wall", center=(xw, yc, hw / 2), size=(0.02, width, hw))
            target = np.array(
                [
                    xw + rng.uniform(0.15, 0.28),
                    yc + rng.uniform(-0.3, 0.3) * width,
                    rng.uniform(0.15, 0.25),
                ]
            )
            family = "wall"
        out.append(dict(idx=i, family=family, box=box, target=target))
    return out


def scene_urdf(box) -> Path:
    from robot_descriptions import panda_description

    src = Path(panda_description.URDF_PATH)
    text = src.read_text().replace("package://example-robot-data/", str(src.parents[3]) + "/")
    sx, sy, sz = box["size"]
    cx, cy, cz = box["center"]
    text = text.replace(
        "</robot>",
        f"""
  <link name="{box['name']}">
    <collision><geometry><box size="{sx} {sy} {sz}"/></geometry></collision>
  </link>
  <joint name="{box['name']}_joint" type="fixed">
    <parent link="panda_link0"/><child link="{box['name']}"/>
    <origin xyz="{cx} {cy} {cz}"/>
  </joint>
</robot>""",
    )
    cache = Path(tempfile.gettempdir()) / "embodik_certified_bend_bench"
    cache.mkdir(exist_ok=True)
    out = cache / f"panda_{hashlib.md5(text.encode()).hexdigest()[:12]}.urdf"
    if not out.exists():
        out.write_text(text)
    return out


def _link_index(name):
    m = re.search(r"link_?([0-9]+)", name.lower())
    return int(m.group(1)) if m else None


def collision_exclusions(robot, obstacle):
    """Panda adjacency exclusions (as in examples/02) plus obstacle vs base."""
    excl = []
    for a, b in robot.get_collision_pair_names():
        al, bl = a.lower(), b.lower()
        a_obs, b_obs = obstacle in al, obstacle in bl
        if a_obs or b_obs:
            other = bl if a_obs else al
            if "link0" in other or "link1" in other:
                excl.append((a, b))
            continue
        a_ee = any(t in al for t in ("finger", "hand"))
        b_ee = any(t in bl for t in ("finger", "hand"))
        if a_ee and b_ee:
            excl.append((a, b))
            continue
        ia, ib = _link_index(al), _link_index(bl)
        if a_ee != b_ee:
            other = ib if a_ee else ia
            if other is not None and other >= 5:
                excl.append((a, b))
            continue
        if ia is not None and ib is not None and abs(ia - ib) <= 2:
            excl.append((a, b))
    return excl


def make_solver(scene):
    robot = eik.RobotModel(str(scene_urdf(scene["box"])), floating_base=False)
    excl = collision_exclusions(robot, scene["box"]["name"])
    robot.apply_collision_exclusions(excl)
    solver = eik.KinematicsSolver(robot)
    solver.dt = DT
    config = solver.runtime_config()
    config.enable_auto_task_layout = True
    solver.configure_runtime(config)
    solver.set_collision_tuning_mode(eik.CollisionTuningMode.BALANCED)
    solver.enable_sphere_broadphase(True)
    ee = solver.add_frame_task("ee_task", EE)
    ee.priority = 0
    posture = solver.add_posture_task("posture_task")
    posture.priority = 1
    posture.weight = 0.1
    posture.solve_mode = eik.TaskSolveMode.MIN_ERROR
    posture.set_target_configuration(HOME_Q.copy())
    posture.set_controlled_joint_indices(list(range(7)))
    solver.configure_collision_constraint(
        min_distance=MIN_DIST, include_pairs=[], exclude_pairs=excl
    )
    solver.enable_stall_handler(MIN_DIST)
    return robot, solver


def step_options(method):
    o = eik.PositionStepOptions()
    o.position_gain = GAIN
    o.orientation_gain = GAIN
    o.max_steps = 1
    o.stall_recovery = True
    o.locked_joint_indices = LOCKED
    o.primary_solve_mode = eik.TaskSolveMode.SCALE
    if method == "SCALE_ELASTIC":
        o.primary_solve_mode = eik.TaskSolveMode.SCALE_ELASTIC
    elif method == "SCALE+fallback":
        o.primary_allow_min_error_fallback = True
    elif method == "CERTIFIED_BEND":
        o.primary_solve_mode = eik.TaskSolveMode.CERTIFIED_BEND
        o.bend_epsilon = BEND_EPSILON
        o.bend_duration = BEND_DURATION
        o.bend_total_budget = BEND_TOTAL_BUDGET
        o.bend_horizon = BEND_HORIZON
    return o


def run_episode(args):
    idx, method, trace_dir = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    scene = make_scenarios()[idx]
    _, solver = make_solver(scene)
    monitor, _ = make_solver(scene)  # metrics never touch solver state
    goal = eik.SE3(R_DOWN, scene["target"])
    options = step_options(method)
    q = HOME_Q.copy()
    qs, pe, oe, ms, dmin, active, delta, used = [], [], [], [], [], [], [], []
    commits = aborts = 0
    abort_reasons = []
    for _ in range(TICKS):
        t0 = time.perf_counter()
        r = solver.solve_position_step(q, goal, "ee_task", options)
        ms.append(1e3 * (time.perf_counter() - t0))
        q = np.asarray(r.q_solution, dtype=float)
        qs.append(q)
        monitor.update_configuration(q)
        pose = monitor.get_frame_pose(EE)
        pe.append(float(np.linalg.norm(np.asarray(pose.translation) - scene["target"])))
        rel = np.asarray(pose.rotation).T @ R_DOWN
        oe.append(float(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))
        dmin.append(float(monitor.compute_min_collision_distance()))
        active.append(bool(r.certified_bend_active))
        delta.append(float(r.certified_bend_delta))
        used.append(float(r.certified_bend_budget_used))
        commits += int(r.certified_bend_certificate_ok)
        if r.certified_bend_aborted:
            aborts += 1
            abort_reasons.append(r.certified_bend_abort_reason)
    pe_a = np.asarray(pe)
    success = bool(pe_a[-1] < POS_TOL and oe[-1] < ORI_TOL)
    window = int(round(1.0 / DT))
    stall = (not success) and abs(pe_a[-1] - pe_a[-1 - window]) < 0.002
    regression = float(np.max(pe_a - np.minimum.accumulate(pe_a)))
    ms_a = np.asarray(ms)
    if trace_dir:
        np.savez_compressed(
            Path(trace_dir) / f"{method.replace('+', '_')}_{idx}.npz",
            q=np.asarray(qs), joint_names=np.asarray(monitor.get_joint_names()),
            pe=pe_a, oe=np.asarray(oe), ms=ms_a, dmin=np.asarray(dmin),
            active=np.asarray(active), delta=np.asarray(delta), used=np.asarray(used),
        )  # fmt: skip
    return dict(
        idx=idx, family=scene["family"], method=method, success=success, stall=bool(stall),
        final_pos=float(pe_a[-1]), max_regression=regression, min_clearance=float(min(dmin)),
        ms_median=float(np.median(ms_a)), ms_p95=float(np.percentile(ms_a, 95)),
        ms_max=float(ms_a.max()), ms_mean=float(ms_a.mean()),
        bend_commits=commits, bend_aborts=aborts, abort_reasons=abort_reasons,
        budget_used=float(used[-1]),
    )  # fmt: skip


def summarize(rows, methods):
    lines = [
        "| Method | Success | Stall | Max primary regression (m), max / median | "
        "Min clearance (m) | Solve ms/tick median (p95, max) | Bends committed / aborted |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        n = len(rs)
        succ = sum(r["success"] for r in rs)
        stall = sum(r["stall"] for r in rs)
        reg = np.array([r["max_regression"] for r in rs])
        ms = np.array([r["ms_median"] for r in rs])
        lines.append(
            f"| {m} | {succ}/{n} ({100 * succ / n:.0f}%) | {stall}/{n} ({100 * stall / n:.0f}%) | "
            f"{reg.max():.3f} / {np.median(reg):.3f} | {min(r['min_clearance'] for r in rs):.4f} | "
            f"{np.median(ms):.2f} ({np.percentile([r['ms_p95'] for r in rs], 50):.2f}, "
            f"{max(r['ms_max'] for r in rs):.1f}) | "
            f"{sum(r['bend_commits'] for r in rs)} / {sum(r['bend_aborts'] for r in rs)} |"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="certified_bend_results")
    ap.add_argument("--only", default="", help="comma-separated scenario ids")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    ids = [int(x) for x in a.only.split(",")] if a.only else GOAL_FEASIBLE_IDS
    methods = a.methods.split(",")
    jobs = [(i, m, str(out / "traces")) for m in methods for i in ids]
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = pool.map(run_episode, jobs, chunksize=1)
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    table = summarize(rows, methods)
    (out / "summary.md").write_text(table + "\n")
    print(table)
    print(f"{len(rows)} episodes in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
