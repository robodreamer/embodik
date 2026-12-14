#!/usr/bin/env python3
"""CERTIFIED_BEND on RB-Y1 (whole body, two hand FRAME_POSE tasks, posture task, CoM support polygon, collision).

Obstacles, a base box and fingertip balls are injected into the official RB-Y1 URDF (embodik.models.rby1) as
fixed collision links. Base locked (EmbodiK fails closed on moving support frames, so the CoM row needs it).
Reuses the helper functions of examples/06_bimanual_whole_body_ik.py.

  gen     held-out scenes (seeds >= 2000) filtered by a collision+CoM-constrained IK oracle
  run     methods x scenes in a process pool
  report  markdown tables
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import embodik
from embodik.models import rby1

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"
sys.path.insert(0, str(EX))
from example_helpers.common_bimanual_teleop_app import (  # noqa: E402
    _compute_support_polygon_from_contacts,
    _generate_common_bimanual_collision_include_pairs,
    _generate_consecutive_collision_exclusions,
)

MIN_DIST = 0.03
COM_MARGIN = 0.10
DT = 0.01
TICKS = 400
GAIN = 5.0
POS_TOL = 0.01
ORI_TOL = np.deg2rad(3.0)
TIPS = ("ee_left_tip", "ee_right_tip")
TASKS = ("left_tool_pose", "right_tool_pose")
SUPPORT_FRAMES = ("wheel_l", "wheel_r", "base")
SEED_BASE = 2000
FAMILIES = ["shelf_var", "counter_var", "narrow_shelf", "box_goal", "right_only_shelf"]
METHODS = [
    "SCALE",
    "SCALE_ELASTIC",
    "SCALE+band",
    "MIN_ERROR",
    "SCALE+MINERR_fb",
    "CERTIFIED_BEND",
    "CERTIFIED_BEND+band",
    "CB_async30",
]
BEND = dict(
    epsilon=0.25, duration=2.5, total_budget=0.6, horizon=1.5
)  # frozen, same as the Franka runs


def _base_urdf_text():
    if not hasattr(_base_urdf_text, "cache"):
        spec = importlib.util.spec_from_file_location("ex06", EX / "06_bimanual_whole_body_ik.py")
        ex06 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ex06)
        p = ex06._prepare_rby1_tip_frame_urdf(rby1.resolve_rby1_urdf("a"))
        _base_urdf_text.cache = Path(p).read_text()
    return _base_urdf_text.cache


def _fixed(root, name, parent, center, size=None, sphere=None):
    link = ET.SubElement(root, "link", name=name)
    for tag in ("visual", "collision"):
        el = ET.SubElement(link, tag)
        g = ET.SubElement(el, "geometry")
        if sphere is not None:
            ET.SubElement(g, "sphere", radius=str(sphere))
        else:
            ET.SubElement(g, "box", size=" ".join(map(str, size)))
    j = ET.SubElement(root, "joint", name=f"{name}_joint", type="fixed")
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=name)
    ET.SubElement(j, "origin", xyz=" ".join(map(str, center)), rpy="0 0 0")


def build_urdf(boxes):
    root = ET.fromstring(_base_urdf_text())
    _fixed(root, "rby_base_box", "base", (0.02, 0.0, 0.17), size=(0.55, 0.60, 0.30))
    _fixed(root, "ee_left_ball", "ee_left_tip", (0, 0, 0.03), sphere=0.045)
    _fixed(root, "ee_right_ball", "ee_right_tip", (0, 0, 0.03), sphere=0.045)
    for bx in boxes:
        _fixed(root, bx["name"], "base", bx["center"], size=bx["size"])
    text = ET.tostring(root, encoding="unicode")
    cache = Path(tempfile.gettempdir()) / "embodik_certified_bend_rby1"
    cache.mkdir(exist_ok=True)
    out = cache / f"rby1_{hashlib.md5(text.encode()).hexdigest()[:12]}.urdf"
    if not out.exists():
        out.write_text(text)
    return out


def make_solver(scene):
    urdf = build_urdf(scene["boxes"])
    robot = embodik.RobotModel(str(urdf), floating_base=False)
    excl = _generate_consecutive_collision_exclusions(robot, urdf)
    self_inc = _generate_common_bimanual_collision_include_pairs(robot, urdf, excl)
    geoms = robot.get_collision_geometry_names()
    obs = [g for g in geoms if g.startswith("obstacle")]
    robot_g = [g for g in geoms if not g.startswith("obstacle")]
    inc = list(self_inc) + [(o, g) for o in obs for g in robot_g]
    solver = embodik.KinematicsSolver(robot)
    solver.dt = DT
    cfg = solver.runtime_config()
    cfg.enable_auto_task_layout = True
    cfg.weighted_fallback_enabled = True
    solver.configure_runtime(cfg)
    solver.enable_position_limits(True)
    solver.enable_velocity_limits(True)
    solver.set_collision_tuning_mode(embodik.CollisionTuningMode.BALANCED)
    for name, tip in zip(TASKS, TIPS):
        t = solver.add_frame_task(name, tip, embodik.TaskType.FRAME_POSE)
        t.priority = 0
        t.weight = 1.0
        t.solve_mode = embodik.TaskSolveMode.SCALE
    post = solver.add_posture_task("posture")
    post.priority = 1
    post.weight = 0.05
    post.solve_mode = embodik.TaskSolveMode.MIN_ERROR
    q0 = np.asarray(rby1.ready_configuration(robot), float)
    post.set_target_configuration(q0.copy())
    post.set_controlled_joint_indices(list(range(robot.nq)))
    robot.update_configuration(q0)
    poly = np.asarray(_compute_support_polygon_from_contacts(robot, SUPPORT_FRAMES), float)
    solver.configure_collision_constraint(
        min_distance=MIN_DIST, include_pairs=inc, exclude_pairs=[]
    )
    solver.enable_stall_handler(MIN_DIST)
    solver.configure_com_constraint(support_polygon=poly, margin=COM_MARGIN, frame_name="base")
    return dict(robot=robot, solver=solver, q0=q0, poly=poly)


def com_margin(robot, q, poly):
    robot.update_configuration(q)
    c = np.asarray(robot.get_com_position())[:2]
    P = poly[:, :2]
    cen = P.mean(0)
    m = np.inf
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]
        n = np.array([b[1] - a[1], a[0] - b[0]])
        n /= np.linalg.norm(n)
        if np.dot(cen - a, n) < 0:
            n = -n
        m = min(m, float(np.dot(c - a, n)))
    return m


def make_scene(idx, family, rng, R):
    """R: dict tip -> ready orientation. Returns boxes + target positions per tip (None = hold the ready pose)."""
    boxes = []
    pos = {}
    if family in ("shelf_var", "right_only_shelf"):
        h = rng.uniform(
            1.00, 1.15
        )  # board below the ready hands (tip z ~1.29): goal under the board
        x0 = rng.uniform(0.35, 0.50)
        depth = rng.uniform(0.30, 0.50)
        width = rng.uniform(0.7, 1.0)
        boxes.append(
            dict(name="obstacle_shelf", center=(x0 + depth / 2, 0.0, h), size=(depth, width, 0.02))
        )
        tx, tz, ys = (
            x0 + rng.uniform(0.05, 0.45) * depth,
            h - rng.uniform(0.13, 0.25),
            rng.uniform(0.15, 0.30),
        )
        pos = {"ee_left_tip": (tx, ys, tz), "ee_right_tip": (tx, -ys, tz)}
        if family == "right_only_shelf":
            pos["ee_left_tip"] = None
    elif family == "counter_var":
        xc, hc = rng.uniform(0.35, 0.50), rng.uniform(0.80, 1.00)
        boxes.append(
            dict(name="obstacle_counter", center=(xc + 0.3, 0.0, hc / 2), size=(0.6, 1.2, hc))
        )
        tx, tz, ys = (
            xc + rng.uniform(0.10, 0.30),
            hc + rng.uniform(0.07, 0.15),
            rng.uniform(0.10, 0.28),
        )
        pos = {"ee_left_tip": (tx, ys, tz), "ee_right_tip": (tx, -ys, tz)}
    elif family == "narrow_shelf":
        zc, gap = rng.uniform(0.85, 1.00), rng.uniform(0.28, 0.38)
        x0, depth = rng.uniform(0.35, 0.45), rng.uniform(0.30, 0.45)
        boxes.append(
            dict(
                name="obstacle_floor",
                center=(x0 + depth / 2, 0.0, zc - gap / 2 - 0.01),
                size=(depth, 0.9, 0.02),
            )
        )
        boxes.append(
            dict(
                name="obstacle_ceil",
                center=(x0 + depth / 2, 0.0, zc + gap / 2 + 0.01),
                size=(depth, 0.9, 0.02),
            )
        )
        tx, ys = x0 + rng.uniform(0.2, 0.7) * depth, rng.uniform(0.12, 0.28)
        pos = {"ee_left_tip": (tx, ys, zc), "ee_right_tip": (tx, -ys, zc)}
    elif family == "box_goal":
        tx, tz, ys = rng.uniform(0.50, 0.65), rng.uniform(1.05, 1.25), rng.uniform(0.12, 0.25)
        gap = rng.uniform(0.05, 0.10)
        sx, sy, sz = rng.uniform(0.06, 0.12), rng.uniform(0.3, 0.5), rng.uniform(0.2, 0.4)
        boxes.append(
            dict(
                name="obstacle_block", center=(tx - gap - sx / 2, 0.0, tz - 0.05), size=(sx, sy, sz)
            )
        )
        pos = {"ee_left_tip": (tx, ys, tz), "ee_right_tip": (tx, -ys, tz)}
    return dict(
        idx=idx,
        family=family,
        boxes=boxes,
        pos={k: (None if v is None else [float(x) for x in v]) for k, v in pos.items()},
    )


def targets_of(scene, ready_pose):
    T = {}
    for t in TIPS:
        M = np.array(ready_pose[t], float)
        if scene["pos"][t] is not None:
            M[:3, 3] = scene["pos"][t]
        T[t] = M
    return T


def task_targets(T):
    return [embodik.TaskTarget(n, T[t], GAIN, GAIN) for n, t in zip(TASKS, TIPS)]


def errors(robot, q, T):
    robot.update_configuration(q)
    pe = oe = 0.0
    per = []
    for t in TIPS:
        p = robot.get_frame_pose(t)
        e = float(np.linalg.norm(np.asarray(p.translation) - T[t][:3, 3]))
        Rr = np.asarray(p.rotation).T @ T[t][:3, :3]
        o = float(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
        pe, oe = max(pe, e), max(oe, o)
        per.append(e)
    return pe, oe, per


def ready_pose(S):
    S["robot"].update_configuration(S["q0"])
    out = {}
    for t in TIPS:
        p = S["robot"].get_frame_pose(t)
        M = np.eye(4)
        M[:3, :3] = np.asarray(p.rotation)
        M[:3, 3] = np.asarray(p.translation)
        out[t] = M.tolist()
    return out


def goal_exists(scene, n_seeds=10, iters=150, seed=0):
    S = make_solver(scene)
    rp = ready_pose(S)
    T = targets_of(scene, rp)
    tg = task_targets(T)
    S["solver"].get_task("posture").weight = 0.0
    robot, solver = S["robot"], S["solver"]
    lo, hi = [np.asarray(x) for x in robot.get_joint_limits()]
    rng = np.random.default_rng(seed)
    o = embodik.PositionStepOptions()
    o.max_steps = 1
    o.stall_recovery = False
    o.primary_allow_min_error_fallback = True
    for s in range(n_seeds):
        q = S["q0"].copy() if s == 0 else np.clip(S["q0"] + rng.normal(0, 0.3, robot.nq), lo, hi)
        if solver.evaluate_min_collision_distance(q) < MIN_DIST:
            continue
        solver.reset_adaptive_state()
        for _ in range(iters):
            q = np.asarray(solver.solve_position_step(q, tg, o).q_solution, float)
        pe, oe, _ = errors(robot, q, T)
        if (
            pe < POS_TOL
            and oe < ORI_TOL
            and solver.evaluate_min_collision_distance(q) >= MIN_DIST - 0.002
            and com_margin(robot, q, S["poly"]) >= 0
        ):
            return True
    return False


def build_one(args):
    idx, family = args
    rng = np.random.default_rng(SEED_BASE + idx)
    S0 = make_solver(dict(boxes=[]))
    rp = ready_pose(S0)
    scene = make_scene(idx, family, rng, rp)
    S = make_solver(scene)
    # the ready pose must itself respect the collision margin (pairs the solver constrains)
    scene["start_clearance"] = float(S["solver"].evaluate_min_collision_distance(S["q0"]))
    scene["feasible"] = bool(scene["start_clearance"] >= MIN_DIST and goal_exists(scene, seed=idx))
    return scene


def options_for(method, solver):
    o = embodik.PositionStepOptions()
    o.max_steps = 1
    o.stall_recovery = True
    if method == "SCALE_ELASTIC":
        o.primary_solve_mode = embodik.TaskSolveMode.SCALE_ELASTIC
    elif method == "SCALE+band":
        solver.enable_elastic_band(0.05)
        solver.configure_elastic_band(0.05, 0.01, 0.2, 3, True)
    elif method == "MIN_ERROR":
        o.primary_solve_mode = embodik.TaskSolveMode.MIN_ERROR
    elif method == "SCALE+MINERR_fb":
        o.primary_allow_min_error_fallback = True
    elif method.startswith("CERTIFIED_BEND") or method in (
        "CB_async30",
        "CB_rt",
        "CB+MINERR_fb",
    ):
        o.primary_solve_mode = embodik.TaskSolveMode.CERTIFIED_BEND
        o.bend_epsilon, o.bend_duration = BEND["epsilon"], BEND["duration"]
        o.bend_total_budget, o.bend_horizon = BEND["total_budget"], BEND["horizon"]
        if method.endswith("+band"):
            o.elastic_band = True
        if method == "CB+MINERR_fb":
            o.primary_allow_min_error_fallback = True
        if method == "CB_async30":
            # Deterministic equivalent of worker threads + a 0.3 s asynchronous commit (same results as threads).
            solver.configure_certified_bend(1.0, 30, False, False, 0, True)
    return o


def run_episode(args):
    scene, method = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    S, Mn = make_solver(scene), make_solver(scene)
    solver, robot, mon = S["solver"], S["robot"], Mn["robot"]
    rp = ready_pose(S)
    T = targets_of(scene, rp)
    tg = task_targets(T)
    o = options_for(method, solver)
    if method == "CB_async30":
        solver.set_certified_bend_workers([make_solver(scene)["solver"]])
    elif method == "CB_rt":  # real-time config: 7 worker threads, 0.3 s async commit, non-blocking
        solver.set_certified_bend_workers([make_solver(scene)["solver"] for _ in range(7)])
        solver.configure_certified_bend(1.0, 30, False, True, 0, True, True)
    lo, hi = [np.asarray(x) for x in robot.get_joint_limits()]
    q = S["q0"].copy()
    pe, oe, ms, dmin, cm, perhand = [], [], [], [], [], []
    commits = aborts = viol_joint = viol_com = viol_clear = 0
    used = 0.0
    first = None
    for k in range(TICKS):
        t0 = time.perf_counter()
        r = solver.solve_position_step(q, tg, o)
        ms.append(1e3 * (time.perf_counter() - t0))
        if (
            method == "CB_rt"
        ):  # pace at the control rate so background rollouts progress in wall time
            time.sleep(max(0.0, DT - (time.perf_counter() - t0)))
        q = np.asarray(r.q_solution, float)
        if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            viol_joint += 1
        p, a, per = errors(mon, q, T)
        pe.append(p)
        oe.append(a)
        perhand.append(per)
        # clearance over the pairs the solver constrains (the raw model also holds adjacent-link overlaps)
        d = float(Mn["solver"].evaluate_min_collision_distance(q))
        dmin.append(d)
        if d < MIN_DIST - 0.002:
            viol_clear += 1
        c = com_margin(mon, q, S["poly"])
        cm.append(c)
        if c < -1e-3:
            viol_com += 1
        if first is None and p < POS_TOL and a < ORI_TOL:
            first = k
        commits += int(r.certified_bend_certificate_ok)
        aborts += int(r.certified_bend_aborted)
        used = max(used, float(r.certified_bend_budget_used))
    pe_a, ms_a = np.asarray(pe), np.asarray(ms)
    success = bool(pe_a[-1] < POS_TOL and oe[-1] < ORI_TOL)
    stall = (not success) and abs(pe_a[-1] - pe_a[-101]) < 0.002
    return dict(
        idx=scene["idx"], family=scene["family"], method=method, success=success, stall=bool(stall),
        time_to_goal=None if first is None else first * DT, final_pos=float(pe_a[-1]),
        max_regression=float(np.max(pe_a - np.minimum.accumulate(pe_a))), min_clearance=float(min(dmin)),
        viol_clearance_ticks=viol_clear, viol_joint_ticks=viol_joint, viol_com_ticks=viol_com,
        ms_p50=float(np.percentile(ms_a, 50)), ms_p99=float(np.percentile(ms_a, 99)), ms_max=float(ms_a.max()),
        ms_all=[round(x, 3) for x in ms_a[::4]], bend_commits=commits, bend_aborts=aborts, budget_used=used,
    )  # fmt: skip


def summarize(rows, methods):
    lines = [
        "| Method | n | Success | Stall | Time to goal s (median, successes) | Max primary regression m (max / median) | Min clearance m | "
        "Hard violations (clear / joint / CoM ticks) | Latency ms p50 / p99 / max | Bends committed / aborted |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        n = len(rs)
        succ, stall = sum(r["success"] for r in rs), sum(r["stall"] for r in rs)
        ttg = [r["time_to_goal"] for r in rs if r["success"] and r["time_to_goal"] is not None]
        reg = np.array([r["max_regression"] for r in rs])
        allms = np.concatenate([r["ms_all"] for r in rs])
        lines.append(
            f"| {m} | {n} | {succ}/{n} ({100 * succ / n:.0f}%) | {stall}/{n} ({100 * stall / n:.0f}%) | "
            f"{np.median(ttg) if ttg else float('nan'):.2f} | {reg.max():.3f} / {np.median(reg):.3f} | "
            f"{min(r['min_clearance'] for r in rs):.4f} | {sum(r['viol_clearance_ticks'] for r in rs)} / "
            f"{sum(r['viol_joint_ticks'] for r in rs)} / {sum(r['viol_com_ticks'] for r in rs)} | "
            f"{np.percentile(allms, 50):.2f} / {np.percentile(allms, 99):.2f} / {max(r['ms_max'] for r in rs):.1f} | "
            f"{sum(r['bend_commits'] for r in rs)} / {sum(r['bend_aborts'] for r in rs)} |"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", required=True)
    g.add_argument("--per-family", type=int, default=16)
    g.add_argument("--procs", type=int, default=6)
    r = sub.add_parser("run")
    r.add_argument("--scenes", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--methods", default=",".join(METHODS))
    r.add_argument("--procs", type=int, default=6)
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    a = ap.parse_args()
    if a.cmd == "gen":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        jobs = [
            (fi * 1000 + i, fam) for fi, fam in enumerate(FAMILIES) for i in range(a.per_family)
        ]
        with Pool(a.procs) as pool:
            rows = pool.map(build_one, jobs, chunksize=1)
        (out / "scenes_all.json").write_text(json.dumps(rows))
        keep = [x for x in rows if x["feasible"]]
        (out / "scenes.json").write_text(json.dumps(keep))
        for fam in FAMILIES:
            print(
                f"{fam}: generated {sum(x['family'] == fam for x in rows)} kept {sum(x['family'] == fam for x in keep)}"
            )
    elif a.cmd == "run":
        scenes = json.loads(Path(a.scenes).read_text())
        methods = a.methods.split(",")
        t0 = time.time()
        with Pool(a.procs) as pool:
            rows = pool.map(run_episode, [(s, m) for m in methods for s in scenes], chunksize=1)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(rows))
        table = summarize(rows, methods)
        (out / "summary.md").write_text(table + "\n")
        print(table)
        print(f"{len(rows)} episodes in {time.time() - t0:.0f} s")
    else:
        rows = json.loads(Path(a.results).read_text())
        methods = list(dict.fromkeys(r["method"] for r in rows))
        print(summarize(rows, methods))
        for fam in sorted({r["family"] for r in rows}):
            print(f"\n### {fam}")
            print(summarize([r for r in rows if r["family"] == fam], methods))


if __name__ == "__main__":
    main()
