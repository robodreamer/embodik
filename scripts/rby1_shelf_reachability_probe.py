"""Reachability probe for the RB-Y1 shelf families (no planner library, no RRT-Connect).

Per scene: start/goal clearance, goal IK feasibility, then a scripted joint-space check:
straight line q0->q*, one random via-point, and two via-points (A reachable from q0, B from q*).
A failure is "no path found by this probe" -- it is NOT a proof that no path exists.
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_certified_bend_rby1 as R  # noqa: E402

import embodik  # noqa: E402

N_VIA = 3000
SIGMAS = (0.15, 0.3, 0.5)
EDGE_STEP = 0.04  # rad, max joint step between collision checks


def edge_clear(solver, robot, poly, a, b, thr):
    n = max(2, int(np.ceil(np.abs(b - a).max() / EDGE_STEP)))
    worst = np.inf
    for s in np.linspace(0.0, 1.0, n + 1):
        q = a + s * (b - a)
        worst = min(worst, solver.evaluate_min_collision_distance(q))
        if worst < thr or R.com_margin(robot, q, poly) < 0.0:
            return False, worst
    return True, worst


def goal_configs(scene, S, n_seeds=40, iters=150):
    """Collision-free IK solutions for the goal (several random seeds)."""
    robot, solver = S["robot"], S["solver"]
    T = R.targets_of(scene, R.ready_pose(S))
    tg = R.task_targets(T)
    solver.get_task("posture").weight = 0.0
    lo, hi = [np.asarray(x) for x in robot.get_joint_limits()]
    rng = np.random.default_rng(scene["idx"])
    o = embodik.PositionStepOptions()
    o.max_steps = 1
    o.stall_recovery = False
    o.primary_allow_min_error_fallback = True
    out = []
    for s in range(n_seeds):
        q = S["q0"].copy() if s == 0 else np.clip(S["q0"] + rng.normal(0, 0.3, robot.nq), lo, hi)
        if solver.evaluate_min_collision_distance(q) < R.MIN_DIST:
            continue
        solver.reset_adaptive_state()
        for _ in range(iters):
            q = np.asarray(solver.solve_position_step(q, tg, o).q_solution, float)
        pe, oe, _ = R.errors(robot, q, T)
        c = solver.evaluate_min_collision_distance(q)
        if (
            pe < R.POS_TOL
            and oe < R.ORI_TOL
            and c >= R.MIN_DIST - 0.002
            and R.com_margin(robot, q, S["poly"]) >= 0
        ):
            out.append((q, c))
    return out, T


def probe(scene):
    S = R.make_solver(scene)
    robot, solver, q0, poly = S["robot"], S["solver"], S["q0"], S["poly"]
    thr = R.MIN_DIST - 0.002
    lo, hi = [np.asarray(x) for x in robot.get_joint_limits()]
    sols, T = goal_configs(scene, S)
    res = dict(
        idx=scene["idx"],
        family=scene["family"],
        start_clearance=float(solver.evaluate_min_collision_distance(q0)),
        n_goal_ik=len(sols),
        goal_clearance=[float(c) for _, c in sols[:5]],
        straight=None,
        one_via=None,
        two_via=None,
    )
    if not sols:
        res["verdict"] = "no collision-free goal IK found"
        return res
    rng = np.random.default_rng(10_000 + scene["idx"])
    best = None
    for gq, _ in sols:
        ok, worst = edge_clear(solver, robot, poly, q0, gq, thr)
        if best is None or worst > best:
            best = worst
        if ok:
            res["straight"] = True
            res["verdict"] = "straight joint-space line is clear"
            return res
    res["straight"] = False
    res["straight_best_min_clearance"] = float(best)
    # random via points around q0 and the goals; keep the clear ones
    vias = []
    for k in range(N_VIA):
        base = q0 if k % 2 == 0 else sols[k % len(sols)][0]
        v = np.clip(base + rng.normal(0, SIGMAS[k % 3], robot.nq), lo, hi)
        if (
            solver.evaluate_min_collision_distance(v) >= R.MIN_DIST
            and R.com_margin(robot, v, poly) >= 0
        ):
            vias.append(v)
    res["n_clear_vias"] = len(vias)
    from_start = [v for v in vias if edge_clear(solver, robot, poly, q0, v, thr)[0]]
    res["reachable_from_start"] = len(from_start)
    to_goal = {}
    for i, v in enumerate(vias):
        for gq, _ in sols[:3]:
            if edge_clear(solver, robot, poly, v, gq, thr)[0]:
                to_goal[i] = gq
                break
    res["reach_goal_from_via"] = len(to_goal)
    vid = {id(v): i for i, v in enumerate(vias)}
    res["one_via"] = any(vid[id(v)] in to_goal for v in from_start)
    two = False
    if not res["one_via"]:
        B = [vias[i] for i in to_goal]
        for a in from_start[:150]:
            for b in B[:150]:
                if edge_clear(solver, robot, poly, a, b, thr)[0]:
                    two = True
                    break
            if two:
                break
    res["two_via"] = two
    res["verdict"] = (
        "path found (1 via)"
        if res["one_via"]
        else "path found (2 vias)" if two else "no path found by this probe (inconclusive)"
    )
    return res


if __name__ == "__main__":
    scenes_file, out_file = sys.argv[1], sys.argv[2]
    fams = sys.argv[3].split(",") if len(sys.argv) > 3 else ["shelf_var", "narrow_shelf"]
    scenes = [s for s in json.load(open(scenes_file)) if s["family"] in fams]
    with Pool(6) as p:
        rows = p.map(probe, scenes, chunksize=1)
    json.dump(rows, open(out_file, "w"), indent=1)
    for r in rows:
        print(
            r["idx"],
            r["family"],
            r["verdict"],
            r.get("n_goal_ik"),
            r.get("n_clear_vias"),
            r.get("reachable_from_start"),
            r.get("reach_goal_from_via"),
            flush=True,
        )
