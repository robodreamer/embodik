"""Held-out Franka scene families for the CERTIFIED_BEND evaluation.

The families, their parameter ranges and the CERTIFIED_BEND budget are frozen before any held-out
episode is run (see frozen_params()). Seeds start at 1000; the tuning scenes of
benchmark_certified_bend.py use seed 0. An independent collision-aware IK oracle keeps only scenes
whose goal configuration exists and whose start configuration is collision free.

Families:
  low_shelf   lower, yawed shelf slab of varied size, target underneath, gripper down
  slot        narrow horizontal slot (floor + ceiling), gripper forward
  box_goal    box 12-20 cm in front of the target, gripper down
  wall_gap    tall wall with a gap, target behind it, gripper forward
  yawed_wall  low wall yawed up to 0.5 rad, gripper down
Start poses are the home pose plus noise, never the fixed home pose of the tuning set.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import benchmark_certified_bend as b  # noqa: E402  (tuning-set helpers, constants and step options)
import numpy as np

import embodik as eik

R_DOWN = b.R_DOWN
R_FWD = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
FAMILIES = ["low_shelf", "slot", "box_goal", "wall_gap", "yawed_wall"]
SEED_BASE = 1000


def frozen_params():
    """Heuristic parameters in force for every held-out run (nothing here may change after generation)."""
    return dict(
        bend_epsilon=b.BEND_EPSILON,
        bend_duration=b.BEND_DURATION,
        bend_total_budget=b.BEND_TOTAL_BUDGET,
        bend_horizon=b.BEND_HORIZON,
        gain=b.GAIN,
        min_dist=b.MIN_DIST,
        ticks=b.TICKS,
        pos_tol=b.POS_TOL,
        ori_tol_deg=3.0,
        seed_base=SEED_BASE,
        families=FAMILIES,
    )


def _box(name, center, size, yaw=0.0):
    return dict(
        name=name,
        center=tuple(float(x) for x in center),
        size=tuple(float(x) for x in size),
        yaw=float(yaw),
    )


def make_scene(idx, family, rng):
    boxes = []
    R = R_DOWN
    if family == "low_shelf":
        h = rng.uniform(0.40, 0.50)
        x0 = rng.uniform(0.35, 0.50)
        depth = rng.uniform(0.15, 0.50)
        width = rng.uniform(0.25, 1.0)
        yc = rng.uniform(-0.2, 0.2)
        yaw = rng.uniform(-0.4, 0.4)
        boxes.append(_box("obstacle_shelf", (x0 + depth / 2, yc, h), (depth, width, 0.02), yaw))
        target = [
            x0 + rng.uniform(0.05, 0.6) * depth,
            yc + rng.uniform(-0.3, 0.3) * width,
            h - rng.uniform(0.19, 0.25),
        ]
    elif family == "slot":
        zc = rng.uniform(0.55, 0.72)
        gap = rng.uniform(0.20, 0.30)
        x0 = rng.uniform(0.35, 0.45)
        depth = rng.uniform(0.25, 0.40)
        yc = rng.uniform(-0.15, 0.15)
        width = rng.uniform(0.35, 0.60)
        boxes.append(
            _box("obstacle_floor", (x0 + depth / 2, yc, zc - gap / 2 - 0.01), (depth, width, 0.02))
        )
        boxes.append(
            _box("obstacle_ceil", (x0 + depth / 2, yc, zc + gap / 2 + 0.01), (depth, width, 0.02))
        )
        R = R_FWD
        target = [x0 + rng.uniform(0.25, 0.7) * depth, yc + rng.uniform(-0.2, 0.2) * width, zc]
    elif family == "box_goal":
        tx = rng.uniform(0.50, 0.62)
        ty = rng.uniform(-0.2, 0.2)
        tz = rng.uniform(0.12, 0.30)
        gap = rng.uniform(0.12, 0.20)
        sx, sy, sz = rng.uniform(0.06, 0.15), rng.uniform(0.20, 0.40), rng.uniform(0.20, 0.35)
        boxes.append(
            _box(
                "obstacle_block",
                (tx - gap - sx / 2, ty + rng.uniform(-0.05, 0.05), sz / 2),
                (sx, sy, sz),
            )
        )
        target = [tx, ty, tz]
    elif family == "wall_gap":
        xw = rng.uniform(0.40, 0.48)
        gap = rng.uniform(0.20, 0.32)
        yc = rng.uniform(-0.12, 0.12)
        hw = rng.uniform(0.90, 1.10)
        wl = 0.5
        boxes.append(_box("obstacle_wallL", (xw, yc - gap / 2 - wl / 2, hw / 2), (0.02, wl, hw)))
        boxes.append(_box("obstacle_wallR", (xw, yc + gap / 2 + wl / 2, hw / 2), (0.02, wl, hw)))
        R = R_FWD
        target = [
            xw + rng.uniform(0.12, 0.25),
            yc + rng.uniform(-0.3, 0.3) * gap,
            rng.uniform(0.55, 0.72),
        ]
    elif family == "yawed_wall":
        xw = rng.uniform(0.40, 0.50)
        hw = rng.uniform(0.25, 0.38)
        width = rng.uniform(0.50, 0.90)
        yc = rng.uniform(-0.15, 0.15)
        yaw = rng.uniform(-0.5, 0.5)
        boxes.append(_box("obstacle_wall", (xw, yc, hw / 2), (0.02, width, hw), yaw))
        target = [
            xw + rng.uniform(0.15, 0.28),
            yc + rng.uniform(-0.3, 0.3) * width,
            rng.uniform(0.15, 0.25),
        ]
    else:
        raise ValueError(family)
    return dict(
        idx=idx,
        family=family,
        boxes=boxes,
        target=[float(x) for x in target],
        R=np.asarray(R).tolist(),
    )


def scene_urdf(boxes) -> Path:
    from robot_descriptions import panda_description

    src = Path(panda_description.URDF_PATH)
    text = src.read_text().replace("package://example-robot-data/", str(src.parents[3]) + "/")
    extra = ""
    for bx in boxes:
        sx, sy, sz = bx["size"]
        cx, cy, cz = bx["center"]
        extra += f"""
  <link name="{bx['name']}">
    <collision><geometry><box size="{sx} {sy} {sz}"/></geometry></collision>
  </link>
  <joint name="{bx['name']}_joint" type="fixed">
    <parent link="panda_link0"/><child link="{bx['name']}"/>
    <origin xyz="{cx} {cy} {cz}" rpy="0 0 {bx.get('yaw', 0.0)}"/>
  </joint>"""
    text = text.replace("</robot>", extra + "\n</robot>")
    cache = Path(tempfile.gettempdir()) / "embodik_certified_bend_bench"
    cache.mkdir(exist_ok=True)
    out = cache / f"panda_h_{hashlib.md5(text.encode()).hexdigest()[:12]}.urdf"
    if not out.exists():
        out.write_text(text)
    return out


def make_solver(scene, q_home=None):
    """Same solver set-up as the tuning benchmark (tasks, posture, collision, stall handler)."""
    robot = eik.RobotModel(str(scene_urdf(scene["boxes"])), floating_base=False)
    excl = []
    for bx in scene["boxes"]:
        excl += b.collision_exclusions(robot, bx["name"])
    excl = sorted(set(excl))
    robot.apply_collision_exclusions(excl)
    solver = eik.KinematicsSolver(robot)
    solver.dt = b.DT
    config = solver.runtime_config()
    config.enable_auto_task_layout = True
    solver.configure_runtime(config)
    solver.set_collision_tuning_mode(eik.CollisionTuningMode.BALANCED)
    solver.enable_sphere_broadphase(True)
    ee = solver.add_frame_task("ee_task", b.EE)
    ee.priority = 0
    posture = solver.add_posture_task("posture_task")
    posture.priority = 1
    posture.weight = 0.1
    posture.solve_mode = eik.TaskSolveMode.MIN_ERROR
    posture.set_target_configuration((b.HOME_Q if q_home is None else np.asarray(q_home)).copy())
    posture.set_controlled_joint_indices(list(range(7)))
    solver.configure_collision_constraint(
        min_distance=b.MIN_DIST, include_pairs=[], exclude_pairs=excl
    )
    solver.enable_stall_handler(b.MIN_DIST)
    return robot, solver


def random_start(scene, rng):
    """Home pose plus noise, collision free with margin."""
    robot, solver = make_solver(scene)
    lo, hi = [np.asarray(x) for x in robot.get_joint_limits()]
    for _ in range(200):
        q = b.HOME_Q.copy()
        q[:7] = np.clip(q[:7] + rng.normal(0.0, 0.2, 7), lo[:7] + 0.05, hi[:7] - 0.05)
        robot.update_configuration(q)
        if robot.compute_min_collision_distance() >= b.MIN_DIST + 0.03:
            return q
    return None


def tool_error(robot, q, target, R):
    robot.update_configuration(q)
    p = robot.get_frame_pose(b.EE)
    pe = float(np.linalg.norm(np.asarray(p.translation) - np.asarray(target)))
    rel = np.asarray(p.rotation).T @ np.asarray(R)
    oe = float(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1)))
    return pe, oe


def goal_exists(scene, n_seeds=14, iters=140, seed=0):
    """Independent oracle: collision-constrained IK (no posture pull, no bend) from home-noise and random
    collision-free seeds; True when some run ends at the goal pose with clearance >= the margin."""
    robot, solver = make_solver(scene)
    solver.get_task("posture_task").weight = 0.0
    mon, _ = make_solver(scene)
    lo, hi = [np.asarray(x) for x in robot.get_joint_limits()]
    rng = np.random.default_rng(seed)
    goal = eik.SE3(np.asarray(scene["R"]), np.asarray(scene["target"]))
    o = b.step_options("SCALE")
    for s in range(n_seeds):
        q = b.HOME_Q.copy()
        if s > 0:
            for _ in range(200):
                q[:7] = (
                    rng.uniform(lo[:7], hi[:7])
                    if s % 2 == 0
                    else np.clip(b.HOME_Q[:7] + rng.normal(0, 0.5, 7), lo[:7], hi[:7])
                )
                mon.update_configuration(q)
                if mon.compute_min_collision_distance() >= b.MIN_DIST + 0.01:
                    break
        solver.reset_adaptive_state()
        for _ in range(iters):
            q = np.asarray(solver.solve_position_step(q, goal, "ee_task", o).q_solution, float)
        pe, oe = tool_error(mon, q, scene["target"], scene["R"])
        if pe < b.POS_TOL and oe < b.ORI_TOL:
            mon.update_configuration(q)
            if mon.compute_min_collision_distance() >= b.MIN_DIST - 1e-3:
                return True
    return False


def build_one(args):
    idx, family = args
    rng = np.random.default_rng(SEED_BASE + idx)
    scene = make_scene(idx, family, rng)
    q0 = random_start(scene, rng)
    if q0 is None:
        return dict(scene, feasible=False, reason="no collision-free start")
    scene["q_start"] = [float(x) for x in q0]
    scene["feasible"] = bool(goal_exists(scene, seed=idx))
    scene["reason"] = "" if scene["feasible"] else "oracle found no goal configuration"
    return scene
