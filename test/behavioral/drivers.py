"""Headless drivers that mirror public example solver setups without Viser."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from behavioral import scripts
from behavioral.metrics import (
    RunMetrics,
    configuration_jump,
    joint_limit_violation,
    min_collision_clearance,
)

import embodik
from examples.example_helpers.ik_common import (
    DEFAULT_ADAPTIVE_DT,
    DEFAULT_ADAPTIVE_DT_MAX_SCALE,
    DEFAULT_ADAPTIVE_DT_REFERENCE_DISTANCE,
    DEFAULT_NULLSPACE_ENABLED,
    DEFAULT_NULLSPACE_GAIN,
    DEFAULT_POS_GAIN,
    DEFAULT_ROT_GAIN,
    DEFAULT_SOLVER_DT,
    configure_solver_runtime_policy,
)
from examples.utils.robot_models import resolve_robot_configuration

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "examples"
for path in (REPO_ROOT, EXAMPLES):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

ACCEPTED = {
    embodik.SolverStatus.SUCCESS,
    embodik.SolverStatus.INFEASIBLE,
    embodik.SolverStatus.NUMERICAL_ERROR,
    embodik.SolverStatus.NO_PROGRESS,
}


def _step_options(
    *,
    max_steps: int = 1,
    adaptive_dt: bool | None = None,
) -> embodik.PositionStepOptions:
    opts = embodik.PositionStepOptions()
    opts.position_gain = DEFAULT_POS_GAIN
    opts.orientation_gain = DEFAULT_ROT_GAIN
    opts.max_steps = int(max_steps)
    # None → ik_common default (True). Example 04 leaves the C++ default (False).
    opts.adaptive_dt = DEFAULT_ADAPTIVE_DT if adaptive_dt is None else bool(adaptive_dt)
    opts.adaptive_dt_max_scale = DEFAULT_ADAPTIVE_DT_MAX_SCALE
    opts.adaptive_dt_reference_distance = DEFAULT_ADAPTIVE_DT_REFERENCE_DISTANCE
    return opts


def _target(
    name: str, pose: embodik.Rt, kp: float = DEFAULT_POS_GAIN, ko: float = DEFAULT_ROT_GAIN
):
    return embodik.TaskTarget.from_se3(name, pose, kp, ko)


def run_quickstart_snippet(steps: int = 50) -> float:
    """Execute the fixed README/docs Quick Start and return final EE error."""
    robot = embodik.load_robot("panda_description")
    q = robot.home_configuration()
    robot.update_configuration(q)
    ik = embodik.IK(robot, dt=0.01).frame("ee", "panda_hand_tcp").posture()
    target = embodik.pose(robot.get_frame_pose("panda_hand_tcp"))
    target[2, 3] += 0.02
    for _ in range(steps):
        result = ik.step(q, {"ee": target})
        q = result.q
    robot.update_configuration(q)
    return float(np.linalg.norm(robot.get_frame_pose("panda_hand_tcp").translation - target[:3, 3]))


def run_panda_tracking(
    *,
    script_name: str,
    iterations: int = 420,
    collision: bool = False,
    com: bool = False,
    robot_key: str = "panda",
) -> RunMetrics:
    """Drive example 01 / 02 / 03 / 04 style single-arm tracking."""
    config = resolve_robot_configuration(robot_key)
    robot = config["robot"]
    frame = config["target_link"]
    q = np.asarray(config["default_configuration"], dtype=float).copy()
    robot.update_configuration(q)

    solver = embodik.KinematicsSolver(robot)
    solver.dt = DEFAULT_SOLVER_DT
    configure_solver_runtime_policy(solver)
    ee = solver.add_frame_task("ee_task", frame)
    ee.priority = 0
    ee.weight = 1.0
    # Example 02 uses SCALE; 01/03/04 keep SCALE_ELASTIC.
    ee.solve_mode = embodik.TaskSolveMode.SCALE_ELASTIC
    posture = solver.add_posture_task("posture")
    posture.priority = 1
    posture.weight = DEFAULT_NULLSPACE_GAIN if DEFAULT_NULLSPACE_ENABLED else 0.0
    posture.solve_mode = embodik.TaskSolveMode.MIN_ERROR
    posture.set_target_configuration(q.copy())

    exclude_pairs: tuple = ()
    if collision:
        import importlib

        collision_mod = importlib.import_module("02_collision_aware_IK")
        collision_cfg = collision_mod.resolve_robot_configuration(robot_key)
        raw_exclusions = collision_cfg.collision_exclusions
        if raw_exclusions == "auto":
            exclude_pairs = tuple(getattr(collision_cfg, "collision_exclusion_overrides", ()) or ())
        else:
            exclude_pairs = tuple(raw_exclusions or ())
        solver.configure_collision_constraint(
            min_distance=0.05,
            exclude_pairs=list(exclude_pairs),
            max_constraints=8,
        )

    support_polygon = None
    if com:
        support_polygon = np.asfortranarray(
            [[-0.08, -0.10], [0.18, -0.10], [0.18, 0.10], [-0.08, 0.10]],
            dtype=float,
        )
        solver.configure_com_constraint(
            support_polygon=support_polygon,
            margin=0.05,
            frame_name="world",
            proximity_fraction=0.05,
        )

    script = {
        "circle": scripts.circle,
        "far_reach": scripts.far_reach,
        "inward_collision": scripts.inward_collision,
        "com_shift": scripts.com_shift,
    }[script_name]

    home_pose = robot.get_frame_pose(frame)
    home_t = np.asarray(home_pose.translation, dtype=float).copy()
    home_R = np.asarray(home_pose.rotation, dtype=float).copy()
    metrics = RunMetrics()
    # Example 04 never sets adaptive_dt on CPU PositionStepOptions, so it keeps
    # the C++ default (False). Adaptive dt under-measures com_shift slack.
    step_opts = _step_options(adaptive_dt=(False if com else None))
    q_prev = q.copy()

    for iteration in range(iterations):
        offset = script(iteration)
        target = embodik.Rt(R=home_R, t=home_t + offset)
        result = solver.solve_position_step(q, target, "ee_task", step_opts)
        if result.status in ACCEPTED:
            q = np.asarray(result.q_solution, dtype=float)
        robot.update_configuration(q)
        metrics.add_pose_error(
            float(np.linalg.norm(robot.get_frame_pose(frame).translation - target.t))
        )
        metrics.add_joint_limit_violation(joint_limit_violation(robot, q))
        metrics.add_step_jump(configuration_jump(robot, q_prev, q))
        if collision:
            metrics.add_clearance(min_collision_clearance(robot, exclude_pairs))
        if com:
            # Match example 04 / C++ polygon_to_halfplanes: outward normal,
            # slack = n·(v0 - com); positive means inside the outer polygon.
            com_xy = np.asarray(robot.get_com_position(), dtype=float)[:2]
            poly = np.asarray(support_polygon, dtype=float)
            slacks = []
            for i in range(len(poly)):
                v0 = poly[i]
                v1 = poly[(i + 1) % len(poly)]
                edge = v1 - v0
                normal = np.array([edge[1], -edge[0]], dtype=float)
                nn = float(np.linalg.norm(normal))
                if nn > 1e-12:
                    normal /= nn
                slacks.append(float(np.dot(normal, v0 - com_xy)))
            metrics.add_com_slack(min(slacks) if slacks else 0.0)
        q_prev = q.copy()
    return metrics


def run_example02_inward_collision(iterations: int = 420) -> RunMetrics:
    """Drive example 02's backend with the GUI defaults on ``inward_collision``.

    This is the path that currently overshoots joint limits (~0.019 rad on the
    headless backend; the examples-check report measured 0.0105 rad on the
    interactive Viser loop). Do not clip or hide that overshoot here.
    """
    import importlib

    collision_mod = importlib.import_module("02_collision_aware_IK")
    cfg = collision_mod.resolve_robot_configuration("panda")
    backend = collision_mod.embodiKBackend(cfg)
    backend.enable_self_collision(True)
    home = backend.get_pose()
    home_t = np.asarray(home.translation, dtype=float).copy()
    home_R = np.asarray(home.rotation, dtype=float).copy()
    metrics = RunMetrics()
    q_prev = np.asarray(backend.q, dtype=float).copy()
    exclude_pairs = tuple(cfg.collision_exclusions or ())

    for iteration in range(iterations):
        offset = scripts.inward_collision(iteration)
        target = embodik.Rt(R=home_R, t=home_t + offset)
        backend.solve_step(
            target,
            DEFAULT_POS_GAIN,
            DEFAULT_ROT_GAIN,
            list(range(backend.arm_dofs)),
            backend.default_full.copy(),
            DEFAULT_NULLSPACE_GAIN,
            DEFAULT_NULLSPACE_ENABLED,
            ee_mode="SCALE_ELASTIC",
            ee_fallback=False,
            max_steps=1,
            adaptive_dt=DEFAULT_ADAPTIVE_DT,
            adaptive_dt_max_scale=DEFAULT_ADAPTIVE_DT_MAX_SCALE,
            adaptive_dt_reference_distance=DEFAULT_ADAPTIVE_DT_REFERENCE_DISTANCE,
        )
        q = np.asarray(backend.q, dtype=float)
        metrics.add_pose_error(
            float(
                np.linalg.norm(backend.robot.get_frame_pose(cfg.target_link).translation - target.t)
            )
        )
        metrics.add_joint_limit_violation(joint_limit_violation(backend.robot, q))
        metrics.add_step_jump(configuration_jump(backend.robot, q_prev, q))
        metrics.add_clearance(min_collision_clearance(backend.robot, exclude_pairs))
        q_prev = q.copy()
    return metrics


def run_dual_ects(iterations: int = 150) -> RunMetrics:
    from examples.utils.dual_iiwa_urdf import (
        build_dual_iiwa_urdf,
        get_dual_iiwa_default_configuration,
        get_dual_iiwa_frame_names,
    )

    left_frame, right_frame = get_dual_iiwa_frame_names()
    urdf_text = build_dual_iiwa_urdf()
    tmp = REPO_ROOT / "build" / "behavioral_dual_iiwa.urdf"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(urdf_text, encoding="utf-8")
    robot = embodik.RobotModel(str(tmp), floating_base=False)
    q = np.asarray(get_dual_iiwa_default_configuration(), dtype=float)
    robot.update_configuration(q)

    solver = embodik.KinematicsSolver(robot)
    solver.dt = DEFAULT_SOLVER_DT
    configure_solver_runtime_policy(solver)
    abs_task = solver.add_absolute_frame_task("absolute", left_frame, right_frame, 0.5)
    abs_task.priority = 0
    abs_task.weight = 1.0
    rel_task = solver.add_relative_frame_task("relative", left_frame, right_frame)
    rel_task.priority = 0
    rel_task.weight = 1.0
    posture = solver.add_posture_task("posture")
    posture.priority = 1
    posture.weight = DEFAULT_NULLSPACE_GAIN
    posture.set_target_configuration(q.copy())

    import importlib

    dual_example = importlib.import_module("05_dual_arm_ects")
    exclude_pairs = tuple(dual_example._dual_iiwa_collision_exclusions(robot))
    solver.configure_collision_constraint(
        min_distance=0.05,
        exclude_pairs=list(exclude_pairs),
        max_constraints=8,
    )

    left0 = robot.get_frame_pose(left_frame)
    right0 = robot.get_frame_pose(right_frame)
    mid0 = 0.5 * (np.asarray(left0.translation) + np.asarray(right0.translation))
    relative0 = embodik.compute_relative_frame(left0, right0)
    rel_t0 = np.asarray(relative0.translation, dtype=float).copy()
    rel_R0 = np.asarray(relative0.rotation, dtype=float).copy()
    metrics = RunMetrics()
    step_opts = _step_options()
    q_prev = q.copy()

    for iteration in range(iterations):
        offset = scripts.dual_shift(iteration)
        abs_target = embodik.Rt(R=np.asarray(left0.rotation), t=mid0 + offset)
        rel_target = embodik.Rt(R=rel_R0, t=rel_t0)
        targets = [
            _target("absolute", abs_target),
            _target("relative", rel_target),
        ]
        result = solver.solve_position_step(q, targets, step_opts)
        if result.status in ACCEPTED:
            q = np.asarray(result.q_solution, dtype=float)
        robot.update_configuration(q)
        left = robot.get_frame_pose(left_frame)
        right = robot.get_frame_pose(right_frame)
        mid = 0.5 * (np.asarray(left.translation) + np.asarray(right.translation))
        relative = embodik.compute_relative_frame(left, right)
        mid_err = float(np.linalg.norm(mid - abs_target.t))
        grasp_err = float(np.linalg.norm(np.asarray(relative.translation) - rel_t0))
        metrics.add_pose_error(max(mid_err, grasp_err))
        metrics.extra["mid_err"] = mid_err
        metrics.extra["grasp_err"] = grasp_err
        metrics.add_clearance(min_collision_clearance(robot, exclude_pairs))
        metrics.add_step_jump(configuration_jump(robot, q_prev, q))
        q_prev = q.copy()
    return metrics


def run_bimanual(variant: str = "sg2", iterations: int = 420) -> RunMetrics:
    from examples.example_helpers.common_bimanual_solver_fixture import (
        build_common_bimanual_solver_fixture,
    )

    fixture = build_common_bimanual_solver_fixture(variant)
    robot = fixture.robot
    solver = fixture.solver
    q = fixture.q0.copy()
    left_frame = fixture.frame_map["left_tool"]
    right_frame = fixture.frame_map["right_tool"]
    left_name = "left_tool_pose"
    right_name = "right_tool_pose"
    exclude_pairs = fixture.collision_exclude_pairs

    robot.update_configuration(q)
    left0 = robot.get_frame_pose(left_frame)
    right0 = robot.get_frame_pose(right_frame)
    left_t = np.asarray(left0.translation, dtype=float).copy()
    right_t = np.asarray(right0.translation, dtype=float).copy()
    left_R = np.asarray(left0.rotation, dtype=float).copy()
    right_R = np.asarray(right0.rotation, dtype=float).copy()
    metrics = RunMetrics()
    # Example 06 default IK Iterations slider is 2.
    step_opts = _step_options(max_steps=2)
    q_prev = q.copy()
    left_errors: list[float] = []
    right_errors: list[float] = []

    for iteration in range(iterations):
        left_target = embodik.Rt(
            R=left_R, t=left_t + scripts.circle_bimanual(iteration, side="left")
        )
        right_target = embodik.Rt(
            R=right_R, t=right_t + scripts.circle_bimanual(iteration, side="right")
        )
        targets = [
            _target(right_name, right_target),
            _target(left_name, left_target),
        ]
        result = solver.solve_position_step(q, targets, step_opts)
        if result.status in ACCEPTED:
            q = np.asarray(result.q_solution, dtype=float)
        robot.update_configuration(q)
        left_err = float(
            np.linalg.norm(robot.get_frame_pose(left_frame).translation - left_target.t)
        )
        right_err = float(
            np.linalg.norm(robot.get_frame_pose(right_frame).translation - right_target.t)
        )
        left_errors.append(left_err)
        right_errors.append(right_err)
        metrics.add_pose_error(max(left_err, right_err))
        metrics.add_clearance(min_collision_clearance(robot, exclude_pairs))
        metrics.add_joint_limit_violation(joint_limit_violation(robot, q))
        metrics.add_step_jump(configuration_jump(robot, q_prev, q))
        q_prev = q.copy()
    metrics.extra["left_final"] = left_errors[-1]
    metrics.extra["right_final"] = right_errors[-1]
    metrics.extra["left_p95"] = float(np.percentile(left_errors, 95))
    metrics.extra["right_p95"] = float(np.percentile(right_errors, 95))
    return metrics


def run_bimanual_rby1(iterations: int = 420) -> RunMetrics:
    """Drive example 06 RB-Y1 through the shared bimanual circle script headlessly."""
    import importlib

    from embodik.models.rby1 import resolve_rby1_urdf
    from examples.example_helpers.common_bimanual_model_utils import (
        default_common_bimanual_ik_joint_names,
        resolve_common_bimanual_frames,
    )
    from examples.example_helpers.common_bimanual_teleop_app import (
        DEFAULT_ARM_NULLSPACE_WEIGHT,
        DEFAULT_POSTURE_WEIGHT,
        DEFAULT_RBY1_SEED,
        DEFAULT_SOLVER_DT,
        _apply_named_joint_seed,
        _apply_soft_lift_margin,
        _compute_support_polygon_from_contacts,
        _configure_collision_constraint,
        _generate_common_bimanual_collision_include_pairs,
        _generate_consecutive_collision_exclusions,
    )

    example06 = importlib.import_module("06_bimanual_whole_body_ik")
    urdf_path = example06._prepare_rby1_tip_frame_urdf(resolve_rby1_urdf("m"))
    collision_urdf_path = urdf_path

    full_robot = embodik.RobotModel(str(collision_urdf_path), floating_base=False)
    ik_joint_names = default_common_bimanual_ik_joint_names(full_robot.get_joint_names())
    robot = embodik.RobotModel(
        str(collision_urdf_path),
        actuated_joint_names=ik_joint_names,
        floating_base=False,
    )
    q_lo, q_hi = robot.get_joint_limits()
    q = robot.neutral_configuration()
    joint_names = list(robot.get_joint_names())
    joint_name_to_cfg: dict[str, int] = {}
    for name in joint_names:
        try:
            joint_name_to_cfg[name] = int(robot.get_joint_config_index(name))
        except Exception:
            pass
    q = _apply_named_joint_seed(q, joint_name_to_cfg, q_lo, q_hi, DEFAULT_RBY1_SEED)
    q = _apply_soft_lift_margin(q, joint_name_to_cfg=joint_name_to_cfg, q_lo=q_lo, q_hi=q_hi)
    robot.update_configuration(q)
    frames = resolve_common_bimanual_frames(robot.get_frame_names())
    support = _compute_support_polygon_from_contacts(
        robot, ("wheel_fl_link", "wheel_fr_link", "wheel_rl_link", "wheel_rr_link")
    )

    solver = embodik.KinematicsSolver(robot)
    solver.dt = DEFAULT_SOLVER_DT
    configure_solver_runtime_policy(solver)
    solver.enable_position_limits(True)
    solver.enable_velocity_limits(True)
    right_task = solver.add_frame_task("right_tool_pose", frames["right_tool"])
    left_task = solver.add_frame_task("left_tool_pose", frames["left_tool"])
    for task in (right_task, left_task):
        task.priority = 0
        task.weight = 1.0
    posture = solver.add_posture_task("bimanual_posture")
    posture.priority = 1
    posture.weight = DEFAULT_POSTURE_WEIGHT
    posture.set_target_configuration(q.copy())
    if hasattr(posture, "set_controlled_joint_indices"):
        posture_idxs = [
            joint_name_to_cfg[name] for name in ("torso_0",) if name in joint_name_to_cfg
        ]
        posture.set_controlled_joint_indices(posture_idxs)
    arm_null = solver.add_posture_task("arm_nullspace")
    arm_null.priority = 1
    arm_null.weight = DEFAULT_ARM_NULLSPACE_WEIGHT
    arm_null.set_target_configuration(q.copy())

    exclude_pairs = _generate_consecutive_collision_exclusions(robot, urdf_path)
    include_pairs = _generate_common_bimanual_collision_include_pairs(
        robot, urdf_path, exclude_pairs
    )
    _configure_collision_constraint(
        solver,
        enabled=True,
        min_distance_m=0.02,
        max_constraints=8,
        tuning_mode="balanced",
        include_pairs=include_pairs,
        exclude_pairs=exclude_pairs,
    )
    solver.configure_com_constraint(
        support_polygon=support,
        margin=0.10,
        frame_name=frames["base"],
        com_vel_max=0.4,
        com_acc_max=0.1,
        use_acceleration_limits=False,
        proximity_fraction=0.05,
    )

    left0 = robot.get_frame_pose(frames["left_tool"])
    right0 = robot.get_frame_pose(frames["right_tool"])
    left_t = np.asarray(left0.translation, dtype=float).copy()
    right_t = np.asarray(right0.translation, dtype=float).copy()
    left_R = np.asarray(left0.rotation, dtype=float).copy()
    right_R = np.asarray(right0.rotation, dtype=float).copy()
    metrics = RunMetrics()
    step_opts = _step_options(max_steps=2)
    q_prev = q.copy()
    left_errors: list[float] = []
    right_errors: list[float] = []
    for iteration in range(iterations):
        left_target = embodik.Rt(
            R=left_R, t=left_t + scripts.circle_bimanual(iteration, side="left")
        )
        right_target = embodik.Rt(
            R=right_R, t=right_t + scripts.circle_bimanual(iteration, side="right")
        )
        result = solver.solve_position_step(
            q,
            [
                _target("right_tool_pose", right_target),
                _target("left_tool_pose", left_target),
            ],
            step_opts,
        )
        if result.status in ACCEPTED:
            q = np.asarray(result.q_solution, dtype=float)
        robot.update_configuration(q)
        left_err = float(
            np.linalg.norm(robot.get_frame_pose(frames["left_tool"]).translation - left_target.t)
        )
        right_err = float(
            np.linalg.norm(robot.get_frame_pose(frames["right_tool"]).translation - right_target.t)
        )
        left_errors.append(left_err)
        right_errors.append(right_err)
        metrics.add_pose_error(max(left_err, right_err))
        metrics.add_clearance(min_collision_clearance(robot, exclude_pairs))
        metrics.add_joint_limit_violation(joint_limit_violation(robot, q))
        metrics.add_step_jump(configuration_jump(robot, q_prev, q))
        q_prev = q.copy()
    metrics.extra["left_final"] = left_errors[-1]
    metrics.extra["right_final"] = right_errors[-1]
    metrics.extra["left_p95"] = float(np.percentile(left_errors, 95))
    metrics.extra["right_p95"] = float(np.percentile(right_errors, 95))
    return metrics


def run_g1_arms(iterations: int = 420) -> RunMetrics:
    from examples.example_helpers.g1_ik_runtime import _apply_g1_soft_knee_seed
    from examples.example_helpers.g1_model_utils import (
        create_g1_robot_model,
        g1_collision_pairs_for_preset,
        resolve_frames_for_g1_base_mode,
    )

    robot = create_g1_robot_model(floating_base=True, reduced_ik=True)
    q = np.asarray(_apply_g1_soft_knee_seed(robot, robot.neutral_configuration()), dtype=float)
    robot.update_configuration(q)
    frames = resolve_frames_for_g1_base_mode(robot.get_frame_names())
    solver = embodik.KinematicsSolver(robot)
    solver.dt = DEFAULT_SOLVER_DT
    configure_solver_runtime_policy(solver)

    for key, frame in frames.items():
        task = solver.add_frame_task(key, frame)
        task.priority = 0
        task.weight = 1.0
    posture = solver.add_posture_task("posture")
    posture.priority = 1
    posture.weight = DEFAULT_NULLSPACE_GAIN
    posture.set_target_configuration(q.copy())

    # Clearance uses the example's curated include pairs (core preset). Raw
    # min-over-all-pairs is dominated by always-adjacent geometries (~-47 mm).
    include_pairs = g1_collision_pairs_for_preset(robot, "core")
    include_set = {frozenset(pair) for pair in include_pairs}
    all_pairs = (
        [tuple(map(str, p)) for p in robot.get_collision_pair_names()]
        if hasattr(robot, "get_collision_pair_names")
        else []
    )
    exclude_for_clearance = [pair for pair in all_pairs if frozenset(pair) not in include_set]

    home = {
        key: (
            np.asarray(robot.get_frame_pose(frame).translation, dtype=float).copy(),
            np.asarray(robot.get_frame_pose(frame).rotation, dtype=float).copy(),
        )
        for key, frame in frames.items()
    }
    metrics = RunMetrics()
    step_opts = _step_options()
    q_prev = q.copy()
    palm_errors: list[float] = []
    foot_errors: list[float] = []

    for iteration in range(iterations):
        targets = []
        desired = {}
        for key, (t0, R0) in home.items():
            if key == "right_palm":
                offset = scripts.g1_arms(iteration, side="right")
            elif key == "left_palm":
                offset = scripts.g1_arms(iteration, side="left")
            else:
                offset = np.zeros(3, dtype=float)
            pose = embodik.Rt(R=R0, t=t0 + offset)
            desired[key] = pose
            targets.append(_target(key, pose))
        result = solver.solve_position_step(q, targets, step_opts)
        if result.status in ACCEPTED:
            q = np.asarray(result.q_solution, dtype=float)
        robot.update_configuration(q)
        right_err = float(
            np.linalg.norm(
                robot.get_frame_pose(frames["right_palm"]).translation - desired["right_palm"].t
            )
        )
        left_err = float(
            np.linalg.norm(
                robot.get_frame_pose(frames["left_palm"]).translation - desired["left_palm"].t
            )
        )
        palm_errors.append(max(right_err, left_err))
        foot = 0.0
        for foot_key in ("right_ankle", "left_ankle"):
            if foot_key in frames and foot_key in desired:
                foot = max(
                    foot,
                    float(
                        np.linalg.norm(
                            robot.get_frame_pose(frames[foot_key]).translation - desired[foot_key].t
                        )
                    ),
                )
        foot_errors.append(foot)
        metrics.add_pose_error(max(right_err, left_err))
        metrics.add_clearance(min_collision_clearance(robot, exclude_for_clearance))
        metrics.add_step_jump(configuration_jump(robot, q_prev, q))
        q_prev = q.copy()
    metrics.extra["palm_final"] = palm_errors[-1]
    metrics.extra["palm_p95"] = float(np.percentile(palm_errors, 95))
    metrics.extra["foot_final"] = foot_errors[-1]
    return metrics


def run_spot_locomanip_headless(
    *,
    policy: str,
    steps: int = 300,
) -> RunMetrics:
    """Run example 09's headless loop and record base height / tilt."""
    import argparse
    import importlib.util
    import math

    import mujoco
    from example_helpers.spot_locomanip_policy import parse_policy

    example_path = EXAMPLES / "09_spot_locomanip_mjviser.py"
    module_name = "spot_locomanip_behavioral"
    spec = importlib.util.spec_from_file_location(module_name, example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses look up the class module in sys.modules during decoration.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    args = argparse.Namespace(
        policy=policy,
        policy_checkpoint=None,
        scene=None,
        spot_urdf=None,
        headless=True,
        steps=steps,
        dt=0.01,
        spawn_manipulation_objects=False,
        default_gains=True,
        port=8080,
        control_mode="pose",
        policy_rate_hz=getattr(module, "DEFAULT_POLICY_RATE_HZ", 50.0),
        async_ik_rate_hz=getattr(module, "DEFAULT_ASYNC_IK_RATE_HZ", 50.0),
        gpu_wbc=False,
    )
    model = module.load_spot_mujoco_model(None, apply_default_gains=True)
    data = mujoco.MjData(model)
    controller = module.SpotLocomanipController(
        model,
        policy=parse_policy(policy),
        policy_checkpoint=None,
        spot_urdf=None,
        dt=args.dt,
        policy_rate_hz=float(args.policy_rate_hz),
        async_ik_rate_hz=float(args.async_ik_rate_hz),
        gpu_args=args,
    )
    controller.reset(model, data)
    controller.adapter.set_manipulation_objects_enabled(data, False)

    metrics = RunMetrics()
    min_z = float("inf")
    max_tilt_deg = 0.0
    for _ in range(steps):
        controller.step(model, data, control_mode="pose", ik_enabled=False)
        mujoco.mj_step(model, data)
        if (
            not np.isfinite(data.qpos).all()
            or not np.isfinite(data.qvel).all()
            or not np.isfinite(data.ctrl).all()
        ):
            raise RuntimeError("MuJoCo state became non-finite")
        z = float(data.qpos[2])
        _w, qx, qy, _qz = (float(v) for v in data.qpos[3:7])
        # Body-z vs world-z angle from free-joint quaternion (wxyz).
        cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy)))
        tilt_deg = math.degrees(math.acos(cos_tilt))
        min_z = min(min_z, z)
        max_tilt_deg = max(max_tilt_deg, tilt_deg)
    metrics.extra["min_base_z"] = min_z
    metrics.extra["max_tilt_deg"] = max_tilt_deg
    return metrics
