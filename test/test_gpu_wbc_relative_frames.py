from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

import embodik
from embodik.gpu.wbc import GpuWbcFloatingMultiFrameSolver, GpuWbcMultiFrameSolver
from embodik.gpu.wbc.contracts import normalize_frame_reference_names

G1_URDF = (
    Path(__file__).resolve().parents[1]
    / "examples/assets/g1/visual/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"
)


def _rot_to_quat_xyzw(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit XYZW quaternion."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def _rot_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    xyzw = _rot_to_quat_xyzw(rotation)
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _pose_to_xyzw_vec(pose: object) -> np.ndarray:
    return np.concatenate([pose.translation, _rot_to_quat_xyzw(pose.rotation)])


def _pose_to_wxyz_vec(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    return np.concatenate([position, _rot_to_quat_wxyz(rotation)])


def _make_runtime_stub(
    torch_mod: object,
    *,
    batch_size: int,
    velocity_dim: int,
    frames: tuple[str, ...],
    frame_reference_names: tuple[str | None, ...] | None = None,
    frame_task_dimensions: tuple[int, ...] | None = None,
    secondary_frame_names: tuple[str, ...] = (),
    secondary_frame_reference_names: tuple[str | None, ...] | None = None,
    secondary_frame_task_dimensions: tuple[int, ...] = (),
    secondary_frame_targets_wxyz: np.ndarray | None = None,
    secondary_frame_position_gains: tuple[float, ...] = (),
    secondary_frame_orientation_gains: tuple[float, ...] = (),
    secondary_frame_weights: tuple[float, ...] = (),
    dtype: object | None = None,
):
    from embodik.gpu.wbc._runtime.multi_pose_solver import (
        DeviceResidentMultiFramePoseSolver,
        MultiFramePoseSolveConfig,
    )

    dt = torch_mod.float64 if dtype is None else dtype
    core = DeviceResidentMultiFramePoseSolver.__new__(DeviceResidentMultiFramePoseSolver)
    core.torch = torch_mod
    core.device = torch_mod.device("cpu")
    core.config = MultiFramePoseSolveConfig(
        position_gain=1.0,
        orientation_gain=1.0,
        max_linear_speed=100.0,
        max_angular_speed=100.0,
    )
    core.batch_size = batch_size
    core.velocity_dim = velocity_dim
    core.frames = tuple(frames)
    core.frame_count = len(core.frames)
    core.frame_task_dimensions = (
        (6,) * core.frame_count if frame_task_dimensions is None else tuple(frame_task_dimensions)
    )
    core.frame_contact_constraints = (False,) * core.frame_count
    core.frame_reference_names = normalize_frame_reference_names(
        frame_reference_names,
        target_frames=core.frames,
        label="frame_reference_names",
    )
    core.secondary_frame_reference_names = normalize_frame_reference_names(
        secondary_frame_reference_names,
        target_frames=tuple(secondary_frame_names),
        label="secondary_frame_reference_names",
    )
    kinematics_frames = core.frames
    for frame in secondary_frame_names:
        if frame not in kinematics_frames:
            kinematics_frames += (frame,)
    for ref in (*core.frame_reference_names, *core.secondary_frame_reference_names):
        if ref is not None and ref not in kinematics_frames:
            kinematics_frames += (ref,)
    core._kinematics_frames = kinematics_frames
    core._torso_frame_index = None
    core._primary_reference_indices = tuple(
        None if ref is None else kinematics_frames.index(ref) for ref in core.frame_reference_names
    )
    core._has_primary_relative_frames = any(
        idx is not None for idx in core._primary_reference_indices
    )
    core._secondary_frame_indices = tuple(
        kinematics_frames.index(frame) for frame in secondary_frame_names
    )
    core._secondary_reference_indices = tuple(
        None if ref is None else kinematics_frames.index(ref)
        for ref in core.secondary_frame_reference_names
    )
    core._has_secondary_relative_frames = any(
        idx is not None for idx in core._secondary_reference_indices
    )
    core._orientation_frame_mask = torch_mod.tensor(
        [dim == 6 for dim in core.frame_task_dimensions], dtype=torch_mod.bool
    )
    core._frame_position_gains = torch_mod.ones(core.frame_count, dtype=dt)
    core._frame_orientation_gains = torch_mod.ones(core.frame_count, dtype=dt)
    core._compiled_errors = None
    core._compiled_task_state = None
    core.secondary_frame_tasks_enabled = bool(secondary_frame_names)
    core._secondary_frame_task_dimensions = tuple(secondary_frame_task_dimensions)
    core._secondary_frame_orientation_only = (False,) * len(secondary_frame_names)
    if core.secondary_frame_tasks_enabled:
        assert secondary_frame_targets_wxyz is not None
        core._secondary_frame_targets = torch_mod.tensor(secondary_frame_targets_wxyz, dtype=dt)
        core._secondary_frame_position_gains = torch_mod.tensor(
            secondary_frame_position_gains, dtype=dt
        )
        core._secondary_frame_orientation_gains = torch_mod.tensor(
            secondary_frame_orientation_gains, dtype=dt
        )
        core._secondary_frame_weights = torch_mod.tensor(secondary_frame_weights, dtype=dt)
    else:
        core._secondary_frame_targets = None
        core._secondary_frame_position_gains = None
        core._secondary_frame_orientation_gains = None
        core._secondary_frame_weights = None
    return core


def test_public_solver_signatures_expose_reference_frame_defaults() -> None:
    for cls in (
        GpuWbcMultiFrameSolver,
        GpuWbcFloatingMultiFrameSolver,
    ):
        sig = inspect.signature(cls.__init__)
        assert "frame_reference_names" in sig.parameters
        assert sig.parameters["frame_reference_names"].default is None
        assert "secondary_frame_reference_names" in sig.parameters
        assert sig.parameters["secondary_frame_reference_names"].default is None


def test_frame_reference_name_validation() -> None:
    frames = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
    available = {"pelvis", "torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"}

    assert normalize_frame_reference_names(
        None, target_frames=frames, label="frame_reference_names", available_frames=available
    ) == (None, None, None)

    assert (
        normalize_frame_reference_names(
            None, target_frames=(), label="secondary_frame_reference_names"
        )
        == ()
    )
    assert (
        normalize_frame_reference_names(
            (), target_frames=(), label="secondary_frame_reference_names"
        )
        == ()
    )

    assert normalize_frame_reference_names(
        (None, "torso_link", "torso_link"),
        target_frames=frames,
        label="frame_reference_names",
        available_frames=available,
    ) == (None, "torso_link", "torso_link")

    with pytest.raises(ValueError, match="same length"):
        normalize_frame_reference_names(
            ("torso_link",), target_frames=frames, label="frame_reference_names"
        )

    with pytest.raises(ValueError, match="same length"):
        normalize_frame_reference_names(
            ("torso_link",), target_frames=(), label="secondary_frame_reference_names"
        )

    with pytest.raises(ValueError, match="nonempty frame names or None"):
        normalize_frame_reference_names(
            (None, "", "torso_link"), target_frames=frames, label="frame_reference_names"
        )

    with pytest.raises(ValueError, match="cannot equal the target frame"):
        normalize_frame_reference_names(
            ("torso_link", None, None),
            target_frames=frames,
            label="frame_reference_names",
            available_frames=available,
        )

    with pytest.raises(ValueError, match="unknown frame 'nonexistent_link'"):
        normalize_frame_reference_names(
            (None, "nonexistent_link", None),
            target_frames=frames,
            label="frame_reference_names",
            available_frames=available,
        )


def test_gpu_relative_pose_error_and_jacobian_match_cpu_kinematics_solver() -> None:
    torch = pytest.importorskip("torch")
    assert G1_URDF.exists(), f"Missing G1 URDF at {G1_URDF}"

    robot = embodik.RobotModel(str(G1_URDF))
    frames = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
    refs = (None, "torso_link", "torso_link")
    batch_size = 4

    core = _make_runtime_stub(
        torch,
        batch_size=batch_size,
        velocity_dim=robot.nv,
        frames=frames,
        frame_reference_names=refs,
        dtype=torch.float64,
    )
    assert core._kinematics_frames == frames
    assert core._primary_reference_indices == (None, 0, 0)

    rng = np.random.default_rng(42)
    q_min, q_max = robot.get_joint_limits()
    q_lo = np.maximum(q_min, -0.5)
    q_hi = np.minimum(q_max, 0.5)

    full_poses = np.zeros((batch_size, len(core._kinematics_frames), 7), dtype=np.float64)
    full_jacs = np.zeros((batch_size, len(core._kinematics_frames), 6, robot.nv), dtype=np.float64)
    targets_wxyz = np.zeros((batch_size, len(frames), 7), dtype=np.float64)
    cpu_errors = np.zeros((batch_size, len(frames), 6), dtype=np.float64)
    cpu_jacs = np.zeros((batch_size, len(frames), 6, robot.nv), dtype=np.float64)

    for b in range(batch_size):
        q = rng.uniform(q_lo, q_hi)
        robot.update_configuration(q)
        for idx, frame in enumerate(core._kinematics_frames):
            full_poses[b, idx] = _pose_to_xyzw_vec(robot.get_frame_pose(frame))
            full_jacs[b, idx] = robot.get_frame_jacobian(frame)

        solver = embodik.KinematicsSolver(robot)
        torso_task = solver.add_frame_task("torso", "torso_link", embodik.TaskType.FRAME_POSE)
        left_task = solver.add_relative_frame_task("left_rel", "torso_link", "left_wrist_yaw_link")
        right_task = solver.add_relative_frame_task(
            "right_rel", "torso_link", "right_wrist_yaw_link"
        )
        for t in (torso_task, left_task, right_task):
            t.update(robot)

        # Build non-trivial position + orientation targets for every frame in every world
        torso_cur = robot.get_frame_pose("torso_link")
        torso_t_pos = torso_cur.translation + rng.uniform(-0.08, 0.08, size=3)
        torso_t_rot = (
            _axis_angle_rotation(rng.normal(size=3), float(rng.uniform(0.1, 0.45)))
            @ torso_cur.rotation
        )
        torso_task.set_target_pose(torso_t_pos, torso_t_rot)
        targets_wxyz[b, 0] = _pose_to_wxyz_vec(torso_t_pos, torso_t_rot)
        cpu_errors[b, 0] = torso_task.get_error()
        cpu_jacs[b, 0] = torso_task.get_jacobian()

        for slot, rel_task in ((1, left_task), (2, right_task)):
            t_pos = rel_task.current_position + rng.uniform(-0.1, 0.1, size=3)
            t_rot = (
                _axis_angle_rotation(rng.normal(size=3), float(rng.uniform(0.1, 0.55)))
                @ rel_task.current_orientation
            )
            rel_task.set_target_pose(t_pos, t_rot)
            targets_wxyz[b, slot] = _pose_to_wxyz_vec(t_pos, t_rot)
            cpu_errors[b, slot] = rel_task.get_error()
            cpu_jacs[b, slot] = rel_task.get_jacobian()

    pose_t = torch.tensor(full_poses, dtype=torch.float64)
    jac_t = torch.tensor(full_jacs, dtype=torch.float64).reshape(
        batch_size, len(core._kinematics_frames) * 6, robot.nv
    )
    target_t = torch.tensor(targets_wxyz, dtype=torch.float64)

    primary_pose, primary_jac, _, _ = core._split_kinematics(pose_t, jac_t)
    primary_pose_only = core._primary_pose(pose_t)
    assert torch.allclose(primary_pose, primary_pose_only, atol=1e-12)

    pos_err, _, ori_err, _ = core._errors_eager(primary_pose, target_t)
    gpu_err = torch.cat((pos_err, ori_err), dim=-1).numpy()
    gpu_jac = primary_jac.reshape(batch_size, len(frames), 6, robot.nv).numpy()

    max_err_diff = float(np.max(np.abs(gpu_err - cpu_errors)))
    max_jac_diff = float(np.max(np.abs(gpu_jac - cpu_jacs)))
    assert max_err_diff < 1e-11, f"Pose error parity mismatch: {max_err_diff}"
    assert max_jac_diff < 1e-11, f"Relative Jacobian parity mismatch: {max_jac_diff}"

    # Verify float32 accuracy as well (matching GPU runtime precision)
    pose_f32 = pose_t.to(torch.float32)
    jac_f32 = jac_t.to(torch.float32)
    target_f32 = target_t.to(torch.float32)
    core_f32 = _make_runtime_stub(
        torch,
        batch_size=batch_size,
        velocity_dim=robot.nv,
        frames=frames,
        frame_reference_names=refs,
        dtype=torch.float32,
    )
    p32, j32, _, _ = core_f32._split_kinematics(pose_f32, jac_f32)
    pe32, _, oe32, _ = core_f32._errors_eager(p32, target_f32)
    gpu_err_f32 = torch.cat((pe32, oe32), dim=-1).numpy()
    gpu_jac_f32 = j32.reshape(batch_size, len(frames), 6, robot.nv).numpy()
    assert float(np.max(np.abs(gpu_err_f32 - cpu_errors))) < 1e-5
    assert float(np.max(np.abs(gpu_jac_f32 - cpu_jacs))) < 1e-5


def test_gpu_relative_frame_multistep_ik_convergence_parity() -> None:
    torch = pytest.importorskip("torch")
    robot = embodik.RobotModel(str(G1_URDF))
    frames = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
    refs = (None, "torso_link", "torso_link")

    q_min, q_max = robot.get_joint_limits()
    q_init = np.zeros(robot.nq, dtype=np.float64)
    q_init = np.clip(q_init, q_min, q_max)
    robot.update_configuration(q_init)

    # Perturbed reachable target configuration for both torso (base) and hands (relative to torso)
    rng = np.random.default_rng(7)
    q_goal = np.clip(q_init + rng.uniform(-0.15, 0.15, size=robot.nq), q_min, q_max)
    robot.update_configuration(q_goal)
    goal_torso = robot.get_frame_pose("torso_link")

    cpu_probe = embodik.KinematicsSolver(robot)
    probe_left = cpu_probe.add_relative_frame_task("l", "torso_link", "left_wrist_yaw_link")
    probe_right = cpu_probe.add_relative_frame_task("r", "torso_link", "right_wrist_yaw_link")
    probe_left.update(robot)
    probe_right.update(robot)
    goal_left_pos, goal_left_rot = (
        probe_left.current_position.copy(),
        probe_left.current_orientation.copy(),
    )
    goal_right_pos, goal_right_rot = (
        probe_right.current_position.copy(),
        probe_right.current_orientation.copy(),
    )

    targets_wxyz = np.stack(
        [
            _pose_to_wxyz_vec(goal_torso.translation, goal_torso.rotation),
            _pose_to_wxyz_vec(goal_left_pos, goal_left_rot),
            _pose_to_wxyz_vec(goal_right_pos, goal_right_rot),
        ],
        axis=0,
    )[None, :, :]
    target_t = torch.tensor(targets_wxyz, dtype=torch.float64)

    core = _make_runtime_stub(
        torch,
        batch_size=1,
        velocity_dim=robot.nv,
        frames=frames,
        frame_reference_names=refs,
        dtype=torch.float64,
    )
    from embodik.gpu.wbc._runtime.multi_pose_solver import MultiFramePoseSolveConfig

    core.config = MultiFramePoseSolveConfig(
        position_gain=4.0,
        orientation_gain=4.0,
        max_linear_speed=10.0,
        max_angular_speed=10.0,
    )
    core._frame_position_gains = torch.full((3,), 4.0, dtype=torch.float64)
    core._frame_orientation_gains = torch.full((3,), 4.0, dtype=torch.float64)

    # Run 40 damped-least-squares steps using the GPU relative-frame pipeline
    q_gpu = q_init.copy()
    dt = 0.1
    damping = 1e-3
    for _ in range(40):
        robot.update_configuration(q_gpu)
        fp = np.stack([_pose_to_xyzw_vec(robot.get_frame_pose(f)) for f in frames], axis=0)[
            None, :, :
        ]
        fj = np.stack([robot.get_frame_jacobian(f) for f in frames], axis=0)[None, :, :, :]
        pose_t = torch.tensor(fp, dtype=torch.float64)
        jac_t = torch.tensor(fj, dtype=torch.float64).reshape(1, len(frames) * 6, robot.nv)
        primary_pose, primary_jac, _, _ = core._split_kinematics(pose_t, jac_t)
        pos_norm, ori_norm, twist = core._task_state_eager(primary_pose, target_t)
        J = primary_jac[0]
        v = twist[0]
        jjt = J @ J.T + (damping**2) * torch.eye(J.shape[0], dtype=torch.float64)
        dq = (J.T @ torch.linalg.solve(jjt, v)).numpy()
        q_gpu = np.clip(q_gpu + dt * dq, q_min, q_max)

    # Verify final errors against CPU RelativeFrameTask ground truth
    robot.update_configuration(q_gpu)
    verify_solver = embodik.KinematicsSolver(robot)
    vt = verify_solver.add_frame_task("torso", "torso_link", embodik.TaskType.FRAME_POSE)
    vl = verify_solver.add_relative_frame_task("l", "torso_link", "left_wrist_yaw_link")
    vr = verify_solver.add_relative_frame_task("r", "torso_link", "right_wrist_yaw_link")
    vt.set_target_pose(goal_torso.translation, goal_torso.rotation)
    vl.set_target_pose(goal_left_pos, goal_left_rot)
    vr.set_target_pose(goal_right_pos, goal_right_rot)
    for t in (vt, vl, vr):
        t.update(robot)
        err = t.get_error()
        assert float(np.linalg.norm(err[:3])) < 1e-3
        assert float(np.linalg.norm(err[3:])) < 5e-3

    # Also verify single-step velocity parity against CPU KinematicsSolver at q_init
    robot.update_configuration(q_init)
    cpu_step_solver = embodik.KinematicsSolver(robot)
    ct = cpu_step_solver.add_frame_task("torso", "torso_link", embodik.TaskType.FRAME_POSE)
    cl = cpu_step_solver.add_relative_frame_task("l", "torso_link", "left_wrist_yaw_link")
    cr = cpu_step_solver.add_relative_frame_task("r", "torso_link", "right_wrist_yaw_link")
    ct.set_target_pose(goal_torso.translation, goal_torso.rotation)
    cl.set_target_pose(goal_left_pos, goal_left_rot)
    cr.set_target_pose(goal_right_pos, goal_right_rot)
    for t in (ct, cl, cr):
        t.update(robot)
    J_cpu = np.vstack([ct.get_jacobian(), cl.get_jacobian(), cr.get_jacobian()])
    e_cpu = np.concatenate([ct.get_error(), cl.get_error(), cr.get_error()]) * 4.0
    dq_cpu = J_cpu.T @ np.linalg.solve(
        J_cpu @ J_cpu.T + (damping**2) * np.eye(J_cpu.shape[0]), e_cpu
    )

    fp0 = np.stack([_pose_to_xyzw_vec(robot.get_frame_pose(f)) for f in frames], axis=0)[None]
    fj0 = np.stack([robot.get_frame_jacobian(f) for f in frames], axis=0)[None]
    p0, j0, _, _ = core._split_kinematics(
        torch.tensor(fp0, dtype=torch.float64),
        torch.tensor(fj0, dtype=torch.float64).reshape(1, len(frames) * 6, robot.nv),
    )
    _, _, twist0 = core._task_state_eager(p0, target_t)
    J_gpu = j0[0].numpy()
    dq_gpu = J_gpu.T @ np.linalg.solve(
        J_gpu @ J_gpu.T + (damping**2) * np.eye(J_gpu.shape[0]), twist0[0].numpy()
    )
    assert float(np.max(np.abs(dq_gpu - dq_cpu))) < 1e-11


def test_secondary_relative_frame_matches_cpu_relative_task() -> None:
    torch = pytest.importorskip("torch")
    robot = embodik.RobotModel(str(G1_URDF))
    rng = np.random.default_rng(123)
    q_min, q_max = robot.get_joint_limits()
    q = rng.uniform(np.maximum(q_min, -0.4), np.minimum(q_max, 0.4))
    robot.update_configuration(q)

    cpu_solver = embodik.KinematicsSolver(robot)
    rel_task = cpu_solver.add_relative_frame_task("sec_rel", "torso_link", "right_wrist_yaw_link")
    rel_task.update(robot)
    t_pos = rel_task.current_position + np.array([0.04, -0.03, 0.02])
    t_rot = _axis_angle_rotation(np.array([0.2, -0.5, 0.8]), 0.25) @ rel_task.current_orientation
    rel_task.set_target_pose(t_pos, t_rot)

    target_wxyz = _pose_to_wxyz_vec(t_pos, t_rot)
    core = _make_runtime_stub(
        torch,
        batch_size=2,
        velocity_dim=robot.nv,
        frames=("torso_link",),
        frame_reference_names=(None,),
        secondary_frame_names=("right_wrist_yaw_link",),
        secondary_frame_reference_names=("torso_link",),
        secondary_frame_task_dimensions=(6,),
        secondary_frame_targets_wxyz=target_wxyz[None, :],
        secondary_frame_position_gains=(1.0,),
        secondary_frame_orientation_gains=(1.0,),
        secondary_frame_weights=(1.0,),
        dtype=torch.float64,
    )
    assert core._kinematics_frames == ("torso_link", "right_wrist_yaw_link")
    assert core._secondary_frame_indices == (1,)
    assert core._secondary_reference_indices == (0,)

    full_pose = torch.tensor(
        np.stack(
            [_pose_to_xyzw_vec(robot.get_frame_pose(f)) for f in core._kinematics_frames], axis=0
        )[None, :, :],
        dtype=torch.float64,
    ).expand(2, -1, -1)
    full_jac = torch.tensor(
        np.stack([robot.get_frame_jacobian(f) for f in core._kinematics_frames], axis=0)[
            None, :, :, :
        ],
        dtype=torch.float64,
    ).expand(2, -1, -1, -1)

    from embodik.gpu.wbc._runtime._pose_math import (
        _orientation_error,
        _relative_pose_and_jacobian,
    )

    rel_pose, rel_jac = _relative_pose_and_jacobian(
        full_pose[:, 0], full_pose[:, 1], full_jac[:, 0], full_jac[:, 1]
    )
    target_batch = core._secondary_frame_targets[0].expand(2, -1)
    pos_err = target_batch[:, :3] - rel_pose[:, :3]
    ori_err, _ = _orientation_error(target_batch[:, 3:], rel_pose[:, 3:])
    gpu_err = torch.cat((pos_err, ori_err), dim=-1).numpy()

    assert float(np.max(np.abs(gpu_err[0] - rel_task.get_error()))) < 1e-11
    assert float(np.max(np.abs(gpu_err[1] - rel_task.get_error()))) < 1e-11
    assert float(np.max(np.abs(rel_jac[0].numpy() - rel_task.get_jacobian()))) < 1e-11
    assert float(np.max(np.abs(rel_jac[1].numpy() - rel_task.get_jacobian()))) < 1e-11


def test_default_none_reference_frames_preserve_exact_base_frame_fast_path() -> None:
    torch = pytest.importorskip("torch")
    frames = ("torso_link", "left_wrist_yaw_link")
    core = _make_runtime_stub(
        torch,
        batch_size=3,
        velocity_dim=7,
        frames=frames,
        frame_reference_names=None,
        dtype=torch.float32,
    )
    assert core.frame_reference_names == (None, None)
    assert core._has_primary_relative_frames is False
    assert core._has_secondary_relative_frames is False

    gen = torch.Generator().manual_seed(99)
    full_pose = torch.randn((3, 2, 7), generator=gen, dtype=torch.float32)
    full_jac = torch.randn((3, 12, 7), generator=gen, dtype=torch.float32)

    p, j, torso_p, torso_j = core._split_kinematics(full_pose, full_jac)
    p_only = core._primary_pose(full_pose)
    assert torch.equal(p, full_pose)
    assert torch.equal(p_only, full_pose)
    assert torch.equal(j, full_jac)
    assert torso_p is None
    assert torso_j is None

    # Also verify _relative_pose_xyzw matches identity reference exactly
    id_ref = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    tgt = torch.tensor([[0.3, -0.2, 0.5, 0.1, -0.2, 0.3, 0.92736185]], dtype=torch.float64)
    tgt[:, 3:] /= torch.linalg.vector_norm(tgt[:, 3:], dim=-1, keepdim=True)
    from embodik.gpu.wbc._runtime._pose_math import _relative_pose_xyzw

    rel = _relative_pose_xyzw(id_ref, tgt)
    assert torch.allclose(rel, tgt, atol=1e-12)
