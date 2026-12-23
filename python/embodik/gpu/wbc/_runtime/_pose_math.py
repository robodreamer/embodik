"""Small graph-capturable pose operations shared by the GPU WBC runtime."""

from __future__ import annotations

from typing import Any


def _quaternion_multiply(first: Any, second: Any) -> Any:
    import torch

    x1, y1, z1, w1 = first.unbind(-1)
    x2, y2, z2, w2 = second.unbind(-1)
    return torch.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        dim=-1,
    )


def _quat_xyzw_to_matrix(quaternion_xyzw: Any) -> Any:
    import torch

    quat = quaternion_xyzw / torch.linalg.vector_norm(
        quaternion_xyzw, dim=-1, keepdim=True
    ).clamp_min(1e-12)
    x, y, z, w = quat.unbind(-1)
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    row1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _relative_pose_xyzw(reference_pose_xyzw: Any, target_pose_xyzw: Any) -> Any:
    """Compute T_ref^{-1} * T_target matching CPU compute_relative_frame."""
    import torch

    ref_q = reference_pose_xyzw[..., 3:]
    ref_q = ref_q / torch.linalg.vector_norm(ref_q, dim=-1, keepdim=True).clamp_min(1e-12)
    tgt_q = target_pose_xyzw[..., 3:]
    tgt_q = tgt_q / torch.linalg.vector_norm(tgt_q, dim=-1, keepdim=True).clamp_min(1e-12)
    ref_rot_t = _quat_xyzw_to_matrix(ref_q).transpose(-1, -2)
    rel_pos = (
        ref_rot_t @ (target_pose_xyzw[..., :3] - reference_pose_xyzw[..., :3]).unsqueeze(-1)
    ).squeeze(-1)
    ref_q_conj = torch.cat((-ref_q[..., :3], ref_q[..., 3:]), dim=-1)
    rel_q = _quaternion_multiply(ref_q_conj, tgt_q)
    rel_q = rel_q / torch.linalg.vector_norm(rel_q, dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.cat((rel_pos, rel_q), dim=-1)


def _relative_pose_and_jacobian(
    reference_pose_xyzw: Any,
    target_pose_xyzw: Any,
    reference_jacobian: Any,
    target_jacobian: Any,
) -> tuple[Any, Any]:
    """Compute relative pose T_ref^{-1} * T_target and relative Jacobian.

    Matches C++ compute_relative_frame and compute_relative_jacobian:
    - p_rel = R_ref^T (p_target - p_ref)
    - q_rel = conj(q_ref) * q_target
    - J_rel_pos = R_ref^T (J_target_pos - J_ref_pos) + skew(p_rel) R_ref^T J_ref_rot
    - J_rel_rot = R_ref^T (J_target_rot - J_ref_rot)
    """
    import torch

    ref_q = reference_pose_xyzw[..., 3:]
    ref_q = ref_q / torch.linalg.vector_norm(ref_q, dim=-1, keepdim=True).clamp_min(1e-12)
    tgt_q = target_pose_xyzw[..., 3:]
    tgt_q = tgt_q / torch.linalg.vector_norm(tgt_q, dim=-1, keepdim=True).clamp_min(1e-12)
    ref_rot_t = _quat_xyzw_to_matrix(ref_q).transpose(-1, -2)
    rel_pos = (
        ref_rot_t @ (target_pose_xyzw[..., :3] - reference_pose_xyzw[..., :3]).unsqueeze(-1)
    ).squeeze(-1)
    ref_q_conj = torch.cat((-ref_q[..., :3], ref_q[..., 3:]), dim=-1)
    rel_q = _quaternion_multiply(ref_q_conj, tgt_q)
    rel_q = rel_q / torch.linalg.vector_norm(rel_q, dim=-1, keepdim=True).clamp_min(1e-12)
    rel_pose = torch.cat((rel_pos, rel_q), dim=-1)

    px, py, pz = rel_pos.unbind(-1)
    zero = torch.zeros_like(px)
    skew_p = torch.stack(
        (
            torch.stack((zero, -pz, py), dim=-1),
            torch.stack((pz, zero, -px), dim=-1),
            torch.stack((-py, px, zero), dim=-1),
        ),
        dim=-2,
    )
    ref_pos_jac = reference_jacobian[..., :3, :]
    ref_rot_jac = reference_jacobian[..., 3:, :]
    tgt_pos_jac = target_jacobian[..., :3, :]
    tgt_rot_jac = target_jacobian[..., 3:, :]

    rel_pos_jac = ref_rot_t @ (tgt_pos_jac - ref_pos_jac) + skew_p @ (ref_rot_t @ ref_rot_jac)
    rel_rot_jac = ref_rot_t @ (tgt_rot_jac - ref_rot_jac)
    rel_jacobian = torch.cat((rel_pos_jac, rel_rot_jac), dim=-2)
    return rel_pose, rel_jacobian


def _orientation_error(target_wxyz: Any, current_xyzw: Any) -> tuple[Any, Any]:
    import torch

    target_xyzw = torch.cat((target_wxyz[:, 1:], target_wxyz[:, :1]), dim=-1)
    target_xyzw = target_xyzw / torch.linalg.vector_norm(target_xyzw, dim=-1, keepdim=True)
    current_xyzw = current_xyzw / torch.linalg.vector_norm(current_xyzw, dim=-1, keepdim=True)
    conjugate = torch.cat((-current_xyzw[:, :3], current_xyzw[:, 3:]), dim=-1)
    error = _quaternion_multiply(target_xyzw, conjugate)
    error = torch.where(error[:, 3:4] < 0, -error, error)
    vector_norm = torch.linalg.vector_norm(error[:, :3], dim=-1)
    angle = 2.0 * torch.atan2(vector_norm, error[:, 3].clamp_min(1e-12))
    axis = error[:, :3] / vector_norm.clamp_min(1e-12).unsqueeze(-1)
    return axis * angle.unsqueeze(-1), angle


def _clamp_norm(values: Any, maximum: float) -> Any:
    import torch

    norm = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
    return values * torch.clamp(maximum / norm.clamp_min(1e-12), max=1.0)
