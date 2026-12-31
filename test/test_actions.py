"""Tests for the additive action-space adapter."""

from __future__ import annotations

import numpy as np
import pytest

from embodik.actions import (
    ADAPTER_CONVENTIONS,
    ActionSpace,
    apply_pose_delta,
    decode_action,
    rot6d_to_matrix,
)
from embodik.utils import Rt, r2q


def _identity_pose() -> np.ndarray:
    return np.eye(4, dtype=float)


def test_declared_conventions_cover_units_frames_and_quaternion_order() -> None:
    assert ADAPTER_CONVENTIONS["position_unit"] == "metre"
    assert ADAPTER_CONVENTIONS["angle_unit"] == "radian"
    assert ADAPTER_CONVENTIONS["quaternion_order_default"] == "wxyz"
    assert ADAPTER_CONVENTIONS["delta_anchor"] == "caller_supplied_pose_at_prediction_time"
    space = ActionSpace(mode="delta_ee", frames={"ee": "panda_hand"})
    declared = space.to_dict()
    assert declared["mode"] == "delta"
    assert declared["frame"] == "ee"
    assert declared["quaternion_order"] == "wxyz"
    assert declared["conventions"]["rot6d"] == "first_two_columns_of_rotation_matrix"


def test_absolute_wxyz_pose_round_trip() -> None:
    space = ActionSpace(mode="absolute", rotation="quat", quaternion_order="wxyz", task="ee")
    action = np.array([0.4, -0.1, 0.5, 1.0, 0.0, 0.0, 0.0])
    targets = decode_action(space, action)
    np.testing.assert_allclose(targets["ee"][:3, 3], action[:3])
    np.testing.assert_allclose(targets["ee"][:3, :3], np.eye(3), atol=1e-12)


def test_absolute_xyzw_quaternion_order() -> None:
    space = ActionSpace(mode="absolute", rotation="quat", quaternion_order="xyzw")
    # ROS / xyzw identity quaternion is [0, 0, 0, 1].
    action = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0])
    targets = decode_action(space, action)
    np.testing.assert_allclose(targets["ee"][:3, :3], np.eye(3), atol=1e-12)


def test_delta_base_matches_seer_world_translation() -> None:
    current = _identity_pose()
    current[:3, 3] = np.array([1.0, 2.0, 3.0])
    space = ActionSpace(mode="delta_base", rotation="quat", scale=2.0)
    action = np.array([0.1, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0])
    targets = decode_action(space, action, current={"ee": current})
    np.testing.assert_allclose(targets["ee"][:3, 3], np.array([1.2, 1.6, 3.6]))
    np.testing.assert_allclose(targets["ee"][:3, :3], np.eye(3), atol=1e-12)


def test_delta_ee_rotates_translation_into_base() -> None:
    current = _identity_pose()
    # 90 deg about z: EE x maps to base y.
    current[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    current[:3, 3] = np.array([0.5, 0.0, 0.2])
    space = ActionSpace(mode="delta_ee", rotation="rotvec")
    action = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    targets = decode_action(space, action, current={"ee": current})
    np.testing.assert_allclose(targets["ee"][:3, 3], np.array([0.5, 0.1, 0.2]), atol=1e-12)


def test_delta_requires_prediction_time_pose() -> None:
    space = ActionSpace(mode="delta_ee", rotation="rotvec")
    with pytest.raises(ValueError, match="current poses"):
        decode_action(space, np.zeros(6))


def test_rot6d_identity_and_decode() -> None:
    np.testing.assert_allclose(rot6d_to_matrix([1, 0, 0, 0, 1, 0]), np.eye(3), atol=1e-12)
    space = ActionSpace(mode="absolute", rotation="rot6d")
    action = np.array([0.2, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    targets = decode_action(space, action)
    np.testing.assert_allclose(targets["ee"][:3, 3], np.array([0.2, 0.0, 0.4]))
    np.testing.assert_allclose(targets["ee"][:3, :3], np.eye(3), atol=1e-12)


def test_relative_mode_requires_reference_and_keeps_pose() -> None:
    with pytest.raises(ValueError, match="reference_frame"):
        ActionSpace(mode="relative")
    space = ActionSpace(mode="relative", reference_frame="torso_link", rotation="matrix")
    pose = _identity_pose()
    pose[:3, 3] = np.array([0.0, 0.2, 0.1])
    targets = decode_action(space, pose)
    np.testing.assert_allclose(targets["ee"], pose)


def test_gripper_conventions() -> None:
    open_space = ActionSpace(mode="absolute", rotation="none", gripper="open_positive")
    decoded = decode_action(open_space, np.array([0.1, 0.2, 0.3, 0.25]), include_gripper=True)
    assert decoded.gripper == pytest.approx(0.25)
    closed_space = ActionSpace(mode="absolute", rotation="none", gripper="closed_positive")
    decoded_closed = decode_action(
        closed_space, np.array([0.1, 0.2, 0.3, 0.25]), include_gripper=True
    )
    assert decoded_closed.gripper == pytest.approx(0.75)


def test_apply_pose_delta_accepts_rt_and_wxyz() -> None:
    base = Rt(R=np.eye(3), t=np.array([1.0, 2.0, 3.0]))
    matrix = apply_pose_delta(
        base,
        np.array([0.1, -0.2, 0.3]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        frame="base",
        scale=2.0,
        rotation="quat",
        quaternion_order="wxyz",
    )
    np.testing.assert_allclose(matrix[:3, 3], np.array([1.2, 1.6, 3.6]))
    quat = r2q(matrix[:3, :3], order="wxyz")
    np.testing.assert_allclose(np.abs(quat[0]), 1.0, atol=1e-12)
