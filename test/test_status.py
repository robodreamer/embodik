"""Tests for structured S0Status reports and edge-triggered events."""

from __future__ import annotations

import json

import numpy as np
import pytest

from embodik import IK, load_robot
from embodik.status import ReasonCode, S0EventQueue, build_s0_status


def _panda():
    pytest.importorskip("robot_descriptions.panda_description")
    from robot_descriptions.panda_description import URDF_PATH

    robot = load_robot(URDF_PATH)
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    ik = IK(robot, dt=0.01).frame("ee", "panda_hand").posture()
    return robot, q, ik


def test_step_result_report_is_json_serializable() -> None:
    robot, q, ik = _panda()
    target = np.eye(4, dtype=float)
    pose = robot.get_frame_pose("panda_hand")
    target[:3, :3] = np.asarray(pose.rotation, dtype=float)
    target[:3, 3] = np.asarray(pose.translation, dtype=float) + np.array([0.01, 0.0, 0.0])
    result = ik.step(q, {"ee": target})
    report = result.report()
    payload = report.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == 1
    assert decoded["status"] == getattr(result.status, "name", str(result.status))
    assert decoded["accepted"] is bool(result.accepted)
    assert "ee" in decoded["residuals"]
    assert "certificate" in decoded
    assert "not a motion or hardware certificate" in decoded["certificate"]
    assert decoded["reason"] in {
        ReasonCode.TRACKED,
        ReasonCode.CLIPPED,
        ReasonCode.INFEASIBLE,
        ReasonCode.STALLED,
        ReasonCode.NO_PROGRESS,
        ReasonCode.COLLISION,
    }


def test_active_constraint_is_not_collision_when_avoidance_is_disabled() -> None:
    robot, q, ik = _panda()
    result = ik.step(q, {"ee": robot.get_frame_pose("panda_hand")})
    report = result.report()
    assert ik.solver.get_collision_min_distance() < 0.0
    assert report.active_constraint != "collision"


def test_build_s0_status_maps_saturated_joint_indices() -> None:
    robot, q, ik = _panda()
    result = ik.step(q, {"ee": robot.get_frame_pose("panda_hand")})
    report = build_s0_status(result, solver=ik.solver, robot=robot, task_names=["ee", "posture"])
    for name in report.saturated_joints:
        assert name.startswith("panda_") or name.isdigit()


def test_event_queue_is_edge_triggered_and_never_drops() -> None:
    robot, q, ik = _panda()
    queue = S0EventQueue()
    first = ik.step(q, {"ee": robot.get_frame_pose("panda_hand")}).report()
    assert queue.observe(first, 0.00) is not None
    assert queue.observe(first, 0.01) is None
    unreachable = np.eye(4, dtype=float)
    unreachable[:3, 3] = np.array([2.0, 2.0, 2.0])
    second = ik.step(q, {"ee": unreachable}).report()
    event = queue.observe(second, 0.02)
    if second.reason != first.reason or second.chunk_status != first.chunk_status:
        assert event is not None
    drained = queue.drain()
    assert len(drained) >= 1
    assert queue.drain() == []
    assert len(queue) == 0
