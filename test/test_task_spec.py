"""Tests for machine-readable TaskSpec loading."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from embodik import IK, load_robot
from embodik.task_spec import TaskSpec, TaskSpecError, check_task_spec, load_task_spec

PANDA_SPEC = {
    "schema_version": 1,
    "dt": 0.01,
    "backend": "cpu",
    "tasks": [
        {"type": "frame", "name": "ee", "frame": "panda_hand", "priority": 0},
        {"type": "posture", "name": "posture", "weight": 0.1, "priority": 10},
    ],
}


def test_check_task_spec_normalizes_and_round_trips() -> None:
    parsed = TaskSpec.from_mapping(PANDA_SPEC)
    again = TaskSpec.from_mapping(json.loads(parsed.to_json()))
    assert again.to_dict()["tasks"][0]["frame"] == "panda_hand"
    assert again.dt == pytest.approx(0.01)


def test_check_task_spec_rejects_bad_version_and_missing_frame() -> None:
    with pytest.raises(TaskSpecError, match="schema_version"):
        check_task_spec({"schema_version": 99, "tasks": PANDA_SPEC["tasks"]})
    with pytest.raises(TaskSpecError, match="frame"):
        check_task_spec(
            {
                "schema_version": 1,
                "tasks": [{"type": "frame", "name": "ee"}],
            }
        )


def test_from_spec_matches_fluent_builder(tmp_path: Path) -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    from robot_descriptions.panda_description import URDF_PATH

    robot = load_robot(URDF_PATH)
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    spec_path = tmp_path / "task.json"
    spec_path.write_text(json.dumps(PANDA_SPEC), encoding="utf-8")
    loaded = load_task_spec(spec_path)
    ik_spec = IK.from_spec(robot, loaded)
    ik_fluent = IK(robot, dt=0.01).frame("ee", "panda_hand").posture()
    target = np.eye(4, dtype=float)
    pose = robot.get_frame_pose("panda_hand")
    target[:3, :3] = np.asarray(pose.rotation, dtype=float)
    target[:3, 3] = np.asarray(pose.translation, dtype=float)
    result_spec = ik_spec.step(q, {"ee": target})
    result_fluent = ik_fluent.step(q, {"ee": target})
    assert result_spec.accepted == result_fluent.accepted
    np.testing.assert_allclose(result_spec.q, result_fluent.q, atol=1e-9)
