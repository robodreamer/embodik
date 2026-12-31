"""Tests for the versioned tick logger."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from embodik import IK, load_robot
from embodik.tick_log import TICK_SCHEMA_VERSION, TickLogger


def test_tick_logger_writes_raw_and_filtered_side_by_side(tmp_path: Path) -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    from robot_descriptions.panda_description import URDF_PATH

    robot = load_robot(URDF_PATH)
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    ik = IK(robot, dt=0.01).frame("ee", "panda_hand").posture()
    pose = robot.get_frame_pose("panda_hand")
    target = np.eye(4, dtype=float)
    target[:3, :3] = np.asarray(pose.rotation, dtype=float)
    target[:3, 3] = np.asarray(pose.translation, dtype=float)
    result = ik.step(q, {"ee": target})

    path = tmp_path / "run.jsonl"
    with TickLogger(path, source="vla:test", episode_id="ep0") as log:
        record = log.record(
            0.01,
            {"ee": target},
            {"ee": target},
            q,
            result,
        )
        assert log.count == 1
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    loaded = json.loads(lines[0])
    assert loaded["schema_version"] == TICK_SCHEMA_VERSION
    assert loaded["source"] == "vla:test"
    assert loaded["episode_id"] == "ep0"
    assert loaded["targets_raw"]["ee"]
    assert loaded["targets_used"]["ee"]
    assert loaded["q_before"]
    assert loaded["q_after"]
    assert loaded["report"]["schema_version"] == 1
    assert record["accepted"] is bool(result.accepted)
