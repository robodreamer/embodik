"""Tests for dry-run agent tools."""

from __future__ import annotations

import numpy as np
import pytest

from embodik import load_robot
from embodik.tools import check_feasibility, describe_robot, dispatch_tool, retarget_clip

PANDA_SPEC = {
    "schema_version": 1,
    "dt": 0.01,
    "backend": "cpu",
    "tasks": [
        {"type": "frame", "name": "ee", "frame": "panda_hand"},
        {"type": "posture", "weight": 0.1, "priority": 10},
    ],
}


def _panda_payload(max_steps: int = 40) -> dict:
    pytest.importorskip("robot_descriptions.panda_description")
    from robot_descriptions.panda_description import URDF_PATH

    robot = load_robot(URDF_PATH)
    q = np.asarray(robot.home_configuration(), dtype=float)
    robot.update_configuration(q)
    pose = robot.get_frame_pose("panda_hand")
    target = np.eye(4, dtype=float)
    target[:3, :3] = np.asarray(pose.rotation, dtype=float)
    target[:3, 3] = np.asarray(pose.translation, dtype=float)
    return {
        "robot": URDF_PATH,
        "spec": PANDA_SPEC,
        "q": q.tolist(),
        "targets": {"ee": target.tolist()},
        "max_steps": max_steps,
    }


def test_import_embodik_exposes_tools_submodule() -> None:
    import embodik

    assert embodik.tools is not None
    assert hasattr(embodik.tools, "check_feasibility")


def test_describe_robot_lists_panda_joints() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    from robot_descriptions.panda_description import URDF_PATH

    info = describe_robot({"robot": URDF_PATH})
    assert info["nq"] >= 7
    assert "panda_joint1" in info["joint_names"]
    assert info["hardware_commanded"] is False


def test_check_feasibility_is_dry_run_and_reachable_for_hold() -> None:
    result = check_feasibility(_panda_payload())
    assert result["dry_run"] is True
    assert result["hardware_commanded"] is False
    assert result["reachable"] is True
    assert result["final_report"]["schema_version"] == 1
    assert "q" not in result


def test_retarget_clip_accepts_frame_maps() -> None:
    pose = np.eye(4).tolist()
    out = retarget_clip({"clip": [{"ee": pose}], "mapping": "identity"})
    assert out["hardware_commanded"] is False
    assert len(out["frames"]) == 1


def test_dispatch_unknown_tool() -> None:
    with pytest.raises(KeyError, match="unknown tool"):
        dispatch_tool("drive_hardware", {})
