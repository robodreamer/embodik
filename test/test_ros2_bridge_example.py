"""Smoke tests for the optional ROS 2 bridge example."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples" / "22_ros2_ik_bridge.py"


def _load_bridge():
    spec = importlib.util.spec_from_file_location("ros2_ik_bridge_example", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_ros2_bridge_default_topic_is_preview() -> None:
    bridge = _load_bridge()
    config = bridge.resolve_joint_publish_config()
    assert config.topic == "embodik/joint_preview"
    assert config.publish_commands is False
    assert bridge.DEFAULT_PREVIEW_TOPIC == "embodik/joint_preview"

    args, _ros_args = bridge.parse_args([])
    cli_config = bridge.resolve_joint_publish_config(
        publish_commands=bool(args.publish_commands),
        command_topic=args.command_topic,
        preview_topic=args.preview_topic,
    )
    assert cli_config.topic == "embodik/joint_preview"
    assert cli_config.publish_commands is False


def test_ros2_bridge_command_topic_requires_opt_in() -> None:
    bridge = _load_bridge()
    flagged = bridge.resolve_joint_publish_config(publish_commands=True)
    assert flagged.topic == "embodik/joint_command"
    assert flagged.publish_commands is True

    named = bridge.resolve_joint_publish_config(command_topic="robot/joint_command")
    assert named.topic == "robot/joint_command"
    assert named.publish_commands is True


def test_ros2_bridge_dry_run() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run", "--steps", "4"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert '"hardware_commanded": false' in proc.stdout
    assert '"mode": "dry-run"' in proc.stdout
    assert '"joint_topic": "embodik/joint_preview"' in proc.stdout
    assert '"publish_commands": false' in proc.stdout


def test_ros2_bridge_missing_ros_reports_clear_error() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--steps", "1"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0:
        pytest.skip("ROS 2 is installed; live node path is environment-specific")
    combined = proc.stdout + proc.stderr
    assert "ROS 2" in combined or "rclpy" in combined
    assert "--dry-run" in combined
