"""Smoke tests for the optional ROS 2 bridge example."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples" / "22_ros2_ik_bridge.py"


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
