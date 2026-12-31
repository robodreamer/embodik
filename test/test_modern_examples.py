"""Compile, help, and smoke checks for the modern numbered examples."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
EXAMPLE_SCRIPTS = (
    EXAMPLES / "11_viser_gizmo_quickstart.py",
    EXAMPLES / "12_mujoco_teleop_loop.py",
    EXAMPLES / "13_gpu_batched_relative_frames.py",
    EXAMPLES / "14_collision_certified_bend.py",
    EXAMPLES / "15_action_space_adapter.py",
    EXAMPLES / "16_setpoint_chunk_stream.py",
    EXAMPLES / "17_s0_status_report.py",
    EXAMPLES / "18_tick_logger.py",
    EXAMPLES / "19_task_spec.py",
    EXAMPLES / "20_agent_tools.py",
    EXAMPLES / "21_retarget_clip_loader.py",
    EXAMPLES / "22_ros2_ik_bridge.py",
)


def _run_example(
    script: Path, *args: str, timeout: float = 120.0
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _cuda_available() -> bool:
    if not _module_available("torch"):
        return False
    import torch

    return bool(torch.cuda.is_available())


@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=lambda path: path.name)
def test_modern_examples_parse(script: Path) -> None:
    source = script.read_text(encoding="utf-8")
    ast.parse(source, filename=str(script))
    compile(source, str(script), "exec")


@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=lambda path: path.name)
def test_modern_examples_help(script: Path) -> None:
    result = _run_example(script, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
    assert script.name in result.stdout


def test_viser_gizmo_quickstart_headless() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / "11_viser_gizmo_quickstart.py", "--headless", "--steps", "8")
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ee error" in result.stdout


def test_viser_gizmo_quickstart_bimanual_headless() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(
        EXAMPLES / "11_viser_gizmo_quickstart.py",
        "--bimanual",
        "--headless",
        "--steps",
        "6",
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "left:" in result.stdout
    assert "right:" in result.stdout


def test_mujoco_teleop_optional_dependency_or_headless() -> None:
    script = EXAMPLES / "12_mujoco_teleop_loop.py"
    if not _module_available("mujoco"):
        result = _run_example(script, "--headless", "--steps", "4")
        combined = result.stdout + result.stderr
        assert result.returncode != 0
        assert "mujoco" in combined.lower()
        assert "optional" in combined.lower()
        return

    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(script, "--headless", "--steps", "8")
    assert result.returncode == 0, result.stderr + result.stdout
    assert "steps=8" in result.stdout


def test_gpu_batched_relative_frames_fail_closed_or_run() -> None:
    script = EXAMPLES / "13_gpu_batched_relative_frames.py"
    result = _run_example(script, "--worlds", "2", "--steps", "2", timeout=180.0)
    combined = result.stdout + result.stderr
    if not _cuda_available():
        assert result.returncode != 0
        assert "cuda" in combined.lower() or "gpu" in combined.lower()
        assert "cpu" in combined.lower()
        assert "fall back" in combined.lower() or "fallback" in combined.lower()
        return

    assert result.returncode == 0, combined
    assert "references=" in result.stdout
    assert "torso_link" in result.stdout


def test_retarget_clip_loader_headless() -> None:
    result = _run_example(EXAMPLES / "21_retarget_clip_loader.py")
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert '"frames": 4' in result.stdout
    assert "right_wrist_yaw_link" in result.stdout


def test_agent_tools_headless() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / "20_agent_tools.py")
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert '"hardware_commanded": false' in result.stdout
    assert '"reachable"' in result.stdout


def test_task_spec_headless() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / "19_task_spec.py", "--steps", "4")
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "steps=4" in result.stdout
    assert '"schema_version": 1' in result.stdout


def test_tick_logger_headless(tmp_path: Path) -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    out = tmp_path / "ticks.jsonl"
    result = _run_example(EXAMPLES / "18_tick_logger.py", "--steps", "4", "--out", str(out))
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert out.exists()
    assert "wrote 4 ticks" in result.stdout


def test_s0_status_report_headless() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / "17_s0_status_report.py", "--steps", "6")
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert '"schema_version": 1' in result.stdout
    assert '"certificate"' in result.stdout


def test_setpoint_chunk_stream_headless() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / "16_setpoint_chunk_stream.py", "--steps", "20")
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "steps=20" in result.stdout
    assert "expire_status=" in result.stdout


def test_action_space_adapter_headless() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / "15_action_space_adapter.py", "--steps", "8")
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "action space:" in result.stdout
    assert "step=8" in result.stdout


def test_collision_certified_bend_headless() -> None:
    result = _run_example(
        EXAMPLES / "14_collision_certified_bend.py", "--steps", "200", timeout=180.0
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "SCALE:" in result.stdout
    assert "CERTIFIED_BEND:" in result.stdout
    assert "accepted" in result.stdout.lower() or "rejected" in result.stdout.lower()


def test_collision_certified_bend_reject_budget() -> None:
    result = _run_example(
        EXAMPLES / "14_collision_certified_bend.py",
        "--steps",
        "120",
        "--reject-budget",
        timeout=180.0,
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "CERTIFIED_BEND:" in result.stdout
    assert "rejected" in result.stdout.lower() or "no search" in result.stdout.lower()


def test_interactive_optional_dependencies_report_clear_errors() -> None:
    """`--help` stays available; missing Viser is reported only on the interactive path."""

    help_result = _run_example(EXAMPLES / "11_viser_gizmo_quickstart.py", "--help")
    assert help_result.returncode == 0

    if _module_available("viser"):
        pytest.skip(
            "Viser is installed; interactive missing-dependency path is covered when absent"
        )

    result = _run_example(EXAMPLES / "11_viser_gizmo_quickstart.py")
    combined = result.stdout + result.stderr
    assert result.returncode != 0
    assert "viser" in combined.lower()
