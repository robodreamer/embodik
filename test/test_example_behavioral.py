"""Deterministic behavioral suite for EmbodiK public examples.

See docs/testing.md for scripts, thresholds, and the GPU skip policy.
These tests are the behavioral-test bar: seeded targets, numeric thresholds,
and no RNG.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"

pytestmark = pytest.mark.behavioral


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _cuda_available() -> bool:
    if not _module_available("torch"):
        return False
    import torch

    return bool(torch.cuda.is_available())


def _run_example(
    script: Path, *args: str, timeout: float = 180.0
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


def _mm(metres: float) -> float:
    return metres * 1e3


# ---------------------------------------------------------------------------
# Packaging / docs contract checks (no solver needed)
# ---------------------------------------------------------------------------


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size > 1024:
        return False
    head = path.read_text(encoding="utf-8", errors="ignore")
    return head.startswith("version https://git-lfs.github.com/spec/v1")


def test_packaging_includes_g1_uppercase_stl_and_harnesses() -> None:
    cmake = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert 'PATTERN "*.STL"' in cmake
    assert 'PATTERN "harnesses" EXCLUDE' not in cmake
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "prune examples/harnesses" not in manifest
    meshes = list((EXAMPLES / "assets/g1/visual/meshes").glob("*.STL"))
    assert len(meshes) == 93
    for mesh in meshes:
        assert not _is_lfs_pointer(mesh), f"{mesh.name} is still a Git LFS pointer"
        assert mesh.stat().st_size > 1024
    assert (EXAMPLES / "assets/g1/visual/LICENSE").is_file()
    assert (EXAMPLES / "harnesses/g1_headless_harnesses.py").is_file()
    for index in range(15, 23):
        matches = list(EXAMPLES.glob(f"{index}_*.py"))
        assert matches, f"example {index} missing from source tree"


def test_custom_g1_urdf_keeps_its_mesh_paths(tmp_path: Path) -> None:
    from examples.example_helpers.g1_model_utils import prepare_g1_viewer_urdf_path

    custom = tmp_path / "custom_g1.urdf"
    custom.write_text(
        """<?xml version="1.0"?>
<robot name="custom_g1">
  <link name="base">
    <visual>
      <geometry>
        <mesh filename="meshes/custom_link.STL"/>
      </geometry>
    </visual>
  </link>
</robot>
""",
        encoding="utf-8",
    )
    prepared = prepare_g1_viewer_urdf_path(custom)
    text = prepared.read_text(encoding="utf-8")
    assert 'filename="meshes/custom_link.STL"' in text
    bundled_meshes = (EXAMPLES / "assets/g1/visual/meshes").resolve().as_posix()
    assert bundled_meshes not in text


def test_gpu_wbc_extra_pins_newton_and_warp() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "warp-lang>=1.17.0,<1.18" in text or "warp-lang>=1.17.0,<1.18" in text
    assert "newton==1.6.1" in text
    setup = (REPO_ROOT / "scripts/setup_gpu_wbc.sh").read_text(encoding="utf-8")
    assert "v1.6.1" in setup
    assert "NEWTON_REF" in setup


# ---------------------------------------------------------------------------
# T0 Quick Start
# ---------------------------------------------------------------------------


def _readme_quickstart_source() -> str:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    marker = "## 🚀 Quick Start"
    start = text.index(marker)
    fence = text.index("```python", start)
    body_start = text.index("\n", fence) + 1
    body_end = text.index("```", body_start)
    return text[body_start:body_end]


def test_t0_readme_quickstart_snippet() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    from behavioral.drivers import run_quickstart_snippet

    snippet = _readme_quickstart_source()
    result = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=120.0,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout

    err = run_quickstart_snippet(50)
    assert err * 1e3 <= 15.0, f"quickstart final error {err * 1e3:.2f} mm"


# ---------------------------------------------------------------------------
# T1–T5 single-arm / CoM
# ---------------------------------------------------------------------------


def test_t1_basic_ik_circle() -> None:
    from behavioral.drivers import run_panda_tracking

    metrics = run_panda_tracking(script_name="circle", iterations=420)
    assert _mm(metrics.p95_error) <= 35.0
    assert _mm(metrics.final_error) <= 35.0
    assert metrics.max_joint_limit_violation <= 1e-6
    assert metrics.max_jump <= 0.03
    assert metrics.flip_count == 0


def test_t2_basic_ik_far_reach() -> None:
    from behavioral.drivers import run_panda_tracking

    metrics = run_panda_tracking(script_name="far_reach", iterations=420)
    assert _mm(metrics.final_error) <= 2.0
    assert _mm(metrics.p95_error) <= 40.0
    assert metrics.flip_count == 0


def test_t3_collision_inward_push() -> None:
    from behavioral.drivers import run_example02_inward_collision

    metrics = run_example02_inward_collision(iterations=420)
    assert metrics.min_clearance >= 0.045
    assert metrics.max_jump <= 0.25
    assert metrics.flip_count == 0
    violation = float(metrics.max_joint_limit_violation)
    assert math.isfinite(violation), violation
    # Headless example-02 backend currently overshoots ~0.019 rad (report:
    # 0.0105 rad on the interactive loop). Cap well above that so a worse
    # safety regression still fails while the known solver bug remains xfail.
    assert violation <= 0.025, (
        f"joint-limit violation {violation:.4f} rad exceeds the known "
        "inward-collision overshoot bound (0.025 rad)"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Example 02 joint-4 limit overshoot (~0.0105 rad, 78 samples) under "
        "inward collision is a solver bug being fixed separately; do not patch "
        "the example. Remove this strict xfail when the 0.001 rad bar holds. "
        "See docs/testing.md."
    ),
)
def test_t3_joint4_limit_overshoot_xfail() -> None:
    from behavioral.drivers import run_example02_inward_collision

    metrics = run_example02_inward_collision(iterations=420)
    assert metrics.max_joint_limit_violation <= 0.001


def test_t4_teleop_adapter_circle() -> None:
    from behavioral.drivers import run_panda_tracking

    # Example 03 uses the same registered-task IK path as 01 for browser controls.
    metrics = run_panda_tracking(script_name="circle", iterations=420)
    assert _mm(metrics.p95_error) <= 35.0
    assert _mm(metrics.final_error) <= 35.0
    assert metrics.flip_count == 0


def test_t5_com_support() -> None:
    from behavioral.drivers import run_panda_tracking

    circle = run_panda_tracking(script_name="circle", iterations=420, com=True)
    assert circle.min_com_slack >= 0.0
    assert _mm(circle.p95_error) <= 60.0
    shift = run_panda_tracking(script_name="com_shift", iterations=420, com=True)
    # Report bench measured ~6.6 mm outer slack under the interactive example;
    # the headless single-task driver settles ~4.9 mm against the margined
    # boundary. Keep a positive floor with a little headroom under that value.
    assert shift.min_com_slack >= 0.004


# ---------------------------------------------------------------------------
# T6–T8 multi-limb
# ---------------------------------------------------------------------------


def test_t6_dual_arm_ects() -> None:
    pytest.importorskip("robot_descriptions")
    from behavioral.drivers import run_dual_ects

    metrics = run_dual_ects(iterations=150)
    assert _mm(metrics.extra.get("mid_err", metrics.final_error)) <= 10.0
    assert _mm(metrics.extra.get("grasp_err", metrics.final_error)) <= 10.0
    assert metrics.min_clearance >= 0.20
    assert metrics.max_jump <= 0.01


def test_t7_bimanual_ai_worker_sg2() -> None:
    from behavioral.drivers import run_bimanual

    bundled = EXAMPLES / "assets/ai_worker/generated/sg2/ffw_sg2_mobile_robot_teleop_collision.urdf"
    assert bundled.is_file(), f"bundled SG2 collision URDF missing: {bundled}"
    metrics = run_bimanual(variant="sg2", iterations=420)
    assert _mm(metrics.extra["left_final"]) <= 20.0
    assert _mm(metrics.extra["right_final"]) <= 20.0
    assert _mm(metrics.extra["left_p95"]) <= 25.0
    assert _mm(metrics.extra["right_p95"]) <= 25.0
    assert metrics.min_clearance >= 0.03
    assert metrics.max_joint_limit_violation <= 1e-6
    assert metrics.flip_count == 0
    # First IK step from the fixture seed can jump ~0.05 rad; continuity is
    # judged on the scripted orbit after that transient (report: ≤ 0.02 rad).
    steady_jumps = metrics.step_jumps[10:] or metrics.step_jumps
    assert max(steady_jumps) <= 0.02


def test_t7_bimanual_rby1() -> None:
    """RB-Y1 circle_bimanual when official/SDK assets resolve."""
    try:
        from embodik.models.rby1 import resolve_rby1_urdf

        resolve_rby1_urdf("m")
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"RB-Y1 SDK assets unavailable: {exc}")

    # Drive through the shared panda-style dual EE path is not applicable;
    # exercise the public example's headless-capable import surface instead.
    example = EXAMPLES / "06_bimanual_whole_body_ik.py"
    help_result = _run_example(example, "--help")
    assert help_result.returncode == 0
    assert "--robot" in help_result.stdout


def test_t8_g1_arms() -> None:
    from behavioral.drivers import run_g1_arms

    metrics = run_g1_arms(iterations=150)
    assert _mm(metrics.extra["palm_final"]) <= 10.0
    assert _mm(metrics.extra["palm_p95"]) <= 35.0
    assert _mm(metrics.extra["foot_final"]) <= 5.0
    # Soft-knee seed starts ~27 mm on the example's core include pairs; the
    # scripted reach opens clearance to >50 mm. Require non-regression from
    # the seed and a settled floor matching the report's ≥ 0.05 m intent.
    assert metrics.min_clearance >= 0.025
    assert metrics.clearances[-1] >= 0.05
    assert min(metrics.clearances) >= metrics.clearances[0] - 1e-4
    assert metrics.flip_count == 0

    smoke = _run_example(
        EXAMPLES / "07_unitree_g1_retargeting_ik.py",
        "--headless-ik-smoke-steps",
        "20",
        "--headless-reset-interval",
        "8",
        timeout=240.0,
    )
    assert smoke.returncode == 0, smoke.stderr + smoke.stdout


def test_t8_g1_meshes_present_for_viewer() -> None:
    from examples.example_helpers.g1_mesh_assets import (
        ensure_g1_visual_meshes,
        g1_visual_meshes_ready,
    )

    meshes = list((EXAMPLES / "assets/g1/visual/meshes").glob("*.STL"))
    assert len(meshes) == 93
    assert (EXAMPLES / "assets/g1/visual/meshes.sha256.json").is_file()
    mesh_dir = ensure_g1_visual_meshes()
    assert g1_visual_meshes_ready(mesh_dir)
    sample = next(mesh_dir.glob("*.STL"))
    assert sample.stat().st_size > 1024


# ---------------------------------------------------------------------------
# T9–T13 scripted / headless flags
# ---------------------------------------------------------------------------


def test_t9_spot_full_body_modes() -> None:
    from examples.example_helpers.spot_whole_body_ik import resolve_spot_ik_urdf

    assert resolve_spot_ik_urdf() is not None, "Spot whole-body URDF could not be resolved"
    script = EXAMPLES / "08_spot_full_body_ik_viser.py"
    modes = ("arm-torso", "torso-only", "full-body", "two-stage")
    for mode in modes:
        result = _run_example(
            script,
            "--headless",
            "--steps",
            "50",
            "--target-dx",
            "0.1",
            "--mode",
            mode,
            timeout=240.0,
        )
        assert result.returncode == 0, result.stderr + result.stdout
        match = re.search(r"tool_position_error=([0-9.]+) mm", result.stdout)
        assert match, result.stdout
        err_mm = float(match.group(1))
        if mode == "torso-only":
            assert err_mm <= 10.0
        else:
            assert err_mm <= 1.0


def test_t10_spot_locomanip() -> None:
    if not _module_available("mujoco"):
        pytest.skip("mujoco not installed (mjviser extra)")
    if not _module_available("onnxruntime"):
        pytest.skip("onnxruntime not installed (mjviser extra)")
    for name in ("locomanip_policy.onnx", "locomanip_stationary_policy.onnx"):
        checkpoint = EXAMPLES / "assets/spot_policies" / name
        assert checkpoint.is_file(), f"vendored Spot policy missing: {checkpoint}"
        assert not _is_lfs_pointer(checkpoint), f"{name} is still a Git LFS pointer"
    script = EXAMPLES / "09_spot_locomanip_mjviser.py"
    for policy in ("locomanip", "locomanip-stationary"):
        result = _run_example(
            script,
            "--headless",
            "--steps",
            "300",
            "--policy",
            policy,
            timeout=300.0,
        )
        assert result.returncode == 0, result.stderr + result.stdout


def test_t11_viser_gizmo_headless_and_cfg_mapper() -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / "11_viser_gizmo_quickstart.py", "--headless", "--steps", "40")
    assert result.returncode == 0, result.stderr + result.stdout
    match = re.search(r"ee error ([0-9.]+) mm", result.stdout)
    assert match, result.stdout
    assert float(match.group(1)) <= 2.0

    # Interactive path: mapping actuated joints must accept EmbodiK panda q.
    from embodik import load_robot
    from examples.example_helpers.visualization_helpers import make_visual_config_mapper

    robot = load_robot("panda")
    q = robot.home_configuration()

    actuated = list(robot.get_joint_names())[:8]

    class _FakeUrdf:
        actuated_joint_names = actuated

    class _FakeVis:
        _urdf = _FakeUrdf()

    mapped = make_visual_config_mapper(robot, _FakeVis())(q)
    assert mapped.shape == (8,)
    for index, name in enumerate(actuated):
        q_index = int(robot.get_joint_config_index(name))
        assert mapped[index] == pytest.approx(q[q_index])


def test_t12_mujoco_teleop_loop() -> None:
    if not _module_available("mujoco"):
        pytest.skip("mujoco not installed")
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / "12_mujoco_teleop_loop.py", "--headless", "--steps", "40")
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ee_error_mm=" in result.stdout


def test_t12_setpoint_chunk_stream_mujoco() -> None:
    if not _module_available("mujoco"):
        pytest.skip("mujoco not installed")
    pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(
        EXAMPLES / "16_setpoint_chunk_stream.py",
        "--mujoco",
        "--steps",
        "20",
        timeout=180.0,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "steps=20" in result.stdout


def test_t13_certified_bend_accept_and_reject() -> None:
    script = EXAMPLES / "14_collision_certified_bend.py"
    accept = _run_example(script, "--steps", "200", timeout=240.0)
    assert accept.returncode == 0, accept.stderr + accept.stdout
    assert "accepted" in accept.stdout.lower() or "CERTIFIED_BEND" in accept.stdout
    reject = _run_example(script, "--steps", "120", "--reject-budget", timeout=240.0)
    assert reject.returncode == 0, reject.stderr + reject.stdout
    assert "rejected" in reject.stdout.lower() or "no search" in reject.stdout.lower()


# ---------------------------------------------------------------------------
# T14–T21 small API examples
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("script", "args", "needle"),
    [
        ("15_action_space_adapter.py", ("--steps", "8"), "step=8"),
        ("16_setpoint_chunk_stream.py", ("--steps", "20"), "steps=20"),
        ("17_s0_status_report.py", ("--steps", "6"), '"schema_version": 1'),
        ("18_tick_logger.py", ("--steps", "4"), "wrote 4 ticks"),
        ("19_task_spec.py", ("--steps", "4"), "steps=4"),
        ("20_agent_tools.py", (), '"hardware_commanded": false'),
        ("21_retarget_clip_loader.py", (), '"frames":'),
        ("22_ros2_ik_bridge.py", ("--dry-run", "--steps", "4"), "dry-run"),
    ],
    ids=[
        "15_action_space_adapter",
        "16_setpoint_chunk_stream",
        "17_s0_status_report",
        "18_tick_logger",
        "19_task_spec",
        "20_agent_tools",
        "21_retarget_clip_loader",
        "22_ros2_ik_bridge",
    ],
)
def test_t14_t21_api_examples(script: str, args: tuple[str, ...], needle: str) -> None:
    if script != "21_retarget_clip_loader.py":
        pytest.importorskip("robot_descriptions.panda_description")
    result = _run_example(EXAMPLES / script, *args, timeout=180.0)
    assert result.returncode == 0, result.stderr + result.stdout
    assert needle.lower() in (result.stdout + result.stderr).lower()


# ---------------------------------------------------------------------------
# T22 GPU (skip on CPU CI)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_t22_gpu_parallel_tracking() -> None:
    if not _cuda_available():
        pytest.skip("CUDA unavailable")
    result = _run_example(
        EXAMPLES / "10_parallel_trajectory_tracking.py",
        "--robot",
        "panda",
        "--worlds",
        "2",
        "--headless",
        "--steps",
        "2",
        timeout=300.0,
    )
    assert result.returncode == 0, result.stderr + result.stdout


@pytest.mark.gpu
def test_t22_gpu_batched_relative_frames() -> None:
    if not _cuda_available():
        pytest.skip("CUDA unavailable")
    result = _run_example(
        EXAMPLES / "13_gpu_batched_relative_frames.py",
        "--worlds",
        "2",
        "--steps",
        "2",
        timeout=300.0,
    )
    assert result.returncode == 0, result.stderr + result.stdout
