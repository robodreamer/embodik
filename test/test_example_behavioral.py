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


# Temporary regression ceiling for the known example-02 joint-4 overshoot on
# the headless backend (~0.0186 rad). Remove once the solver hard-limit fix
# lands and the strict 0.001 rad xfail below starts XPASS-ing.
_T3_KNOWN_HEADLESS_JOINT4_VIOLATION_RAD = 0.0186


def test_t3_collision_inward_push() -> None:
    from behavioral.drivers import run_example02_inward_collision

    metrics = run_example02_inward_collision(iterations=420)
    assert metrics.min_clearance >= 0.045
    assert metrics.max_jump <= 0.25
    assert metrics.flip_count == 0
    violation = float(metrics.max_joint_limit_violation)
    assert math.isfinite(violation), violation
    # Temporary regression guard only — not a pass bar for hard limits.
    # The strict 0.001 rad xfail below remains T3's only joint-limit check.
    assert violation <= _T3_KNOWN_HEADLESS_JOINT4_VIOLATION_RAD + 1e-4, (
        f"joint-limit violation {violation:.5f} rad grew past the known "
        f"headless overshoot {_T3_KNOWN_HEADLESS_JOINT4_VIOLATION_RAD:.4f} rad"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Example 02 joint-4 limit overshoot (~0.0186 rad headless / ~0.0105 rad "
        "interactive) under inward collision is a solver bug being fixed "
        "separately; do not patch the example. Remove this strict xfail when "
        "the 0.001 rad bar holds. See docs/testing.md."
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
    assert metrics.max_joint_limit_violation <= 1e-6
    assert metrics.max_jump <= 0.03
    assert metrics.flip_count == 0


def test_t5_com_support() -> None:
    from behavioral.drivers import run_panda_tracking

    circle = run_panda_tracking(script_name="circle", iterations=420, com=True)
    assert circle.min_com_slack >= 0.0
    assert _mm(circle.p95_error) <= 60.0
    shift = run_panda_tracking(script_name="com_shift", iterations=420, com=True)
    assert shift.min_com_slack >= 0.0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Spec requires com_shift CoM slack ≥ 0.005 m. The headless single-task "
        "driver currently measures ~0.0049 m (interactive report: 0.0066 m). "
        "Remove this xfail when the headless drive meets 0.005 m. See docs/testing.md."
    ),
)
def test_t5_com_shift_slack_spec_xfail() -> None:
    from behavioral.drivers import run_panda_tracking

    shift = run_panda_tracking(script_name="com_shift", iterations=420, com=True)
    assert shift.min_com_slack >= 0.005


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
    assert _mm(metrics.extra["left_p95"]) <= 25.0
    assert _mm(metrics.extra["right_p95"]) <= 25.0
    assert metrics.min_clearance >= 0.03
    assert metrics.max_joint_limit_violation <= 1e-6
    assert metrics.flip_count == 0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Spec requires per-tip final ≤ 20 mm with no hold steps. The headless "
        "SG2 driver lands ~20.9 mm mid-orbit at iteration 420 (interactive "
        "report: 11.6 mm). Remove when the no-hold drive meets 20 mm. See "
        "docs/testing.md."
    ),
)
def test_t7_sg2_final_error_spec_xfail() -> None:
    from behavioral.drivers import run_bimanual

    metrics = run_bimanual(variant="sg2", iterations=420)
    assert _mm(metrics.extra["left_final"]) <= 20.0
    assert _mm(metrics.extra["right_final"]) <= 20.0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Spec requires max jump ≤ 0.02 rad including the seed→first-solve step. "
        "The headless SG2 fixture currently jumps ~0.048 rad on step 0 "
        "(interactive report: 0.0087 rad). Remove when max_jump ≤ 0.02. See "
        "docs/testing.md."
    ),
)
def test_t7_sg2_max_jump_spec_xfail() -> None:
    from behavioral.drivers import run_bimanual

    metrics = run_bimanual(variant="sg2", iterations=420)
    assert metrics.max_jump <= 0.02


def test_t7_bimanual_rby1() -> None:
    """RB-Y1 circle_bimanual when official/SDK assets resolve."""
    try:
        from embodik.models.rby1 import resolve_rby1_urdf

        resolve_rby1_urdf("m")
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"RB-Y1 SDK assets unavailable: {exc}")

    from behavioral.drivers import run_bimanual_rby1

    metrics = run_bimanual_rby1(iterations=420)
    assert _mm(metrics.extra["left_final"]) <= 20.0
    assert _mm(metrics.extra["right_final"]) <= 20.0
    assert _mm(metrics.extra["left_p95"]) <= 25.0
    assert _mm(metrics.extra["right_p95"]) <= 25.0
    assert metrics.min_clearance >= 0.03
    assert metrics.max_joint_limit_violation <= 1e-6
    assert metrics.max_jump <= 0.02
    assert metrics.flip_count == 0


def test_t8_g1_arms() -> None:
    from behavioral.drivers import run_g1_arms

    metrics = run_g1_arms(iterations=150)
    assert _mm(metrics.extra["palm_p95"]) <= 35.0
    assert _mm(metrics.extra["foot_final"]) <= 5.0
    assert metrics.clearances[-1] >= 0.05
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


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Spec requires palm final ≤ 10 mm with no hold steps. The headless G1 "
        "driver lands ~12.7 mm at the last scripted sample (interactive "
        "report: 5.3 mm). Remove when the no-hold drive meets 10 mm. See "
        "docs/testing.md."
    ),
)
def test_t8_palm_final_spec_xfail() -> None:
    from behavioral.drivers import run_g1_arms

    metrics = run_g1_arms(iterations=150)
    assert _mm(metrics.extra["palm_final"]) <= 10.0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Spec requires minimum clearance ≥ 0.05 m throughout. The soft-knee "
        "seed starts ~0.028 m on the example's core include pairs (interactive "
        "report: ≥ 0.0775 m). Remove when min clearance ≥ 0.05 m. See "
        "docs/testing.md."
    ),
)
def test_t8_min_clearance_spec_xfail() -> None:
    from behavioral.drivers import run_g1_arms

    metrics = run_g1_arms(iterations=150)
    assert metrics.min_clearance >= 0.05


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
    sample_mesh = EXAMPLES / "assets/spot_mjcf/assets/arm_link_el0.obj"
    assert sample_mesh.is_file(), f"Spot MJCF mesh missing: {sample_mesh}"
    assert not _is_lfs_pointer(sample_mesh), "Spot MJCF meshes are still Git LFS pointers"

    from behavioral.drivers import run_spot_locomanip_headless

    for policy in ("locomanip", "locomanip-stationary"):
        metrics = run_spot_locomanip_headless(policy=policy, steps=300)
        assert metrics.extra["min_base_z"] >= 0.45
        assert metrics.extra["max_tilt_deg"] <= 15.0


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
    accept_match = re.search(r"CERTIFIED_BEND:\s+accepted.*?final_error_m=([0-9.]+)", accept.stdout)
    assert accept_match, accept.stdout
    assert float(accept_match.group(1)) <= 0.001

    reject = _run_example(script, "--steps", "120", "--reject-budget", timeout=240.0)
    assert reject.returncode == 0, reject.stderr + reject.stdout
    assert "rejected" in reject.stdout.lower() or "no search" in reject.stdout.lower()
    scale_match = re.search(r"SCALE:.*?final_error_m=([0-9.]+)", reject.stdout)
    bend_match = re.search(r"CERTIFIED_BEND:.*?final_error_m=([0-9.]+)", reject.stdout)
    assert scale_match and bend_match, reject.stdout
    assert abs(float(bend_match.group(1)) - float(scale_match.group(1))) <= 0.001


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
