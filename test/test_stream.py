"""Tests for SetpointChunk and TargetStream."""

from __future__ import annotations

import numpy as np
import pytest

from embodik.actions import ActionSpace
from embodik.stream import SetpointChunk, TargetStream, interpolate_pose


def _pose(x: float, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    matrix = np.eye(4, dtype=float)
    matrix[:3, 3] = np.array([x, y, z], dtype=float)
    return matrix


def test_setpoint_chunk_requires_frame_seq_and_deadline() -> None:
    chunk = SetpointChunk.from_samples(
        {"ee": np.stack([_pose(0.0), _pose(0.1)])},
        seq=3,
        t_start=1.0,
        dt_chunk=0.02,
        frame="base",
        t_valid=1.1,
    )
    assert chunk.seq == 3
    assert chunk.frame == "base"
    assert chunk.t_valid == pytest.approx(1.1)
    np.testing.assert_allclose(chunk.timestamps, np.array([1.0, 1.02]))
    with pytest.raises(ValueError, match="frame"):
        SetpointChunk(
            seq=0,
            timestamps=np.array([0.0]),
            poses={"ee": _pose(0.0)},
            frame="",
            t_valid=0.1,
        )


def test_interpolate_pose_midpoint_and_no_extrapolation_knots() -> None:
    mid = interpolate_pose(_pose(0.0), _pose(1.0), 0.5)
    np.testing.assert_allclose(mid[:3, 3], np.array([0.5, 0.0, 0.0]))
    stream = TargetStream(["ee"], interp="se3", stale_after=0.05)
    stream.push_chunk(
        {"ee": np.stack([_pose(0.0), _pose(1.0)]), "frame": "base", "seq": 1},
        t_start=0.0,
        dt_chunk=0.1,
    )
    sample = stream.sample(0.05)["ee"]
    np.testing.assert_allclose(sample[:3, 3], np.array([0.5, 0.0, 0.0]))
    # Past the last knot the stream holds; it does not continue the slope.
    held = stream.sample(0.12)["ee"]
    np.testing.assert_allclose(held[:3, 3], np.array([1.0, 0.0, 0.0]))
    expired = stream.sample(0.20)["ee"]
    np.testing.assert_allclose(expired[:3, 3], np.array([1.0, 0.0, 0.0]))
    assert stream.last_status in {"holding", "safe_hold"}


def test_expiry_holds_then_decays_to_safe_hold() -> None:
    safe = _pose(0.0)
    stream = TargetStream(
        ["ee"],
        stale_after=0.0,
        hold_s=0.05,
        decay_s=0.05,
        safe_hold={"ee": safe},
    )
    stream.push_chunk(
        SetpointChunk.from_samples(
            {"ee": np.stack([_pose(1.0), _pose(1.0)])},
            seq=1,
            t_start=0.0,
            dt_chunk=0.02,
            frame="base",
            t_valid=0.02,
        )
    )
    held = stream.sample(0.03)["ee"]
    np.testing.assert_allclose(held[:3, 3], np.array([1.0, 0.0, 0.0]))
    decayed = stream.sample(0.10)["ee"]
    assert 0.0 < float(decayed[0, 3]) < 1.0
    done = stream.sample(0.20)["ee"]
    np.testing.assert_allclose(done[:3, 3], np.array([0.0, 0.0, 0.0]), atol=1e-9)
    assert stream.last_status == "safe_hold"


def test_protected_prefix_tail_replace_keeps_committed_steps() -> None:
    stream = TargetStream(["ee"], control_dt=0.01, stale_after=1.0)
    first = SetpointChunk.from_samples(
        {"ee": np.stack([_pose(0.0), _pose(0.1), _pose(0.2), _pose(0.3)])},
        seq=1,
        t_start=0.0,
        dt_chunk=0.01,
        frame="base",
        t_valid=1.0,
    )
    stream.push_chunk(first, now=0.0)
    second = SetpointChunk.from_samples(
        {"ee": np.stack([_pose(9.0), _pose(9.1), _pose(9.2), _pose(9.3)])},
        seq=2,
        t_start=0.0,
        dt_chunk=0.01,
        frame="base",
        t_valid=1.0,
        protected_prefix=2,
    )
    stream.push_chunk(second, now=0.0)
    # Times 0.00 and 0.01 stay on the first chunk; later knots come from the tail.
    np.testing.assert_allclose(stream.sample(0.00)["ee"][:3, 3], np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(stream.sample(0.01)["ee"][:3, 3], np.array([0.1, 0.0, 0.0]))
    np.testing.assert_allclose(stream.sample(0.02)["ee"][:3, 3], np.array([9.2, 0.0, 0.0]))


def test_slew_filter_limits_translation_speed() -> None:
    stream = TargetStream(
        ["ee"],
        filter="slew",
        max_speed=0.5,
        control_dt=0.01,
        stale_after=1.0,
    )
    stream.push_chunk(
        SetpointChunk.from_samples(
            {"ee": np.stack([_pose(0.0), _pose(1.0)])},
            seq=1,
            t_start=0.0,
            dt_chunk=1.0,
            frame="base",
            t_valid=2.0,
        )
    )
    stream.sample(0.0)
    moved = stream.sample(0.01)["ee"]
    assert float(moved[0, 3]) == pytest.approx(0.005, abs=1e-9)


def test_delta_chunk_anchors_to_prediction_time_pose() -> None:
    space = ActionSpace(mode="delta_ee", rotation="rotvec", task="ee")
    anchor = _pose(0.4, 0.1, 0.2)
    actions = np.array(
        [
            [0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    chunk = SetpointChunk.from_samples(
        {"ee": actions},
        seq=1,
        t_start=0.0,
        dt_chunk=0.02,
        frame="ee",
        action_space=space,
        anchor_poses={"ee": anchor},
    )
    np.testing.assert_allclose(chunk.poses["ee"][0, :3, 3], np.array([0.41, 0.1, 0.2]))
    np.testing.assert_allclose(chunk.poses["ee"][1, :3, 3], np.array([0.42, 0.1, 0.2]))


def test_older_seq_is_rejected() -> None:
    stream = TargetStream(["ee"])
    stream.push_chunk(
        SetpointChunk.from_samples(
            {"ee": _pose(0.0)},
            seq=4,
            t_start=0.0,
            dt_chunk=0.02,
            frame="base",
        )
    )
    with pytest.raises(ValueError, match="older"):
        stream.push_chunk(
            SetpointChunk.from_samples(
                {"ee": _pose(1.0)},
                seq=3,
                t_start=0.0,
                dt_chunk=0.02,
                frame="base",
            )
        )
