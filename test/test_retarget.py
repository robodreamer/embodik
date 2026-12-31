"""Tests for the recorded-clip retarget loader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from embodik.retarget import load_clip


def test_load_clip_maps_g1_body_names(tmp_path: Path) -> None:
    pose = np.eye(4, dtype=float)
    pose[0, 3] = 0.25
    path = tmp_path / "clip.json"
    path.write_text(
        json.dumps({"frames": [{"right_hand": pose.tolist(), "time": 0.0}]}),
        encoding="utf-8",
    )
    frames = load_clip(path, mapping="g1_body_map")
    assert "right_wrist_yaw_link" in frames[0]
    np.testing.assert_allclose(np.asarray(frames[0]["right_wrist_yaw_link"])[0, 3], 0.25)


def test_load_clip_npz(tmp_path: Path) -> None:
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[1, 1, 3] = 0.1
    path = tmp_path / "clip.npz"
    np.savez(path, right_hand=poses)
    frames = load_clip(path, mapping="identity")
    assert len(frames) == 2
    np.testing.assert_allclose(np.asarray(frames[1]["right_hand"])[1, 3], 0.1)
