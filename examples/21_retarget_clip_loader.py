#!/usr/bin/env python3
"""Load a recorded G1 keypoint clip and print mapped frame targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from embodik.retarget import load_clip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=None, help="Optional .json or .npz clip.")
    parser.add_argument("--mapping", default="g1_body_map")
    return parser.parse_args()


def _synthetic_clip(path: Path) -> Path:
    frames = []
    for index in range(4):
        pose = np.eye(4, dtype=float)
        pose[0, 3] = 0.3 + 0.01 * index
        pose[2, 3] = 0.2
        frames.append({"right_hand": pose, "left_hand": pose, "time": 0.05 * index})
    serializable = []
    for frame in frames:
        item = {}
        for key, value in frame.items():
            item[key] = value.tolist() if hasattr(value, "tolist") else value
        serializable.append(item)
    path.write_text(json.dumps({"frames": serializable}), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    clip_path = args.clip
    tmp = None
    if clip_path is None:
        tmp = Path("/tmp/embodik_g1_clip.json")
        clip_path = _synthetic_clip(tmp)
    targets = load_clip(clip_path, mapping=args.mapping)
    print(json.dumps({"frames": len(targets), "first": targets[0]}, indent=2))


if __name__ == "__main__":
    main()
