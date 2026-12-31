"""Smoke tests for the tick-latency characterization harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "benchmark_tick_latency.py"


def test_benchmark_tick_latency_panda_smoke(tmp_path: Path) -> None:
    pytest.importorskip("robot_descriptions.panda_description")
    out = tmp_path / "panda_ticks.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--robot",
            "panda",
            "--rates",
            "50,100,200",
            "--ticks",
            "8",
            "--warmup",
            "2",
            "--out",
            str(out),
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["robot"] == "panda"
    assert payload["tick_ms"]["p50"] > 0.0
    assert "100" in payload["deadline_misses"]
    assert "hard 100 Hz" in payload["claim"]
    assert payload["allocation"]["traced_peak_bytes"] >= 0
