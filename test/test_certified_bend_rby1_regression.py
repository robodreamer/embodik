"""RB-Y1 regression for the stall-handler margin bookkeeping (found while auditing CERTIFIED_BEND clearance dips)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

rby1_bench = pytest.importorskip("benchmark_certified_bend_rby1")

# narrow_shelf #2007 of the RB-Y1 benchmark: plain SCALE stalls between two boards and the
# stall handler relaxes the collision margin from 30 mm to 27 mm.
_SCENE = {
    "idx": 2007,
    "family": "narrow_shelf",
    "boxes": [
        {"name": "obstacle_floor", "center": [0.60048, 0.0, 0.72472], "size": [0.31740, 0.9, 0.02]},
        {"name": "obstacle_ceil", "center": [0.60048, 0.0, 1.10669], "size": [0.31740, 0.9, 0.02]},
    ],
    "pos": {
        "ee_left_tip": [0.53544, 0.16132, 0.91571],
        "ee_right_tip": [0.53544, -0.16132, 0.91571],
    },
}


def test_stall_handler_relaxed_flag_follows_the_live_margin():
    """Repeated position steps used to re-register the relaxed margin as the nominal one.

    That made the relaxation permanent and `stall_handler_is_relaxed()` read False while the
    margin sat at 27 mm.
    """
    scene = rby1_bench.make_solver(_SCENE)
    solver = scene["solver"]
    targets = rby1_bench.targets_of(_SCENE, rby1_bench.ready_pose(scene))
    goal = rby1_bench.task_targets(targets)
    options = rby1_bench.options_for("SCALE", solver)
    q = scene["q0"].copy()
    relaxed_ticks = 0
    for _ in range(300):
        q = np.asarray(solver.solve_position_step(q, goal, options).q_solution, dtype=float)
        live = solver.stall_handler_current_min_distance()
        flagged = solver.stall_handler_is_relaxed()
        assert flagged == (live < rby1_bench.MIN_DIST - 1e-8)
        relaxed_ticks += int(flagged)
    assert relaxed_ticks > 100  # the scene does relax, and the flag now says so
