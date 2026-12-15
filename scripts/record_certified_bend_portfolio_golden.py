"""Record the default-behaviour golden traces for test_certified_bend_portfolio_defaults.py.

Run on the commit BEFORE the portfolio/detector/alarm port (feat/certified-bend head,
d575e68) so that the test proves the new flags, left at their defaults, reproduce the
existing CERTIFIED_BEND behaviour:

    pixi run python scripts/record_certified_bend_portfolio_golden.py test/data/certified_bend_portfolio_golden.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "test"))

import embodik as eik  # noqa: E402

SNAP_EVERY = 25


def _trace(step, q0, ticks):
    q = np.asarray(q0, dtype=float).copy()
    snaps, commits, aborts, selected = [], [], [], []
    for k in range(ticks):
        r = step(q)
        q = np.asarray(r.q_solution, dtype=float).copy()
        if k % SNAP_EVERY == 0 or k == ticks - 1:
            snaps.append([k, q.tolist()])
        if r.certified_bend_certificate_ok:
            commits.append(k)
            selected.append(int(r.certified_bend_selected_plan))
        if r.certified_bend_aborted:
            aborts.append(k)
    return dict(snaps=snaps, commits=commits, aborts=aborts, selected=selected)


def board_cases(tmp):
    import test_certified_bend as tcb

    out = {}
    for name, workers, delay in (("board_sync", 0, 0), ("board_async10", 1, 10)):
        robot, solver, _ = tcb._make_solver(tmp)
        if workers:
            ws = [tcb._make_solver(tmp)[1] for _ in range(workers)]
            solver.set_certified_bend_workers(ws)
            solver.configure_certified_bend(1.0, delay, False, False, 0, True)
        opts = tcb._options(eik.TaskSolveMode.CERTIFIED_BEND)
        pose = tcb._goal_pose()
        out[name] = _trace(
            lambda q: solver.solve_position_step(q, pose, "tool", opts), tcb._START_Q, 300
        )
    return out


def rby1_case():
    import benchmark_certified_bend_rby1 as rb
    import test_certified_bend_rby1_regression as reg

    scene = reg._SCENE
    S = rb.make_solver(scene)
    solver = S["solver"]
    goal = rb.task_targets(rb.targets_of(scene, rb.ready_pose(S)))
    opts = rb.options_for("CERTIFIED_BEND", solver)
    return {"rby1_2007_cb": _trace(lambda q: solver.solve_position_step(q, goal, opts), S["q0"], 400)}


def main(path):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        data = board_cases(Path(tmp))
    try:
        data.update(rby1_case())
    except ImportError as exc:  # pragma: no cover
        print("RB-Y1 case skipped:", exc)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1))
    for k, v in data.items():
        print(k, "commits", v["commits"][:10], "aborts", len(v["aborts"]))


if __name__ == "__main__":
    main(sys.argv[1])
