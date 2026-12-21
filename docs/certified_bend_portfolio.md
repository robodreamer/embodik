# Certified Bend: portfolio, recurrence detector and escalation (experimental)

This page covers the port of the validated toy pieces into the real
[CERTIFIED_BEND](certified_bend.md) solver. **Everything here is opt-in.** With the new
flags at their defaults the solver behaves exactly as before. A golden-trace test pins
this: board scene sync and async, and the RB-Y1 regression scene.

What was ported:

| Piece | Where | Default | Affects control? |
|---|---|---|---|
| Radial + cone + v2a candidate portfolio (no hand-back filter) | C++, `set_certified_bend_candidate_set(PORTFOLIO)` | `DEFAULT` (radial only) | yes, when enabled |
| Recurrence detector (K = 2 re-binds of the same row within W = 0.5 s) | C++, `configure_certified_bend_recurrence(True)` | off | no (it is the escalation trigger) |
| All-rejected alarm | C++, `configure_certified_bend_all_rejected_alarm(True)` | off | **never** (log-only) |
| Waypoint-planner escalation on the detector flag | Python, `embodik.WaypointEscalation` | not used | yes, when used |
| System 0 autoDOB step-detect / re-tare | not ported (no DOB/force-control home in the repo) | n/a | n/a. See the [design note](system0_retare_design_note.md) |

## Flags

```python
import embodik as eik

solver.set_certified_bend_candidate_set(eik.CertifiedBendCandidateSet.PORTFOLIO)
solver.set_certified_bend_portfolio_near_distance(0.12)       # rows within min_distance + 0.12 m
solver.configure_certified_bend_recurrence(True, k=2, window=0.5, sample_every=5,
                                           engage_margin=0.02)
solver.configure_certified_bend_all_rejected_alarm(True, horizon=1.0, max_tested=8,
                                                   window=0.5, min_windows=2, tail=2.0)

esc = eik.WaypointEscalation(solver, planning_solver, "ee_task", "ee_frame",
                             eik.WaypointEscalationConfig(cpu_budget=2.5))
result = esc.step(q, goal_pose, options)        # instead of solver.solve_position_step
```

New telemetry on `PositionIKResult`:

- `certified_bend_selected_family`: one of `direct`, `radial`, `cone` or `v2a`, set on the commit tick.
- `certified_bend_cone_used`: whether the cone gate fired for that search.
- `certified_bend_recurrence_count` and `certified_bend_recurrence_fired`.
- `certified_bend_all_rejected_alarm` and `certified_bend_alarm_tested`.

Solver accessors: `certified_bend_recurrence_fired()`, `certified_bend_recurrence_count()`,
`certified_bend_alarm_count()` and `interrupt_certified_bend()`. `WaypointEscalation.telemetry`
records the escalation: trigger tick, plan CPU time, overrun, path found, re-certification
result, the edge that failed, execution ticks and outcome. The outcome is one of
`overrun`, `no_path`, `planner_error`, `reval_fail`, `reval_overrun`, `commit_drift`,
`goal`, `cert_abort`, `stall` or `horizon`.

## How each piece behaves

**Portfolio.** It keeps the existing radial candidates: the direct plan, plus 1- and 2-waypoint
detours along the away-from-goal direction and the six world axes. It then appends the toy's
peel/slide/punch grammar, using ALPHA = (0.08, 0.16) m, BETA = (0.18, 0.35) m, GAMMA = 0.20 m
and 4 slide directions:

- When more than one distinct near-active constraint key is present, the cone block runs
  first. Keys are collision pairs within `min_distance + near`, plus joint-limit rows within
  0.03. The peel direction is the min-norm point of the hull of the rows, mapped through
  the frame Jacobian. The slide directions are the feasible arc of the contact cone (24
  samples plus bisection), or ±e1/±e2. The v2a block follows.
- Otherwise only the v2a block runs: peel along the binding contact normal, slide along the
  tangent basis.

The usual certificate (lexicographic score, hysteresis, runtime monitor) selects among all
of them. There is no hand-back filter.

**Recurrence detector.** Each control tick advances a tick index; the row is sampled every
5 ticks. The sampled row is the closest active collision pair when it lies within
`min_distance + 0.02`, otherwise none. Each bend attempt registers the row bound just before
the attempt, looking back up to 50 ticks:

- A committed bend registers when it ends (goal, hand-back or abort).
- A search that certifies nothing registers at its decision tick.

A count is added when that row binds again at most W after the attempt ended. The flag fires
at K = 2. It only observes and never changes the step.

**All-rejected alarm (log-only).** Each certified rollout gets a hand-back tail: from the
candidate's end state, the nominal controller rolls on for max(H, tail) ticks. The tail is
rejected when the stall row is bound in at least 2 of the 0.5 s windows of the first
H = 1.0 s and the goal was not reached. At commit, the certified candidates are tested in
rank order, up to 8. The alarm is raised when every tested candidate is rejected. The tail
runs after the certified part and is excluded from the score and from pruning. The selected
plan and the trajectory are therefore bit-identical with the alarm on or off; a test asserts
this.

**Waypoint escalation.** It is the only consumer of the detector flag, with one escalation
per goal:

1. The planner runs from a snapshot of the configuration, on a separate planning solver,
   under a 2.5 s CPU budget (thread CPU time, configurable). It uses lazy A* over 120
   task-space subgoals, half within 0.45 m of the goal, with a 0.45 m edge radius plus a
   direct attempt. Edges are tracked straight segments: 2 cm substeps, residual < 3 mm,
   |dq| < 0.25, clearance ≥ min_distance + 5 mm.
2. The portfolio keeps acting while it plans.
3. The whole path is re-certified from the configuration at the moment the plan is ready.
   In the default `thread` mode this re-check runs on a background thread, off the control
   tick, from a snapshot of the configuration; the portfolio keeps acting meanwhile. When it
   finishes, the commit tick checks the joint drift `max |q_now - q_snap|`:
   - If drift is at most `commit_drift_tol` (default 1e-3), the path commits directly.
   - If drift exceeds `commit_drift_tol` but is at most `commit_bridge_max_drift` (default
     0.25), the commit tick runs a short bounded bridge re-check (`commit_bridge_budget`,
     default 10 ms) from `q_now` to the revalidated start using the same `SegmentTracker`
     clearance and IK rules. If the bridge passes, the bridged path commits; otherwise it
     aborts with `commit_drift`.
   - If drift exceeds `commit_bridge_max_drift`, or if planning/revalidation fails or
     overruns (`overrun`, `no_path`, `reval_fail`, `reval_overrun`), control returns to the
     portfolio.
   `inline` and `virtual` modes keep the deterministic synchronous re-check from the
   current configuration on the commit tick.
4. A validated path runs through the SCALE position step with the bend certificate against
   each subgoal (eps 0.35, D 3.5 s, B 1.2, H 5 s). A broken certificate, a stall or the
   horizon hands control back to the portfolio.

## Deviations from the toy, forced by the real solver

- **Radial family.** The repo's existing radial candidates (away direction + world axes)
  are kept so that `DEFAULT` stays unchanged. The toy's goal-frame radial directions are not
  used.
- **Contact rows** come from pinocchio collision pairs: one witness pair per collision pair,
  covering environment and self pairs that touch the bent frame's kinematic chain. The rows
  are n^T(J_a − J_b), normalized, with up to 10 pairs, plus single-DoF joint-limit rows. The
  v2a normal comes from the closest pair with exactly one side on the chain; if there is
  none, it is −u_goal.
- **Detector row** is the closest active collision pair of the whole robot. W and the cadence
  are in control ticks (`dt · max_steps`).
- **Alarm** runs as a tail inside each worker's rollout. In `nonblocking_commit` mode it can
  delay a commit by the tail's run time. That is a timing side effect, not a decision change.
- **Escalation planner.** There is no per-subgoal IK, because there is no FK database:
  feasibility comes only from lazily tracked edges. Subgoals are sampled in 3-D balls.
  Tracking uses a dead-beat position gain so its IK iterations converge. A substep that
  starts below the clearance floor may only keep or raise clearance. In `thread` mode the
  commit-time re-certification runs on a background thread, and the commit tick applies a
  drift guard with a short bounded bridge re-check when the robot moved within
  `commit_bridge_max_drift`. The core solver and robot-model C++ bindings release the GIL
  around pure C++ compute (requiring a separate `planning_solver` with its own
  `RobotModel`), so tight control loops do not starve the background thread. Only a single
  `FrameTask` is supported.

## Evidence (toy experiments, not this solver)

These results come from the toy experiments that motivated the port. **They were not measured
with the EmbodiK solver or on RB-Y1.** The dual-arm results come from a **custom 17-DoF NumPy
model**.

- **Portfolio vs. the previous arms (confirm run).**
  - On the dual-arm pooled-100 set (17-DoF NumPy model), radial + cone + v2a (arm e) solved
    73 vs 69 for arm c (4 wins / 0 losses, p = 0.125). It went 5W/0L against arm d.
  - On the 2-D baffle-150 set: 55 vs 44 (12W/1L, p = 0.0034), and 55 vs 54 for the earlier
    portfolio.
- **Async waypoint escalation (v2f).**
  - On baffle-175, A1 vs A0 was 0–0: the waypoint planner does not help baffles, hence the
    future work below.
  - On ID-75: A1 50 vs 39 (11–0), and A4w 54 (16–1, Holm p = 0.0008).
- **Planner bound.** 50 of 52 hard cases are solvable offline, but only 1 of 52 within 16 s
  with the full planner. This is why the escalation is budgeted and abortable.
- **Oracle check.** Cone plans dead-end on the dual-arm model. This is why v2a always follows
  the cone block and the gate only fires with more than one key.
- **Detector.** K = 2 / W = 0.5 s was frozen on the toy; it is the only live trigger.

The real-solver tests check correctness: grammar and detector equivalence with the toy
reference, log-only alarm, re-certification abort, end-to-end trap → flag → escalation →
abort. They do **not** reproduce these success rates.

## Future work (no code path)

- **Baffle escalation.** Deep traps that need long joint-space paths. The waypoint planner
  scored 0–0 on baffles.
- **Early trigger.** Escalating before K = 2 recurrences, e.g. from the first re-bind plus
  progress features.
- **Validate the all-rejected alarm.** It is only logged today. Its precision and recall as
  an escalation trigger must be measured, on RB-Y1 and real scenes, before anything depends
  on it.

Tests: `test/test_certified_bend_portfolio.py` and
`test/test_certified_bend_portfolio_native.cpp`. Golden traces:
`test/data/certified_bend_portfolio_golden.json`, recorded with
`scripts/record_certified_bend_portfolio_golden.py` on the pre-port commit.
