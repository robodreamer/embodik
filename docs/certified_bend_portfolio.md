# Certified Bend: portfolio, recurrence detector and all-rejected alarm (experimental)

This page covers the port of the validated toy pieces into the real
[CERTIFIED_BEND](certified_bend.md) solver. **Everything here is opt-in.** With the new
flags at their defaults the solver behaves exactly as before. A golden-trace test pins
this: board scene sync and async, and the RB-Y1 regression scene.

What was ported:

| Piece | Where | Default | Affects control? |
|---|---|---|---|
| Radial + cone + v2a candidate portfolio (no hand-back filter) | C++, `set_certified_bend_candidate_set(PORTFOLIO)` | `DEFAULT` (radial only) | yes, when enabled |
| Recurrence detector (K = 2 re-binds of the same row within W = 0.5 s) | C++, `configure_certified_bend_recurrence(True)` | off | no (observation only) |
| All-rejected alarm | C++, `configure_certified_bend_all_rejected_alarm(True)` | off | **never** (log-only) |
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
```

New telemetry on `PositionIKResult`:

- `certified_bend_selected_family`: one of `direct`, `radial`, `cone` or `v2a`, set on the commit tick.
- `certified_bend_cone_used`: whether the cone gate fired for that search.
- `certified_bend_recurrence_count` and `certified_bend_recurrence_fired`.
- `certified_bend_all_rejected_alarm` and `certified_bend_alarm_tested`.

Solver accessors: `certified_bend_recurrence_fired()`, `certified_bend_recurrence_count()`,
`certified_bend_alarm_count()` and `interrupt_certified_bend()`.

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
- **GIL release.** The core solver and robot-model C++ bindings release the GIL around
  pure C++ compute, so a solver running on one Python thread does not block solvers on
  other Python threads. Independent solver instances (each with its own `RobotModel`) can
  run concurrently; calling the same solver instance from two threads at once is not
  supported.

## Evidence (toy experiments, not this solver)

These results come from the toy experiments that motivated the port. **They were not measured
with the EmbodiK solver or on RB-Y1.** The dual-arm results come from a **custom 17-DoF NumPy
model**.

- **Portfolio vs. the previous arms (confirm run).**
  - On the dual-arm pooled-100 set (17-DoF NumPy model), radial + cone + v2a (arm e) solved
    73 vs 69 for arm c (4 wins / 0 losses, p = 0.125). It went 5W/0L against arm d.
  - On the 2-D baffle-150 set: 55 vs 44 (12W/1L, p = 0.0034), and 55 vs 54 for the earlier
    portfolio.
- **Oracle check.** Cone plans dead-end on the dual-arm model. This is why v2a always follows
  the cone block and the gate only fires with more than one key.
- **Detector.** K = 2 / W = 0.5 s was frozen on the toy.

The real-solver tests check correctness: grammar and detector equivalence with the toy
reference, the log-only alarm, and default behaviour pinned by golden traces. They do
**not** reproduce these success rates.

## Future work (no code path)

- **Escalation on the detector flag.** A planner that takes over when the detector fires
  is not part of this port. The toy's task-space waypoint planner did not carry over to the
  real solver: on real-solver versions of the frozen ID-75 and baffle-175 scenes and on the
  Franka held-out scenes it never committed a path. A configuration-space (joint-space)
  planner is the candidate for future work.
- **Baffle escalation.** Deep traps that need long joint-space paths.
- **Early trigger.** Escalating before K = 2 recurrences, e.g. from the first re-bind plus
  progress features.
- **Validate the all-rejected alarm.** It is only logged today. Its precision and recall as
  an escalation trigger must be measured, on RB-Y1 and real scenes, before anything depends
  on it.

Tests: `test/test_certified_bend_portfolio.py` and
`test/test_certified_bend_portfolio_native.cpp`. Golden traces:
`test/data/certified_bend_portfolio_golden.json`, recorded with
`scripts/record_certified_bend_portfolio_golden.py` on the pre-port commit.
