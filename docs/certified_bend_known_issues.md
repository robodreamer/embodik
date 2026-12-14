# Certified Bend: validation and known limitations

`TaskSolveMode.CERTIFIED_BEND` is **experimental and opt-in**: the library default
stays `SCALE`, and nothing enables bending implicitly. This page summarises what the
mode has been validated on, what it does not do, and what is planned. Claims are
limited to what the cited runs show; latency numbers are measured on a shared
8-core development machine, not guaranteed.

In short: on Franka shelf and wall corner scenes the mode clearly beats `SCALE` and
the `MIN_ERROR` fallback with no constraint violations. On the RB-Y1 whole-body
benchmark it helps only together with the `MIN_ERROR` fallback, does not solve
dual-arm stalls, and the robot's base step already misses a 10 ms tick budget.

## Validation summary

### Protocol

Benchmarks live in `scripts/` (`benchmark_certified_bend_rt.py` for the real-time
runs below, `benchmark_certified_bend_suite.py` for unpaced pool runs, scene
generators in `certified_bend_scenes.py` and `benchmark_certified_bend_rby1.py`).
The real-time runs execute every method serially in one process, paced at 100 Hz,
with the threaded configuration from the [user guide](certified_bend.md#real-time-configuration-and-the-fallback-preset)
(7 worker solvers, 30-tick commit delay, non-blocking commit). Parameters were
frozen in `scripts/certified_bend_frozen_v2.json` before the fresh scenes were
generated. Latency is the wall time of `solve_position_step`. A *violation* is a
second solver's `evaluate_min_collision_distance` below `margin - 1 mm` (margin
30 mm); ticks in which the stall handler has relaxed the margin are counted
separately. "Fallback" means `primary_allow_min_error_fallback = True`.

### Franka, fresh scenes (61 scenes, 6 s episodes)

Scenes from unseen generator seeds (box_goal 29, yawed_wall 19, slot 7, wall_gap 5,
low_shelf 1). "Fresh" means unseen seeds of the same generator, not a new
distribution; low_shelf has a single scene, so no per-family claims are made.

| Method | Success | Latency ms p50 / p99 / max | Ticks > 10 ms (of 36 600) | Violation ticks | Bends / aborts |
|---|---|---|---|---|---|
| `SCALE` | 43/61 (70%) | 0.36 / 1.88 / 29.4 | 1 | 0 | 0 / 0 |
| `SCALE` + fallback | 48/61 (79%) | 0.35 / 2.91 / 57.3 | 3 | 0 | 0 / 0 |
| `CERTIFIED_BEND` | **58/61 (95%)** | 0.33 / 1.58 / 5.5 | 0 | 0 | 20 / 0 |
| `CERTIFIED_BEND` + fallback | **58/61 (95%)** | 0.34 / 2.36 / 26.2 | 2 | 0 | 16 / 0 |
| `CERTIFIED_BEND` + fallback, `bend_epsilon` 0.05 | 56/61 (92%) | 0.34 / 2.14 / 7.2 | 0 | 0 | 16 / 1 |

Paired by scene, `CERTIFIED_BEND` beats `SCALE` on 15 scenes and loses on none, and
beats `SCALE` + fallback on 10 and loses on none. Unpaced reference on the same
scenes: `MIN_ERROR` 30/61, `SCALE_ELASTIC` 27/61, sequential (non-threaded)
`CERTIFIED_BEND` 58/61 with a 1.8 s search tick. Occasional 10-60 ms ticks also occur
for plain `SCALE` on the shared machine.

An earlier held-out set of 124 Franka scenes (five families, independent IK oracle)
gave `SCALE` 76, `SCALE` + fallback 78, `MIN_ERROR` 61, `SCALE_ELASTIC` 50,
`CERTIFIED_BEND` 115 and `CERTIFIED_BEND` + fallback 121, also with no violation.
On that set a `bend_epsilon` of 1e-6 m already reached 96/124: part of the gain
comes from the stall search and the escape machinery around it, not from large
detours.

### RB-Y1 whole body (71 scenes, 10 s episodes)

These scenes were used during development, so they are **not** held out
(counter_var 20, right_only_shelf 31, shelf_var 15, narrow_shelf 5).

| Method | Success | Latency ms p50 / p99 / max | Ticks > 10 ms | Violation ticks (episodes) | Bends / aborts |
|---|---|---|---|---|---|
| `SCALE` | 20/71 | 2.33 / 13.75 / 55.8 | 1.6% | 1916 (2) | 0 / 0 |
| `SCALE` + fallback | 34/71 | 3.97 / 15.56 / 64.4 | 10.5% | 982 (1) | 0 / 0 |
| `CERTIFIED_BEND` | 31/71 | 2.25 / 13.69 / 59.0 | 3.5% | 1916 (2) | 74 / 0 |
| `CERTIFIED_BEND` + fallback | 44/71 | 3.43 / 18.35 / 154.2 | 14.0% | 1249 (2) | 43 / 0 |
| `CERTIFIED_BEND` + fallback, `bend_epsilon` 0.05 | 49/71 | 3.16 / 17.02 / 108.7 | 10.3% | 982 (1) | 52 / 3 |

By family (`SCALE` / `SCALE` + fb / `CB` / `CB` + fb / `CB` + fb, eps 0.05):
counter_var 20/20/20/20/20; right_only_shelf 0/14/11/23/27 of 31; shelf_var
0/0/0/1/1 of 15; narrow_shelf 0/0/0/0/1 of 5.

- `CERTIFIED_BEND` + fallback beats `SCALE` + fallback on 10 scenes and loses on
  none. Plain `CERTIFIED_BEND` beats `SCALE` on 11 and loses on none, but against
  `SCALE` + fallback it wins 7 and loses 10: on RB-Y1 use it with the fallback.
- **Run-to-run variation.** The threaded configuration is not deterministic (the
  commit tick depends on thread timing). Two identical runs differed by up to 4
  scenes per method, so the 49 vs 44 above is not evidence that `bend_epsilon`
  0.05 is better.
- **Time to goal.** The median successful `CERTIFIED_BEND` + fallback episode
  takes 2.6 s (eps 0.05: 3.0 s) against 0.7-0.8 s for `SCALE`, because a search
  takes 1-3 s of wall time on 7 threads before the bend commits.
- **Latency.** The base `SCALE` step already has a 13.75 ms p99 on this robot and
  the `MIN_ERROR` fallback exceeds 10 ms on 10-14% of ticks with or without the
  bend, so the 10 ms target is not met on RB-Y1 and that is not caused by the bend.
- **Violations.** Every violation tick above is the stall handler's designed
  margin relaxation (see the limitations below): narrow_shelf #2007 and #2018,
  and right_only_shelf #4043 with `CERTIFIED_BEND` + fallback in this run, at
  27.0-28.7 mm of the 30 mm margin. The relaxed-tick counters (1920 / 984 /
  1920 / 1251 / 984 by row) match the violation counters within the 0.2 mm
  reporting slack. No violation without relaxation remains.

### Goal changes while a search is running

Moving the goal 1 mm three ticks after a search launched (threaded configuration):
on Franka 20 of 61 episodes launched a search, the nudge tick took at most
2.01 ms and the episode maximum was 4.98 ms. On RB-Y1 (15 of 20 episodes) the
nudge tick took at most 3.54 ms. A goal change cancels pending rollouts with a
flag and never waits for them.

### Latency soak (RB-Y1)

A single 1.42 s tick was once observed in 71 000 `CERTIFIED_BEND` + fallback
RB-Y1 ticks (shelf_var #43, no commit or abort on that tick). It did not
reproduce: 30 consecutive 10 s episodes of that scene (30 000 ticks, 55 commits)
gave p50 6.10 ms, p99 15.5 ms, p99.9 27.7 ms and a maximum of 62.7 ms, and the
213 000 ticks of the full rerun stayed below 160 ms. The 50-150 ms tail sits
mostly on infeasible-step (`COLLISION_VIOLATED`) ticks while a search shares the
cores, and `SCALE` + fallback shows a similar tail (64 ms). No control-thread
wait on workers was found; the cause of the single event is unknown.

## Known limitations

- **Position only, one task.** Only `solve_position_step()` bends; `solve_velocity()`
  and `solve_position()` treat the mode as `SCALE`, and the acceleration solver
  rejects an active task in this mode with `INVALID_INPUT`. Only the position target of one FrameTask is bent per step (the
  current bend task while it is off its goal, otherwise the eligible target with
  the largest remaining error); orientation is not bent.
- **Dual-arm stalls.** Two hands stalled symmetrically (RB-Y1 shelf_var and
  narrow_shelf) are not searched jointly and stay near 0. A reachability probe
  (`scripts/rby1_shelf_reachability_probe.py`) found a collision-free path for at
  least 6 of 15 shelf_var scenes, so this is a limit of the single-tip detour, not
  of the scenes; narrow_shelf is inconclusive.
- **Narrow slots and orientation-limited approaches.** On the earlier 124-scene
  set 7 of 16 slot and 2 of 10 wall-gap scenes still stalled: a position-only
  detour cannot fix an approach limited by gripper orientation.
- **Real-time behaviour is measured, not guaranteed.** It needs worker solvers, a
  commit delay and the non-blocking commit; bends then commit about 0.3 s plus
  search time late, and the commit tick is not bit-reproducible. Without workers
  the search runs inline and a search tick takes up to
  `(1 + candidates) * bend_horizon / dt` position steps (seconds on RB-Y1).
- **Long commit delays cost success.** On the 79-scene tuning set, delays of
  0/20/60 ticks kept 79/79, 100 gave 78, 150 gave 76 and 200 gave 74.
- **A goal change resets the bend.** Any goal move (more than 1e-9 m) cancels the
  search and resets the budget, so the mode is inert under a continuously
  streaming goal.
- **Aborts are a failure signal.** With 2 mrad per-tick joint disturbances the
  monitor aborts bends (13 aborts in 11 episodes for a tight budget), and most of
  those episodes then fail. Without disturbance no aborts occur, because rollouts
  replay the same deterministic step.
- **Rollouts must be faithful.** Cheaper rollouts all lost success on the tuning
  set (stall recovery off in rollouts: 53/79; coarser steps: 45-51/79; 8
  candidates: 65/79; early stop: 76/79), so the defaults keep full-fidelity
  rollouts. The cost of a search is dominated by dense linear algebra in the
  zero-scale recovery.
- **Fixed heuristics.** Stall test (1 mm over 20 ticks while above 1 cm), 1 cm
  error bands, 2 cm waypoint tolerance and up to 15 plans were tuned on Franka
  corner scenes.
- **Stall-handler relaxation.** The solver's stall handler (`stall_recovery`, a
  separate feature) may lower the collision margin of a stalled solver down to
  `floor_fraction` (0.3) of nominal and restores it on healthy steps. That is what
  produces the 27 mm clearances on RB-Y1; the bend itself never goes below the
  live margin (see below).
- **`SCALE_ELASTIC` baseline.** `SCALE_ELASTIC` skips the collision-tangent
  projection of `SCALE` and stalls more in collision-floor corners (24/79 against
  36/79 on the tuning set); changing that would break RB-Y1 dual-target drag
  tests, so it is a documented design trade-off of that mode.
- **No GPU path.** The GPU backend has no collision-constrained `SCALE` rows, so it
  cannot run the certificate.

## Fixed before release

- **Clearance of detour steps.** Bend steps can be large (about 0.1 rad per tick)
  while the collision rows are first order, so a step could end up to about 1 mm
  inside the margin, and the certificate's rollouts made the same error (RB-Y1
  shelf_var #5 sat at 28.7 mm). Every detour step, in rollouts and execution, is
  now checked with the exact distance and shortened (six halvings) or held when it
  would end below the margin. Direct `SCALE` steps are untouched, so a zero budget
  stays bit-identical to `SCALE`.
- **Stall handler nominal margin** (affects every `stall_recovery=True` caller).
  `solve_position_step` re-registered the handler's *current* margin as its nominal
  margin on every call, so once the handler had relaxed the margin the relaxation
  became permanent and `stall_handler_is_relaxed()` read `False`. The nominal margin
  is now only registered while the handler is not relaxed.
- **Per-call options never stick.** `primary_solve_mode`, the `bend_*` budget and
  `primary_allow_min_error_fallback` in `PositionStepOptions` apply to one call; the
  task's own settings are restored when the call returns. Settings made on the task
  itself (`task.solve_mode`, `task.allow_min_error_fallback`, `task.bend_*`) are kept.
- **Goal change during a search** no longer joins the worker threads (it used to
  cost 258-302 ms on the control thread).
- **Certified horizon.** An executed bend hands back to `SCALE` at the horizon it
  was certified for and never runs an uncertified tail.
- **Rollouts and diagnostics do not perturb later steps.** Rollouts and
  `evaluate_min_collision_distance` no longer leave collision data behind that
  changes later steps (a 1-ulp residual remains if the stepping solver itself is
  queried every tick; benchmarks use a second solver).

## Future directions

The certificate replays the real solver, which is what makes it trustworthy and
what makes it slow. Ideas that could cut the cost, each keeping a verify rollout
and the runtime monitor:

- **Detour library**: winning plans cached by a stall signature (obstacle class,
  tool pose relative to the surface, goal side) and retrieved at stall time, then
  verified with one rollout.
- **Learned ranker** over candidate plans, so the first acceptable plan ends the
  search. A ranker can only make the search slower, not unsafe. (A fixed plan
  prior learned on the tuning set over-fitted: 94/124 held-out against 115.)
- **Joint search over two tasks** for symmetric dual-arm stalls.
- **Cheaper rollout steps**: a faster decomposition in the zero-scale recovery and
  cached recovery-margin distances.
- **Re-anchoring** a committed bend when the goal moves by less than a fraction of
  `bend_epsilon`.
