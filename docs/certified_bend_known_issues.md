# Certified Bend: known issues and open questions

Status of `TaskSolveMode.CERTIFIED_BEND` (experimental, opt-in; the library
default stays `SCALE`). Every entry has a status and a proposed next-iteration
fix. Claims on this page are limited to what the cited runs show: the mode helps
on the Franka shelf/wall corner families it was built for, it is not shown to
help dual-arm whole-body stalls without the `MIN_ERROR` fallback, and the latency
bound is measured, not guaranteed. Numbers come from
`scripts/benchmark_certified_bend.py` (79 Franka shelf/wall corner scenes whose
goal a collision-aware IK oracle found reachable, 600 ticks at dt = 0.01 s).
This page is updated as the held-out, RB-Y1 and full-method evaluations finish.

## 1. `SCALE_ELASTIC` stalls more than `SCALE` in collision-floor corners

- **Observation.** `SCALE` 36/79, `SCALE_ELASTIC` 24/79.
- **Root cause.** `SCALE_ELASTIC` deliberately skips the collision-tangent
  projection that strict `SCALE` applies
  (`project_collision_tangent_objective` is true only for `kScale`, in both the
  combined-group path and the per-task path of `kinematics_solver_velocity.cpp`;
  the source comment says earlier projection stalls tangent motion). Without it
  the task cannot slide along the obstacle surface and parks on the collision
  floor (min distance = the 0.03 m margin).
- **Not the benchmark.** The elastic band was active on 79/79 episodes (deltas
  reached 0.05). It is neutral: `SCALE` plus a manually enabled band is also
  36/79, for both `expand_only_saturated` settings.
- **Not joint limits.** 0/55 `SCALE_ELASTIC` stalls and 0/43 `SCALE` stalls are
  near a joint limit. All sit on the collision floor. The elastic band relaxes
  joint-limit pressure, which is not what these stalls are about.
- **Causal check.** Projecting the tangent for `SCALE_ELASTIC` at both sites
  gives 36/79 (equal to `SCALE`).
- **Why it is not changed.** The same patch fails two RB-Y1 tests that lock the
  current design:
  `test_robotis_ai_worker_helpers.py::test_legacy_rby1_repeated_collision_entry_release_uses_solver_owned_recovery`
  and
  `test_robotis_ai_worker_helpers.py::test_legacy_rby1_compact_dual_target_drag_stays_productive_near_collision`.
  This is a design tradeoff (dual-target drag near collision versus single-target
  corner escape), not an implementation bug.
- **Status.** Open design decision for the `SCALE_ELASTIC` owner.
- **Next.** Make the projection conditional (e.g. only when the primary task is
  stalled and a single FrameTask drives the tangent), then re-run both RB-Y1
  tests and the corner benchmark. Fair elastic baseline in benchmarks:
  `SCALE` + `enable_elastic_band` ("SCALE+band"), reported next to stock
  `SCALE_ELASTIC`.

## 2. GPU backend cannot run the certificate

- **Observation.** The GPU WBC backend has no collision-constrained `SCALE`
  rows, so it cannot reproduce the rollouts the certificate relies on. The
  development box also has no CUDA device, so nothing GPU was measured.
- **Status.** Not applicable today. CPU worker threads are the supported
  parallel path.
- **Next.** Only worth revisiting once the GPU backend has collision rows
  (see "Future directions": batched learned dynamics).

## 3. Latency: the certificate cost, profiled and cut

Profiling (callgrind, instructions inside `solve_position_step`) found that
**87% of a stall-regime step was one full exact collision scan**: at the end of
`solve_position_step`, whenever a candidate was rejected or a stall escape ran,
the solver called `evaluate_min_collision_distance(q)` over all 75 pairs, with no
broadphase culling (about 4.2 ms), only to test `distance < min_distance - tol`.
Parked on the collision floor that happens every tick, and every certificate
rollout step. The QP (`solve_velocity`) was 11%.

Two changes, both exact (158 traces, 79 scenes x {SCALE, CERTIFIED_BEND}, are
bit-identical to the original build):

1. `collision_distance_below(q, threshold)`: same predicate, but pairs the
   sphere broadphase certifies as farther than the threshold are skipped, and the
   scan stops at the first violation. A stall step went from 4.9 ms to 0.48 ms.
2. Exact branch-and-bound on the search (`set_certified_bend_pruning`, default
   on): a rollout stops once its regression integral exceeds that of a finished
   rollout that reached the goal band, because it can no longer be selected.

Search cost on the benchmark: 60.6 s to 26.0 s over 79 scenes (2.3x).

Measured on 12 stall scenes (7200 ticks), one process, async runs paced at 100 Hz:

| Configuration | Success | p50 ms | p99 ms | p99.9 ms | max ms | ticks over 10 ms |
|---|---|---|---|---|---|---|
| sequential, sync (before: median search 1440 ms, max 3647) | 12/12 | 0.22 | 1.42 | 865.7 | 1209 | 17 |
| 4 threads, sync join (before: 640 / 1478) | 12/12 | 0.22 | 1.48 | 284.9 | 462 | 17 |
| 7 threads, sync join (before: 485 / 937) | 12/12 | 0.23 | 1.35 | 219.7 | 416 | 17 |
| 7 threads, async delay 30, blocking commit | 12/12 | 0.53 | 1.91 | 4.1 | 124.6 | 3 |
| 7 threads, async delay 30, non-blocking commit | 12/12 | 0.50 | 1.69 | 2.3 | 6.4 | 0 |

- **Before the fix** the same async setups needed a 0.6-1.0 s delay for
  p99.9 under 10 ms (7 threads, delay 100: p99.9 9.1 ms but a 1110 ms tick) and
  the p99 was about 6 ms because every stall step paid the scan.
- **Commit delay still costs success when it is long.** Tuning set, async commit:
  delay 0/20/60: 79/79; 100: 78/79; 150: 76/79; 200: 74/79 (measured before the
  speedup; the delay needed is now much shorter).
- **Remaining cost.** After fix 1 a search is 62% Eigen dense solves (the
  `JacobiSVD` inside `RecoverZeroScaleTask` alone is about 26%), 15% coal
  distance (post-step recovery margins), 13% allocation. Thread speedup is still
  limited by the longest rollout.
- **Non-blocking commit** (`configure_certified_bend(..., nonblocking_commit=True)`)
  never joins unfinished rollouts, at the price that the commit tick depends on
  wall-clock timing (not bit-reproducible). Threaded and inline results are
  identical when the commit tick is fixed.
- **Unexplained spike.** One 1110 ms tick (scene 172, delay 100, before the fix,
  search time 0) did not reproduce in three reruns and has not been seen since.
- **Goal change used to stall the control thread (fixed).** An independent review
  found that resetting the bend state on a goal change (and the solver destructor)
  joined the in-flight rollout threads: a 1 mm goal nudge while a search was pending
  cost 258-302 ms on the Franka tuning scenes 8/12/26 even in the non-blocking
  configuration. Searches are now shared state held by detached worker threads; dropping
  the owner handle only sets a cancel flag, workers poll it between rollout steps, and
  only the solver destructor waits for the per-solver live-thread counter (never the
  control path). Same repro after the fix: nudge tick 0.6-0.9 ms (episode max 2.2 ms).
  On the fresh set (section 10) the nudge tick was at most 1.07 ms on Franka over 20
  episodes that launched a search. Regression tests: Python
  `test_goal_change_with_pending_search_does_not_block_the_control_thread`, native
  `GoalChangeWithPendingSearchNeverWaitsForRollouts`.
- **Status.** Control-thread blocking on goal change fixed. The tick bound is measured,
  not guaranteed: it needs worker threads, an async commit delay and the non-blocking
  commit, and occasional multi-ms outliers appear on a shared box (section 10 shows
  them for plain `SCALE` too).
- **Next.** Replace `JacobiSVD` in the zero-scale recovery with a cheaper
  decomposition and check tolerance-level equivalence on the suite; cache
  recovery-margin distances across the rollout; balance plans across threads.

## 4. The tuning set was also the evaluation set (held-out result)

The heuristics (candidate generator, 1 mm / 20-tick stall test, 1 cm bands,
2 cm waypoint tolerance, budget 0.25 m / 2.5 s / 0.6 m·s / 1.5 s) were tuned on
the 79 tuning scenes, so 79/79 is a tuning-set number. They were frozen, then
evaluated on 124 held-out Franka scenes (seeds from 1000; five new families;
random start poses; an independent IK oracle kept only reachable goals; see
`scripts/certified_bend_scenes.py` and `scripts/benchmark_certified_bend_suite.py`):

| Method | Success (124 held-out) |
|---|---|
| `SCALE` | 76 (61%) |
| `SCALE_ELASTIC` (stock) | 50 (40%) |
| `SCALE` + elastic band | 76 (61%) |
| `MIN_ERROR` | 61 (49%) |
| `SCALE` + `MIN_ERROR` fallback | 78 (63%) |
| plain weighted QP (SLSQP, finite-difference collision row) | 29 (23%) |
| `CERTIFIED_BEND` | 115 (93%) |
| `CERTIFIED_BEND` + elastic band | 114 (92%) |

`CERTIFIED_BEND` was never worse than `SCALE` on any scene, and no method had a
hard-constraint violation (clearance floor 0.0300 m throughout). It does not
solve every case: 7 of 16 narrow-slot scenes and 2 of 10 wall-gap scenes still
stall (gripper-forward approaches; a position-only detour does not recover
orientation-limited approaches). `MIN_ERROR` beats `SCALE` on the low-shelf
family (13/16 against 0/16) and loses elsewhere, so no single baseline mode
dominates. The generator ranges were adjusted once, before any method ran, after
a free-space reachability scan showed the first draft was unreachable.

Corrections and context from an independent review (original run unchanged):

- **Epsilon sweep, same 124 scenes:** `SCALE` 76; `CERTIFIED_BEND` with
  `bend_epsilon` 1e-6: 96, 0.05 m: 114, 0.10 m: 115, 0.25 m: 115; `CB` + `MIN_ERROR`
  fallback: 121. Part of the gain (96 of 124 with a 1 micrometre budget) therefore
  does not come from large bends; it comes from the search/escape machinery around the
  stall and from composing with the stall recovery. The quoted 0.25 m is not the knob
  that matters.
- **Discarded scenes.** On 60 scenes the independent oracle rejected (goal not proven
  reachable): `SCALE` 7/60, `CB` 21/60, `CB`+fallback 19/60. The oracle filter is
  therefore not what produces the CB gain, but the success rate on a mix of reachable
  and unreachable goals is not an evaluation target either.
- **Genuinely new families** (slot and wall_gap, 26 scenes added later): `CB` 17/26,
  `SCALE` 10/26.
- **Paired result on the fresh set** (section 10): `CB` is never worse than `SCALE` on
  a scene, but the generator ranges were chosen on the earlier sets, so "held-out" means
  unseen scene seeds from the same generator, not an unseen distribution.
- **No hard violations** is stated for the Franka monitor (`margin - 1 mm`, second
  solver). RB-Y1 scenes do show stall-handler relaxation (section 8).

- **Status.** Franka families above: CB is clearly better than `SCALE` and the
  fallback. Not an unbiased estimate for new geometry. RB-Y1 below.

## 5. Scope: position-only, one FrameTask

- Only `solve_position_step()` bends. `solve_velocity()` and `solve_position()`
  treat the mode as `SCALE`.
- One FrameTask target of a multi-target call is bent (the current bend task while
  it is off its goal, otherwise the eligible target with the largest remaining
  error); other targets run plain `SCALE`. Earlier versions bent the first
  listed target, which left RB-Y1 right-hand-only stalls open (see section 7). The detour is a Cartesian position waypoint path;
  orientation is not bent.
- Two tasks stalled at the same time are bent one after the other, not jointly.
- **Budget bookkeeping across tasks.** The bend budget is kept per task and goal. It is
  no longer reset when the bent task changes, an exhausted task is skipped, and a task whose
  searches failed twice is demoted, so an exhausted or hopeless hand cannot starve the other
  one (`test_budget_is_kept_when_the_bent_task_changes`).
- **Status.** Open. RB-Y1 evaluation (section 8) shows the single-task scope leaves symmetric dual-arm stalls open.
- **Next.** Choose the stalled task by its own stall history rather than largest error, then extend to a
  joint search over two tasks only if the RB-Y1 evaluation shows single-task
  bending leaves most dual-arm stalls open.

## 6. The abort path

The monitor aborts on `epsilon`, `duration` or `budget` violations. It is reachable
and unit-tested (`test_monitor_aborts_bend`, reasons `budget` and `epsilon`).

Why the corner benchmarks show 0 aborts (held-out Franka, drifting goals):

- Rollouts replay the same deterministic dynamics as the real run, so a plan that
  was certified from the stall snapshot is followed exactly and stays inside its
  bounds. The certificate is therefore conservative enough that the monitor never
  has anything to catch.
- A moving goal never reaches the monitor: any change of the goal position (more
  than 1e-9 m) resets the bend state (`CertifiedBendState`) and the next stall
  starts a fresh search. Goal drift (`--stress`, 8 cm over 2 s and 5x that) gave
  0 aborts for CB and CB_tight, and CB degrades to SCALE while the goal moves
  (stress 5x: 0/124 success for every method, goals left the workspace).
  CB with a goal that moves a little after each commit never keeps a bend.

Aborts do occur when the executed motion deviates from the rolled-out plan:

| Setup | Aborts (CB / CB_tight / CB_async30) | Reasons (CB_tight) |
|---|---|---|
| Held-out, per-tick joint disturbance std 2 mrad (`--noise 0.002`) | 2 / 13 / 1 | budget 5, duration 5, epsilon 3 (13 aborts in 11 episodes) |
| RB-Y1 (two tasks, whole body), no disturbance | 1 / n.a. / 2 (CB+MINERR_fb: 4) | `duration` (shelf_var #0, tick 281; fixed, see below) |

Deterministic abort scene: `python scripts/benchmark_certified_bend_suite.py run
--scenes <heldout scenes.json> --out out --noise 0.002 --methods CB_tight --idx 35`
(low_shelf #35): one `epsilon` abort, then the plain SCALE step and a later re-search
reach the goal (success, min clearance 17.7 mm because the injected noise itself
pushes the tool into the margin, SCALE has the same dips). At 10 mrad per tick
everything fails (SCALE 3/124), so that level is not informative.

Review corrections: `CB_tight` had **13 aborts in 11 episodes** (not 11); only 4 of those
11 aborted episodes still reach the goal, so aborts under disturbance are a
failure signal and not a harmless recovery. The noise model itself drives the tool into
the margin (`SCALE` reaches -20.6 mm), so those episodes say little about clearance.

**Noise-free abort on RB-Y1 (certificate vs execution contract; fixed).** shelf_var #0
committed plan 3 at tick 30 and aborted on `duration` at tick 281 with no disturbance.
Cause: a rollout was certified at the 150-tick horizon in whatever waypoint phase it was
in, but execution only counted as finished after the final phase with zero regression,
and could run to `bend_duration` (2.5 s). Execution now hands back to plain `SCALE` at
the certified horizon (`certified_time = rollout steps x dt`); it never runs an
uncertified tail. Same repro after the fix: no abort (commits at tick 30 and 190, 0
aborts). Test: `test_executed_bend_never_outlasts_the_certified_horizon`. The
toy board in that test completes in 40 ticks either way, so it is a weak check; the RB-Y1
repro is the real evidence.

- **Status.** Abort path exercised; under disturbance it is a failure signal (7 of 11
  aborted episodes fail), and one noise-free abort was a real contract bug, now fixed. The goal-change
  reset is a design limit, not a bug: a bend is defined per goal.
- **Next.** Optionally keep the bend when the goal moves by less than a fraction of
  epsilon (re-anchor the plan), and test it with a continuously moving goal.

## 7. Ablation results (tuning set, 79 scenes)

| Variant | Success |
|---|---|
| Baseline | 79/79 |
| `early_stop` on | 76/79 |
| rollout `stall_recovery` off | 53/79 |
| coarse rollouts (`max_steps` x2) | 51/79 |
| coarse rollouts (`max_steps` x4) | 45/79 |
| `max_candidates = 8` | 65/79 |
| workers started from a fresh baseline instead of the main solver state | about 50/79 |
| workers mirroring the main solver snapshot | 79/79 |

Reading: the certificate needs faithful rollouts (stall recovery on, fine
steps, the full candidate set, and the stall-handler state of the main solver).
Every cheaper variant tried lost success. Setting an explicit `options.dt` in
rollouts changes step code paths and also lost success, so rollouts never set it.

## 8. RB-Y1 whole-body evaluation (corrected)

Setup bug found and fixed (all earlier RB-Y1 tables are void): the scene
generator assumed a hand height that is not the ready pose's. The ready hands sit at
x = 0.61 m, z = 1.29 m in the base frame, so 12 of the first 32 scenes started with the
arm already inside (or within the margin of) the shelf board, and every method showed
min clearance -0.096 m with thousands of violation ticks. The monitor also used the raw model
pair set instead of the pairs the solver constrains. Fixes: scene geometry relative to
the real ready pose (boards below the hands, goal under the board; counter lower and
closer; box goal higher), a start-clearance filter (`start_clearance >= margin`), the
monitor evaluates the solver's constrained pairs, and the oracle uses the same function.
Scenes were regenerated before any method ran: 240 generated, 71 kept
(counter_var 20, right_only_shelf 31, shelf_var 15, narrow_shelf 5, box_goal 0: no
feasible scene found under the independent oracle, so that family is not evaluated).

Success, 71 scenes, 400 ticks (4 s):

| Method | counter_var (20) | right_only_shelf (31) | shelf_var (15) | narrow_shelf (5) | All (71) |
|---|---|---|---|---|---|
| SCALE | 20 | 0 | 0 | 0 | 20 |
| SCALE_ELASTIC | 19 | 0 | 0 | 0 | 19 |
| MIN_ERROR | 20 | 0 | 0 | 0 | 20 |
| SCALE + MIN_ERROR fallback | 20 | 9 | 0 | 0 | 29 |
| CERTIFIED_BEND | 20 | 6 | 0 | 0 | 26 |
| CB async 30 ticks (same as threads) | 20 | 4 | 0 | 0 | 24 |
| CB + MIN_ERROR fallback (exploratory) | 20 | 20 | 2 | 0 | 42 |

Reading, critically:

- On RB-Y1, plain `CERTIFIED_BEND` is **not** better than the best baseline
  (26 vs 29 for SCALE + MIN_ERROR fallback). Its gain over SCALE comes only from
  `right_only_shelf`, and the MIN_ERROR fallback solves more of those.
- `counter_var` is trivial (everything succeeds, CB commits no bend).
- `shelf_var` and `narrow_shelf` are 0 for every method except CB+fallback (2/15 on
  shelf_var). Both hands are stuck symmetrically 0.3 m short with the hand over the
  board; the detour must retract toward the torso and re-enter under the board. Direct
  inspection (`scripts/rby1_shelf_reachability_probe.py`, no planner library, no
  RRT-Connect; collision margin 28 mm plus CoM, joint-space edges sampled every
  0.04 rad): goal IK with clearance exists in all 20 scenes (the oracle), the straight
  joint-space line start-goal is blocked in all 20 (best minimum clearance 13-28 mm), and
  a path through at most two random via configurations was **found for 6 of 15 shelf_var
  scenes** and for **0 of 5 narrow_shelf scenes**. A failed probe is not proof of
  impossibility (it samples 3000 via configurations), so the verdicts are: shelf_var
  - physically reachable under the 3 cm margin in at least 6/15, status of the other 9
  inconclusive; narrow_shelf - goal reachable, no start-to-goal path found,
  inconclusive (gaps 0.28-0.38 m minus 2 x 3 cm margin). The generator is not clearly
  impossible, so it was not changed; but the oracle proves only that the goal pose exists,
  not that it is connected to the start. Do not read these families as evidence for or
  against CB. The 0 for CB there is a real limit of a single-tip Cartesian detour (see
  below), not an impossible geometry.
- Bending one task is a limit for symmetric dual-arm stalls: only one hand's
  target is bent per step while the other hand keeps pushing into the board.
- Composing CB with the MIN_ERROR fallback (the certificate rolls out with the same
  options) gives 42/71, +13 over the best baseline. This was run once on RB-Y1 with
  no tuning; it has not been run on held-out Franka and is exploratory.
- The bend-task selection now picks the eligible task with the largest remaining
  error (kept while off goal); before it bent the first listed task and CB got 0/9 on
  `right_only_shelf` in the first (void) RB-Y1 run.

### Clearance dips on RB-Y1 (stall-handler margin relaxation, not CB)

Not a bug in collision handling and not caused by CB. The benchmark enables the
solver stall handler (`enable_stall_handler(margin)`), which relaxes the collision
margin of a stalled solver (down to `floor_fraction` = 0.3 of nominal, restoring at
0.5 % per step) and stays active regardless of `options.stall_recovery`. It happens in
**two** scenes of the 71: narrow_shelf #2007 (`SCALE` stalls at tick 46, the margin on the
ceiling pairs relaxes to 27 mm, the arm settles at 27.6 mm) and #2018 (`SCALE`+fallback
and `CB`+fallback: 379 ticks each at 27.0-27.2 mm). With `disable_stall_handler()` and
`stall_recovery = False` #2007 holds 30.0 mm for all 400 ticks. `SCALE_ELASTIC` and
`MIN_ERROR` do not enter that path. This is designed relaxation, so the unified benchmark
reports it as its own metric (ticks with `stall_handler_is_relaxed()` and ticks more
than 0.2 mm below nominal) and keeps the hard-violation counter (`< margin - 1 mm`)
for everything else (section 10).

`evaluate_min_collision_distance` on the *stepping* solver used to change later steps.
Cause found: it (and the rollouts) overwrote the solver's `GeometryData` (distance
requests/results and placements) that the bend snapshot did not capture. The snapshot now
saves and restores them; a `CB` run with a budget too small to commit anything is now
bit-identical to `SCALE` on the three scenes re-checked (2011, 35, 4006; scene 2011
diverged at tick 174 before). A residual
1e-15 (1 ulp) divergence remains when the *user* calls `evaluate_min_collision_distance`
on the stepping solver every tick on that scene; it is not a bend effect. Benchmarks still
query a second solver.

### RB-Y1 latency

(Superseded by the fresh frozen run in section 10: p99 12.98 ms for `CB` RT against 13.75 ms for `SCALE`, 10 s episodes; the numbers below are the earlier 71-scene runs.)

- The 13-23 s maxima of CB in the table are the sequential search tick: 15 plans x
  150 rollout steps x about 4 ms per RB-Y1 step is about 9 s (median spike 8.6 s over 51
  episodes), measured per tick, not an artefact of the process pool. RB-Y1 steps are
  slow even for SCALE: p50 2.3 ms, p99 15 ms, max 58 ms in the pool.
- Real-time config (one process, 7 worker threads, 0.3 s async commit, non-blocking
  commit, paced at 100 Hz) on the same 71 scenes: tick latency p50 2.3 ms, p99 15.6 ms,
  p99.9 23.8 ms, max 88 ms; 2.9 % of ticks above 10 ms (SCALE alone has p99 15 ms here).
  The 8-23 s spikes are gone. So the 10 ms real-time target is **not** met on RB-Y1,
  but the excess over SCALE is small; the base step is the problem.
- The 4 s episode is too short for the real-time config: a search takes about
  1-3 s wall on 7 threads, so bends commit late (28 % success in the 4 s run,
  35 commits). With 10 s episodes on 5 `right_only_shelf` scenes that CB solves
  synchronously, CB_rt succeeded on 5/5 (time to goal 6.2-9.5 s versus 3.0-3.9 s,
  max tick 10-56 ms). The RB-Y1 time-to-goal cost of the async search is therefore 2-3x.

## 9. Per-call options and the fallback flag (sticky state)

Library semantics predate this feature: `primary_solve_mode = SCALE` means "leave the
task's own mode alone". A `CERTIFIED_BEND` call used to write its mode and budget into the
task permanently, so a later call asking for `SCALE` still bent (review repro: 40 bent
steps, 0.34 m off the goal). Per-call bend options are now restored when the call returns
(RAII), so a `CB` call followed by `SCALE` calls equals plain `SCALE` with zero bends
(`test_per_call_bend_option_does_not_stick_to_later_scale_calls`, native
`PerCallBendOptionDoesNotStick`). An explicit `task.solve_mode = CERTIFIED_BEND` set on the
task itself is not touched.

- **Still sticky (pre-existing, not changed):** `primary_allow_min_error_fallback` writes
  the task's fallback flag and keeps it. Use it consistently per task or set it on the task.
- **Status.** Fixed for the bend options; fallback stickiness documented.

## 10. Fresh frozen held-out run, real-time configuration

Protocol (frozen in `scripts/certified_bend_frozen_v2.json`, committed before any fresh
scene was generated; script `scripts/benchmark_certified_bend_rt.py`): every method runs
serially in one process, paced at 100 Hz, with the actual threaded configuration (7 worker
threads, 30-tick commit delay, non-blocking commit). Latency is the wall time of
`solve_position_step`. A violation is a second solver's `evaluate_min_collision_distance`
below margin - 1 mm, identical for both robots; ticks more than 0.2 mm under the margin
and stall-handler relaxation ticks are separate columns.

**Fresh Franka set** (seed base 7000, generator unchanged, same oracle; 200 generated,
61 kept: box_goal 29, yawed_wall 19, slot 7, wall_gap 5, low_shelf 1; 600 ticks). Rerun
on the final code (`CB` methods re-run after the clearance-guard and stall-handler fixes,
`SCALE` rows carried over unchanged because those fixes do not touch the zero-budget path):

| Method | Success | Latency ms p50 / p99 / max | Ticks > 10 ms | Violation / below-nominal / relaxed ticks | Bends / aborts |
|---|---|---|---|---|---|
| `SCALE` | 43/61 (70%) | 0.36 / 1.88 / 29.4 | 1 of 36600 | 0 / 0 / 0 | 0 / 0 |
| `SCALE` + fallback | 48/61 (79%) | 0.35 / 2.91 / 57.3 | 3 | 0 / 0 / 0 | 0 / 0 |
| `CB` (RT) | 58/61 (95%) | 0.33 / 1.58 / 5.5 | 0 | 0 / 0 / 0 | 20 / 0 |
| `CB` + fallback (RT) | 58/61 (95%) | 0.34 / 2.36 / 26.2 | 2 | 0 / 0 / 0 | 16 / 0 |
| `CB` + fallback, epsilon 0.05 (RT) | 56/61 (92%) | 0.34 / 2.14 / 7.2 | 0 | 0 / 0 / 0 | 16 / 1 |

The per-scene successes of the three `CB` rows are identical to the pre-fix run. Paired by
scene, `CB` (RT) beats `SCALE` on 15 scenes and loses on 0, and beats `SCALE` + fallback on
10 and loses on 0. `CB` and `CB` + fallback are tied in count (each wins one scene against the
other). Unpaced reference (pool, same scenes): `MIN_ERROR` 30/61, `SCALE_ELASTIC` 27/61,
`SCALE` + band 43/61, sequential `CB` 58/61 (max tick 1771 ms, the inline search),
`CB_async30` 58/61. Latency outliers of 10-60 ms occur for plain `SCALE` too (shared
machine), so they are not attributable to the bend. low_shelf has n = 1, so family-level
claims are not supported. "Fresh" means unseen seeds of the same generator, not a new
distribution.

![Fresh Franka success](assets/certified_bend/franka_fresh_success.png)
![Fresh Franka latency](assets/certified_bend/franka_fresh_latency.png)

Representative episodes (synchronous-search configuration, tip trails; orange = bend active):
`low_shelf` success, `yawed_wall` success, `slot` failure (`CB` also fails there).

![Franka low_shelf](assets/certified_bend/franka_low_shelf_success.gif)
![Franka yawed_wall](assets/certified_bend/franka_yawed_wall_success.gif)
![Franka slot failure](assets/certified_bend/franka_slot_failure.gif)

**1 mm goal nudge** (goal moved 1 mm, 3 ticks after a search launched, RT config):
Franka 20 of 61 episodes launched a search: nudge-tick latency max 2.01 ms, episode max
4.98 ms (before the original fix: 258-302 ms). RB-Y1 15 of 20: nudge tick max 3.54 ms,
episode max 33.8 ms (the slow base step, not the bend).

**RB-Y1** (71 scenes from the earlier set, so not held out; 1000 ticks = 10 s, same RT
config, paced; `CB` rows rerun on the final code, `SCALE` rows carried over):

| Method | Success | Latency ms p50 / p99 / max | Ticks > 10 ms | Violation ticks (episodes) | Bends / aborts |
|---|---|---|---|---|---|
| `SCALE` | 20/71 | 2.33 / 13.75 / 55.8 | 1.63% | 1916 (2) | 0 / 0 |
| `SCALE` + fallback | 34/71 | 3.97 / 15.56 / 64.4 | 10.5% | 982 (1) | 0 / 0 |
| `CB` (RT) | 31/71 | 2.25 / 13.69 / 59.0 | 3.51% | 1916 (2) | 74 / 0 |
| `CB` + fallback (RT) | 44/71 | 3.43 / 18.35 / 154.2 | 14.0% | 1249 (2) | 43 / 0 |
| `CB` + fallback, epsilon 0.05 | 49/71 | 3.16 / 17.02 / 108.7 | 10.3% | 982 (1) | 52 / 3 |

By family (`SCALE` / `SCALE`+fb / `CB` / `CB`+fb / `CB`+fb eps 0.05): counter_var 20/20/20/20/20 of
20; right_only_shelf 0/14/11/23/27 of 31; shelf_var 0/0/0/1/1 of 15; narrow_shelf
0/0/0/0/1 of 5. `CB` + fallback beats `SCALE` + fallback on 10 scenes and loses on 0 (eps 0.05:
15 and 0); plain `CB` beats `SCALE` on 11 and loses on 0, but against `SCALE` + fallback it
is 7 wins and 10 losses: without the fallback `CB` is no better than the fallback alone on
RB-Y1. The fallback `MIN_ERROR` path is slow on this robot: 10-14% of ticks exceed 10 ms for
the fallback methods with or without the bend, and the base `SCALE` p99 already exceeds 10 ms
(13.75 ms), so the 10 ms target is not met on RB-Y1 and that is not caused by CB. Median time
to goal of the successful `CB` + fallback episodes is 2.6 s (eps 0.05: 3.0 s) against
0.7-0.8 s for `SCALE` (counter_var succeeds immediately for every method).

**Run-to-run variation on RB-Y1.** The paced RT run is not deterministic (thread timing moves
the commit tick). Against the pre-fix run of the same configuration, individual scenes flipped in both
directions (`CB`: 3 gained, 4 lost; `CB`+fb: 1 gained, 2 lost; eps 0.05: 5 gained, 1 lost, one
of the losses being shelf_var #5 through the guard), net 32 -> 31, 45 -> 44 and 45 -> 49. Read the RB-Y1 success counts as
**+-4 scenes**; the 49 of eps 0.05 is not evidence that it is better than the 44 of the default
preset. Franka successes did not change at all between the two runs.

![RB-Y1 success](assets/certified_bend/rby1_rt_success.png)
![RB-Y1 latency](assets/certified_bend/rby1_rt_latency.png)

Representative RB-Y1 episodes (right hand, synchronous search, `SCALE` grey, `SCALE`+fallback
blue, `CB`+fallback red; orange = bend active): `right_only_shelf` #4013 (`CB` + fallback
reaches the goal, `SCALE` + fallback stalls 25.7 cm away) and `shelf_var` #8, a dual-arm shelf
failure shown on purpose: both methods stall (34-36 cm from the goal) because only one task is bent.

![RB-Y1 right_only_shelf](assets/certified_bend/rby1_right_only_success.gif)
![RB-Y1 shelf_var](assets/certified_bend/rby1_shelf_var.gif)

**Clearance and relaxation on RB-Y1 (resolved, two defects).** All remaining violation ticks
(`< margin - 1 mm`) are stall-handler margin relaxation: narrow_shelf #2007 and #2018 (958-984
ticks, 27.0-28.7 mm) and, in this run, right_only_shelf #4043 with `CB` + fallback (267 ticks); the handler's current margin sits at 27 mm and
the relaxed-tick counter equals the violation counter + 2 for every row (the counter is now taken from
the live margin and cross-checked with `stall_handler_is_relaxed()`; both agree: 1920, 984,
1251). Two defects were found and fixed in this work:

1. *The unrelaxed 28.7 mm dip on shelf_var #5* (`CB` + fallback, epsilon 0.05; 336 ticks in 2 of
   6 reruns, no relaxation). Cause: the bend's detour steps are large (about 0.1 rad per tick) and
   the solver's collision rows are first-order, so a step can undershoot the margin by about
   `0.5 * L * theta^2` (about 1 mm here) when the nominal clearance is only 1-2 mm above the
   limit. The certificate's rollouts ran the same steps, so it certified them. Fix: every
   detour step (inside the rollouts and in the executed bend) is now checked exactly
   (`collision_distance_below`) and, if it would end below the margin and below the previous
   tick's clearance, backtracked by halving along the joint-space interpolation (6 halvings),
   else held (`guard_bend_step_clearance`). The guard is applied to detour steps only, so zero
   budget stays bit-identical to `SCALE`. Verified: 13 paced tries on #5 with minimum clearance
   >= 29.9 mm (before: 28.7 mm in 2 of 6); the paired success of #5 under eps 0.05 vanishes
   (its previous success had passed 1.3 mm inside the margin; it now fails at 30.0 mm clearance
   as the other presets do). Regression: `test_executed_bend_keeps_the_collision_margin`.
2. *`stall_handler_is_relaxed()` false while the margin read 0.027.* Cause: with
   `stall_recovery`, every `solve_position_step` re-registered the handler's **current (relaxed)
   margin** as its nominal margin, so the relaxation became permanent and the flag was always
   false. Fix: nominal is only re-registered while the handler is not relaxed
   (`kinematics_solver_position_step.cpp`, both call sites). Regression:
   `test/test_certified_bend_rby1_regression.py` (scene #2007: the flag equals "live margin below
   nominal" on every one of 300 ticks, > 100 relaxed ticks). The relaxation itself (floor 0.3 of
   nominal) is still designed behaviour and still produces the 27 mm clearances above.

**The 1.4 s tick (not reproduced; soak done).** One 1423 ms tick occurred once in 71 000 `CB` +
fallback RB-Y1 ticks (shelf_var #43, tick 748, no bend commit or abort at that tick). Audit of
the control-thread path in this configuration found no wait on workers or rollouts (the
only join is the solver destructor), and the search runs on detached worker threads with
per-worker mutexes that the control thread does not take while a rollout runs; the
`MIN_ERROR` retry and stall-handler relaxation paths run on the control thread but are bounded. Soak
(`rby1_soak43`: 30 consecutive paced 10 s episodes of #43, `CB` + fallback RT, 30 000 ticks, 55
bend commits, 0/30 successes as for all presets): p50 6.10 ms, p99 15.5 ms, p99.9 27.7 ms, **max
62.7 ms**, two ticks above 50 ms (54 and 63 ms), none above 100 ms. The full rerun of 71 scenes x
3 `CB` methods (213 000 ticks) had four ticks of 97-154 ms (#23, #43, #4008, #4015). Of the 10 ticks above 50 ms
in the soak and the rerun, 8 had status `COLLISION_VIOLATED` and 7 had a search pending. So the
1.4 s tick is **not reproduced** (30 soak episodes, 5 earlier reruns and 213 000 further ticks,
none above 160 ms). The observed tail (50-150 ms, mostly on `COLLISION_VIOLATED` ticks, i.e. the
solver's infeasible-step path, with 7 workers sharing 8 cores while a search is pending) is
already present in `SCALE` + fallback (64 ms) and looks like the RB-Y1 base-step cost under load,
not a wait. The 1.4 s event is most likely scheduler or memory pressure on the shared box, but
that is a hypothesis: no code cause was found, and one occurrence in the roughly 314 000 ticks
run so far is not excluded. Real-time claims on RB-Y1 should not be made.

Frozen claims, checked: (1) `CB` + fallback beats `SCALE` and `SCALE` + fallback on the fresh
Franka set: yes (58 vs 43 and 48). (2) no more hard violations than `SCALE`: Franka yes (0 = 0);
RB-Y1: equal in kind (all remaining violation ticks are the stall handler's designed
relaxation; the non-relaxation dip is fixed). (3) tick latency near `SCALE` and nudge tick <
10 ms: Franka yes; RB-Y1 nudge yes (3.5 ms), tick latency not (base step).


## 11. Open items before this is more than experimental

- Dual-arm whole-body stalls: only a single task is bent; `shelf_var` and `narrow_shelf`
  stay near 0 (probe: reachable in at least 6/15 shelf_var, no path found for narrow_shelf).
- One 1.4 s tick in an earlier RT RB-Y1 run was not reproduced (30-episode soak, max 62.7 ms); cause unknown.
- Stall-handler relaxation to 0.3 of nominal is designed behaviour but yields 27 mm clearances on narrow_shelf.
- RB-Y1 RT success counts vary by about +-4 scenes between identical runs (thread timing).
- `primary_allow_min_error_fallback` is sticky on the task.
- RB-Y1 results are on scenes used earlier for design diagnosis; no fresh RB-Y1 set exists.
- Franka fresh set has 61 scenes (low_shelf 1); the new-family evidence is 26 scenes.
- Latency is measured on a shared machine, not guaranteed; RB-Y1 misses 10 ms for `SCALE` alone.
- Bends commit 0.3 s plus search time late; goal changes cancel the search and reset the budget.

## Future directions: a precomputed world model

The online certificate costs hundreds of milliseconds because it replays the
real solver. Replacing it with precomputed or learned structure could cut that,
but all of the options below trade away something the certificate gives today:
a statement about the actual solver, in the actual scene, that holds for the
committed detour. A cheap verify step has to stay.

| Idea | Replaces | Expected latency | Failure modes | First prototype |
|---|---|---|---|---|
| Detour library keyed by a stall signature (obstacle class, tool pose relative to the surface, goal side), built offline, retrieved at stall time (the DHB-XR-style retrieval pattern) | candidate generation and most of the search | retrieval in microseconds, then one verify rollout (about one candidate, 10-100 ms) | distribution shift to new geometry; stale entries in dynamic scenes; a wrong key retrieves a plausible but failing detour | cache of winning plans keyed by a coarse signature; measure hit rate and success on held-out scenes |
| Learned ranker over candidates | order of candidates, so the first acceptable one stops the search | search cost drops roughly with the rank of the first success | a bad ranker is only slow, not unsafe, because rollouts still verify; early stop already cost 3/79 | rank by features of stall pose and goal; evaluate in ranked order |
| Learned certificate (predict recovery success and regression integral) | the rollouts for ruling plans out | one network call per plan | optimistic errors commit bad bends; the guarantee is lost unless the monitor and a verify rollout stay | train on rollout outcomes from the benchmark |
| Precomputed signed distance fields and reachability maps | collision queries inside rollouts | faster steps, not fewer | resolution versus the 0.03 m margin; rebuild on every obstacle move | only after profiling shows distance queries dominate (not yet profiled) |
| Cached rollout warm starts | the start-up of each rollout | small constant factor | stale state after any configuration change | low value; rollouts already start from the main snapshot |
| GPU-batched learned dynamics | sequential rollouts | one batched forward pass | needs a surrogate for the collision-constrained `SCALE` step that does not exist; no GPU on the dev box | not worth starting before a surrogate exists |

Prototype result (negative). A global plan prior learned on the tuning set
(plan indices 13, 3, 11, 7, 1 first) plus a first-certified cutoff
(`set_certified_bend_plan_priority`, `set_certified_bend_accept_first`) cut the
search from 1930 to 292 rollout steps and still reached 79/79 on the tuning set,
but only 94/124 held-out (low shelf 3/16 against 16/16 for the exhaustive
search) and doubled the committed bends: plan indices encode geometry-dependent
detours, so the prior memorised the tuning scenes. Exact pruning alone is safe
but saves only 13% of rollout steps (stuck rollouts never accumulate regression).

Critical read. The tuning-set results show success depends on fidelity of the
rollout, so any surrogate must be judged against held-out scenes, not the 79
tuning scenes. The cheapest first prototype is the detour cache plus a verify
rollout, because it needs no training and its failure is measurable as hit rate
and verify failures.
