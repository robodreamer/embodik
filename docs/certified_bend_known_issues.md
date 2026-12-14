# Certified Bend: known issues and open questions

Status of `TaskSolveMode.CERTIFIED_BEND` (experimental). Every entry has a
status and a proposed next-iteration fix. Numbers come from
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
- **Status.** Per-tick bound met on 12 scenes (max 6.4 ms); 79-scene success with
  the 0.3 s non-blocking configuration is still to be measured.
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

- **Status.** Closed for the Franka families above; RB-Y1 below.

## 5. Scope: position-only, one FrameTask

- Only `solve_position_step()` bends. `solve_velocity()` and `solve_position()`
  treat the mode as `SCALE`.
- One FrameTask target of a multi-target call is bent (the current bend task while
  it is off its goal, otherwise the eligible target with the largest remaining
  error); other targets run plain `SCALE`. Earlier versions bent the first
  listed target, which left RB-Y1 right-hand-only stalls open (see section 7). The detour is a Cartesian position waypoint path;
  orientation is not bent.
- Two tasks stalled at the same time are bent one after the other, not jointly.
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
| Held-out, per-tick joint disturbance std 2 mrad (`--noise 0.002`) | 2 / 11 / 1 | budget 5, duration 5, epsilon 3 |
| RB-Y1 (two tasks, whole body), no disturbance | 1 / n.a. / 2 (CB+MINERR_fb: 4) | not recorded |

Deterministic abort scene: `python scripts/benchmark_certified_bend_suite.py run
--scenes <heldout scenes.json> --out out --noise 0.002 --methods CB_tight --idx 35`
(low_shelf #35): one `epsilon` abort, then the plain SCALE step and a later re-search
reach the goal (success, min clearance 17.7 mm because the injected noise itself
pushes the tool into the margin, SCALE has the same dips). At 10 mrad per tick
everything fails (SCALE 3/124), so that level is not informative.

- **Status.** Abort path exercised and recovers (low_shelf #35 aborts and still
  succeeds); no evidence yet of a failure caused by an abort. The goal-change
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
- `shelf_var` and `narrow_shelf` are 0 for every method except CB+fallback (2/15).
  Both hands are stuck symmetrically 0.3 m short with the hand over the board; the
  detour must retract toward the torso and re-enter under the board, and a manual
  three-waypoint dual-hand detour with plain SCALE also reached 0/15. These scenes
  are probably not start-to-goal connected for a Cartesian tip detour (the oracle
  only proves the goal pose exists, not a path from the ready pose). Do not read
  them as evidence for or against CB; a connectivity check is missing.
- Bending one task is a limit for symmetric dual-arm stalls: only one hand's
  target is bent per step while the other hand keeps pushing into the board.
- Composing CB with the MIN_ERROR fallback (the certificate rolls out with the same
  options) gives 42/71, +13 over the best baseline. This was run once on RB-Y1 with
  no tuning; it has not been run on held-out Franka and is exploratory.
- The bend-task selection now picks the eligible task with the largest remaining
  error (kept while off goal); before it bent the first listed task and CB got 0/9 on
  `right_only_shelf` in the first (void) RB-Y1 run.

### Clearance "violations" on RB-Y1 (354-379 ticks, 3 mm under the floor)

Not a bug in collision handling and not caused by CB. The benchmark enables the
solver stall handler (`enable_stall_handler(margin)`), which relaxes the collision
margin of a stalled solver (down to `floor_fraction` of nominal, restoring at
0.5 % per step). In narrow_shelf #2007 SCALE stalls at tick 46, the handler relaxes
the margin on the ceiling pairs to 27 mm (the per-pair floor reads 0.027) and the arm
settles at 27.6 mm. With the stall handler off (`disable_stall_handler()` and
`stall_recovery = False`) the same scene holds 30.0 mm for all 400 ticks. SCALE_ELASTIC and
MIN_ERROR do not enter that path, which is why they show 0. The benchmark threshold
(margin - 2 mm) is stricter than the handler's designed relaxation, so those ticks are
counted. It is the one scene that produces these ticks; nothing came closer than 27 mm.
Caveat found while diagnosing: calling `evaluate_min_collision_distance` on the *stepping*
solver changes later steps in that scene (final error 0.340 instead of 0.336), so the
benchmarks query a second solver. That side effect is not understood and should be
looked at separately.

### RB-Y1 latency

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
