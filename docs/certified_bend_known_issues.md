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

## 3. Latency: the certificate is not yet hard real-time

Measured on 12 stall scenes (7200 ticks), one process, async runs paced at
100 Hz, 8-core CPU:

| Configuration | Success | p50 ms | p99 ms | p99.9 ms | max ms | ticks over 10 ms |
|---|---|---|---|---|---|---|
| sequential, sync | 12/12 | 0.21 | 5.66 | 1612.7 | 3651 | 18 |
| 4 threads, sync join | 12/12 | 0.23 | 5.86 | 651.5 | 1482 | 18 |
| 7 threads, sync join | 12/12 | 0.20 | 5.93 | 569.2 | 937 | 18 |
| 4 threads, async, delay 30 | 12/12 | 0.48 | 5.95 | 381.8 | 1112 | 17 |
| 7 threads, async, delay 30 | 12/12 | 0.51 | 6.23 | 286.1 | 666 | 16 |
| 7 threads, async, delay 60 | 12/12 | 0.60 | 7.01 | 9.8 | 456 | 7 |
| 7 threads, async, delay 100 | 12/12 | 0.71 | 6.56 | 9.1 | 1110 (one tick) | 4 |
| 7 threads, async, delay 150 | 9/12 | 0.83 | 5.68 | 7.8 | 12.1 | 2 |

- **Thread speedup is modest.** Median search 1440 ms (sequential) to 640 ms
  (4 threads) to 485 ms (7 threads), 2.3x and 3x. The critical path is the
  longest single rollout; collision-stall steps inside a rollout cost about
  4-5 ms each, and the plans are not balanced.
- **Commit delay costs success.** Tuning set, async commit: delay 0/20/60 all
  79/79; delay 100 78/79; delay 150 76/79; delay 200 74/79. While the search
  runs, `SCALE` keeps stepping in the stall.
- **Residual over-10 ms ticks.** The p99 of about 6 ms is the `SCALE`
  collision-stall step itself, not the certificate. At delay 100 four ticks
  went over 10 ms (10.1-14 ms), and a blocking join at the commit tick took up
  to 71 ms when the search finished right at the deadline.
- **Unexplained spike.** One 1110 ms tick (scene 172, tick 213, delay 100) had
  no recorded search time and did not reproduce in three reruns. Probably OS
  scheduling, unproven.
- **Mitigation added.** `configure_certified_bend(..., nonblocking_commit=True)`
  never joins unfinished rollouts; the commit slips to the first tick on which
  they are done. This gives a hard per-tick bound for the join, at the price that
  the commit tick depends on wall-clock timing (not reproducible bit for bit).
  Threaded and inline results are identical when the commit tick is fixed.
- **Status.** Real-time p99.9 is about 9 ms only with 7 threads and a 0.6-1.0 s
  delay. Not a hard guarantee.
- **Next.** Balance plans across threads by cost, cache or share rollout prefixes
  (the first phase of many plans is identical), cut per-step cost inside rollouts
  (a stall-step fast path), and rank candidates so the certificate can stop at
  the first acceptable one. Early stop on the final waypoint alone cost success
  (76/79).

## 4. The tuning set was also the evaluation set

The heuristics (candidate generator, 1 mm / 20-tick stall test, 1 cm bands,
2 cm waypoint tolerance, budget 0.25 m / 2.5 s / 0.6 m·s / 1.5 s) were tuned on
the same 79 scenes the 79/79 result comes from. That figure is a tuning-set
number. Held-out scenes (new seeds, new shelf and wall geometry, narrow
openings, obstacles near the goal, varied start poses) are reported in the
held-out evaluation with the heuristics frozen first.

- **Status.** Being closed by the held-out evaluation.

## 5. Scope: position-only, one FrameTask

- Only `solve_position_step()` bends. `solve_velocity()` and `solve_position()`
  treat the mode as `SCALE`.
- Only the first eligible FrameTask target of a multi-target call is bent; other
  targets run plain `SCALE`. The detour is a Cartesian position waypoint path;
  orientation is not bent.
- A dual-arm or whole-body stall where the blocked task is not the first target
  is therefore not covered.
- **Status.** Open. RB-Y1 evaluation reports what the single-task scope covers.
- **Next.** Choose the stalled task by its own error history, then extend to a
  joint search over two tasks only if the RB-Y1 evaluation shows single-task
  bending leaves most dual-arm stalls open.

## 6. The abort path is barely exercised

The monitor aborts on budget or epsilon violations and is covered by unit tests
(`budget` and `epsilon` reasons). The corner benchmark produced 0 aborts on 79
scenes, so no benchmark evidence yet that aborts recover cleanly under a moving
goal or a tight budget.

- **Status.** Open; stress scenes (moving goal, tight budgets) are part of the
  full benchmark.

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

Critical read. The tuning-set results show success depends on fidelity of the
rollout, so any surrogate must be judged against held-out scenes, not the 79
tuning scenes. The cheapest first prototype is the detour cache plus a verify
rollout, because it needs no training and its failure is measurable as hit rate
and verify failures.
