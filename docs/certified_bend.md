# Certified Bend (experimental)

!!! warning "Experimental"
    `TaskSolveMode.CERTIFIED_BEND` is an experimental, CPU-only
    `solve_position_step()` feature. Its API, defaults and heuristics may change.
    It is off by default (`primary_solve_mode` stays `SCALE`) and nothing enables it
    implicitly. The evidence is Franka shelf/wall corner scenes and one RB-Y1 whole-body
    benchmark; see [Known issues](certified_bend_known_issues.md) before relying on it.

`SCALE` never lets the primary task's error grow, so a frame task can stall at a
corner: under a shelf, behind a wall, or against any obstacle that the straight
path to the goal runs into. `CERTIFIED_BEND` lets the primary position error grow
for a short time, within an explicit budget, but only when a short rollout shows
that doing so pays back.

## Behavior

Every velocity solve is exactly `SCALE`. The bend layer sits around
`solve_position_step()`:

1. **Stall detection.** It tracks the frame's position error toward the current
   goal. If the error improves by less than 1 mm over 20 ticks while still above
   1 cm, a search starts.
2. **Certificate.** From the post-step state, it rolls out the direct continuation
   plus up to 14 candidate detours, one after another, for `bend_horizon`
   seconds each. Each candidate is a waypoint sequence ending at the goal: a
   waypoint along the away-from-goal direction or a world axis, optionally
   followed by a second waypoint offset from the goal. Waypoints stay inside the
   ball of radius `anchor + 0.9 * bend_epsilon` around the goal. A rollout is
   rejected if the error rises more than `bend_epsilon` above the stall anchor,
   is still above the anchor after `bend_duration`, uses more than the
   remaining `bend_total_budget`, or hits a collision violation. Candidates are
   ranked lexicographically by (certified, final 1 cm error band, regression
   integral, steps). A candidate is certified only if it ends in a strictly
   better band than the anchor.
3. **Commit with hysteresis.** The best certified detour is committed only if it
   beats the direct continuation. It is then executed for at most the number of
   steps it was certified for (`certified_time`); after that, or once it is back
   on the goal (error at or below the anchor), control returns to plain `SCALE`.
   An uncertified tail is never executed. Otherwise it is held until it is aborted. After a search or an abort,
   a 20-tick cooldown applies before the next search; it doubles after each search that certifies nothing (up to 16x).
4. **Runtime monitor.** Each executed bend step is checked against live budget
   values. If a step would exceed `bend_epsilon`, `bend_duration` or
   `bend_total_budget`, it is discarded and the tick is re-solved as plain
   `SCALE` toward the goal (`certified_bend_aborted`,
   `certified_bend_abort_reason` = `"epsilon"`, `"duration"` or `"budget"`).

Only the primary task's target position is bent; its orientation target is kept.
Joint limits, collision distance and CoM / capture-point constraints come from
the unchanged solver on every step, so they are never relaxed. All four budget
fields must be positive to enable bending. With any zero budget the mode is
exactly `SCALE`, bit for bit. The budget resets when the goal position changes
(by more than 1e-9 m), so the mode is inert under a continuously streaming goal;
the budget is kept per task, so alternating the bent task of a multi-target call
does not refill it.

The options passed in `PositionStepOptions` are per call: after the call the task's
own mode and budget are restored, so a `CERTIFIED_BEND` call followed by `SCALE`
calls behaves as plain `SCALE`. Set `task.solve_mode` to keep the mode on the task.

## Usage

```python
options = eik.PositionStepOptions()
options.primary_solve_mode = eik.TaskSolveMode.CERTIFIED_BEND
options.bend_epsilon = 0.25       # m above the stall anchor
options.bend_duration = 2.5       # s above the anchor per bend
options.bend_total_budget = 0.6   # m*s regression integral per goal
options.bend_horizon = 1.5        # s certificate rollout horizon

result = solver.solve_position_step(q, target, "ee_task", options)
result.certified_bend_active, result.certified_bend_delta
```

The budget can also be set per task (`task.solve_mode`, `task.bend_epsilon`,
`task.bend_duration`, `task.bend_total_budget`, `task.bend_horizon`). As with
`primary_solve_mode`, the option values are copied onto the active step target
task.

| Diagnostic | Meaning |
|---|---|
| `certified_bend_enabled` | The bend layer ran for this step |
| `certified_bend_active` | This step executed a committed bend |
| `certified_bend_delta` | Error rise above the anchor (m) |
| `certified_bend_certificate_ok` | A detour was certified and committed this step |
| `certified_bend_aborted` / `certified_bend_abort_reason` | The monitor aborted the bend this step |
| `certified_bend_candidates_evaluated` | Rollouts run this step |
| `certified_bend_budget_used` | Regression integral consumed toward this goal (m·s) |

Solver accessors mirror the elastic band: `certified_bend_enabled()`,
`certified_bend_max_delta()`, `certified_bend_is_expanded()`,
`certified_bend_budget_used()` and `reset_certified_bend()`.

## Real-time configuration and the fallback preset

Searches can run on worker threads without ever blocking the control thread:

```python
solver.set_certified_bend_workers([make_worker_solver() for _ in range(7)])
solver.configure_certified_bend(
    1.0,    # rollout_dt_scale
    30,     # commit_delay_ticks (0.3 s at 100 Hz)
    False,  # early_stop
    True,   # parallel (threads)
    0,      # max_candidates (0 = all)
    True,   # rollout_stall_recovery
    True,   # nonblocking_commit: never joins unfinished rollouts
)
```

A goal change or solver destruction cancels pending rollouts with a flag; it does not
wait for them. The commit tick then depends on wall-clock timing (not bit-reproducible),
and a stale search (end-effector moved more than 5 mm or any joint drifted more than
0.02 rad since launch) is discarded.

Preset ("CB + MIN_ERROR fallback", not the library default):

```python
options.primary_solve_mode = eik.TaskSolveMode.CERTIFIED_BEND
options.primary_allow_min_error_fallback = True   # sticky on the task, see known issues
```

On the 124-scene Franka set it solved 121 against 115 for plain `CERTIFIED_BEND`; on
the fresh frozen Franka set the two are tied (58/61 each, `SCALE` 43, `SCALE` + fallback 48);
on RB-Y1 (10 s episodes, real-time config, 71 scenes not held out) it solved 44/71 against 31 for plain
`CERTIFIED_BEND` and 34 for `SCALE` + fallback (repeat runs differ by about +-4 scenes). Treat it as a documented starting point for
experiments.

![Fresh Franka success](assets/certified_bend/franka_fresh_success.png)
![RB-Y1 success](assets/certified_bend/rby1_rt_success.png)

![Franka yawed_wall: SCALE stalls, CERTIFIED_BEND reaches the goal](assets/certified_bend/franka_yawed_wall_success.gif)
![RB-Y1 right_only_shelf](assets/certified_bend/rby1_right_only_success.gif)

## Limitations

See [Known issues](certified_bend_known_issues.md) for status, evidence and next steps.


- Only `solve_position_step()` bends. `solve_velocity()` and `solve_position()`
  treat the mode as `SCALE`, and the acceleration solver rejects it.
- Only one FrameTask target is bent per step. In a multi-target call the task
  being bent is kept while it is off its goal; otherwise the eligible target
  with the largest remaining position error is chosen. Two arms stalled at once
  are not searched jointly.
- By default rollouts run sequentially, so a search tick costs up to
  `(1 + candidates) * bend_horizon / dt` position steps (seconds on RB-Y1). Use the
  real-time configuration above to remove the spike; with 7 worker threads, a 0.3 s
  commit delay and non-blocking commit the Franka tick stayed near `SCALE` (known issues,
  section 10). This is measured on an otherwise idle shared machine, not a hard
  guarantee, and the RB-Y1 base step alone exceeds 10 ms at p99. Search results
  arrive late (about 0.3 s plus search time), so bends commit later than in the
  synchronous mode.
- Every detour step (in the rollouts and in the executed bend) is checked against the
  exact collision margin and backtracked or held if it would end below it, because the
  solver's collision rows are first-order and large bend steps can undershoot by about 1 mm.
  The stall handler's margin relaxation (a separate, pre-existing feature) can still hold
  the arm at 27 mm of a 30 mm margin.
- Candidate detours are Cartesian waypoints with fixed heuristics: 1 mm / 20-tick
  stall test, 1 cm bands, 2 cm waypoint tolerance.

`scripts/benchmark_certified_bend.py` compares the mode with `SCALE`,
`SCALE_ELASTIC` and the MIN_ERROR fallback on Franka shelf and wall corner scenes.

The certificate can run on worker threads (`set_certified_bend_workers`) and be committed
asynchronously (`configure_certified_bend`, `commit_delay_ticks`, `nonblocking_commit`);
see the latency section of the known issues for what this does and does not achieve.
