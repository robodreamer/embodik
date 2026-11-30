# Certified Bend (experimental)

!!! warning "Experimental"
    `TaskSolveMode.CERTIFIED_BEND` is an experimental, CPU-only
    `solve_position_step()` feature. Its API, defaults and heuristics may change.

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
   beats the direct continuation. It is then held until it finishes (back on the
   goal, error at or below the anchor) or is aborted. After a search or an abort,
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
exactly `SCALE`, bit for bit. The budget resets when the goal position changes.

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

## Limitations

See [Known issues](certified_bend_known_issues.md) for status, evidence and next steps.


- Only `solve_position_step()` bends. `solve_velocity()` and `solve_position()`
  treat the mode as `SCALE`, and the acceleration solver rejects it.
- Only one FrameTask target is bent per step. In a multi-target call the task
  being bent is kept while it is off its goal; otherwise the eligible target
  with the largest remaining position error is chosen. Two arms stalled at once
  are not searched jointly.
- By default rollouts run sequentially, so a search tick costs up to
  `(1 + candidates) * bend_horizon / dt` position steps. Expect a latency spike
  on the tick where a search runs, unless worker threads and an async commit
  delay are configured (measured: p99.9 about 9 ms with 7 threads and a 1 s delay;
  not a hard guarantee).
- Candidate detours are Cartesian waypoints with fixed heuristics: 1 mm / 20-tick
  stall test, 1 cm bands, 2 cm waypoint tolerance.

`scripts/benchmark_certified_bend.py` compares the mode with `SCALE`,
`SCALE_ELASTIC` and the MIN_ERROR fallback on Franka shelf and wall corner scenes.

The certificate can run on worker threads (`set_certified_bend_workers`) and be committed
asynchronously (`configure_certified_bend`, `commit_delay_ticks`, `nonblocking_commit`);
see the latency section of the known issues for what this does and does not achieve.
