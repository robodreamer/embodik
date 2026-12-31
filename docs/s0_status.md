# Structured feasibility and safety report

`StepResult.report()` returns an `S0Status` built from fields the solver
already produces. Solver defaults and `IK.step` acceptance are unchanged.

A successful solve is **not** a motion or hardware certificate. See
[Release scope](release_scope.md).

## Fields

| Field | Meaning |
| --- | --- |
| `status` | Solver status name (`SUCCESS`, `NO_PROGRESS`, `INFEASIBLE`, ...) |
| `accepted` | Whether `IK.step` accepted the configuration |
| `reason` | Typed code: `tracked`, `clipped`, `infeasible`, `stalled`, ... |
| `chunk_status` | Per-chunk summary: `tracked`, `clipped`, `infeasible`, or `stalled` |
| `residuals` | Per-task `pos_m`, `rot_rad`, and `task_error` when available |
| `saturated_joints` | Joint names at velocity limits |
| `limits_applied` | Whether limits were enforced |
| `min_collision_distance_m` | From `evaluate_min_collision_distance`, or `null` |
| `active_constraint` | `collision` only when avoidance is configured and clearance is at or below the configured minimum; otherwise `joint_limits` or `null` |
| `residuals` | `task_error` is per task. `pos_m` and `rot_rad` are the solver's primary pose errors and are attached to the first reported task |
| `solve_ms` | Step solve time |
| `schema_version` | Report schema version (`1`) |

## Usage

```python
result = ik.step(q, targets)
rep = result.report()
payload = rep.to_dict()
```

`S0EventQueue` records edge-triggered events when `chunk_status` or `reason`
changes. `drain()` returns every queued event.

## Example

```bash
pixi run python examples/17_s0_status_report.py --steps 12
```
