# Release scope

## 0.26.0

0.26.0 adds an additive convenience layer, `embodik.easy`, with top-level
`embodik.IK`, `embodik.load_robot`, and `embodik.pose`. Existing solver
classes, signatures and defaults are unchanged. `IK(..., backend="cpu"|"gpu")`
defaults to CPU; `backend="gpu"` uses the same fluent API and fails closed
when CUDA or GPU WBC support is missing. It never falls back to the CPU
solver. See [Convenience API](api/easy.md).

This release also adds four convenience-API examples
(`11_viser_gizmo_quickstart.py`, `12_mujoco_teleop_loop.py`,
`13_gpu_batched_relative_frames.py`, `14_collision_certified_bend.py`) and a
migration table for mink / pink / pyroki / placo in
[Migration](migration.md).

Experimental, opt-in `CERTIFIED_BEND` extensions stay off by default:
`CertifiedBendCandidateSet.PORTFOLIO`,
`configure_certified_bend_recurrence` (observation only), and
`configure_certified_bend_all_rejected_alarm` (log-only). Defaults remain
bit-identical to 0.25.0. The core solver and robot-model Python bindings
release the GIL during C++ compute. See
[Certified Bend: portfolio, recurrence detector and all-rejected alarm](certified_bend_portfolio.md).

The experimental GPU WBC solvers also accept optional per-frame reference
frames (`frame_reference_names` and `secondary_frame_reference_names`,
defaulting to `None`) on `GpuWbcMultiFrameSolver`,
`GpuWbcFloatingMultiFrameSolver`, and `DeviceResidentMultiFramePoseSolver`,
matching CPU `KinematicsSolver.add_relative_frame_task` pose-error and
relative-Jacobian conventions. See [GPU solvers](gpu_solvers.md).

The 0.25.0 scope below still applies unless stated above.

## 0.25.0

0.25.0 adds the experimental, opt-in `TaskSolveMode.CERTIFIED_BEND` for
`solve_position_step()`. `SCALE` remains the default and nothing enables the new
mode implicitly. It is CPU only and has been evaluated in simulation only (Franka
shelf and wall scenes and RB-Y1 whole-body scenes); no hardware run is part of this
release, and no real-time claim is made for RB-Y1. See [Certified Bend](certified_bend.md)
and [its validation and limitations](certified_bend_known_issues.md).

This release also changes behavior for existing callers in two ways, both listed
under Fixed in the changelog: the stall handler keeps its configured nominal
collision margin for `stall_recovery=True` callers (`stall_recovery` defaults to
`False`), and `PositionStepOptions.primary_allow_min_error_fallback` applies to one
call only. The acceleration solver now rejects an active task in
`CERTIFIED_BEND` mode with `INVALID_INPUT`.

The 0.24.0 scope below still applies unless stated above.

## 0.24.0

0.24.0 is a numerical-library foundation release: constrained velocity IK
reliability fixes, standalone CPU optimization interfaces, explicit diagnostics,
and low-overhead introspection. It is not a completed hardware whole-body
controller or a universal recovery guarantee.

## Included contracts

| Area | Release scope |
|---|---|
| Default CPU IK | Existing velocity-level API remains the default; documented task and constraint semantics apply |
| Standalone optimization | Experimental dense CPU LS and positive-definite QP interfaces, including their documented unsupported cases and numerical statuses |
| Backend discovery | Native numerical handles and immutable capability metadata only; existing dispatch/defaults are unchanged |
| Collision introspection | Fresh floor metadata without geometric evaluation; exact distance and physical validation APIs remain separate |
| Acceleration API | Experimental, opt-in fixed-base per-step acceleration solving/validation, with the constraints and exclusions in its guide |
| GPU WBC | Experimental, opt-in implementations and model/device scope documented in the GPU guide; separate from standalone CPU math |

Native C++ interfaces/layouts changed from 0.23.2. Rebuild native applications,
core and bindings together using matching headers. Do not mix binaries from
different releases.

## Explicitly unqualified or deferred

- General recovery after sustained saturation, large out-of-reach target returns,
  or arbitrary changes of both end-effector tasks.
- Complete goal-preserving stopping, automatic re-command continuity and natural
  interactive behavior for every acceleration/controller profile.
- Hard 100 Hz control or sub-millisecond complete WBC-loop latency. A nominal dt,
  fast numerical call or aggregate batch throughput is not a wall-clock guarantee.
- Dynamic contact-force/friction-cone control and hardware-ready acceleration WBC
  beyond the documented fixed-base numerical/kinematic constraints.
- ElastiQP/OSQP/Clarabel provider integration, persistent backend workspaces,
  Frax/FRDV reference adapters and new alternative control engines.

These are deferred capabilities, not passed release gates. A fail-closed local
rejection is not proof that no global trajectory exists. A successful numerical
solve is not a complete motion or hardware execution certificate. Applications
retain responsibility for actual-state ownership, stopping/admission policy and
actuator execution within their supported scope.

The [robustness goals](solver_robustness.md) and visual/usability criteria remain
in force when qualifying a profile. This release does not claim a complete
interactive-usability pass for unqualified profiles. Optional experimental paths
remain explicit and do not replace the default CPU API.

## Guides

- [Standalone optimization](optimization.md)
- [Backend discovery](backends.md)
- [Acceleration solver](acceleration_solver.md)
- [GPU solvers](gpu_solvers.md)
- [Collision constraints](collision_constraints.md)
