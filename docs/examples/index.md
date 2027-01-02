# Examples

Example code and tutorials for EmbodiK.

!!! tip "Not sure where to start?"
    New to the API → [Quickstart](../quickstart.md), [Basic IK](basic_ik.md),
    and the [Viser gizmo quickstart](viser_gizmo_quickstart.md).
    Coming from mink, pink, pyroki, or placo → [Migration table](../migration.md).
    Teleop stalls or weak tracking → [Solver Robustness & Recovery](../solver_robustness.md).
    Collision latency or safety → [Collision Constraints & Tuning](../collision_constraints.md).
    Full guide map → [Guides overview](../guides/index.md).

## 🧭 Core Guides

- [Basic IK Example](basic_ik.md) — Minimal `solve_position_step()` IK bring-up
- [Multi-Task Multi-Constraints IK Example](multi_task_ik.md) — Hierarchical tasks with CoM support-polygon constraint
- [Collision-Aware IK Example](collision_aware_ik.md) — Self-collision avoidance with velocity-damper constraints
- [CoM Constraint Example Overview](com_constraint_ik.md) — Support-polygon inequality constraints and visualization
- [Dual-Arm ECTS Example Overview](dual_arm_ects.md) — Coordinated bimanual control modes and constraints

## ⭐ Highlighted Scripts

These are the public examples that are kept closest to release quality and are
the best starting points for users.

- [`01_basic_ik_simple.py`](basic_ik.md) — Minimal fixed-base IK loop with velocity/acceleration solver selection
- [`02_collision_aware_IK.py`](collision_aware_ik.md) — Collision-aware IK with velocity/acceleration solver selection and optional GPU mode
- [`03_teleop_ik.py`](teleop_ik.md) — Minimal teleop input adapter into EmbodiK IK
- [`04_com_constraint_example.py`](com_constraint_ik.md) — Visual Panda CoM, momentum, capture-point, and velocity-ZMP support demo
- [`05_dual_arm_ects.py`](dual_arm_ects.md) — Dual-arm ECTS/Orthogonal coordination with collision handling
- [`06_bimanual_whole_body_ik.py`](bimanual_whole_body_ik.md) — Bimanual whole-body teleop for AI Worker and RB-Y1 with opt-in centroidal support, collision handling, adaptive tuning, and optional Seer input
- [`07_unitree_g1_retargeting_ik.py`](unitree_g1_retargeting_ik.md) — Unitree G1 retargeting IK with palm/foot/pelvis targets, CoM visualization, and optional self-collision constraints
- [`08_spot_full_body_ik_viser.py`](spot_full_body_ik.md) — Spot full-body IK in regular Viser with arm+torso, torso-only, full-body, and two-stage modes
- [`09_spot_locomanip_mjviser.py`](spot_locomanip_mjviser.md) — Spot locomanipulation ONNX policy rollout in MuJoCo through mjviser
- [`10_parallel_trajectory_tracking.py`](parallel_trajectory_tracking.md) — Model-derived Newton/Warp WBC over independently targeted Panda, AI Worker, or G1 worlds
- [`11_viser_gizmo_quickstart.py`](viser_gizmo_quickstart.md) — Concise Panda Viser gizmo loop on `embodik.easy`, with `--bimanual` and `--headless --steps N`
- [`12_mujoco_teleop_loop.py`](mujoco_teleop_loop.md) — MuJoCo streaming-target IK loop on `load_robot` / `IK` / `pose` (`mujoco` optional)
- [`13_gpu_batched_relative_frames.py`](gpu_batched_relative_frames.md) — Headless G1 GPU batch on `IK(..., backend="gpu")` with torso-relative wrists; CUDA required, no CPU fallback
- [`14_collision_certified_bend.py`](collision_certified_bend.md) — Collision avoidance plus opt-in `.certified_bend()` acceptance and rejection on CPU
- [`15_action_space_adapter.py`](action_space_adapter.md) — Decode absolute and delta EE actions into `IK.step` targets
- [`16_setpoint_chunk_stream.py`](setpoint_chunk_stream.md) — Replay timestamped setpoint chunks through the IK control loop
- [`17_s0_status_report.py`](s0_status_report.md) — Print structured S0Status JSON from a Panda IK loop
- [`18_tick_logger.py`](tick_logger.md) — Write versioned JSONL ticks from a Panda IK loop
- [`19_task_spec.py`](task_spec.md) — Build a Panda IK loop from a JSON TaskSpec
- [`20_agent_tools.py`](agent_tools.md) — Call dry-run agent tools and print JSON
- [`21_retarget_clip_loader.py`](retarget_clip_loader.md) — Load a recorded G1 clip into mapped frame targets
- [`22_ros2_ik_bridge.py`](ros2_ik_bridge.md) — Optional ROS 2 IK bridge. Default JointState topic is the preview topic `embodik/joint_preview`; command publishing is opt-in. `--dry-run` needs no ROS 2

Highlighted interactive examples use a shared solver runtime policy so example
code stays focused on tasks, targets, and visualization while robust constraint
handling remains in C++.
Viser examples share the same default browser endpoint,
`http://localhost:8080`; pass `--port` when running multiple viewers at once.

## Acceleration Compatibility

Velocity remains the default solver for all IK examples. Acceleration is
selectable only where the script owns explicit `q`, `dq`, and `dt` state,
translates every active task and constraint, and can fail closed when the model
or policy is unsupported. A fixed-base model alone does not make a velocity
example acceleration-compatible. The acceleration-limit option on
`KinematicsSolver` only bounds changes in velocity output; it does not switch
the application to `AccelerationSolver`.

| Script | Acceleration status | Reason |
| --- | --- | --- |
| `01_basic_ik_simple.py` | Selectable | Fixed-base scalar joints with explicit acceleration state and task references. |
| `02_collision_aware_IK.py` | Selectable | Adds explicit state ownership and a fail-closed sampled velocity-collision adapter. |
| `03_teleop_ik.py` | Velocity-only | The teleop backend owns velocity position-step and reset policy; no acceleration adapter is implemented. |
| `04_com_constraint_example.py` | Velocity-only | Owns explicit `dq` for position-step momentum, capture-point, and velocity-ZMP constraints; its visual runtime is not an acceleration adapter. |
| `05_dual_arm_ects.py` | Velocity-only | ECTS mode switching and its task semantics are not exposed by the initial acceleration task API. |
| `06_bimanual_whole_body_ik.py` | Velocity-only | Exposes opt-in position-step momentum, capture-point, and velocity-ZMP controls while retaining velocity-specific continuity, ownership, collision, and fallback policies. |
| `07_unitree_g1_retargeting_ik.py` | Unsupported | Uses a floating-base humanoid model; the acceleration solver accepts fixed-base scalar joints only. |
| `08_spot_full_body_ik_viser.py` | Unsupported | Uses a floating-base whole-body model and velocity-specific recovery policy. |
| `09_spot_locomanip_mjviser.py` | Unsupported | Couples floating-base IK to wheel/locomotion policy and MuJoCo runtime state. |
| `collision_hardening_demo.py` | Velocity-only | Demonstrates velocity position-step collision recovery and non-worsening-floor behavior. |
| `control_optimization.py` | Not applicable | Demonstrates standalone bounded least squares and positive-definite QPs without a robot solver loop. |
| `example_helpers/common_bimanual_teleop_app.py` | Velocity-only | Internal executable behind the bimanual example; it has the same velocity-specific policy dependencies. |
| `floating_base_torso_hierarchy.py` | Unsupported | Its subject is floating-base hierarchy behavior. |
| `gpu_collision_batch.py` | Not applicable | Benchmarks collision-distance queries, not an IK solver loop. |
| `harnesses/ai_worker_weighted_fallback_harness.py` | Not applicable | Measures the velocity solver's weighted-fallback policy, which the acceleration API does not import. |
| `harnesses/g1_four_gizmo_ik_benchmark.py` | Unsupported | Exercises the same floating-base G1 runtime as example 07. |
| `harnesses/joint_limit_recovery_harness.py` | Not applicable | Measures CPU velocity joint-limit redistribution, which the acceleration API does not import. |
| `10_parallel_trajectory_tracking.py` | Not applicable | Exercises the model-derived parallel velocity WBC pipeline. |
| `11_viser_gizmo_quickstart.py` | Velocity-only | Convenience-layer `IK.step` uses `solve_position_step`. |
| `12_mujoco_teleop_loop.py` | Velocity-only | Convenience-layer `IK.step` uses `solve_position_step`. |
| `13_gpu_batched_relative_frames.py` | Not applicable | Exercises the model-derived GPU WBC pipeline. |
| `14_collision_certified_bend.py` | Velocity-only | Certified bend is defined for `solve_position_step` only. |
| `parallel_trajectory_tracking.py` | Not applicable | Compatibility launcher for the numbered parallel WBC example. |
| `robot_model_example.py` | Not applicable | Walks through model, FK, Jacobian, and CoM APIs without an IK loop. |
| `visualization_example.py` | Not applicable | Demonstrates visualization and marker APIs without an IK solver loop. |

For the exact supported constraints and failure behavior, see the
[Acceleration Solver](../acceleration_solver.md) guide.

## 🧪 Specialized References

These scripts remain available in a repository checkout or copied example
bundle, but they are narrower benchmarks or API walkthroughs rather than the
main demo path.

- [`gpu_collision_batch.py`](gpu_collision_batch.md) — GPU batch collision detection benchmark
- [`control_optimization.py`](../optimization.md) — Bounded actuator allocation, equality-constrained projection, and weighted affine fitting
- [`robot_model_example.py`](robot_model_usage.md) — RobotModel API walkthrough (FK/Jacobians/CoM)
- [`visualization_example.py`](visualization_examples.md) — Visualization and interactive marker usage

## 🚀 Running Examples

Install and copy the example bundle once using the
[Installation Guide](../installation.md#examples). Then run scripts from the
copied `embodik_examples` directory:

```bash
cd embodik_examples
python3 01_basic_ik_simple.py
python3 03_teleop_ik.py
```

If pip downloads `embodik-*.tar.gz` or fails while finding native CMake
packages, use the source-build fallback in the [Installation Guide](../installation.md).

Most interactive examples default to the Panda preset and accept
`--robot <key>` where documented. Example `05` is dual-iiwa only and has no
`--robot` flag.

For repository development, use Pixi:

```bash
pixi run python examples/01_basic_ik_simple.py
pixi run python examples/03_teleop_ik.py
```

Pass `--robot <key>` when you want a non-default robot preset.

## Package Version Matrix

Published docs track `main`. Not every numbered example was present in every
PyPI wheel. Use this table before filing "example missing from the bundle"
issues:

| Examples | First packaged release | Notes |
| --- | --- | --- |
| `01`–`09` | `0.26.0` (and earlier for the oldest demos) | Present in the `embodik-examples --copy` bundle of 0.26.0 |
| `10` | `0.23.1` | GPU example; needs `embodik[gpu-wbc]` + CUDA; see [GPU WBC](../gpu_solvers.md) |
| `11`–`14` | `0.26.0` | Example 13 is GPU-only (`embodik[gpu-wbc]` + CUDA) |
| `15`–`22` | next release after `0.26.0` | On `main` now; absent from the 0.26.0 wheel/bundle. Use a source checkout of `main` until that release |

G1 visual meshes (`examples/assets/g1/visual/meshes/*.STL`) and
`examples/harnesses/` ship in the example bundle starting with the same next
release, so pip users can run example 07 with visuals and the documented
headless smoke flags. Linux 0.26.0 wheels omitted the uppercase meshes;
macOS 0.26.0 wheels and the sdist already included them.

## 🧰 Example Helpers

The `examples/example_helpers/` directory contains reusable utilities:

- `ik_common.py` — Shared defaults and small IK/collision helper functions
- `teleop_ik_backend.py` — Reusable registered-task IK backend for the teleop example
- `common_bimanual_model_utils.py` / `common_bimanual_teleop_app.py` — Shared bimanual whole-body IK helpers for public robot examples
- `dual_arm_ik_helper.py` — Dual-arm IK utilities
- `g1_model_utils.py` / `g1_ik_runtime.py` — Unitree G1 model, retargeting, and IK runtime helpers
- `limit_profiles/` — Joint limit profile configurations
