# Coming from mink / pink / pyroki / placo

This table maps common IK workflows onto EmbodiK's additive convenience layer
(`embodik.load_robot`, `embodik.IK`, `embodik.pose`) and the stable
`RobotModel` / `KinematicsSolver` surface. Existing EmbodiK solver defaults are
unchanged.

| Workflow | mink | pink | pyroki | placo | EmbodiK |
| --- | --- | --- | --- | --- | --- |
| Load a robot | `mujoco.MjModel.from_xml_path(...)` then `mink.Configuration(model)` | `load_robot_description(...)` then `pink.Configuration(model, data, q)` | `pyroki.Robot.from_urdf(urdf)` | `placo.RobotWrapper(path)` | `embodik.load_robot(path_or_name)` (`"panda"` needs `robot_descriptions`) |
| Frame pose task | `mink.FrameTask(name, "body"/"site", position_cost, orientation_cost)` | `pink.tasks.FrameTask(frame, position_cost, orientation_cost)` | pose cost on `target_link_name` via `solve_ik` / analytic Jacobians | `solver.add_frame_task(frame, T)` | `IK(robot).frame("ee", frame_name)` |
| Posture task | `mink.PostureTask(model, cost)` | `pink.tasks.PostureTask(cost)` | joint regularization in the least-squares problem | `solver.add_joints_task()` / posture regularization | `IK(...).posture(q_ref=...)` |
| Relative-frame task | `mink.RelativeFrameTask(frame, root, ...)` | `pink.tasks.RelativeFrameTask(frame, root, ...)` | composed SE(3) costs between two links | `solver.add_relative_frame_task(frame_a, frame_b, T_a_b)` | `IK(...).relative_frame(name, frame_a, frame_b)`; GPU: `frame_reference_names` |
| Collision avoidance | `mink.CollisionAvoidanceLimit(model, geom_pairs, ...)` | self-collision barriers | `RobotCollision.from_urdf` + world geoms | `AvoidSelfCollisionsConstraint` | `IK(...).avoid_collisions(min_distance=...)` |
| One control step | `solve_ik(...)` returns a velocity; `configuration.integrate_inplace(v, dt)` | `solve_ik(configuration, tasks, dt)` then integrate | `pks.solve_ik(...)` returns a configuration | `solver.solve(True)` integrates `q` | `result = ik.step(q, {"ee": pose(target)}); q = result.q` (holds `q` unless the status is accepted) |
| Viser gizmo loop | usually custom; mink itself is MuJoCo-centric | Meshcat examples; Viser is optional | `viser` + `ViserUrdf` + `add_transform_controls` | Meshcat / custom viewers | [`11_viser_gizmo_quickstart.py`](examples/viser_gizmo_quickstart.md): `pose(gizmo)` into `IK.step` |
| MuJoCo loop | native (`Configuration` wraps MuJoCo) | Pinocchio model; MuJoCo is external | JAX robot; MuJoCo is external | external | [`12_mujoco_teleop_loop.py`](examples/mujoco_teleop_loop.md) writes `IK` solutions into `MjData.qpos` |
| Batched GPU IK | not a core mink feature | not a core pink feature | `jax.vmap` over `solve_ik` | not a core placo feature | `IK(robot, backend="gpu", batch_size=N)` shares `.step()` / dict targets with CPU; CUDA only, no CPU fallback. See [`13_gpu_batched_relative_frames.py`](examples/gpu_batched_relative_frames.md) |
| Certified bend | not provided | not provided | not provided | not provided | opt-in `IK(...).certified_bend(epsilon=..., duration=..., total_budget=..., horizon=...)`. See [`14_collision_certified_bend.py`](examples/collision_certified_bend.md) and [Certified Bend](certified_bend.md) |

## EmbodiK convenience snippet

```python
import embodik

robot = embodik.load_robot("panda")
q = robot.home_configuration()
ik = embodik.IK(robot, dt=0.01).frame("ee", "panda_hand").posture()
target = embodik.pose(robot.get_frame_pose("panda_hand"))
target[2, 3] += 0.02
result = ik.step(q, {"ee": target})
q = result.q
```

`pose()` accepts a Viser transform control (`.position` / `.wxyz`), a 4x4
matrix, `SE3`/`Rt`, or `(position, wxyz)`. Named loads such as `"panda"` need
the optional `robot_descriptions` package.

`IK(..., backend="gpu")` keeps the same `.frame()` / `.relative_frame()` /
`.step(q, targets)` calls. Full configurations are gathered onto GPU active
joints and scattered back. `backend="gpu"` fails closed when CUDA or GPU WBC
support is missing and never falls back to CPU. CPU-only options such as
`.certified_bend()` raise an explicit error on the GPU backend.

The raw registered-task API (`KinematicsSolver.add_frame_task`,
`solve_position_step`) remains the stable solver surface. See the
[Quickstart](quickstart.md) and [Convenience API](api/easy.md).
