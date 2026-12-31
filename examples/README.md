# EmbodiK examples

Runnable scripts for the public IK workflows. Numbered files `01`–`22` are the
maintained path; helpers live in `example_helpers/` and `utils/`.

Install and copy the bundle with the
[Installation Guide](../docs/installation.md#examples), or run from a clone:

```bash
pixi run python examples/01_basic_ik_simple.py
```

## Numbered examples

| Script | What it shows |
| --- | --- |
| [`01_basic_ik_simple.py`](01_basic_ik_simple.py) | Minimal fixed-base IK with a Viser target |
| [`02_collision_aware_IK.py`](02_collision_aware_IK.py) | Self-collision avoidance |
| [`03_teleop_ik.py`](03_teleop_ik.py) | Teleop input adapter into IK |
| [`04_com_constraint_example.py`](04_com_constraint_example.py) | CoM support-polygon constraint |
| [`05_dual_arm_ects.py`](05_dual_arm_ects.py) | Dual-arm ECTS coordination |
| [`06_bimanual_whole_body_ik.py`](06_bimanual_whole_body_ik.py) | Bimanual whole-body teleop |
| [`07_unitree_g1_retargeting_ik.py`](07_unitree_g1_retargeting_ik.py) | Unitree G1 retargeting |
| [`08_spot_full_body_ik_viser.py`](08_spot_full_body_ik_viser.py) | Spot full-body IK in Viser |
| [`09_spot_locomanip_mjviser.py`](09_spot_locomanip_mjviser.py) | Spot locomanipulation in MuJoCo / mjviser |
| [`10_parallel_trajectory_tracking.py`](10_parallel_trajectory_tracking.py) | Batched GPU whole-body IK |
| [`11_viser_gizmo_quickstart.py`](11_viser_gizmo_quickstart.py) | Concise Panda Viser gizmo loop on `embodik.easy` (`--bimanual`, `--headless --steps N`) |
| [`12_mujoco_teleop_loop.py`](12_mujoco_teleop_loop.py) | MuJoCo streaming-target IK loop (`--headless --steps N`; requires `mujoco`) |
| [`13_gpu_batched_relative_frames.py`](13_gpu_batched_relative_frames.py) | Headless G1 GPU batch on `IK(..., backend="gpu")` with torso-relative wrists (CUDA required; no CPU fallback) |
| [`14_collision_certified_bend.py`](14_collision_certified_bend.py) | Collision avoidance plus opt-in `.certified_bend()` acceptance/rejection |
| [`15_action_space_adapter.py`](15_action_space_adapter.py) | Decode absolute and delta EE actions into `IK.step` targets |
| [`16_setpoint_chunk_stream.py`](16_setpoint_chunk_stream.py) | Replay timestamped setpoint chunks through the IK control loop |
| [`17_s0_status_report.py`](17_s0_status_report.py) | Print structured S0Status JSON from a Panda IK loop |
| [`18_tick_logger.py`](18_tick_logger.py) | Write versioned JSONL ticks from a Panda IK loop |
| [`19_task_spec.py`](19_task_spec.py) | Build a Panda IK loop from a JSON TaskSpec |
| [`20_agent_tools.py`](20_agent_tools.py) | Call dry-run agent tools and print JSON |
| [`21_retarget_clip_loader.py`](21_retarget_clip_loader.py) | Load a recorded G1 clip into mapped frame targets |
| [`22_ros2_ik_bridge.py`](22_ros2_ik_bridge.py) | Optional ROS 2 IK bridge. Default JointState topic is `embodik/joint_preview`; command publishing needs `--publish-commands` or `--command-topic`. `--dry-run` needs no ROS 2 |

Convenience-layer usage (`load_robot`, `IK`, `pose`) is documented in
[Convenience API](../docs/api/easy.md). Library migration notes are in
[Coming from mink / pink / pyroki / placo](../docs/migration.md).

Full walkthroughs: [Examples overview](../docs/examples/index.md).
