# GPU Batched Relative Frames

`examples/13_gpu_batched_relative_frames.py` solves a headless Unitree G1
batch with the convenience GPU backend:

```python
ik = embodik.IK(robot, dt=0.02, backend="gpu", batch_size=worlds, cache_dir=cache_dir)
ik.frame("torso", "torso_link")
ik.frame("left", "left_wrist_yaw_link", reference_frame="torso_link")
ik.frame("right", "right_wrist_yaw_link", reference_frame="torso_link")
result = ik.step(q_batch, {"torso": torso, "left": left_rel, "right": right_rel})
```

The torso tracks a base-frame pose. Both wrists track poses relative to
`torso_link`, matching CPU `add_relative_frame_task` conventions. Callers pass
full configurations and dict pose targets; the facade gathers active joints
and packs WXYZ rows for `GpuWbcMultiFrameSolver`.

CUDA, Torch, Warp, and Newton are required. The script fails closed with a
clear message when GPU support is missing; it never falls back to the CPU
solver.

## Run

```bash
pixi run setup-gpu-wbc
pixi run -e cuda python examples/13_gpu_batched_relative_frames.py --worlds 8 --steps 10
```

See [GPU Whole-Body IK](../gpu_solvers.md) for setup and the per-frame
reference-frame contract.
