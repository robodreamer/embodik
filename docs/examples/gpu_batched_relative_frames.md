# GPU Batched Relative Frames

`examples/13_gpu_batched_relative_frames.py` solves a headless Unitree G1
batch with the model-derived GPU WBC API:

```python
solver = GpuWbcMultiFrameSolver.from_robot(
    urdf,
    cache_dir,
    robot=robot,
    frames=("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"),
    frame_reference_names=(None, "torso_link", "torso_link"),
    batch_size=worlds,
)
```

The torso tracks a base-frame pose. Both wrists track poses relative to
`torso_link`, matching CPU `add_relative_frame_task` conventions. Targets for
those slots are relative poses (position plus a WXYZ quaternion).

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
