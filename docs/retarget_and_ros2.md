# Retarget clips and ROS 2 bridge

## Retarget loader

`embodik.retarget.load_clip("clip.npz", mapping="g1_body_map")` converts a
recorded keypoint or body-pose clip into per-frame targets for the G1
retargeting loop. Clips may be `.json` or `.npz`. The in-tree G1 example
assets remain the public model source.

```python
from embodik.retarget import load_clip

targets = load_clip("clip.npz", mapping="g1_body_map")
```

## ROS 2 bridge example

`examples/22_ros2_ik_bridge.py` is an optional example outside core. It
subscribes to `geometry_msgs/PoseStamped` on `embodik/target_pose`, runs
`IK.step`, publishes `sensor_msgs/JointState` on `embodik/joint_preview` by
default, and publishes `S0Status` JSON on `embodik/step_report`. It does not
install a `ros2_control` hardware stack, and it does not publish on a command
topic unless you opt in.

```bash
pixi run python examples/22_ros2_ik_bridge.py --dry-run --steps 8
```

`--dry-run` is the path that does not require ROS 2. A live node needs
`rclpy` and the standard message packages.

To publish JointState on a command topic, pass `--publish-commands` (default
command topic `embodik/joint_command`), `--command-topic <topic>`, or the ROS
parameters `publish_commands:=true` / `command_topic:=<topic>`. The node logs
a warning when command publishing is enabled.

Isaac Lab integration stays a documented pattern on top of
`solve_device_batch` (see [GPU solvers](gpu_solvers.md)).

## Examples

```bash
pixi run python examples/21_retarget_clip_loader.py
pixi run python examples/22_ros2_ik_bridge.py --dry-run --steps 8
```
