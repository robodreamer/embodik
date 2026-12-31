# ROS 2 IK bridge example

`examples/22_ros2_ik_bridge.py` is an optional ROS 2 bridge. `--dry-run`
runs the same IK and status path without ROS 2.

The live node publishes `sensor_msgs/JointState` on `embodik/joint_preview`
by default. It does not publish on a command topic unless you opt in with
`--publish-commands`, `--command-topic`, or the ROS parameters
`publish_commands:=true` / `command_topic:=...`. Command publishing logs a
warning.

```bash
pixi run python examples/22_ros2_ik_bridge.py --dry-run --steps 8
```

See [Retarget clips and ROS 2 bridge](../retarget_and_ros2.md).
