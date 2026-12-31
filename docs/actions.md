# Action-space adapter

`embodik.actions` converts policy or teleop actions into the absolute pose
targets that `IK.step` already accepts. Solver defaults and `IK.step` itself
are unchanged.

This is the System 1 → EmbodiK action interface: absolute poses, base-frame
deltas, end-effector-frame deltas anchored to the pose at prediction time, and
relative-frame targets.

## Declared conventions

| Item | Convention |
| --- | --- |
| Position | metres |
| Angle / rotvec | radians |
| Default quaternion | `wxyz` (EmbodiK / Viser). Pass `quaternion_order="xyzw"` for ROS |
| `absolute` | pose in the same task frame as `IK.step` |
| `delta` / `delta_base` | translation in the robot base frame; rotation left-multiplies (`R_delta @ R`) |
| `delta_ee` | translation in the EE frame at prediction time; rotation right-multiplies (`R @ R_delta`) |
| Delta anchor | caller-supplied pose at **prediction time**, never a later pose |
| `relative` | tracked frame expressed in `reference_frame`, matching `IK.relative_frame` |
| `rot6d` | first two columns of the rotation matrix (Zhou et al.) |
| Gripper `open_positive` | `0` closed, `1` open |
| Gripper `closed_positive` | `0` open, `1` closed |

These conventions are exported as `embodik.actions.ADAPTER_CONVENTIONS` and
covered by `test/test_actions.py`.

## Usage

```python
from embodik.actions import ActionSpace, decode_action

space = ActionSpace(
    mode="delta_ee",
    rotation="rotvec",
    frames={"ee": "panda_hand"},
)
targets = decode_action(
    space,
    action,  # [dx, dy, dz, rx, ry, rz]
    current={"ee": robot.get_frame_pose("panda_hand")},
)
result = ik.step(q, targets)  # unchanged
```

`mode="delta_ee"` is an alias for `mode="delta", frame="ee"`. Absolute actions
may be a packed vector, a 4x4 matrix, `(position, wxyz)`, or any pose that
`embodik.pose` already accepts.

`decode_action(..., include_gripper=True)` returns a `DecodedAction` with
`targets` and an optional unit-interval `gripper` command. Gripper values are
not passed to `IK.step`.

## Seer teleop helper

`examples/example_helpers/seer_teleop.apply_controller_delta` now calls
`apply_pose_delta(..., frame="base")`. The example still applies a world-frame
translation and a left-multiplied `wxyz` rotation; its behaviour is unchanged.

## Example

```bash
pixi run python examples/15_action_space_adapter.py --steps 20
```

See [example 15](examples/action_space_adapter.md).
