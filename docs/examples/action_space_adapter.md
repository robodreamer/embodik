# Action-space adapter example

`examples/15_action_space_adapter.py` loads the public Panda model, declares a
`delta_ee` action space, and converts a small end-effector translation into
the absolute pose target that `IK.step` already accepts.

## Run

```bash
pixi run python examples/15_action_space_adapter.py --steps 20
```

`--steps N` is the deterministic smoke path. The script prints the declared
action-space conventions and the first and last IK status.

See [Action-space adapter](../actions.md) for units, frames, quaternion order,
and gripper conventions.
