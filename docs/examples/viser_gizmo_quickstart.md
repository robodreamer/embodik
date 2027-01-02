# Viser Gizmo Quickstart

`examples/11_viser_gizmo_quickstart.py` is a short Panda IK loop on the
convenience API: `load_robot`, `IK`, and `pose`. Drag the Viser transform
gizmo; each tick packs the control and steps IK.

## Run

```bash
pixi run python examples/11_viser_gizmo_quickstart.py
pixi run python examples/11_viser_gizmo_quickstart.py --bimanual
pixi run python examples/11_viser_gizmo_quickstart.py --headless --steps 40
```

`--bimanual` tracks two independent Panda arms. `--headless --steps N` skips
Viser and runs a deterministic CPU smoke path.

The interactive viewer maps EmbodiK's configuration (which includes finger
joints) onto the URDF's actuated joints before `ViserUrdf.update_cfg`, so the
default launch no longer fails with a joint-count mismatch.

The viewer listens on `http://localhost:8080` by default; pass `--port` when
that address is already in use.

## Core loop

```python
robot = embodik.load_robot("panda")
q = robot.home_configuration()
ik = embodik.IK(robot, dt=0.01).frame("ee", "panda_hand").posture()
result = ik.step(q, {"ee": embodik.pose(gizmo)})
q = result.q
```
