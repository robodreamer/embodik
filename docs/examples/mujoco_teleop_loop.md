# MuJoCo Teleop IK Loop

`examples/12_mujoco_teleop_loop.py` tracks a streaming Cartesian target with
`embodik.easy` and writes the accepted configuration into MuJoCo.

MuJoCo is optional. If it is not installed, the script exits with a clear
message and does not fall back to another simulator.

## Run

Install EmbodiK into the mjviser environment once, then run the example:

```bash
pixi run -e mjviser install
pixi run -e mjviser python examples/12_mujoco_teleop_loop.py --headless --steps 40
pixi run -e mjviser python examples/12_mujoco_teleop_loop.py
```

`--headless --steps N` is the deterministic verification path. The interactive
mode opens a passive MuJoCo viewer when a display is available.

The script rewrites `package://` mesh URIs in the Panda URDF to absolute paths
before calling `mujoco.MjModel.from_xml_path`, because MuJoCo does not resolve
ROS package URIs.
