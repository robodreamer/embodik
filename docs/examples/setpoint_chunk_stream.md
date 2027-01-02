# Setpoint chunk stream example

`examples/16_setpoint_chunk_stream.py` replays synthetic `SetpointChunk`
sequences through a Panda `IK.step` loop. Chunks arrive at 20 Hz; the stream
interpolates at 100 Hz, slew-limits the targets, and holds then decays after
expiry.

## Run

```bash
pixi run python examples/16_setpoint_chunk_stream.py --steps 40
pixi run python examples/16_setpoint_chunk_stream.py --steps 40 --mujoco
```

`--mujoco` writes the accepted configuration into MuJoCo when that optional
package is installed. Mesh paths that use `package://` are rewritten to
absolute paths before MuJoCo loads the URDF. The default path does not require
MuJoCo.

See [Setpoint chunks and target streams](../setpoint_stream.md).
