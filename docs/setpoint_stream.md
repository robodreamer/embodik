# Setpoint chunks and target streams

`embodik.stream` consumes timestamped task-space chunks from a policy, teleop
device, or planner and returns interpolated pose targets for `IK.step`. Solver
defaults and `IK.step` are unchanged.

This is the System 1 → System 0 setpoint path: chunks carry a sequence number,
timestamps, a `t_valid` deadline, and an explicit frame. The solve still runs
at the control rate.

## `SetpointChunk`

| Field | Meaning |
| --- | --- |
| `seq` | Monotonic chunk index. Older sequence numbers are rejected |
| `timestamps` | Sample times in seconds, nondecreasing |
| `t_valid` | Deadline. After expiry the stream holds, then decays |
| `frame` | Explicit pose frame (`base`, `ee`, or a model frame name) |
| `poses` | `{name: (H, 4, 4)}` absolute poses, or packed actions when `action_space` is set |
| `anchor_poses` | Prediction-time EE poses used to decode delta chunks |
| `protected_prefix` | Number of control steps that stay committed when a newer chunk arrives |

Absolute poses and deltas anchored to the EE pose at prediction time are both
supported. Delta rows are decoded with [`embodik.actions`](actions.md).

## Sampling rules

- Linear interpolation on position, SLERP on SO(3).
- Optional `filter="slew"` or `filter="lowpass"`.
- Chunks may arrive at 5-50 Hz. `sample(t)` runs at the control tick.
- On expiry: hold the last knot for `hold_s`, then decay toward `safe_hold`.
- The consumer **never extrapolates** past the last knot or past `t_valid`.
- A newer chunk with `protected_prefix=K` keeps the committed prefix and
  replaces only the uncommitted tail.

## Usage

```python
from embodik.stream import SetpointChunk, TargetStream

stream = TargetStream(
    frames=["ee"],
    interp="se3",
    max_speed=0.5,
    filter="slew",
    stale_after=0.2,
    safe_hold={"ee": home_pose},
)
chunk = SetpointChunk.from_samples(
    {"ee": poses},  # (H, 4, 4)
    seq=1,
    t_start=t0,
    dt_chunk=0.02,
    frame="base",
    t_valid=t0 + 0.2,
)
stream.push_chunk(chunk, now=t0)
for t in control_ticks:
    targets = stream.sample(t)
    result = ik.step(q, targets)
    q = result.q
```

## Example

```bash
pixi run python examples/16_setpoint_chunk_stream.py --steps 40
```

See [example 16](examples/setpoint_chunk_stream.md).
