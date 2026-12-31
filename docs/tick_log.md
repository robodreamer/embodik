# Versioned tick log

`embodik.tick_log.TickLogger` writes one JSON object per control tick. Raw and
filtered targets are stored side by side with `q` before and after the step,
the command, and the `S0Status` report.

The schema is intentionally small. Convert episodes to another dataset format
offline if needed.

## Record fields

| Field | Meaning |
| --- | --- |
| `schema_version` | Tick schema (`1`) |
| `t` | Tick timestamp in seconds |
| `source` | Episode source, for example `teleop`, `vla:...`, or `retarget` |
| `episode_id` | Optional episode identifier |
| `targets_raw` | Targets before stream filtering |
| `targets_used` | Targets passed to `IK.step` |
| `q_before` / `q_after` | Configuration around the step |
| `command` | Commanded configuration |
| `report` | `S0Status.to_dict()` |

## Usage

```python
from embodik.tick_log import TickLogger

with TickLogger("run.jsonl", source="vla:groot-n1.7", episode_id="ep0") as log:
    log.record(t, targets_raw, targets_used, q_before, result)
```

## Example

```bash
pixi run python examples/18_tick_logger.py --steps 8 --out /tmp/embodik_ticks.jsonl
```
