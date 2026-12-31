# Machine-readable TaskSpec

`TaskSpec` declares convenience-API tasks in JSON. `IK.from_spec(robot, spec)`
builds the same fluent solver the Python API already constructs. Solver
defaults are unchanged.

## Schema

```json
{
  "schema_version": 1,
  "dt": 0.01,
  "backend": "cpu",
  "tasks": [
    {"type": "frame", "name": "ee", "frame": "panda_hand", "priority": 0},
    {"type": "posture", "name": "posture", "weight": 0.1, "priority": 10}
  ],
  "collision": {"min_distance": 0.03}
}
```

Supported task types: `frame`, `relative_frame`, `posture`. Validation errors
name the failing field. `TaskSpec.to_json()` round-trips a validated spec.
`check_task_spec` is the typed checker used by the agent tools.

## Usage

```python
from embodik import IK, load_robot
from embodik.task_spec import load_task_spec

robot = load_robot("panda")
ik = IK.from_spec(robot, load_task_spec("task.json"))
```

## Example

```bash
pixi run python examples/19_task_spec.py --steps 8
```
