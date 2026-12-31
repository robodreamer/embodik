# Agent tools

`embodik.tools` exposes JSON-in / JSON-out functions for planners and agents.
They run offline. They never command hardware.

| Tool | Role |
| --- | --- |
| `describe_robot` | Joint and frame names |
| `check_feasibility` | Dry-run IK for N steps; returns reports |
| `solve_ik` | Offline solve; returns `q` to the caller only |
| `retarget_clip` | Convert a clip payload into pose targets |

`TOOL_SCHEMAS` is the typed source for the optional MCP extra.
`check_task_spec` validates every `spec` field.

The MCP extra is optional (`pip install embodik[mcp]`) and stays outside the
control loop:

```bash
python -m embodik.mcp_server --manifest
```

## Usage

```python
from embodik.tools import check_feasibility

check_feasibility({
    "robot": "panda",
    "spec": spec,
    "q": q,
    "targets": {"ee": target},
    "max_steps": 200,
})
```

## Example

```bash
pixi run python examples/20_agent_tools.py
```
