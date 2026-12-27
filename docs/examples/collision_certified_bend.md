# Collision-Aware Certified Bend

`examples/14_collision_certified_bend.py` is a headless CPU demo of collision
avoidance plus opt-in certified bend on the convenience API:

```python
ik = (
    embodik.IK(robot, dt=0.02)
    .frame("tool", "tool", task_type=embodik.TaskType.FRAME_POSITION)
    .avoid_collisions(min_distance=0.01)
    .certified_bend(epsilon=0.2, duration=3.0, total_budget=1.0, horizon=3.0, task="tool")
)
```

The scene is a prismatic tool that starts above a thin board with the goal
underneath. `SCALE` stalls at the obstacle. `CERTIFIED_BEND` either accepts a
bounded detour and reaches the goal, or rejects every candidate and stays on
the `SCALE` trajectory.

## Run

```bash
pixi run python examples/14_collision_certified_bend.py
pixi run python examples/14_collision_certified_bend.py --reject-budget
```

`--reject-budget` uses a tiny `epsilon` so certificates are rejected. Certified
bend is experimental and CPU-only; see [Certified Bend](../certified_bend.md).
