# Rates and latency

This page reports **measured** easy-API tick times. It is not a hard
real-time claim. [Release scope](release_scope.md) still lists hard 100 Hz
control as unqualified or deferred.

## How to measure

```bash
pixi run python scripts/benchmark_tick_latency.py --robot panda --rates 50,100,200 --ticks 200 --out /tmp/panda_ticks.json
pixi run python scripts/benchmark_tick_latency.py --robot g1 --rates 50,100,200 --ticks 80 --out /tmp/g1_ticks.json
pixi run python scripts/benchmark_tick_latency.py --robot rby1 --rates 50,100,200 --ticks 80 --out /tmp/rby1_ticks.json
```

The script loads a public model (Panda from `robot_descriptions`, the in-tree
Unitree G1 URDF, or the official RB-Y1 SDK resolved by `embodik.models.rby1`),
warms up `IK.step`, then records wall-clock tick time, deadline misses, and
`tracemalloc` allocation.

## Measured numbers

Numbers below were collected on the documentation host
(`Linux-6.12.120+-x86_64`, CPython 3.12, 4 CPUs) with the command above.
Re-run the script on the target machine before using the figures for
integration planning.

| Robot | Ticks | p50 ms | p99 ms | p99.9 ms | max ms | miss 50 Hz | miss 100 Hz | miss 200 Hz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panda | 200 | 0.73 | 1.27 | 1.29 | 1.29 | 0 | 0 | 0 |
| G1 (fixed-base URDF) | 80 | 4.45 | 6.55 | 6.55 | 6.55 | 0 | 0 | 5 |
| RB-Y1 M | 80 | 0.34 | 0.53 | 0.94 | 0.99 | 0 | 0 | 0 |

These easy-API ticks used one frame task plus posture and did **not** enable
collision or CoM constraints. Collision-enabled RB-Y1 `SCALE` p99 numbers in
[Certified Bend known issues](certified_bend_known_issues.md) remain the
relevant figures for that heavier path.

Allocation (`tracemalloc` peak during the measured window):

- Panda: 18166 bytes
- G1: 15425 bytes
- RB-Y1: 16102 bytes

## What these numbers are not

- Not a hard 50/100/200 Hz guarantee.
- Not a jitter or allocation-free contract.
- Not a substitute for the paced CERTIFIED_BEND benchmark in
  `scripts/benchmark_certified_bend_rt.py`.
- GPU and hardware loops were not measured on this page.
