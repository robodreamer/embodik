# Example Behavioral Tests

Deterministic headless checks for the public numbered examples. They set the
behavioral bar for EmbodiK: seeded target scripts, numeric thresholds with
margin over measured runs, and clear GPU skip markers for CUDA-only paths.

## Run

```bash
pixi run python -m pytest test/test_example_behavioral.py -m behavioral -v
```

CPU CI runs the suite as part of `pixi run test`. Tests marked `@pytest.mark.gpu`
skip unless CUDA + the pinned Newton/Warp stack are available.

## Design

| Concern | Rule |
| --- | --- |
| Determinism | No RNG. Scripted target motions are closed-form in iteration index. |
| Seeding | Each case starts from the example's default / home configuration. |
| Thresholds | Leave margin over measured P16 values from the examples-check report. |
| Scope | One primary behavioral test per numbered example (plus Quick Start). |
| GPU | Examples 10 and 13 are `@pytest.mark.gpu`; they skip on CPU runners. |
| Known solver issues | Example 02's joint-4 limit overshoot under inward collision is `xfail` until the separate solver fix lands. Do not hide it in the example. |

## Scripts And Thresholds

| ID | Example | Script / command | Pass bar |
| --- | --- | --- | --- |
| T0 | README Quick Start | Extracted from `README.md` and executed as written | Exit 0; final EE error ≤ 15 mm after 50 steps |
| T1 | 01 | `circle`, 420 iters | p95 ≤ 35 mm, final ≤ 35 mm, 0 limit violations, max jump ≤ 0.03 rad, 0 flips |
| T2 | 01 | `far_reach` | Final ≤ 2 mm after return; p95 ≤ 40 mm; 0 flips |
| T3 | 02 | `inward_collision` via example 02 backend | Clearance ≥ 0.045 m; joint-limit violation finite and ≤ 0.025 rad; tight 0.001 rad bar is `strict` `xfail` for the known solver overshoot (~0.0105 rad interactive / ~0.019 rad headless); max jump ≤ 0.25 rad; 0 flips |
| T4 | 03 | `circle` | Same as T1 |
| T5 | 04 | `circle` + `com_shift` | CoM slack ≥ 0; ≥ 0.004 m on `com_shift`; circle p95 ≤ 60 mm |
| T6 | 05 | `dual_shift` | Midpoint / grasp final ≤ 10 mm; clearance ≥ 0.20 m; max jump ≤ 0.01 rad |
| T7 | 06 | `circle_bimanual` (sg2 + RB-Y1) | SG2: per-tip final ≤ 20 mm, p95 ≤ 25 mm; clearance ≥ 0.03 m; 0 flips. Bundled SG2 assets must be present (no catch-all skip). RB-Y1 skips only on `FileNotFoundError` / `RuntimeError` from the SDK resolver |
| T8 | 07 | `g1_arms` + headless IK smoke | Palm final ≤ 10 mm, p95 ≤ 35 mm; foot drift ≤ 5 mm; seed clearance ≥ 0.025 m; final clearance ≥ 0.05 m |
| T9 | 08 | `--headless --steps 50 --target-dx 0.1` | Tool ≤ 1 mm (arm-torso / full-body / two-stage), ≤ 10 mm (torso-only). Bundled/resolvable Spot URDF is required |
| T10 | 09 | `--headless --steps 300` both policies | Exit 0 when MuJoCo + ONNX runtime are installed. Missing optional deps skip; missing vendored policy files fail |
| T11 | 11 | Interactive import path + `--headless --steps 40` | No cfg mismatch; headless error ≤ 2 mm |
| T12 | 12 and 16 | 12: `--headless --steps 40`; 16: `--mujoco --steps 20` when MuJoCo is installed | Exit 0; 12 prints `ee_error_mm`; 16 prints `steps=20` |
| T13 | 14 | Default + `--reject-budget` | Bend accepted ≤ 1 mm; reject stays on SCALE |
| T14–T21 | 15–22 | Documented `--steps` / dry-run | Exit 0; JSON / contract output parses |
| T22 | 10, 13 | Documented GPU commands | `@pytest.mark.gpu`; setup uses Newton `1.6.1` + Warp `>=1.17,<1.18` |

Script definitions live in `test/behavioral/scripts.py`. Drivers that mirror the
example solver setup (without Viser) live in `test/behavioral/drivers.py`.
