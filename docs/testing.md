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
| Thresholds | Match the examples-check report spec. If the headless driver cannot meet a bar on current behavior, keep the strict threshold as `strict` `xfail` and document the measured gap — do not silently loosen. |
| Scope | One primary behavioral test per numbered example (plus Quick Start). |
| GPU | Examples 10 and 13 are `@pytest.mark.gpu`; they skip on CPU runners. |
| Known solver issues | Example 02's joint-4 limit overshoot under inward collision is `xfail` until the separate solver fix lands. Do not hide it in the example. |

## Scripts And Thresholds

| ID | Example | Script / command | Pass bar |
| --- | --- | --- | --- |
| T0 | README Quick Start | Extracted from `README.md` and executed as written | Exit 0; final EE error ≤ 15 mm after 50 steps |
| T1 | 01 | `circle`, 420 iters | p95 ≤ 35 mm, final ≤ 35 mm, 0 limit violations, max jump ≤ 0.03 rad, 0 flips |
| T2 | 01 | `far_reach` | Final ≤ 2 mm after return; p95 ≤ 40 mm; 0 flips |
| T3 | 02 | `inward_collision` via example 02 backend | Clearance ≥ 0.045 m; max jump ≤ 0.25 rad; 0 flips. Joint-limit check is the strict 0.001 rad `xfail` only (known overshoot ~0.0186 rad headless / ~0.0105 rad interactive). A temporary regression guard fails if the headless violation grows past ~0.0186 rad |
| T4 | 03 | `circle` | Same as T1 (including 0 limit violations and max jump ≤ 0.03 rad) |
| T5 | 04 | `circle` + `com_shift` | CoM slack ≥ 0 at every step; circle p95 ≤ 60 mm. Spec `com_shift` slack ≥ 0.005 m is a strict `xfail` while the headless driver measures ~0.0049 m (interactive report: 0.0066 m) |
| T6 | 05 | `dual_shift` | Midpoint / grasp final ≤ 10 mm; clearance ≥ 0.20 m; max jump ≤ 0.01 rad |
| T7 | 06 | `circle_bimanual` (sg2 + RB-Y1), no hold steps | SG2 live: p95 ≤ 25 mm; clearance ≥ 0.03 m; 0 limit violations; 0 flips. Spec final ≤ 20 mm and max jump ≤ 0.02 rad are strict `xfail`s (headless mid-orbit final ~20.9 mm / seed jump ~0.048 rad; interactive 11.6 mm / 0.0087 rad). RB-Y1 runs the real headless drive when SDK assets resolve (skips only on resolver `FileNotFoundError` / `RuntimeError`) and meets the full T7 bar |
| T8 | 07 | `g1_arms` + headless IK smoke, no hold steps | Live: palm p95 ≤ 35 mm; foot drift ≤ 5 mm; final clearance ≥ 0.05 m; 0 flips. Spec palm final ≤ 10 mm and min clearance ≥ 0.05 m are strict `xfail`s (no-hold palm final ~12.7 mm; soft-knee seed min clearance ~0.028 m; interactive 5.3 mm / ≥ 0.0775 m) |
| T9 | 08 | `--headless --steps 50 --target-dx 0.1` | Tool ≤ 1 mm (arm-torso / full-body / two-stage), ≤ 10 mm (torso-only). Bundled/resolvable Spot URDF is required |
| T10 | 09 | headless instrumented loop, 300 steps, both policies | Exit path via driver; base z ≥ 0.45 m throughout; tilt ≤ 15°. Missing optional deps skip; missing vendored policy / MJCF mesh files fail |
| T11 | 11 | Interactive import path + `--headless --steps 40` | No cfg mismatch; headless error ≤ 2 mm |
| T12 | 12 and 16 | 12: `--headless --steps 40`; 16: `--mujoco --steps 20` when MuJoCo is installed | Exit 0; 12 prints `ee_error_mm`; 16 prints `steps=20` |
| T13 | 14 | Default + `--reject-budget` | Accepted bend final error ≤ 1 mm. Reject budget: rejected and final within 1 mm of SCALE |
| T14–T21 | 15–22 | Documented `--steps` / dry-run | Exit 0; JSON / contract output parses |
| T22 | 10, 13 | Documented GPU commands | `@pytest.mark.gpu`; setup uses Newton `1.6.1` + Warp `>=1.17,<1.18` |

### Spec gaps kept as strict `xfail`

These bars match the original examples-check report. They fail on the current
headless drivers (not because the thresholds were silently lowered):

| ID | Spec bar | Measured (headless) | Interactive report |
| --- | --- | --- | --- |
| T3 | joint-limit violation ≤ 0.001 rad | ~0.0186 rad | 0.0105 rad |
| T5 | `com_shift` slack ≥ 0.005 m | ~0.0049 m | 0.0066 m |
| T7 SG2 | per-tip final ≤ 20 mm | ~20.9 mm (no hold) | 11.6 mm |
| T7 SG2 | max jump ≤ 0.02 rad | ~0.048 rad (seed step) | 0.0087 rad |
| T8 | palm final ≤ 10 mm | ~12.7 mm (no hold) | 5.3 mm |
| T8 | min clearance ≥ 0.05 m | ~0.028 m (soft-knee seed) | ≥ 0.0775 m |

Hold steps previously used on T7 SG2 / T8 were removed so "final" means the last
scripted sample, matching the report. RB-Y1 meets the full T7 bar without holds.

Script definitions live in `test/behavioral/scripts.py`. Drivers that mirror the
example solver setup (without Viser) live in `test/behavioral/drivers.py`.
