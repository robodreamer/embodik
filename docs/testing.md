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
| Driver fidelity | Headless drivers match each example's default step options (IK iterations, adaptive dt, on-path start). Do not silently loosen a report threshold because a mismatched driver under-performed. |
| Thresholds | Match the examples-check report spec. The only expected `strict` `xfail` is T3's joint-4 overshoot (solver bug). |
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
| T4 | 03 | `circle` via the same numeric driver as T1 | Same as T1 (including 0 limit violations and max jump ≤ 0.03 rad) |
| T5 | 04 | `circle` + `com_shift` with example 04 fixed step (`adaptive_dt=False`) | CoM slack ≥ 0 at every step; `com_shift` slack ≥ 0.005 m; circle p95 ≤ 60 mm |
| T6 | 05 | `dual_shift` | Midpoint / grasp final ≤ 10 mm; clearance ≥ 0.20 m; max jump ≤ 0.01 rad |
| T7 | 06 | `circle_bimanual` (sg2 + RB-Y1), example defaults: 2 IK iterations, on-path start | Per-tip final ≤ 20 mm, p95 ≤ 25 mm; clearance ≥ 0.03 m; 0 limit violations; 0 flips; max jump ≤ 0.02 rad (active guard, not behind an xfail). RB-Y1 skips only on resolver `FileNotFoundError` / `RuntimeError` |
| T8 | 07 | `g1_arms` for 420 iterations + headless IK smoke | Palm final ≤ 10 mm, p95 ≤ 35 mm; foot drift ≤ 5 mm; 0 flips. Clearance: min never drops below (initial − 1 mm) and stays > 0 on every sample; also min ≥ 0.025 m and final frame ≥ 0.05 m (see below) |
| T9 | 08 | `--headless --steps 50 --target-dx 0.1` | Tool ≤ 1 mm (arm-torso / full-body / two-stage), ≤ 10 mm (torso-only); foot anchor ≤ 1 mm (parsed from example numeric printout) |
| T10 | 09 | headless instrumented loop, 300 steps, both policies | Base z ≥ 0.45 m throughout; tilt ≤ 15°. Missing optional deps skip; missing vendored policy files fail; one sample Spot MJCF mesh (`arm_link_el0.obj`) is checked for presence and LFS-pointer status |
| T11 | 11 | Interactive import path + `--headless --steps 40` | No cfg mismatch; headless error ≤ 2 mm |
| T12 | 12 and 16 | 12: `--headless --steps 40`; 16: `--mujoco --steps 20` when MuJoCo is installed | Exit 0; 12 prints `ee_error_mm`; 16 prints `steps=20` (report contract is exit + output tags, not a tracking bar) |
| T13 | 14 | Default + `--reject-budget` | Accepted bend final error ≤ 1 mm. Reject budget: rejected and final within 1 mm of SCALE |
| T14–T21 | 15–22 | Documented `--steps` / dry-run | Exit 0; JSON / contract output parses |
| T22 | 10, 13 | Documented GPU commands | `@pytest.mark.gpu`; setup uses Newton `1.6.1` + Warp `>=1.17,<1.18` |

### T8 clearance reasoning

The first recorded clearance, taken after the first solver step from the
soft-knee seed, is about 0.028 m torso↔shoulder under example 07's curated core
include pairs. That value is geometry of the default seed, not a tracking
regression, so a whole-run minimum of ≥ 0.05 m is infeasible: the run starts
below that bar before the arms open. The ≥ 0.05 m check that still holds is
on the **final** frame after 420 iterations (measured ≈ 0.054 m). The whole-run
minimum measured with the 420-iteration driver is ≈ 0.0277 m, which still
clears a 0.025 m floor. The report's interactive ≥ 0.0775 m used a different
pair set / recording window. The live bar is therefore:

1. `min(clearance) ≥ clearance[0] − 1 mm` (no collapse relative to the seed)
2. `clearance[i] > 0` for every sample in the run (not only the final frame)
3. `min(clearance) ≥ 0.025 m` (whole-run floor compatible with the seed)
4. `clearance[-1] ≥ 0.05 m` (final frame after the arms have opened; not a
   whole-run 0.05 m minimum)

### Spec gap kept as strict `xfail`

| ID | Spec bar | Measured (headless) | Notes |
| --- | --- | --- | --- |
| T3 | joint-limit violation ≤ 0.001 rad | ~0.0186 rad | Solver bug; temporary regression guard ≈ 0.0186 rad. Do not patch the example. |

Earlier xfails on T5 / T7 SG2 / T8 palm / T8 absolute clearance came from
mismatched headless drivers (adaptive dt, 1 IK iteration, 60 mm off-path start,
150 vs 420 iterations). Those drivers now match the examples; only T3 remains.

Script definitions live in `test/behavioral/scripts.py`. Drivers that mirror the
example solver setup (without Viser) live in `test/behavioral/drivers.py`.
