# System 0 autoDOB re-tare: design note (not ported)

**Status:** design only. EmbodiK today has no disturbance observer (DOB), no
force-control loop and no contact-force estimate. The solvers are kinematic: position,
velocity and acceleration IK under hard constraints. There is no natural home for the toy's
"M5 (c)" step-detect/re-tare, so this note records the algorithm and the interface it
would need rather than adding dead code.

## The toy algorithm (M5, variant c)

A momentum-observer force estimate f̂ feeds a DOB. The re-tare layer runs on top:

- **Step detect.** A step is declared when f̂ moves by more than `rt_thr = 0.6 N` within
  `rt_win = 0.15 s`.
- **Evaluate.** After `rt_eval = 0.10 s` the step size is read off as `bh = f̂_old − f̂_new`,
  and the tare offset is updated: `rt_corr += bh`.
- **Lockout.** No new detection for `rt_lock = 0.40 s`.
- **Integrator fallback.** If `|bh| > rt_bmax`, or a re-tare was already applied for this
  contact, switch to the integral-action fallback and hold the DOB estimate.

Toy evidence (1-D System 0 toy, not EmbodiK):

| Case | Without re-tare | With re-tare |
|---|---|---|
| 2 N step | 0.84 | 1.00 |
| Combined case, 2 N | 0.56 | 0.72 |
| 1 N step, with integrator | 0.66 | 0.82 |

There were 0/300 false alarms, ramps were never detected as steps, and the fallback alone
added nothing.

## Where it would live

It would sit in the acceleration/whole-body layer once a contact wrench estimate exists,
e.g. an `AccelerationSolver` contact task with measured joint torques. The proposed shape is
a small stateful `ContactForceRetare` object, stepped once per control tick with
`(t, f_hat)`. It would return the corrected force and a telemetry record. Control would read
only the corrected raw estimate.

## Telemetry: log raw AND filtered force (logging only)

Wherever contact force is touched, the telemetry and diagnostics record of each tick must
carry both values:

- **`force_raw`**: the unfiltered estimate (and the tare-corrected value used by control).
- **`force_filtered`**: a causal moving average over a **5 ms** window. The window is
  configurable (`filter_window_s = 0.005`), and the number of samples is
  `max(1, round(window / dt))`.

With both logged, a contact-force limit such as 40 N can later be evaluated offline on
either signal without rerunning. **No control decision may depend on the filtered value**:
not the step detector, the re-tare, the fallback switch, nor any limit enforcement. It is
recorded for analysis only. Tests for the eventual port should assert that controller
outputs are bit-identical across different `filter_window_s` values.

## Tests the port would need

- A step of ≥ rt_thr is detected and re-tared once, with the correct sign and size.
- No trigger on ramps of any slope below the step threshold within rt_win, or on noise-only
  (no-step) traces.
- Lockout is respected. The fallback engages on an oversized second step and holds the DOB.
- Raw and filtered force are both present in telemetry, and outputs are invariant to the
  filter window.
