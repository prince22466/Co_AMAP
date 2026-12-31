# V82 attempt_1 direct-action ablation

Prince asked whether the new candidate actions could be better if directly
applied rather than kept behind V81's predicted-benefit gate. This is a
**simulator-only diagnostic**. No submission notebook or V81 baseline is
modified. All physical evaluations use the same Singapore 7 first
4,109-step period, seed 184271, and original compact V81's public-input
models and native water, equipment and emergency logic. The evaluator
keeps the archived V81 trace outside the controller and checks the
exogenous timestamps/occupancy for matching; the controller does not
read losses, ground-truth occupancy or future data.

## Direct-selection variants

- **Joint continuous/strict coast:** uses the original attempt_1
  candidate generation, including immediate-resource admission, and
  chooses the lowest-score *new* alternative, even when it predicts
  worse than the native candidate. Removes the comparative loss and
  resource gates, retains the independent per-room thermal guard,
  hardware bounds and emergency checks.
- **Pulse/defer:** same direct selection, using the prior adaptive
  multi-step reserve and bounded defer proposals. When a pulse is
  selected, the next state is evaluated afresh. No frozen offline
  command sequence.
- **Four-step LP:** enumerates the established native-fixed-first and
  free-first pattern menus, retains legal physical/terminal constraints
  and quantization checks, but picks the lowest-cost distinct feasible
  alternative even when the gain threshold fails. It does not force a
  solver-infeasible OFF action.
- **Wide bounded direct OFF:** a separate stress-test of the earlier
  evaluator-only direct-OFF action family. In an eligible AHU it allows
  repeated one-interval OFF actions under the prior wide predicted
  comfort bound, with two subsequent ordinary recovery callbacks per
  AHU. It retains native emergency checks and forbids heat-demand
  shutdowns. This is deliberately exploratory and may incur significant
  comfort loss; never use this diagnostic variant in a submission or
  real building.

A fifth, broader continuous arm is prepared separately to check whether
the original immediate-resource admission is itself too restrictive.
It admits different legal joint SAT, pressure, recirculation and
service candidates even if immediate proxy cost is not lower. It still
keeps the endpoint and horizon thermal guards and selects the best
distinct alternative. Results explicitly distinguish it from the
original candidate set.

## Reproducibility

`build.py` reproduces the precise compact experimental notebook from
the pinned V81 artifact and readable source, verifies its digest and
enforces the 1 MB size cap. For example, from repository root:

```bash
python Co_Kaggle/g8/other_training/v82/attempt_1_direct/build.py pulse_relaxed /tmp/V82_direct_pulse.ipynb
python Co_Kaggle/g8/other_training/v82/attempt_1_direct/run.py \
  --mode v83 --steps 4109 --case building_train_8/singapore_7 \
  --no-reference --notebook /tmp/V82_direct_pulse.ipynb \
  --deadline YOUR_AUTHORIZED_UNIX_DEADLINE --out /tmp/attempt1_direct_pulse
```

`run.py` is the previously smoke-tested portable runner. Actual
benchmarks used the equivalent private runner with the approved 20-minute
resource lease and independent exogenous reference checks. Run baseline
V81 separately, then use `aggregate.py` with its local trace, directory
of variant run directories named `SG7_*` and an output path. Raw private
observations and hidden room occupancy are not included. 
`test_direct.py` accepts the built pulse notebook and includes 13
deterministic tests (legal generation, native veto, duty cooldown,
thermal rejection and acceptance despite an adverse predicted score).
All 13 passed.

## Measured effects

See `comparison.json` for full-period loss, command differences,
AHU run-time counts, actual electricity/fuel meters, daily/phase
breakdown, and controller counters. A lower total loss is better.

### Numerical dry-service fix and plant-aware pulse

The original direct joint arm exposed a numerical discontinuity: allowing
a candidate maximum/sum valve opening to exceed the zero native valve
opening by a small tolerance is not equivalent to keeping the shared
hot-water plant OFF. Tiny positive inverse-coil residuals activated the
whole HWS ten times (V81: zero) and added 43.54 kWh of measured gas in
this period. The arm is retained as a **failed diagnostic**, not a
qualified continuous-control result. The uncorrected broader arm was
stopped as soon as the issue was found.

The `joint_dry` and `broad_continuous_dry` variants explicitly preserve
an all-zero valve vector when native service is dry, then recompute
inverse thermal outcomes and costs with that exact constraint. This
prevents an unintended plant run; a new deterministic test asserts
zero in every proposed dry valve row even when inverse arithmetic
would generate a small positive request. All 14 tests passed.

The original direct pulse arm generated zero HWS run commands, but
actual gas nevertheless rose by 222.36 kWh, and the water setpoint
changed from native V81 at 86 intervals (51 major gas spikes). The
native water supply function can arm at room temperature below
`comfort_low + 0.25 K` and maintain a hot tank setpoint below
`comfort_low + 0.35 K`. The `pulse_plant` ablation uses that existing
native threshold plus adaptive prediction uncertainty as a floor
when generating cooling reserve, without changing plant logic itself.
All these variants remain research-only.

### Same-window results

| Arm | Matched steps | Mean loss | Relative to matched V81 | Changed command vectors | AHU-on intervals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact V81 | 4109 | 0.005357665 | 0.000% | 0 | 4736 |
| Direct joint (tiny reheat residue defect) | 4109 | 0.005404393 | +0.872% | 947 | 4736 |
| Direct four-step LP | 4109 | 0.005379120 | +0.400% | 1580 | 4727 |
| Forced bounded OFF | 4109 | 0.017679720 | +229.989% | 1574 | 3228 |
| Direct pulse/defer | 4109 | 0.006123649 | +14.297% | 1575 | 3059 |
| Direct joint, dry-corrected | 4109 | 0.005360962 | +0.062% | 1107 | 4738 |
| Broader continuous, dry-corrected | 4109 | 0.005428106 | +1.315% | 1578 | 4735 |
| Direct pulse, plant-aware reserve floor | 4109 | 0.005906610 | +10.246% | 1569 | 3123 |

Weighted loss components and physical meters (see JSON for full precision):

| Arm | Energy | Carbon | Discomfort | Fan kWh | Chiller kWh | Gas kWh | HWS run commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact V81 | 0.004312662 | 0.001022845 | 0.000022158 | 145.06 | 2217.12 | 18.83 | 0 |
| Direct joint (tiny reheat residue defect) | 0.004325694 | 0.001057726 | 0.000020973 | 145.61 | 2217.81 | 62.37 | 10 |
| Direct four-step LP | 0.004318867 | 0.001024338 | 0.000035915 | 142.38 | 2222.94 | 18.83 | 0 |
| Forced bounded OFF | 0.004260933 | 0.001010354 | 0.012408434 | 137.19 | 2194.82 | 18.83 | 0 |
| Direct pulse/defer | 0.004805535 | 0.001299002 | 0.000019112 | 169.67 | 2431.75 | 241.18 | 0 |
| Direct joint, dry-corrected | 0.004314842 | 0.001023293 | 0.000022828 | 145.60 | 2217.71 | 18.83 | 0 |
| Broader continuous, dry-corrected | 0.004369783 | 0.001036015 | 0.000022309 | 155.84 | 2237.09 | 18.83 | 0 |
| Direct pulse, plant-aware reserve floor | 0.004746100 | 0.001139151 | 0.000021359 | 167.64 | 2428.01 | 40.63 | 0 |

The uncorrected broader arm was stopped early after the numerical defect was discovered. Its partial receipt is not a full-period result. The LP option menu includes all-ON schedules; its selected_lp_pulse label is not evidence that an OFF schedule was planned or executed. Actual AHU-on intervals are reported separately.

No new production notebook was selected. V82 retains the V81 executable baseline.
