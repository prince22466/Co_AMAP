# V82 attempt_1 — discrete/continuous AHU coordination

## Question

Can whole-AHU coast/duty-cycling, regime-dependent outdoor-air recirculation,
minimum static pressure, and supply-temperature reset lower loss relative to
the cleaned adaptive V81? Prince requested the same Singapore 7 first
4,109-step period used in our earlier comparisons. This is a simulator-only
research experiment; no real-building ventilation rules are changed.

The baseline is the reviewed compact V81 merged in PR #320 at
`b6a0012b87f65a141b4d49b056b3a300b92d1e14`. All policy variants retain its
model payload, public-observation entry point, native adaptation, safety and
common water transaction. No archived observations, scores or actual
per-room occupancy enter a controller. The simulator seed is 184271.

## Experimental arms

- `coast`: add an entire-AHU OFF candidate when all rooms are within the
  adaptive two-step passive thermal envelope.
- `continuous`: jointly propose legal airflow, recirculation, SAT, static
  pressure and reheat combinations using an inverse room-service target.
  Compare operating cost and native common recovery forecasts, not just
  one-step energy.
- `joint`: both of the above.
- `pulse`: generate a cooling reserve before one or more future OFF steps
  from the affine passive temperature recurrence; rank with the native
  common rollout and adaptive comfort uncertainty.
- `pulse_relaxed`: also allow a bounded one-step defer candidate when a
  legal next-step cooling action can recover the predicted small excursion.
- `cycle_lp`: an explicit four-step, room-level cooling LP over eight
  candidate AHU patterns. The reference fixes V81's first action but gets
  the *same* future pattern menu. The alternative must pay for its
  reserve, recovery and terminal thermal debt. This is a research solver;
  its additional runtime is not accepted automatically.

The alternative probe notebooks are **diagnostic only**. They never enter
the V82 submission notebook. A matched-state physical counterfactual
forces a single legal candidate for one step (the relaxed bounded
direct-OFF probe is deliberately allowed to incur comfort loss in the
simulator) and then restores unmodified V81 for the common 24-step
continuation. They measure actual outcomes of rejected actions. They
are not deployable control policies and must not be submitted.

## Reproduce

From the repository root with the official simulator data, NumPy/SciPy
environment and original V81 files available:

```bash
python Co_Kaggle/g8/other_training/v82/attempt_1/build.py joint /tmp/V82_joint.ipynb
python Co_Kaggle/g8/other_training/v82/attempt_1/run.py \
  --mode v83 --steps 4109 --case building_train_8/singapore_7 \
  --no-reference --notebook /tmp/V82_joint.ipynb \
  --deadline YOUR_AUTHORIZED_UNIX_DEADLINE --out /tmp/attempt1_joint
```

The builder verifies the pinned V81 SHA256 and every regenerated notebook
SHA256; model parameters are unchanged. `build_receipt.json` records the
exact tested notebooks and all are smaller than the Kaggle 1 MB source cap.
No new hosted Kaggle acceptance is claimed. The portable runner was
smoke-tested for two physical callbacks; the benchmark runner was its
equivalent with the run's approved machine/deadline guard.

For the diagnostic pulse branch, build `pulse_probe`, run baseline V81
to create the local evaluator trace, then use `branch.py` with
`--probe pulse --indices branch_probe_selection.json`, the absolute
notebook path, baseline trace path, output directory and deadline.
For a direct OFF diagnostic use `direct_off_probe` or
`direct_off_wide_probe`, `--probe direct_off` and the corresponding
selection JSON. The branch runner replays V81 and verifies identical
actions, loss and exogenous occupancy, then forks the causal state before
the selected action, restores native feedback one tick later, and
compares 1, 6, 12 and 24 steps. The portable branch runner was smoke-tested
on one matched decision (all three AHU arms). No raw public reading
vectors, hidden occupancy labels or complete command vectors are
published here.

`test_coordination.py` provides nine deterministic tests when given the
built pulse notebook. These include native planner vetoes, uncertainty,
cold/hot room coasting vetoes, legal projected candidates, and pulse
generation on a synthetic fixture. `aggregate.py` generates aggregate
comparison and branch receipts from local traces.

## Results

See `comparison.json` (matched closed-loop loss and complete vector
digest, controller counters and meters) and `branch_aggregates.json`
(counterfactual physical effects; not an episode score).

All six experimental closed-loop controllers and compact V81 completed
4,109 matched physical callbacks (2023-10-15 06:05 through 2023-10-29 12:25).
All matched the original V81 action-vector digest
`dcf1f2e7fe63c9bc892d8970bc4d4bcdf9a43cce3671c478e8a6a5bfdaed6608`.
The physical rerun therefore also independently reproduced the prior
winning V81 trajectory.

| Controller | Mean loss | Changed vectors |
|---|---:|---:|
| Compact V81 | 0.005357665198 | 0 |
| Strict whole-AHU coast | 0.005357665198 | 0 |
| Continuous coordination | 0.005357665198 | 0 |
| Joint | 0.005357665198 | 0 |
| Thermal-reserve pulse | 0.005357665198 | 0 |
| Relaxed pulse and defer | 0.005357665198 | 0 |
| Four-step cycle LP | 0.005357665198 | 0 |

All share weighted energy 0.004312662023, carbon 0.001022845254,
comfort 0.000022157919, worst occupied excursion 0.219482 K.
The continuous arms generated 16 cheaper immediate-resource candidates;
all lost at common continuation ranking. Strict OFF never qualified.
Each pulse arm generated 7,101 raw proposals, scored 3,162
bounded-menu rows, and selected none. The cycle LP performed 48,737
solves across 3,749 eligible AHU dispatches and selected none. Controller
time was 66.0 ms mean for V81 and 93.3 ms for the LP arm in these
concurrent runs, not a controlled isolated speed benchmark.

### Why there was no gain in Singapore 7

V81 already used minimum 200 Pa pressure in 4,723/4,736 active AHU
intervals (99.73%), maximum 70% recirculation in 4,720/4,736 (99.66%),
and minimum 285 K SAT in 4,111/4,736 (86.80%). It issued no hot-water
run commands, so simultaneous cooling and commanded room reheat was
not present in this particular trajectory. Official meters reported
145.06 kWh fan electricity, 2,217.12 kWh chiller electricity, and
18.83 kWh boiler gas; fan power is 6.14% of fan plus chiller electricity.
Lower pressure and reheat avoidance therefore have little remaining
opportunity in this scenario. The cold-climate ventilation-tax
hypothesis is not evaluated by the final Singapore-only comparison.

In 20 sampled states with identical native continuation, a rejected
pulse produced a distinct first command at 14. All 14 increased actual
loss after 24 steps. Their summed local 24-step extra loss was 0.1937013
(including 0.0267108 extra discomfort), versus 0.3707581 added over
the first interval. These are non-additive matched counterfactual
differences, not episode improvement. The reserve did not repay its
immediate cost under V81 recovery.

**Decision:** keep the V82 submission notebook as the exact compact
V81 executable baseline. Retain all attempt_1 source and receipts as
research only. Do not incur the additional solver work in submission
when no command changed or loss improved.

### Direct shutdown counterfactuals

In 12 matched states, each of the three AHUs was separately tested for one OFF interval, then V81 controlled the 23 following intervals. In the strict bound probe, none of 36 arms qualified. A wider, evaluator-only bound changed 22 of 36 arms; 0/22 reduced measured 24-step loss. Across those changed, non-additive arms, total extra loss was 0.655852, including 0.674492 extra discomfort; weighted energy plus carbon delta was -0.018640. The one-step forced OFF action is not a deployable policy. The measured result supports using passive drift and future recovery, rather than current deadband membership alone, to judge AHU OFF.
