# V79 – causal selected-action feedback (experimental)
 
V79 is built from the exact published V78 notebook (SHA-256 `f3dcc04e055b4e9ba49e3c33bddb82f20c9c8d0cfa6cf4acd6643c5a349f79cd`). It does not replace V78 or change the competition objective, the native vacancy permissions, or the V78 learned opening overlay.

## Problem and design

V78's thermal-response estimator already learns from new readings, but its MPC safety margin has a hard maximum near 0.095 K and its selected action's multi-step forecast is not explicitly calibrated. In low-load cooling, small prediction errors can cause unnecessary cold-room service or exceed the occupied upper boundary. V79 is a conservative first experimental feedback layer:

- At step k, retain a three-step **held-action** temperature forecast based on the actually selected dry-coil action, native gain, thermal memory and idle prediction. Verify the final float32 commands after the shared plant transaction. Track each AHU's full signature (run, SAT, pressure, recirculation, room dampers and valves).
- Use public measured temperature at k+2 for the first commanded interval, k+3 and k+4 for the second and third. Longer forecasts are discarded for the affected AHU if an intervening command differs, the public headcount changes, or weather moves materially. Observation discontinuities clear the ledger. Missing data, heating/reheat, unsafe planner contexts, opening/holiday and no-service paths retain native behavior. No actual score, room-level occupancy labels, or future readings are supplied.
- Keep a bounded, per-room rolling history of signed residuals by horizon (36 records/horizon, float32). A conservative finite-sample 90th-percentile tail becomes available after at least 12 valid samples. Estimate hot and cold directional errors separately, rejecting impossible/nonfinite residuals; limit new margins by a fraction of the legal band width rather than a fixed K target. New margins can tighten but never relax native room bands; native vacancy authority is unchanged.
- For ordinary dry-coil cooling, pass the supported learned margin to the existing coast safety checks. Add only **incremental** potential comfort excursion to each candidate's native cost for supported horizons 1–3, weighted by the existing causal room-readiness urgency if available. No decrease of existing comfort penalties, independent native feasibility checks, or changes to tariffs, energy costs, disabled/fallback paths, limits, or opening logic. Heating/mixed-load target changes are explicitly outside this experiment.
- The held-action forecast is deliberately separate from a receding-horizon planner's hypothetical continuation. We calibrate only observations under the executed/verified action history; an unexecuted alternative's outcome is never invented. Error tails are a conservative proxy for risk, not guaranteed confidence intervals or an identified causal effect for new actions.
- `V79_FEEDBACK_ENABLED=False` disables the new behavior for ablations.

## Follow-up code review (29 December)

Three reproducible defects in the initial draft were corrected:
1. A learned cold-side margin could raise the lower target above a previously coasting room's idle temperature, introducing positive heat demand. Bound the new lower target by idle and abstain if any room already requests heat.
2. A closed reheat valve is not sufficient to classify a command as cooling; warm supply air was entering the cooling residual history. Require the selected modeled dry-coil action to be non-warming relative to idle for the entire AHU, and discard pending feedback across mixed-load or invalid safety paths.
3. An incomplete room map could admit V79 corrections, and the ledger could learn in planner-blocked contexts. Require the complete native map and native planner guards while observing, staging, applying and confirming feedback; discard pending forecasts for a final storage fault or unresolved storage state.

The three targeted regression tests fail on the original PR head and pass on the corrected overlay. These restrictions are behavior guards, not claimed optimization gains. The standalone notebook is rebuilt from the exact V78 parent, and the fixed-input parity replay is distinct from a physical closed-loop benchmark.

## Reproduction

```bash
python Co_Kaggle/g8/other_training/v79/build_v79.py \
  "Co_Kaggle/g8/submissions/submission-nb - Version 78.ipynb" \
  "Co_Kaggle/g8/submissions/submission-nb - Version 79.ipynb"
python Co_Kaggle/g8/other_training/v79/test_feedback.py
```

The notebook is self-contained and keeps the original simulator gateway. `replay.py` is an optional evaluator-side public-input regression script; its source trace is not required for inference. Its raw private trace is not published. It verifies V78 and disabled V79 match the original recorded actions, and checks enabled V79 returns valid commands. Because later replay inputs come from V78, this is **not** a closed-loop performance test.

## Acceptance gate

Before promoting V79, run paired full 8,640-step episodes with frozen V78 on multiple buildings and weather conditions, including unseen climates, both heating and cooling. Report cold-start and later-sample performance, qualified coverage by horizon, prediction calibration, action changes, total loss, energy cost, carbon, occupied discomfort, worst-room excursions, opening/rebound and maximum callback time. Require improvement in mean total loss without higher aggregate or peak occupied discomfort; investigate worst cases and enforce hosted runtime. Evaluate candidate changes against measured closed-loop outcomes, not forecast metrics alone. A lower prediction error on historical data by itself is insufficient.

No claim of a Kaggle score, full closed-loop improvement, or independent generalization is made by this PR.
