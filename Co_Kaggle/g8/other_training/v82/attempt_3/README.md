# V82 attempt_3: online physics-normalized features, causal identification and covariance

## Scope

Frozen compact reviewed V81 notebook SHA-256 `73869d11e0f1a60a673fa84204b0daa5470b3456f1f5b7b984aa314ada4ef1f4`. Identical local Singapore 7 (building_train_8/singapore_7) seed 184271, first 4,109 five-minute steps. The entire building_train_8 layout is excluded from fitting and calibration. This is an experimental research branch only; V82 submission remains unchanged. No hosted Kaggle run or submission. Raw training and evaluation sensor rows, true occupancy and loss trajectories are local evaluator data, not controller inputs or published artifacts.

## Methods

1. **Matured command alignment.** V81 already stores the t-2 observed HVAC command pair and t-1 pending command, and receives a delayed room sensor. The measured heat exchange for t-2 is `Q = intercept - conductance * T_measured`. Compare the old forecast to the new temperature before any updates. Do not shift again. The gateway headcount is also exactly two evaluator intervals behind in the measured matched sequences; the signed pulse tree predicts the previous observed aggregate transition, hence training target `Y[t-3]-Y[t-4]`.
2. **Per-room RLS:** model the mature temperature difference as
   `deltaT = theta0 * previous_deltaT + theta1 * deltaQ + theta2*(T_out - T_last)/10 + theta3*(T_slab - T_last)/4 + theta4`.
   Predict the temperature implicitly because `Q=I-A*T`. Use a bounded thermal memory/gain, envelope/slab coefficients and small drift. Form the standardized innovation from the forecast error and pre-update posterior predictive variance `S = R + phi.T P phi / (1 + gain * A)^2`. Preserve the noise floor, robust Huber measurement weighting, covariance symmetry, and test finite updates. Forgetting-factor RLS updates only on sufficient measured HVAC/thermal excitation with unchanged public aggregate count and causal contiguous clocks; skip schedule-transition samples. The native-aligned forecast remains the immutable comparison. An independently fitted **native residual correction** estimates only incremental error around the original mature prediction, with bounded residual parameter covariance. Native state is changed only on rooms whose successive prequential errors and interval coverage support it.
3. **Tree input formats:** raw refit (retraining ablation), dimensionless normalized refit (replace thermal-unit features with local gain/uncertainty-scaled values and add 12 prequential RLS features), and augmented refit (retain native raw features while adding those 12 and six standardized mature native forecast error features). The same transformation is used for fitting/inference. Do not inject normalized values into frozen split thresholds. Pulse likelihood and heat classifier/Poisson count regressor are independently fitted; isotonic heat occupancy calibration uses a separate building layout.
4. **Covariance in the LP:** pass calibrated local posterior variance to the existing opening LP's hot-side risk epigraph and readiness margin. The hard physical limits, native feasibility and severe comfort checks are retained. The RLS uncertainty can decrease with excitation or increase under model errors; no blind day-count schedule. A variance-only ablation uses the calibrated **native** prediction residual and excitation-qualified parameter covariance even if the RLS correction does not improve the point estimate. It does not confuse corrected residual uncertainty with a native forecast.
5. **Isolation:** native baseline, RLS forecast correction, native residual correction, covariance coupling, raw versus normalized versus augmented trees and combinations are evaluated separately. The user-facing score is actual closed-loop loss on the matched Singapore 7 record, not a fitted model's proxy. Exact commands and observed losses from the instrumented collector must match frozen V81 before using its target labels for diagnostic-only evaluation.

## Reproduce

Use the repository's pinned simulator dependencies (Python 3.12). `source_v1` is the exact collector implementation; the top-level `physics.py`, `patch.py`, `addon.py` and `build.py` construct experimental policy variants. Model weights use portable numerical HGB arrays (no raw records or pickle). The collector and evaluator require the local official simulator. `fit.py` refuses the target building layout, uses separate fit, calibration and held-out diagnostic layouts, and writes weights and model parity receipts. Choose an authorized deadline and local compute resource; the research run is time-bounded, not a Kaggle submission.

Example from repository root (choose a future authorized Unix deadline and an output path):

```bash
A3=Co_Kaggle/g8/other_training/v82/attempt_3
python "$A3/test_physics.py"
python "$A3/restore_models.py" /tmp/a3_models.npz
python "$A3/restore_conditional.py" /tmp/a3_models.npz /tmp/a3_conditional_models.npz
python "$A3/build_for_mode.py" norm_heat /tmp/a3_norm_heat.ipynb "$PWD"
V82_A3_MODEL_PATH=/tmp/a3_models.npz python "$A3/run.py" --mode v83 \
  --steps 4109 --case building_train_8/singapore_7 --seed 184271 \
  --deadline DEADLINE_UNIX_SECONDS --no-reference --out /tmp/sg7_norm_heat \
  --notebook /tmp/a3_norm_heat.ipynb
```

The conditional-count variants use `/tmp/a3_conditional_models.npz` instead. For a fresh reference run, use the unmodified V81 notebook with no model environment variable. An evaluator-side reference trace can optionally be passed to `run.py --reference PATH`; the simulator policy never reads it. To reproduce the matched aggregation, use a research run directory containing `SG7_base_4109/trace.jsonl`, variant directories, and the published public `action_map.json`. Training collection should use the exact collector notebook built for `collect_baseline`, with explicit `--repo`, `--nb`, `--case`, `--steps`, `--out`, and `--deadline` arguments. The fit/calibration/holdout split is recorded in `training_receipt.json`.

Each generated research notebook is hashed in `build_manifest.json`. The external numeric model asset is deliberate for experiments; no larger notebook is committed to submissions. If a candidate is ever promoted, the selected model heads must be embedded and a fresh standalone source-size/hosted-runtime review performed.

## Verified results

V81 baseline mean loss **0.005357665198**. 22 experimental arms completed all 4,109 matched simulator intervals; the instrumented collector and baseline-prediction run are diagnostic-only, not alternative controllers. Lower loss is better. The best single-scenario result is not proof of transfer or a leaderboard score.

| Variant | Matched steps | Mean loss | Change vs V81 | Electricity delta kWh | Comfort delta % | Peak excursion K |
|---|---:|---:|---:|---:|---:|---:|
| raw_heat | 4109 | 0.005343353 | -0.2671% | -7.200 | +12.85% | 0.2043 |
| raw_heat_core_release_short | 4109 | 0.005343353 | -0.2671% | -7.200 | +12.85% | 0.2043 |
| norm_heat | 4109 | 0.005348392 | -0.1731% | -3.609 | -2.68% | 0.2516 |
| norm_heat_core_release_short | 4109 | 0.005348392 | -0.1731% | -3.609 | -2.68% | 0.2516 |
| raw_pulse_raw_heat | 4109 | 0.005349771 | -0.1473% | -5.131 | +19.69% | 0.2249 |
| aug_pulse_aug_heat | 4109 | 0.005351774 | -0.1100% | -3.997 | +17.38% | 0.2097 |
| norm_pulse_norm_heat | 4109 | 0.005352946 | -0.0881% | -1.256 | -5.86% | 0.2230 |
| aug_pulse_cond_heat | 4109 | 0.005353693 | -0.0741% | -3.206 | +17.56% | 0.2097 |
| base | 4109 | 0.005357665 | +0.0000% | +0.000 | +0.00% | 0.2195 |
| collect_baseline | 4109 | 0.005357665 | +0.0000% | +0.000 | +0.00% | 0.2195 |
| cov_variance | 4109 | 0.005357665 | +0.0000% | +0.000 | +0.00% | 0.2195 |
| id | 4109 | 0.005359750 | +0.0389% | +1.402 | -5.49% | 0.2146 |
| norm_heat_core_model | 4109 | 0.005362488 | +0.0900% | +2.195 | -1.13% | 0.2545 |
| norm_heat_core_model_core_release | 4109 | 0.005362488 | +0.0900% | +2.195 | -1.13% | 0.2545 |
| raw_heat_core_model | 4109 | 0.005362755 | +0.0950% | +2.438 | -2.62% | 0.2431 |
| aug_pulse_aug_heat_core_model | 4109 | 0.005363999 | +0.1182% | +2.083 | +6.82% | 0.2374 |
| aug_pulse | 4109 | 0.005364121 | +0.1205% | +2.630 | +2.02% | 0.2678 |
| cond_heat_core_model | 4109 | 0.005364867 | +0.1344% | +3.976 | -8.18% | 0.2172 |
| cov_adaptive | 4109 | 0.005365753 | +0.1510% | +3.204 | +3.40% | 0.2636 |
| id_residual | 4109 | 0.005367748 | +0.1882% | +1.026 | +34.10% | 0.2776 |
| aug_heat | 4109 | 0.005368880 | +0.2093% | -6.325 | +118.73% | 0.7246 |
| cond_heat | 4109 | 0.005373128 | +0.2886% | -5.144 | +126.42% | 0.7246 |
| cond_heat_core_release_short | 4109 | 0.005373128 | +0.2886% | -5.144 | +126.42% | 0.7246 |
| norm_pulse | 4109 | 0.005378036 | +0.3802% | +8.159 | +6.79% | 0.2183 |

Best completed experimental arm: **raw_heat**, -0.2671% vs V81 (0.005343352744); 5/10 high-load days improve. This is a local screened result on one scenario; V82 submission remains unchanged pending a materially better, independently validated controller.

### Physics and prediction findings

- Verified mature command alignment: moving the HVAC command one step forward is wrong. On frozen SG7, the documented mature-command RLS diagnostic MAE is 0.01956 K versus 0.50271 K for the one-step-advanced diagnostic (4,329 excited room comparisons). The gateway count matches the evaluator count at lag two exactly; signed-event labels for the pulse tree use the preceding transition.
- The pre-update predictive standard deviation in the standalone RLS contracts from 0.03780 K (day 1 median) to 0.01291 K (day 3). However, native V81 already predicts room temperature exceptionally accurately: 0.005585 K MAE versus 0.007875 K for standalone RLS across 122,640 room observations. Covariance contraction does not guarantee better point predictions or lower loss.
- Six fitting scenarios from layouts 1, 2 and 4; one separate calibration scenario on layout 5; two held-out diagnostic scenarios on layout 7. All layout-8 target data is excluded from fitting/calibration. On the two non-target held-out cases, pulse event AP: V81 0.9262, raw refit 0.9235, normalized 0.9255, augmented 0.9342. Heat count MAE: V81 0.16215, raw refit 0.09995, normalized 0.09894, augmented 0.09709. Conditional count regression (predict count given occupied) further improves held-out count MAE to 0.09452.
- On the untouched SG7 **prediction-only** trace, augmented pulse event AP is 0.99301 vs V81 0.97573 and departure AP 0.99221 vs 0.97048. Augmented heat count MAE is 0.18357 vs 0.19906. The separate conditional-count model improves both count MAE to 0.16110 and occupied-only MAE to 0.44332 (V81 0.48639). The latter uses calibrated occupancy probability times the expected count conditional on occupancy; its classifier and inputs are unchanged from the augmented head. These are matched prediction diagnostics, not closed-loop policy scores.

### Control interpretation

- A raw heat head refit is a matched retraining ablation, so a score improvement shared with the raw refit cannot be attributed entirely to dimensionless normalization. Increased model accuracy can also shift pulse likelihood magnitudes, the aggregate-conditioned occupancy posterior, the flow confidence margin and native selective room release decisions.
- The normalized heat head selected 1,234 selective service reductions vs 809 for V81 (on matched physical trajectories) and saved 3.609 kWh net. Model information thus did reach actions, although opening/closing recovery and the large core resource cost limited whole-period savings.
- The phase-gated variant uses the original heads outside an observed core regime and new heads within that regime; it does not reset or see future labels. A comparison is necessary because switching likelihoods changes subsequent latent occupancy states. The stricter core vacancy candidate requires independent pulse/flow/heat/future agreement and preserves the original two-step recovery/comfort checks. The short-service ablation adds a persistent vacancy streak and caps extra relaxation to 0.15 K; unsupported longer-horizon forecasts cannot provide fabricated evidence.

All tested model weights are numeric, reconstructed exactly using the manifests. The model assets, source, reproducible builders, aggregate loss/meter/prediction data, first-divergence recovery, and daily breakdowns are included. No hidden target labels, raw readings, past command schedules, or evaluator losses are used by the submitted policy.

Final paired check: conditional heat vs augmented heat produced the same command vector at 3,294 of 4,109 steps; first difference was step 1,574. Despite the lower prediction MAE, conditional heat alone increased mean loss 0.289% versus V81 and peak occupied excursion reached 0.725 K. With augmented pulse, conditional heat improved on V81 by 0.074%, but trailed augmented pulse + augmented heat. All three short-core release variants exactly matched their corresponding unrestricted heat models; the added qualification did not change actions. Restricting replacement heads to core hours did not beat the frozen baseline. The strongest raw refit achieved 1,294 selective reductions, compared with V81's 809, and 0.204 K peak occupied excursion (V81 0.219 K). It is not proof of transfer; the normalized model is not the best measured controller. The next research question is whether occupancy-weighted candidate scoring and continuous room service permission can convert a more accurate posterior into lower loss.
