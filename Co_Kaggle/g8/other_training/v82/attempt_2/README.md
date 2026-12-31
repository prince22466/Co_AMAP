# V82 attempt_2 — deadline-aware opening and end-of-shift coasting

## Scope and reproducibility

This is research on the **reviewed compact V81**, not an update to the standalone V82 submission notebook. The frozen V81 reference is byte-identical to the merged notebook (SHA-256 `73869d11e0f1a60a673fa84204b0daa5470b3456f1f5b7b984aa314ada4ef1f4`). The earlier attempt_1 modifications are not included. Singapore 7 only, seed 184271, matched first 4,109 five-minute simulator decisions. The policy receives only the current public gateway observation and its own causal state. The independent evaluator checks exogenous timestamp/occupancy parity and legal actions, and scores official loss, energy, carbon and comfort. No raw sensor records, per-room true occupancy, evaluator-derived commands, or credentials are included here. The archived V81 trajectory is **not** a policy input. This does not test cold-weather preheating or cross-building transfer.

## Experimental mechanisms

- **Late/hard recovery:** the existing native opening LP already enumerates contiguous late starts and short early pulse patterns with adaptive per-zone response, physical capacity and terminal recovery constraints. Add nonnegative holding-cost coefficients to the existing electricity/comfort objective. A pre-opening cooling reserve created early is priced over the remaining pre-opening steps: `C_hold = sum_k chi_k (Z_k - T_k)`, with local thermal decay, outdoor temperature gradient and time-specific tariff in `chi`. The higher cost for earlier reserve is a proxy, not an actual meter. No extra cold-side relaxation; preserve the native first-interval legal recoverability and uncertainty checks. This is a linear objective with time-increasing cumulative holding cost, not a claim of a globally optimal nonlinear building trajectory.
- **Asymmetric hot-side risk:** replace the native linear positive hot excursion hinge with a convex piecewise-linear epigraph, including an uncertainty-offset copy. Strict: slopes 1,4,10,25 at 0.10,0.30,0.50 K; balanced: slopes 0.6,3,9,25 at 0.12,0.30,0.50 K. Preserve the native 0.65 K *predicted* soft ceiling, cold-side physical bounds and first-action checks. An actual measured temperature can differ from the forecast.
- **End-of-shift coasting:** compare a fixed-native-first-action reference with free first action over identical short future action menus. Reduce service toward an appropriate predicted comfort edge as the end approaches, without throwing away predicted post-horizon thermal debt. The LP retains AHU legal flow, pressure, SAT, reheat-free dry cooling and shared-airflow capacity; no new HWS operation or broad duty-cycling. Closing adaptive uses observed headcount decline and supported causal 55–60 minute count forecast, retains minimum uncertainty margin, and only relaxes locally corroborated vacancy. If reopening is predicted, remove that extra relaxation.
- **History-weighted opening:** use at least three complete previous matching-day posterior distributions, aligned to first observed building arrival, to shrink risk weight toward inferred room-specific opening exposure. No true labels, fabricated room identities or future information. Blend 50/50 with native risk weighting and keep a positive floor for all rooms.
- **Resource guard:** when the closing LP proposes an action, check both first-action sensible service and physically estimated first-interval fan/chiller electricity at current readings. Reject if either does not decline. Retain the native legal and robust comfort checks. This addresses evidence that the unconstrained risk-aware LP can *increase* early cooling although its modeled multi-step loss improves.

## Variant design

| Variant | Modification |
|---|---|
| late | Holding cost (including cold-start opening) |
| risk | Strict risk epigraph |
| close | Closing LP, nominal last hour |
| combined | All three initial mechanisms |
| late_known | Holding cost gated by at least one observed opening |
| risk_balanced | Gentler near-edge risk slope |
| close_direct | Accept a quantized first action with strictly lower sensible service, rather than requiring predicted total gain (other guards remain) |
| close_adaptive | Decline-triggered closing window up to 3 hours; supported forecast and vacancy risk |
| history_risk | Balanced risk plus history-derived room weights |
| history_late | History weighting plus holding cost and balanced risk |
| late_known_risk | History-gated holding cost plus balanced risk |
| close_guard | Adaptive closing plus first-interval resource/service guard |
| close_guard_wide | Resource guard plus limited extra recovery debt in the last horizon |
| close_guard_direct | Same, but allow direct physically guarded coasting without positive proxy gain |
| close_guard_norisk | Same wide guard but linear hot-side loss instead of convex risk |
| close_guard_cap | Explicit first-interval sensible-service reduction constraint, with native AHU commands fixed for first action |

All sixteen built notebooks are under the 1 MB Kaggle source-size threshold; the portable builder verifies exact hashes for each. Exact sources differ across waves and are selected in the builder. The compact notebook is generated, not committed. `build_receipt.json` records SHA-256 and size; `validation.json` records checks; `comparison.json` contains weighted physical loss and aggregate timing/meter results against like-for-like reference.

Run from repository root with the documented pinned simulator dependencies available:
```bash
python Co_Kaggle/g8/other_training/v82/attempt_2/build.py late /tmp/V82_A2_late.ipynb
python Co_Kaggle/g8/other_training/v82/attempt_2/test_a2.py /tmp/V82_A2_late.ipynb
# Choose your authorized wall-clock deadline, data path and machine.
python Co_Kaggle/g8/other_training/v82/attempt_2/run.py --mode v83 --steps 4109 \
  --case building_train_8/singapore_7 --seed 184271 --no-reference \
  --deadline DEADLINE_UNIX_SECONDS --out /tmp/sg7_late --notebook /tmp/V82_A2_late.ipynb
```
The portable runner can also independently produce the V81 baseline with the original notebook. Use the evaluator-side aggregate script with locally generated trace files; the published file contains no trace rows. This run did not submit to Kaggle or change V81/V82 submission behavior.

## Matched closed-loop result

V81 baseline mean loss **0.005357665198**. 16/16 executed arms completed 4,109 identical exogenous steps. Lower is better. A tiny single-scenario gain is not evidence of transfer.

| Variant | Steps | Mean loss | Change vs matched baseline | Electricity delta kWh | Comfort delta % | Peak occupied excursion K |
|---|---:|---:|---:|---:|---:|---:|
| history_late | 4109 | 0.005356261 | -0.0262% | -0.350 | -2.90% | 0.2335 |
| close_guard | 4109 | 0.005357181 | -0.0090% | +0.033 | -2.31% | 0.2195 |
| close_guard_norisk | 4109 | 0.005357181 | -0.0090% | +0.033 | -2.31% | 0.2195 |
| close_guard_wide | 4109 | 0.005357181 | -0.0090% | +0.033 | -2.31% | 0.2195 |
| history_risk | 4109 | 0.005357665 | +0.0000% | +0.000 | +0.00% | 0.2195 |
| late_known | 4109 | 0.005357665 | +0.0000% | +0.000 | +0.00% | 0.2195 |
| risk | 4109 | 0.005358196 | +0.0099% | +0.848 | -6.39% | 0.2194 |
| combined | 4109 | 0.005358690 | +0.0191% | +0.581 | -1.19% | 0.2335 |
| late | 4109 | 0.005359371 | +0.0318% | +0.778 | -0.61% | 0.2341 |
| late_known_risk | 4109 | 0.005359646 | +0.0370% | +0.632 | +2.30% | 0.2195 |
| risk_balanced | 4109 | 0.005359646 | +0.0370% | +0.632 | +2.30% | 0.2195 |
| close_direct | 4109 | 0.005361510 | +0.0718% | +1.549 | +0.97% | 0.2194 |
| close | 4109 | 0.005362065 | +0.0821% | +1.943 | -0.38% | 0.2195 |
| close_guard_direct | 4109 | 0.005363307 | +0.1053% | +2.577 | -1.26% | 0.2203 |
| close_guard_cap | 4109 | 0.005364421 | +0.1261% | +1.728 | +12.62% | 0.2313 |
| close_adaptive | 4109 | 0.005423183 | +1.2229% | +28.650 | -10.85% | 0.1957 |

Best completed arm: **history_late**, -0.0262% vs V81, mean loss 0.005356260545. The V82 notebook remains unchanged pending a materially better controller and independent validation.

Opening 05:00–06:30 and closing 18:00–19:00 account for 9.34% and 4.45% of baseline weighted energy + carbon; main occupied hours account for 86.03%. Baseline scored discomfort accounts for just 0.414% of total loss. Reducing the modeled thermal risk alone cannot achieve the 8% reduction target.

The plain late-start arm saved 0.4006 kWh at its first changed action, but 0.3844 kWh of that saving was offset by the following 11 intervals; after two hours it had spent 0.0154 kWh more. These are matched closed-loop sequences, not same-state one-step counterfactuals.

The unconstrained adaptive closing LP selected 955 AHU actions but increased closing-period loss by 35.0%; its first modified action consumed 0.0712 kWh more electricity with identical scored discomfort. The resource-guard arm vetoed 1,539 options that failed its immediate resource/service requirement and selected only eight AHU actions. The final explicit cap arm searches for first-action coasting within the LP instead of relying exclusively on post-optimization rejection.

All measurements in this folder are evaluator-only. The duration authorization was 30 minutes and no hosted submission was made. Daily and opening/closing splits are in `daily/`; `diagnostics.json` reports cumulative loss and energy differences following the first command divergence.
