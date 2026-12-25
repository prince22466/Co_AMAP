# Independent V72 research-only prefix comparison

**Failed controller acceptance. Do not promote.** Both the earlier calibration coverage gate and the subsequent independent paired controller comparison fail. No model selection, threshold relaxation, retraining or rerolls followed either outcome.

## Independent protocol and integrity

Frozen model `22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938`, corrected experimental V72 notebook `bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f`, exact V71 e119 parent `e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23`. The exact source freeze `6b5df7e0deec8f092b91a80eb0d5721190a172775c49625cb499c3b0a1f66028` was prepared before opening either registered role view. Selected transfer-augmented count filter + cross-fitted reliability admission score and threshold `.9351735468110974` unchanged from CAL. Ordinary view `e49e710e6c8ed874a7e75c925cb19047875fa6ec601fe95db2ed08e57a85ce47`; distinct synthetic-transfer view `c0b40d86619c07569c4f261fbfe2a02175e3c957ade53f29d400141291fe7cc5`.

All twelve actual simulator arms completed exactly 864 decisions each: 3 ordinary and 3 synthetic-transfer geometries, paired fresh V71/V72 with same weather, geometry, occupancy and convection seeds. Current public-headcount room labels, rewarded interval labels, raw schedule and timestamps match exactly in every pair; each arm checks 862 exact observation/reward t+2 matches, selected actor state and physical gateway/issued-command alignment. No evaluation outcome was used to select/rank candidate weights or thresholds. Ordinary and transfer panels are **not pooled**. None of these 864-decision prefixes is an official full 8,640-decision competition result or field trial.

- Exact aggregate paired report `records/independent_prefix_comparison.json` SHA `0486018158e5d8d500bb1d8e0f7ff1d08b6ffe27581c60061042076c4ec90d32`.
- Derived aggregate model-component comparison `records/independent_component_aggregate.json` SHA `fb221bdbc9d85b4a6092c360b87dc67a5bc3df65c56ba912f5fdf15b5c2c073c`.
- Portable complete aggregate receipts and original execution-digest index `records/independent_receipt_index.json` SHA `6ed9b6d190045d7ef637a3f81acc53c375767f0532b069d2510e032e8880f801`. Original local input path keys are relocated explicitly; original receipt SHA, all actual source/asset/action/label/reward and raw-diagnostic digests preserved. **Raw held-out labels/features/actuator trajectories are not included.**

## Controller performance: actual paired score terms

Equal-case means; lower is better. Energy means the weighted energy-cost component; raw simulator-accounted gas+electric kWh is reported separately.

| Panel | Metric | V71 | V72 | V72 relative change |
|---|---|---:|---:|---:|
| Ordinary (3) | Loss | .00813443 | .00837370 | **+2.941% worse** |
| | Energy cost | .00199777 | .00200616 | +.420% |
| | Carbon | .00500367 | .00500705 | +.067% |
| | Discomfort | .00113298 | .00136049 | +20.080% |
| | Raw kWh | 454.1963 | 454.6840 | +.107% |
| Transfer (3) | Loss | .00352078 | .00350494 | −.450% |
| | Energy cost | .00138030 | .00137920 | −.080% |
| | Carbon | .00195278 | .00195850 | **+.293% worse** |
| | Discomfort | .00018769 | .00016724 | −10.897% |
| | Raw kWh | 206.3155 | 206.7677 | +.219% |

| Case | Loss relative change | Actual changed gateway actions | Strict occupied/tail gate |
|---|---:|---:|---|
| va01 | +9.590% | 242 | Fail: worst cold .343→3.082 K, opening worsens, 7 >2 K vs 0 |
| va02 | exact tie | 0 | Exact tie |
| va03 | −1.466% | 292 | Fail: >2 K cold ticks 13→21, opening cold ticks 28→42 |
| va-transfer01 | −1.663% | 19 | Tails nonworse, but energy and carbon both rise |
| va-transfer02 | exact tie | 0 | Exact tie; two learned widening proposals do not change actual action |
| va-transfer03 | +1.080% | 139 | Fail: worst hot .432→.755 K, discomfort up |

All 43 ordinary learned projected vacancy room-ticks were widened and had reduced simulator-modeled actual zone airflow relative to native V71; 19 were actually occupied in the rewarded interval. Transfer had 32 projected and widened ticks; only 17 reduced reported airflow, including 1 actually occupied. These are real changes in final emitted commands and official simulator reward-reported airflow, not just prediction differences. Overall changed gateway actions: 534 ordinary, 158 transfer. No joint reduction in energy/carbon while preserving discomfort and all occupied/opening tails.

## Occupancy model performance independent of controller feedback

Use the V72 model in factual shadow on **exact same V71 causal features**, not a different thermal history. Then report V72 only on its own actual closed-loop trajectory separately. Joint-correct vacancy means both observed-current and rewarded-action room labels zero. Precision/coverage must be considered together; zero calls do not mean perfect classification.

| Panel | Predictor / actual policy | True calls | False calls | Precision | Recall of true joint vacancy |
|---|---|---:|---:|---:|---:|
| Ordinary (1,138 true joint-vacant room-ticks) | V71 native | 189 | 41 | 82.17% | 16.61% |
| | V72 factual shadow fixed projection | 16 | 7 | 69.57% | 1.41% |
| | V72 actual closed-loop admission | 24 | 19 | 55.81% | 2.11% |
| Transfer (2,339 true joint-vacant room-ticks) | V71 native | 105 | 46 | 69.54% | 4.49% |
| | V72 factual shadow fixed projection | 27 | 2 | 93.10% | 1.15% |
| | V72 actual closed-loop admission | 29 | 3 | 90.63% | 1.24% |

False runs (joint): ordinary native 1 run /205 room-minutes (longest205), shadow 6/35 (longest10), actual V72 14/95 (longest10). Transfer native 8/230 (longest80), shadow 2/10 (longest5), actual V72 3/15 (longest5). In ordinary, fixed learned policy loses substantial valuable native coverage and has lower precision; in transfer, precision and false-run duration improve, but almost all potentially useful true vacancies are rejected.

Retrospective matched-coverage ranking **only** on factual V71: with exact ordinary native budget230, learned rank yields 152 true/78 false vs native 189/41 (worse). With exact transfer budget151, learned rank 118 true/33 false vs native 105/46 (better). These are diagnostics, not a held-out threshold change or deployable new policy.

### Continuous prediction metrics

All 5,184 ticks per policy model supported (all 6×864), all positive-aggregate room predictions covered: ordinary 5,616, transfer 6,956. Model expected current count obeys exact publicly observed aggregate to numerical precision (max absolute error ≤7.11e−15). Proper probabilities and count metrics are supported-cohort, not selected-vacancy-only.

| Cohort / model | Ordinary current count MAE | Transfer current count MAE |
|---|---:|---:|
| Native count estimates on common native-available & learned-supported cohort | 1.223 (n=2,160) | 1.061 (n=2,894) |
| Learned factual shadow on same common cohort | .485 | .623 |
| Uniform headcount per room on same common cohort | .518 | .726 |
| Learned factual shadow, all positive aggregate | .549 | .555 |
| Uniform on all positive aggregate | .593 | .721 |
| Learned actual closed-loop V72, all positive aggregate | .683 | .558 |

A learned room count predictor offers useful localization in several factual scenarios, especially synthetic transfer, but ordinary closed-loop error worsens from .549 to .683 and is worse than a uniform allocation (.593). Controller feedback changes thermal evidence; this is not a controlled alternate-action inference guarantee.

Factual action count MAE ordinary .585 vs current learned-count persistence .594, transfer .608 vs persistence .601; action vacancy probability Brier ordinary .118 vs current-vacancy persistence .128, transfer .176 vs persistence .186. Actual V72 action MAE ordinary .699 / transfer .611, action-vacancy Brier .138 / .178. Therefore a better calibrated probability need not imply better future expected-count precision or useful closed-loop action decisions.

Independent transfer labels contain **169 true zero-net room-transition ticks /473 changed-room observations** (ordinary none). On the 473 observed-next-tick changed-room observations, learned factual now-count MAE .758 vs uniform .860, actual V72 .760. This supports transfer-aware count tracking, not controller promotion. The model was never fit or recalibrated on these labels.

## Conclusion

Preserve V71/native occupancy as performance baseline. V72's genuine learned count/probability model, transfer-data design, reliability calibration and independent failure are useful research artifacts. The direct full replacement is unqualified: failed locked CAL coverage, poor ordinary precision/closed-loop drift, catastrophic cold tail in one ordinary case, and explicit joint energy/carbon/comfort failures. Do not merge as a promoted submission or lower thresholds based on this independent study. Any future controller research must have a new fit/calibration and untouched evaluation partition, with strong simple baselines and matched coverage, and evaluate actual changed service and occupied-opening safety.
