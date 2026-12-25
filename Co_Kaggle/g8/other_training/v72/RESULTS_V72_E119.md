# V72 provisional e119 occupancy replacement: development evidence

**Status: experimental, not qualified.** The trained predictor improves several development ranking/count metrics, including actual synthetic same-total room transfers, but its conservative direct vacancy policy fails calibration coverage and loses native energy-saving calls in the known FIT integration smoke. No independent-prefix or 30-day claim is made by this record. The selected model, calibrated threshold and final corrected notebook are frozen; do not lower the threshold or switch model based on subsequent evaluation.

## Exact data

Revised V71 e119 parent `e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23`. The organizer-simulator generated factual corpus contains 15 complete episodes: 12 FIT (111,744 labeled room-ticks, including 3 exogenous room-transfer episodes) and 3 CAL (13,824). Total 125,568 room-ticks, 16,416 decisions. Every gateway count and two-tick reward/current label interval reconciles exactly; both actual preceding issued command slots, selected actor/response state and physical gateway tank are verified. No native occupancy cap, private labels, future observations, or counterfactual tank are used as model inputs. Original pre-repair reference data are archived separately, not duplicated into final training.

- Corpus verification SHA `3ee0f1cbfc6d34f26cb28eb816092526936a650cefca679e8e567c4126ca8df5`.
- Final data lock `final-e119-data-lock-run1/data_lock.json` SHA `b5a6cac10f28a46dfa510a070c0c73547feea2113f90ca01b540a587ab93bf0a` pins the exact 15 receipt/data/config tuples and original training code.
- Final trainer SHA `18cfb3ff774991bcc75c6a828d126a86c18b6a0dfaf713fdc2f0f06c70b5b4ad`.

## FIT selection (complete held-trajectory OOF, not independent test)

At identical 10% eligible positive-aggregate ranked coverage, equal-trajectory macro false joint-vacancy rate (lower is better):

| Method | All 12 | Original 9 | Transfer 3 | All macro AP |
|---|---:|---:|---:|---:|
| Original-only primary filter | 31.50% | 34.74% | 21.78% | .6285 |
| Transfer-augmented primary filter | 28.08% | 31.33% | 18.31% | .6648 |
| Transfer-augmented + cross-fitted logistic reliability | 26.82% | 30.72% | 15.15% | .6954 |

Predeclared FIT-only selection chooses **transfer-augmented + reliability** (regularization C=.01, learned event likelihood strength1). The augmented primary count filter reduces equal-group now-count MAE .5754→.5239 and action-count MAE .6076→.5589. On 277 true same-total transfer ticks / 673 changed room-count observations, lagged revised previous-count MAE .80782→.70962 (12.16% lower, improves all three transfer groups), current count MAE on the same lagged cohort .80926→.72146. These transfer events were absent in the original stock FIT/CAL. The reliability model changes the risk ranking, not the underlying coherent count outputs.

Frozen uncalibrated FIT checkpoint `final-e119-fit-run1/fit_model_uncalibrated.json` SHA `c31156c1f13245bb3e3322f47e1500c5333a465cee2788a7530c8ddacec88a56`. Includes all OOF model parameters, preregistered fold selection records, exact FIT input digests.

## Single locked CAL (all observed positive aggregate deployment eligibility)

Frozen final model `final-e119-model-run1/model.json` SHA `22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938`, exact report `final-e119-model-run1/calibration_metrics.json` SHA `27c09839a3091e4bd5e92389d022068cbe00368efb33efb02f1a489f919f0335`. Joint vacancy threshold `.9351735468110974`, fixed from all positive supported intervals including exact critical sensor validity and two actual preceding command slots; not restricted to native-service contexts. No post-calibration switch or relaxation.

- Native comparator: 583 correctly widened room-ticks, zero joint false calls.
- Learned direct replacement: **4 joint true calls, zero joint false, only 1/3 calibration groups**, 4/1,614 actual true joint vacancies (0.248% recall). Fails nominal ≥2-group positive-coverage gate and practical replacement coverage; zero observed errors with near-zero calls is not a safety guarantee.
- At retrospective 10% matched all-positive coverage, primary false counts `17 / 68 / 150` become reliability `24 / 62 / 78` (235→164 overall). Group probability AP `.901 / .580 / .559`. Now count MAE `.124 / .551 / .458`, action count MAE `.180 / .636 / .527` across three CAL groups. All 2,592 CAL ticks computationally supported. Count/probability predictors can be studied separately from the conservative binary admission rule.

## Engineering-only resource guard correction

Initial wrapper SHA `bfc40c618a8aaaac4d2f8bfcfde494ad67e17a132e346564dbfe81da524823c0` was preserved for reproducibility. A synthetic upward-count-jump fixture exposed an incomplete prospective allocation estimate; `future_summary` contains a dense R×(N+1)×N departure tensor, and previous-count normalization and signed-bin scans also need bounds. Corrected deployment-only guard SHA `a8357d80305c5b8812c98d03686514509f790ab7498e0f3216db1df890cf9d3d`; correction receipt `1db2fd943ab663e41a41cb28869c3ec39819ba92dd876cdd60fc764ab5ea6d93`. Learned payload exactly unchanged. Complete state reset on unsupported large-count frame, next supported frame equals fresh model; 13 synthetic/fixture tests pass including large jumps and supported parity. The guard checks estimated memory/work, not an occupancy cap.

Original numerical public-feature audit `a132eeb058b693a4a9e9ae61ac912ffe8818924567fa41c4d6951b8ac1e79f5b`. Corrected audit `574b32892d92a0dcf7764d71672f851146e8e762509d0abfa34fd03815a4b39c` demonstrates unchanged *projected numerical support* on all 16,416 FIT/CAL decisions and all 7,288 positive-headcount ticks. No label/prediction reread or re-calibration was performed for this correction. Corrected frozen experimental V72 notebook `bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f`, corrected build receipt `e9bebfc0516a98d75c15c8e6bfbef7f5f7ba4993b331e154146e3960d0ef5e48`.

## Actual paired known-FIT integration smoke

Only the registered **FIT-only** tr04 first144 decisions were exercised. An abandoned metadata freeze was never launched before guard correction. First corrected smoke evaluator attempt stopped on a reproducible reward-callback naming collision; no final result and no V72 launch. Preserve failed launch and log; evaluator-only closure fix, three pure metrics/callback tests, same known scenario retry under explicit authorization. Final smoke freeze `86213d67d2685e3e44a7c31210662f12d4d15216862baefff127752aba3b311b` binds corrected notebook, model and evaluator SHA `4bceceab07669eaf7f3c72fb9ac94eefcf6e9aacec0657ae310c1819e14061e9`. Both actual simulator arms completed, all selected actor/state/history hooks checked, exact archived V71 first144 action hashes and occupancy labels reproduced, paired room count/clock/reward-label hashes identical; 142 exact t+2 matches, external shadow matched the selected V72 model predictions. No held-out role view used.

| Metric | V71 | V72 | Relative change |
|---|---:|---:|---:|
| Weighted loss (smaller better) | .0018017959 | .0018031090 | +.0729% |
| Energy cost component | .0009272515 | .0009283244 | +.1157% |
| Carbon component | .0008549003 | .0008551405 | +.0281% |
| Discomfort component | .00001964405 | .00001964405 | exactly equal |
| Modeled total raw energy kWh | 29.15653 | 29.16988 | +.0458% |

9/144 final gateway actions changed, 37 continuous components (0 discrete), first change step135. V71 made 9 correct joint-native widened room-ticks and no false; learned V72 made **zero** projected/applied vacancy calls, thus removed correct native savings. Model-reported zone airflow volume rose 24,964.73→25,072.86 m³. All occupied tail metrics were nonworsened/exact, no discomfort improvement. All 144 model ticks supported, aggregate expected-count error ≤7.1e−15. On 915 room-ticks with both native-count and learned estimates available, learned now MAE .623 vs native1.262 but uniform aggregate division .413 was better. Median actual controller get_action was 6.7 ms V71 versus14.5 ms V72; separate shadow median8.9–18.7 ms (shared CPU load, small-scenario smoke only).

Completed receipts V71 `d1e64038c48dfe042aa4a00aafc258be069b776ecf69f319ce9541d67d2de378`, V72 `14cf2583e7f8f5643bc3d96a9bf0d9fe53e4d1524b6cd791142e593b53e33714`; comparison `347b3c0ac9b324912b316a56ccc8198a50f7c6ab7370d6dce370c5995e84c2c9` (`final-e119-smoke-corrected-retry1/comparison.json`). This is **known FIT integration validation**, not performance qualification. No source/weights/threshold tuning using smoke outcomes. The intended independent prefix study remains separate research only and cannot rescue failed calibration by selecting a different model.
