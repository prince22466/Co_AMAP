# V72 count-first online trajectory prediction (research only)

**Integrated prediction-only extension.** The standalone V72 notebook now exports two additional count-distribution predictors. The original frozen sequential sensor/count filter remains the causal observer and provides cold-start inference, previous-state transition, guard and admission. No HVAC policy change, no refit of that observer, no qualification or performance claim for the controller. Existing target projection, admission threshold, storage safety and first-arrival/reopening research remain unchanged. V73 is a separate sibling.

## Post-publication correctness review

Review of the original integrated notebook (`0898ccaa…297e`, PR revision `0759b4a5`) confirmed two actionable defects. (1) A shadow-only `ValueError` could reset the original occupancy state and suppress its valid admission, while a `MemoryError` could escape the organizer call. A failed optional-history deepcopy could also abort a speculative V71 tank transaction. These optional operations now fail independently: return a clear unsupported shadow result and discard only optional history; preserve every original guarded output and observer state. If only the bank fails to copy, the selected rollback actor starts a fresh optional bank without changing its original observer. (2) Direct `V72Backend.step` previously reset the shadow after a gap or changed room mapping, but had already advanced the original positional filter: same-size explicit reorder gave stale count estimates, and changing room count could raise a broadcast error. Valid mapping/count changes, noncontiguous or invalid clock intervals now reset the observer **before** advancing it. Invalid explicit identifiers abstain from shadow inference for that frame, retaining original outputs; the next verified mapping starts fresh to prevent latent-state contamination. The organizer already resets on new scenario metadata and chronological gaps.

Eight new adversarial organizer/standalone tests cover injected exception classes (including memory failure), selected storage rollback, room reorder/resize, ambiguous IDs and next-call recovery, invalid/duplicate/gapped clocks, weekly midnight, missing observations, and accessor freshness. All existing tests still pass. The 864-call three-day known-FIT engineering replay remains action- and observation-byte-identical, with unchanged correction/future activation; no scoring or model refit. See [review verification](research/postreview_verification.json). Frozen weights, archival results and controller projection are unchanged.

## What the new predictor does

1. The original frozen observer estimates a distribution over each room's count, constrained to the **currently observed** public building total. No room ID, hidden capacity, true room occupancy or city-specific schedule is learned online. Ordered public geometry/room keys only distinguish which local history belongs to which room.
2. Save the original inferred distributions and aggregate count at each actually observed five-minute slot. Maintain at most ten completed observed local weekdays and ten weekend days, separately. A partial first day contributes only its observed slots; no missing observations are imputed. Use the original count model rather than a corrected forecast as the evidence, avoiding self-reinforcing history.
3. Current inference: `clock10` averages corresponding slots in prior matching days and computes local room/category and pooled count-shape differences. The frozen two FIT-learned strengths are 0.37844951428912793 and 1.0, with support and posterior uncertainty shrinkage; these are global learned strengths, not building-specific values. Tilt the original present-count factors by the bounded correction, then condition once on the observed total. Existing impossible support stays impossible. Decode with the same aggregate-constrained product-of-marginals MAP used in the comparison. This is not a true full sequential joint-posterior MAP; it is an explicit reproducible joint assignment satisfying the observed total.
4. Future inference: `trajectory10` compares the inferred room and public aggregate traces from earlier slots of **today** with completed matching days (2h/6h and day prefix). Reweight past day/clock alignments using similarity, recency and uncertainty. At decision t, retrieve the completed historical slot for t+12 (60 minutes ahead). The future forecast is **not constrained by the actual future total**; each room's most likely count is its marginal mode. Fixed similarity kernels and offsets were predeclared, not trained on the independent test. Local histories and weights update online. A new pattern can still be difficult to identify from noisy indirect sensor evidence.

These are adaptive **count predictors**, not new arrival-event/reopening classifiers. All raw room labels were used offline only during FIT/evaluation; no actual room labels or realized future aggregate enter either online history or forecast.

## Public API and timing

`V72Backend.step(X, G, raw_schedule=None, *, room_ids=None, reset=False)` retains all original fields. `result['count_prediction']` is the new primary prediction API. Optional public unique scalar `room_ids` must be consistently ordered; changed verified mapping or room count starts a fresh observer and bank, as do detected clock gaps/duplicates. Default keys detect changes in public static geometry, so the caller must explicitly reset (`reset=True` or `reset()`) on a new building with indistinguishable metadata, indistinguishable room permutation, or any interval not observable from weekday/hour. Invalid explicit IDs abstain from the new shadow result without changing original outputs on that frame; subsequent verified identity recolds the observer. In the standalone notebook use `TransferPolicy.get_occupancy_prediction()` after `get_action()` to retrieve a defensive copy of the selected actor's latest prediction (None if its path did not infer).

| Field | Meaning |
|---|---|
| `current.distribution`, `count_values` | Per-room probability mass over count 0 through **current observed total**, evaluated for `[t−5,t)` |
| `current.expected_count` | Marginal count mean, sums to current observed total on supported frames |
| `current.map_count`, `map_supported` | Integer total-consistent MAP assignment and availability flag |
| `current.correction_applied`, `reason`, `observed_aggregate` | Whether history changed the present factor, fail-closed reason, known aggregate |
| `future_60min.distribution`, `count_values` | Marginal probability distribution for `[t+55,t+60)` when sufficient observed matching history exists |
| `future_60min.expected_count`, `mode_count`, `supported` | Mean and marginal most likely integer, or unavailable; no realized future-total input |
| `completed_observed_weekdays`, `matching_history_days` | Causal history support (partial observed previous day allowed); current matching clock slots |
| `controller_uses_prediction` | False. Original `expected_count_now`, `p_vacant_*`, `admit_vacant` and target projection have not changed. |

The shadow bank resets on scenario reset, unsupported original frame, invalid public clock, discontinuous five-minute clock, or changed room mapping. It returns the original posterior when corrected count inference is unavailable, abstains from future inference if history is insufficient or local midnight is crossed, and never invents missing slots. First observed day has no prior history. The caller must maintain continuous valid observation sequence and reset on scenario/time discontinuity; the bare feature API has only weekday/local clock, not a calendar date. No hidden assumed per-room count cap. Resource limits are engineering limits (32 MiB retained arrays, 16 MiB future scratch admission and bounded MAP work); original model's existing resource guard remains in force. Incremental fixed 24/72-slot ring and cumulative prior-prefix sums avoid re-scanning the full current day each step. Completed day arrays are immutable/sharable across speculative actor deep copies, while current slots and accumulators copy independently.

## Prediction evidence and limitations

Nine original long FIT buildings (54,432 decisions, 417,312 room observations), whole-climate folds; independently generated six new 21-calendar-day buildings (36,288 decisions, 266,112 room observations). The clock10 current correction was nominated on FIT only; the fixed future comparison was registered before the independent release. Exact corrected V71 provides observations in both. All original factor captures and time alignment verified. No prior held-out cases used for selection. This is simulator prediction evidence, not measured real-building, hidden Kaggle or controller evidence.

| Metric | Baseline | New | Change |
|---|---:|---:|---:|
| Current pooled integer MAP count MAE | .152131 | .149599 | 1.66% lower |
| Current occupied-only MAP count MAE | .55073 | .54482 | 1.07% lower |
| Current count RPS | .135682 | .134350 | .98% lower |
| Future 60-min marginal-mode MAE (same history support) | .242628 (clock10) | .234822 (trajectory10) | 3.22% lower |
| Future 60-min RPS | .176922 (clock10) | .170960 (trajectory10) | 3.37% lower |

Native-matched vacancy 627/703 unchanged. Current improvement is small, not universal: first day identical; day1 MAP slightly worse; stock slight regression. Same-positive-total false MAP switches increased 1,399→1,507/9,360, without a detected transfer gain; present model needs temporal movement refinement. Future expected-count MAE slightly worsened (.251709→.253467), and mixed-schedule future performance regressed. Future comparison uses 230,208 room-ticks with common support and a clock-only historical baseline, **not** the old 5/10-minute action model or a realized headcount. It is not proof of improved arrival/reopening or controller performance. Full [research results](research/RESULTS.md), archived [independent aggregates](research/original_fresh.json), [development aggregates](research/original_development_summary.json).

Streaming integration was audited against the already-scored frozen batch archive without fitting/selection: current posterior max abs error 3.65e−8; four room MAP assignments differ at two numerical ties but true absolute errors unchanged, so pooled count MAE remains exactly 39,810/266,112. Future modal counts and support flags exactly match the batch result, posterior max abs difference 5.96e−8. All 36,288 MAP sums exact. Streaming [parity/overhead receipt](research/streaming_parity.json): mean added shadow work .50–.76 ms/decision, p95 .93–1.74 ms; maximum retained arrays 2,499,936 bytes (~2.38 MiB); sampled deepcopy means .09–.15 ms. Two concurrent CPU workers, excludes original observer and simulation; not guaranteed competition throughput.

[Actual selected-policy engineering replay](research/activation_parity.json): 864 simulator calls over three days on a known FIT layout, identical original and extended action AND observation sequence hashes. All 864 calls entered targets (including overnight), all supported; 222 corrected frames and 564 available future forecasts, up to 2 prior matching days. No reward or count labels recorded or compared; no score claim. Invalid/missing history remains a conservative fallback.

## Rebuild and verification

Python 3.12; standalone notebook uses NumPy only for the new runtime. Historical immutable V72 package/manifests remain unchanged. The prior `rebuild_notebook.py` reproduces the **pre-trajectory corrected-parent** notebook (SHA-256 `4ce210457acdbc8d4f7fa502818e47f989853ce62a15c8c0937c62b52e6195cb`) and old e119 historical version via its existing flag. Use the exact pre-trajectory rebuilt artifact as the input to the new canonical builder:

```bash
V72=Co_Kaggle/g8/other_training/v72
python "$V72/verify_package.py" --unpack restored-v72
python "$V72/rebuild_notebook.py" --repo . --artifacts restored-v72 --out Version72-pre-trajectory.ipynb
python "$V72/trajectory_prior/build_notebook.py" --base Version72-pre-trajectory.ipynb --out Version72-rebuilt.ipynb
python "$V72/trajectory_prior/test_streaming.py"
python "$V72/trajectory_prior/research/test_trajectory.py"
# Point CO_AMAP_REPO to the competition checkout, V72_FIXTURE_NOTEBOOK to
# Version72-rebuilt.ipynb, V72_MODEL_ARTIFACT to restored-v72/records/model.json
# and V72_MODEL_SOURCE_DIR to V72/source to execute the real adapter regressions.
python "$V72/trajectory_prior/test_postreview.py"
```

[Canonical build receipt](notebook_build.json) pins base, appended code and exact original frozen weights/nomination. New notebook rebuilt twice byte-identically; prior corrected and e119 notebooks and receipts also rebuilt byte-identically. Both historical and new copies must be tested separately (`V72_FIXTURE_NOTEBOOK` in the historical `parent_rebase` suite points at `Version72-pre-trajectory.ipynb`, not the new canonical notebook). Existing guard/organizer/rollback 13 tests, 4 historical parent tests, 5 streaming tests, 6 portable research synthetic tests, and 8 post-publication adversarial tests all passed. [Reproduction verification](research/reproduction_verification.json) records FIT re-run and/cache parity.

## Research source and data access

`research/cache_factors.py` regenerates causal original posterior/factor caches from **separately authorized** simulator NPZ and restored original model. It does not open label arrays. Portable `research/benchmark_trajectory.py train` uses only registered nine FIT episodes; reproduces the original numeric FIT weights, nomination and fit receipt exactly (a portable JSON newline was removed to retain the original serialization); all integer OOF summary metrics match and float summations differ only at roundoff. No new weights fitted or selected using the frozen independent test. `research/benchmark_trajectory.py score` evaluates a separately frozen run when authorized. Research dependencies: NumPy, SciPy, joblib, threadpoolctl. Example commands, assuming an authorized external root with the compatible original `training_data_index.json` and NPZ archives:

```bash
python "$V72/trajectory_prior/research/cache_factors.py" /path/to/fit tr-count01 restored-v72/records/model.json /path/to/cache
# Repeat cache command for tr-count02 through tr-count09.
python "$V72/trajectory_prior/research/benchmark_trajectory.py" train /path/to/fit /path/to/cache fit-run
```

Original research input/capture hashes and frozen plan in `research/original_plan.json`, `research/original_freeze.json`; aggregate receipts only. The new long FIT and independent traces/labels/caches are **not included**. The pre-existing historical evidence archive remains unchanged, and no new raw telemetry is added. Exact original training/evaluation reproduction requires independently authorized original input arrays; no promise that an arbitrary synthetic generator yields the recorded score. The portable training driver retains identical formulations but removes original private path dependencies. Never reselect on released held-out panels.
