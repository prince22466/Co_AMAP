# Learned causal room occupancy inference — research handoff

## Main conclusion

A room's occupancy is partially observed, not a fully known input. The deterministic V68/V70 departure latch can falsely mark an occupied room vacant even when whole-building counts are exactly correct. In Denver5 the room70 error produced 31 consecutive occupied false-vacancy steps and reduced cooling, causing a 0.879 K hot excursion. Reversible inference is a worthwhile target, but the learned model must be evaluated on *true room-level* labels and closed-loop actuator consequences.

This study trained three genuine supervised probabilistic families (temporal count classifiers, signed thermal-event likelihood Bayesian filter, and schedule-only comparator), with fit-only capacity and seasonal augmentation. It is not RL and does not change the V70 tank/dispatch mechanics. The frozen selected model is **augmented full temporal classifier with native-intersection vacancy veto**. On the untouched new building/climate it reduces false-vacancy actions primarily by abstaining, not by demonstrably outperforming native occupancy localization at equal coverage. Do not deploy as a wholesale replacement.

## Data and timing

| Split | Trajectories | Actual room-ticks | Purpose |
|---|---:|---:|---|
| Stock fit: layouts1/2 Fairbanks + Phoenix |4 × 864|214,272|Actual stock competition simulator trajectories|
| Capacity fit interventions |4 × 576|142,848|Train-only synthetic assignment cap1/3, actual simulator|
| Seasonal fit |4 × 576|142,848|Independent dates/season on same allowed fit layouts/climates, stock assignment|
| Calibration: layout4 Phoenix & Fairbanks |2 × 864|93,312|Unseen layout vs fit; no gradient training|
| Sealed test: layout7 Atlanta |1 × 864|31,104|Unseen layout and climate; opened only after all three model freezes|

Combined fit 499,968 room-ticks, 6,385 genuine room-count events, support 0–3 people per room. Every observed aggregate reconciles exactly with its true per-room current count interval. These are **simulation ground truth**, not real-building room occupancy sensors. No room ID, building ID, climate ID, actual private room labels or future state enters inference. Manifests exclude all protected V70 acceptance cases and the Denver diagnosis from training/calibration/test.

The public aggregate/current-state label covers the preceding five-minute interval, while the actual commanded action's rewarded occupancy is two call indices ahead. The alignments were verified exactly, including event labels. Fit-only evidence shows centered thermal innovation near zero at the same room-count change, then approximately +0.062…0.073 kW for arrivals and −0.062…−0.073 kW for departures **one call later** across climates/capacities. That motivates explicitly learned delayed event likelihood, not a hard-coded departure pulse, and separate action-time forecast. No future aggregate is enforced.

## Model design, inputs, outputs, training

- Raw features: 43 room and18 global causal fields, including measured temperature/ΔT, thermal gain/memory/sigma/innovation, native current/idle forecast, estimated applied/pending HVAC net power, slab/environment states, public tank/outdoor, previous two actual emitted commands, public aggregate count and interpreted V68 service schedule. Only public geometry scalars, no identifiers. Missing readings have explicit masks; missing countdown is not zero.
- Temporal features: 485 per-room features with current fields/masks, within-building relative features, previous 1/2/3/6 steps, rolling thermal summaries, normalized aggregate and clock. Current count, delayed count, and action-time count are separate pooled MLP softmax heads (48,24 ReLU hidden). Schedule-only control uses110 global causal schedule/aggregate features without room telemetry.
- Event family:111 physical delayed-residual/service features, 24/12 ReLU hidden, signed count-change classes −K…K. Train balanced signed event likelihood; divide learned weighted class prior out of probability evidence. Fixed-lag filter revises previous categorical room counts, applies feasible signed transitions constrained by observed aggregate delta, allows swaps at net-zero delta, then projects to observed current count. Future action-state transition matrix is trained from actual labels; combine with causal future count classifier using calibration-only mix.
- Exact dynamic-programming conditioning preserves aggregate count of the joint factorized posterior where the public total is valid integral. Conditioning is not identity observability. Missing/nonintegral/unsupported aggregates abstain rather than force an invalid sum. Exact enumeration, aggregate extreme cases, impossible event transitions, swaps, prefix causality and reversal tests pass.
- Supervised Adam, lr .002, regularization .0001, 10 epochs, seed84073, streamed shared fit samples, equal trajectory weighting. Select epoch by validation proper count NLL (event macro-NLL); fit temperature, transition mixture, lag-state mixture and future blend on calibration only. Threshold maximizes true vacancy admission with **zero observed false vacancy** on calibration, never tuned to test. No guarantee on unseen buildings.
- Deployed admission score = min(P(now count=0), P(action-time count=0)), a conservative score, not a calibrated joint probability. Native-intersection only: retain native vacancy if score ≥ calibrated threshold; otherwise restore ordinary occupied band, without changing native counts or other physical control. Separate native proposal, verifier result and applied target logged. Unsupported inference falls back native.
- Actual selected augmented-x current MLP temperature0.718613, calibrated transition mix0.6, lagged extra head mix0.0 (trained but not selected); future temperature1.655653; native-intersection threshold0.641943. Augmented event uses learned likelihood strength0.5, future direct mix0.25; expanded event strength0.25, direct mix0.5. Pure learned model is not used to invent new vacancies.

## Calibration result (two registered trajectories, no test)

Native: 10,033 called vacant, 9,959 true, 74 false. Table gives number of true vacancies retained at the frozen zero-observed-error native-intersection threshold:

| Fit corpus | Full temporal | Event filter | Schedule-only | Persistence |
|---|---:|---:|---:|---:|
| stock |3187|2080|1719|1975|
| augmented |6585|5992|2716|2045|
| expanded |1764|3999|1859|2014|


The earlier two-stock-trajectory pilot is preserved separately and was negative (native 5,644 calls/56 false; temporal native-intersection 2,148 true/0 false vs persistence2,748). Augmented x wins the *predeclared calibration coverage* rule among capacity-supported variants; expanded fit did not improve this operating point. Selection therefore fixed augmented x before test. Stock event likelihood calibrated strength0 (learned signal not helpful), augmentation made it >0; additional data does not uniformly improve occupancy inference.

## One-time independent test, no recalibration

36 rooms, 864 steps =31,104 room-ticks. Positive observed aggregate and V68 service-schedule evaluation scope 16,740 room decisions: actual vacant7,821 and occupied8,919. All known test aggregates exactly conditioned. False vacancy means actually occupied at rewarded action interval but inferred vacant. Counts below are exact.

| Frozen fit / model | Calls with native∩ | True vacant | False vacant | Pure model calls/false | Equal native coverage false (2,650 calls) | Longest false run (5-min ticks) |
|---|---:|---:|---:|---:|---:|---:|
| Native V68 |2650|2538|112|—|112|48|
|stock/x|1008|944|64|0/0|517|30|
|stock/schedule|0|0|0|0/0|493|0|
|stock/event|0|0|0|0/0|499|0|
|stock/persistence|0|0|0|0/0|500|0|
|augmented/x|1777|1710|67|68/3|488|43|
|augmented/schedule|382|371|11|0/0|498|11|
|augmented/event|2139|2069|70|254/16|381|35|
|augmented/persistence|0|0|0|0/0|500|0|
|expanded/x|517|502|15|538/15|406|3|
|expanded/schedule|0|0|0|0/0|495|0|
|expanded/event|977|974|3|309/3|300|1|
|expanded/persistence|0|0|0|0/0|499|0|


Selected augmented-x: 1,777 native-intersection calls, 1,710 true,67 false. False count decreases40.18% but rejects828 previously correctly vacant calls (true-vacant retention67.38%). Positive-scope coverage15.83→10.62%; precision95.77→96.23%, false rate among actual occupied1.256→0.751%, vacancy recall32.45→21.86%. Six native contiguous false-vacancy runs (longest48 ticks=4h) become five runs (longest43=3h35). This is risk reduction with abstention, NOT stronger pure room localization: at identical call count pure model produces488 false vs native112, though modestly better than schedule498 or persistence500. At its frozen calibration matched-coverage threshold it calls3498/723 false, showing poor coverage transfer. Schedule native∩ admits371 true/11 false; persistence calls nothing, so zero false is not useful coverage.

| Selected fit comparator | Now count MAE/NLL | Now Brier/ECE | Action count MAE/NLL | Action Brier/ECE |
|---|---|---|---|---|
|augmented/x|0.3393/0.5855|0.1907/0.0653|0.3691/0.6320|0.1963/0.0403|
|augmented/schedule|0.3601/0.5378|0.1801/0.0004|0.3620/0.5568|0.1862/0.0255|
|augmented/event|0.2864/1.5613|0.1854/0.1258|0.3098/0.5804|0.1665/0.0636|
|augmented/persistence|0.3601/0.5940|0.1836/0.0380|0.3614/0.6006|0.1857/0.0382|


Selected model does not beat schedule on proper probability scores. Expanded event's non-selected result is interesting: only3 false occupied calls, 974 valid admissions, longest one tick, now/action Brier .1640/.1692, but equal-coverage false300 remains above native112. It is a post-test observation, **not an authorization to switch**, and requires a new independent test before any promotion. All 12 frozen test rows, exact coverage and calibration, false-vacancy run durations, event-delay error strata, and data identities are in frozen-test.json. The false-vacancy counts are correlated by room/time and one unseen building cannot establish a population confidence guarantee. No IID inflated CI or zero-error inference from calibration.

## Provenance

Reviewed three-model freeze, actual sealed release and one-time test hashes in provenance.json. The integration review explicitly logs native proposal/verifier/actual applied band, and the pure rejection projection is tested, while all weights, thresholds and chosen family remain identical to earlier freeze. Pilot-source preserves exact earlier source hashes. Warm data handoff contains separate full fit/cal corpora, source and manifest; no held-out labels exposed to training. Both learned families' shadow integration tested 96 actual simulator calls with exact causal feature arrays and native actions; fit-only implementation checks, not research outcomes.

## Closed-loop learned veto: exact exposed Denver5 prefix

After the single frozen test, evaluated the originally calibration-selected augmented-x artifact as a native-intersection veto on frozen V70 (no selection/tuning on Atlanta). All four 1,160-step trajectories begin from identical original Denver5 config/seed/reset: V68, frozen tank-only V70, prior uncertainty guard, and learned veto. Every actual per-room occupancy hash and timestamp matches, with 26,467 occupied room-steps. Diagnostic trajectory already exposed, through early Apr13; does not include Apr24 cold maximum or prove an independent controller result.

| Metric | V68 | Frozen V70 | Uncertainty guard | Learned veto |
|---|---:|---:|---:|---:|
|loss|0.0028289513|0.00267239036|0.00258960131|0.00257093192|
|energy|0.000989411202|0.000940636545|0.000957482342|0.000949329234|
|carbon|0.00173762018|0.00158985222|0.00160050473|0.00159367169|
|comfort|0.000101919917|0.000141901598|3.16142316e-05|2.79309973e-05|
|cold|32|13|16|17|
|hot|118|149|86|85|
|worst_cold_K|0.383758545|0.244354248|0.230072021|0.155883789|
|worst_hot_K|0.525634766|0.878997803|0.486724854|0.500854492|
|room70_peak_hot_K|0.0223388672|0.878997803|0.0227966309|0.0225524902|
|terminal_tank_K|350|350|350|350|
|gas_boiler kWh|1547.391725|1407.988751|1414.982788|1409.823706|
|electric_total kWh|194.575224|194.468617|200.377195|197.723588|

Loss relative to V68: **9.12% lower** (below 10% target), weighted energy 4.05% lower, carbon 8.28% lower, discomfort 72.60% lower. Relative to frozen V70, loss 3.80% lower but weighted E/C both **rise** (energy +0.92%, carbon +0.24%). Relative to previous risk guard, overall loss slightly lower; all-room worst hot slightly larger. Raw electricity vs V68 rises while gas falls. No larger terminal tank inventory credit (350K all).

**Measured target and action proof:** at the original hot-peak step1011, room70 still actually occupied1. Native proposed 290.5/300.5K, learned admission score .547722 < frozen .641943; verifier rejected and emitted **294.025172/296.974828K** ordinary band. Commanded normalized room damper −.653094 vs frozen V70 −.8 (17.35% vs10% opening); AHU recirculation −1 vs +.4; no reheat. Room temperature296.976868K lies inside actual official upper297K. This is measured in the simulator, not just model belief. For every supported rejection, evaluator asserts emitted band equals logged applied band and lies inside real comfort limits, all unrelated native bands unchanged. Earlier uncertainty guard and learned veto both fix this particular large hot excursion; no claim to fix later Apr24 cold-adaptation peak.

Across the *same learned trajectory's* native proposals versus applied targets: 4068 proposals (3915 actual vacant, 153 actually occupied) → 1939 applied vacancies (1912 true, 27 false). Rejection of 126 false proposals also rejects 2003 actual vacant, so active service has a cost. False-run count 6→4, longest 43→24 ticks. This same-state verification is not a counterfactual full native rollout (trajectories diverge). 1,160 supported calls, 171 calls with veto, 2,129 room-target retractions, 378 changed action vectors vs frozen V70.

Next opening after hot episode only nine ticks (06:05–06:45 stamp, 192 actual occupied room-steps): stock cold/hot14/9 → learned6/10, worst cold.37756→.15588K, worst hot.52563→.42651K, D .003208→.001025; learned has **one extra hot step** vs stock so strict reopening count gate still fails. Energy and carbon are lower than stock here, but strict promotion gates against frozen V70, full-month safety and 10% controller improvement are not established. All results including exact action/label/target checks, frozen weights/deployment source hashes and negative comparisons preserved; no modification to original candidate.

## Reproduce

From the repository root, use the competition simulator environment and exact dataset manifests and collector (fit/cal only). The original test data was sealed until model freeze; the PR preserves test receipt/hash and separate reproduction instructions, not a second training resource. Build and verify the trained JSON weights/artifacts as archived rather than fitting on the already exposed test:

- `python -m unittest -v test_model test_event test_veto_projection`
- `python train.py --data DATA_ROOT --manifest DATA_ROOT/manifest.json --out STOCK --epochs 10 --seed 84073 --skip-heldout`
- Add `--augmentation DATA_ROOT/manifest_augmentation.json` for AUG; also add `--seasonal DATA_ROOT/manifest_seasonal.json` for EXP.
- Use `freeze_and_test.py freeze` with all three outputs and the corresponding manifests, then the separate one-time authorized release and `freeze_and_test.py test`. The archived release is already evaluated; do not refit or recalibrate using it.
- `python build_notebook.py FROZEN_V70 final-augmented/model.json OCCUPANCY_NOTEBOOK --mode veto --family x >build-receipt.json`
- `python replay_model_denver.py --repo REPO --notebook OCCUPANCY_NOTEBOOK --archive CASE1_V70 --out DIAGNOSTIC --steps 1160 --freeze all-models-freeze-reviewed.json --test-receipt frozen-test.json --build-receipt build-receipt.json` (absolute output path, previously exposed case only).
- Audited comparison with original baseline and uncertainty guard is in denver-learned-summary.json and denver-learned-audited.json; compressed diagnostic trace is evaluation evidence, not used to fit.

No new fit or test data selection has been undertaken for the separate proposed hazard research round; see next_round_proposal.md.


## Data/archive layout

See data-provenance/reproduction/ for portable collector, validation, manifests and original source/evidence digests. archives/fit-cal-simulator-data.tar.gz contains only the exact 14 fit/cal simulator NPZ/config/receipt groups and manifests. archives/denver-diagnostic-simulator-traces.tar.gz contains four already evaluated Denver trajectories for exact receipt reconstruction. archives/SHA256SUMS lists separate binary artifact digests. The released test NPZ is not included; receipt/hash and frozen regeneration workflow only. package-manifest.json records every staged file.
