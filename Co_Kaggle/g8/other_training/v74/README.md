# V74 — diagnose V73 and develop a better planning controller (draft)

## 2026-12-26 whole-day planning milestone

[Full-day research overview](day_planning/README.md), [single pooled V74 fused research notebook](day_planning/fusion/pooled_deadline/pooled_research.ipynb), and [actual nine-case aggregate](day_planning/fusion/pooled_deadline/aggregate.json) are now available. The six-track swarm established a much larger weighted-loss improvement than local partial service: one exact same notebook across nine known FIT and calibration buildings gives **−14.37% total loss vs V73, −79.29% discomfort**, with E +0.78%, C +1.08%, 0 new >2/5 K crossings. Eight of nine lower loss, 146 strict room-tail comparisons worsen, 0/9 qualify. Six generated variable-arrival cases −16.42%, three stock-randomized cases −0.61%. This is research-only, not an accepted or independently verified competition version.


## 2026-12-26 partial room service follow-up

[Partial service research](partial_service/README.md) records four frozen development variants, one exact diagnostic replay and a five-case expansion (69,984 actual simulator decisions). Continuous target trimming reduced resource use slightly but increased discomfort; the stricter two-step reserve almost never activated. Direct modeled thermal-equivalent airflow/reheat allocation generated 36 alternatives that passed existing modeled energy and comfort constraints but were rejected by the fixed 0.2% minimum predicted-gain hurdle.

A separately registered positive-only hurdle diagnostic changed only that cutoff at the direct allocation callsite (all safety/resource constraints preserved). It selected 21 actual actions in Fairbanks and saved 0.12624 kWh over nine days, with no strict comfort-tail regression against combined R3. In eight other known FIT cases it issued exactly the same actions as R3. Across the nine development cases the incremental loss reduction is only 0.000929%; the direct four-case comparison against V73 is now −0.34271%. This is a genuine but extremely small engineering gain, not the 10% goal or an accepted V74. No independent or hidden evaluation, no submission.


## 2026-12-26 follow-up — actual V74 development trials

**Outcome: completed the first two optimization directions, but no controller passes acceptance.** The best combined development candidate reduces mean loss by **0.34117% vs V73** (energy −0.00610%, carbon −0.05255%, discomfort −1.85009%). Strict gates remain 0/4 because some individual-room tails worsen and some cases raise resource costs; it also uses 0.07928% more weighted energy and 0.03865% more carbon than V72. Do not treat this as the 10% improvement goal or a new qualified submission.

Three reproducible source-and-aggregate handoffs:
- [Vacancy-service admission](vacancy_service/README.md): measured, pending and unforced thermal recoverability with native uncertainty. At the two exact Phoenix false-vacancy steps room temperature improved 291.72→294.04 K and 291.61→294.20 K, followed by no worse matched occupied excursions. The learned corroboration threshold fails leave-climate-out calibration and admits zero on the four engineering cases, so is not a general solution. Physical-only retained 19 correct joint-vacancy proposals and no observed false admissions, but raises energy/carbon.
- [Marginal service-cost optimization](marginal_service/README.md): evaluate native executed air-side dispatch against signed target candidates and service-equivalent candidates. Round 1/2 accepted none; round 3 selected one real Phoenix04 warmer-supply/greater-airflow action (full continuation compressor −0.12088 kWh, fan +0.03801 kWh, gas −0.00391 kWh), with 24 strict tail findings vs V72. No policy trained or promoted.
- [Combined ablations](joint_ablation/README.md), [expanded third service round](joint_ablation/ROUND3.md): 4 × 2,592 actual decisions per variant against exact reviewed V73 and V72. No hidden or final evaluation. The expanded combined variant retains one genuine marginal service action; aggregate improvements are driven mainly by the vacancy screen and removal of unconditional target tightening.

Next: model safe *partial* room service rather than binary vacancy relaxation, then evaluate joint AHU/plant trajectories with calibrated uncertainty, and expand candidate generation beyond the incumbent's tight resource boundary. Preserve the observed Phoenix fix while reducing unnecessary energy use; select on disjoint climates/buildings only after a strong FIT signal. All sources, tests, build pins and aggregate receipts are archived, rather than a canonical Version 74 notebook that falsely implies qualification.


## Starting point and acceptance

Parent: merged V73 review commit [355852b9](https://github.com/prince22466/Co_AMAP/tree/355852b95cbef23016f5f954c3071f938fe42dd6) (PR #309). The corrected V73 notebook is technically verified but failed performance qualification. No V74 controller has been selected yet. This draft records the investigation before designing a new policy. Do not copy V73 into a differently named notebook and call it a new model.

Baseline source: [V73 actual nine-day FIT results](../v73/aggregate.json), [review replay](../v73/review_replay.json), [causal planning design](../v73/README.md), [separate rolling oracle study](../v73/research/day_planning_handoff/day_planning/oracle_rolling/README.md). V72 is the immediate direct comparison; also retain V71 and V68/V67 comparisons in later independent evaluation. All four known FIT cases are development evidence, not independent/hidden evaluation.

## Confirmed weaknesses

| Development case | Loss V73 vs V72 | Weighted E | Weighted C | Weighted D | Strict room/tail metric failures |
|---|---:|---:|---:|---:|---:|
| tr-count01 | 0.09002% | 0.11231% | 0.10551% | -0.07582% | 8 |
| tr-count04 | -0.05844% | -0.02853% | 0.02303% | -0.31515% | 36 |
| tr-count05 | -0.10955% | 0.06990% | 0.06817% | -0.61524% | 17 |
| tr-count07 | -0.06037% | 0.09856% | 0.09553% | -0.37288% | 36 |

Equal-case loss .01152725579 (V72) vs .01152931336 (V73), +.01785%; all cases improved aggregate discomfort but all increased normalized carbon. Fairbanks01 contributes about 88.5% of the summed positive carbon difference; raw gas increases ~4.830 kWh (97.25% of the raw energy increase). This is separate from Phoenix04, which has slightly lower total loss but two new >2 K occupied excursions and a maximum paired occupied-reading deterioration of +2.390 K. These results must be diagnosed separately, not averaged away.

The full-day oracle study (−16.327% mean loss) used a different, privileged lead60 scheme with true future occupancy; it was not a mathematical optimum and still failed strict comfort. The causal V73 branch only narrows already-active target bands by up to 0.1 K. Both hard arrival precision rules failed, so new early starts and wider vacancy/off decisions are disabled. All 6,392 narrowed room-ticks happened during native active service. The 1,930 actual changed action decisions included 1,053 directly selected target steps and subsequent closed-loop differences. Thus the oracle-to-causal gap cannot be explained solely by V72's forecast quality.

## Investigation before selecting V74

1. **Cold energy/carbon:** reproduce exact V71/V72/V73 native actions for Fairbanks01; align each actual meter and normalized loss interval; distinguish gas, electric fan/pump, timing, shared plant effects and later rebound. Locate earliest meaningful divergence, then isolate short matched-state forks if needed. No city-name branch or arbitrary carbon tradeoff.
2. **Individual comfort:** reproduce Phoenix04 worst-room deterioration at matched state; log selected candidate, all connected-room requested and applied airflow/reheat, shared AHU/plant constraints, temperature forecasts and actual occupied-room tails through continuation. Identify whether the temperature model, target design or joint dispatch is responsible.
3. **Planning scope:** first decide how to compare decisions under exact occupancy (oracle diagnostic) and under causal posterior distributions, using the same controller mechanism where feasible. Evaluate missing/late arrivals, reopenings and forecast uncertainty, not just average count MAE. Retain native safety and legal limits. Do not assume a +60 marginal forecasts the entire hour or daily 288-bin schedule.
4. **Longer-horizon physical consequences:** evaluate terminal air/storage state and actual subsequent openings; explicit candidate-dependent thermal storage and shared equipment matter. Avoid fitting new policies to the four observed failures alone.

## Acceptance

For every prospective V74 arm, freeze the protocol and parameters before scoring. Report actual paired official simulator loss, E/C/D, raw fuel/electric kWh, occupied-room tail counts and peak deviations, arrival/reopening windows, storage faults, changes to real actions, and remaining terminal/rebound effects. Require lower mean loss, energy and carbon without higher discomfort or worse occupied-room tails; do not lower or quietly change the gates. The 10% improvement remains a goal, not an expectation or result. Development is FIT only. Any candidate that passes development must be frozen before evaluation on fresh disjoint buildings and weather; no tuning on those cases.

No Kaggle submissions, merges, raw traces, true future occupancy in live policy, or hidden-label access. V74 notebook will be added only when a distinct runnable causal candidate has been implemented and verified.

## Completed diagnostic findings (26 December)

### A. [Phoenix vacancy feedback](phoenix_vacancy_feedback/README.md)
Actual simulator prefixes reproduced 2,340 observation/action decisions for each arm. At the material failure, native p10 was selected in both, but V73 had granted false vacancy permission to an occupied room; minimum airflow and no reheat followed. The older reliability admission score reached .9514 (threshold .9352), even though old current/action vacancy marginals were only .729/.737. The newer current posterior also misidentified vacancy (expected count .002), while the +60 occupancy probability was .827. That latter forecast refers to a later interval, not necessarily present occupancy. The control action sequence affects sensor innovation and learned occupancy inference; the two prediction outputs are not reconciled by the V73 admission logic. Same-state planner disabling at the event did not change the emitted action. A one-tick diagnostic vacancy veto restored actual room temperature **291.720→294.044 K**; the next-step cold error returned when permission resumed. No evidence that this event was caused by switching to an alternative MPC candidate or by an equipment limit itself. A future general policy needs an uncertainty/recoverability gate and persistent rejoin safety, not a city/room-specific patch.

### B. [Fairbanks marginal cost](fairbanks_marginal_heat/README.md)
5,184 actual replay decisions matched retained receipts exactly. Tested historical V73 SHA 41093e61… (the subsequent correction reproduced all four nine-day trajectories exactly; see V73 review replay). Gas increased 4.830245 kWh, almost entirely actual increased room coil flow-heating; tank inventory/dissipation/target unchanged. 98.42% of normalized carbon increase comes from gas, while timing offset a small part of the quantity effect. All 2,123 narrowed room targets in 315 direct decisions were in the heating direction; 309 of those 315 decisions had zero instantaneous actual discomfort on both arms, adding 5.97725 kWh gas. The full continuation recouped only part. This is retrospective evidence, not an available runtime label or a claim that immediate zero penalty proves future protection unnecessary. Shared water pressure/room valve allocation matters. V74 should assess marginal expected value over a bounded physically justified continuation, rather than add positive readiness heat unconditionally.

### C. [Oracle urgency substitution under the same V73 behavior](oracle_soft/README.md)
Four known FIT nine-day actual replay arms with perfect occupancy substituted only into already-supported V73 readiness urgency; native vacancy, support, guards, 0.1 K target bound and shared MPC unchanged. No canonical notebook modified. Instrumented causal parity matched 2,592 decisions exactly. Mean actual loss .01152931336 → .01150679405 (−.19532% vs V73; −.17751% vs V72), E −.03804%, C −.03230%, D −.98267% vs V73. The two new >2 K Phoenix regressions disappear, but E/C remain above V72 and individual tails can still worsen. This is not a joint gate pass. It shows improved readiness signal alone under this mechanism/support is insufficient; the larger earlier rolling oracle used different scheduling behavior, support and a different time-window, so do not equate the two or attribute the entire gap to forecasts.

## Proposed V74 direction (not selected or implemented)

1. Separate occupancy estimation from permission to give up service. Use corroboration, uncertainty and physical recoverability on every step, then rejoin safely. A conservative ablation can require consistent present/action vacancy evidence before expanding a comfort band, but the reliability threshold does not automatically calibrate marginal probabilities; measure coverage and actual cost. No hardcoded room or city exception.
2. Replace blind one-directional 0.1 K target tightening with bounded, signed action alternatives scored from a common same-state reference. Evaluate all rooms sharing an AHU/water plant, forecast actual action-conditioned thermal response including material dynamics, and estimate incremental energy/carbon versus comfort risk and terminal recovery cost. Keep legal bounds and native emergency/tank transaction authoritative.
3. Keep the two mechanisms independently testable. First validate vacancy/thermal-risk protection in the failure case without sacrificing other rooms or energy; then study positive/negative resource allocation alternatives with exact matched continuations. Test the same behavior under causal forecasts and oracle diagnostics, then validate supported candidates on new disjoint buildings/weather. No benchmark tuned on hidden cases.

The diagnostic round is complete. These are candidate directions, not a new selected policy, a claimed gain, or a request to merge or submit. All appended investigation files contain source, aggregate metrics and explanatory records only. Raw actual labels, full device/sensor traces and oracle tapes remain local.

