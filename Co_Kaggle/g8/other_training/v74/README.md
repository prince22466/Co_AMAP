# V74 — diagnose V73 and develop a better planning controller (draft)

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
