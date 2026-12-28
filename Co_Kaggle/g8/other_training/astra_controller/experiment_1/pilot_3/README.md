# Astra direct control, third pilot: Singapore 7
## Scope and reproducibility
- Same 30-day scenario (building_train_8/singapore_7, seed 184271), starting Sunday 06:00. All 797 prior steps replayed exactly in 38.276 s, including before/after readings, executed actions, rewards and timestamps. Astra 6.2 Ultra then issued 423 fresh validated decisions (797–1219), ending Thursday 11:40 simulated time. 1,220/8,640 steps, 101 h 40 min of simulated time; this is a partial local experiment, not a competition result.
- Frozen optimized V76 replayed the identical 1,220-step interval in 71.223 s. Baseline notebook SHA-256: d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f.
- Astra receives only causal public observations, its own previous actions/comments and competition rules; actual reward, hidden per-room occupancy and V76 decisions are evaluator-only. New decision latency median 12.67 s, mean 15.53 s. No artificial delay or automatic action reuse. A model-selected reference to a prior committed vector is expanded unchanged; every new step requires a distinct decision.
- Step 952's malformed vector length and step 990's mistyped request ID were caught and corrected before dispatch. Direct publisher permission review timed out at step 815; subsequent model decisions were relayed verbatim through the same validator. No invalid or fallback actions applied. Intentional partial cutoff: the runner stopped waiting for the next command; no simulator failure or full-episode claim.

## Matched outcomes
Mean weighted loss per five-minute step (lower is better). All comparisons use matching scenario, seed and clock interval.

| Interval | Astra | V76 | Astra change |
|---|---:|---:|---:|
| Pilot 1, 389 steps | 0.005529504 | 0.004765418 | +16.03% |
| Pilot 2 cumulative, 797 steps | 0.006745555 | 0.006121326 | +10.20% |
| Pilot 3 new, 423 steps | 0.007760883 | 0.007716630 | +0.57% |
| All 1,220 steps | 0.007097591 | 0.006674452 | +6.34% |
| Monday full day | 0.010137296 | 0.008756627 | +15.77% |
| Tuesday full day | 0.008521826 | 0.008175029 | +4.24% |
| Wednesday full day | 0.007351344 | 0.007259366 | +1.27% |
| Thursday through 11:40 (140 steps) | 0.008327075 | 0.008382579 | −0.66% |

Across the new 423 steps, weighted energy cost +5.83%, carbon +5.63%, discomfort −99.87%. Cumulative energy cost +10.52%, carbon +10.10%, discomfort −96.30%. Worst occupied temperature excursion across all steps was 0.1569 K vs 0.4919 K. Astra still has a cumulative loss deficit (0.51623 summed loss), despite narrowing the relative gap. Full Wednesday occupied-only loss was −2.20%, Thursday partial occupied-only −8.64%; the mask is matched post-action scored occupancy, never an input to Astra.

## Opening window
Summed weighted loss from 03:00 to the end of the first six occupied intervals. The matched clock and occupancy mask are defined in the aggregate records.

| Day | Astra | V76 | Change |
|---|---:|---:|---:|
| Monday | 0.473698 | 0.274407 | +72.63% |
| Tuesday | 0.278383 | 0.274778 | +1.31% |
| Wednesday | 0.188572 | 0.215014 | −12.30% |
| Thursday | 0.225657 | 0.230366 | −2.04% |

Astra began sustained pre-cooling at 04:50 Monday (after an earlier pulse), 05:05 Tuesday, 05:20 Wednesday, and 05:10 Thursday. V76 started at 05:35 Monday/Tuesday and 05:40 Wednesday/Thursday. Wednesday had no occupied discomfort. Thursday had one small 0.0123 K occupied excursion at opening, corrected at the next interval. The decision comments show Astra used its own previous observed recovery and rebound patterns and adjusted local airflow. It could perform read-only calculations on public history, but did not see actual loss or the baseline. This is evidence of improved matched relative performance over the trajectory, not proof of causal learning: weather, occupancy and thermal starting states vary. To isolate history's value, compare fresh controller sessions with and without older public history from the same reconstructed physical state, keeping model, current observations and evaluator isolation identical.

## Records
- [commands.jsonl](commands.jsonl): exactly 423 new model-selected native vectors, binary commands, short comments, actual applied normalized vectors and measured latency, all matching committed trace records.
- [comparison.json](comparison.json): partial-prefix, new-segment and opening-window aggregates.
- [daily_comparison.json](daily_comparison.json): identical calendar intervals and occupied-only aggregates, including partial Sunday and Thursday.
- [resume_receipt.json](resume_receipt.json): exact replay and commitment verification.
- Previous [pilot 1](../pilot_1/README.md), [pilot 2](../pilot_2/README.md), and [action schema](../pilot_1/action_schema.json) unchanged.

No raw sensor readings, run/request identifiers, rejected commands, hidden labels or private evaluator traces published. V76 and competition submissions unchanged; no merge or submission.
