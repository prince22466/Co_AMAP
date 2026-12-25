# V72 historical room-arrival audit

**Retrospective research only.** No new fit, thresholds, simulator run, corrected-parent score, or model promotion.

## Actual historical findings

Six paired 864-decision prefixes, original e119 V71 parent only; three ordinary and three synthetic-transfer cases, no pooling for promotion. Counts below are events, not five-minute rows.

| Metric | Ordinary | Synthetic transfer |
|---|---:|---:|
| Long-vacancy room arrivals | 48 | 73 |
| Building after vacancy | 17 | 6 |
| Arrival inside already occupied building | 26 | 49 |
| Same-day room reopening | 5 | 18 |
| Short-vacancy arrivals (separate) | 14 | 73 |
| Factual learned shadow predicts vacant at actual arrival (p ≥ 0.5) | 38/48 | 44/73 |
| Actual V72 predicts vacant at arrival (p ≥ 0.5) | 34/48 | 44/73 |
| Actual V71 widened band at arrival | 0/48 | 1/73 |
| Actual V72 widened band at arrival | 1/48 | 0/73 |
| Occupied room-ticks in first hour | 576 | 753 |
| Actual native widened occupied ticks in first hour | 0 | 2 |
| Actual V72 widened occupied ticks in first hour | 18 | 0 |
| Actual V72 widened AND reduced modeled airflow vs native, occupied ticks | 18 | 0 |

All 121 long arrival events were supported by the learned model and all first-hour windows complete. **98/121 (81.0%)** are within-building arrivals or same-day reopenings, not the building-after-vacancy cohort; the original first-building-opening-per-day definition cannot measure these events as individual room openings. Factual-shadow probability misses 82/121 (67.8%); this is a retrospective **arrival-conditioned** miss rate, not false admission rate and not a comparable native forecast probability. The admission guard prevents most probability errors from reaching actual widened service; it still allowed 18 occupied, reduced-flow ticks in ordinary opening hours. Other airflow differences can arise from feedback; the joint count is not a causal counterfactual or airflow guarantee. Prior aggregate MAE improvement does not establish timely arrivals.

The archived diagnostics have temperatures but not interval-specific comfort bounds or causal adaptive recovery-time estimates. Thus these results do not claim exact per-room recovery-deadline success, warm-up energy cost, or newly calculated comfort tails. The [aggregate JSON](historical_room_event_results.json) contains per-scenario event counts, error metrics and receipt hashes only, with no raw held-out features, room IDs, labels, time series or actions. For event definition and reproduction, see the [benchmark README](README.md).

