# Astra direct control, fourth pilot: Singapore 7
## Model and experiment
- Controller model **Astra 6.2** (`gpt-6.2-astra`), reasoning effort **ultra**. Same model as the first three pilots. Each five-minute action is a fresh model decision, based only on the current and prior public readings, committed actions and short decision comments. No actual reward, hidden per-room occupancy, or V76 output is provided to Astra.
- Same 30-day scenario (building_train_8/singapore_7, seed 184271), starting Sunday 06:00. All 1,220 prior commands reproduced exactly in 62.125 seconds, including pre/post observations, submitted actions, rewards and timestamps. 1,273 fresh validated actions (1220–2492), 2,493/8,640 total, ending the second Monday 21:45 (207 h 45 min simulated time).
- Matched optimized V76 replayed the identical 2,493-step prefix in 144.955 seconds. Baseline notebook SHA-256 d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f.
- New median decision latency 3.605 s, mean 5.121 s. Direct standard validated publishing was used from step 1261; incorrect request ID at step 1516 was rejected before dispatch, corrected via relay, and normal publishing resumed after step 1517. Each decision was independently selected; exact references to prior vectors were expanded unchanged. No invalid actions or fallback actions applied.
- The model stopped at the authorized cutoff and the runner ended waiting for the next command. Both live run and matched comparator stopped within the two-hour budget. This is a local partial experiment, not a full scenario or official leaderboard score.

## Matched outcomes
Mean weighted loss per five-minute step. Lower is better, matched clock intervals and same building/seed.

| Window | Astra | V76 | Astra change |
|---|---:|---:|---:|
| Monday 1 (full day) | 0.010137296 | 0.008756627 | +15.77% |
| Tuesday | 0.008521826 | 0.008175029 | +4.24% |
| Wednesday | 0.007351344 | 0.007259366 | +1.27% |
| Thursday (full day) | 0.008165462 | 0.007827745 | +4.31% |
| Friday | 0.007274024 | 0.007103879 | +2.40% |
| Saturday | 0.000022475 | 0.000022475 | 0% |
| Sunday 2 | 0.000021006 | 0.000021006 | 0% |
| Monday 2 (through 21:45) | 0.011538048 | 0.010516965 | +9.71% |
| New 1,273 steps | 0.004952659 | 0.004622307 | +7.15% |
| Cumulative 2,493 steps | 0.006002325 | 0.005626566 | +6.68% |

The initial Sunday partial period also matched exactly. The new segment incurred **zero discomfort** (V76 mean weighted discomfort 0.000084106); energy cost +9.22%, carbon +8.78%. Cumulatively energy cost +9.97%, carbon +9.54%, discomfort −97.24%. Peak occupied excursion 0.156921 K vs V76 0.491913 K; new segment peak 0 vs 0.446014 K. The cumulative summed loss deficit grew from 0.516230 to **0.936767**, i.e. +0.420538 on the fresh segment. Near-zero, equal weekend steps dilute the absolute mean, not the summed deficit. No cumulative win.

Occupied-only comparison (time mask uses actual scored occupancy, never available as a model input): Thursday −0.20%, Friday −4.85%, second Monday −1.88% relative to V76. Thursday's partial morning advantage in pilot 3 did not survive the full day. Occupied-only gains do not include pre-opening energy use.

## Opening cost analysis
Summed weighted loss from 03:00 to actual first scored occupied step, then the first six occupied intervals. The second Monday first scored occupied action was 2304 (post-action 06:05), unlike first Monday's 06:00. Both controllers used identical scoring windows.

| Day | Astra prep | V76 prep | Astra first 30m | V76 first 30m | Combined change |
|---|---:|---:|---:|---:|---:|
| Monday 1 | 0.320339 | 0.053829 | 0.153360 | 0.220578 | +72.63% |
| Tuesday | 0.157810 | 0.049738 | 0.120573 | 0.225040 | +1.31% |
| Wednesday | 0.096553 | 0.035481 | 0.092019 | 0.179533 | −12.30% |
| Thursday | 0.129573 | 0.039470 | 0.096085 | 0.190896 | −2.04% |
| Friday | 0.177578 | 0.040485 | 0.105558 | 0.223982 | +7.06% |
| Monday 2 | 0.495052 | 0.191409 | 0.191264 | 0.253748 | +54.17% |

Friday started sustained cooling at 05:00 from a peak room temperature 299.78 K; reached the band by opening, with no discomfort all day. V76 started at 05:35. Saturday and Sunday were vacant and Astra made independent off decisions at every step; the small standby costs equal V76. This is the first fully observed weekend.

After weekend heat soak, second Monday Astra started recovery at 04:20, with observed peak 302.83 K, mean 302.05 K, outside 298.68 K. It raised airflow/pressure temporarily and then reduced pressure to 200 Pa by 09:00. All rooms reached the comfort band before actual arrival and had zero scored discomfort throughout the observed Monday. V76 began at 05:10, with some early occupied discomfort. Astra's second-Monday pre-opening loss was **2.59× V76**, an excess 0.303643; first 30 minutes saved 0.062484; remaining measured day added approximately 0.025343, leaving a 0.266502 summed deficit. This is a comfort success but a total-loss failure.

**Implication:** preserve economical native V76 operation and test targeted room readiness and thermal-response-driven recovery timing with identical initial state, matched total flow and full-day aftermath. For the next experiment distinguish extra pre-cooling from efficient redistribution of existing flow; evaluate energy, carbon and comfort across the entire day, not just opening or the occupied-only interval. Same-day matched comparisons are meaningful, but cross-day weather/occupancy/initial state differs, and the trajectory does not prove causal improvement from model history. No new controller promoted, no Kaggle submission.

## Records
All 1,273 fresh command records below exactly match committed simulator action and comment logs; split into three consecutive ranges for inspectability. Native vectors, binary commands, short comments, actual applied normalized command and measured latency are included; action ordering is the same [action schema](../pilot_1/action_schema.json).
- [Steps 1220–1644](commands-1220-1644.jsonl)
- [Steps 1645–2069](commands-1645-2069.jsonl)
- [Steps 2070–2492](commands-2070-2492.jsonl)
- [Matched aggregate and opening-phase comparison](comparison.json)
- [Calendar-day and occupied-only comparisons](daily_comparison.json)
- [Exact replay and commitment verification](resume_receipt.json)

Prior pilots [1](../pilot_1/README.md), [2](../pilot_2/README.md), and [3](../pilot_3/README.md) unchanged. No raw sensor readings, run/request identifiers, rejected commands, hidden labels or private evaluator traces published. V76 and competition submissions unchanged; no merge or submission.
