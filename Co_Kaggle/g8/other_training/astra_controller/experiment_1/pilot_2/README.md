# Astra direct control, continuation: Singapore 7
## Scope
- Original 389 commands reconstructed exactly in 20.001 seconds with identical pre/post observations, actions, rewards and simulation timestamps. Then Astra 6.2 Ultra produced 408 new commands (389–796). Total 797, Sunday 06:00 to Wednesday 00:25 simulated, 66h25m. Live controller stopped 08:16:51 UTC within the second authorized two-hour session; runner timed out intentionally waiting for next command, no fallback. Never showed actual reward or hidden per-room occupancy to Astra.
- The matched optimized V76 replay completed 797 commands in 42.86 seconds on the same scenario and seed (building_train_8/singapore_7, 184271). Pinned notebook SHA256 d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f.
- Direct validated publishing worked for steps395–451, then an automatic review timed out; root resumed verbatim relay. Later, an explicit model-selected reference to a prior committed vector was expanded unchanged by the validator. Each step remained a fresh model decision with its own observation and comment. New median response latency 16.56s, mean 16.17s. No full episode or official leaderboard claim.

## Matched outcomes (mean weighted loss per five-minute step)
| Interval | Astra | V76 | Astra change |
|---|---:|---:|---:|
| Original 389 | 0.005529504 | 0.004765418 | +16.03% |
| New 408 | 0.007904975 | 0.007414091 | +6.62% |
| Cumulative 797 | 0.006745555 | 0.006121326 | +10.20% |
| Energy cost cumulative | 0.005450038 | 0.004797435 | +13.60% |
| Carbon cumulative | 0.001281239 | 0.001133438 | +13.04% |
| Discomfort cumulative | 0.000014278 | 0.000190452 | −92.50% |
| Peak occupied excursion (K) | 0.156921 | 0.491913 | −68.10% |

Cumulative fan component magnitude 44.826 vs 30.420 kWh (+47.36%); conditioning magnitude 536.320 vs 479.515 kWh (+11.85%); gas both 2.946 kWh. These are metered simulator power component magnitudes, not necessarily independently metered electricity totals. The cumulative loss deficit grew by 0.200281 in summed loss over new steps, though the relative percentage gap narrowed.

## Opening decision comparison
On Tuesday Astra explicitly remembered Monday's early pulse rebound, skipped that pulse, began sustained recovery at 05:05 vs Monday 04:50, and initially used 286.5 K/200 Pa and about 4.8–5 m³/s vs Monday's initial 292.5 K/250 Pa and 9.4–11.7 m³/s. Different thermal/weather conditions across days mean this cannot prove which change caused the improvement. Same-day V76 started at 05:35 on both days.

| Opening interval (summed weighted loss) | Astra Monday | V76 Monday | Astra Tuesday | V76 Tuesday |
|---|---:|---:|---:|---:|
| 03:00 to first scored occupancy | 0.320339 | 0.053829 | 0.157810 | 0.049738 |
| First six occupied intervals | 0.153360 | 0.220578 | 0.120573 | 0.225040 |
| Combined | 0.473698 | 0.274407 | 0.278383 | 0.274778 |

The Tuesday combined window was only 1.31% above same-day V76 vs 72.63% on Monday; first six occupied intervals were 46.42% better than V76 on Tuesday. Within the fixed opening window Astra's Tuesday versus Monday loss fell 41.23%; E+C fell 0.203940 and discomfort rose 0.008625. Peak occupied excursion Tuesday 0.156921 K Astra vs 0.466980 K V76. Tuesday pre-opening E+C remains 3.17× V76. Metered pre-opening fan/conditioning magnitudes were 1.186/16.709 kWh Astra vs 0.323/5.256 kWh V76. The whole Tuesday matched interval from 03:00 to Wednesday 00:25 was +4.24% Astra vs V76. Astra recovered to zero discomfort by 06:35 and shut all AHUs/HWS at 19:05 when headcount reached zero. These results remain one-building partial diagnostics.

## Implication
Use the V76 economical service as a starting point and test learning a better recovery lead time and room-specific margin. Timing and delivery are distinct; colder supply at lower pressure can reduce air volume but actual component power must determine savings. Native V76 already has an adaptive recovery estimator, and room-specific opening overlay needs at least three valid donor days. Instrument its cold-start readiness before modifying it. A five-minute extra native lead versus a small margin-only alternative with identical action generator and safety would be a focused next test. No new controller promoted, no Kaggle submission.

## Full-day and occupied-only comparison
Identical midnight-to-midnight 288 action intervals are compared separately; occupied-only uses the matched post-action scored occupancy mask (not an online input).

| Window | Astra mean | V76 mean | Astra change |
|---|---:|---:|---:|
| Monday full day | 0.010137296 | 0.008756627 | +15.77% |
| Tuesday full day | 0.008521826 | 0.008175029 | +4.24% |
| Tuesday occupied intervals only | 0.014581516 | 0.014759284 | −1.20% |

Tuesday full-day weighted energy cost +7.49%, carbon +7.31%, discomfort −87.46% against V76. During Tuesday occupied intervals alone, energy+carbon were slightly higher but the comfort gain more than offset that cost. The pre-opening window is still the primary opportunity. This does not imply the complete scenario or held-out buildings would improve.

## Records
- [commands.jsonl](commands.jsonl): exactly the 408 new model proposals (steps 389–796), original decision comments, applied normalized commands and latency. Each checked against simulator records and public causal history. Previously published [389-step pilot](../pilot_1/README.md) remains unchanged, including [action schema](../pilot_1/action_schema.json).
- [comparison.json](comparison.json): cumulative, new segment and matched opening aggregate results.
- [daily_comparison.json](daily_comparison.json): exact full-day and occupied-only comparisons.
- [resume_receipt.json](resume_receipt.json): exact reconstruction and commitment checks.

No raw sensor readings, run/request identifiers, private evaluator traces, hidden occupancy labels or rejected commands are published. No changes were made to V76 or Kaggle submissions.
