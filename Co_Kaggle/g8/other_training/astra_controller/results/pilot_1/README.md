# Astra direct control pilot — Singapore 7
## Setup and scope
- Scenario building_train_8/singapore_7, simulator seed 184271; V76 pinned optimized notebook SHA-256 d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f.
- Astra 6.2 Ultra used fresh public observation/history each five-minute simulated tick and generated native command vectors and concise comments. No per-room occupancy truth, evaluator loss, reward feedback or V76 output supplied to controller. Parent relayed exact model-selected commands after initial direct-publisher permissions issue; validator rejected two erroneous payloads (ID typo, unexpected field), corrected by Astra; no invalid or fallback action applied.
- 389 committed actions, 32h25m simulated, 98 minutes runtime before planned cutoff. The runner reports a timeout because the full 8,640-step episode was intentionally not completed; this is a valid, matched, partial prefix, not a full-episode competition score. V76 matched replay independently completed 389 actions in 21.61 seconds.
- Mean latency 14.97 seconds, median 13.35 seconds, 95th percentile 23.06 seconds. End-to-end sustained rate 389/98 = 3.97 commands/minute; equivalent full episode ~36.3 hours at this observed pace. Not a forecast of every scenario's model latency.

## Matched scored outcomes (mean weighted loss per tick)
| Metric | Astra | V76 | Astra change |
|---|---:|---:|---:|
| Total | 0.005529504 | 0.004765418 | +16.03% |
| Energy-cost component | 0.004476875 | 0.003704433 | +20.85% |
| Carbon component | 0.001049088 | 0.000875828 | +19.78% |
| Discomfort component | 0.000003541 | 0.000185157 | -98.09% |
| Peak occupied excursion (K) | 0.091827 | 0.491913 | -81.33% |

Energy-cost and carbon are weighted terms, not raw kWh or emissions. Raw diagnostics: fan electricity 22.30 versus 10.93 kWh; conditioning magnitude 212.38 versus 182.27 kWh; gas 1.15 kWh in both. The fan and conditioning numbers are measured simulator component magnitudes; do not infer equipment efficiency from one matched but divergent trajectory.

## Timing diagnosis
- Initial vacancy behavior, steps 0–251: identical scored loss and gas use.
- Step 252, 03:00: Astra tested 10-minute moderate pre-cooling. Delayed response and rapid rebound left warmest room nearly at its original temperature 25 minutes after the pulse. This cost 0.048734 more summed weighted loss than V76. The observation and evaluator intervals must be aligned by post-action time.
- Astra resumed cooling at 04:50 (step 274); V76 first active cooling step 283 at 05:35. The interval before any scored occupancy (steps 0–286) explains 0.266510 / 0.297229 = 89.66% of Astra’s net excess loss. This quantifies timing cost, not attainable counterfactual savings.
- First scored occupancy at the end of step 287 (06:00 evaluator timestamp). The public observations expose aggregate headcount with the simulator callback timing. Astra's initial occupied three samples have 51.5% lower total loss than V76; V76 incurred 98.6% of its full-prefix discomfort at 06:05/06:10. Astra's only scored discomfort occurred at 06:10, with a 0.092 K excursion.
- During the occupied portion (steps 287–388), Astra's mean total loss is only 1.71% higher; the lower-flow phase (309–388) is 3.88% higher than V76 despite zero scored discomfort.
- Astra's manual gradual plant adjustment demonstrated feedback-driven learning: reduce fan pressure to 200 Pa, then lower SAT and dampers to maintain thermal delivery with reduced air volume. But V76 already defaults to low pressure/colder 285 K air. Astra's relative flow reductions did not prove better comparative efficiency.

## Next experiments
V76 already estimates recovery lead time from online thermal response, drift and equipment limits. Its additional room-specific opening overlay needs three complete valid donor days in the current day group; it could not help at this first Monday opening. That is a plausible cold-start weakness, not proof of the exact cause. On this matched prefix, the discomfort reduction would justify at most 0.0001816 added mean weighted energy/carbon (3.81% of V76 total); Astra spent about 5.2 times that allowance.

First instrument the native recovery calculation around opening, including predicted temperature, recovery steps needed, steps remaining, margin, and selected flow/SAT. Separately test one extra five-minute native recovery lead (timing only) and a small margin-only alternative with the same action generator and safety. Use fresh closed-loop observations, matched episodes, and other hot and cold climates before promoting a change. Do not prescribe a universal lead time or use evaluator feedback online.

## Records
- [commands.jsonl](commands.jsonl): all 389 committed model-proposed native commands and original short decision comments, applied normalized commands, and decision latency. Values and comments checked against the simulator trace and causal history for every step. No records of rejected requests, identifiers, raw sensor frames or evaluator-only outcomes are included.
- [action_schema.json](action_schema.json): command ordering, units and bounds for this scenario (71 continuous, 4 binary). Proposed native values and applied normalized values are preserved as logged; roundoff during normalization is expected.
- [comparison.json](comparison.json): matched aggregate score and pilot settings.
- [phase_analysis.json](phase_analysis.json): aggregate phase-level diagnostics, not per-step loss. Phase ranges are half-open; the late occupied and overall windows overlap the descriptive phases. The readiness interval includes the first two occupied scoring intervals.

All 389 actions were committed and matched to the historical record. The raw simulator observations, hidden occupancy labels and private evaluator traces remain outside GitHub. This is a partial local experiment, not a Kaggle submission or a new controller version.
