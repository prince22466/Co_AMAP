# Astra direct control, fifth pilot: Singapore 7

## Experiment and reproduction

- Astra 6.2 (`gpt-6.2-astra`), reasoning effort ultra, same direct per-step controller as pilots 1–4. Only chronologically available public readings, historical observations, prior commands and short decision comments were supplied. No actual reward, hidden per-room occupancy, or V76 output was provided to the model.
- Same 30-day scenario (`building_train_8/singapore_7`, seed 184271), starting Sunday 06:00. All 2,493 previous actions reproduced exactly in 107.608 seconds, including pre/post observations, submitted actions, rewards and timestamps.
- 1,616 new validated decisions (steps 2493–4108), 4,109/8,640 total (47.56%, 342 h 25 min simulated). Ended third Sunday 12:25, vacant; HVAC off. The authorized two-hour run stopped normally at the planned partial cutoff; the runner timed out waiting for the next command, with no fallback applied.
- The frozen V76 comparator completed the exact 4,109-step same-seed prefix in 240.522 seconds. Baseline notebook SHA-256 `d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f`. All actions and clock intervals verified. New model decision latency median 3.196 s, mean 3.911 s.
- This is a local matched partial experiment, not a full scenario, official score, or proof of generalization or causal self-improvement.

## Matched outcomes

Mean weighted loss per five-minute step. Lower is better.

| Window | Astra | V76 | Astra change |
|---|---:|---:|---:|
| Monday 2 (full day) | 0.010458640 | 0.009533284 | +9.71% |
| Tuesday 2 | 0.007929787 | 0.007592211 | +4.45% |
| Wednesday 2 | 0.007330952 | 0.007196483 | +1.87% |
| Thursday 2 | 0.007827687 | 0.007725894 | +1.32% |
| Friday 2 | 0.008324307 | 0.007982466 | +4.28% |
| Saturday 2 | 0.000020636 | 0.000020636 | 0% |
| Sunday 3 through 12:25 | 0.000019715 | 0.000019715 | 0% |
| New 1,616 steps | 0.005604211 | 0.005441021 | +3.00% |
| Cumulative 4,109 | 0.005845753 | 0.005553594 | +5.26% |

Fresh segment energy-cost loss +5.95%, carbon +5.69%, discomfort −76.29%; peak occupied excursion 0.502350 K vs 0.469788 K. Cumulative energy cost +8.42%, carbon +8.06%, discomfort −88.35%; peak excursion 0.502350 K vs 0.491913 K. The cumulative summed loss deficit increased despite the lower percentage gap: equal near-zero weekend steps dilute the mean, not the summed deficit. No cumulative win.

Across Tuesday–Friday week 2, occupied-only pooled loss was 0.64% lower than V76. Individual occupied-only differences: Tuesday +2.93%, Wednesday −1.54%, Thursday −2.58%, Friday −1.30%. Thursday had zero measured discomfort; Wednesday only 0.010223 K peak occupied excursion; Friday 0.162567 K; Tuesday 0.502350 K.

## Where the fresh deficit occurred

All scores below are **summed weighted loss**, not raw kWh or mean loss. The four complete workdays have identical scored occupancy masks. Pre-opening is from 03:00 to the interval before the first scored occupied interval. All 24 first-30-minute intervals were occupied in both traces.

| Mutually exclusive phase | Steps | Energy cost delta | Carbon delta | Discomfort delta | Sum loss delta (Astra − V76) |
|---|---:|---:|---:|---:|---:|
| Pre-opening | 142 | +0.260528 | +0.057950 | 0 | +0.318478 |
| First 30 min occupied | 24 | −0.031540 | −0.006889 | −0.276853 | −0.315282 |
| Remaining occupied | 598 | +0.178477 | +0.041676 | +0.040366 | +0.260519 |
| Remaining vacant | 388 | 0 | 0 | 0 | 0 |
| Other fresh steps | 464 | 0 | 0 | 0 | 0 |
| Total | 1,616 | +0.407465 | +0.092737 | −0.236487 | +0.263715 |

Pre-opening cost was 2.80× V76, but first-30-minute loss was 43.37% lower. Combined opening window gap was only +0.003196 (+0.35%); **98.79% of the fresh net deficit occurred after the first 30 minutes while occupied**. Tuesday and Friday contributed most of the fresh overall deficit. This reconciles the occupied-only win with the remaining-hours loss: the opening comfort saving dominates the pooled occupied-only result. The opening improvements do not establish that simply delaying preparation would preserve comfort. These are descriptive matched outcomes, not intervention estimates.

The first-AHU start times were 05:15, 05:10, 05:10 and 05:00 for Tuesday–Friday, against V76 05:40 on each day. Combined preparation and first-30-minute loss vs V76: Tuesday −10.87%, Wednesday −9.62%, Thursday +0.85%, Friday +19.97%. Wednesday used cool outdoor air initially; subsequent days adjusted local airflow and preserved larger thermal margins. Weather differs, so cross-day improvement is not a controlled memory ablation.

## Valid command errors: audit of intent vs applied values

The validator checks commands' shape, ranges and request identity, not whether the selected numeric positions reflect the model's intended device.

- Tuesday, steps 2594–2603: room 7 damper (zero-based slot 65) increased from 0.10 to 0.48 as the model discussed giving room 8 more airflow. Room 7 became overly cool, while room 8 needed cooling. At step 2604, Astra explicitly corrected the room mapping: slot 65 from 0.48 to 0.10 and room 8 slot 67 from 0.18 to 0.24. The exact wire values support the mismatch; the overall 0.502 K excursion also involved rebound and shared AHU changes, so attribution of all discomfort to the index mistake is not justified.
- Friday, step 3507: the comment requested a +0.01 damper increment for rooms 25 and 27. The submitted values instead changed slot 45 from 0.17 to 0.22 and slot 49 from 0.29 to 0.11. At step 3508, Astra corrected them to 0.18 and 0.30. Room 27 briefly reached 297.16 K then recovered by step 3510; measured weighted discomfort was 0.000867.
- A future named-device/command adapter can deterministically map sparse model-selected edits onto the exact official wire order, checking duplicate or unknown keys and unchanged fields. This would test the interface separately without changing the model's control judgment. No such adapter or modified policy was used in this run.

## Files and next research

- Commands: four chronological JSONL files, covering precisely steps 2493–4108, with native proposal, applied normalized vector, short comments and decision latency. Every new command matches the committed trace; prior pilot files remain unchanged.
- `comparison.json`: aggregate and opening phase comparison; `daily_comparison.json`: all matched days and occupied subsets; `phase_breakdown.json`: disjoint loss accounting by phase and component; `resume_receipt.json`: exact replay and run identity.
- No raw sensor traces, hidden per-room occupancy labels, rejected commands, request/run IDs or private evaluator traces are published. No V76 controller changes or competition submission.
- Next: separately test opening timing, ordinary occupied-hours airflow/SAT optimization and a named-device adapter. Prioritize Tuesday/Friday's measured failure modes. A controlled same-start-state experiment is needed to distinguish memory benefits from weather and starting thermal state.
