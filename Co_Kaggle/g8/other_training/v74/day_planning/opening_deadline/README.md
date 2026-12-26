# Causal opening timing and V72 room-priority evidence

These two offline diagnostic scripts use the nine previously exposed, generated V72 development FIT building trajectories, with exact source/cache hash checks. They do not train a new controller, use hidden evaluation material, or imply independent generalization. Room truth is used only as retrospective outcome, not in the historical features or live forecast.

## Building arrival deadline

On the 126 complete publicly scheduled days containing actual occupants, the first public positive headcount observation occurred exactly **10 minutes after** the decision associated with the first actually occupied reward interval. The real action-aligned first occupancy delay relative to public schedule opening ranged −20 to +155 minutes, median +50 minutes. Thus treating the public clock as actual room arrival or using the public observation as an action deadline both introduce timing error.

On 108 days with at least two matching complete earlier days, the prospective minimum observed offset from the prior ten days (with the ten-minute action correction) has MAE 17.685 min but is late on 17/108 (15.74%; worst 75 min late). Public schedule opening minus 5 min, on exactly those days, has MAE 50.88 min but is late only 2/108. The five-day median is late 51/108. A historical expected arrival distribution is informative but its estimated point/earliest history does not safely authorize deferring all service. The earlier-date, other-climate cold-start q10 diagnostic has only 16 evaluable days and remains late on 2; no qualification.

## Which room is occupied first?

Frozen V72 original posterior cache provides the per-room count distribution in the historical public *first three positive-building readings*, covering the first 15 minutes. A prospective ranking averages the expected count of those three historical intervals across matching completed earlier days (2–10), with no current-day actual per-room occupancy access. This remains a ranking of room priority, not a calibrated joint arrival probability; tied scores use probability of selection under uniform ties rather than arbitrary room IDs. Evaluate retrospectively at today's first public positive reading, corresponding exactly to the previous action-aligned first occupied reward in these traces.

| Score from prior completed days | Top-1 hit, 95 singleton first arrivals | Top-2 hit |
|---|---:|---:|
| Original posterior first 5-min slot | 13.68% | 27.37% |
| Maximum occupied mass in first 15 min | 50.53% | 68.42% |
| Mean expected count in first 15 min | 51.58% | 76.84% |
| Prior latest day first15 mass | 41.05% | 53.68% |
| Room area only | 15.79% | 29.47% |
| Uniform | 13.30% | 26.61% |

All 108 supported opening events (including multiple simultaneous first rooms): expected-count top1 50%, top2 75%; occupant-weighted coverage 47.36%/71.98%. Top2 hit by climate: Fairbanks 75%, Phoenix 69.44%, Singapore 80.56%. These are repeated known-FIT days and are descriptive, not independent validation or proof that preparing the top two rooms is sufficient. Keep whole-building thermal protection; condition timing on the full room count distribution, measured thermal state, and physical recovery capacity. Zero building headcount can update the arrival timing distribution, but by itself does not identify the first room.

Reproduce with prior local FIT index and authorized frozen V72 posterior caches:
```sh
python deadline_probe.py --index FIT_INDEX --out aggregate.json
python room_priority.py --index FIT_INDEX --cache V72_FIT_CACHE --out room-priority.json
```
Only source and aggregate evidence are included; not raw labels, room time series, or occupancy tapes.
