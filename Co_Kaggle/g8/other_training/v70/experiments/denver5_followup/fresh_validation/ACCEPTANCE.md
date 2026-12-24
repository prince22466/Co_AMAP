# V70 Denver room-peak repair: predeclared local acceptance

**Registration:** before opening any corrected candidate results. The primary panel is frozen in panel.json; source data and old-scope evidence are frozen in manifest.json. No simulator episode has been executed by panel author. Selected **fresh stock scenario-pair/date holdout, reused building/station identities**. All 30 provided combinations use six layouts and five stations; every individual layout and station was already exposed in V70 research. There is no defensible claim here about completely unseen layouts, weather stations, private competition data, or universal safety. Earlier pre-V70 research may have used even these exact public pairs; original V70 provenance is conservatively scanned and every mentioned scenario pair excluded.

## Locked cases (each exactly 8,640 control decisions, 300 s intervals)

| Purpose | Exact stock scenario | Start from unchanged Gin config | Exogenous station 30-day nominal hourly min–max (mean) |
|---|---|---|---|
| Primary 1 | building_train_1/denver_7 | 2023-09-24 06:00 | 0.2–28.3°C (12.94°C) |
| Primary 2 | building_train_5/phoenix_1 | 2023-01-29 06:00 | 0.4–26.1°C (13.92°C) |
| Primary 3 | building_train_8/fairbanks_8 | 2023-10-22 06:00 | −23.9–2.2°C (−10.63°C) |
| Primary 4 | building_train_4/singapore_3 | 2023-04-30 06:00 | 23.0–33.7°C (28.60°C) |
| Separate required stress (NOT part of mean) | building_train_8/phoenix_4 | 2023-06-04 06:00 | 23.3–43.3°C (34.37°C) |

Selection used original experiment/receipt *case identities* and stock weather/calendar only, not scores on these cases. Denver shoulder-season transition; layout5 in a different mild dry climate; deep cold; hot humid; additional hot dry. Nominal weather stats are from stock CSV intervals by configured timestamps, not inferred thermal loads, and simulator receipt actual timestamps are authoritative. All five new exact pairs were absent even from original V70 source mentions, extrapolating across pairings and stock dates, not across new layout/station identities. The additional fifth stress row never changes primary mean, irrespective of how well or poorly it performs.

## Diagnostic repair gate (NOT fresh evidence)

1. Reproduce the original failed Denver case **building_train_5/denver_3** over its exact unchanged 30-day stock configuration, actual pinned V67/V68 baseline receipts and original frozen V70 failure receipt. If changing instrumentation or simulator environment, re-run the baseline and validate exact paired identity before comparing. The historical cold peak worsened +0.132843 K and hot peak +0.126984 K; aggregate weighted discomfort was lower but not adequate.
2. Corrected model must not increase overall or opening-hour occupied cold/hot peak or violation counts vs either V67/V68, and weighted discomfort must not rise. Report individual affected rooms, occurrence timestamps and peaks; a lower maximum in another room is not a fix. Run/review the other three original public pairs as exposed regressions; no original panel score or prior successes enter fresh mean. Exact no-op rollback can pass a safety diagnostic but may not establish useful optimization.
3. Diagnostic iteration is allowed only on these already-exposed cases or separately labelled prior development cases, before committing one fixed revised notebook. Do not select rule constants or stop conditions from the fresh primary/stress panel.

## Primary score gate (retain original target)

On all four new complete cases, compare against **both** pinned V67 and V68. Equal case weights; arithmetic mean of scenario mean losses, not average ratios. Require independently:
- mean corrected loss ≤ 0.90 × mean reference loss;
- mean weighted energy cost lower; mean weighted carbon lower;
- aggregate and every individual case weighted discomfort ≤ reference;
- every case's occupied cold **and** hot room-step counts and worst cold **and** hot Kelvin deviations ≤ reference, both over the full horizon and the original first occupied hour window. All comparisons require no worsening (not an invented epsilon after seeing data).
- All matched individual room peak deltas reported, and room-specific worst cold/hot violations must not be hidden by reductions elsewhere. A separate stronger per-room peak check compares each room's full-horizon and opening-hour maxima against its corresponding baseline (requires per-room opening capture on both fresh arms); label fail/unknown honestly if not measured. Original global gates remain mandatory even when per-room check passes.
- Report raw modeled electric and gas kWh separately and together. Reconcile all meters, actual temperatures, per-room occupied exposure, weighted components and reward. Compare terminal sensible inventory (CVs, interior mass, tank) and subsequent opening comfort; a candidate ending with a depleted tank has not demonstrated inventory-preserving savings. Distinguish reported raw energy/carbon/score.

Separate hot-dry stress row is a mandatory safety test with same complete horizon, strict comfort and room-tail checks, no higher total loss, energy cost or carbon per reference (exact no-op permissible). State it separately, never average into the primary mean; any failure blocks a broad safety claim even if the primary mean passes.

## Freeze/evaluation discipline

Freeze exact revised notebook SHA-256, source paths/hash, original locked panel SHA, manifest SHA and actual runner/environment digest before running a primary **or stress** case. Don't choose a candidate based on baseline outcomes from these fresh cases either. All episodes use untouched stock Gin, floor plan, zone map, CSV, materials, occupancy schedule and equipment; default occupancy constructor seed 17321, stock convection seed 5, Python/NumPy seed 701613 as original benchmark. Every baseline and revised model executes actual TransferPolicy.get_action through simulator and records legal actions. Do not sample hidden future state, per-room true occupancy, simulated meter or evaluator-only outcomes as policy inputs. V67 can share V68's trajectory only if the independent typed action shadow is byte-for-byte identical for every step; otherwise replay a separate V67. Reject any mismatched timestamp/occupancy/source/config/geometry/weather/environment, incomplete horizon, action/digest inconsistencies or late model switch.

No score-based stopping, switching, dropping, changing gates, or modifying hard safety tolerance after opening fresh cases. If revision fails, retain results; next hypothesis requires another independently locked pair/date set, not tuning on these outcomes and reporting them as blind. No leaderboard submission or genuinely unseen-site claim from this panel.
