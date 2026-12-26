# V73 oracle day-ahead room planning pilot — research only

This experiment intentionally gives a diagnostic controller the exact per-room
occupancy plan for one fixed calendar day. This is not a competition input,
a deployable policy or a mathematical upper bound on perfect scheduling.

## Method and boundaries

The paired reference is the exact corrected V71 notebook
(6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456).
Four previously known FIT cases: Fairbanks01, Phoenix04 (cooler weather),
Phoenix05 (hot weather), Singapore07. First complete weekday after start,
selected by calendar only. 1,152 decisions per run. One day's oracle plan
is exactly 288 bins of 5-minute per-room occupancy; no previous/next-day
oracle and no future weather, temperatures, plant state or reward accessible
to the policy. Actual simulator reward occupancy for action t covers the
next interval [t+5,t+10), matching archived current occupancy at t+2.
All 288 plan bins match actual official simulator room occupancy in every run.

The complete corrected V71 transaction remains: actual public sensor,
prepare, controller dispatch, rollback, finish. Same-step invalid/tied-tank
failure blocks oracle intervention. Native thermal prediction/identification,
legal actuator encoder, physical pending feedback, emergency and forecast
handling are retained. The public aggregate is unchanged and checked against
the known within-day plan. The oracle schedule's occupancy admission is the
research-only change, not a way to infer hidden occupancy in live competition.

Fixed candidate arms, registered before evaluation in protocol.json:
- Native: exact corrected V71.
- Mask: within native active service, use exact 60-minute known room vacancy;
  leave native building schedule and pre-recovery path unchanged.
- Lead60: occupancy-aware mandatory comfort and per-room bounded glide toward
  next arrival/reopening within 60 minutes; native vacancy bounds outside
  the lead, with a planner service context passed to the existing native
  dispatcher.
- Lead120: same with 120-minute lead plus at most .25 K interior cooling
  reserve in supported hot conditions/current tariff below next planned hour.
  The candidate does not assume gas heating is cheaper at night.

These are THREE prospective discrete schedule/behavior candidates evaluated on
the actual simulator. The test screens them against an objective and
constraints; it is not a global mixed-integer or continuous optimal control
solve, does not choose per-step actions by inspecting future rewards, and is
not proof of the best possible controller.

## What actually happened

4 native + 12 oracle trajectories, 18,432 official decisions, plus a 1,152-step
disabled-wrapper parity run. All exact pre-plan observation, action and reward
prefixes match. All emitted actions legal, actual occupancy timelines identical,
same observed same-day oracle bins, no newly latched storage faults or
outstanding faults. After the planned day, oracle is disabled and the original
native controller continues through next actual openings and end of prefix.

Equal-scenario mean actual official normalized loss (lower is better):

| Arm | Loss | Relative loss | Weighted energy | Weighted carbon | Weighted discomfort | Strict-tail failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | .01073338 | 0% | baseline | baseline | baseline | — |
| Mask | .01077485 | +.386% | -1.559% | -.488% | +5.371% | 120 |
| Lead60 | .01020530 | -4.920% | -1.219% | -.084% | -20.916% | 76 |
| Lead120 | .01023562 | -4.638% | -.776% | +.304% | -21.115% | 85 |

No arm passes the preregistered joint gate across cases. No accepted model,
no final selection and no learned controller is claimed. Lead60 shows the
clearest benefit of explicit future arrival/reopening planning instead of
a vacancy-only classifier. Actual losses improve in all four cases, but
worst occupied room/tail constraints are necessary.

### Lead60 case and continuation detail (percent change from paired native)

| Case | Interval | Loss | E | C | D |
|---|---|---:|---:|---:|---:|
| tr-count01 | 96h full | -1.482% | +0.894% | +0.723% | -15.986% |
| tr-count01 | oracle decisions | -33.807% | -17.630% | -18.619% | -96.839% |
| tr-count01 | native continuation | +4.174% | +3.902% | +3.866% | +6.243% |
| tr-count04 | 96h full | -8.456% | -2.541% | -1.730% | -46.891% |
| tr-count04 | oracle decisions | -26.702% | -8.834% | -5.026% | -99.930% |
| tr-count04 | native continuation | -0.711% | -0.307% | -0.509% | -2.609% |
| tr-count05 | 96h full | -7.516% | -2.317% | -2.167% | -21.480% |
| tr-count05 | oracle decisions | -42.559% | -24.991% | -24.586% | -88.742% |
| tr-count05 | native continuation | +5.849% | +6.681% | +6.495% | +3.908% |
| tr-count07 | 96h full | -8.194% | -2.039% | -1.826% | -17.630% |
| tr-count07 | oracle decisions | -34.988% | -8.678% | -8.262% | -97.476% |
| tr-count07 | native continuation | +0.370% | +0.762% | +0.703% | -0.283% |

Equal-scenario lead60 on oracle day: loss -34.450%, energy -15.776%, carbon -13.950%, discomfort -95.635%. The later native continuation: loss +3.218%, energy +3.496%, carbon +3.112%, discomfort +2.989%. These intervals are segmented by decision, while the actual official billing starts one step later. Full metrics remain the primary comparison.

Energy/carbon/discomfort (E/C/D) above mean the actual weighted normalized
official loss terms (weights .2/.2/.6), averaged over the stated decision
window. Raw kWh components are reported separately in aggregate.json, obtained
from the actual official rates in W times 300 sec / 3,600,000. Signed cooling
rate is converted to absolute electric rate as in the actual scorer. This is
not a utility invoice. On Fairbanks lead60, raw oracle-day gas 208.69→169.71
kWh, but subsequent gas 1,288.82→1,338.55 kWh, explaining rebound despite
lower overall discomfort.

## Material strict-tail audit

Exact original policies were passively replayed for native and lead60 in all
four cases (additional 9,216 scored steps). Every command, observation hash,
official reward metric, meter, terminal proxy and oracle diagnostic matches
the original receipt where the scope applies. Actual scored temperatures,
comfort bounds and actual occupancy were compared locally; no raw room rows
are included in the handoff. The previously counted 76 strict failures are
summary-metric failures (counts, maximums, degree-minutes, room/opening scopes),
not 76 distinct room-time pairs.

| Interval | Actual occupied room pairs | Worse absolute deviation | ≤1 float32 T ULP | >.05 K | >.1 K | >.5 K | >1 K | Max increase K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 5,868 | 105 | 4 | 16 | 9 | 2 | 0 | .75302 |
| Oracle day | 1,406 | 45 | 0 | 5 | 1 | 0 | 0 | .11862 |
| Later native | 3,155 | 60 | 4 | 11 | 8 | 2 | 0 | .75302 |
| First later opening hour | 117 | 11 | 0 | 8 | 6 | 2 | 0 | .75302 |

Actual per-room cold deviation is max(0, comfort_low−temperature); hot is
max(0, temperature−comfort_high). Absolute is max(cold,hot). Increases above
threshold are strict >; ULP is the larger float32 spacing of compared measured
temperatures. Degree-minutes is actual occupied room deviation × five minutes;
person-degree-minutes additionally multiplies by actual occupant count.
Both cold/hot worsening and net improvements are in tail_audit.json by case,
decision segment and opening window. Cold worsened 25 pairs (6 >.05 K, 3 >.1,
2 >.5); hot worsened 80 (10 >.05, 6 >.1, 0 >.5).
On the planned day the worst actual absolute deviation falls 2.859→.204 K
(worst cold 2.859→.119, hot 2.726→.204). Both >.5 K worsened pairs are genuine
cold violations at first post-oracle opening. Worst Fairbanks next opening
7.088→7.841 K, Phoenix05 hot 3.912→4.200 K, Singapore hot 3.606→3.777 K.
No new crossing above 5 K, but a worse severe magnitude is material. Strict
promotion criteria are not relaxed.

## Recommended next research

The day benefit is real, but a significant fraction is lost when the oracle
policy stops at midnight. Compare a prospectively locked rolling-day oracle
planner (new exact day only at each midnight) with explicit end-of-day
recoverability/thermal inventory constraints and an extra native continuation
day. A more optimized plan should score service start, variable room lead and
bounded hold/terminal margins across the whole day plus next opening. Use
native conservative active heat physics and a separately validated passive
retention predictor/uncertainty; don't rank candidate actions only by a surrogate
or hand-wave shared boiler cost. Keep actual per-room worst/tail and next
opening constraints; use actual matched-state simulator candidate evaluations,
fixed budget, FIT-only search. A deployed version must eventually replace
oracle input with genuinely causal occupancy forecasts and abstain where
uncertain. Existing poor opening-time prediction accuracy does not make
oracle performance attainable in deployment. No new experiment executed
in this handoff.

## Reproduction

Python 3.12 and pinned organizer simulator; known FIT-only long capture index
and exact corrected V71 are external authorized inputs, not redistributed.
Run pilot.py for each case/arm using flags shown by --help, then summarize.py.
Run generate_diagnostic.py to reproduce diagnostic_replay.py from the original
source digest; execute diagnostic replay on native/lead60 for all four cases
with same arguments and diag-<case>-<arm>.json output path. audit_tail.py
checks parity and writes aggregate-only tail_audit.json.

The archived helper files are the exact #309 evaluator/metrics/model sources
used for array-safe JSON, official timing/reward helpers and tail comparisons;
the historical e119 evaluator itself is never instantiated. The separate
resource/timing/model pilot records remain separate research evidence. No
raw oracle arrays, generated notebooks, room-time labels, raw per-step action
or temperature data, or sensitive unpublished traces in this handoff.
