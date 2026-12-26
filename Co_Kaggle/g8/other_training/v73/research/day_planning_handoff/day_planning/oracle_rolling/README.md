# V73 rolling oracle day planning — separate diagnostic, known FIT only

This follows the preserved one-day plan experiment, without changing its
lead60 behavior or strict gates. It is an intentionally privileged oracle
diagnostic, not a deployable controller. No model fitted, no parameter tuning,
no new unseen data, no competition score, no repository publication.

## Preregistered scope

Exact corrected V71 baseline; same Fairbanks01, Phoenix04, Phoenix05,
Singapore07 generated known-FIT scenarios. 1,440 real scored decisions
(5 days) per run. Three complete calendar weekdays (first starts at decision
216, ends 504; subsequent ends 792 and 1080), then native continuation
to 1440, including one complete later day and actual next opening.
Compare exact V71, previous identical lead60 for only first oracle day, and
unchanged lead60 refreshed on each of three days. No new seam/terminal guard
or learned selection. One disabled-wrapper engineering parity case.

Every day at midnight an evaluator injects only that day's 288 exact
5-minute room occupancy bins into the controller module. It removes the
prior plan and clears the final one at t1080. The policy does not receive a
list of future days, prior raw labels, future weather, actual future room
temperatures/plant state, or future actions/reward. Corrected V71 remains
authoritative for physical sensor/model, device limits, emergency paths and
prepare/rollback/finish; the original final-13-tick abstention remains
unchanged. The outer evaluator verifies 864 reference plan bins against
the actual scoring callback in each trajectory, including baseline and
one-day evaluator only (not policy access).

Exact lead60 overlay SHA256
16fd3d7ddf84d15922fe1a260c52dd64417681db1f5715886050fbcd67d235bf
matches the original one-day archive. The dynamic bridge source is separate;
disabled 1,440-step commands/observations/reward/meter exact parity passed.
All paired starting prefixes and actual full occupancy timelines identical.
Every baseline and one-day arm exactly reproduces the first 1,152 original
action/observation receipts; rolling exactly reproduces first 504 decisions
and pre/day1 scores/meters. 12 scored reference/intervention trajectories,
17,280 decisions; plus disabled parity 1,440. All actual emitted actions
pass organizer legal contract and V71 issued tank checks; no added storage
fault or outstanding fault relative to paired native.

## Actual official simulator results

Equal four-scenario 5-day mean (weighted official normalized loss):

| Arm | Loss | Relative loss | Energy E | Carbon C | Discomfort D | Strict-tail failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact V71 | .01149595160 | 0% | baseline | baseline | baseline | — |
| One-day oracle then native | .01105521476 | -3.834% | -.879% | -.016% | -17.327% | 79 |
| Three-day refreshed lead60 then native | .00961906262 | -16.327% | -4.061% | -3.044% | -66.665% | 38 |

No arm passes the registered strict all-room/tail safety gate (0/4 qualified
cases in either). No model or policy promoted. There is substantial actual
oracle planning signal, but this is not a robust 15% real-schedule or
competition achievement: true future same-day room counts are intentionally
privileged. The controller merely executes a fixed schedule-behavior policy;
it is not a globally optimized MPC schedule.

### Exact per-case losses and rolling component changes

| Case | Native | One day | Rolling | Rolling loss | E | C | D |
|---|---:|---:|---:|---:|---:|---:|---:|
| tr-count01 | 0.02394074062 | 0.02367404377 | 0.02114679163 | -11.670% | -2.571% | -2.873% | -73.841% |
| tr-count04 | 0.00559527804 | 0.00516101849 | 0.00471351890 | -15.759% | -3.670% | -2.688% | -86.924% |
| tr-count05 | 0.00751218150 | 0.00703521288 | 0.00573382480 | -23.673% | -5.111% | -4.844% | -74.149% |
| tr-count07 | 0.00893560624 | 0.00835058389 | 0.00688211517 | -22.981% | -5.113% | -4.614% | -51.180% |

### Equal-scenario rolling day and rebound (% vs matched native)

| Segment | Loss | E | C | D | >5K occupied room steps native→rolling |
|---|---:|---:|---:|---:|---:|
| day1 | -34.450% | -15.776% | -13.950% | -95.635% | 0→0 |
| day2 | -25.686% | -6.692% | -7.259% | -97.451% | 2→0 |
| day3 | -23.118% | -6.856% | -5.587% | -97.146% | 0→0 |
| pre | +0.000% | +0.000% | +0.000% | +0.000% | 0→0 |
| rebound | +5.456% | +7.634% | +6.941% | -3.811% | 0→0 |

E/C/D are weighted official normalized loss terms (.2/.2/.6), not raw dollars,
physical kWh, emissions mass, or Kelvin. Actual modeled raw equipment meters
are separately retained in aggregate.json, W × 300 sec / 3,600,000. Pooled
raw kWh across four cases drops 3,347.46→3,240.58 (-3.19%): raw gas
2,750.38→2,673.19 and compressor 538.89→511.15, fan 55.83→53.70,
pump 2.36→2.53. Compression rate absolute value per official scorer.
Decision segment boundaries are not billing timestamps; primary score is full
prefix. Rolling alters 2,151 actual commands; one-day alters 2,022 (including
continuation divergence), not counts of independent samples.

## Material actual temperature tail audit (rolling vs exact native)

Every actual scored room temperature, actual occupancy and official comfort
bound was passively recorded and matched locally. No raw row released. Strict
38 metric failures include duplicated scope/room/worst/count summaries;
actual pairwise increase below is differentiated.

| Scope | Occupied room pairs | Worse | ≤1 ULP | >.05 K | >.1 K | >.5 K | >1 K | Max increase K | Worst actual abs native→rolling K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 7,302 | 109 | 0 | 17 | 4 | 0 | 0 | .21841 | 7.088→4.106 |
| 3 oracle days | 4,561 | 102 | 0 | 15 | 2 | 0 | 0 | .11862 | 7.088→.204 |
| Day 1 | 1,406 | 45 | 0 | 5 | 1 | 0 | 0 | .11862 | 2.859→.204 |
| Day 2 | 1,504 | 24 | 0 | 3 | 0 | 0 | 0 | .09998 | 7.088→.189 |
| Day 3 | 1,651 | 33 | 0 | 7 | 1 | 0 | 0 | .11215 | 4.526→.174 |
| Native final rebound | 1,434 | 7 | 0 | 2 | 2 | 0 | 0 | .21841 | 4.156→4.106 |
| First final rebound opening hour | 97 | 5 | 0 | 2 | 2 | 0 | 0 | .21841 | 4.156→4.106 |

Cold/hot specific: full cold worsened 38 pairs (11>.05 K, 2>.1 K, max .11862);
hot 71 (6>.05 K, 2>.1 K, max .21841). Oracle active days cold 37
(11>.05, 2>.1) and hot 65 (4>.05, 0>.1). Final rebound cold 1 tiny
(max .01926 K) and hot 6 (2>.05, 2>.1, max .21841 at opening).
No new >5 K crossings, and two native >5 K room ticks disappear.
Absolute occupied deviation is max(0, comfort_low−T, T−comfort_high);
pair increase threshold strictly >. Actual cold and hot reported separately.
Float32 ULP spacing at compared actual temperatures supports the numerical-noise
diagnostic; strict metric requirements remain unchanged. Candidate full mean
improvement and no new >5 K do not waive individual tail regressions.

## Rebound and inventory

Refreshing daily preserves strong reduction on all three days, and greatly
reduces the severity of rebound vs ending after only one day (maximum
temperature deviation worsening .753→.218 K over the matched 5-day prefix).
Nevertheless, after final midnight when reverting to native, combined loss is
+5.456% due to E +7.634%, C +6.941% despite D -3.811%. Final day-boundary actual
room temperatures show remaining thermal inventory proxy relative native:
Fairbanks mean -1.105 K, minimum per-room delta -1.924 K; Phoenix05 mean
+.657 K, maximum delta +1.920 K; Singapore mean +.805 K, max +1.054 K.
No slab or tank archive at each boundary, so this is not exact marginal
heat storage/rebound energy. Terminal endpoint slab/tank proxies are reported.

This motivates a separate prospectively defined terminal recoverability and
actual E/C/comfort constrained day planner, not a reinterpretation of
thresholds or reselecting this experiment. Distinct from ordinary perfect
vacancy masking, timing/reopenings and continuous refresh matter. Causal
room occupancy and reliable recovery estimates are still necessary for
deployment. No further experiment started here.

## Reproduction and bounded data access

First reproduce the preserved one-day oracle experiment from the companion
archive using its separately authorized FIT-only input index and exact corrected
V71. This diagnostic references those local receipts solely for replay parity.
Then independently execute rolling pilot.py --help and run registered arm/case
combinations using the same authorized index and simulator. summarize.py verifies
original receipt equality, daily bridge delivery, actual matched occupancy and
temperature material metrics. generate_driver.py deterministically regenerates
the rolling driver from the exact prior single-day source digest; it expects
both extracted source directories as siblings. Original model/metrics helpers
are included; the historical e119 evaluator is never instantiated.

This archive includes only source, protocol and aggregate records; original
capture and raw generated oracle plans, local per-step receipts, temperature
arrays or private notebooks are explicitly excluded. No remote writes.
