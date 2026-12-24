# V71 contextual bounded tank optimization — experimental comparison, not accepted
Standalone notebook candidate SHA256 `cc6026cd861fc5084a48f62ec509e2b215e9fd410935109d05548a7ffd5fa6e9`.
Rebuilt from exact V68 SHA256 `88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e`.
It extends the bounded physical retention and sticky safety mechanism tested
independently in candidate e11944fc… . No changes to V70 or training/acceptance
panels. No claim score gain on public leaderboard or material improvement.

## Added empirical adaptive context
- Learn causal AHU return T forecast discrepancy (area-weighted previous
  `response.prev_current` vs the newly arrived lagged room measurements), room
  forecast errors and observed weather/return support; require a contiguous
  local day of calibration and valid physical slew evidence.
- Prior support .60 K is the conservative upward-rounded pooled simultaneous
  fit maximum .59972 K. Independently measured on four **earlier exposed
  stock** development cases (building1/fairbanks1, building1/phoenix5,
  building2/fairbanks2, building2/phoenix6; 22,438 AHU-ticks, P95 .02794 K,
  P99 .13064 K, max .59972 K) and two previous calibration cases
  (building4/fairbanks4, building4/phoenix8; 10,356 AHU-ticks, P95 .01196 K,
  P99 .02709 K, max .39140 K). No sealed or current V72 data/label used.
  Empirical intervals are **not guaranteed future coverage**. Record local
  breaches; disable new holds during an outstanding gap when support changes.
  The public gateway outside-air measurement corresponds to the same current
  solver interval; a separate historical 6-case comparison with official
  weather interpolation found max1.424154e−5 K error, 307,584 room-ticks.
- Compute current *candidate-specific* entering supply interval via decoded
  actual SAT and recirculation, measured outdoor, predicted return ± causal
  support. Running AHU clamps supply to SAT; an off AHU keeps its water valve
  and uses a same-flow physical Lipschitz bound.
- Candidate-specific ratio uses lower endpoint for cold/lower-bound-risk
  rooms (does not underheat within local support), upper for hot/upper-bound
  risk (does not overheat within local support), midpoint otherwise. Signed
  error is rechecked after both normalized float32 and official protobuf
  packing, and adjusted representably when possible. Model comfort reserve
  per room is capped by existing V68 max_step0_dev (.12K) and available
  occupied-band slack after empirical uncertainty, so uncertainty cannot be
  resolved by simply assuming every room vacant. If both sides are risky,
  no new hold.
- Broad physical per-step backup bound is retained and independently checked
  before emitting the action. Local-optimal inverse ratio is projected to
  satisfy the broad contingency interval, with fallback to broad minimax
  if projection or native packing cannot preserve signed support. Record
  empirical and broad direct model-risk sums separately. Prospectively
  reserve full warm-up horizon at bounded supported slew; if interrupted
  demand spends empirical cumulative risk, disable further holds but
  continue safe per-step compensation until natural convergence.
- A same-target physical slew map is nonexpansive under identical supported
  rates. Every active/precharge water target remains the native command
  (no target-based billing hack). Only genuine small standby sensible
  inventory and represented valves differ. Continue physical reconciliation
  and sticky failure checks. Cross-zone thermal coupling, trajectory drift,
  interrupted/unknown future demand and actual unknown hidden equipment
  cannot be guaranteed by empirical pointwise bounds.

Physical stock constants constrained by public pinned simulator (including
zero default header resistance and .108 design Kv); conflicting metadata,
unsupported action topology or action normalization rejected. State remains
scenario-owned across native adaptive resets. No 15-minute gaps accepted as
five-minute rate samples; cyclical clock aliases week-plus-five-minute
elapsed time, which gateway cannot distinguish. Invalid/missing sensor
during retained state is explicitly unverified/fault, not a guarantee of
instant physical rejoin. Pending heat corrects relative represented service
difference while preserving native virtual feedback; normal supported V68
dispatch makes actual valves zero when HWS run off, but malformed
contradictory legal vectors are not a physical assurance on hidden plants.

## Verification
```bash
python Co_Kaggle/g8/rl/v71/build.py --repo . --out /tmp/Version71.ipynb
V71_REPO="$PWD" python -m unittest discover -s Co_Kaggle/g8/rl/v71 -p 'test_v71.py' -v
```
9/9 focused actual organizer PolicyAgent adapter regressions (only relay
transport intercepted). Includes directional postpacked signed bounds, positive
hold, immediate max native flow and subsequent natural rejoin, invalid inputs,
missing room sticky latch, time gaps, normalization/action metadata, strict
postpacked reject. No competition RPC/submission.

### Exposed Denver5 1160 matched decisions
This is V70 diagnostic development, NOT independent 30-day acceptance.
V68 compared against exact frozen contextual candidate. Identical occupancy
and timestamp hash. Native target unchanged in all active gap steps.
- Loss .002828951294180836 → .0028289039004511293 (−.00167531%).
- Weighted E .0009894112016310577 → .0009893999876927943.
- Weighted C .001737620181158552 → .0017375844386377376.
- Weighted D .00010191991701245127 → .00010191947913026835.
- Official raw gas −.03379250 kWh, electricity −.000004499 kWh.
- Separate physically accounted gas-heat proxy −.01915366 kWh (6.30×
  the small-surplus e119 saving). Candidate actual final tank350 K identical
  to baseline. Physical proxy integrates max(0, actual coil service +
  actual measured tank shell heat + actual sensible inventory delta) each
  step. It is not competition energy/carbon score or a real boiler efficiency
  estimate. Native command-target billing differs; report both.
- Measured .0113525390625 K retained surplus, one-time .0197723388672 kWh
  sensible inventory, 82 hold steps, seven contextual active compensations,
  one natural rejoin; zero unprotected, unverified, rejected, fallback,
  rate mismatch, clock-gap or cumulative budget exhaustion counters.
  Local max return discrepancy .3662658124 K <.60 prior.
  Maximum local direct model K sum .00015380621; broad direct model K sum
  .02550369564. Not physical trajectory bounds.
- Global occupied cold/hot peak .3837585449/.5256347656 K exact; full
  cold/hot room steps 32/118 exact; opening counts30/21 exact.

**Strict roomwise gate FAIL:** rooms14 and19 cold maxima each worsen
by one native float32 ULP (.000030517578125 K), including opening. Do
not round, restrict or change strict acceptance after result. Both the
small e119 baseline and this contextual candidate exhibit real physical
storage optimization but fail strict per-room no-regression. Aggregate
loss improvement is far short of 10%. Independent locked closed-loop
evaluation must precede any promotion; don't optimize against exposed case
or any reopened protected panel. No generalization claim.

Raw evidence, exact hashes, room/step/tank traces and the evaluation runner
are included; baseline original receipt is unchanged.
