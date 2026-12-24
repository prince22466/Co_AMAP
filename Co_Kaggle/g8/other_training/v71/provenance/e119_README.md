# V71 bounded physical storage repair — experimental, not accepted
This is the small-surplus physical-storage branch built on pinned V68 notebook
SHA256 `88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e`.
It is a standalone gateway notebook. It reconstructs the native controller
and appends a scenario-owned storage safety transaction. V70 remains unchanged;
its historical capped rejoin experiment had 14 unprotected active-gap steps.
This branch does not claim a new competition record or a 10% loss reduction.

## Four repairs and constraints
1. Keep only a physically retained positive sensible-heat difference when the
   virtual native tank is reaching the legal 310 K lower limit and supported
   standby/heat-day history and thermal headroom are present. Do not retain
   a large arbitrary hot inventory based on previously observed precharge lead.
   Native water target is unchanged in every subsequent active/precharge step.
   For equal supported slew rates the same-target clipped state map is monotone
   and nonexpansive. A surplus can persist, but cannot amplify; naturally
   rejoin when native saturates. During every positive-flow active gap,
   preserve shared pressure/air actions and compensate each represented valve
   at a minimax supply midpoint. Check all-room and total delivery-error bounds
   after actual float32 gateway and native protobuf serialization. Non-running
   AHUs retain the same valve, with same-flow thermal Lipschitz bound.
2. Scenario-level fault latch/counters and actual-vs-reference water history
   survive an inherited adaptive actor reset. Missing/invalid room/tank or
   disconnected time breaks evidence; if state support is lost while retaining,
   count unverified state, disable new optimization, and roll back speculative
   virtual actor state before actual-measurement redispatch where applicable.
   This cannot remove an already stored physical difference instantly; such
   a failure is disqualifying, not a proof of recovery.
3. Accept full non-saturated slew samples only from two adjacent valid five-
   minute observations and the previously emitted actual command. Restart
   support after discontinuity; require three consistent rise and fall
   observations. Gateway cyclical time cannot distinguish a whole week plus
   five minutes from five minutes alone; there is no absolute timestamp.
4. Reject unsupported metadata, invalid topology/indices, normalization bounds,
   inconsistent observed rates, or nonrepresentable proposed actions before
   any altered action is emitted. Correctly mirror the organizer scalar
   normalizer plus protobuf native float32 arithmetic; don't infer physical
   flow from an unrepresented real-valued candidate.

Actual vs virtual temp, native vs issued target, gap events, observed rates,
risk counters and cumulative bounds are separate. A native target is not the
actual tank temperature. No lowering the target to match a reachable interim
state just to benefit simulator billing. Maintains V68 pending heat estimate
with a correction only for represented actual-vs-reference modeled heat
difference, preserving native feedback approximation. Stock plumbing
(Kv=.108, pressure0..20 bar, publicly generated default shared-header R=0,
discharge cap308.15 K) is a pinned simulator assumption, not inferable from
missing metadata. Contradictory explicit metadata is refused. No guarantee
for arbitrary hidden plants or service after lost state support.

The global per-room prior model gain upper 1.3 and broad stock entering-air
support control the cap. The risk reserve uses existing V68 base_margin=.018
K, worst-rate full continuous 310..350 K heat-up (18 ticks with observed
2.5/0.5 K per 5 min), and numerical headroom. It is an absolute **direct model
disturbance** sum, not a physical temperature safety proof through nonlinear
feedback, uncertainty, cross-room coupling or indefinitely alternating
demand. If interrupted demand exceeds the monitored budget, disable new
holds but continue necessary bounded active compensation until physical rejoin.
Estimated gain and rates are observed support, never guaranteed future
conditions. No claim that small per-step error yields no cumulative room
temperature effect.

## Reproduce focused tests
```bash
python Co_Kaggle/g8/rl/v71/build.py --repo . --out /tmp/Version71.ipynb
V71_REPO="$PWD" python -m unittest discover -s Co_Kaggle/g8/rl/v71 -p 'test_v71.py' -v
```
The 8 organizer-adapter regressions execute the actual two code cells and
intercept only Kaggle relay transport. Includes positive physical floor hold,
immediate maximal valve/pressure heating, native water-target exact parity
over all 16 active heating intervals to natural convergence, rate gap,
sticky fault, metadata deny, postpacked rejection, native parity and two resets.
No actual competition RPC/submission executed.

## Paired exposed Denver layout5 diagnostic: 1,160 steps (not held out)
Frozen candidate SHA256 `e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23`.
Same stock configuration/weather/start, seed701613, occupancy/timestamp
hash, V68 baseline, 5-minute scorer. Case was explicitly reopened for
diagnosis of V70 peak-room regression; not an independent 8640-step test.

| Quantity | V68 | V71 |
|---|---:|---:|
| Official loss | .002828951294180836 | .0028289431619684586 |
| Weighted energy cost | .0009894112016310577 | .0009894095407403734 |
| Weighted carbon | .001737620181158552 | .0017376152087333655 |
| Weighted discomfort | .00010191991701245127 | .00010191841358383838 |
| Raw gas kWh | 1547.39172525915 | 1547.3870488306698 |
| Raw electric kWh | 194.57522382987912 | 194.5751733986448 |
| Physical gas-heat proxy kWh | 1532.900950078355 | 1532.8979077420613 |
| Worst occupied cold K | .383758544921875 | .383758544921875 |
| Worst occupied hot K | .525634765625 | .525634765625 |
| Occupied cold/hot room steps | 32/118 | 32/118 |
| Terminal tank K | 350 | 350 |

Two actual retained spells, 200 HOLD steps, max actual retained difference
.0009765625 K, one-time stored heat .0017008463541667 kWh/spell, summed
.0034016927083333 kWh over two spells. **Do not count repeatedly held inventory
on every step as savings.** Twelve active gap steps all compensated, zero
unprotected/rejected/unverified/rate-mismatch/clock-discontinuity counters,
2 natural rejoin events. Every active-gap native water target matches paired
V68 bitwise at the represented native value. Maximum direct model single
step risk .0001133285 K, whole-spell direct absolute sum .0005564595 K.
Energy/carbon/loss and physical heat input fall only slightly (loss
−.00028746%, physically-accounted heat input −.00304234 kWh). Actual coil
and shell totals can rise slightly while avoided cooling/reacquisition wins.

**Strict room-tail gate FAIL:** room20 cold peak increases by one native
float32 temperature ULP, .000030517578125 K, also in opening window.
All global and opening extrema and cold/hot counts are unchanged. No
promotion by rounding or dropping per-room checks. This is a true tiny
physical storage improvement but NOT a strict comfort-passing optimized
controller or material competition-score improvement.

The separate physical heat-input proxy is max(0, actual total coil kWh +
shell dissipation from measured pre/post tank midpoint + actual sensible
inventory delta) per 300s interval. Native competition meter instead uses
command setpoint in part of its heating computation. Report both. Measured
tank is read from existing state without polling mutable boiler sensor.
Pre-coil return-temperature water balance crosschecks captured delivered
coil heat in all 289 positive-flow steps to 3.55e−14 kWh maximum discrepancy
in each arm. Physical proxy not a substitute for competition cost/carbon
scoring, no real-world boiler efficiency claim. Matching terminal stored
heat avoids gains created by draining final inventory.

The benchmark script, exact configuration and input/source hashes, receipts,
time/action/room service and physical tank traces preserve reproduction.
Independent full-season held-out acceptance (including per-room full and
opening peaks, counts, comfort and energy/carbon) remains required.
