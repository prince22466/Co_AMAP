# V74 research — Fairbanks01 V73 energy/carbon regression diagnosis

**Diagnostic, not a new controller or performance claim.** Uses the same known public-synthetic FIT Fairbanks01 building and nine-day interval previously used for the V73 engineering benchmark; no independent/CAL/final data was opened. Two read-only exact diagnostic replays (V72 and V73, 2,592 decisions each) reproduced the original entire actual observation, emitted action, reward, occupancy/comfort metrics and equipment-meter receipts exactly. Notebook code, controller decisions and simulator behavior were not edited; evaluator-side read-only wrappers record existing calculated quantities and pass through the original outputs. All 5,184 new actual decisions matched retained receipts. Original V73 research remains untouched.

## Findings

V73's soft readiness candidate tightened 2,123 active-service room targets on 315 decision ticks, all in the heating direction, average tightening only **0.028574 K**. It did not change any AHU on/off, SAT, recirculation, hot-water switch or tank-temperature command. Reheat valve/room damper corrections and shared HWS pressure did change. HWS pressure changed on all 315 direct target ticks and 813 of 814 changed-action ticks overall. This changed physical reheat demand, not the boiler tank-storage policy.

| Actual benchmark term | V72 | V73 | V73 − V72 |
|---|---:|---:|---:|
| Weighted loss | 0.026297288242 | 0.026320960041 | +0.000023671798 |
| Weighted energy cost | 0.006651884660 | 0.006659355272 | +0.000007470612 |
| Weighted carbon | 0.017148830249 | 0.017166924371 | +0.000018094122 |
| Weighted discomfort | 0.002496573334 | 0.002494680398 | −0.000001892936 |

Resource-cost increase was about 13.5 times the discomfort-score reduction. Native service was already tightly regulated. In 309 of 315 direct-target ticks both controllers had *exactly zero* actual instantaneous official discomfort; these ticks added **5.97725 kWh gas**. Five direct ticks decreased discomfort and one increased it. On the 959 actual occupied room-ticks whose target V73 narrowed, V72 was already inside its true comfort band on 958; median V72 reward-time distance above heating bound was **0.082 K**, 10th percentile 0.045 K. This supports avoiding unjustified positive readiness, not mechanically loosening an already-narrow native band. Actual instantaneous discomfort and occupancy are retrospective evaluator outcomes, unavailable for prospective control. A zero immediate penalty does not establish that a previous action's future thermal-risk reduction was unnecessary.

### Meter/boiler decomposition

| Meter | Extra physical kWh | Extra kg carbon | Mean weighted carbon delta |
|---|---:|---:|---:|
| Natural gas | +4.830245 | +0.875496 | +0.000017807979 |
| Fan | +0.102808 | +0.010521 | +0.000000214875 |
| Pump | +0.033970 | +0.003491 | +0.000000071245 |
| Compressor/ASHP | 0 | 0 | 0 |

Gas explains **98.42%** of weighted carbon regression. Read-only instrumentation of `Boiler.compute_thermal_energy_rate` reproduces the gas reading as nonnegative flow-heating + tank dissipation + inventory-change rate, including explicit zero-floor correction and a tiny float32 reward-message rounding residual. Across these trajectories **+4.830247 kWh** was actual water-loop flow heating. Extra boiler dissipation, tank inventory heating and zero-floor correction were all exactly zero; measured tank temperature trajectories matched and V71 modified no storage actions in either arm. Boiler flow-heating and actual per-room coil reheat net difference match to numerical precision (both have the same integrated +0.132186 kWh flow-minus-reheat imbalance; do not identify their absolute totals as exactly equal). Accordingly, this failure is **not** a tank-storage or tariff-only problem.

Actual total incremental coil heat was +4.830247 kWh: +5.553902 kWh across rooms occupied during their reward intervals, −0.723656 kWh across vacant rooms. On direct target changes the narrowed rooms received +6.142987 kWh; other rooms on those same decisions −0.103951 kWh. This is measured thermal service, not a per-room gas/fan bill and not a causal marginal attribution to individual rooms. Resource impact was increasingly coupled through the common hydraulic pressure despite a tiny nominal target shift. The recovery/tank problem and active-zone service problem should remain separate.

### Tariff and timing

Read reward coefficient and both fuel cost functions from the same official simulator object on each exact realized interval. Here electricity price 0.16/0.18/0.20 USD/kWh and electricity carbon intensity 0.08779191–0.10473593 kg/kWh vary by the official **UTC reward interval start**; January gas price 0.03077752 USD/kWh and gas carbon 0.18125296 kg/kWh are constant per physical kWh. Weighted scoring normalizes each interval cost/carbon by the corresponding combined electric and gas reference costs/carbon. Coefficients identical between arms. Gas normalized carbon coefficient varies slightly because the electric denominator changes. The raw gas kg contribution is not directly equal to weighted carbon.

For each resource, the score delta decomposes exactly into a physical quantity component (`sum(delta_kWh) * baseline_consumption_weighted_mean_marginal_coefficient`) plus a timing/profile component (`sum(delta_kWh * (actual_interval_coefficient - reference))`). Gas carbon **summed** weighted quantity effect +0.046680441, timing effect −0.000522160, net +0.046158280; divide by 2,592 to get mean. Timing actually offset about 1.12% of the gas quantity effect; the cost regression is not produced by tariff reassignment. Changing time alone is insufficient to fix this case.

### Change propagation

315 direct target ticks produced +6.039037 kWh gas; 499 changed-action continuation ticks with no current target change produced −1.208793 kWh; 601 unchanged-action post-first-divergence steps generated zero gas delta. Actual reward-occupied building ticks accrued +5.891090 kWh gas while all building-empty reward ticks saved 1.060845 kWh. There was no supported early pre-recovery target change. Thus active tightening was not paying back resource use during the tested continuation. This is a trajectory comparison; intervened and continuation ticks are correlated and should not be treated as isolated one-step rewards or independent labels.

Matched initial divergence at decision 1177: pre-prefix observation/action receipts identical, native target arrays identical, and five room bands were narrowed. Five dampers, six valves and shared HWS pressure changed. Actual immediate gas increased 0.065620 kWh (+0.000483 kWh fan). First changed observation appeared at step 1178; room thermal observations may lag different device measurements. Direct target changes with exact matched observation were only one tick; later trajectories diverged. Over next 12 action intervals there were ten direct target decisions; +0.188072 kWh gas, so this continuation is not the isolated future value of the first change. No further intervention or counterfactual training has been run.

## Generalized V74 implications

- Separate arrival/readiness forecast from physical control intent and demand. V73's positive urgency tightening is directionally resource-increasing; it chooses a buffer whenever forecast evidence and existing demand coexist, without demonstrating that native **executed-action forecast** risks a comfort excursion or that extra heating is worth its carbon. Use uncertainty-calibrated executed-action thermal margins and candidate-specific forecasts, not actual future penalty labels and not merely native free/idle prediction.
- Compare candidates against native dispatch at each supported causal state, including the shared AHU/plant hydraulic response. An unchanged valve percentage does not mean unchanged water flow under a changed pump-pressure command. A whole-AHU marginal E/C objective plus predicted risk constraints across all rooms is needed; do not optimize each room independently. Account for the measured tank state/quantization and retain V71's independent transaction and native emergency safeguards. No pressure or valve setting should be replaced on the basis of absolute meter correlations.
- Require positive marginal expected net value over a bounded physically justified continuation, with a robust individual-room/tail safety constraint. An independently safe resource-saving branch can explore reducing excess demand, but this Fairbanks baseline has ~0.08 K typical occupied cold margin; wide blanket setbacks or unilateral pressure reductions are not justified. A near-zero D observation under incumbent control is not a forecast of the counterfactual alternative.
- Use matched scenario and state continuation rollout pilots on known FIT climates, then freeze selection and test disjoint buildings/weather. No city-specific exception, no hardcoded hours, no actual future occupancy/reward or hidden labels at runtime, no claim of qualification from this diagnostic. The same marginal budget/shared-plant design can address other climates' physical cost and comfort-tail regressions, but those mechanisms require their own evidence.

## Reproduction and scope

Canonical V72 notebook SHA-256 `0c0436e791a7d23452d10090f223e0c682b53b0923854032c5e9419dbbd69df5`; V73 notebook SHA-256 `41093e61a6dc723dc0411dc8e23f5ef6dbe6904d361aa27de71f34a40773140b`. Requires the exact existing authorized FIT index/config and V73 causal planner evaluation source/retained local receipts, neither private traces nor source notebook contents are duplicated in this diagnostic handoff. `replay.py` validates notebook/config hash and every actual archived observation/action hash, recomputes complete reward and comfort metric receipt and exact meter totals. It uses read-only simulator wrappers on the existing physical boiler and VAV calculations plus controller target pass-through; every original action/hash/output matches, which is an important check that diagnostic instrumentation did not change behavior. A run with changed simulator code or missing hook support fails closed rather than fabricating metering evidence.

```bash
# Use the exact original compatible simulator environment and authorized local
# V73 evaluator source directory with benchmark.py, v73_eval.py, v73_metrics.py.
for ARM in v72 v73; do
  python replay.py --repo "$REPO" --prior-source "$V73_EVALUATOR" \
    --fit-index "$FIT_INDEX" --receipts "$V73_LOCAL_RECEIPTS" \
    --v72 "$V72" --v73 "$V73" --arm "$ARM" --out "replay-${ARM}.json"
done
python summarize.py --receipts "$V73_LOCAL_RECEIPTS" --out aggregate.json
```

The replay writes `.private-npz.npz` telemetry in local working directory, never publish these files. The handoff whitelist contains the two diagnostic scripts, aggregate results, explanatory notes, and two aggregate verification receipts. It contains no raw step rows, action/occupancy/reward/temperature trajectory, protected data, or model weights. Exact hash checks of all artifacts in `FILES.sha256`.
