# V74: adaptive partial-room service (development only)

This follow-up tests an intermediate amount of room service rather than simply denying vacancy service or providing full native comfort. Exact parent is the final combined R3 research candidate (not promoted), notebook SHA-256 `9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee`. Two prospectively registered partial-band modes and a separate direct equipment allocation mode. All use causal public data; no true occupancy, future weather or labels during policy execution. 4 × 4 × 2,592 actual decisions on the known development FIT panel (41,472), plus a read-only 2,592-decision rejection audit. The fourth arm is a separately registered positive-gain hurdle diagnostic. This is not an independent/hidden evaluation.

## What changed

**One-step:** in an active room currently in comfort, trim only the heat/cooling demand side of the native target by the product of corroborated vacancy mass and thermal slack. The weight is the minimum of the older current/action vacancy marginals and current count distribution P0 (validated aggregate, room mapping and clock), discounted by readiness urgency where available. This is not a calibrated joint probability. All targets stay inside the true occupied band with two times the native learned temperature residual sigma as inward reserve. The native binary vacancy mask, pre-recovery, holiday modes, emergency routing and shared legal plant limits remain unchanged.

**Two-step:** also solve the native affine no-air recurrence `T2 = idle + memory*(T1-current)` for the extra first-step reserve needed if the following action is unforced. Near-zero memory requires the next unforced free temperature to be inside the inward comfort band. This is a conservative model-based bound, not a proof of safety or of future full-system behavior.

**Direct allocation:** instead of changing target temperature, preserve the native first-step thermal service at the nominal tank temperature through physically constrained airflow and reheat tradeoff. Reduce each supported room's airflow toward its legal native-pressure floor in proportion to its corroborated vacancy mass and retain unsupported-room flow. Jointly solve pressure/damper, quantize those commands, solve inverse room heat balance for valves, and reject any increase of modeled absolute valve sum/max. Compare the candidate and actual native dispatch using the existing R3 adaptive uncertainty score with unchanged targets and robust per-room cold/hot and resource constraints. Pressure/airflow candidates use two deterministic fractions, not learned policies. Final native shared water command remains authoritative; this is not a calibrated actual ventilation, indoor air quality or full plant hydraulic guarantee.

## Actual result

All figures compare to the previous combined R3 mean (0.011489978972). The established four-case qualification requires real changed actions, lower loss, no increase in energy/carbon/discomfort, no worse room or opening tails, and no new storage failures. No variant passes.

| Variant | Loss change | Weighted energy | Weighted carbon | Discomfort | Target/actual changes |
|---|---:|---:|---:|---:|---|
| One step | +0.004153% | −0.017067% | −0.018133% | +0.113196% | 9,588 room target ticks; 3,644 changed action decisions incl. continuation |
| Two step | +0.0000091% | −0.0000058% | −0.0000078% | +0.0000891% | 7 room target ticks; 611 changed action decisions incl. continuation |
| Direct allocation | 0% | 0% | 0% | 0% | 36 feasible alternatives, zero selected; all 10,368 emitted actions identical |
| Positive-gain diagnostic | −0.001547% | −0.001592% | −0.002006% | −0.000114% | 21 accepted allocations and 250 changed decisions incl. continuation, 1/4 strict improvement vs parent |

One-step total trim was 29.300 K summed across all target ticks (rounded per decision), only about 0.0031 K per changed room-tick. That tiny target variation still changed physical trajectories and worsened discomfort; it is not automatically safe just because target bands lie inside actual comfort. The two-step reserve almost entirely abstains. Direct allocation proposed 36 physically feasible modeled alternatives in Fairbanks and no candidates passed unchanged robust scoring gates; it reproduced the actual parent trajectories exactly. This is not evidence that no other equipment allocation could help; the separate hurdle diagnostic identifies a small real gain.

**Why did all 36 allocation alternatives fail?** The exact read-only Fairbanks replay matched all 2,592 previous emitted actions, observations, metrics and meters. All 36 alternatives passed finite, resources, cold and hot guards, but failed the existing fixed 0.2% predicted cost-improvement hurdle. A separate diagnostic removes only that fractional hurdle at the direct-equivalent allocation callsite (strict positive gain beyond the same numeric floor, no change to other guardrails). It accepted 21 actual interventions in Fairbanks, changed 250 actions including feedback, and saved 0.11441 kWh gas, 0.01074 kWh fan and 0.00109 kWh pump over the nine-day episode. No strict occupied/opening tail metric worsened and E/C/D each decreased against the older combined candidate. Three other cases were exact no-ops; equal-case mean loss −0.001547% versus parent. Not an acceptance of arbitrary hurdle removal; the absolute improvement is tiny.

The specific Phoenix false-vacancy event stays protected across the new full-trajectory variants: actual occupied temperature at decision 2328/2329 remains at or above 294.21 K. The prior matched rescue only had ~0.0435 K reserve above the true 294 K bound at its first step; it should be a rescue control, not a place to try large service reductions.

The positive-gain diagnostic is now the numerical best on this four-case panel (−0.34271% loss vs V73, greater E/C than V72, and 0/4 strict qualification vs either earlier V72/V73). It is not a generalizable or promoted controller. No candidate promoted and no hosted submission. More local partial-target tuning is unlikely to achieve 10%; consider a stronger validated thermal model and jointly scheduled recovery/plant service, including expensive inactive periods and the first opening, before revisiting full-day plans.

## Reproduce

Rebuild the exact combined R3 parent using the marginal_service round3 source and joint_ablation/build_combined.py, with the original physical vacancy guard. Use its pinned SHA.

```sh
python build_partial.py --parent JOINT_R3.ipynb --mode one_step --out one_step/partial.ipynb
python build_partial.py --parent JOINT_R3.ipynb --mode two_step --out two_step/partial.ipynb
python build_allocation.py --parent JOINT_R3.ipynb --out allocation/partial.ipynb
python build_hurdle.py --parent allocation/partial.ipynb --out hurdle/partial.ipynb
python audit_allocation.py --parent allocation/partial.ipynb --out audit/audit.ipynb
python test_partial.py
python test_allocation.py
```

Ten target checks and five allocation checks pass, including the native vacancy mask threshold boundary, clamped demands, missing support, temperature uncertainty and modeled equivalence after air command quantization. Reuse the exact joint_ablation benchmark.py, compare.py, V73 benchmark support modules, protocols, and known FIT index. Run each mode/case using benchmark.py --notebook --pin --repo --fit-index --v71 --v72 --arm v74 --case --out. Run summarize_partial.py --joint JOINT_R3_RECEIPTS --v73 EXACT_V73_RECEIPTS --v72 EXACT_V72_RECEIPTS --out aggregate.json. Unit test mocked numerical fixtures do not substitute for actual physical replay. Only source, build pins, and aggregate results are shared; no raw occupancy labels/trajectories.

## Frozen expansion (five other previously exposed FIT cases)

The exact positive-only allocation candidate and exact combined R3 comparator were run on the five remaining known development cases (10 × 2,592 actual decisions). No retuning, no hidden/final access. All five produced **zero** feasible modeled alternatives, and every emitted action, observation, reward and equipment meter matched the parent exactly. See `expansion-aggregate.json` and `expansion_protocol.json`; `benchmark_expansion.py` reproduces the same benchmark with its five-case allowlist. Use the same CLI as benchmark.py, then summarize_expansion.py --root EXPANSION_RECEIPTS --out expansion-aggregate.json (joint/ and hurdle/ subdirectories).

Across nine known FIT cases the incremental positive-only allocation gain is just **0.000929% loss** (0.00850156217 → 0.00850148316), energy −0.000907%, carbon −0.001279%, discomfort −0.000065%; one strict improvement, eight exact no-ops, no strict tail failures relative to the prior combined candidate. This supports a tiny real opportunity in one heating case, not broad generalization or a meaningful score improvement. The fixed gain hurdle suppressed a valid optimization there; its blanket removal is not a generally qualified policy. Better candidate generation and action-conditioned prediction, rather than a different numeric hurdle alone, are needed. Total new actual simulator decisions: 69,984.
