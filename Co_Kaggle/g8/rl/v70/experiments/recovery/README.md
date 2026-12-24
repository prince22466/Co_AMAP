# V70 development: adaptive pre-opening room recovery

**Experiment; not a new official/Kaggle result.** Test only inside the development partition. No rollout head is changed and no new service is imposed on occupied rooms by rule. V68's actor, safety/emergency control, public gateway, fan/water limits and causal observations are retained. The recovery changes can affect subsequent occupied states, which must be scored.

### Target and reason for testing

In the two-day Fairbanks layout 2 development baseline, 05:00–08:00 accounts for 38.2% of weighted resource loss. The first 05:00–08:00 contributes 6.77% of all loss; after an actual setback night, the second contributes 32.93%. At the second 05:00 V68 briefly switched off all AHUs; the minimum measured room (not necessarily occupied) fell below 275 K. By 06:00, one room remained at 288.3 K versus 294 K occupied lower target. Only 2.74% of total loss comes from discomfort, so a comfort-only change cannot reach 10% at this operating point.

### Learned room model and decision

For room i, use commanded net heat estimates from V68's reconciled actuator estimates, aligned with the two-call sensor lag. Online ridge regression fits observed room response in kelvin per five-minute step to previous temperature change, incremental and sustained heating, outdoor–room and slab–room gaps, intercept and occupied-mode indicator. Regularization shrinks toward the incumbent thermal-gain/memory and envelope estimates; parameters and data are local to the current building/episode. No room, building or climate names, future occupancy, or hidden simulator states enter the policy. Excitation/support, finite-value, zero-public-occupant and schedule conditions fall back to V68. Accumulated matrices decay after three days; this is a design hyperparameter, not a city rule. No online RL claim.

Two hypotheses are isolated, followed by one causal ablation:

1. **Reachability** (`overlay.py`): simulate seven possible first heat duties to the public scheduled opening, with physically capped future heat shared over rooms. Pick the least duty that preserves reachability. Existing setback is not relaxed outside the pre-opening hour. This is a conservative-in-model feasibility trial, not proof the actual plant can reach every room.
2. **Economic feedback shooting** (`econ.py`): simulate paced versus switched warm-up, up to 13 distinct latest-start times, and one additional occupied hour with common causal thermostat feedback. Combine predicted gas and electric cost using the incumbent time-varying weights; compare worst room shortfalls before picking the cheapest surviving trajectory. Translate the chosen first heat *dose* into V68's inverse-dispatch target. It is not evaluating optimizer proposals using real future weather or scoring occupancy.

3. **V68 active window only** (`timing.py`): repeat economic pacing only when V68 already requests a measurable heating duty for the current AHU. Keep the 1–3 hours-ahead setback path unchanged; no early start or new duty is introduced at native idle/cooling/flush decisions. Future actions can differ because thermal trajectories diverge. This follow-up was informed by outcomes of the first two arms on this development case and is not an independent holdout.

All three evaluate source `submission-nb - Version 68.ipynb` through the same simulation entry point. Temperature clipping/physics priors and action limits remain engineered rather than learned; there are no hand-written per-building choices.

### Paired runs

Development: `building_train_2/fairbanks_2`, two normal weekdays, starting 2023-02-13 04:00, 576 five-minute steps, seed 705511. For a strict comparison assert matching source config hash, duration, seed, start, actual per-room occupancy hash and count. Measure weighted loss/E/C/D, unweighted gas and electricity, occupied room violation counts and worst deviations; check action hashes and compare the dawn/first occupied hour separately. This is not a blind, nominal 30-day, field or public leaderboard result.

### Reproduce

Under the pinned local competition environment, set `CO_AMAP_ROOT` to the checked-out repo. The builder is dependency-free. Choose `overlay` (inverse reachability), `econ` (energy-aware shooting), or `timing` (active-window ablation), and match the exact V68 notebook from the baseline receipt. The simulator and meter need the same data and versions as the original V68 environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python build.py "$CO_AMAP_ROOT/Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb" econ "$PWD/econ.ipynb"
python evaluate.py building_train_2/fairbanks_2 68 576 base-fa2 --trace --out-dir "$PWD"
python evaluate.py building_train_2/fairbanks_2 "$PWD/econ.ipynb" 576 econ-fa2 --trace --out-dir "$PWD"
python compare.py base-fa2.json econ-fa2.json
python -m unittest -v test_model test_timing
```

Per-room labels are used by the evaluator **after** the environment action only, never by the deployed policy. Time-window labels in the optional paired comparison assume both runs start at 04:00. Three grouped unit tests across both variants cover missing inputs, cold start, occupied fallback, estimated time horizons and temperature bounds.

### Result: reject all three routes

| Frozen policy | Two-day mean loss | Δ total vs V68 | Δ weighted energy | Δ weighted carbon | Δ weighted discomfort | Occupied cold room-steps | Worst cold K |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unchanged V68 | 0.0185892341 | — | — | — | — | 323 | 4.371 |
| Inverse reachability | 0.0191879273 | +3.22% | +4.84% | +4.48% | −45.03% | 270 | 2.731 |
| Economic warmup shooting | 0.0195034283 | +4.92% | +5.12% | +4.32% | +18.33% | 329 | 4.985 |
| Economic, V68 active preheat window only | 0.0189632264 | +2.01% | +1.80% | +1.58% | +15.30% | 319 | 4.994 |

The timing-only ablation made **no changes in the first 288 steps** and 182 in the second 288 (including later closed-loop divergence); the fresh run still added **107.28 kWh of gas and 4.03 kWh of electricity**. Its cold count fell four steps but weighted discomfort and worst cold both rose.

The inverse controller used another 303.78 kWh of gas and 4.28 kWh of electricity. It reduced occupied cold room-steps and worst cold excursion, but hot steps increased 2→3. The economic controller used another 289.20 kWh of gas and 6.42 kWh of electricity. It made 211 changed command vectors, the first arm 209. Every replay had exactly 18,845 occupied room-steps with an identical per-room occupancy hash; no candidate was sent to blind holdout. Full hashes and raw meter totals are in the JSON files.

**Why not promote a promising morning slice:** The economic model improved the second 06:00–07:00 total loss by **13.83%**: energy and carbon both fell ~15%, and discomfort fell 4.05%. Across two full days it instead raised all three metrics. Both tested policies paid to preheat much earlier, creating an apparent gain if only the expensive hour was observed. The 48-h window ends partway into a third preheat whose occupancy is beyond the window; omitting those final 12 steps still gives total loss **+1.63% and +1.59%** respectively. With reachability, the 05:55 occupied discomfort worsened even though the coldest room overall was warmer; the first occupied rooms are not necessarily the coldest rooms. Private room occupancy was used only as post-action evaluation truth. A better near-opening predictor alone is not evidence that recovery can pay for itself across a whole episode.

This rejects these implementations on one high-priority development screen; it does not prove that learned warm-up timing is universally ineffective. Next plausible improvement would have to price baseline-relative measured whole-plant effects and cold-tail risk jointly including pre- and post-opening operations, with proxies distinguished from actual expenditures. Do not select a policy using an isolated time interval or silently substitute mean all-room temperature for occupied discomfort.

**Model uncertainty:** Command-based V68 heat estimates are not direct room heat measurements. Occupied-mode is a nuisance feature in the regression to avoid fitting internal occupied gains as an empty-building response; the conservative empty-building prediction is continued into the scheduled first occupied hour. The optimizer does not know which rooms will fill first. Its rollout keeps current outside and estimated tank temperature fixed and uses a simplified electricity/gas proxy rather than the measured whole-building reward. These are engineering choices, not guarantees on thermal lag, resources or comfort.

Full recorded raw measurements are in ../../development_evidence.parts/ (the original deterministic gzip/tar, in verified 512 KiB chunks). From this experiment directory run `python ../../evidence.py --unpack` to verify and restore original bytes before re-reading the raw traces. Compact summaries remain visible uncompressed.
