# First-morning deadline audit

Two original **development** cases, stock P23, 432 simulator steps each, the same occupancy/convection seeds (184271/184272). This is an offline audit of recorded heat delivery and comfort, not a controller, transfer test or score improvement.

The simulator enters `soon` at 05:00 and returns its first 06:00 comfort score after the 05:55 action, one action before the controller itself observes `now`. VAV temperatures have a separate one-action delay. The audit ranks at 04:40 using only the preceding VAV sample and participant-facing `zone_map` room areas. Occupancy and post-solve temperatures are evaluator data only. Static `morning_start_hour`, weekday and `soon` are not a future occupancy forecast; before `soon`, an early trigger must also verify calendar/clock alignment on buildings with a nonempty holiday schedule or an unknown timezone relationship.

| Development case | 06:00 min | Below 292 K | Geometry-rank top four below 292 K | Top four below 294 K |
|---|---:|---:|---:|---:|
| Fairbanks 2 / B2 | 287.372 K | 4 | 4 | 4 |
| Fairbanks 7 / B7 | 293.205 K | 0 | 0 | 2 |

B2's worst four rooms were VAV 84/26/49/57 (AHU 9/4/6/7). They account for 97.60% of B2's occupied weighted discomfort over this trace. The simple `room cells × (294 K − lagged VAV temperature)⁺` ranks them first, but always acting on the top four fails in B7. In B2, VAV 84 and 26 gained 2.16/2.20 K at their peak, but only 0.290/0.293 K per five minutes across the last four preheat solves. Under a constant repeat of that terminal rate they would still need 115/110 extra minutes; at the peak rate the conditional counts are 20/15. Neither is a physical bound or action prediction. P23 actually first reached 294 K for those rooms 205/180 minutes after 06:00.

B2's AHUs 9, 4 and 6 were already on for all 12 steps preceding 05:00, unlike AHU 7. Their corresponding three cold rooms explain 95.75% of observed discomfort. That creates a reason to test piggybacking on running units rather than starting an extra AHU. It does not create free heat: their discharge was already at/near its 308.15 K limit at low flow, and neighboring dampers had effectively no spare flow above their floors (<0.00027 m³/s). Opening a selected damper at the same fan pressure could add airflow, but needs extra heat and verification against shared plant limits and rebound.

## Reproduction

Run from the repository root in the existing simulator environment. Set `AUDIT` to this directory and use a fresh writable output directory. Both traces can be regenerated; the published receipt includes source config and trace digests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
DATA=Co_Kaggle/g8/competition_material/Data/smart_buildings/training_scenarios
for i in 2 7; do
  python "$AUDIT/../recovery/capture_forecast_trace.py" --case "building_train_$i/fairbanks_$i" \
    --steps 432 --seed 184271 --out "$OUT/b$i.npz"
done
python "$AUDIT/deadline_audit.py" \
  --case "$OUT/b2.npz" "$DATA/building_train_2/fairbanks_2/zone_map.npy" \
  --case "$OUT/b7.npz" "$DATA/building_train_7/fairbanks_7/zone_map.npy" \
  --out "$OUT/recovery_deadline_development_432.json"
```

The analyzer verifies that reconstructed zone-map areas match all traced VAVs, and that weighted comfort matches the stock score. Reported net delivery uses actual coil heat and resolved airflow at post-solve zone temperature. Air-only stored energy and rate extrapolations are not boiler metering or incremental savings. All thresholds and case comparisons above are descriptive for these development traces.
