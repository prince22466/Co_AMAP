# P15: Synchronized AHU Batch-Heating & Cost-Aware AHU-OFF Duty Cycling

Honest, zero-training controller over the pinned P10/V40 baseline targeting P13's dominant
energy and carbon bottleneck: continuous trickle-heating under the 30% minimum outdoor-air
and 10% minimum damper floors.

## Key Mechanisms

1. **Analytical $d_{\min}$ Waste vs. $\Delta T_{\text{disch}}$ Batch Heating**:
   - Measures the live idle-zone outdoor-air cooling penalty whenever an AHU turns ON in heating mode.
   - Synchronizes active cooling-drift zones on that AHU to charge deeper into `[294, 297] K` at
     maximum discharge efficiency ($308.15\text{ K}$) without raising fan pressure (`peak <= peak_cap`),
     absorbing `1.00 kW/kW` marginal efficiency on $d_{\min}$ streams, then shuts the AHU OFF (`run = 0`)
     for consecutive coast steps.
   - Automatically disables batch depth when all zones are already above $d_{\min}$ saturation or
     during the final 40 minutes before `19:00`.
2. **Occupancy-Weighted Cost-Aware AHU-OFF Gate**:
   - Skips starting an AHU when all active zones are safely inside real comfort bounds (with
     online $\sigma$-scaled margin) or when the marginal comfort cost (`0.12 / N_occ * dev`) is
     strictly less than 45% of the fixed AHU-ON fan + outside-air penalty (capped at `0.045 K`).
3. **Online Instantaneous-vs.-Lagged Boiler Detection & Honest Standby**:
   - Always commands `350 K` (`1.0`) whenever `water_run == 1` (survives `stock`, `measured-meter`,
     and `instantaneous` plant modes).
   - Detects instantaneous boilers from `hws_supply_water_temperature_sensor` step responses to sleep
     at `310 K` on every idle step; on lagged boilers, holds tank enthalpy overnight in winter and
     sleeps at `310 K` in mild/cooling climates (eliminating P10's `69.7 kWh/day` diurnal re-boil).
4. **1/2/3-Occupant Vacancy, Binomial Empty-Day Cutoff, Free Economizer & EOD Shutoff**:
   - Infers `room_cap` (`1`, `2`, or `3`) online to fix P10's blindness on 1-occupant buildings,
     adds exact `18:55` (`end_steps == 12`) shutoff, and uses zero-chiller free economizer cooling
     when ambient air is cooler than return air.

## Verify & Evaluate

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p15.test_p15
python -m Co_Kaggle.g8.rl.p15.evaluate --out rl/p15/results/pilot --steps 864 --workers 4
python -m Co_Kaggle.g8.rl.p15.evaluate --out rl/p15/results/full --all-cases --steps 8641 --workers 4
```
