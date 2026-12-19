# P18: Vectorized Multi-Mode Receding-Horizon MPC + TOU/Carbon Shifting

Audited, bug-fixed, and upgraded receding-horizon MPC controller over the pinned P10/V40 baseline.

## Key Fixes & Mechanisms

1. **Bug Fixes Over Initial Draft**:
   - **Vacant-room masking**: Fixed `fallback_extreme`, `pulse_heat`, and `pulse_cool` so vacant
     rooms drifting >2 K outside the occupied band neither disable MPC nor get needlessly heated/cooled.
   - **Singapore pre-cool guard**: Gated pre-noon TOU pre-cooling on `outside >= 305.5 K` so mild
     climates never overcool into higher exterior wall heat gain.
2. **10-Step Vectorized Two-Corner MPC (`H=10`, `<2 ms/step`)**:
   - Evaluates P10 baseline, AHU-OFF coast, edge-of-band trim, zero-chiller free economizer
     (`SAT = 305 K, recirc < 0.70`), warmer/mixed-load SATs, and peak=1.0 batch heating
     (`0.55 / 1.15 / 1.85 K`) & cooling (`0.45 / 0.90 K`) pulses under `±0.25 K` return-air and
     `±0.02 K` drift uncertainty corners.
   - Scores trajectories with the exact simulator TOU electricity price (`16 / 18 / 20 ¢/kWh`),
     24-hour grid carbon schedule, natural gas cost/carbon, and live occupancy-normalized comfort weight.
3. **1/2/3-Occupant Vacancy, EOD `18:55` Shutoff & Online Honest Boiler Standby**:
   - Infers `room_cap` (`1/2/3`) online, shuts off at `18:55`, detects instantaneous vs. lagged
     boilers from tank step responses, and always commands `350 K` whenever `water_run == 1`.

## Verify & Evaluate

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p18.test_p18
python -m Co_Kaggle.g8.rl.p18.evaluate --out rl/p18/results/pilot --steps 864 --workers 4
python -m Co_Kaggle.g8.rl.p18.evaluate --out rl/p18/results/full --all-cases --steps 8641 --workers 4
```
