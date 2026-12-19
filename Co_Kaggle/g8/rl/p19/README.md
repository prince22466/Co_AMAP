# P19: Unified Full-Physics Optimal Controller (Flagship Candidate)

Zero-training, 100%-honest synthesis of every mathematically validated control lever across
`p15`–`p18`, designed to maximize paired loss reduction over `p13` (V43 / V40 baseline) across
all climates, building geometries, occupancy counts, and all three boiler metering modes
(`stock`, `measured-meter`, `instantaneous`).

## Architecture

1. **Per-Zone Online System ID (`UnifiedZoneResponse`)**:
   - Learns both zone gain (`K/kW`) and thermal momentum (`memory` in `[0.30, 0.78]`) online while
     skipping schedule-flip steps (`2 <-> 10 W/m^2`), plus per-zone 1-step error `sigma`.
2. **Per-AHU Glide-Path Recovery & Morning Free-Economizer Flush**:
   - Uses learned `gain` + `memory` to start early at `peak = 1.0` on freezing Fairbanks mornings
     (eliminating morning comfort spikes) and defer mild mornings until the last 1–2 steps.
   - Flushes building thermal mass with zero-chiller 100% outside air (`SAT = 305 K, recirc = 0.0,
     peak = 1.0`, effective COP ~25–30) on cool mornings before hot afternoons.
3. **10-Step Vectorized Two-Corner MPC (`UnifiedOptimalActor`)**:
   - Evaluates P10 baseline, AHU-OFF coast, edge-of-band + `peak = 1.0` pressure trim, zero-chiller
     free economizer (`SAT = 305 K, recirc < 0.70`), mixed-load/warmer SATs, drift-synchronized
     batch heating (exploiting `1.00 kW/kW` $d_{\min}$ absorption with active-zone masking and EOD
     taper), and hot-climate TOU/carbon pre-cooling (`outside >= 305.5 K`).
   - Uses per-zone learned `memory` inside the rollout, exact TOU electricity prices (`16/18/20 ¢`),
     hourly grid carbon, and live occupancy-normalized comfort pricing (`0.12 / N_occ`).
4. **Multi-Occupant Vacancy & Honest Online-Adaptive Boiler**:
   - Infers `1/2/3` occupants/zone online (`UnifiedOccupancy`), adapts empty-day cutoff to building
     size, adds exact `18:55` (`end_steps == 12`) free shutoff, detects instantaneous vs. lagged
     boilers online, removes the `0.10` pump floor, and strictly enforces `350 K` whenever
     `water_run == 1`.

## Head-to-Head Benchmark (`p13` vs. `p15`–`p19`)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p15.test_p15 Co_Kaggle.g8.rl.p16.test_p16 \
  Co_Kaggle.g8.rl.p17.test_p17 Co_Kaggle.g8.rl.p18.test_p18 Co_Kaggle.g8.rl.p19.test_p19

# 6-climate paired pilot across all 3 boiler modes (stock, measured-meter, instantaneous):
python -m Co_Kaggle.g8.rl.p19.evaluate --out rl/p19/results/pilot_all --steps 864 --workers 4

# Full 42-case promotion gate for the winning candidate(s):
python -m Co_Kaggle.g8.rl.p19.evaluate --out rl/p19/results/full_p19 --all-cases \
  --model p13 --model p19 --steps 8641 --workers 4
```
