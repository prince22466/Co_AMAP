# P17: Adaptive Thermal Identification, Glide-Path Recovery & Multi-Occupant Vacancy

Audited, completed, and upgraded adaptive dynamics controller over the pinned P10/V40 baseline.

## Key Mechanisms & Fixes

1. **Per-Zone Two-Parameter Identification (`AdaptiveZoneResponse`)**:
   - Learns both zone gain (`K/kW`) and thermal momentum (`memory` in `[0.30, 0.78]`) online while
     skipping adaptation on schedule flips, plus exponential 1-step error (`sigma`) for
     uncertainty-scaled comfort margins and coasting guards.
2. **Per-AHU Physics Glide-Path Morning Recovery & EOD Coast**:
   - Uses each zone's learned `gain` and `memory` to compute exact recovery steps needed; starts
     early on freezing Fairbanks mornings (`peak = 1.0`) to eliminate morning comfort spikes and
     defers mild mornings until the last 1–2 steps.
   - Adds exact `18:55` (`end_steps == 12`) free shutoff and final-30-minute margin taper.
3. **1/2/3-Occupant Vacancy & Binomial Empty-Day Cutoff (`AdaptiveDepartures`)**:
   - Infers `room_cap` online (fixing P10's zero-detection on 1-occupant buildings), tracks
     morning arrival pulses + afternoon departure pulses, and adapts the empty-day cutoff to
     building size.
4. **Activated Physics-Gated Heating Drift Buffer + Free Economizer + Online Boiler Detection**:
   - Activates `buffer_steps = 3.0` strictly when heating $d_{\min}$ outside-air waste exceeds
     `0.50 kW` (never raising fan pressure, tapered to 0 before `19:00`).
   - Adds zero-chiller free economizer cooling and online instantaneous-vs.-lagged boiler detection
     while strictly preserving `350 K` whenever `water_run == 1`.

## Verify & Evaluate

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p17.test_p17
python -m Co_Kaggle.g8.rl.p17.evaluate --out rl/p17/results/pilot --steps 864 --workers 4
python -m Co_Kaggle.g8.rl.p17.evaluate --out rl/p17/results/full --all-cases --steps 8641 --workers 4
```
