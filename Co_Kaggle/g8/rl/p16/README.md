# P16: Joint Economic AHU Dispatch, Free Economizer Flush & Honest Standby

Audited and upgraded joint economic AHU controller over the pinned P10/V40 baseline.

## Key Fixes & Mechanisms

1. **Joint Physical `(SAT, recirc, peak_cap)` Economic Optimization**:
   - Evaluates fan power (`200 / (rho * cp * 0.9) * (2 - recirc) * peak^2 * sum(air)`), chiller
     power (`COP = 3.5`), reheat gas (`GAS_WEIGHT = 0.465`), and `±0.30 K` return-air uncertainty
     comfort risk in true simulator units.
   - Resolves mixed-load heating/cooling conflicts and replaces P10's wasteful `285 K` cooling
     under cool ambient with **100% free economizer cooling** (`SAT = 305 K`, chiller OFF).
   - Trims unnecessary fan static pressure spikes back to `peak = 1.0` (`200 Pa`).
2. **Removed Unconditional Cooling `storage_credit` -> Added Physics-Gated Thermal-Mass Flush**:
   - The earlier draft's unconditional cooling `storage_credit` forced overcooling in Singapore
     and mild Phoenix (increasing exterior wall heat gain by up to 25%).
   - Replaced with **morning free-economizer flush** (`04:30–06:00` when ambient is $\ge 2\text{ K}$
     cooler than rooms, `SAT = 305 K, recirc = 0.0, peak = 1.0`, effective COP ~25–30) and a
     **wall-loss-checked pre-noon TOU shift** (`11:15–11:55` only in hot ambient $\ge 306\text{ K}$).
3. **Adaptive Multi-Step Morning Recovery & 1/2/3-Occupant Vacancy**:
   - Starts early at `peak = 1.0` on freezing Fairbanks mornings to eliminate `0.0023` comfort
     spikes, waits until the last 1–2 steps on mild mornings, shuts off at `18:55` (`end_steps == 12`),
     and infers `room_cap` (`1/2/3`) online.
4. **Online Instantaneous-vs.-Lagged Boiler Detection & Honest 350 K Standby**:
   - Always commands `350 K` whenever `water_run == 1`; sleeps at `310 K` on idle steps if an
     instantaneous boiler is detected, and holds tank enthalpy overnight in winter without diurnal
     `69.7 kWh` re-boil thrashing on lagged boilers.

## Verify & Evaluate

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p16.test_p16
python -m Co_Kaggle.g8.rl.p16.evaluate --out rl/p16/results/pilot --steps 864 --workers 4
python -m Co_Kaggle.g8.rl.p16.evaluate --out rl/p16/results/full --all-cases --steps 8641 --workers 4
```
