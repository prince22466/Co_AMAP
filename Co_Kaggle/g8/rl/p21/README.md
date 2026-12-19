# P21 (`p20_v5`): Balanced Sweet-Spot Tail-Safe Controller

Best comfort-per-watt operating point on the verified `P19 → P20/P21/P22` Pareto frontier: cuts
4-scenario mean comfort loss by **-61.1%** vs. `P19` (slashing `> 1 K` steps from `19 → 3` with
`0` steps `> 2 K` or `> 5 K`) for only `+0.88%` total loss (`-5.12%` better total loss on
`fairbanks_8`).

## Key Additions Over P20 (`p20_guard`)

1. **Tighter `BalancedSafeOccupancy`**: Pulse tolerance tightened to `0.016` (`0.014` for 1-person
   rooms) with `±1.8 K` vacancy widening (`±2.5 K` emergency guard, `±2.0 K` MPC soft fence) to
   prevent late-afternoon false-positive vacancy drifts.
2. **Coil-Aware Earlier Deep-Night Recovery**: Accounts for actual VAV reheat coil saturation in
   morning recovery rate estimation and adds `extra_buf = 2` when `steps_needed >= 4`.
3. **Slightly Tighter Morning Standby & Overnight Floor**: `min_cut = 4`, 90-minute `±4.2 K`
   empty-morning standby, and `14–18 K` overnight physical recovery clamp.

## Verified Paired Simulator Summary (864 steps, stock boiler)

| Scenario | `p19` Comfort | `p21` Comfort | Comfort Δ | `p19` Loss | `p21` Loss | Total Δ | `> 1 K` Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| `building_train_8/fairbanks_8` | `0.000859` | **`0.000181`** | **`-78.9%`** | `0.011915` | **`0.011305`** | **`-5.12%`** | `17 → 2` |
| `building_train_1/phoenix_5` | `0.000212` | **`0.000149`** | **`-29.7%`** | `0.010625` | `0.010763` | `+1.29%` | `0 → 0` |
| `building_train_1/fairbanks_1` | `0.000179` | **`0.000136`** | **`-23.9%`** | `0.017344` | `0.018168` | `+4.75%` | **`1 → 0`** |
| `building_train_7/fairbanks_7` | `0.000050` | **`0.000039`** | **`-21.3%`** | `0.004838` | `0.004880` | `+0.87%` | `1 → 1` |
| **4-Scenario Mean** | **`0.000325`** | **`0.000126`** | **`-61.1%`** | **`0.011180`** | **`0.011279`** | **`+0.88%`** | **`19 → 3`** |

## Verify & Export

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p21.test_p21
python -m Co_Kaggle.g8.rl.p21.export "Co_Kaggle/g8/submissions/submission-nb - Version 51.ipynb"
```
