# P22 (`p20_v6`): Max-Comfort Slab-Damped Tail-Safe Controller

Maximum-comfort operating point on the verified `P19 → P20/P21/P22` Pareto frontier: cuts
4-scenario mean comfort loss by **-75.0%** vs. `P19` (`4×` lower discomfort, slashing `> 1 K`
steps from `19 → 1` across 3,456 steps, with `0` steps `> 2 K` or `> 5 K`). Virtually ties `P19`
on `phoenix_5` (`+0.04%` total loss, `-47.0%` comfort) and beats `P19` on `fairbanks_8` (`-2.26%`
total loss, `-87.0%` comfort), at `+2.71%` 4-case mean total loss from deeper Arctic morning slab
pre-warming.

## Key Additions Over P21 (`p20_v5`)

1. **Morning Slab-Rebound Momentum Damping (`SlabDampedZoneResponse`)**: Clamps carried momentum
   (`±0.55 K`) during `pre_steps >= 6` and `day_steps < 5` so rapid morning warm-up/cool-down never
   tricks the predictor into cutting HVAC right at `06:00`.
2. **Morning Arrival Cushion (`05:50–06:25`) & `pre=11` Landing (`frac = 0.80`)**: Adds a
   severity-scaled inward comfort cushion (`+0.40–0.45 K` decaying over `day_steps <= 5`) and
   disables `coast_off`/`edge_trim` during the first 25 minutes to absorb slab lag and `06:00`
   internal heat-gain onset strictly inside the band.
3. **Clean `current`-Only Emergency Trigger**: Removes the `idle[active] > real_high + 1.8`
   trigger that had bypassed MPC on hot Phoenix afternoons, cutting Phoenix total loss back to
   `+0.04%` of `P19`.

## Verified Paired Simulator Summary (864 steps, stock boiler)

| Scenario | `p19` Comfort | `p22` Comfort | Comfort Δ | `p19` Loss | `p22` Loss | Total Δ | `> 1 K` Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| `building_train_8/fairbanks_8` | `0.000859` | **`0.000111`** | **`-87.0%`** | `0.011915` | **`0.011646`** | **`-2.26%`** | **`17 → 1`** |
| `building_train_1/fairbanks_1` | `0.000179` | **`0.000064`** | **`-64.1%`** | `0.017344` | `0.018601` | `+7.25%` | **`1 → 0`** |
| `building_train_1/phoenix_5` | `0.000212` | **`0.000112`** | **`-47.0%`** | `0.010625` | **`0.010629`** | **`+0.04%`** | **`0 → 0`** |
| `building_train_7/fairbanks_7` | `0.000050` | **`0.000038`** | **`-24.7%`** | `0.004838` | `0.005056` | `+4.50%` | **`1 → 0`** |
| **4-Scenario Mean** | **`0.000325`** | **`0.000081`** | **`-75.0%`** | **`0.011180`** | `0.011483` | `+2.71%` | **`19 → 1`** |

## Verify & Export

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p22.test_p22
python -m Co_Kaggle.g8.rl.p22.export "Co_Kaggle/g8/submissions/submission-nb - Version 52.ipynb"
```
