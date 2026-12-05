# Building and weather swap

All 18 full episodes used seed 42. A cold interval starts below 275 K (1.85°C). Occupied intervals have positive average building occupancy in the simulator reward. Each interval lasts five minutes. Each notebook controlled its own trajectory.

| Building | Weather | V35 loss | V36 loss | V37 loss | V35 → V36 gain | V36 → V37 gain |
|---|---|---:|---:|---:|---:|---:|
| 0500 | fairbanks_3 | 0.030226 | 0.033151 | 0.019287 | -9.68% | +41.82% |
| 0500 | fairbanks_8 | 0.051207 | 0.053886 | 0.027886 | -5.23% | +48.25% |
| 0500 | denver_3 | 0.008456 | 0.008986 | 0.008098 | -6.27% | +9.88% |
| 8 | fairbanks_3 | 0.055700 | 0.052420 | 0.033291 | +5.89% | +36.49% |
| 8 | fairbanks_8 | 0.088620 | 0.083695 | 0.045738 | +5.56% | +45.35% |
| 8 | denver_3 | 0.019006 | 0.016825 | 0.016438 | +11.48% | +2.30% |

Positive gains indicate lower loss. These are weighted contributions to the mean per-step loss.

| Building | Weather | Change | Comfort gain | Energy gain | Carbon gain |
|---|---|---|---:|---:|---:|
| 0500 | fairbanks_3 | V35 → V36 | -0.002593 | -0.000107 | -0.000224 |
| 0500 | fairbanks_3 | V36 → V37 | +0.011678 | +0.000443 | +0.001743 |
| 0500 | fairbanks_8 | V35 → V36 | -0.002613 | +0.000004 | -0.000070 |
| 0500 | fairbanks_8 | V36 → V37 | +0.019941 | +0.001545 | +0.004514 |
| 0500 | denver_3 | V35 → V36 | -0.000577 | +0.000043 | +0.000004 |
| 0500 | denver_3 | V36 → V37 | +0.000919 | +0.000115 | -0.000145 |
| 8 | fairbanks_3 | V35 → V36 | +0.001077 | +0.000950 | +0.001253 |
| 8 | fairbanks_3 | V36 → V37 | +0.015086 | +0.001180 | +0.002863 |
| 8 | fairbanks_8 | V35 → V36 | +0.001378 | +0.001408 | +0.002139 |
| 8 | fairbanks_8 | V36 → V37 | +0.028465 | +0.002967 | +0.006524 |
| 8 | denver_3 | V35 → V36 | +0.001051 | +0.000500 | +0.000630 |
| 8 | denver_3 | V36 → V37 | +0.000551 | -0.000006 | -0.000158 |

| Building | Weather | Cold hours | Occupied hours | Occupied cold hours | Longest cold spell, hours |
|---|---|---:|---:|---:|---:|
| 0500 | fairbanks_3 | 478.92 | 273.00 | 152.17 | 159.33 |
| 0500 | fairbanks_8 | 717.67 | 260.00 | 257.58 | 471.92 |
| 0500 | denver_3 | 47.17 | 273.00 | 5.08 | 11.25 |
| 8 | fairbanks_3 | 478.92 | 272.50 | 151.67 | 159.33 |
| 8 | fairbanks_8 | 717.67 | 259.50 | 257.08 | 471.92 |
| 8 | denver_3 | 47.17 | 272.50 | 4.83 | 11.25 |

Reproduce from the repository root with the documented transfer benchmark dependencies.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -m Co_Kaggle.g8.rl.common.transfer.weather_swap --work /tmp/g8-weather-swap --workers 3
```

Across these three weather strips the V35-to-V36 ranking followed the building: V36 lost on building 0500 and won on building 8 in every pair. On building 0500 comfort loss rose on all three strips. For V36-to-V37 both buildings gained much more on the Fairbanks windows than on Denver. On the colder Fairbanks window, comfort contributed roughly three quarters of the gain on each building. This comparison varies complete recorded windows, including their dates; it does not isolate a causal temperature threshold or identify the hidden Kaggle distribution.

All six policy/case overlaps with the historical backtest reproduced their archived losses exactly. Every new row ended after 8,641 transitions, and episode-level comfort, energy and carbon contributions summed to the total loss within 1e-8.

The exposure table uses the outdoor temperature applied at the beginning of each five-minute dynamics step and the occupancy in the reward computed after that step. The two samples are offset by five minutes at occupancy or temperature transitions.
