# P23 adaptive building control

Call `load_policy()` once per episode. The policy uses the existing gateway metadata and observations.
It needs no building ID, reference building database, offline fit, or calibration actions.
Changing the baseline object resets the learned state.

## How adaptation works

Each zone forecasts the next temperature four ways, with the autoregressive model alone,
with thermal mass, with outdoor heat exchange, and with both effects. The next observation
scores those forecasts before the controller makes new ones. Relative absolute errors are
clipped at 0.05 K and discounted by 0.90 per update. A softmax over negative accumulated
errors gives more weight to the better local models. This matches behavior within a building
even when two rooms have different exposures. A synthetic cold-drift test separates two
contrasting zones after five readings. Real convergence depends on excitation and sensor noise.

The occupied margin contracts from a maximum of 0.10 K as forecast errors fall. The
headcount check still limits inferred vacancies. For those rooms the default controller
uses P20's 3.5 K allowance and 4.2 K emergency threshold. False vacancy inference remains
a risk. Disabling both `adaptive_materials` and `adaptive_hvac` restores the P21 ablation.

The air handler search includes outdoor-air mixing sized for the hardest room to cool and
a cooling pulse sized by each room's predicted warming. The same predictive objective
compares these options with the existing candidates. Optional equipment limits constrain
running units. Missing or invalid values use defaults. Tank slew and airflow estimates
use available sensor feedback. The learned flow ceiling remains a candidate filter and
does not guarantee a hard cap if all candidates fail.

## Evaluation

Use the repository's simulator environment and run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest discover -s Co_Kaggle/g8/rl/p23 -t .
python -m Co_Kaggle.g8.rl.p23.benchmark --out /tmp/p23-panel --require-win
python -m Co_Kaggle.g8.rl.p23.benchmark --out /tmp/p23-transfer --steps 432 \
  --case building_0500/fairbanks_3 --case building_0500/phoenix_2 \
  --case building_0501/fairbanks_6 --case building_0501/phoenix_7 --require-win
python -m Co_Kaggle.g8.rl.p23.export "Co_Kaggle/g8/submissions/submission-nb - Version 53.ipynb"
```

Use a fresh output directory for each run. The exporter requires a new notebook path.
Use `--transfer` for all 12 generated cases or `--all-cases` for all 42 scenarios.
The gate requires a lower mean loss on each included source. The report retains individual
results and weighted comfort, energy and carbon components. Seeds come from the P10
manifest plus explicit occupancy and convection seeds 184271 and 184272. Compare
within a run because historical README scores can use different random streams.

## Development evidence

| Four published cases, 864 steps each | Mean loss |
|---|---:|
| P20 rerun | 0.01123642 |
| Thermal matching, HVAC limits and new cooling candidates | 0.01134961 |
| Plus uncertainty-based occupied margins | 0.01125277 |
| Same margins with thermal corrections scaled to 15% (rejected) | 0.01130666 |
| Full corrections, adaptive margins and wider vacancy allowance | 0.01115711 |

The first variant saved 0.000158 in comfort loss but added 0.000271 in energy and
carbon loss. This motivated the margin and vacancy experiments. These four cases
were used for selection. The generated buildings were reserved for a separate check.
All 12 generated cases started on Sunday and tied in the initial 144-step pilot.
The longer transfer check covers Sunday through Monday afternoon in two climates.

## Paired simulator results

| Scenario | Steps | P20 | P23 | Change |
|---|---:|---:|---:|---:|
| building_train_1/fairbanks_1 | 864 | 0.01755511 | 0.01797485 | +2.39% |
| building_train_1/phoenix_5 | 864 | 0.01062496 | 0.01060687 | -0.17% |
| building_train_7/fairbanks_7 | 864 | 0.00487147 | 0.00475467 | -2.40% |
| building_train_8/fairbanks_8 | 864 | 0.01189413 | 0.01129205 | -5.06% |
| **Development mean** | 864 | **0.01123642** | **0.01115711** | **-0.71%** |
| building_0500/fairbanks_3 | 432 | 0.00901236 | 0.00832386 | -7.64% |
| building_0500/phoenix_2 | 432 | 0.00188421 | 0.00193028 | +2.44% |
| building_0501/fairbanks_6 | 432 | 0.00148509 | 0.00145873 | -1.77% |
| building_0501/phoenix_7 | 432 | 0.00004181 | 0.00004191 | +0.26% |
| **Transfer mean** | 432 | **0.00310587** | **0.00293869** | **-5.38%** |

Negative changes favor P23. The transfer gain came from Fairbanks. Both Phoenix transfer cases regressed. These are short local runs with one seed pair per case. Full episodes and hidden buildings remain unverified. See [paired.json](paired.json) for the component losses.
