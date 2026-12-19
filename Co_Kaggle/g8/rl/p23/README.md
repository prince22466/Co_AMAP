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

## Comfort follow-up against the previous P23

The reference is commit `dc3ea75986fe8507fff449c560b26afb7d1b5445`. On the original
eight-case replay, 97.0% of mean discomfort occurred from 05:55 through 06:55
using the controller clock. Each case contributes its mean over the entire run.

The simulator changes internal heat gains when the comfort schedule switches.
The VAV temperature observation is sampled before the thermal solve. The first
observation that includes the new heat load reaches the controller two calls
after the switch. Previously, P23 skipped updating its gain and forecast-error
estimates one call too early. The adaptive controller now skips those updates
on the affected reading. It still issues control actions every step. A reset
clears both transition flags. The P21 ablation keeps its original timing.

I screened changes to the recovery ramp, heating pulses, airflow allocation,
forecast bias and safety margins. Moving the entire ramp forward by one step
raised comfort loss on three of four screened cold cases. A shorter ramp improved
Phoenix 5 but worsened both Fairbanks 8 and transfer Fairbanks 6. The timing
change alone passed both panels and was repeated with a second seed pair.

| Occupancy seed | Panel | Discomfort | Energy cost | Carbon | Total loss |
|---|---|---:|---:|---:|---:|
| 184271 | Development | −10.14% | −0.82% | −1.29% | −1.21% |
| 184271 | Transfer | −34.90% | −0.47% | −0.35% | −1.14% |
| 184271 | All eight | −18.34% | −0.75% | −1.09% | −1.19% |
| 684271 | Development | −76.31% | −0.46% | −0.75% | −7.58% |
| 684271 | Transfer | −6.62% | −0.56% | −1.49% | −1.47% |
| 684271 | All eight | −66.51% | −0.48% | −0.91% | −6.36% |

Changes compare equally weighted case means of the simulator's weighted loss
components. Energy cost and carbon are normalized score contributions. The
runs do not measure raw kWh. Each seed uses four 864-step development cases
and four 432-step transfer cases. Convection uses the occupancy seed plus one.
These are the same scenarios used for development, with a second draw of
occupancy and convection. Large afternoon penalties in the earlier controller
on Fairbanks 7 and 8 account for much of the second seed's gain.

Discomfort rose on Fairbanks 7 and Phoenix 2 at seed 184271 and Fairbanks 6 at
seed 684271. Energy cost and carbon rose on Fairbanks 7 at both seeds and
Phoenix 2 at seed 684271. See [first replay](comfort_184271.json) and
[second replay](comfort_684271.json) for all paired values.

Run from the repository root in the simulator environment. Each command reruns
both policies and fails if either panel does not reduce discomfort or if either
energy cost or carbon increases on that panel.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
git show dc3ea75986fe8507fff449c560b26afb7d1b5445:Co_Kaggle/g8/rl/p23/model.py > /tmp/p23_before.py
python -m Co_Kaggle.g8.rl.p23.comfort_benchmark --baseline /tmp/p23_before.py --out /tmp/comfort1
python -m Co_Kaggle.g8.rl.p23.comfort_benchmark --baseline /tmp/p23_before.py --out /tmp/comfort2 --simulator-seed 684271
```

## Original P23 development evidence before the timing change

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

## Original P23 versus P20 before the timing change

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
