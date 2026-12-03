# P7 weather-dependent airflow policy

P7 uses the released P6 checkpoint in mild weather. Below 275 K a trained zone controller sets airflow and reheat from measured temperature errors. At or above 290 K the controller adjusts cooling airflow for air handlers with no heating demand. Unknown outdoor temperature falls back to P6. The exported V37 notebook embeds all inference code and parameters.

## Training

The objective is the organizer simulator's mean loss (weighted comfort, energy and carbon). Two finite-difference policy updates optimized the cooling gain, heating gain and comfort margin. Each update compared positive and negative perturbations on the same five scenarios and seeds. Each candidate controlled its own fresh trajectory. The lower-loss direction for each coefficient determined the next policy.

The released run used 110 simulator episodes and 69,120 transitions across buildings 1, 2, 4 and 7.

| Stage | Candidates × scenarios | Steps per episode | Decision |
|---|---:|---:|---|
| Two policy updates | 2 × 6 × 5 | 432 | Estimate slopes from paired returns |
| Select zone policy | 3 × 5 | 864 | Compare both updates with the initializer |
| Select heating controls | 5 × 3 | 864 | Select heating airflow cap and night setback |
| Select weather dispatch | 4 × 5 | 864 | Select cold/warm thresholds and warm cooling gain |

The three training reports in [results](results/) contain the candidate settings and individual returns. The checkpoint embeds the expected P6 parameters so that loading an incompatible parent fails.

## Local evaluation

Each scenario has equal weight. Loss reduction is one minus mean P7 loss divided by mean P6 loss. The policies use the same episode and seed within each pair.

| Scenarios | Horizon | P6 mean loss | P7 mean loss | Reduction | Lower loss |
|---|---:|---:|---:|---:|---:|
| Building 5, validation | 864 | 0.00830926 | 0.00602255 | 27.52% | 3/5 |
| Building 8, test | 864 | 0.02467384 | 0.01502118 | 39.12% | 4/5 |
| Building 8, test | Full (8,641) | 0.02976511 | 0.01887031 | 36.60% | 5/5 |
| Unused scenarios on training buildings | 864 | 0.02014966 | 0.01492306 | 25.94% | 8/10 |

The full comparison pairs fresh P7 rollouts through simulator termination with the [released full-episode P6 rows](../p6/run1/test_full.json) at seeds 42–46. Individual loss reductions ranged from 8.78% in Atlanta to 45.35% in Fairbanks. The evaluation command below replays both policies.

Buildings 5 and 8 were excluded from fitting. Their short replays were examined during development. Three-day results varied by climate. Building 5 loss rose 22.5% in Fairbanks and 19.5% in Phoenix. Building 8 loss rose 0.3% in Atlanta. The ten additional scenarios were excluded from P7 fitting and evaluated after freezing the policy. They share buildings and climate families with training. The official hidden-building score requires a Kaggle run.

## Reproduce

From the repository root with Python 3.12 and the organizer simulator data present, run the following. Choose a new output directory for each training run.

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m Co_Kaggle.g8.rl.p7.train --out p7_run
python -m Co_Kaggle.g8.rl.p7.evaluate validation --out p7_run
python -m Co_Kaggle.g8.rl.p7.evaluate test --out p7_run
python -m Co_Kaggle.g8.rl.p7.evaluate test --full --out p7_run
python -m Co_Kaggle.g8.rl.p7.evaluate unused_train --out p7_run
python -m Co_Kaggle.g8.rl.p7.export p7_run/best.json p7.ipynb
python -m Co_Kaggle.g8.rl.p7.check_export p7_run/best.json p7.ipynb
python -m unittest Co_Kaggle.g8.rl.p7.test_p7
```
