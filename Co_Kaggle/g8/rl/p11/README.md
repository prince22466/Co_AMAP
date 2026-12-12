# P11 tank temperature feedback

P11 lowered mean loss by **24.37%** on the 42-case local benchmark,
below the 20% target ceiling of 0.00525236.

| Panel | Cases | P10 | P11 | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Shipped | 30 | 0.00723111 | 0.00549278 | 24.04% |
| Transfer | 12 | 0.00490129 | 0.00364718 | 25.59% |
| **Combined** | **42** | **0.00656545** | **0.00496546** | **24.37%** |

The [full results](results/full.json) show 20 improvements, 13 ties and
nine regressions. Weighted discomfort rose 4.86%. Most savings came from
the simulator's carbon term. The [standalone notebook](results/p11.ipynb)
includes the same control logic.

See the [investigation log](INVESTIGATION.md) for the loss breakdown, rejected experiments and valve tests.

P11 keeps [P10](../p10/README.md)'s online zone predictor, schedule and air
commands. It changes water temperature and flow with a deterministic rule.
There is no new training step or occupancy seed replay.

* When the pump is requested and the measured tank temperature is 347–350 K,
  request the minimum 310 K boiler setpoint for that interval. Otherwise
  keep P10's setpoint, which is 350 K when heating.
* For measured temperatures of 340–350 K, scale the requested valve flows
  by the ratio of the assumed to measured water-to-air temperature difference.
  This lets a partially loaded coil deliver approximately the requested heat
  as the tank cools. On a draw step, size discharge-limited heating coils
  for a 35 K water temperature drop. The simulator caps discharge at 308.15 K.
  P10 scales the shared pump after these changes.
* Missing or out-of-range tank readings leave P10 in control. A single
  measurement drives each decision. No simulator state or rewards are read.

## Simulator limitation

The [boiler](../../competition_material/Data/smart_buildings/smart_control/simulator/boiler.py)
rate-limits actual water temperature. The [VAV](../../competition_material/Data/smart_buildings/smart_control/simulator/vav.py)
uses that temperature for coil heat, while the boiler's gas accounting uses
the requested setpoint relative to return temperature plus tank and
dissipation terms. Lowering the setpoint can reduce billed gas while a hot
coil continues delivering heat. Extra flow at the discharge cap can also
raise the return temperature and reduce the billed difference.

This makes P11 sensitive to how this simulator accounts for stored heat.
The loss improvement may disappear if gas is charged against measured supply
temperature or if the tank model changes. Rapid setpoint cycling and higher
flow are simulator experiments. The score cannot establish real fuel savings
or justify deployment on equipment.

## Reproduction

From the repository root with Python 3.12 and the P10 simulator environment,
use a new output directory. Add `--resume` after an interruption with
unchanged inputs. The evaluator compares fresh P11 trajectories to the
[archived P10 rows](../p10/results/full.json) under `rl`, using seeds 42–83
and equal weights. It checks all 42 scenarios for matching identifiers,
sources, seeds, 8,641 scored steps including termination, and reconciled loss
components. Exit status 2 indicates a reduction below 20%. The standalone
export requires a new output filename.

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p11.test_p11 Co_Kaggle.g8.rl.p10.test_p10 Co_Kaggle.g8.rl.p9.test_p9 Co_Kaggle.g8.rl.p8.test_p8
python -m Co_Kaggle.g8.rl.p11.evaluate --out p11_full --workers 4
python -m Co_Kaggle.g8.rl.p11.export p11.ipynb
```
