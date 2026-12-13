# How P11 found and tested the heating bottleneck

## 1. Find the largest remaining loss

I started from the 42 P10 rows under `rl` in the [P10 report](../p10/results/full.json).
For each component I summed its weighted loss over all cases, then divided
by the sum of the 42 mean losses. This gives expensive scenarios their
actual contribution to the benchmark.

| Weighted term | P10 mean | Share |
| --- | ---: | ---: |
| Comfort | 0.00019888 | 3.03% |
| Energy cost | 0.00333861 | 50.85% |
| Carbon | 0.00302796 | 46.12% |

The target requires saving 0.00131309 per step on average. Even eliminating
every comfort penalty would cover only about 15% of that gap. At unchanged
comfort, energy and carbon together must drop 20.62%.

Grouping the same sums by weather put Fairbanks first at 35.60% of total
loss, followed by Phoenix at 17.52% and Singapore at 16.36%. Carbon accounts
for 67.51% of the Fairbanks subtotal compared with 18.69% in Singapore.
That suggested checking the heating system. Carbon alone cannot identify
the equipment responsible, so I tested changes to water commands with
the air controller held fixed.

## 2. Rule out the first ideas

I initially tried predicting room vacancy from the public occupancy model,
checking its headcount against the observed total. This depended on the
simulator's default random sequence and the number of people per room.
I also tried concentrating cooling into fewer fan runs to reduce minimum
airflow in satisfied rooms. The table shows exploratory six-day mean losses
from [P10 development data](../p10/results/development.csv) and local trials.
The occupancy prototype evolved from two people per room to checking both
one and two. The fan trial used the latter version.

| Building and weather | Seed | P10 | Vacancy forecast | Forecast plus cooling pulses |
| --- | ---: | ---: | ---: | ---: |
| 1 Fairbanks | 44 | 0.04455045 | 0.04468033 | — |
| 1 Phoenix | 45 | 0.01407179 | 0.01402742 | 0.01497121 |
| 7 Fairbanks | 64 | 0.00573175 | 0.00454659 | — |
| 7 Singapore | 66 | 0.00568464 | 0.00515972 | 0.00571662 |

The forecast helped Building 7, but made little difference on Building 1.
The cooling pulses increased the energy term in both warm cases. I discarded
both prototypes. P11 retains P10's original schedule and fan dispatch.

## 3. Follow a heating request from prediction to score

1. [P10 dispatch](../p10/model.py) estimates coil capacity using 350 K,
   sets a valve fraction for the requested heat, then selects shared pump
   pressure. Whenever heat is requested it sets the boiler to 350 K.
2. The [tank](../../competition_material/Data/smart_buildings/smart_control/simulator/boiler.py)
   changes temperature gradually. The [Fairbanks configuration](../../competition_material/Data/smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin)
   sets heating to 0.5 K/min and cooling to 0.1 K/min. One five-minute
   interval can therefore raise temperature by 2.5 K or lower it by 0.5 K.
3. The [coil](../../competition_material/Data/smart_buildings/smart_control/simulator/vav.py)
   uses **measured** hot water, with a discharge ceiling of 308.15 K. The
   [return calculation](../../competition_material/Data/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py)
   subtracts delivered heat divided by water heat-capacity flow from the
   actual supply temperature, subject to physical bounds.
4. The boiler computes its flow heating term from **requested** supply.
   For a given water mass flow and return temperature this term is
   `mass_flow × specific_heat × max(0, setpoint − return)`. Tank heating
   and dissipation also enter the gas total. Thus a low request while
   the measured tank stays hot can reduce the gas charge for similar
   delivered heat. More flow through a capped coil also raises return
   temperature for the same heat delivery.

This accounting difference is a simulator limitation. P11 benefits from it.
The test does not demonstrate a corresponding reduction in physical energy
consumption. A revised meter based on measured supply could change the result
substantially. The controller reads the normal gateway sensor and issues
bounded actions. No changes were made to the simulator or reward calculation.

## 4. Isolate the water controls

I compared four controllers on identical 1,728-step episodes. These cases
were used for development and are also in the full panel.

* **P10** supplies the reference.
* **Reset** requests 310 K when the pump runs and the sensor reads 347–350 K.
  P10 resumes its normal heating request when the tank falls below 347 K.
* **Capped** adds water flow at coils already reaching the discharge limit,
  sizing them for a 35 K water-side drop. The extra flow helps maintain
  saturation during the draw. Part-load valves still assume 350 K.
* **P11** also corrects the part-load flow. With entering air at temperature
  A and measured tank temperature T, the new fraction is approximately
  `old_fraction × (350 − A) / (T − A)`, limited to 1. P10 then rescales
  the pump to meet the largest valve request. The same correction applies
  during recharge when T is between 340 and 347 K.

The thresholds are engineering choices from these trials. I did not perform
a grid search for a globally optimal temperature or flow.

| Fairbanks case | Seed | P10 | Reset | Capped | P11 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Building 1 | 44 | 0.04455045 | 0.03294991 | **0.02133385** | 0.02430942 |
| Building 7 | 64 | 0.00573175 | 0.00386908 | 0.00399565 | **0.00277319** |
| Building 8 | 69 | 0.01627360 | 0.01654090 | 0.00830068 | **0.00716914** |

The [component rows](results/ablation.csv) explain why I kept part-load
compensation. In Building 8, resetting the setpoint alone reduced energy and
carbon but increased weighted discomfort from 0.00002505 to 0.00822450.
That wiped out the savings. Correcting only capped coils left 0.00160817
of discomfort. Correcting part-load flow brought it down to 0.00001246.
Building 1 traded some of its savings for better comfort relative to the
capped variant. Its final discomfort was still above P10.

The [sensor trace](results/tank.csv) records the first ten pump-on decisions
per trial. In Building 8 at steps 285–291, the controller requested 310 K
while measured water fell from 350 to 347 K. At step 292 it saw 346.5 K,
requested 350 K, then saw 349 K at step 293. The tank remained much hotter
than the request during draw steps. These are command and sensor readings,
not independent measurements of gas consumption.

Run the following command from the repository root using the [same simulator
environment](README.md#reproduction). It starts 12 independent trajectories
and writes both CSVs to a new directory.

```sh
python -m Co_Kaggle.g8.rl.p11.diagnose --out p11_diagnostics --workers 2
```

Only the full comparison determines acceptance. These short trials isolate
the heating changes and cannot establish the size of the gain across climates.

## 5. Check the complete panel

The [full report](results/full.json) pairs P10's archived rows with the fresh
P11 runs. All 42 P11 episodes terminated normally after 8,641 scored steps.
The reduction is one minus the ratio of the two panel means.

| Weighted term | P10 | P11 | Change |
| --- | ---: | ---: | ---: |
| Comfort | 0.00019888 | 0.00020855 | +4.86% |
| Energy cost | 0.00333861 | 0.00293259 | −12.16% |
| Carbon | 0.00302796 | 0.00182432 | −39.75% |
| **Total** | **0.00656545** | **0.00496546** | **−24.37%** |

Carbon supplied about three quarters of the net reduction. The comfort penalty
increased by 0.00000967. The benefit depended strongly on heating demand.

| Weather | Cases | P10 | P11 | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Minneapolis | 2 | 0.00617474 | 0.00319866 | 48.20% |
| Fairbanks | 8 | 0.01226978 | 0.00669143 | 45.46% |
| Denver | 8 | 0.00433791 | 0.00306294 | 29.39% |
| Atlanta | 8 | 0.00463771 | 0.00391098 | 15.67% |
| Phoenix | 8 | 0.00604036 | 0.00596448 | 1.26% |
| Singapore | 8 | 0.00563918 | 0.00563918 | 0.00% |

Twenty cases improved, 13 tied and nine worsened. All Singapore rows tied.
In all nine regressions, energy and carbon both rose. The largest increase
was Building 8 Denver (+7.68%), followed by Building 5 Fairbanks (+6.72%).
In Building 8 Denver the carbon term rose 0.0002537 and energy rose 0.0000752,
with negligible change in comfort. These totals locate the regression but
cannot tell us which heating cycles caused it. A useful follow-up would
separate pump electricity and tank recharge cost in those two episodes.

The local panel contains development cases and only one seed per scenario.
No hidden leaderboard or equipment test was performed.

## 6. Verify Version 41 against the evaluated controller

During review I ran the submitted notebook policy alongside P11 on the
same observations, starting each with fresh state. Both discrete and
continuous action arrays matched exactly at all 5,184 decisions. Each
case ran for 1,728 steps through the common simulator rollout.

| Case | Seed | P11 loss | Matching decisions |
| --- | ---: | ---: | ---: |
| Building 7 Fairbanks | 64 | 0.00277319 | 1,728 |
| Building 7 Singapore | 66 | 0.00568464 | 1,728 |
| Building 8 Fairbanks | 69 | 0.00716914 | 1,728 |

The two Fairbanks P11 runs and an independent P10 run on seed 64
reproduced the archived six-day component losses exactly. I also checked
that the full report contains the original 42 P10 rows unchanged and
recomputed both panel means. The full runs used separate installations.
Their runtime fingerprints differ, and the input hashes include absolute
paths. The replays check selected cases only.

The [tests](test_p11.py) compare both executable cells with the generated
export and follow the policy named by the final server call in the local
harness. They do not connect to Kaggle.
