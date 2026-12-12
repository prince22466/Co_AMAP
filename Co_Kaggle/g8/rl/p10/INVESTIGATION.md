# How we identified P9's remaining losses

## Pick the problems by their contribution to loss

I started from the released [warm plus timing checkpoint](../p9/results/best.json).
P9's [six-day report](../p9/results/warm_expanded_six_day.json) has 42 rows for
that checkpoint under `rl`. Summing the weighted components over those rows
and dividing by the sum of the row losses gave the following breakdown.

| Mean loss over six days | Comfort share | Energy share | Carbon share |
| ---: | ---: | ---: | ---: |
| 0.01339848 | 33.94% | 35.02% | 31.03% |

Even removing all discomfort at constant energy and carbon would miss 40%.
Grouping the same losses by weather gave Fairbanks 38.1% and Phoenix 16.3%.
I picked Building 1 in Fairbanks for its high total loss, Phoenix for occupied
cooling, and Building 7 in Singapore to catch energy regressions in a case
with little discomfort. Building 2 and the Atlanta and Fairbanks runs in
Building 7 checked whether the behavior carried across layouts or climates.
All six development cases are on the [training buildings](../common/evaluation.py).
The local panel includes these cases.

## Why model the delay?

I logged P9's incoming zone temperatures, commanded damper fractions and the
next two readings. In Building 1, Phoenix, seed 45, zone 33 kept cooling
immediately after a large cut in airflow and then warmed as P9 reduced airflow
again. Temperatures are in kelvin. The commanded fraction can be below the
[running damper minimum](../../competition_material/Data/smart_buildings/smart_control/simulator/vav.py).

| Step | Input | Command | Returned | Following |
| ---: | ---: | ---: | ---: | ---: |
| 297 | 298.51 | 0.827 | 296.48 | 294.81 |
| 298 | 296.48 | 0.218 | 294.81 | 296.47 |
| 299 | 294.81 | 0.000 | 296.47 | 297.84 |
| 300 | 296.47 | 0.215 | 297.84 | 297.86 |
| 301 | 297.84 | 0.628 | 297.86 | 296.00 |

To distinguish a timing problem from ordinary thermal inertia, I fit
`ΔT[k] = c + r ΔT[k−1] + b ΔD[k−lag]` separately for every zone. Here T is
the reading **returned** by step k and D is its damper fraction floored at
0.10. I held the response window fixed at steps 299–439 across 39 zones.
The previous temperature change lets the fit account for momentum.

| Command used | Pooled in-sample RMSE |
| --- | ---: |
| Same step | 0.59634 K |
| One step earlier | 0.05407 K |
| Two steps earlier | 0.25185 K |

The fit suggested a delay. I confirmed the ordering in
[`execute_step_sim`](../../competition_material/Data/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py).
It calls [`vav.update_settings`](../../competition_material/Data/smart_buildings/smart_control/simulator/vav.py)
to store the zone measurement before the finite-difference thermal solve.
Consequently, **at decision t the latest sensor reflects command t−2**.
Command t−1 still needs to be accounted for. The regression alone would
be weaker evidence because P9 also reacts to previous temperature changes.

To estimate the scale of the response, I repeated the fit at lag one with
a cooling-power proxy for this interval without reheat. I used the 285 K
supply approximation and measured end temperature offline. The median trend
coefficient was 0.5264. The 10th and 90th percentiles of the fitted gain were
0.261 and 0.545 K/kW. That spread motivated one gain per zone. The 0.53 trend
coefficient and the area-based initialization are approximations.

[ZoneResponse](model.py) uses a bounded online estimate from changes in
delivered power and temperature. It predicts the pending command's effect,
then the temperature with zero additional load. The controller requests
the smallest load that would reach the target band, with a 0.10 K inset
during occupancy. Only current and past observations and previous commands
are available to the policy. Run the [diagnostic](diagnose.py) from the
repository root to reproduce the trace and both fits.

```sh
python -m Co_Kaggle.g8.rl.p10.diagnose
```

## Why change the schedule and equipment commands?

For Building 1, Fairbanks, seed 44, I grouped each step's weighted energy
plus carbon by the occupancy reported in the reward diagnostics. Dividing
each group's sum by **all 1,728 steps** shows its contribution to total loss.
The zero-occupancy group includes recovery before arrivals.

| Six-day contribution | P9 | P10 |
| --- | ---: | ---: |
| Zero occupants, 1,104 steps | 0.02716909 | 0.00335842 |
| Occupants present, 624 steps | 0.02726136 | 0.04064078 |
| Comfort, all steps | 0.02539082 | 0.00055125 |

P10 spends more while people are present. Its reductions in off-hours cost
and discomfort outweigh that increase. A longer recovery window was risky
because P9 already spent almost half of its energy and carbon penalty with
zero occupants. Simply starting later also risks a cold building. In Building 7,
Fairbanks, the coldest reading entering step 289 was 287.85 K with P9 and
293.79 K with P10, against a 294 K lower comfort bound.

The [boiler model](../../competition_material/Data/smart_buildings/smart_control/simulator/boiler.py)
limits the rate of change of tank temperature. A cold tank cannot immediately
deliver the requested heat. P10 keeps a high supply setpoint in heating
weather and only runs the pump when a valve needs flow. It scales shared
pressure with the square of the largest valve request and rescales openings
to maintain flow. On the air side, it allows the 10% minimum damper flow
to cool a room inside the band until the lower bound actually needs reheat.

## What changed between trials?

Each cell is mean loss over the same first 1,728 scored steps for that seed.
Blanks indicate unrun prototype cases. The [component log](results/development.csv)
includes two additional first-prototype checks. P9 values come from the six-day
archive. A–C are exploratory simulator runs. P10 values sum the weighted
components logged over the first six days of the full runs. Values are rounded
to eight decimals. The prototypes changed several controls together, so these
comparisons cannot isolate the effect of any single parameter.

| Scenario | Seed | P9 | A | B | C | P10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Building 1 Fairbanks | 44 | 0.07982127 | 0.05179670 | 0.05616506 | 0.04463830 | 0.04455045 |
| Building 1 Phoenix | 45 | 0.02400025 | 0.01516642 | 0.01445597 | 0.01447080 | 0.01407179 |
| Building 7 Fairbanks | 64 | 0.02753675 | 0.00924360 | 0.00901754 | 0.00573008 | 0.00573175 |
| Building 7 Singapore | 66 | 0.00724087 | 0.00731435 | 0.00569949 | | 0.00568464 |

1. **A** added delay compensation with a shared starting gain of 0.39 K/kW,
   30 minutes of recovery and full pump pressure when heating. Singapore
   got 1.0% worse despite a comfort improvement. Its carbon loss rose from
   0.001237 to 0.001906. This prompted a check for unnecessary reheat.
2. **B** limited reheat to the lower bound, used room area to initialize
   gain, and corrected the interpretation of the observed headcount. The
   simulator supplies a raw count. Earlier recovery of 35–55 minutes and a
   higher flow cap coincided with higher energy and carbon in Building 1
   Fairbanks. The Singapore gain alone was insufficient reason to keep them.
3. **C** used 20 minutes of recovery, kept the tank ready, scaled pump pressure
   and lowered the relative airflow cap from 1.8 to 1.6. Both Fairbanks
   losses dropped. Phoenix was slightly worse than B.
4. **P10** maps areas by sensor ID, uses physical flow coefficients and
   checks for individual room departures. Building 7 Fairbanks was slightly
   worse than C. The final controller uses the same rules across scenarios.

## How reliable is the vacancy signal?

The public [occupancy configuration](../../competition_material/Data/smart_buildings/training_scenarios/building_train_1/phoenix_5/config.gin)
assigns two people per room and the simulator adds 70 W of sensible heat
per person. In an exploratory 900-step Phoenix trace I aligned afternoon
room departures from simulator diagnostics with the unexplained thermal
load. Comparing a sample to its neighbors and subtracting the cross-room
median gave a median pulse of −0.066 kW at departures, close to zero otherwise.
Periods of rapid heating or cooling made this estimate less reliable.

P10 only uses the aggregate headcount and the estimated heat signal at
inference time. It checks a pulse after the next sample arrives, accepts at
most the observed number of departures and requires two matches in one
room before widening that room's band by 4 K. An arrival clears the counts.
Different occupancy patterns or disturbances can still cause mistakes.

## How to decide whether P10 succeeds

Use the [paired evaluator](evaluate.py) and [reproduction commands](README.md).
The six-day runs helped choose the controller. Acceptance uses fresh runs of
both policies to termination on the complete panel, with no case selection
or reward changes. The reduction is one minus the ratio of the two panel
means. Averaging the per-case percentages would give a different statistic.

## Full episode results

The [complete report](results/full.json) gives a **52.07% reduction** on
the 42-case panel. The columns below are means of the weighted loss terms.
A percentage change in energy or carbon loss is a change in the simulator
objective. It does not directly measure kWh or emissions.

| Weighted term | P9 | P10 | Reduction | Share of total saving |
| --- | ---: | ---: | ---: | ---: |
| Comfort | 0.00475845 | 0.00019888 | 95.82% | 63.92% |
| Energy | 0.00458143 | 0.00333861 | 27.13% | 17.42% |
| Carbon | 0.00435894 | 0.00302796 | 30.53% | 18.66% |

The largest contribution came from comfort. The energy and carbon terms
together supplied the other 36.08% of the improvement. The weakest climate
was Singapore, where the mean fell by 28.48%. Across all individual cases
the reduction ranged from 10.29% on `building_0500/atlanta_4` to 77.86% on
`building_0501/fairbanks_6`. The 22 cases on Buildings 5, 8, 0500 and 0501
averaged 55.01% lower loss. These are local results with a single seed per
scenario. Performance on hidden buildings is unknown.

### Verification

- I ran separate P9 and P10 trajectories in batches with the common
  [simulator rollout](../common/residual_rollout.py). Both policies used
  the same ordered seeds 42–83. All 84 episodes terminated normally after
  8,641 scored steps. For selected runs I also recorded per-step observations,
  commands and weighted terms for diagnosis. The scorer was unchanged.
- The reported hashes describe the released files. Early P10 workers inferred
  the temperature array dtype from the decoded Python floats. The release
  makes that same float64 dtype explicit for consistency with integer test
  fixtures. On Building 7 Fairbanks, the earlier code, released policy and
  standalone notebook agreed on every action through termination. The
  repeated run reproduced the original loss and all three components exactly.
- The fresh P9 means matched all four previously published full episodes in
  the [Phoenix](../p9/results/warm_full_phoenix.json) and
  [transfer](../p9/results/warm_full_transfer.json) reports exactly.
- I ran the paired evaluator's validation and resume path on all saved rows
  and independently checked the manifest, seeds and means. The largest
  absolute discrepancy between a row's loss and its summed components was
  below 6 × 10⁻¹¹. The [regression test](test_p10.py) recalculates the
  acceptance decision from the published results and checks policy hashes.
