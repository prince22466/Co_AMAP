# P10 predictive zone control

P10 learns a temperature response for each zone online, using the current gateway
observation and its own previous commands. It starts fresh in each building.
It uses the released [P9 policy](../p9/results/best.json) as a fallback and as
the comparison baseline. There is no offline training step.

The [Version 40 submission](../../submissions/submission-nb%20-%20Version%2040.ipynb)
puts the Kaggle entry point and P10 decision loop first, followed by the
sensor helpers and fallback controllers. The export command below rebuilds
the [generated notebook](results/p10.ipynb). The action parity test checks
both notebooks against the local policy.

The [investigation log](INVESTIGATION.md) traces the changes back to P9's
losses, the command and sensor timing checks, and the six-day experiments.

## Full local evaluation

P10 reduced mean loss by **52.07%** against the released P9. The 40% target
required a loss at or below 0.00821930. P10 improved all 42 scenarios, with
25 individually improving by at least 40%.

| Panel | Cases | P9 loss | P10 loss | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Shipped | 30 | 0.01481027 | 0.00723111 | 51.17% |
| Transfer | 12 | 0.01092024 | 0.00490129 | 55.12% |
| **Combined** | **42** | **0.01369883** | **0.00656545** | **52.07%** |

The [full report](results/full.json) stores all 84 trajectories as per-episode
summaries. The `baseline` rows are P9 and the `rl` rows are P10. The
[component breakdown and validation notes](INVESTIGATION.md#full-episode-results)
explain where the savings came from and how the comparison was checked.

## Why predict the temperature?

The simulator [samples VAV temperatures](../../competition_material/Data/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py)
before the thermal solve. At decision time the sensor still lacks the effect
of the most recent action. A proportional controller can keep cooling a room
that has already cooled enough. This showed up in Phoenix as repeated swings
across the comfort limit.

1. Estimate each zone's temperature response in K/kW. Start from floor area
   when a one-to-one room map is available. Update from changes in delivered
   heat and measured temperature. Give small power changes less weight.
2. Predict the effect of the command still in flight, then the temperature
   if the next command supplied zero heat. Request the smallest signed load
   that brings this prediction inside the active target window.
3. Translate loads to shared air-handler pressure, outside air, damper and
   reheat commands. Account for the 10% running damper floor and the 308.15 K
   discharge limit. Scale the water pump against the largest valve request.
   Keep the tank ready in cold weather so the pump can stay off until needed.

The simulator-specific schedule uses the last 20 minutes of the one-hour
advance signal for recovery. It also checks the observed building headcount.
In the afternoon, two departures inferred for the same room widen that room's
target band by 4 K. Each inference needs both an aggregate headcount drop and
a time-aligned change in the zone's estimated thermal load. The assumptions
of two people per room and 70 W per person come from the public simulator.
Wind, changes in load or different occupancy patterns can produce errors.
The wide unoccupied limits are for this simulation only.

## Reproduce from the repository root

Use Python 3.12 and the organizer's simulator packages. Run the tests and
compare all 42 scenarios with the same seeds and equal scenario weights.

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p10.test_p10 Co_Kaggle.g8.rl.p9.test_p9 Co_Kaggle.g8.rl.p8.test_p8
python -m Co_Kaggle.g8.rl.p10.diagnose
python -m Co_Kaggle.g8.rl.p10.evaluate --out p10_full --workers 4
python -m Co_Kaggle.g8.rl.p10.export p10.ipynb
```

The evaluator starts a fresh trajectory for each policy on the 30 shipped
and 12 transfer scenarios. It uses the [same manifest](../p9/experiment.py)
as P9 and seeds 42 through 83. It checks the policy, scenario, seed, source,
termination flags and loss components on every row. Each full episode
returns 8,641 scored steps including the terminal step. A full run exits
with status 2 if the P10 mean exceeds 60% of the P9 mean.

Use a new output directory or add `--resume` after an interruption with
the same files and environment. The full comparison takes hours on CPU.
Use `--steps 1728` in a separate directory for the six-day diagnostic.
Short runs cannot satisfy the full-episode criterion. The local benchmark
includes cases used in development and does not measure hidden-test performance.
