# P9 plan

P9 will learn when to let a cold building cool and when to restart heating. It will start from the exact P8 checkpoint used in Version 38 and train against the organizer simulator’s combined comfort, energy, and carbon loss. The training budget is eight CPU cores for four hours.

## What limits P8

P8 starts heating below a fixed 3 K setback during cold-weather periods outside its comfort and preconditioning windows. That can spend gas too early. A deeper fixed setback saves gas during those periods, but the building then needs more heat during recovery and its occupied zones can stay colder. [P8 controller](../p8/model.py) · [Version 38 checkpoint](../p8/results/best.json)

Four fresh, six-day simulator replays isolated this tradeoff. Each pair used the same scenario and seed, and the sole change was increasing the setback from 3 K to 5 K. Positive loss changes are worse.

| Fairbanks scenario | Seed | P8 loss | Loss at 5 K | Six-day change | Comfort loss change | Energy and carbon loss change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 44 | 0.08090248 | 0.08413819 | +4.00% | +0.006175 | −0.002940 |
| `building_train_8/fairbanks_8` | 69 | 0.03514548 | 0.03492050 | −0.64% | +0.001607 | −0.001832 |

The 5 K setting looked 39% better on Building 1 and 24% better on Building 8 after day one. Over six days, both runs used more boiler gas during occupied periods and incurred higher comfort loss. Building 1’s P8 replay reproduced its archived six-day score. These results identify a cold-weather weakness on two buildings. P8’s full-panel loss and the contribution of this weakness to the Kaggle score remain unknown. [Archived P8 checks](../p8/results/review_checks.json)

To reproduce the comparison, load the released actor with `load_candidate()` and create the variant with `replace(p8, settings=replace(p8.settings, night_setback=5.0))` from `dataclasses`. Use the recorded seeds and run a fresh 1,728-step trajectory for each policy in each scenario. Record the three weighted loss components. [Checkpoint loader](../p8/checkpoint.py) · [Simulator rollout](../p4/train.py)

## What P9 will learn

Apply two linear models to the building's cold-side heating target. Each has four coefficients for an intercept, measured outdoor temperature, the coldest served zone's gap to the lower comfort bound, and that same zone's temperature trend over roughly 15 minutes. Every cold air handler shares that target, and P8 still maps each zone’s demand to damper and reheat commands. Reuse P8’s observation decoding and cold-weather gate. [Implemented policy](model.py)

1. **Setback model.** During the eco period, adjust P8’s 3 K setback within a starting range of 2–5 K. This lets the policy save heat during slow cooling and retain heat when zones are losing it quickly.
2. **Preheat model.** During the upcoming-comfort window, tune P8’s heating margin over its existing 0–1.5 K range, starting from 0.9 K. The actor applies the adjustment only when it preserves the cold-side cooling demand. The temperature gap and trend can move the start of heating within the window.

Apply the adjustment to the heating target before P8 calculates zone heat demand. Use P8 during active comfort mode, in milder weather, and when observations are invalid or temperature history is incomplete. Reset the temperature history at each episode boundary. The actor will use gateway observations available at decision time and P8’s existing actuator limits. Zero coefficients must reproduce Version 38’s actions. [P8 dispatch and bounds](../p8/model.py)

## Which P8 settings can become learned controls

Version 38 embeds the released P8 settings alongside its fallback policy. A fixed parameter sweep can test whether a setting matters. P9’s learned policy can then vary the effective setting with the observed load, schedule, and zone temperatures. Each learned control starts at its Version 38 value through a zero adjustment. [Version 38 notebook](../../submissions/submission-nb%20-%20Version%2038.ipynb) · [Released settings](../p8/results/best.json)

| Setting group | Version 38 behavior | Proposed use in P9 |
| --- | --- | --- |
| Heating target | `night_setback = 3 K` and `margin = 0.9 K` before the comfort-band clamp | Learn the effective setback and preheat offset first. P8’s shared margin also affects cooling, so apply the learned offset directly to the heating target. |
| Cold airflow | `heating_gain = 0.25`, `heating_cap = 0.55`, `cold_feedforward = 0` | Measure whether cold occupied zones hit the airflow cap while remaining cold. The default reaches the cap at 2.2 K of heating-target error. If that is common, test one bounded airflow adjustment and score delivered heat, comfort, and energy together. |
| Boiler reset | `water_min_k = 350 K` and `water_min_bar = 20 bar` already equal the upper clamps | The two reset gains have zero effect on active P8 heating at those floors. To test boiler savings, learn a bounded reduction from one nominal command during light demand, with the nominal command available for recovery. Check when a fallback air handler’s boiler demand forces the shared command back up. |
| Cooling target and airflow | `warm_margin = 1.25 K`, `warm_gain = 0.30`, `cooling_gain = 0.285`, `cooling_cap = 2.0`, `cooling_sat_reset = 0 K` | If warm-climate replays show a recurring comfort or energy loss, test a learned cooling margin, airflow demand, or supply-air temperature offset individually. Use zone temperature error and airflow saturation to decide when to apply it. |
| Weather routing and equipment limits | Cold gate at `275 K`, warm gate at `290 K`, and `warm_escalation_only = False` | Use Version 38 routing and equipment bounds for the first training run. Learn the adjustments inside those operating regimes. |

Before spending episode time on an extra control, compare its perturbed commands with P8 on representative observations and check that the commands change in the intended regime. For any extra control tested, compare the frozen policy with that control enabled and disabled using paired six-day replays. The four-hour budget below prioritizes the eight heating-timing coefficients. [P8 dispatch and shared boiler logic](../p8/model.py)

## Four-hour training run

The SSH preflight measured an eight-CPU quota and 16 GB of RAM. The VM used Python 3.12.12 and the organizer’s pinned simulator packages, with the same-version headless OpenCV wheel for the server environment. Confirm rollout speed on the VM before sizing the search or the verification run.

| Time | Work |
| --- | --- |
| 0:00–0:25 | Start up to eight single-threaded simulator workers. Verify zero-coefficient action parity and measure rollout speed on cold cases. Cache exact P8 baseline results as cases are introduced. |
| 0:25–2:30 | Train with paired positive and negative weight perturbations on the four Fairbanks training cases from Buildings 1, 2, 4, and 7. Each candidate gets a fresh trajectory with the same case and seed as its pair. At three directions per update, one update costs 24 six-day rollouts. Aim for two updates, and lower the number of directions if the simulator is slower than expected. Select one checkpoint on the training buildings and include zero coefficients as a candidate. |
| 2:30–3:45 | Freeze the checkpoint and compare it with exact P8 on the two Fairbanks cases from Buildings 5 and 8, using matched six-day replays. Use the remaining time for other climates and longer paired checks. Report total loss, losses by component, boiler use by schedule phase, and cold-zone discomfort after occupancy begins. |
| 3:45–4:00 | Save the chosen weights and paired results. Check that the standalone notebook reproduces local actions for the exported policy. Record the evaluation horizon and the cases that completed. |

Prioritize six-day rollouts over a larger set of one-day runs. Building 8’s earlier diagnostic is useful for study and stays out of weight fitting. Keep the validation replays out of checkpoint selection. On the prior four-core diagnostic machine, simulator stepping consumed 86–88% of measured replay-loop time, while action selection and validation took about 5%. Feed independent cases to the worker pool and size the run from measured throughput. [Paired policy search in P7](../p7/README.md#training) · [Shared evaluation helpers](../common/README.md)

## Success criteria

- **Four-hour result.** A frozen candidate with paired six-day evidence on both held-back Fairbanks buildings. A promising result lowers mean loss by roughly 10–15% across those cases and preserves occupied comfort. Inspect each building’s change before extending evaluation.
- **30% local target.** Compare exact P8 and frozen P9 over all 42 scenarios, with equal scenario weight, the same scenario ordering and seeds `42 + i`, and 8,641 scored steps per full episode. P9 must reach a mean loss at or below `0.70 × P8 mean loss`. The P8 checkpoint needs its own complete replay on this panel. P7’s archived panel took 7.65 hours on the recorded setup, so budget the full comparison separately from training. [Full-panel protocol](../p8/README.md#objective-and-diagnosis)
- **30% Kaggle target.** Version 38 scored `0.02001`, so the corresponding public-score target is `0.014007` or lower. [Submission records](../../submissions/submission_records.md)

The planning estimate is a 10–20% chance that a candidate from this budget eventually clears the full local target, and under 10% for the Kaggle target. The two Fairbanks replays justify testing adaptive heating timing. The size of the gain across the full panel is still uncertain.

## Run from the repository root

Use the simulator environment and a fresh output directory for each command. Set OpenBLAS, OpenMP, and Numba thread counts to one per worker.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m Co_Kaggle.g8.rl.p9.experiment train --out p9_train --workers 8
python -m Co_Kaggle.g8.rl.p9.experiment evaluate --out p9_heldout --workers 8 --checkpoint p9_train/best.json
python -m Co_Kaggle.g8.rl.p9.experiment evaluate --out p9_full --workers 8 --checkpoint p9_train/best.json --panel full
python -m Co_Kaggle.g8.rl.p9.export p9_train/best.json p9.ipynb
```

Use `--panel heldout-cold` for the two Fairbanks pairs, `--panel heldout-phoenix` for the two Phoenix pairs, or `--panel expanded-prefix` for six-day replays on all 42 cases. Add `--complete-episodes` to replay held-out cases to termination. The `--panel heldout-transfer-warm` option runs the two transfer cases `building_0501/phoenix_7` and `building_0501/singapore_5` to termination. During evaluation, P9 runs alongside the P8 policy and can reuse the P8 trajectory only if every action is identical. A changed action requires a fresh P9 rollout. The full panel runs every case to termination and writes `meets_30_percent` only when the paired mean satisfies the target. [Training and evaluation entry point](experiment.py) · [Notebook exporter](export.py)

The equipment trials fit four additional weights at a time around a frozen checkpoint. `--boiler --start p9_train/best.json` fits a supply-water temperature trim of up to 15 K during light eco heating on the Fairbanks cases. `--cooling --start p9_train/best.json` fits a warm supply-air reset on the Phoenix training cases. P8 scales that reset down as cooling demand rises. A second evaluation can use `--reuse-baseline p9_heldout/report.json` when the P8 checkpoint, simulator inputs, scenarios, seeds, and horizon match. The reporting code verifies those inputs before using the P8 scores. [Equipment controls](model.py) · [Baseline reuse checks](experiment.py)

## Remote run results

The timing model reduced loss by 0.66% on the four Fairbanks training cases. Adding the boiler trim raised that training reduction to 0.83%. The warm supply-air trial reduced loss by 1.12% on the four Phoenix training cases and advanced to held-out evaluation. [Timing checkpoint](results/timing_training.json) · [Boiler checkpoint](results/boiler_training.json) · [Warm checkpoint](results/warm_training.json)

| Policy and evaluation | P8 loss | P9 loss | Loss change |
| --- | ---: | ---: | ---: |
| Timing, 42 six-day scenarios | 0.01349889 | 0.01351265 | 0.10% higher |
| Timing, two full held-out Fairbanks episodes | 0.02430051 | 0.02438523 | 0.35% higher |
| Warm plus timing, 42 six-day scenarios | 0.01349889 | 0.01339848 | 0.74% lower |
| Warm plus timing, two full held-out Phoenix episodes | 0.01706346 | 0.01723476 | 1.00% higher |
| Warm plus timing, two full transfer episodes | 0.00686001 | 0.00671728 | 2.08% lower |

The 42-case warm comparison used the exact same P8 baseline as the timing comparison. The warm policy reduced six-day mean loss by 2.49% across the 12 transfer scenarios and by 0.95% across the 22 held-out building and transfer scenarios. Across its four full episodes, the warm policy averaged 0.12% higher loss. The best expanded result fell short of 30%. The complete 42-case benchmark calls for 8,641 steps per case and exceeded the time remaining after training at the measured throughput. [Timing expanded report](results/timing_expanded_six_day.json) · [Full Fairbanks report](results/timing_full_fairbanks.json) · [Warm expanded report](results/warm_expanded_six_day.json) · [Full Phoenix report](results/warm_full_phoenix.json) · [Full transfer report](results/warm_full_transfer.json)

The default P9 checkpoint and standalone notebook contain the warm plus timing policy, selected by its lower mean loss on the expanded six-day panel. They are experimental artifacts for reproducing the measured comparison. [Selected checkpoint](results/best.json) · [Standalone notebook](results/p9.ipynb)
