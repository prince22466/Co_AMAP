# Singapore 7 — 72-hour retrospective command trajectory research

**Best measured mean loss: 0.005170209** (target 0.005; 3.40% above target). V81 baseline 0.005689267; improvement 9.12%; 75.3% of the original gap closed.

## Scope
First 864 five-minute intervals (2023-10-15 06:00 to 2023-10-18 06:00, scored interval end timestamps 06:05–06:00). Singapore7 / building_train_8, seed 184271. Every trajectory was replayed from the same initial physical state; trajectories and actual evaluator loss are aligned by timestamp. Offline retrospective research uses future recorded information, not a submission-ready policy. Oracle arms additionally use true room occupancy; score-inferred arms reconstruct vacancy/occupancy weights from retrospective aggregate discomfort probes, which are also unavailable to live controllers. No repository changes or submission during the experiments. This report was subsequently archived in the research PR. Source V81 SHA256 3b720c9a1d4ef7c3e105b3dfd0b51f2b3285bdf142a2159094515934233c704e.

## Distribution
372 complete measured trajectories, 372 unique command sequences. 278 runs beat V81; 0 reach 0.005. Unique distribution p10 0.00526577, median 0.00535640, p90 0.00725667. Includes deliberately poor exploratory probes; this is a search distribution, not IID sampling or uncertainty estimates.

## Best by information regime
| Regime | Best | Complete runs |
|---|---:|---:|
| exploratory score probe | 0.005878225 | 30 |
| hindsight occupancy oracle | 0.005207963 | 215 |
| public-log / historical commands | 0.005627233 | 18 |
| score-inferred hindsight | 0.005170209 | 109 |

## Matched historical controllers
- V81: 0.005689267
- V76: 0.005704439
- Astra Experiment_1: 0.006351722
- Best measured: 0.005170209
- Best occupancy oracle: 0.005207963
- Best score-inferred: 0.005170209
Historical V76 and Astra Experiment_1 traces match all 864 scored timestamps; their exact historical per-step losses are in matched_controller_comparison.csv.

## Command changes
Best strategy jointly changes room damper openings and AHU supply-air temperature/pressure along an entire 72-hour path, with the run schedule fixed for gradient optimization. Source trajectories are reanchored to measured temperatures and optimized using learned thermal impulse response. New actions are measured by the simulator, not predicted score alone.
Best: 335 changed complete building command vectors, fan 31.09 → 29.35 kWh; chiller 483.53 → 451.95 kWh. Peak occupied excursion 0.5637 → 0.0110 K.
Best score-inferred: 335 changed vectors. Per-AHU mean commanded SAT, damper changes, daily blocks and loss components in command_analysis.json.

## Tail effects
The 72h optimum can leave a different slow thermal state. Reusing the exact V81 command vectors on the following day is an open-loop stress check, not a fair comparison with adaptive V81. The separate common-feedback continuation uses the same public feedback law after the 864-step prefix, not future hidden occupancy.
- tail_baseline (fixed original commands): first 864 0.00568927; following 288 0.00723043; all 1,152 0.00607456.
- tail_branch_score (fixed original commands): first 864 0.00524919; following 288 0.02876967; all 1,152 0.01112931.
- tail_oracle_best (fixed original commands): first 864 0.00525157; following 288 0.03091209; all 1,152 0.01166670.
- tail_score_schedule (fixed original commands): first 864 0.00528287; following 288 0.02819066; all 1,152 0.01100982.
- adaptive_tail_baseline (same adaptive public feedback): first 864 0.00568927; following 288 0.00782361; all 1,152 0.00622285.
- adaptive_tail_best_oracle (same adaptive public feedback): first 864 0.00520796; following 288 0.00845757; all 1,152 0.00602037.
- adaptive_tail_best_score (same adaptive public feedback): first 864 0.00520375; following 288 0.00841008; all 1,152 0.00600533.
- adaptive_tail_branch (same adaptive public feedback): first 864 0.00524919; following 288 0.00839632; all 1,152 0.00603597.
- adaptive_tail_gradient (same adaptive public feedback): first 864 0.00522177; following 288 0.00840590; all 1,152 0.00601781.
- adaptive_tail_oracle (same adaptive public feedback): first 864 0.00525157; following 288 0.00843518; all 1,152 0.00604747.

## Interpretation
The target was not reached unless the measured distribution above explicitly counts a qualifying run. Most of the gain comes from using the comfort band more efficiently and reducing unnecessary cooling of low-value/vacant zones. Mere reductions in all dampers, intermittent cycling, and loose LP schedules can greatly increase discomfort or shift recovery to later intervals. A transferable controller should predict thermal response and occupancy with causal readings, optimize the shared AHU and room flows together, and include terminal thermal state and next-opening constraints. Validate using held-out buildings before claiming deployment improvements.

## Files
- best_step_commands.csv: exact matched V81/optimized per-step losses and decoded named actuator commands, native units; raw float32 normalized vectors are in NPZ.
- all_trajectories.csv: one measured receipt per full candidate, component means, peak excursion, command SHA256.
- all_trajectories.npz: arrays (trajectory, step, actuator), 71 continuous normalized commands, 4 binary commands, seven measured loss/energy/peak columns; timestamps and reference actions.
- best_readings.npz, best_score_inferred_readings.npz, reference_readings.npz: public decision-time readings (283 per step; native sensor delay retained), measured end-of-step room temperatures, matching command vectors and actual evaluator loss.
- command_analysis.json, hourly_best.csv, daily_best.csv, tail_comparison.json, matched_controller_comparison.csv: diagnostic comparisons.
- trajectory_distribution_16x9.png: distribution, cumulative losses, loss components and room damper changes.
- Code and parameter/evaluation receipts are included for reproducibility. Use the original repository simulator and scenario data; no claim that source archives are a standalone runnable simulator.
