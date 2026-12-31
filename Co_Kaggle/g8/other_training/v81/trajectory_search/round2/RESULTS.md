# Singapore 7 — second 60-minute retrospective trajectory search

**Best measured mean loss: 0.005137325** (V81 0.005689267; previous best 0.005170209; target 0.005). Improvement vs V81 9.70%; 80.1% of initial gap closed.

Round 2: 284 full measured runs (278 distinct command vectors). Both rounds: 649 distinct measured command vectors; 0 meet 0.005. Failed and partial runs are separated.

## Scope and method
Singapore 7, building_train_8, fixed seed 184271, first 864 consecutive five-minute steps from 2023-10-15 06:00. Additional CPU VM budget authorized 17:27:17 UTC through 18:27:17 UTC on 2026-12-30, nine logical CPUs, at most eight simultaneous jobs. No changes to GitHub or submission files during the experiments.
Physical sparse solver compressed from 158,515 thermal nodes to 270 states. Exact zero-lag room heat response error 4.84e-14 K/kW. On previously measured paths, median best-anchor reconstruction error 1.23989e-05 K versus learned model 0.0163719 K. We use actual public scenario physics and time-aligned future logs retrospectively. The score-inferred variants use offline aggregate evaluator feedback; oracle variants use hidden occupancy labels. Neither is a competition-ready causal controller. All leading candidates were replayed on the original simulator.

## Measured comparisons
| Controller | Mean loss |
|---|---:|
| V76 | 0.005704439 |
| Astra Experiment 1 | 0.006351722 |
| V81 | 0.005689267 |
| Round1 best | 0.005170209 |
| Round2 best | 0.005137325 |
| Round2 score-inferred | 0.005137325 |
| Round2 oracle | 0.005140900 |

## Actual room/AHU substitution tests
| Experiment | Loss | Discomfort | Peak K |
|---|---:|---:|---:|
| eliminate_best_m0.002 | 0.005141659 | 0 | 0.0000 |
| eliminate_best_m0.007 | 0.005144850 | 0 | 0.0000 |
| eliminate_best_m0.015 | 0.005149996 | 0 | 0.0000 |
| eliminate_oracle_m0.002 | 0.005141481 | 0 | 0.0000 |
| eliminate_oracle_m0.007 | 0.005144689 | 0 | 0.0000 |
| eliminate_oracle_m0.015 | 0.005149844 | 0 | 0.0000 |
| eliminate_v81_m0.002 | 0.005164756 | 0 | 0.0000 |
| eliminate_v81_m0.007 | 0.005169396 | 0 | 0.0000 |
| eliminate_v81_m0.015 | 0.005171361 | 0 | 0.0000 |
| pressure_room_equiv_best | 0.005143650 | 0 | 0.0000 |
| pressure_room_equiv_v81 | 0.005689265 | 0.000168277956 | 0.5636 |
| replace_best_ahu_only | 0.005144421 | 0 | 0.0000 |
| replace_best_joint | 0.005144866 | 0 | 0.0000 |
| replace_best_min_pressure | 0.005144485 | 0 | 0.0000 |
| replace_best_room_only | 0.005144904 | 0 | 0.0000 |
| replace_best_room_pressure_only | 0.005144911 | 0 | 0.0000 |
| replace_best_sat-1.0_occ3 | 0.005147593 | 0 | 0.0000 |
| replace_best_sat-1.0_occ5 | 0.005148437 | 0 | 0.0000 |
| replace_best_sat1.0_occ3 | 0.005157727 | 0 | 0.0000 |
| replace_best_sat1.0_occ5 | 0.005164459 | 0 | 0.0000 |
| replace_best_sat2.0_occ3 | 0.005246437 | 2.42657131e-07 | 0.0036 |
| replace_best_sat2.0_occ5 | 0.005274952 | 7.2104843e-07 | 0.0048 |
| replace_best_sat3.0_occ3 | 0.005471463 | 1.59742569e-05 | 0.1718 |
| replace_best_sat3.0_occ5 | 0.005655177 | 0.0001004204 | 0.4734 |
| replace_best_sat5.0_occ3 | 0.006020776 | 6.29829117e-05 | 0.3677 |
| replace_best_sat5.0_occ5 | 0.007885906 | 0.0022466413 | 1.6694 |
| replace_v81_ahu_only | 0.005482149 | 4.41278173e-07 | 0.0254 |
| replace_v81_joint | 0.005175098 | 0 | 0.0000 |
| replace_v81_min_pressure | 0.005173374 | 0 | 0.0000 |
| replace_v81_room_only | 0.005217209 | 0 | 0.0000 |
| replace_v81_room_pressure_only | 0.005216879 | 0 | 0.0000 |
| replace_v81_sat-1.0_occ3 | 0.005216199 | 0 | 0.0000 |
| replace_v81_sat-1.0_occ5 | 0.005221333 | 0 | 0.0000 |
| replace_v81_sat1.0_occ3 | 0.005184122 | 0 | 0.0000 |
| replace_v81_sat1.0_occ5 | 0.005187256 | 0 | 0.0000 |
| replace_v81_sat2.0_occ3 | 0.005201165 | 0 | 0.0000 |
| replace_v81_sat2.0_occ5 | 0.005216436 | 0 | 0.0000 |
| replace_v81_sat3.0_occ3 | 0.005261951 | 8.05324968e-08 | 0.0014 |
| replace_v81_sat3.0_occ5 | 0.005294002 | 1.18679468e-07 | 0.0034 |
| replace_v81_sat5.0_occ3 | 0.005745359 | 3.7518006e-05 | 0.3311 |
| replace_v81_sat5.0_occ5 | 0.005924877 | 4.95677223e-05 | 0.3915 |

## Surrogate search (separate from actual simulator runs)
172 legal command plans ranked by full ROM proxy, 20910 full proxy trial evaluations in crossover/local search, and 8068680 local room/AHU macro candidate evaluations. These are not added to actual measured trajectory counts.

## Family distribution
| Family | Runs | Best | Median |
|---|---:|---:|---:|
| Final refinements | 4 | 0.005137325 | 0.005138255 |
| Same-state local menu | 2 | 0.005138840 | 0.005140110 |
| Comfort/energy tradeoff | 10 | 0.005138900 | 0.005139922 |
| Rounded fractional duty | 28 | 0.005140270 | 0.005597590 |
| Measured-block crossover | 2 | 0.005141065 | 0.005141300 |
| Staggered duty cycles | 67 | 0.005141124 | 0.005452188 |
| Multistart joint optimization | 10 | 0.005141476 | 0.005142220 |
| Room-first minimal pressure | 9 | 0.005141481 | 0.005149844 |
| Direct thermal-power FFT | 4 | 0.005141550 | 0.005143171 |
| Schedule crossover | 55 | 0.005141748 | 0.005144005 |
| Mixed-integer physical plan | 2 | 0.005141874 | 0.005142022 |
| Exact pressure substitution | 2 | 0.005143650 | 0.005416457 |
| Room/AHU substitutions | 30 | 0.005144421 | 0.005216317 |
| Opening schedules | 12 | 0.005146436 | 0.005147296 |
| Relaxed duty and rounding | 5 | 0.005147517 | 0.005147682 |
| Joint ROM gradient | 6 | 0.005149829 | 0.005164500 |
| Equivalent-service menu | 12 | 0.005169996 | 0.005964567 |
| Room-first candidate menu | 10 | 0.005170300 | 0.005203774 |
| Binary continuation | 12 | 0.005308415 | 0.007891040 |
| One-step recovery diagnostic | 2 | 0.005722769 | 0.005739395 |

## Best trajectory details
581 of 864 commands changed relative to V81; fan 31.09 → 28.78 kWh; chiller 483.53 → 449.41 kWh; discomfort 0.000168280 → 0.000000351; peak 0.5637 → 0.0001 K.

## Next-day and four-day tests (separate from first-864 target)
Adaptive-tail tests use the same public feedback law after the optimized prefix; four-day trials optimize the whole horizon retrospectively. Neither is a claim of actual V81 adaptive continuation.
- V81_original_historical: first864 0.00568927; next288 0.00723043; full1152 0.00607456.
- adaptive_tail_baseline: first864 0.00568927; next288 0.00782361; full1152 0.00622285.
- adaptive_tail_branch: first864 0.00524919; next288 0.00839632; full1152 0.00603597.
- adaptive_tail_best_oracle: first864 0.00520796; next288 0.00845757; full1152 0.00602037.
- adaptive_tail_best_score: first864 0.00520375; next288 0.00841008; full1152 0.00600533.
- adaptive_tail_gradient: first864 0.00522177; next288 0.00840590; full1152 0.00601781.
- adaptive_tail_oracle: first864 0.00525157; next288 0.00843518; full1152 0.00604747.
- round2_tail_latest_zero_discomfort: first864 0.00513826; next288 0.00842912; full1152 0.00596097.
- round2_tail_latest_best: first864 0.00513731; next288 0.00842993; full1152 0.00596047.
- round2_tail_best_score: first864 0.00514107; next288 0.00842954; full1152 0.00596318.
- round2_tail_best_legal: first864 0.00514040; next288 0.00842789; full1152 0.00596227.
- round2_tail_best_oracle: first864 0.00514155; next288 0.00843451; full1152 0.00596479.
- round2_fourday_baseline: first864 0.00522393; next288 0.00654482; full1152 0.00555415.
- round2_fourday_first72: first864 0.00514522; next288 0.00848556; full1152 0.00598031.
- round2_fourday_whole: first864 0.00516056; next288 0.00841323; full1152 0.00597373.
- round2_fourday_pareto_w0.85: first864 0.00520414; next288 0.00656735; full1152 0.00554494.
- round2_fourday_pareto_w1.5: first864 0.00530678; next288 0.00627218; full1152 0.00554813.
- round2_fourday_pareto_w0.35: first864 0.00516132; next288 0.00671615; full1152 0.00555003.
- round2_fourday_pareto_w0.6: first864 0.00518127; next288 0.00664152; full1152 0.00554633.
- round2_fourday_pareto_w1.0: first864 0.00521733; next288 0.00653442; full1152 0.00554660.
- round2_fourday_pareto_w0.15: first864 0.00515321; next288 0.00675412; full1152 0.00555343.
- round2_fourday_mix_first72: first864 0.00513950; next288 0.00676258; full1152 0.00554527.
- round2_fourday_mix_tailonly: first864 0.00513732; next288 0.00676214; full1152 0.00554352.
- round2_fourday_mix_all: first864 0.00515340; next288 0.00667811; full1152 0.00553458.
- round2_fourday_mix: first864 0.00513733; next288 0.01828346; full1152 0.00842386.
Best four-day measured plan: round2_fourday_mix_all, mean 0.005534578; original V81 historical four-day loss 0.006074557.
Best measured four-day plan within 0.000030 of the 72-hour optimum: round2_fourday_mix_all; first72 0.005153402, day4 0.006678106.

## Same-state recovery example (fixed subsequent V81 commands)
The one-step substitution was applied at interval ending Monday 06:15. Cumulative actual loss differences over subsequent intervals quantify delayed recovery; this fixed-command control is not adaptive V81.
- round2_recovery_example_joint, 1 intervals: loss difference -0.00634569; energy 3.3481 → 2.6454 kWh.
- round2_recovery_example_joint, 6 intervals: loss difference +0.00556670; energy 16.9586 → 16.3108 kWh.
- round2_recovery_example_joint, 12 intervals: loss difference +0.00591834; energy 31.5662 → 30.9340 kWh.
- round2_recovery_example_joint, 36 intervals: loss difference +0.01183884; energy 78.6416 → 78.0520 kWh.
- round2_recovery_example_joint, 144 intervals: loss difference +0.05523786; energy 242.4302 → 241.9423 kWh.
- round2_recovery_example_joint, 574 intervals: loss difference +0.05767457; energy 501.4412 → 501.0098 kWh.
- round2_recovery_example_room_only, 1 intervals: loss difference -0.00546084; energy 3.3481 → 2.7434 kWh.
- round2_recovery_example_room_only, 6 intervals: loss difference +0.00176047; energy 16.9586 → 16.3974 kWh.
- round2_recovery_example_room_only, 12 intervals: loss difference +0.00187831; energy 31.5662 → 31.0173 kWh.
- round2_recovery_example_room_only, 36 intervals: loss difference +0.00388651; energy 78.6416 → 78.1261 kWh.
- round2_recovery_example_room_only, 144 intervals: loss difference +0.02709803; energy 242.4302 → 241.9940 kWh.
- round2_recovery_example_room_only, 574 intervals: loss difference +0.02894794; energy 501.4412 → 501.0488 kWh.

## Hypothetical ventilation relaxation (not legal commands or simulator scores)
These diagnostic results vary the imposed room airflow floor in the surrogate only. They are NOT actual controller scores or a proposal to bypass legal equipment constraints.
- floor 0: proxy energy 0.00484824, comfort 0.00000000, max flow constraint violation 0.000619.
- floor 0.025: proxy energy 0.00492826, comfort 0.00000000, max flow constraint violation 0.000550.
- floor 0.05: proxy energy 0.00499861, comfort 0.00000000, max flow constraint violation 0.000351.
- floor 0.075: proxy energy 0.00506143, comfort 0.00000000, max flow constraint violation 0.000056.
- floor 0.1: proxy energy 0.00512670, comfort 0.00000000, max flow constraint violation 0.000261.

## Reproducibility
round2_trajectories.npz stores each completed actual normalized command and seven measured loss/energy/peak columns; ids align with CSV. The command CSV decodes exact named actuator settings for V81 and the best run. Physical room readings archives preserve the delayed decision-time public observations and physical end-of-step room temperatures; hidden occupancy not included in public-reading exports. The previous round artifacts remain unchanged in Library. No repository changes or submission during the experiments. This report was subsequently archived in the research PR.
