# V74: using a room's historical first arrival to prepare early

**Evidence boundary:** four known development buildings, 2,592 actual decisions per building per arm; six distinct candidate policies against identical V74 R3. Percentages compare equal-building means under the official local score. This is not a public score, held-out test or demonstration of 10% generalization. Same baseline thermal and tank protection, weather, attendance and initial conditions. Only post-action scoring sees true room occupancy.

| Planner (versus V74 R3) | Total loss | Energy cost | Carbon | Discomfort | Changed actions | Strict tail failures |
|---|---:|---:|---:|---:|---:|---:|
| clock | -0.0012% | -0.0026% | -0.0011% | +0.0018% | 1364 | 79 |
| prefix_mixture | +0.0560% | +0.0655% | +0.0846% | -0.0472% | 1911 | 75 |
| firstroom_glide | -2.0374% | +0.0736% | +0.0325% | -12.4556% | 2058 | 34 |
| firstroom_event | -2.0375% | +0.0736% | +0.0325% | -12.4558% | 2058 | 34 |
| firstroom_recovery_deadline | -3.1805% | +0.0731% | +0.0283% | -19.2910% | 2066 | 29 |
| early_heat_deferral | -2.0375% | +0.0736% | +0.0325% | -12.4558% | 2058 | 34 |

## What changed

The learned V72 occupancy observer and its original frozen weights did not change. The new planner recomputes a distribution over each room's count for each remaining five-minute interval using up to ten prior matching completed days and the currently observed prefix. It does **not** substitute the true future schedule. Each room retains its fallback. A 13-bin receding horizon converts forecasted occupancy and thermal deficits to legal preconditioning requests. The explicit room-first CDF version also compares a plausible first-arrival time to the estimated heating/cooling time from the actual tank, AHU and adaptive thermal model. A lower-ranked room is never denied its native protection merely because another room ranks higher. [Protocol](PROTOCOL.md).

Clock-only coasting and within-day count-conditioned return/closure planning did not qualify. The useful change was starting protective recovery before public headcount arrived. The event-aligned ranking floor by itself hardly changed the first protective plan. Using each room's own first-arrival curve **together with its estimated time to recover** made a measurable difference rather than simply changing target scores.

Compared with the event-priority parent, the explicit CDF × physical ETA arm changed 1,921 actions and its mean loss shifted -1.1668%, energy -0.0006%, carbon -0.0042% and discomfort -7.8077%. [Direct ablation](incremental_results.json).

## Forecast check and cold start

Nine previously used development buildings, 21 days each: the 15-minute-ahead forecasts scored at 297 supported five-minute observations during the first quarter-hour of building occupancy (not 297 independent events). Prefix matching reduced mean absolute room-count error from 0.3998 to 0.3437 and Brier score from 0.1609 to 0.1497 versus the clock-only prior. Among singleton observations, top-room accuracy rose from 41.0% to 49.2%, far too uncertain for a single-room whitelist. At 60 minutes occupancy Brier still improved, but count MAE worsened (0.3998 to 0.4160). Do not assume improvement in same-day reopening count prediction. [Horizons and denominators](forecast_nine_cases_21days.json).

The three-complete-matching-day gate leaves a hard reachability limit in a nine-day run: even removing **all** discomfort after the first causal forecast could lower baseline total loss only 8.913% with unchanged resource terms. A 10% target on this panel therefore requires earlier cold-start planning and/or reductions in billed resources. [Calculation](cold_start_budget.json).

## Verification and reproduction

Actuator comparisons use final commands, not proposed targets; changed actions include downstream state differences. The official simulator checks emitted legal action, selected actor history, exact per-step actual headcount and score-interval alignment, tank transactions and full-room outcomes. [Control results](control_results.json) reports strict failures and material crossings separately, including opening and reopening metrics. A passing model unit test is not a score improvement.

1. Rebuild the exact V74 joint round-3 parent. SHA-256 must be 9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee.
2. Run python portable_build.py JOINT.ipynb deadline_room_policy.py candidate.ipynb; match [variant hashes](variant_pins.json). Run python first_arrival_tests.py from this directory.
3. Run the existing V74 joint R3 benchmark.py for each of the four cases tr-count01/04/05/07, using --notebook candidate.ipynb --pin PIN --arm v74 and the same simulator checkout, exact V71 and V72 notebooks, model archive and FIT index used by the parent. Never feed saved evaluation traces to the controller. No hidden or held-out claims and no competition submissions.
4. For the forecast audit, forecast_fit.py --help describes input paths to the previously verified original V72 posterior caches and matching evaluation archive. The private raw training/replay files are intentionally not included. cold_start_analysis.py rechecks the official score components on locally available paired traces.
