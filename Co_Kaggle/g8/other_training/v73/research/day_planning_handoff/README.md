# V73 research wrap-up (26 December 2026)

**Status: research only; no controller qualified for deployment.** The earlier
V73 residual tests remain in `rl/v73`. The current standalone Version 73
notebook now contains the [causal forecast-conditioned readiness planner](../../README.md)
built on V72 and corrected V71. That controller's actual FIT loss is 0.01152931
vs V72 0.01152726 (+0.018%), and strict tail qualification failed. The much
larger 16.33% result below is a separate occupancy-oracle diagnostic, not
inherited by the causal notebook.

## Start here: room-specific planning

| Study | Paired actual simulator result | Limitation |
| --- | --- | --- |
| [One-day occupancy oracle](day_planning/oracle_day/README.md) | 4 FIT buildings, 4-day comparison; lead60 −4.92% loss | Rebound and individual room tails fail |
| [Rolling daily occupancy oracle](day_planning/oracle_rolling/README.md) | 3 planned days in a 5-day comparison; −16.33% loss; all four buildings improve | Perfect same-day future occupancy; strict tail gate fails |
| [Schedule and equipment opportunity audit](day_planning/PLANNING.md) | 126 occupied days, 52.22% scheduled room time vacant, 671 same-day reopenings | Observational support, not causal savings |

**The planning implementation is included:** `day_planning/oracle_rolling/oracle_overlay.py`
contains the fixed-lead target planner and V71 guard layering;
`generate_driver.py`, `pilot.py`, `summarize.py` implement and verify daily
refresh on the paired actual simulator. The one-day version and companion
verification are in `day_planning/oracle_day`. Each study has its locked
protocol, aggregate records and exact source hash manifest. The model uses
current causal temperatures and native thermal estimates, and, for the
research diagnostic only, today's exact 288 five-minute room-count bins. It
sets per-room thermal targets based on time-to-next arrival/reopening; V71's
normal MPC and tank transaction produce legal actuators. It is not a globally
solved 288-step optimization or an RL-trained model. Exact future occupancy is
not available to the competition policy. No oracle input enters the canonical
submission notebook.

### Rolling experiment outcome (compared with exact corrected V71)

| Measure | Native | Rolling lead60 oracle | Change |
|---|---:|---:|---:|
| Equal-case 5-day weighted loss | .01149595160 | .00961906262 | −16.327% |
| Weighted energy | | | −4.061% |
| Weighted carbon | | | −3.044% |
| Weighted discomfort | | | −66.665% |
| Raw modeled total kWh pooled | 3347.46 | 3240.58 | −3.193% |
| Worst occupied deviation during oracle days (K) | 7.088 | .204 | lower |
| Worst occupied deviation over full 5 days (K) | 7.088 | 4.106 | lower |

Cases: Fairbanks01 −11.670%, Phoenix04 −15.759%, Phoenix05 −23.673%,
Singapore07 −22.981%. Actual full five-day mean includes preprefix and native
continuation, not merely the planned days. No new >5 K occupied excursions;
2 native >5 K room ticks disappear. Nevertheless, 109 of 7,302 actual occupied
paired readings have greater absolute discomfort, 17 by >.05 K, 4 by >.1 K,
none by >.5 K, max +.21841 K. No arm passes the registered strict all-room gate.
No new storage fault; no safety certification. Final native rebound increases
loss 5.456% despite aggregate full-window improvements. **No independent or
Kaggle score and no qualifying 10% controller improvement.**

## Other experiments since the original residual-policy PR

- [Recovery timing, SAT, metered resource and tariff audit](context_recovery/START_HERE.md): exact matched FIT continuation, no qualified timing or warmer-SAT intervention; meaningful analysis of gas/electric timing and room recovery.
- [Stable opening-recovery forecasting](recovery_forecast/README.md): nine long development scenarios, whole-climate diagnostic folds; simple calendar/current model ETA MAE 44.65 min; thermal and history models not sufficiently accurate for controller use.
- [Action-conditioned thermal prediction](thermal_transition/README.md): 417,174 complete room targets; HGB residual reduced approximation MAE .02870→.01905 K but cold-climate p90/reheat acceptance failed. Passive actual-off subset improved in all three FIT climates; no final refit or promotion. Binary OOF evaluation models are not distributed in this source-only handoff. Original file identities recorded; regenerate from authorized inputs.

## Resume here (not started)

1. Replace the exact occupancy tape with causal V72 occupancy/recovery forecasts. The historical specialized arrival heads and later current/+60-minute count distribution are distinct; neither is a validated 288-bin daily schedule. Recompute features on each controller arm's own sensor/action history. Do not silently use future labels or interpret low probability as known vacancy.
2. Evaluate lead-time sensitivity and continuous planning under forecast uncertainty; protect current occupied-room comfort with native fallback. Train a room-specific recovery model and explicit multi-step material/air-state dynamics using only known FIT data; validate on fresh whole buildings and climates.
3. Plan across day boundaries, explicitly model thermal inventory and next-opening recoverability. Use exact official E/C/D and shared AHU/plant constraints. The rebound audit did not archive exact slab/tank at every day boundary; deferred thermal work is a hypothesis, not quantified storage debt.
4. First compare to V71 with strict no-worse comfort and energy/carbon on independent trajectories; only then consider a submission. Do not select or tune on earlier opened evaluation panels.

All new studies use known generated FIT, not independent hidden cases. No raw
simulator traces, occupancy tapes, per-step actions/rewards, notebooks or
new binary evaluation checkpoints included. Source and aggregate files are
preserved for reproducible research; actual replays require authorized FIT
inputs and the pinned simulator/notebook. See study README for commands.
