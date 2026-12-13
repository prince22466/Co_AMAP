# P14: minimum cooling with one hour of recovery

Research prototype, not a numbered Kaggle submission. V40/P10 remains the
fallback. The experiment asks whether cooling the whole AHU less, while
opening dampers only where needed, saves more than it costs to recover.

## Why the first prototype never acted

The [initial pilot](results/pilot.json) changed no actions. In a replay of
its Singapore case there were 432 occupied cooling-only dispatches without
reheat after the first scheduled hour. All 432 failed V40's own first-step
reserve check when evaluated independently of the earlier filters. V40
can aim for 296.90 K, while that check required at most 296.88 K. Even a
perfect V40 prediction could therefore block every alternative. Checking the
*unconditioned* terminal estimate against the same limit also treated ongoing
cooling demand as a comfort violation.

## What changed

- **Eligibility.** Use only live observations and estimates. Start from V40
  on an already running, cooling-only AHU. Require a positive finite headcount,
  occupied mode now and in an hour, the first scheduled hour complete, warm
  outside air, no inferred room vacancies on the AHU, no reheat, all current
  estimates in the actual comfort band, and no last measured change above
  0.16 K. Leave arrival, mixed loads, heating and other cases to V40.
- **Minimum airflow for each candidate.** Test V40, ventilation-only (305 K
  setpoint above both estimated mixed temperatures), and six supply setpoints
  from 285.5 to 293 K. Given a free temperature `F`, gain `g`, supply `S`
  and upper target `H`, solve `(F + g a S)/(1 + g a) <= H` for the minimum
  air conductance `a`. Never close a damper below V40, raise fan pressure or
  change recirculation. Reject capacity overflow. V40 puts its own 0.10 K
  reserve inside the comfort band. A replacement must achieve 0.12 K in
  every served room on the changed step, including rooms not known occupied.
- **Recovery.** Roll the first action and 11 subsequent V40 cooling decisions
  at return-air offsets of ±0.4 K. Recompute the load, pressure, dampers and
  fan state at each simulated step, holding weather, loads, gain and schedule
  fixed. Require V40's 0.10 K reserve throughout recovery; reject unmodeled
  heating or reheat. Charge intake and exhaust fan power, chiller electricity
  at COP 3.5, and a final cooling debit for any warmer rooms than V40.
  Choose only savings above 0.02 kW-steps in **both** forecasts. Apply only
  the first command, then replan. No gas-meter signal, tank manipulation,
  future weather, simulator state, or reward enters this decision.
- **Limits.** Commands preserve or increase each V40 damper opening, not a
  guarantee of outdoor air in every building or on fan-off steps. The simulator
  prorates flows at saturation. Reject predicted aggregate flows above 8.5
  m³/s, below the class default 8.67 and all 30 shipped training configs'
  20 m³/s. A smaller hidden cap, a different COP or occupancy schedule, biased
  response estimates and return-air weighting can all change the result.
  The controller is cooling-only, not a whole-plant carbon optimizer.

## Development evidence

[Paired repeat](results/rebalanced.json): three independent controller runs
per scenario, same two days (576 steps), RNG seeds 269411/269412, measured
water temperature used for **accounting only**. All 1,728 P14 notebook
actions matched the local controller exactly. Dispatch counts are per AHU,
not elapsed steps. `modified_steps` in the common evaluator is relative to
the older V23 controller, not V40.

| Scenario | P14 trims | Electricity saved (kWh) | Gas saved (kWh) | Carbon saved (kg) |
|---|---:|---:|---:|---:|
| B4 Phoenix | 185 | 5.802 | 0.025 | 0.613 |
| B5 Atlanta | 369 | 2.668 | 0 | 0.252 |
| B8 Singapore | 0 | 0 | 0 | 0 |

Total simulator energy fell from 1,008.860 to 1,000.365 kWh (0.84%).
Carbon fell from 116.949 to 116.085 simulator kg (0.74%). The one-step
ablation saved only 1.045 kWh of electricity versus 8.470 with recovery.
No ventilation-only action won; the gains came from minimum conditioning.
For Singapore, 257 evaluated dispatches failed the net-cost screen and 235
were excluded before the search. No occupied room's person-degree-hours or
peak violation changed. This does **not** mean all rooms were comfortable:
the aggregate exposure remained 0.2891 person-K·h with a 0.9141 K worst
excursion. Reports list [person-K·h, peak K] by room only for nonzero exposure.

[Isolated simulator check](results/recovery.json): change only the first
winning AHU command, then run V40 on the resulting state. The paired run
starts from the same seed and must match the pre-intervention meter trace.
The numbers below are electricity saved in kWh. Forecast includes the
terminal debit; measured net includes the intervention and 11 recovery steps.

| First intervention | Forecast net | Measured first | Measured net |
|---|---:|---:|---:|
| Phoenix step 345 | 0.13831 | 0.14142 | 0.13569 |
| Atlanta step 301 | 0.07823 | 0.08326 | 0.07952 |

Neither pulse reduced measured room airflow on the intervened step. Neither
changed gas use or occupied exposure over that hour. Singapore never triggered.
Two pulses establish neither universal calibration nor a full-episode gain.

## Transfer check: effectively flat

The [frozen controller](results/transfer.json) also ran with stock metering
on three other building/weather pairs for 864 steps each, simulator seeds
726391/726392. B2 Atlanta and B8 Phoenix tied V40 exactly. B7 Phoenix
selected 10 trims, saving only 0.00505 kWh and 0.000448 simulator kg carbon
in three days. No occupied room's exposure or peak changed. The notebook
matched the local controller on all 2,592 observations. These are other local
windows, not unseen Kaggle buildings. The controller, seed, weather and
meter comparisons do not isolate what caused the weak transfer.

**Do not promote.** Require repeated material kWh and carbon savings with
no worse occupied exposure or peak in any room over full independent
episodes. A next test should vary the fraction of cool rooms already at
their damper floor. When every room needs active cooling, warmer supply
typically requires more fan work and the gain can disappear.

## Reproduce

From the repository root, with the G8 simulator dependencies installed:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p14.test_p14 Co_Kaggle.g8.rl.p10.test_p10
nb=Co_Kaggle/g8/rl/p14/P14-prototype.ipynb
set -- --steps 576 --seed 269411 --case building_train_4/phoenix_8 \
  --case building_train_5/atlanta_6 --case building_train_8/singapore_7
python -m Co_Kaggle.g8.rl.p14.evaluate --out /tmp/p14-rebalanced.json \
  --mode measured-meter --workers 9 --notebook "$nb" "$@"
python -m Co_Kaggle.g8.rl.p14.probe --out /tmp/p14-recovery.json --workers 6 "$@"
python -m Co_Kaggle.g8.rl.p14.evaluate --out /tmp/p14-transfer.json \
  --steps 864 --seed 726391 --mode stock --workers 9 --notebook "$nb" \
  --case building_train_2/atlanta_3 --case building_train_7/phoenix_3 \
  --case building_train_8/phoenix_4
```

All reports require unused output paths. The original pilot used the earlier
controller at commit `4c6b62c`; it should not be regenerated with this revision.
