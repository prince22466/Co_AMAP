# P24: historical building similarity + online adaptation

**Research candidate.** Promotion requires at least 15% lower paired loss than
P20, lower weighted energy and weighted carbon separately, and no increase in
weighted discomfort. Apply all four comparisons to the full building-disjoint
panel. A diagnostic prefix does not satisfy the gate. There is no public
Kaggle result for this policy.

**Latest experiment:** [staged room-temperature forecasting and selective
early recovery](research/early_recovery/). The best new local arm was 1.72%
below P20 on the two Fairbanks development cases, not the 15% target. The
arm is research-only; its stored-heat deficit and later discomfort rebound
are unresolved. Neither this arm nor the offline evaluator is loaded by P24.

## How it works

```text
Historical training observations             Unseen building's gateway metadata
            |                                             |
  Fit one donor record per building            Build geometry/HVAC fingerprint
            |                                             |
            +--------> nearest eligible neighbors <-------+
                                  |
                     shrink estimates toward P23
                                  |
                   initialize each zone's P23 observer
                                  |
 Sensor history ---> update thermal response and forecast weights
                                  |
                 P23 comfort guards and HVAC dispatch
```

- **Offline:** `fit_prior.py` replays explicitly selected training scenarios and records their thermal estimates, not their rewards or best validation scores. The fingerprint uses gateway-visible layout, zone count and HVAC topology. It does not use a building label, weather-station ID, or future observations at run time.
- **At reset:** `prior.py` excludes the target layout and any evaluation-excluded building IDs, then uses distance, sample support and neighbor agreement to shrink the historical gain, thermal lag, heat exchange and model weights toward P23's cold-start estimates. Missing metadata or no acceptable neighbor leaves P23 unchanged.
- **At each step:** `model.py` uses the existing P23 temperature and equipment observer. The historical contribution to forecast-model odds fades on informative comparisons; the physical parameter estimates update from local data. P23's action bounds, comfort safeguards and dispatcher are retained. This is system identification and predictive control, not a learned RL actor.

## How to load it

`from Co_Kaggle.g8.rl.p24.checkpoint import load_policy`

Call `load_policy()` once per episode. It loads the packaged
[`donor_bank.json`](donor_bank.json) without requiring a target building ID.
Use `load_policy(transfer_prior=False)` for the P23-equivalent ablation.
The packaged bank comes from four 432-step cold-weather replays on training
buildings 1, 2, 4 and 7 (occupancy seed 384271; convection seed 384272).
That is one Fairbanks replay per building, not a climate-general fit.

## How to evaluate

Run from the repo root in the existing Smart Buildings simulator environment:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest discover -s Co_Kaggle/g8/rl/p24 -t .
python -m Co_Kaggle.g8.rl.p24.fit_prior --out /tmp/p24-donors.json \
  --case building_train_1/fairbanks_1 --case building_train_2/fairbanks_2 \
  --case building_train_4/fairbanks_4 --case building_train_7/fairbanks_7
python -m Co_Kaggle.g8.rl.p24.benchmark \
  --prior-bank /tmp/p24-donors.json --out /tmp/p24-gate --require-target
# If interrupted, rerun the same command with --resume.
```

Compare P20, P23 and P24 under identical parameters and occupancy/convection draws. Report the first three hours from reset and the first three occupied hours separately: reset can occur on a weekend with zero discomfort. The full score uses exactly 8,640 steps and equal building weights, with seed and building breakdowns. Energy and carbon are scored components, not raw kWh or kg. The historical P23 transfer pilot is a diagnostic; its 432 steps on two buildings are not promotion evidence.

The fixed P24 evaluation split excludes buildings 5, 8, 0500 and 0501 from donor fitting. It is not a new secret test: earlier controller versions used some of these scenarios in development. Do not select P24 variants on this panel or replace the P20 comparator with P23. The no-prior ablation isolates the historical initialization from online updates that P23 already performs.

## Four-building pilot: hold the draft

[Paired pilot receipt](results/paired_pilot_432.json): four buildings excluded
from donor fitting, 432 steps per case, occupancy seed 184271 and convection
seed 184272. The prior activated on all four buildings.

| Controller | Mean loss | Reduction vs P20 |
| --- | ---: | ---: |
| P20 | 0.00476420 | reference |
| P23 | 0.00462339 | 2.96% |
| P24 | 0.00462623 | 2.90% |

P24 was 0.061% worse than P23. The first three hours from reset gave identical
scores; discomfort was zero. In the first three occupied hours, mean normalized
discomfort was 3.00% higher than P23 (0.00182718 vs 0.00177403). Over the full
432-step prefix, weighted comfort loss rose 2.47%, energy rose 0.039%, and
carbon fell 0.010% relative to P23. These small changes are from one seed
pair and do not establish general effects. The 8,640-step promotion gate
was not run: this candidate does not justify promotion on the pilot evidence.

## Does similarity predict the thermal parameters?

A four-donor leave-one-building-out check gives mean scaled error 0.05508
for the P23 defaults, 0.05513 for an equally weighted donor average with the
same shrinkage, and 0.05487 for distance-based weighting. The score is mean
absolute error across the four fitted parameters, each divided by its
allowed range. The target is the held-out donor's fitted parameter vector,
not ground-truth physics or simulated control loss. The small gap on four
cold-weather donors is not strong evidence that the fingerprint predicts
those parameters well. A larger archive with weather and load diversity is
the next check before increasing the prior's strength.

## Remaining energy and carbon headroom

On the historical four-building pilot, the new 15% target corresponds to a
paired mean loss of 0.00404957. P24 was at 0.00462623. Holding that P24
discomfort fixed, energy plus carbon would need to fall a further **12.73%**
on this panel. That is a diagnostic scale check, not a goal computed from
the unrun full benchmark. The new gate also requires that each of those two
components fall individually versus P20.

The following earlier records were made under the original 20% brief and
remain unchanged for reproducibility.

### Earlier baseline comparisons

The [archived paired P20/P23 trials](../p23/paired.json) are a useful scale check.
On the four 432-step transfer cases, P20 averaged 0.00310587, including 0.00026832
discomfort. Eliminating that component entirely would save only 8.64% of total
loss; to hit 20%, energy plus carbon would still have to fall by at least 12.44%.
On the original four development cases the analogous figures are 2.87% and
17.64%. These figures describe the archived runs, not the new P24 panel and
not a bound on what a better controller can save in energy.

The [fresh P20/P23 rerun](results/fresh_p20_p23_transfer_432.json) on the same
two generated buildings confirms the gap: P23 was 6.62% lower in total loss
and 84.66% lower in discomfort than P20, while energy and carbon rose 0.89%
and 0.67%, respectively. This is a comparator check, not a P24 result.

### Rejected heating experiment

Separately, a 432-step stock-simulator test on building 8/Fairbanks 8, paired at
seed 184271, lowered the hot-water target under guarded low-load conditions.
Against P23 it cut gas consumption from 1,016.45 to 916.27 kWh and loss from
0.01043817 to 0.01021802, but discomfort rose from 0.00008808 to 0.00083953.
In the paired measured-tank-meter sensitivity run, actions and discomfort
were unchanged from their stock counterparts, but the variant's loss rose
7.74% vs P23 and gas rose 0.50%. The apparent stock gas saving was therefore
not robust to the accounting assumption. The diagnostic change is **not
included**. See [the four receipts](results/rejected_water_reset.json).
A follow-up should test a heat/coast schedule with both meters while preserving
comfort rather than relying on a lower commanded temperature alone.

A separate 432-step [heat/coast probe](results/development_heat_coast.json)
on donor building 7/Fairbanks 7, with the same seed pair, screened one
heating pulse followed by one to three coast steps. Its comfort guard never
accepted an intervention, so loss and gas were identical to P23. This is a
no-action result for that case, not evidence that batching cannot work.

## Development energy screens under the 15% brief

These are 432-step screens on donor/development buildings. None of the
tested variants is in the P24 controller. The scored energy quantity is
normalized **cost**; the benchmark also reports simulator-accounted kWh
by equipment so a cost change is not mistaken for less energy use.

- **Target-preserving airflow and reheat allocation:** On Fairbanks 7,
  the variant reduced total loss **1.58% vs P20**, with lower discomfort,
  weighted energy (−1.39%) and carbon (−0.90%). Modeled electricity fell
  4.34% and modeled gas fell 0.87%. The incremental loss gain versus P23
  was only **0.27%**, including under measured-tank metering. It changed
  no actions on Phoenix 5, where weighted energy and carbon remained above
  P20. [Stock and measured-meter rows](results/energy_allocation_development_432.json).
- **Cooling supply-air breakpoints:** On Phoenix 5, extra physically defined
  supply-air choices did not change P24's score or modeled kWh. This
  candidate did not address emergency-dispatch regimes. The higher
  emergency-branch count is not itself proof of wasted energy. A separate
  guarded emergency-only probe also made no changes: all 306 otherwise
  eligible dispatches failed the predicted-power screening threshold.
  [Matched rows](results/cooling_breakpoints_development_432.json).
- **Guarded later recovery:** On Fairbanks 7, none of 18 recovery proposals
  had enough conservative margin for a five-minute delay. The variant
  exactly tied P23. Idle and pre-recovery together represented 15.62% of
  P20's loss; reaching the overall target from those phases alone would
  require removing about 96% of those direct costs before any later
  recovery. [Phase-level rows](results/schedule_development_432.json).

The small allocation win is worth retaining as evidence, not promoting.
The [offline vacancy allocation diagnostic](results/vacancy_headroom_development_432.json)
identifies a larger opportunity on Fairbanks 7. After the first occupied hour,
P20 delivered **202.80 of 356.80 kWh of VAV reheat (56.84%)** to rooms that were
empty at the time, alongside **46.39%** of air volume. P23's corresponding
reheat share was 57.04%. In the first occupied hour the P20 empty-room share
was 88.85%, but many rooms were still awaiting arrivals. These figures are
where energy went, not what could safely be saved. Some preheat is necessary,
zone temperatures interact, and running airflow has a floor. A controller
must infer persistent vacancy causally; true occupancy is for offline
measurement only, not a policy input.

A first causal vacancy test granted one narrow 0.35 K setback for six
room-steps after a uniquely identified departure. It changed no measured
loss component or energy total. The detector was too conservative to reach
the headroom seen in the allocation audit. Before widening the setback,
test whether the controller can identify more persistent vacant room-steps
at an acceptably low false-vacancy rate on diverse development cases.

### Can perfect vacancy labels close the gap?

A deliberately nondeployable [oracle test](results/vacancy_oracle_development_432.json)
allowed 0.35, 1 or 2 K of extra setback in rooms known to be empty after
arrivals on the same Fairbanks 7 development replay. Occupancy traces were
identical across arms. The best tested setting, 2 K, reduced loss **2.61%
vs P20** and **1.31% vs P23**. It also reduced discomfort, weighted energy
and carbon, but used only 8.38 kWh less gas than P23. The 0.35 K setting
regressed. Perfect labels did not make this schedule/setback strategy a
15% result; this is not a bound on all possible use of occupancy.

Two independent checks explain why detecting vacancy more aggressively is
unlikely to fix this arm by itself. The [causal feature replay](results/vacancy_filter_development_432.json)
localized 24 of 27 known single departures across Fairbanks 2 and 7, but
tracking vacancy for the next 15 minutes was much less reliable in the
first occupied hour. The more aggressive filter achieved about 70%
precision on both cases. The strict short lease found eight correct
room-steps and no coil heat to trim. This is classification on fixed
trajectories, not closed-loop savings.

A [direct airflow/reheat trim](results/recoverable_trim_development_432.json)
preserved commanded airflow for other rooms. The causal matcher had no
feasible trims; a separate nondeployable lagged-label arm saved 0.98% modeled
gas versus P23 but increased discomfort and total loss. Neither is included.
Keeping the occupied temperature floor even for that lagged-label arm left
seven trims out of 1,203 candidate room-steps and reduced loss only 0.02%
versus P23. The thermal safety constraint, not just label quality, was
binding on this replay.

### Can warmer cases save by increasing recirculation?

In a [frozen P20 replay](results/warm_replay_development_432.json), all 1,899
compressor-active AHU steps across Phoenix 5 and Singapore 1 were already
at the allowed recirculation maximum. At fixed airflow and commanded
supply temperature, a recirculation-only search saved effectively zero.
Switching the return-air accounting from area to airflow weighting changed
computed chiller consumption by less than 0.3% on the same commands;
that is an accounting sensitivity, not a control gain. Change actual
air delivery or compressor duty to test a material warm-climate saving.

## Short-horizon planning probes

The [reproducible prototypes](research/short_horizon/) are separate from
the deployable P24 actor. The cold prototype performs a five-step search
over run, coast, and bounded heating-pulse sequences **within each AHU**;
shared water control remains P23. The warm prototype searches short
pre-cool/coast sequences within each AHU. Neither is the final planned
building-wide optimizer.

- **Fairbanks 7, 720 paired steps:** P20 loss 0.00562864, P23 0.00557607,
  short-horizon planner 0.00557607. All 320 screened AHU opportunities
  fell back to P23; the 312-step follow-through was identical. With no
  interventions, this does not establish rebound safety.
  [Matched replay](results/paired_planner_rebound_development_720.json).
- **Why heating failed:** In 80 frozen decision states, the initial modeled
  beam found 23 terminal-safe ways to run fewer ticks, and 10 also reduced
  modeled expense by at least 3.5%, but none reduced modeled carbon. A wider
  beam found 69 lower-runtime options and still no carbon reduction.
  The best wider option for carbon was still **0.95% higher**; less fan
  electricity was traded for gas. This was an offline model ablation, not
  observed consumption. [Rejection audit](results/heating_beam_rejection_development.json).
- **Forecast risk:** A chronological fit/calibration/test split within one
  864-step Fairbanks development trace gave active-room 95th-percentile
  errors of **0.125/0.306/0.616 K** at 1/3/6 steps using the P23-style model.
  One-sided guard sizes of 0.048/0.133/0.387 K covered roughly 98–99% on the
  final day. This is measured on the logged command path, not a guarantee
  for new actions or buildings. The prototype's ±0.025 K drift corners are
  illustrative, not calibrated safety margins.
  [Calibration receipt](results/thermal_forecast_development_864.json).
- **Heating headroom:** Measured VAV coil duty was 602.45 kWh on the
  432-step cold replay, 410.66 kWh net to rooms and 191.79 kWh offsetting
  cold supply air. At the observed airflow and runtime, 179.45 kWh of
  the supply-air load was minimum outside-air mixing. With the same room
  heat and AHU runtime, optimistic
  reallocation could shave only about 0.21% of coil heat. An optimistic
  scheduling LP that can use instantaneous room/slab energy storage
  found **6.6–6.8%** coil savings with a ±0.5 K-equivalent buffer and
  zero energy debt every 60–90 minutes. Those are relaxed model results,
  not measured gas, cost, comfort, or a bound on all possible controllers.
  [Same-service audit](results/frozen_service_headroom_development.json),
  [timing relaxation](results/heating_thermal_buffer_development.json).
- **Phoenix 5, 456 paired steps:** P20 loss 0.00938783, P23/timing
  0.00931141. The warm prototype changed no commands. In the initial
  breakdown every one of 2,730 alternative forecasts violated the
  upper temperature guard by its third step; none reached a pressure or
  flow limit. Solving backward for the necessary pre-cool produced 32
  alternatives within the modeled temperature/flow bounds, but none
  offered sufficient modeled savings. Neither changed any commands.
  [Matched replay](results/paired_warm_timing_development_456.json).

**Decision:** Do not merge either short-horizon prototype as P24. To find
a larger win, design for less net heating/cooling demand or more efficient
delivery, not just fewer fan-on ticks. Before enlarging the beam or
training a policy, require a development-only reference plan to show
both cost and carbon savings with realistic forecast uncertainty and with
terminal heat debt repaid.

## Centralized shared-plant test

The [reproduction code](research/shared_plant/) searches four five-minute
steps jointly across all four Fairbanks 7 air handlers, with one shared
pump, measured-water reheat feasibility, P23 water setpoint unchanged,
and a terminal heat-debt check. The candidate must save at least 2%
modeled gas and 1% each in modeled cost and carbon before it can change an
action. These are screening thresholds, not the 15% promotion gate.

The [720-step matched development replay](results/paired_shared_plant_development_720.json)
screened 106 of 120 intervention-window ticks. It checked **381,765**
joint alternatives with a different first action. All failed the modeled
gas threshold in this pruned search. No action changed. The loss was
**0.00557607**, exactly P23 and **0.93%** below P20 (0.00562864). Modeled
gas (1,187.95 kWh), electrical energy (31.74 kWh), delivered VAV reheat
(1,146.61 kWh), tank temperature and terminal thermal-inventory receipts
were also identical to P23. No-op parity does not verify rebound safety
for any actual intervention. No full held-out run was started.

A separate [432-step heat-balance audit](results/shared_plant_live_b7.json)
explains the narrow opportunity: of 633.47 kWh of modeled gas, 602.45 went
to the coils, 13.60 to tank-shell loss and 17.42 raised tank temperature.
With the same coil heat, the [720-step pump audit](results/water_headroom_b7.json)
could save only 0.0086 kWh of electricity. A [hydronic audit](results/shared_plant_b7.json)
also found that a flat 330 K supply at the same duties would require more
than the simulator's allowed 20 bar on three high-demand steps. The first
occupied hour added 118.45 kWh to the walls, air and slab; delaying that
recovery is not equivalent to removing the load.

On the same development trajectory, the [thermal reserve screen](results/whole_building_reserve.json)
found no all-four-AHU five-minute coast in 283 heating origins without
crossing the occupied temperature floor. Thirty origins allowed one AHU
to coast under the guard, but none passed the subsequent recovery screen.
A [fixed-room-service mixing audit](results/fixed_room_mixing_headroom.json)
also found no material same-flow opportunity after enforcing each room's
coil feasibility. These finite diagnostics do not establish that no
control policy can improve; they rule out these ways of reshuffling the
same heat demand as plausible routes to a 15% improvement.

## Room-demand reduction probes

[Reproduction code](research/room_demand/) keeps experimental actions
outside the P24 actor. The [720-step cold pair](results/paired_room_demand_development_720.json)
screened 2,932 candidate room-steps across Fairbanks 7 and 2, with no
action passing the comfort and recovery constraints. The separate
recovery-debit variant on Fairbanks 7 also made no changes. P23 and the
strict candidate averaged **0.01444589** versus P20 **0.01468514**
(**1.63%** lower, already present in P23). Gas, delivered coil heat and
terminal inventory matched P23. No comfort or rebound claim follows for
untested changed actions.

- **Actual cold-air and heat accounting:** A frozen-state physical
  calculation with unchanged airflow and SAT found 56.37/133.42 kWh
  of apparent coil-trim headroom on Fairbanks 7/2 at zero added comfort
  margin, but only 7.83/21.15 kWh after an idealized same-energy storage
  repayment. Most initial savings were colder rooms and materials, not
  avoided load. The 720-step score gap, if paid by gas alone during the
  intervention while comfort and electricity are held fixed, takes at
  least **178/1,540 kWh** of gas reductions. None of these calculations
  is a bound on a different trajectory or a realized saving.
  [B7 audit](results/frozen_overshoot_b7.json),
  [B2 audit](results/frozen_overshoot_b2.json),
  [score conversion](results/reverse_demand_active_window_b7_b2.json).
- **Morning heat and mixed load:** The [624-step morning ceiling pair](results/paired_morning_ceiling_development_624.json)
  changed no actions versus its equally instrumented control. A boiler
  sensor read mutated simulator state, so the absolute energy and tank
  measurements from that pair are not comparable to clean runs. The clean
  B2 trace had four rooms below 292 K at first
  scheduled occupancy on the development trace, despite no room exceeding
  295.1 K during preheat. In the [mixed-load audit](results/mixed_load_demand_development_432.json),
  B2 used zero compressor kWh and B7 had only 0.105 kWh of coil headroom
  from resolving actual overlap while preserving room heat and outdoor
  air. Cold-air cooling elsewhere was not evidence of avoidable mechanical
  cooling or grounds to reduce mandatory ventilation.
- **Warm room load:** The [Phoenix 5 and Singapore 1 demand trims](results/paired_warm_demand_development_456.json)
  both exactly matched P23 in 456-step paired replays. Only 4 of 13,760
  room-steps passed the initial headroom check and no trim was applied.
  Both control traces recorded zero physical VAV reheat. Reducing chiller
  work remains necessary for meaningful warm-side savings on these cases.

No demand reduction variant was promoted. The 15% gate was not tested on
the full panel. Selective room recovery is a different hypothesis from
clipping heat in rooms already near comfort; it needs separate evidence.

One [clean 432-step B2 selective-recovery follow-up](results/selective_recovery_development_432.json)
tested moving the start earlier only for rooms forecast to miss comfort.
It evaluated four early slots and selected no rooms. Loss, all three
components, heat meters and final room temperatures matched P23. The
trigger assumed a fixed nominal peak heating rate: it projected the
coldest room would warm to about 300 K by occupancy, but the observed
temperature was 287.37 K. That rejects this trigger, not earlier recovery
as a strategy. A next test needs a causal forecast of **delivered staged
heating** with capacity changing as the room warms, rather than a fixed
peak-rate extrapolation.
