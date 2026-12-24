# Paired training data

`pairs.jsonl` is the input, not a list of hypothetical configurations. One row
is one actual simulator intervention: the full V68 gateway emits a different
first action in one air handler, then follows its unmodified policy. The other
arm follows V68 throughout. Samples are from the contest's **training**
simulator, not private or leaderboard evaluations.

## Provenance and validity

- Source revision: [V68 notebook on the capture commit](https://github.com/prince22466/Co_AMAP/blob/dcde8b1401ed4f2089d5afff256dc84ca5e40df3/Co_Kaggle/g8/submissions/submission-nb%20-%20Version%2068.ipynb).
  Notebook SHA-256 `88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e`.
- Extracted from the December 23 cooling screen (`cooling_readout.json`,
  SHA-256 `7fc89d8b7082391cac4110cec160ccdf869f838e326ff28ee43195fe8edc0bd0`).
  Cases and dates from `cooling_panel.txt`
  (`25975c02607b14f04c3360f22eeff1873ee9c8658df3ae7b3d8db511b5c9bfb4`).
  Retained original train/hold split and **all 64** pairs, no outcome filter.
  Replaced archive's x/y field names per the schema below and omitted the older
  neighbor model's predictions. No synthetic labels or simulator inputs shipped.
- During normal, non-emergency cooling MPC, consider a finite alternative SAT
  with a different setpoint and command; select the nearest, alternating higher
  and lower requests when feasible. Collect up to eight pairs per scenario-day,
  at least eight ticks apart. Compare to the action V68 would actually execute,
  not just the first candidate in its list. Interventions do not expand the
  original candidate grid. SAT changes also alter airflow and possibly reheat.
- The capture harness forks at decision time from the same simulator/controller
  state, restores Python/NumPy/Numba RNG states, and checks original-action fork
  parity against the unbranched trajectory (actions, observations, per-room
  occupancy and outcomes). For changed actions it requires identical occupancy
  traces and a distinct first gateway command. The archived sampler queried
  reward info again after each step and checked that the weighted component
  sum matched the returned reward. Equality of paired trajectories in that
  instrumented harness is not proof of parity with every uninstrumented
  simulator internal. The prospective collector instead captures the reward
  from the native step without repeating the query. Timestamp overrides are applied to
  the actual Gin input and checked at reset. Data from one decision is not an
  independent building. The 4 h windows overlap.
- Four train layout/weather-strip pairs: 1/phoenix_5, 2/singapore_1, 4/atlanta_5,
  7/denver_5. Four held-out pairs: 5/singapore_4, 5/phoenix_1, 8/atlanta_1,
  8/denver_6. Layout IDs and weather-strip IDs are disjoint between splits; climate
  cities repeat. Distinct weather strips within a city may use the same physical station. Holdout results had already been studied, **not a blind test**.
  Do not tune against these scenarios or interpret them as all-climate evidence.

## Schema

`case, layout, weather, date, tick, split` are metadata used for split auditing
and equal-case weighting, not predictor inputs. New captures should also include `reset_at` (exact
reset date and time) for auditing overlap in same-city weather intervals;
the historical archive only records the reset date, so validation allows any
reset time on that day and rejects potentially overlapping exposures.
`incumbent, challenger` name
the two actual templates. `load` is cool-only in this sample. For each
of the seven entries in `x` the expression below is clipped to [-8, 8]:

| Position | Decision-time feature |
|---|---|
| 0 | (outdoor temperature in K − 290)/10 |
| 1 | (upper actual comfort bound − hottest current room temperature)/2 |
| 2 | mean(no-HVAC next temperature estimate − current temperature)/0.1 |
| 3 | log1p(cooling demand magnitude)/0.7 |
| 4 | (challenger SAT setpoint − incumbent SAT setpoint)/3 |
| 5 | (challenger modeled supply − incumbent modeled supply)/3, each supply = min(requested SAT, recirculation × return temp + fresh fraction × outdoor temp) |
| 6 | log(max(0.1, challenger total modeled airflow heat capacity)/max(0.1, incumbent total modeled airflow heat capacity))/0.5 |

The estimator also derives one indicator, whether the incumbent is a SAT-grid
candidate. Controller estimates above are available before issuing the action;
next reward, future observed temperature/occupancy/weather, future bill, and
the simulation case ID do not enter the predictor.

`adv_10, adv_48` each contain **[weighted energy cost, weighted carbon,
weighted discomfort]**. For horizon h (five-minute ticks) and component j,
`adv_h[j] = (sum(challenger_j) − sum(V68_j)) / max(1e-12, sum(all V68 components))`
over that same horizon. Lower is better, −0.01 means savings equal to 1% of
the **baseline's total weighted loss**, not 1% of that component. Outcomes
use the simulator's actual normalized reward components, already weighted.
`cold_steps_delta_48, hot_steps_delta_48` count differences in occupied-room
steps beyond the band. These are evaluation columns only. Physical kWh and kg
are **not** contained in the historical rows; do not infer them from these costs.

`opening_audit.json` is a separate four-case follow-through, selected using
four-hour outcomes (two winners and their matched nonwinners). Both apparent
winners lost their joint qualification by the following opening. It is not
a random test, a training set or an estimate of success probability.
Here `first_delta` and `last_delta` are **unnormalized differences of summed
weighted losses** followed by signed cold/hot room-step differences;
`last_baseline` is the corresponding baseline sums. The horizon varies by
intervention time. Never concatenate this file with `pairs.jsonl`.

The original archived summary and dated case list are retained under
[archive/](archive/). Reproduce and verify the row extraction with
`python data/extract_archive.py --check` from the directory above.
This is a provenance check of the archived aggregates, not an independent
replay of their omitted step-level trajectories.
