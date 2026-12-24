# Expand the value-model training campaign

The initial model uses the cooling-SAT candidate family only. It is an
experimental value estimator for a different action under a fixed V68
continuation, not a learned replacement of the full MPC.

## Proposed next dataset (not executed)

The shipped scenarios form six layouts by five weather cities. Start a new,
prospectively locked campaign (do not mix the exploratory archive into the
test protocol). For example:

| Cohort | Layouts | Weather cities | Shipped scenarios |
|---|---|---|---:|
| Fit | 1, 2, 4, 7 | Atlanta, Denver, Phoenix | 12 |
| Known layout, unseen city | 1, 2, 4, 7 | Fairbanks, Singapore | 8 |
| Unseen layout, known city | 5, 8 | Atlanta, Denver, Phoenix | 6 |
| Unseen layout and city | 5, 8 | Fairbanks, Singapore | 4 |

This is a proposed grouping, not a claim that the 30 scenarios provide
30 statistically independent weather observations. The same city can use the
same underlying weather series. Check actual reset and label intervals for
overlap, reserve nonoverlapping date blocks within cities, and record any
failed or no-op scenarios rather than selecting replacements by their scores.
The actual competition hidden layouts/weather are not available. For a known
building, test a new weather period with a **fresh** controller state; test
online adaptation separately as a pre-registered follow-up.

## Data needed per decision

- Decision context: causal observations, prior action/history, estimated
  room gains/memory and no-HVAC drift, comfort margins, outdoor climate,
  occupancy/schedule context, tariff, tank and total AHU demands; building
  quantities that transfer across layouts (zone areas, counts, aggregate
  thermal response). Do not use a building ID or weather ID as model inputs.
- Feasible candidate: actual delivered control command vector, incumbent
  vector, candidate family, room airflow/valve summaries, both V68 forecast
  corners and validity masks. Include sufficient variation in all candidate
  families; the current collector implements only normal cooling SAT.
- Targets: actual five-minute first-action intervention followed by V68;
  paired weighted component deltas at 50 minutes, four hours, and through
  the next measured occupied opening. Save physical electric/gas kWh
  separately. Add worst occupied-room temperature deviation and reopening-
  hour room-step counts before claiming a rebound safety gate.
- No-op controls: 100% exact baseline replay parity, same exogenous path,
  distinct emitted first action for each labeled action comparison.

Use a separate validation block from the fit cohorts for model size and
uncertainty threshold choices. Keep final test groups untouched. Begin with
ridge, then test a compact nonlinear network only when larger data and a
material counterfactual opportunity screen support it. Train separate outputs
for cost, carbon, and discomfort; compare against zero advantage and simple
physics or nearest-neighbor baselines. Do not select a model by prediction
error alone: compare actual admissible choices and actual paired episodes.

## Deployment sequence

1. Offline estimator, no control changes.
2. Frozen shadow ranking with original V68 candidate set and constraints.
3. Opt-in bounded challenger, with V68 exact fallback and fail-closed support
   screening, only after the offline and next-opening gates pass.
4. Paired 8,640-step episodes on locked known/unseen cohorts. Require lower
   measured energy cost, carbon and summed physical kWh, no increased
   discomfort or safety/reopening regression, and actual changed actions.

A trained critic that never chooses a better action cannot improve the score.
Only after a value model is shown useful should a separate actor learn to
propose alternatives or iterative RL change the continuation policy.
