# Value model contract and isolated evaluation

**Scope:** learn the action-value decision around V68's `_rollout_score()`, not
the entire HVAC controller. This specification distinguishes the implemented
pilot from the proposed full critic. It does not declare any trained model
accepted or change the submitted notebook.

## 1. Boundary of the model

```text
Legal observation, history, metadata
        |
V68 thermal state / adaptive parameters
        |
_build_candidates() -> feasible candidate set A(s)
        |
_advance() + _rollout_score() -> original simulated scores and constraints
        |
Original V68 selected action a0 + feasible challenger a
        |
Learned critic: f(s, a0, a, H) -> predicted component cost differences
        |
Original safety checks, uncertainty/benefit gate, V68 fallback
        |
Execute one five-minute building command; repeat
```

The learned model estimates the relative consequence of **one alternative
first action** versus the action V68 would actually emit, followed by
unchanged V68 on both branches. It does not predict new actions or room
temperatures, and it cannot fix an absent candidate or a defective actuator
command. The reference `a0` is the action after the original physics ranking
and minimum-gain gate, not necessarily candidate 0 (P10).

For the present research, inference is shadow-only. A later opt-in ranker
may choose only a candidate initially admissible under the original
constraint and emergency logic. No model output overrides physical limits.

## 2. Inputs: what is known at decision time

### Implemented pilot (fixed 8-element vector)

| Field | Exact stored/derived representation |
|---|---|
| Outdoor temperature | (outdoor K - 290) / 10 |
| Hot-room margin | (upper actual comfort bound - hottest room K) / 2 |
| No-HVAC drift | Mean (idle prediction - current room K) / 0.1 |
| Cooling demand | log1p(cooling demand magnitude) / 0.7 |
| Requested SAT change | (challenger - incumbent target K) / 3 |
| Modeled supply change | (challenger - incumbent delivered supply K) / 3 |
| Airflow change | log(max(0.1, challenger total modeled airflow heat capacity) / max(0.1, incumbent total modeled airflow heat capacity)) / 0.5 |
| Incumbent family | 1 if SAT-grid candidate, else 0 |

Seven numeric features are clipped to [-8, 8]; training-only scaling follows.
The pilot takes one normal cooling-SAT contrast and has no separate
building-ID or city-ID predictor. Context comes from the actual current
state and action deltas. Known/new building and weather identifiers are
used to audit splits and evaluate transfer, not as inference inputs.

### Proposed general critic (not yet implemented)

A richer variable-layout interface should be explicitly versioned:

| Input group | Contents |
|---|---|
| Building metadata | Room areas, envelope/floor-plan summaries, room-to-AHU mapping, equipment limits, AHU/room counts; masks for variable device counts. |
| Causal thermal state | Current and historical temperatures, comfort bounds, learned gain, memory, no-HVAC forecast, uncertainty, slab/tank estimates where available. |
| Weather/operating context | Current outdoor temperature and observed recent weather, clock, weekday, known schedule/time to scheduled opening, legal occupancy observations/estimates, known current/forward tariff and carbon schedule. |
| Candidate and incumbent actions | Run bits, SAT, static pressure, recirculation, room damper and valve commands, modeled delivered flow/reheat. Include preceding AHU choices and other shared-plant demand available at the candidate's decision point. |
| V68 forecast features | Both original uncertainty-corner scores, component forecasts if instrumented consistently, predicted terminal thermal difference, first-step safety/feasibility status. |
| Prediction horizon | A fixed target head (50 min, 4 h, next opening). For variable next-opening labels, use known schedule/timing context; never the actual future arrival as an input. |

An implementation may encode room/AHU features with masked pooling or
a set/graph network; preserve room-action alignment and the mapping to
shared equipment rather than flattening building-specific indices. A
local AHU choice can affect the global pump, boiler, and other zones.
Therefore training labels must be measured for the **whole building**
after the actual gateway command is assembled.

Do not use future observed temperatures, actual future room occupancy,
realized future weather/consumption, hidden plant state, or actual
incumbent future loss as input. Offline simulator truth is used only
to label and audit, never for gateway inference.

## 3. Outputs and target

Let `J_k(s,a;H)` be the sum of the actual simulator's already-weighted
loss component k over follow-through horizon H, after emitting a once
and reverting to V68. The three components are weighted energy cost,
weighted carbon and weighted discomfort (all loss-positive).
At a matched decision state, record both arms and compute:

```text
Delta_k(s,a,a0;H) = J_k(s,a;H) - J_k(s,a0;H)
J0 = sum_k J_k(s,a0;H)
y_k = Delta_k / max(1e-12, J0)
```

The pilot predicts `[y_energy_cost, y_carbon, y_discomfort]` for each
available separately fitted horizon head. Negative means improvement;
the incumbent is zero by definition. A candidate's total normalized
advantage is the sum of the three outputs for **one horizon**. These
are relative losses, not absolute kWh, not the original MPC proxy
score, and not a standard expected-return Q-learning update. Realized
J0 is a **label-scale denominator only**; the model never reads it when
making a prediction. Do not mix the heads or add them directly to
V68's proxy cost.

For a new general critic, prefer predicting unnormalized component
advantages (or scale by a documented, inference-available fixed
normalizer) plus calibrated uncertainty for each output, especially
discomfort. This avoids dependence on an unknown realized reference
scale and makes comparisons across horizons easier. If absolute values
are desired, instead train **both** branches' cost-to-go with explicit
units; do not silently change the target from an advantage to an
absolute score. Record physical gas/electric kWh and worst-room and
opening-specific discomfort separately, even when they are not targets.

## 4. Evaluate the critic without changing the other controller components

Freeze V68 version, building state, start, seed and exogenous traces,
`_build_candidates()`, `_advance()`, all safety checks, and subsequent V68
continuation. Save fixed candidate identities and actual emitted commands.
For each state, fork an unchanged control arm and all feasible alternatives
in the declared test subset (or label the sampled subset explicitly).
Require exact unchanged-fork parity and equal occupancy/timestamps,
retain no-ops and rejected alternatives as counts, and compare actual
outcomes through the same endpoint. Do not tune on test labels. If only
one challenger per decision is available, only **pairwise** tests are
valid; full candidate ranking/top-k claims require multiple alternatives
from the same decision.

### Model-level metrics (independent of closed-loop score)

| Metric | What to compare / required direction |
|---|---|
| Component accuracy | Equal-scenario, then equal-cohort MAE and signed bias on each of the 3 actual paired components, at each horizon. Compare zero advantage, training mean, simple physics estimate where comparable, and learned baselines; improve MAE on **all three** at the decision horizon, with no material cohort regression. Discomfort is not optional. |
| Pairwise ranking/sign | Against measured outcomes, correct direction for total and each component, excluding ties within a prespecified tolerance. Count false positive joint improvements and disagreement with V68. |
| Multi-candidate ranking | On a common-state candidate panel, measure top-1 accuracy/regret and rank correlation, compare original V68 selection to learned ranking. Exclude infeasible alternatives, record action diversity and ties. |
| Opportunity and regret | Oracle chooses best *observed* admissible candidate or stays with V68. Let G = true total weighted loss, a* = oracle choice. Regret = G(chosen) - G(a*). Report original V68 regret and learned regret on the identical panel, including abstentions. Lower regret is better. If oracle opportunity is zero, no scorer can improve this action set. |
| Selective prediction | Report fraction in support, proposals/actual decisions, correct material recommendations and violations; calibration/coverage and error-versus-abstention tradeoff on a separate validation block. Unsupported or uncertain states retain V68. |

The oracle is not a deployable policy or a score claim. It is an upper
opportunity within the tested actions only. Score totals for overlapping
intervention windows cannot be added as episode savings.

### Isolated acceptance (predeclare before training)

1. Reproduce data and weights; verify causal feature invariants and paired
   labels. Split by entire layouts, actual weather intervals and cities;
   report known-building/test-weather, unseen-building/known-weather-city,
   unseen building and city separately. Avoid random row splitting.
2. On held-out prediction, criterion: lower component MAE than zero
   advantage on **all 3** components and compare to competing predictors.
   This establishes useful prediction only, not a better controller.
3. On paired decisions: require lower actual ranking regret versus V68,
   nonzero material recommendations on at least two truly unseen layouts,
   and no violating recommendations. A qualifying recommendation lowers
   both weighted energy cost and carbon, does not increase discomfort,
   and reduces total loss by at least 0.1% of the same incumbent window
   (research materiality threshold, not a competition rule). Validate
   through next occupied opening, including worst-room and opening-hour
   safety; missing safety evidence fails closed. For an uncertainty-aware
   model, validate the abstention bounds on a separate block. If the
   candidate oracle has no material headroom, report that rather than
   relaxing the threshold or claiming the scorer failed solely from
   absence of achievable improvement.

## 5. Separate whole-controller acceptance

Only after a critic passes the isolated tests, run frozen opt-in shadow-to-
execution experiments: exact same candidate/dynamics/constraints and
only critic-assisted selection changed versus V68. Then compare paired
8,640-step episodes, using equal weights for scenarios and separate cohort
reports. Require lower actual total loss, weighted energy cost, carbon
and summed measured electric + gas kWh, no increased discomfort or
worst-room/reopening regression; report gas/electric separately and
actual accepted action changes. Failure here cannot by itself identify
a critic error: capture candidate opportunity, dynamics forecast error,
ranking error, feasibility/abstention, action assembly and rebound
as distinct diagnostics. Do not retrain the generator or dynamics
during this ablation.

The 17-pair prospective pilot gives a concrete distinction: energy and
carbon prediction MAE improve versus zero; discomfort MAE worsens and
none of the 8 held-out challengers is jointly better through opening.
There is insufficient evidence for critic acceptance and no evidence
of controller improvement. The next campaign must collect a broader
candidate panel, then measure these isolated metrics before closed-loop
promotion. See [training README](README.md) and [campaign plan](CAMPAIGN.md).
