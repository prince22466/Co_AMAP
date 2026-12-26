# V73 offline opening stability forecast — research only

Nine existing corrected-V71 21-day FIT captures (54,432 decisions) and frozen
original V72 causal posterior caches were used. No other split, new simulator
calls, controller changes, model promotion or score claim.

## Contract
Causal building anchor: first rising public schedule pre-opening flag while
observed public building headcount is zero, plus 30/60-minute landmarks if
still zero and in/approaching public scheduled service. No actual room truth
selects a frame or is passed to the predictor.

Inputs: public clock and room temperature relative to comfort, plus optional
native thermal state (predictions, lagged actual commands, gain, slab and
weather) and a past-completed-day summary of frozen V72 posterior count
distributions 90–180 minutes after comparable previous-day clocks. The latter
is a new causal history feature, not canonical +60-minute V72 prediction.

Labels are observational under incumbent V71: applicability (room occupied at
least once within first actual opening hour), probability of any occupied
comfort excursion, and first three-sample in-band confirmation with no
subsequent occupied violation in that hour. ETA is right-censored if no valid
ready confirmation; vacant/no arrival is not an ETA observation. Incomplete
horizons abstain. Whole-climate/weather-group leave-one-out with every room and
repeated anchor of a building in the same fold. Fixed ridge logistic models,
no hyperparameter tuning. Cumulative ETA probabilities are monotone by
cumulative maximum; median forecast is first 30/60/90/...420min crossing.
Brier is evaluated only where horizon status is known; censoring may be
informative. Late 300+ min scores are easy because remaining censored
observations are excluded. Observed ETA MAE excludes right-censors.

## Measured known-FIT OOF results
135 distinct building mornings, 3,020 room/anchor rows (correlated), 2,882
known applicability, 1,405 actually occupied/applicable rows, 1,319 observed
stable readiness confirmations and 86 right-censored. 18 incomplete late
anchor windows; no no-arrival anchor, so holiday/no-opening reliability is
unestablished. Actual excursion event rate 50.39% conditional on applicability.

| Fixed form | Joint risk Brier | Conditional risk Brier | ETA horizon Brier | ETA median MAE (min) |
| --- | ---: | ---: | ---: | ---: |
| Constant prior | .19837 | .30794 | .12146 | 50.63 |
| Calendar/current | .18772 | .25647 | .10352 | 44.65 |
| Causal thermal physics features | .18682 | .26776 | .11707 | 53.47 |
| Thermal + causal V72 history | .19141 | .29785 | .11960 | 54.26 |

This is NOT accurate enough to trigger heating/cooling. Calendar/current
has 100 min p90 absolute ETA error and 269/1,319 observed ETAs >60 minutes too
early (20.4%); constant prior p90 is 90 min. V72 past-count features improved
applicability Brier over physics .27503→.24783, but worsened ETA and conditional
risk calibration; joint ranking AUC improves without joint Brier improvement.
Especially Singapore held-climate conditional risk AUC .305–.475; do not treat
it as a reliable ranker. These are exploratory OOF known FIT folds, not an
untouched test or control benefit. No model selected for deployment.

## Verified action/thermal timing
Source capture stores actual emitted action t in row t+1 previous1 and
t+2 previous2. All 108,864 prior-action checks recorded; every slot pair agrees.
Organizer VAV sensor holds the pre-solve room temperature, so action t reaches
measured public room sensor at t+2, not t+1. Native current forecast at t
predicts t+1 (previous pending command); native idle forecast predicts t+2
if today's action is unforced. Reward occupancy for action t is [t+5,t+10),
matching measured gateway occupancy/current sensor at t+2.
Audit reports 417,174 complete room action→t+2 targets;
native current forecast t+1 MAE .01208 K (417,243) and native idle t+2 when
actually AHU off/valve zero MAE .02293 K (279,406). Native sigma coverage
70.56% on t+1 and 3.79% on off t+2 does not certify candidate uncertainty.
Exact selected native action-specific t+2 forecast was not archived.

The long FIT arrays have no complete per-step energy/carbon meter or realized
cost labels. Existing six independently verified 4-day prefix receipts provide
building-level official weighted terms, not room-level marginal energy or
counterfactual cost; no cost regressor trained here.

## Reproduction/verification
Use Python 3.12 and sklearn 1.8.0 with separately authorized existing FIT-only
capture index and fixed V72 FIT cache root (not provided in this archive).
Run pilot.py and verify_pilot.py with the index and cache path, and
audit_transition.py with the index path.

All 3 causal tests pass; stored coefficient JSON exactly reproduces every
OOF prediction, Brier and median-time summary (zero numerical error). Aggregate
oof_metrics.json records each climate/building and per-horizon status
denominator. All portable oof_model_checkpoints.json coefficients are
held-climate evaluation checkpoints, not a deployed policy.
No raw FIT arrays, room identities, per-room trajectories or hidden data
published.
