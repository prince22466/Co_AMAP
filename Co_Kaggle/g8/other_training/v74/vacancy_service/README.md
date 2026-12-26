# V74 vacancy service-admission safety pilot (not qualified)

This is the vacancy-risk half of the V74 investigation; the service-cost
half is independent. Exact parent: merged V73 notebook
`fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2`.
No change to the original V72 estimation/count distributions, positive
V73 readiness, native MPC candidate scoring, V71 storage transaction, or
legal actuator bounds. No room/climate-specific exception.

## Decision mechanism

An already-admitted V73 vacancy is not automatically permission to widen
the room target. The overlay vetoes (never creates) original proposals.
It checks:

1. Old calibrated current/action vacancy marginals, corroborated by the
   current new count posterior P(count=0), with timestamp, count values,
   normalization and aggregate conservation checks. The minimum of the
   three marginal values is compared with a scalar threshold learned on
   five different, known-FIT building trajectories. The old reliability
   score remains the original proposal gate, not a probability.
2. Current observed T, pending-command forecast, action-aligned unforced
   forecast, and one additional unforced forecast are inside the actual
   occupied comfort band with 2x native learned residual sigma as an
   inward uncertainty margin. This is a conservative reserve check, not a
   statistical confidence guarantee or a complete reachable-set proof.
   It uses the native `_advance` no-air/zero-intercept recurrence for the
   additional unforced step. It does not account for all real minimum
   ventilation, shared AHU, or future exogenous dynamics.
3. Two adjacent valid safe-coasting states are required; missing,
   inconsistent, unsupported, or storage-uncertain evidence removes
   permission, and the original occupied control path then applies.
   This does not bypass native building-wide closure/recovery logic.
   Callback executes only the actual learned room-vacancy callsite;
   final storage rollback selects actor state normally.

Physical-only mode is a separate ablation that ignores the learned
corroboration threshold, retaining the thermal screen. The learned
threshold variant is deliberately included even when it admits no
vacancies on the engineering panel. Neither is represented as RL.

## Fit calibration

5 scenarios x 2,592 actual decisions (12,960 total) are dedicated
to corroboration calibration, disjoint from the four engineering replay
case IDs. `protocol_vacancy.json` fixed the criterion before the runs:
maximize retained true joint-vacancy proposals subject to zero observed
false joint-vacancy proposals and >=3 distinct true spells in >=2 climate
groups. The empirical threshold is the next float above the largest
false-proposal corroboration score. True occupancy used **only after**
the policy chooses an action (evaluation from aligned archive checked
against actual action reward occupancy). These are correlated room-ticks,
not iid samples. V72's preexisting model had training/development exposure
to these scenarios; no independent generalization claim.

On calibration trajectories, original proposals 525 = 484 true + 41 false
joint vacancy (current AND action both must be empty). Threshold 0.9577076861741546
retains 201 true (Fairbanks 22, Phoenix 2, Singapore 177) and 0 false.
**Whole-climate exclusion fails:** without Fairbanks, the selected
threshold 0 admits all 41 false in held-out Fairbanks; without Singapore,
the minimum spell support criterion fails and no threshold is available.
No robust calibration claim. The selected pooled threshold is a frozen
engineering candidate only.

## Actual evaluation

Four known-FIT cases x 2,592 decisions each, same archived occupancy
and actual legal simulator actions. Compare to exact V73 and V72. Separate
baseline instrumented replays verify action/observation/reward, metric,
source and meter parity with archived exact corrected V73. The candidate
runtime does not see labels, oracle future, or evaluator data.

The physical-only intervention with an exact V73 Phoenix04 prefix is a
**diagnostic only**: shadow the new gate's state without modifying a single
action until 2,328 matched action and observation hashes; then turn on
the uniform physical gate for the remainder. This time-specific switch
is only in the evaluator, not in the notebook or general policy. Actual
cold room7 at ticks2328/2329: V73 291.720398/291.609863K; guarded
294.043549/294.200195K (lower comfort 294K). Both false vacancy proposals
were vetoed. No later occupied-room temperature deviation was worse
against V73 in this matched diagnostic. >2K occupied-room exceedances
12 to 10. Causal full-window candidate results and tails are separate.

Full physical-only and learned-threshold results: see aggregate.json.
No candidate is selected for promotion. The learned threshold admits zero
of 187 proposals on its actual engineering panel; this is effectively
all rooms kept active at this one room-vacancy call, not a useful adaptive
vacancy service policy. Physical-only retained 19/187, all truly vacant,
in Phoenix04 only. Both variants remove the identified feedback failure,
but add energy/carbon on Phoenix04 and fail joint qualification; tiny
loss reduction on the panel does not meet the 10% goal. No tuning on this
panel, no final/unseen Kaggle access or submission.

## Reproduction and privacy

Run in the existing local simulator environment, with corrected V71,
merged V72, exact V73 (save under the filename shown), and the previously
generated V72 known-FIT training index with source hash checks. Local
paths below represent prerequisites; raw telemetry and per-step outcomes
are not in this source-only handoff. The official simulator runs actual
actions and reward. The local package versions are not the hidden Kaggle environment.

```bash
# benchmark.py uses the existing V73 benchmark/metrics/eval/model helpers.
# Parent must be stored as "submission-nb - Version 73.ipynb", with the
# corresponding exact V73 build JSON. Copy the hash-pinned upstream
# protocol.json, soft_protocol.json, v73_eval.py, v73_metrics.py,
# v73_model.py and tail_detail.py from other_training/v73.
python test_vacancy.py
# For each tr-count02,03,06,08,09:
python benchmark.py --arm v73 --case tr-count02 --repo REPO \
  --fit-index FIT_INDEX --v71 V71_NOTEBOOK --v72 V72_NOTEBOOK \
  --out result-tr-count02-v73.json
python calibrate.py
python build_notebook.py --parent 'submission-nb - Version 73.ipynb' \
  --mode physical --out physical.ipynb
python build_notebook.py --parent 'submission-nb - Version 73.ipynb' \
  --mode vacancy --out vacancy.ipynb
# For each tr-count01,04,05,07 and each arm v73, physical, vacancy:
python benchmark.py --arm vacancy --case tr-count04 --repo REPO \
  --fit-index FIT_INDEX --v71 V71_NOTEBOOK --v72 V72_NOTEBOOK \
  --out result-tr-count04-vacancy.json
# Matched-state diagnostic uses prior exact V73 receipt:
python benchmark.py --arm physical --case tr-count04 --repo REPO \
  --fit-index FIT_INDEX --v71 V71_NOTEBOOK --v72 V72_NOTEBOOK \
  --matched-from 2328 --matched-reference EXACT_V73_PHOENIX04_JSON \
  --out result-tr-count04-matched.json
python summarize.py --v73-archive EXACT_V73_ARCHIVE --v72-archive EXACT_V72_ARCHIVE
```

Ten focused pure tests exercise cold/hot and next-step boundaries,
missing values, invalid forecasts, room-local support, subset projection,
posterior timing/aggregate contracts and exact threshold decisions.
Notebook builder produces standalone experimental variants with identical
parent cell plus additive source. The build hashes record the source and
calibration pins. Publish source, aggregate metrics, and calibration
summary only, never raw risk rows, room traces, action histories or hidden
labels. The matched diagnostic checkpoint is a two-room-tick aggregate
illustration, not a private trajectory file.

### Frozen score summary (equal-scenario 9-day means)

| Variant | Loss | vs V73 | Energy vs V73 | Carbon vs V73 | Discomfort vs V73 |
|---|---:|---:|---:|---:|---:|
| V73 exact | 0.01152931336 | — | — | — | — |
| V72 exact | 0.01152725579 | — | — | — | — |
| Physical-only | 0.01149248167 | −0.31946% | +0.10735% | +0.05019% | −2.24729% |
| Learned-threshold | 0.01149253181 | −0.31903% | +0.10756% | +0.05033% | −2.24557% |

Compared with V72, physical-only E/C rise +0.19282%/+0.14148%,
learned-threshold +0.19304%/+0.14162%. Both have zero new >2K occupied
crossings versus V72 or V73, but small worsened room-tail observations
remain (max paired +0.07217K vs V73, +0.09555K vs V72). Zero of four
cases passes the strict joint gate. No added storage faults/outstanding
transactions. Both changed 2,988 actual actions versus V73.
The total loss improvement is predominantly a comfort correction rather
than an energy saving. Coverage comparison must account for endogenous
action/temperature history: native V73 emitted 246 proposals/admissions
with 225 true joint vacancies, 21 false joint vacancies (17 false at
actual reward/action interval); the two changed trajectories emitted 187
proposals each (173 true, 14 false). Physical-only kept 19 true, no false.
Learned-threshold kept zero, so its precision is undefined. They are
not the same set of proposed room-ticks across controllers.

Recommendation: the uniform coast screen provides a concrete fallback
mechanism for the observed failure but is too conservative as a service
optimizer. Preserve continuous occupancy risk inputs and instead evaluate
a spectrum of feasible partial-service candidates under actual
action-conditioned room forecasts, including delayed consequences and
shared AHU/plant cost. Do not spend energy to force every vacant room into
the occupied band without testing a calibrated marginal-value budget.
