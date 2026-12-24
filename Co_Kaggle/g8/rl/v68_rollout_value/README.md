# V68 rollout-score learning experiments

**Start here: [final research handoff and campaign index](FINAL_REPORT.md).** Eight prospective research campaigns are now complete; unchanged V68 remains the recommended controller. The material below documents the original starter cooling-action experiment and subsequent early extensions. Later experiments have their own protocols, data, models and reports under `residual/`.

**Research only.** Train a small candidate scorer on measured simulator returns,
not on V68's own opinions. Keep the Version 68 notebook, candidate generator,
thermal model, action limits, emergency handling and fallback unchanged. This
directory **does not install a policy** or claim a leaderboard improvement.

## Run it

From this directory (Python 3.12 and NumPy; CPU):

```bash
python train.py --data data/pairs.jsonl --out /tmp/v68-fit
python -m unittest discover -s . -p 'test_value.py' -v
```

The example output is in [results/model.json](results/model.json) (learned
weights/normalization and support bank) and [results/report.json](results/report.json)
(holdout prediction errors, shadow choices and gates). Running the trainer with
no arguments regenerates these. There is no file download, GPU or simulator
dependency for **training on the committed data**. Simulator execution to create
new labels has separate requirements; see [collector](collector/).

## What the model predicts

For a normal cooling decision, compare the emitted incumbent V68 action with
one feasible challenger from its existing supply-temperature menu. Simulate
both from exactly the same state and follow **V68** after the first five-minute
action. For each horizon, predict the difference in the two arms' weighted
energy cost, carbon, and discomfort, divided by the incumbent's total weighted
loss for that horizon. V68's own paired advantage is zero. Negative numbers
favor the challenger. This is **supervised action-value estimation under V68
continuation**, not Q-learning and not an absolute cost-to-go model.

In `_rollout_score()` the original score ranks feasible candidate indices.
This prototype learns **the pairwise decision** “would this available challenger
beat that incumbent?”; its estimates are not in the same units as the existing
score. Do **not** add them directly to its two-corner physics objective. For
example, after training you can inspect one archived contrast:

```python
import json
from pathlib import Path
from rollout_value import estimate, read_rows
model = json.loads(Path("results/model.json").read_text())
r = next(r for r in read_rows("data/pairs.jsonl") if r["split"] == "holdout")
print(estimate(model, r["x"], r["incumbent"], horizon=48))  # [cost, carbon, discomfort]
```

A future opt-in integration should call the shadow estimator *after* original
feasibility checks and incumbent selection, before command emission. Never
override the warning/emergency path; abstain on unsupported inputs or when
there is no material joint improvement. Leave shared plant dispatch unchanged.
The training row's first action really changes at gateway level; this is not
just predicting a different label for identical output.

## Training method

1. Read [the 64 paired first-action observations](data/pairs.jsonl); see the
   [data dictionary, sampling rule and provenance](data/README.md). Only seven
   pre-action sensor/command features and one incumbent-family flag enter
   the model. No scenario ID, future weather, true room headcounts or future
   meter readings are inputs. The fitted mapping is shared across layouts,
   not a separate model per building or city. Context enters through the
   current outdoor temperature, room margin, estimated drift and candidate
   thermal/airflow demands; these features are only a limited building
   fingerprint, not a fully identified building model.
2. Fit **separate** three-output ridge regressions to cumulative 10-tick
   (50-minute) and 48-tick (four-hour) advantages. These heads use different
   normalizers and cannot be summed. Fit an additional `opening` head only on
   a separate prospectively collected panel with verified `adv_opening` on
   **every training row**. Do not silently fill missing long returns with zeros
   or four-hour returns. An opening label ends at the panel's common clock
   endpoint at least one hour past the next verified opening; elapsed horizon
   varies with decision time. Four retrospective selected long replays are for
   audit only. The optional CLI argument `--known-layout-case ID` permits a
   separately identified, unchanged-layout/new-weather evaluation; layout
   overlap is an error unless explicitly declared. Train/holdout weather-strip IDs
   must be disjoint even for known-layout cases. Within a city, the weather
   exposure from reset through the latest labeled step cannot overlap across
   splits. Date-only archived resets are conservatively bounded by an entire
   day.
3. Per-feature means and scales are estimated on training rows only. Each
   scenario-day has equal total training weight. Minimize weighted squared
   component error plus `10 * ||coefficients||²`; the intercept is unpenalized.
   Fix the penalty rather than select hyperparameters on 32 held-out pairs.
   Small sample size and tiny returns favor a reproducible linear baseline
   over a neural network. `train.py` freezes and reloads the fitted artifact
   before evaluating it; reports MAE against both zero advantage and the
   training-mean baseline, averaging case MAEs equally.
4. Shadow proposal needs: feasible normal cooling; an alternative SAT; at least
   three comparable training states from two layouts with the same incumbent
   family (SAT grid vs other) and SAT-change direction, seven-feature RMS
   distance ≤1.4 in the bounded capture units; and a predicted joint material
   benefit. This is a conservative support heuristic, **not** a probability of safety.

## Acceptance: training works; no controller promotion

**Gate A — useful offline decisions.** On untouched evaluation cases, the
decision-horizon MAE must beat the zero-advantage baseline on all three
components. A proposed switch must lower **both** weighted energy cost and
carbon, not increase weighted discomfort (1e-12 numeric tolerance), and save
at least 0.1% of the incumbent horizon's combined loss. Require observed
material joint switches on at least two genuinely unseen layouts (absent
from training), with no violating proposals. No switches is **abstention, not success**. Report all candidates,
support, proposed switches and actual joint wins per case. This gate alone
never authorizes deployment.

| Archive result (four held-out scenario-days) | Weighted energy cost | Weighted carbon | Weighted discomfort |
|---|---:|---:|---:|
| Four-hour learned MAE | 0.000384 | 0.0000912 | 0.000513 |
| Four-hour zero-advantage MAE | 0.000388 | 0.0000919 | 0.000231 |

**Result: not accepted.** 32 train and 32 held-out paired actions; 29/32 in
local support; 0 proposed switches. Even perfect hindsight had **0/32**
material joint wins on these sampled rivals. The small energy/carbon error
improvements do not offset the larger discomfort error. These are normalized
per-intervention quantities, **not** full-episode losses. Do not add overlapping
counterfactual outcomes. Archive coverage is new layouts / unseen weather
strips in **familiar cities only**. Known-layout and entirely new-city outcomes are
reported separately or marked not evaluated.

**Gate B — rule out rebound and transfer failure.** Freeze all model and
selection thresholds before collecting a new test panel. For known buildings,
test genuinely new weather; separately test new building layouts in familiar
climates and new layouts in entirely unseen cities. Include heating, cooling
and mixed loads before expanding scope. Label fixed, preselected eligible
windows through the next occupied opening (including the next hour); count
eligibility, missing openings, emitted-action changes, per-component outcome,
worst occupied-room deviation and next-opening cold/hot room-steps. Require
lower cost and carbon without worse discomfort or worst-room/reopening
outcomes within each claimed cohort. The [four selected audit replays](data/opening_audit.json)
do **not** meet this testing design; both selected four-hour winners lost
their comfort qualification by the next opening.

**Gate C — actual policy performance.** Compare a frozen opt-in ranker with
the exact V68 control on **paired 8,640-step episodes**, same plant, dates,
tariffs and stochastic seeds. Keep train, calibration and final test scenarios
separate. Report equal-scenario mean and individual deltas for weighted
loss/energy cost/carbon/discomfort, electric and gas kWh separately, all
safety failures, absolute worst occupied-room violation and reopening outcomes.
Require lower equal-weight total loss, weighted energy cost, carbon and summed
metered electric+gas kWh, no increased discomfort or safety/rebound regression,
and nonzero accepted action changes across multiple layouts. Report these
results separately for known and unseen buildings. Missing meters, untested
cohorts or missing full-episode runs block promotion. No official hidden-score
or guaranteed generalization claim.

### New prospective next-opening pilot

A second, preregistered five-case panel was collected with the native-reward
fork harness. See [the data and receipts](data/prospective/) and
[collector instructions](collector/). All 17 eligible pairs have verified
next-opening outcomes; fit on 9 from two training layouts and evaluate on
8 across the three specified transfer cohorts. Keep this fit separate from
the larger archive rather than allowing its familiar Singapore weather to
contaminate the new-city cohort.

```bash
python train.py --data data/prospective/pairs.jsonl --out /tmp/v68-opening-fit --known-layout-case ks1
```

The frozen [opening model](results/prospective/model.json) and
[report](results/prospective/report.json) include the 50-minute, four-hour and
next-opening heads. The long-horizon evaluation is:

| Macro-case MAE through opening | Weighted energy cost | Weighted carbon | Weighted discomfort |
|---|---:|---:|---:|
| Learned | 0.000181899 | 0.0000434625 | 0.000397288 |
| Zero advantage | 0.000220892 | 0.0000526670 | 0.000201929 |

Cost and carbon prediction errors fell by approximately 17.7% and 17.5%,
but discomfort error rose by 96.7%. The model did not qualify to switch any
of the eight held-out actions, and even with hindsight none produced a
joint outcome of lower cost/carbon and no worse discomfort.

| Holdout cohort | Actual pairs | In support | Proposed switches | Actual joint opportunities |
|---|---:|---:|---:|---:|
| Known layout, unseen city | 2 | 0 | 0 | 0 |
| Unseen layout, known city | 3 | 2 | 0 | 0 |
| Unseen layout, unseen city | 3 | 1 | 0 | 0 |
| Known layout, known city | Not evaluated | — | — | — |

These are single-intervention outcomes, not full-policy test scores. Two
Singapore holdout cases overlap weather exposure with each other (not with
training); cohort counts are descriptive, not independent climate
replicates. **No promotion:** the model fails Gate A, the tiny cooling
panel is insufficient for Gate B, and Gate C has not been run.

A direct [original V68 score versus learned scorer comparison](comparison/)
now also reproduces original native scores on these same 17 states. The
original ranks the tested alternatives better, and the ungated learned scorer
worsens the measured held-out paired outcomes. This remains a research
artifact, not a controller change.

**Next experiment:** find a candidate family with material headroom through
reopening before spending more compute tuning a model. Then collect broader
prospective paired labels. Do not relax the safety or comfort gates to make
the present model look successful.

See [the proposed expanded campaign](CAMPAIGN.md) for a 30-scenario known/unseen layout and weather design, richer causal features, and a staged promotion protocol. It has not been run.

[Learned residual and probability ranking research](residual/README.md) records the broader heating/cooling pilot, isolated ranking gains and failed resource/comfort acceptance. The multi-alternative follow-on campaign is in progress.
