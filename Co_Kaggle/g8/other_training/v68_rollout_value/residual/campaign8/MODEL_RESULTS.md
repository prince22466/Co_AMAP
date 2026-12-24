# C8: direct 50-minute contrast learning does not beat V68

Exact paired feature data, model, and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign8/unpack_artifacts.py` before using data/model links or reproducing the runs. See [artifact manifest](artifacts.json).

**Final result: no promotion. Stop this bounded research loop.** C8
learned the action differences directly, increased the number of
actual matched short-horizon training interventions, and tested the
result on eight untouched case-days. It did not improve the isolated
numeric or ordering/regret acceptance criteria over V68. The frozen
safety guard made zero changes. No delayed verification, closed-loop
8,640-step run or submission is warranted by this result.

## 1. Data, inputs, and learning method

Each comparison differs in **one actual first command**, followed
by unchanged V68 from the next simulator step through 50 minutes
(10 actual five-minute steps). Candidate input is the same causal
global/pre-action room state plus candidate-specific commands and two
native first-step forecasts. The model sees 243 pooled numerical
features per candidate; it observes no building/city identity, actual
future outcome or measured normalization denominator.

| Evidence | Fit | Untouched blind |
|---|---:|---:|
| Verified independent scenario-days | 10 | 8 |
| Pristine native census ticks | 1,376 | 1,104 |
| Exact pristine replay ticks | 1,466 | 1,176 |
| Shared sampled decision states | 36 | 30 |
| Actual distinct changed first actions | 108 | 90 |
| Explicit empty fixed strata | 4 | 2 |
| Duplicate emitted gateway commands | 0 | 0 |
| Matched no-change fork ticks | 360 | 300 |

Each state has the matched V68 incumbent and three measured distinct
alternatives. Source-equal weighting is by case, then state, then
alternative. Neither the 198 total changed-action branches nor the
180 possible blind rank comparisons are independent building trials.
Two unseen generated blind geometries (903 and 905) are represented.

Unlike C6's subtraction of two absolute forecasts, C8 fits observed
absolute E/C/D contrasts directly with a shared signed potential:
swap candidate order and the prediction negates; comparing an option
with itself returns exactly zero. The selected model, from the eight
predeclared variants in nested layout-and-weather-city exclusions,
uses 12 train-fitted action-contrast PCA channels plus the signed
native scalar feature and ridge .1. There are 39 learned output
slopes in total. The historical, frozen C6 training-only prior and
context-interaction variants were tested and not selected.

[Development report](DEVELOPMENT_MODEL.md) already showed no robust
absolute/normalized win in crossed development predictions. All
scales, parameters, support and guard were frozen before any blind
native census or intervention.

## 2. Isolated before/after accuracy (actual blind outcomes)

Mean absolute error of the predicted **change** in actual weighted
loss between candidate and matched incumbent. Normalized MAE divides
each error by the **measured** incumbent total only for evaluation.
Lower is better. Raw native ranking uses its original score; the
native numeric baseline has a zero-intercept nonnegative scalar
calibration fitted on the C8 development cases. Native score is not
pretended to have a measured E/C/D decomposition.

| Model/comparator | Absolute total-delta MAE | Normalized total-delta MAE | Within-menu rank (incl. incumbent) |
|---|---:|---:|---:|
| Zero change | .00128972 | **.02855657** | 50.00% |
| Native calibrated numeric / raw native rank | .00201740 | .03891651 | **77.43%** |
| C6 raw factual difference | .01502997 | .30373600 | 66.32% |
| C6 calibrated factual difference | **.00127607** | .03017961 | 56.08% |
| C8 learned direct contrast | .00242561 | .09792515 | 69.79% |

The new learner is substantially more numerically accurate than the
uncalibrated C6 difference, but **20.23% worse than numeric V68 and
88.07% worse than zero** in absolute total-delta MAE; in normalized MAE
it is 2.52× native and 3.43× zero. Raw native gets 139 of 180 menu
rank comparisons correct, the new learner 126. All 90 actual paired
endpoint features passed the frozen geometric support screen; proximity
to earlier causal states did not establish reliable action-value scale.

**Error decomposition (absolute measured components):**

| Component | Zero comparator | C8 learned | Change |
|---|---:|---:|---:|
| Energy cost | .00054870 | .00044038 | −19.7% |
| Carbon | .00038260 | .00053700 | +40.4% |
| Discomfort | .00044504 | .00188873 | 4.24× |

The energy-cost contrast is a genuine small predictive advance on this
panel, but carbon and especially sparse discomfort differences are
poorly estimated. Their errors overwhelm that improvement. This is
not a generalizable complete rollout-score prediction improvement.

## 3. Known/new building and weather cohorts

Known/unseen here refers to layout and weather city exposure in C8
development and historical frozen C6 training. The table shows both
absolute and normalized total-delta MAE (absolute / normalized), plus
rank in each cohort. No model selection was done on these subgroups.

| Heldout cohort (pairs / states) | Zero MAE | Native MAE | C8 MAE | Native → C8 rank |
|---|---:|---:|---:|---:|
| Known layout, unseen city (21 / 7) | .000734 /.055333 | .001640 /.069667 | .001677 /.228226 | 78.47% → 69.44% |
| Unseen layout, known city (24 / 8) | .001847 /.012321 | .002832 /.021084 | .003263 /.020421 | 89.58% → 77.08% |
| Unseen layout and unseen city (45 / 15) | .001289 /.023286 | .001799 /.032458 | .002381 /.071527 | 70.83% → 66.32% |

Raw native ordering remains better in **every** cohort. In unseen
layouts with known weather, learned normalized error is marginally
lower than calibrated native, but zero is still better and absolute
error is higher. The program did not claim independent identical
station/location transfer beyond the declared scenario cases.

## 4. Measured decisions and safety

Each policy below independently selects at most one action per
sampled menu, evaluated against actual matched simulator truth.
The same native feedback executes the remaining nine steps. This
is a replay of a hypothetical selection among the sampled options;
it is not a continuous policy deployment.

| Selection | Changes / 30 menus | Lower total | Material strict joint wins | Absolute measured mean regret |
|---|---:|---:|---:|---:|
| Emitted V68 | 0 | 0 | 0 | .00020137 |
| Raw native score order (without extra emitted fallback) | 9 | 5 | 0 | .00020140 |
| C6 raw factual contrast | 26 | 11 | 2 | .00039091 |
| C6 calibrated factual contrast | 26 | 7 | 1 | .00063683 |
| C8 ungated learned | 20 | 10 | 1 | .00022174 |
| Frozen guarded C8 | 0 | 0 | 0 | .00020137 |
| Hindsight lowest measured loss | 20 | 20 | 3 | 0 |
| Hindsight strict material E/C/D & room-safe | 3 | 3 | 3 | .00013446 |

C8's ungated mean normalized loss was **−.04373%** of matched
incumbent total; however, absolute mean loss was +.00002037, and the
normalized component changes were **−.16996% energy cost,
+.03163% carbon, +.09460% discomfort**. Raw mean electric+gas energy
grew .03788 kWh. Its absolute regret was worse than native; the
normalized regret was slightly better (.008829 vs .009267), which does
not override the prespecified absolute criterion and resource/safety
regressions. A favorable normalized average could conceal greater
absolute loss or other component increases.

The ungated learner captured a real strict joint improvement on
**unseen Singapore layout 8** at tick39/AHU0: −3.67305% total,
−2.45834% energy cost, −.58862% carbon, −.62609% discomfort of matched
total, −.16956 raw kWh. It missed the other two strict hindsight
opportunities on Denver layout7 and generated Minneapolis903. Those
hindsight selections are oracle information, not trainable labels for
this now-closed blind panel. The maximum measured material strict
headroom from these sampled single actions occurred on just 3/30
menus; the equal-case oracle would save .23467% of total and .01135
raw kWh.

The frozen guard made zero changes. A true isolated score prediction
improvement requires the numeric, ranking and regret gates to pass;
all four failed. The guard did not qualify, so the reserved delayed
follow-through case list was not executed. There is no measured proof
of a next-opening or 30-day/controller benefit from this model.

## 5. Reproduction and decision record

- [Protocol](MODEL_PROTOCOL.md), [Runbook](MODEL_RUNBOOK.md), [frozen development report](DEVELOPMENT_MODEL.md), [full blind result](results/holdout_report.json).
- Frozen model SHA-256 `674ea5e4c9c4fa435ed81bd979cfe6d77a9c60cb07f98eec9c4aece4a156409e`.
- Canonical train pair stream SHA-256 `b6d14784ca8f74c1b3f0c826a8228f979715e8f904124c6befe48734581d30ad`.
- Canonical blind pair stream SHA-256 `7e7acd610563b8ff6edd70c5edccb0ec848566cafa77d5976a8147350bf8c214`.
- All 16 paired model/collector mechanism tests passed. Matched raw
  streams, each case receipt, exact feature arrays, source locks and
  full report are retained. The shipped acceptance decision is negative:
  unchanged V68, no more training on this blind panel, no post-test
  threshold changes.

C8 confirms that even substantially more directly supervised local
action labels did not establish a transferable better score. The
short-horizon native ranking is a strong baseline; a direct energy
cost head is interesting, but predicting small carbon/discomfort
contrasts remains the blocker. This does not prove that V68 is
globally optimal. It establishes how this prespecified model family
performed across actual new simulator cases and why it must not be
substituted into the current controller.
