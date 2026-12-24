# Predeclared correlated empirical joint return distribution

The goal is to learn actual energy-cost, carbon and discomfort outcomes and
their **joint** uncertainty, rather than a classifier of rare joint wins or
three independent probability factors. No city/layout/room identity is a
predictor. No future measured state, actual opening time/horizon length or
selection metadata enters inference. All learned model parameters use prior
**development only** plus new development. The independent random blind panel
stays untouched until fitting and calibration freeze.

## Data and horizons

Use campaign3 and campaign4's original development rows with the compatible
causal global and ragged-room schema. Exclude all earlier holdout data. Merge
exactly replayed prior development 50-minute winner/nonwinner audit rows by
source campaign/state/candidate and verify their identical short labels and
causal features; keep each short label once. New four-hour and verified
opening targets on those rows are **outcome-selected development audit**,
not random calibration examples. Prospective random development and blind
holdout are separate case-days and sources. Missing opening labels remain
missing; never replace by four-hour/zero. Primary intended target is actual
normalized returns **through the next occupied opening**, with complete
50-minute and four-hour diagnostics separate. Do not sum different horizon
normalizations. Report attempted states, complete labeled states and any
partial candidate menus.

## Mean and residual learning

Predict the three actual normalized components jointly via a masked
multi-horizon supervised component model. Candidate families: zero mean
baseline, regularized global linear, or global plus a four-unit shared
permutation-invariant learned room encoder (mean/smoothmax pooling). Separate
output heads for 10, 48, opening, sharing the room embedding. Component target
RMS, feature normalization and parameters are fitted on train only. Equal
source/case/state/candidate weights **per available horizon** and equal
weight per horizon keep short-only prior data from dominating. L2 grid
10,40,160. Original robust native score is a causal input and separate raw
rank baseline, not decomposed into invented measured components.

Crossed layout/city outer development folds exclude every row of validation
layout AND city across all data sources, retaining whole states. Within each
outer training set perform inner crossed fits to produce random-source
out-of-group **vectors** e = measured components - predicted mean. The
outer validation query and residual bank context use outer-train normalized
global features and mean normalized room context (permutation-invariant).
Neither outer-validation labels nor outcome-selected/active residuals enter
its probability bank. The latter can inform the fitted mean, not population
qualification frequency. This nested structure avoids borrowing errors from
models that trained on the outer validation group.

Estimate a conditional empirical distribution by adding each bank's
**joint three-component residual vector** to the query mean. Weight whole
vectors by Gaussian-distance kernel in causal standardized context, with
random-source/case/state balance. Learn bandwidth from random development
OOF (grid factors 0.25,0.5,1,2,unweighted around median nearest-other-layout
distance learned within bank). Do not assume component independence or fit
Gaussian outcome tails. Probability of actual material qualification is the
weighted fraction satisfying all joint conditions; expected joint benefit is
weighted gain on those samples only. Report effective residual-state/layout
counts and whether learned second-other-layout support radius exists.
Calibration/selection never uses audit/active residuals as random examples.

## Selection, evidence limits and evaluation

For each horizon, derive a probability cutoff from supported random OOF
top-state values (plus abstention) and rank eligible proposals by predicted
expected joint benefit. Require zero actual nonqualifying OOF selections
and actual joint gains in random coverage on at least two layouts; maximize
actual compliant savings; otherwise abstain. A stricter diagnostic requires
all eligible empirical vectors qualify in addition to the learned cutoff.
Model/bandwidth selection uses random OOF joint qualifying savings, then
complete probability coverage (do not reward dropping difficult states),
then Brier and component MAE. Opening is primary only when random OOF distribution
coverage exists across multiple layouts with positive and negative outcomes;
otherwise select the shorter diagnostic horizon with sufficient evidence and
mark long predictions exploratory. No calibrated opening claim from sparse
or outcome-selected labels. Empirical support and thresholds are not safety
guarantees; no test retune.

Freeze the mean parameters, full-development random OOF correlated residual
bank, support, bandwidth and cutoff before reading the fresh blind outcomes.
Compare emitted V68, original raw sampled rank, zero/learned means, expected
joint ranking, confidence selection and hindsight joint oracle per horizon.
Evaluate only complete labeled sampled states for a horizon's ranking; report
missing opening/partial states and source-layout/weather cohorts. No nonzero
joint opening gains across multiple unseen test layouts, no worst-room and
rebound evidence, or no full paired 8,640-step episodes means no promotion.

Materiality is normalized to the incumbent's total loss at each horizon.
A longer denominator can dilute a persistent absolute saving. Report joint
signs irrespective of materiality (including a hindsight sign-only oracle)
and keep absolute weighted/raw outcomes in the collection receipts; do not
call normalized dilution a rebound or relax the learned material cutoff.

### Isolated before/after scalar and ranking diagnostic
Before opening the blind data, fit a single nonnegative zero-anchored
least-squares conversion per horizon from the original native score delta to
measured normalized total delta, using the same source/case/state/candidate
weights as the component learner. It is an **evaluation baseline**, never a
candidate chooser or a factor decomposition. Record its development signature.
On the unchanged blind sampled menu, compare total MAE vs that fitted native
scale and zero, component MAE vs zero, raw native order vs learned mean order
including the zero incumbent (show predicted ties), actual best-action hits
and regret. Separately report raw absolute weighted differences and electric
and gas kWh plus occupied-room safety of each actual selection. No changed
model, cutoff, selection or post-test calibration.
