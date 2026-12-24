# Predeclared state qualification with active development acquisition

Goal: learn whether to override the emitted V68 incumbent with a promising
native challenger. Previous wider rankers learned probability signals yet
abstained on actual joint material improvement. This experiment targets the
state-level override directly. Two predeclared proposal sets: lowest native
score among captured distinct alternatives, or the two lowest. Each proposal
gets the actual material-joint binary target (cost and carbon lower,
discomfort not higher, total saving at least 0.1% of its matched incumbent
window loss). Choose at most one candidate per state, not independent pair
switches. Candidate shortlist is not a hand-written control rule; the
qualification probability, selection and confidence cutoff are learned.

## Data, acquisition and splits

Pool **only** campaign3's original development records with new campaign4
development records. No previous holdout examples, even exploratory ones,
enter fitting or calibration. New acquisition includes independent random
coverage and active development states selected using frozen-model predicted
qualification/disagreement; new test is prospectively locked random coverage.
Preserve source/selection records and classify active vs random separately.
Active examples enrich useful signals; conditional quota/draw probabilities
are not inverse population weights. Give equal total weight per development
source (prior random, fresh random, fresh active), case within source, state
within case, and retained proposal within state. Never treat active positive
rates as unbiased frequencies. Test evaluates random states only, equal
case/state weight.

Crossed layout/city development folds exclude **all** rows from the validation
layout and city across both corpora. Each state stays intact. The same
physical features are used across layouts; no building/city/room IDs,
acquisition choice scores or future measurements enter inference. State menu
summary uses the retained native alternatives for both corpora; historic
campaign3 does not contain all original menu scores. Precisely document this
sampled-menu limitation, which may affect active versus random transfer.

## Models and confidence learning

Shared binary logistic state/proposal qualifier, with a nonnegative original
native-score margin prior learned from actual qualification. Fit residual
logits with either regularized linear global context or the four-unit shared
ragged-room encoder (mean + smoothmax, no room order). Include prior-only
baseline. Add state-menu score distribution and proposal rank features
computed before shortlist. L2 grid 1, 10, 40, 160. Fit direct three-component
ridge risk heads on training labels using the same normalized global inputs
and learned room embedding where available; no invented decomposition of
native scalar. These are normalized measured predictions, while logistic
outputs are qualification probabilities.

Learn monotone regularized Platt calibration from out-of-fold **random-source**
logits/labels only, not active positive rates. For threshold selection use
nested crossed calibrators: construct inner OOF random scores using models
fitted entirely within each outer fold training set, so neither the outer
validation layout nor city can enter model or calibration. Reusing other
outer-fold scores for this step would indirectly leak validation labels.
The final calibrator uses only random full-development OOF scores. Estimate support from second
closest other-layout analogues in same thermal regime, using fold-trained
feature normalization. Learn conservative component upper-error margins from
OOF random actual-minus-predicted errors. These empirical margins and
calibration are not guaranteed confidence bounds, and folds are correlated.

Select a research probability cutoff using crossed OOF actual proposal
qualification: zero nonqualifying switches across OOF sources, qualifying
wins in random coverage on at least two layouts, maximize source-balanced
random compliant savings; otherwise abstain. A separate stricter guard also
requires the proposed component upper margins jointly qualify, with its own
OOF cutoff learned under the same evidence condition. Fit architecture,
regularization and shortlist selection by OOF guarded compliant savings,
then probability-only qualifying savings, then random OOF Brier error and
component MAE. Prefer simpler architecture and shorter shortlist on ties.
No test threshold tuning. Calibration scores do not prove safety.

Evaluate the frozen selection, architecture/shortlist ablations, emitted V68,
raw original rank, lowest sampled native challenger without qualifier,
material joint oracle and unconstrained oracle over the observed choices.
Report positive-state coverage and mean actual E/C/discomfort/loss on random
holdout, by known/new layout and weather city, with generated layout cohort
kept distinct if available. A classifier-only ranking win is research, not
controller promotion. Missing material nonzero wins, worst-room/reopening
checks or full 8,640-step paired validation blocks promotion.
