# Preregistered multi-action training protocol

The original controller, candidate generator and plant stay unchanged. Collect
several different feasible first commands from the same exact state, paired
against its emitted V68 incumbent. The observed three normalized component
returns are the training targets; no hindsight input or per-building rule
enters inference. The candidate alternatives are a sample of the original
menu, not the complete decision space.

**Weighting and splits.** Equal total weight per case, per retained state
inside the case, and per candidate inside the state. Keep every state intact.
Development is a crossed layout/city grid, so connected groups collapse to
one component. Instead validate each active (layout L, city C) cell exactly
once while fitting only development rows with both layout != L and city != C.
Omit other rows of L or C from that fit. No held-out case is used in this
selection. These crossed folds are correlated and are not independent
climate replications.

**Shared value model.** Estimate all three measured normalized advantages by
ridge, using both the absolute challenger-minus-incumbent targets and the
within-state contrasts between observed challengers. Estimate a scalar
nonnegative calibration of the original native score delta and optionally a
bounded ridge residual on actual total advantage using the same contrast
objective. A prior-only scalar is included in the grid. Candidate features
are the causal physical/context/command features of the previous rich
model. No case, layout or city ID is an input. Fold means/scales, coefficients,
prior multipliers and residual caps are fitted on that fold's train only.

Predeclared numeric grid: L2 penalty 10, 40, 160, 640; state-contrast loss
weight 0, 1, 4; scalar residual on/off. Select by grouped OOF component-aware
choices: fewest actual non-material/non-joint proposals, then greatest
realized compliant saving, then lowest mean component MAE relative to zero,
then lowest unconstrained listwise regret; prefer stronger regularization
and the simpler prior-only case on ties. The component-aware rule requires
all three predicted component signs to meet the user condition and predicted
total and sum of components to save at least 0.1% of the paired incumbent
total. Pick at most one candidate per state, minimizing its predicted total.

**Learned qualification and uncertainty.** A separate logistic classifier
learns the actual joint material qualification label from the same context
features. Estimate a smoothed train prevalence offset and fit a regularized
logistic correction; use OOF Brier error to choose L2 from the same fixed
grid. Its output is a qualification probability, not a component cost.
From OOF actual-minus-predicted errors, use the worst optimistic error per
component and total as an empirical upper margin; state-correlated errors do
not establish statistical confidence. OOF support checks use only the fold
training states, with a data-derived second-nearest-other-layout radius in
the same physical regime. Choose a probability cutoff from the OOF
probabilities and 1 (abstention), maximizing compliant OOF savings subject
to no violating proposals and qualifying gains across at least two
development layouts. If no such cutoff exists, abstain.

**Acceptance.** Compare one predicted choice per state to actual V68, raw
original ranking over the same sampled alternatives, calibrated scalar prior,
ungated learned total ranking, predicted-component ranking, qualified
rank/guard, unconstrained hindsight oracle and actual material joint oracle.
Use case/state-balanced actual mean loss, component changes and state-level
regret; also report pair-level prediction errors and within-state ordering.
Require genuine improvements across multiple unseen test layouts without
higher discomfort or energy/carbon. No short-horizon result establishes
next-opening safety or full-policy 8,640-step performance; missing coverage
and zero accepted changes block promotion.
