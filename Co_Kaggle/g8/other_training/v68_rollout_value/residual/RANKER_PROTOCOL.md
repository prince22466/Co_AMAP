# Preregistered separate cost-sensitive pairwise logistic ranker

This is a distinct experiment from the bounded numerical residual predictor.
Use exactly the same development rows, connected layout/weather-city folds,
and held-out cases. Model inputs are the same causal context/candidate
features, never city/layout IDs or future measurements. The target is whether
the challenger actually has lower *total* normalized loss. Weight each binary
target by its absolute measured total advantage and equal-case weight, so
wrong decisions with larger realized cost matter more than tiny differences.
The logistic output is a model probability under cost weighting, not a
predicted operating/terminal cost or a calibrated population frequency.

Fit a nonnegative logistic prior slope against the native score difference
on train only. The prior has zero intercept (positive native delta favors
the incumbent). Fit a regularized logistic residual over its offset.
Select L2 penalties 10, 40, 160, 640 or prior-only, and a probability selection
threshold, by out-of-fold *realized pair regret* on grouped development.
Threshold candidates are observed OOF probabilities, 0.5 and 1 (no switches);
larger thresholds and stronger penalties win exact regret ties. No threshold
or parameter comes from a held-out result. Use the same frozen design for all
panels separately. No forced switch, no case-specific rule. A zero-group or
single-group calibration falls back to prior-only at 0.5.

Report native rank, prior rank, selected ranker's hypothetical choices and
separate existing numerical-model guard intersection. The ranker does not
replace the component predictions, rebound checks, or full policy gates.
The fresh mixed-only addendum is a separate transfer diagnostic; no fitting
or selection on its outcomes. The protocol is fixed before evaluating the
fresh held-out action losses.
