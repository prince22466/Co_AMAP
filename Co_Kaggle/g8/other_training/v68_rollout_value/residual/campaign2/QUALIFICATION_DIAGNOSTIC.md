# Separate joint-qualification ranking diagnostic

Freeze before reading campaign2 holdout outcomes. Use the already-selected
joint-material logistic classifier and its crossed-development OOF probabilities.
Without changing the numerical guard, test a research diagnostic which ranks
supported sampled candidates by highest predicted joint-material probability.
Learn a probability cutoff on OOF development choices only: maximize actual
compliant savings subject to zero nonqualifying switches and qualifying
gains across at least two layouts; otherwise abstain. A separate raw top
probability choice illustrates ranking even if the learned cutoff abstains.

This diagnostic deliberately does **not** substitute a probability for the
numeric upper-error-margin safety guard. Short-horizon actual qualification,
especially when selected from OOF training labels, is not a guarantee of
future comfort or energy savings. Do not select any cutoff on heldout
results, and do not deploy the classifier-only ranking.
