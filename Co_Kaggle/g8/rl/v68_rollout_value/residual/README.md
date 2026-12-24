# Train a bounded residual and a cost-sensitive candidate ranker

**Research only.** Continue beyond the original supervised scorer without
replacing V68. Learn from actual paired simulator returns, retain the native
physical candidate scorer as a prior, avoid city/building-specific rules, and
evaluate entire held-out layout/weather groups. These models do not claim
to be genuine deployed RL policies or improvements to a full competition
episode.

## Reproduce

From the directory containing the original `train.py`:

```bash
python residual/train_residual.py --panel archive
python residual/train_ranker.py --panel archive
python residual/train_residual.py --panel prospective
python residual/train_ranker.py --panel prospective
python residual/train_residual.py --panel fresh
python residual/train_ranker.py --panel fresh
python residual/evaluate_mixed.py
python -m unittest discover -s residual -p test_residual.py -v
```

All fits use CPU NumPy. Use `--out` for alternative result directories.
The numerical model and ranker are distinct artifacts; the ranker reads the
corresponding frozen numerical model to evaluate its existing guard, not to
alter it. [Results](results/) preserve the selected models, train-only model
selection, paired predictions, and held-out cost/carbon/discomfort outcomes.

## Method and acceptance

**Numeric residual.** Fit a shared nonnegative multiplier through the origin
on the native challenger-minus-incumbent score to predict the measured
normalized total advantage. Fit a ridge correction to the remaining actual
errors, bounded by the largest training residual. Separately fit three
regularized component risk heads to actual energy-cost/carbon/discomfort
labels. They are direct risk forecasts, not an invented decomposition of the
original scalar and do not have to sum to the residual total prediction.
Learn one mapping across layouts, using causal physical context and command
contrast features. City, building, case, and future outcomes never enter it
as predictors.

**Probability ranker.** A separate [predeclared logistic experiment](RANKER_PROTOCOL.md)
predicts lower-total-loss labels. Weight wrong decisions by measured loss
magnitude, fit a positive native-score prior and regularized residual
probability model, and select threshold and penalty by grouped development
regret. Its cost-weighted probabilities are not calibrated population
frequencies or predicted cost. Both experiments allow **prior-only** to win
model selection; a new model complexity is not a goal in itself.

**Selection and guard.** Share no train and test weather strip, reject
overlapping same-city weather exposures, and explicitly declare known-layout
evaluation. Model selection leaves out whole connected development groups
sharing building layout or weather city; select only from actual out-of-fold
development regret and MAE. Choose component regularization by relative OOF
component MAE. The numerical guard learns cross-layout support limits from
observed nearest-layout distances and the worst optimistic OOF error.
If fewer than three independent development groups exist, abstain. A guard
proposal must predict lower weighted cost and carbon, no increased discomfort,
and at least 0.1% material total savings after its error margin. No manual
per-city thresholds or trained-on-test corrections. These gates are
exploratory, not calibrated safety guarantees.

Report raw original rank, emitted V68 (no change), calibrated prior, learned
rank, guarded choices, and two-action oracle. For rank transfer require
strictly lower regret than native raw, calibrated prior and V68 across the
panel, with benefit on at least two genuinely unseen layouts. For controller
promotion require material joint gains without discomfort regression, repeated
full 8,640-step paired episodes, and no worst-room or reopening regression.
No panel here satisfies controller promotion. A loss-regret win alone is not
a joint energy/carbon improvement.

## Results: independent fits, never pooled

| Panel | Development / holdout | Numerical total MAE vs calibrated prior | Numerical ranking |
|---|---:|---|---|
| Historical cooling, 50m | 32 / 32 | 0.00548324 = prior | prior-only, 25/32 |
| Historical cooling, 4h | 32 / 32 | 0.000432678 = prior | prior-only, 21/32 |
| Earlier prospective, 50m | 9 / 8 | 0.0183624 = prior | prior-only; zero slope |
| Earlier prospective, 4h | 9 / 8 | 0.00185862 = prior | prior-only, 6/8 |
| Earlier prospective, through opening | 9 / 8 | 0.000396614 vs 0.000355125 | α40, 5/8 vs native 7/8 |
| Fresh heat/cool, 50m | 11 / 12 | 0.00625157 vs 0.00537859 | α640, 5/12 vs native 6/12 |

The archived original proxies are reconstructed from exact observed features,
not recovered historical score logs. The earlier prospective scores have exact
incumbent-outcome replay evidence. Both holdouts have been studied previously.
Neither is blind external validation. See [the comparison provenance](../comparison/).

### Fresh 50-minute panel

Eight predeclared case-days were run; six produced usable pairs, with 11 fit
(4 heating, 7 cooling) and 12 holdout (8 heating, 4 cooling). Both planned
mixed cases **rm4 and rm8 produced zero sampled mixed pairs**. They remain in
the receipts and are not replaced. See [capture data](data/). Only two
independent connected development groups remain; the conservative uncertainty
guard abstains. No next-opening or 30-day outcomes were collected on this
panel.

The logistic learner selected prior-only score probability plus a learned
threshold from grouped development folds (0.4682717). This is a genuine
learned decision calibration, not a new contextual neural controller:
no residual coefficients were selected for this panel.

| Holdout 12 action pairs | Native raw rank | Numeric residual | Probability ranker |
|---|---:|---:|---:|
| Correct lower-total-loss choices | 6 | 5 | **9** |
| Switches | 0 | 3 | 9 |
| Actual total wins / losses | 0 / 0 | 1 / 2 | 6 / 3 |
| Mean normalized paired total change | 0 | +0.03240% | **−0.35368%** |
| Material joint wins | 0 | 0 | 0 |

The ranker reduces realized regret on both unseen holdout layouts (5 and 7);
its case-balanced average total change is −0.27241% on the heating pairs and
−0.51621% on the cooling pairs. It is not safe to deploy: selected actions
increase the weighted energy-cost and carbon components by +0.51985% and
+0.13889% of the incumbent paired total loss, respectively, and reduce
discomfort by −1.01241%. Two selected pairs worsen discomfort. Even
hindsight has zero material joint opportunities in the sampled menu. All
guarded decisions remain V68. These percentages are normalized
single-intervention window changes, not whole-building 30-day loss changes.

### Mixed addendum: frozen extrapolation diagnostic

A second [activation-selected mixed-load collection](data/mixed_addendum/)
produced **zero mixed training pairs** and three mixed holdout pairs from one
unseen layout. The numerical and probability models were frozen before
scoring this separate extension: no fit, no threshold change. Native raw
ranking gets 1/3 lower-loss choices; both frozen learned rankers get 2/3.
Both would select all three alternatives, achieving mean normalized total
change −0.02899%; two are joint but sub-material wins, and none qualifies for
promotion. The guard abstains on every row. One activation-selected layout
cannot establish mixed-load generalization.

**Next stage:** expand prospective data to multiple feasible alternatives per
matched state. Learn candidate ranking and component risk from that observed
within-state choice set, not just one handpicked rival. Keep uncertainty
calibration, disjoint transfer cases, next-opening rebound checks and
full-episode acceptance separate from short-horizon ranking.

Next larger panel: [Campaign2 model results](campaign2/MODEL_RESULTS.md) records 199 paired labels and 18 locked heldout decision states. Four states do have material joint oracle headroom, but the learned model cannot yet select them safely. Campaign3 is a distinct follow-up, not a retune of the frozen test.
