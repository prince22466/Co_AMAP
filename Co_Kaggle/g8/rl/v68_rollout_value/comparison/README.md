# Original V68 score vs learned scorer on matched simulator data

This experiment compares the original `_rollout_score()` scalar and the already
fitted action-value estimator on **the same 17 prospective intervention pairs**.
Nine rows from two training cases are used for scalar calibration; eight from
three predeclared holdout cases are used for every reported accuracy and choice
metric. No alternative states, extra candidate families, or newly tuned learned
model are introduced. This is a retrospective comparison on a previously
inspected pilot, not a fresh blind validation or a full-policy deployment.

## Reproduction

The data, original score replay, model artifact and evaluation are separate:

```bash
# From the directory containing train.py
python comparison/compare.py --out /tmp/rollout-comparison.json
python -m unittest discover -s comparison -v
```

[Original scores and verified replay](REPLAY.md) reproduce the native predicted
scores from exact prior decision states. The [prospective paired labels](../data/prospective/README.md)
contain actual measured simulator losses for V68 and an alternative first
command, followed by V68 continuation in both arms. The learned estimator is
loaded from its previously frozen [artifact](../results/prospective/model.json),
and its training-set signature must match. The [comparison report](report.json)
contains original-score source hashes, per-case results and every held-out
pair's prediction and realized outcome at each of the three horizons.

## What the comparison measures

- **Original native ranking:** compare the two candidate scalars from V68's
  own two-corner robust estimate (50-minute modeled operating cost plus signed
  terminal value). Lower is better. The actual V68 pipeline also has a minimum-
  gain fallback; original raw pair ranking is not necessarily the actual
  emitted command. The incumbent in the dataset is the actual emitted V68
  command, and its empirical paired change is zero by definition.
- **Original calibrated scalar:** for each measured horizon, fit a single
  nonnegative multiplier to the native challenger-minus-incumbent score
  difference, minimizing equal-scenario-weighted squared error on nine **train**
  pairs only, with no intercept. It preserves raw ordering if positive; a zero
  slope is a degenerate zero prediction. This makes scalar total MAE comparable
  without pretending native scores already have the measured label's units or
  that a scalar can supply separate component predictions. Its estimates are
  not how V68 actually selects actions.
- **Learned prediction:** the frozen model's three predicted component
  differences are evaluated against the three measured components. Sum the
  predicted differences to rank by total loss. Also evaluate the existing
  model's conservative joint-improvement/support gate, unchanged.
- **Actual outcome:** normalized challenger-minus-incumbent weighted loss
  over each horizon, divided by the incumbent total loss over that same window.
  This is measured in the simulator, not V68's opinion. Negative favors the
  challenger. Do not compare magnitudes across horizons without considering
  their different denominators.

MAE and the descriptive mean realized changes/regrets are averaged first over
pairs in each holdout case and then equally across the three cases. Correct
lower-loss choices and strict sign agreement are counts across all eight pairs;
zero is a tie/abstention, not automatic correct sign. For choice metrics, choose
V68 on a score tie and a paired truth tie counts either action as no worse.
Regret measures excess realized paired loss over a hindsight oracle that can
choose the better of these **two** actions. The unconstrained oracle may accept
increased discomfort. A separate material joint oracle requires lower energy
cost and carbon, no increased discomfort and at least 0.1% total saving.
All forecasts here apply to the **one** changed first action, not repeated
learned control. Paired windows overlap; they must never be added as episode
returns. The sample is too small to establish generalization or safety.

## Results: the original ranks better; no learned controller improvement

The raw original scores were recovered for all 17 paired decisions, with 1,560
pristine action checks and 4,476 exact incumbent outcome-window ticks (which
overlap). The two original global-argmin fallbacks occurred in training only.
No sampled alternative had a lower original score than the emitted incumbent,
including all eight held-out alternatives.

| Held-out outcome horizon | Original raw sign agreement | Learned total sign agreement | Actual better-total alternatives |
|---|---:|---:|---:|
| 50 minutes | **7/8 (87.5%)** | 5/8 (62.5%) | 1/8 |
| Four hours | **6/8 (75%)** | 3/8 (37.5%) | 2/8 |
| Through next opening | **7/8 (87.5%)** | 2/8 (25%) | 1/8 |

Zero predicts a tie on every pair and has **0/8 strict sign agreement** at each
horizon. Keeping the incumbent, however, has the same *decision correctness*
as original raw ranking here: 7/8, 6/8 and 7/8. The asymmetric challenger
sampling is important: this is not ranking every candidate from the original
candidate set.

### Total loss prediction (macro-case MAE; lower is better)

| Horizon | Zero paired change | Original scalar, train-calibrated | Frozen learned total |
|---|---:|---:|---:|
| 50 minutes | 0.01836236 | 0.01836236 | 0.01882852 |
| Four hours | 0.00193363 | **0.00185862** | 0.00205386 |
| Through next opening | 0.000439221 | **0.000355125** | 0.000556731 |

The original scalar calibration multipliers were 0, 0.163762, and 0.181778
respectively (using only the nine train pairs). The 50-minute calibration
degenerates to zero, not evidence that the original predicts exact measured
costs. Through opening, learned total MAE is 26.75% above zero and 56.77%
above the calibrated original. Although the learned component predictor has
smaller energy-cost and carbon MAEs than zero through opening, the increased
discomfort error makes the **total prediction worse**. The original scalar
does not directly predict the three measured components separately.

### Realized pair outcomes if the selected first action changed

| Horizon | Ungated learned switches | Actual total gains / losses | Mean realized paired total change vs V68 | Joint material opportunities |
|---|---:|---:|---:|---:|
| 50 minutes | 4/8 | 1 / 3 | +1.32416% | 0/8 |
| Four hours | 5/8 | 1 / 4 | +0.17159% | 0/8 |
| Through next opening | 7/8 | 1 / 6 | +0.04191% | 0/8 |

The percentages are case-balanced means of changes normalized to that pair's
incumbent horizon loss, **not percentage changes in a 30-day score**.
All three horizons have zero changes and exactly zero paired loss change for
the existing gated learner. That is abstention, not an improvement. The
original raw ranking also never switches on the sampled holdouts. The
unconstrained hindsight oracle sees very little opportunity through opening
(mean saving just 0.00046997% of incumbent paired loss, with increased
discomfort). The material joint oracle would choose V68 on every held-out
pair. **No promotion.** The data and original rank results suggest generating
better feasible candidates with measurable headroom and then collecting more
long-return training labels, rather than deploying this fitted scorer on
the restricted menu. Full 8,640-step paired deployment and safety checks
remain unevaluated.
