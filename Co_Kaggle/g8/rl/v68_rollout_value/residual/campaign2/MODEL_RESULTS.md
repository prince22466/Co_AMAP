# Campaign2: real joint headroom, learner fails to identify it

199 verified candidate labels: 133 development over 36 states, 66 held-out over
18 states. All 18 predeclared case-days completed. Each state has a shared
emitted V68 reference and distinct feasible first-action alternatives. See
[collection receipts](README.md), [training protocol](TRAINING_PROTOCOL.md),
and [qualification diagnostic](QUALIFICATION_DIAGNOSTIC.md).

The [model](results/model.json) and [development selection](results/development_report.json)
were frozen from the twelve complete development captures **before reading any
holdout outcome**. The qualification cutoff was also frozen before holdout.
Final evaluation checks the exact training signature and uses those artifacts
without refitting. Eleven model and collection tests passed. The full
[test report](results/report.json) and [qualification report](results/qualification_report.json)
contain each candidate prediction, actual outcome, selected command and cohort.

## Reproduction

From the project directory containing `train.py`:

```bash
# To reproduce development-only freezing from the now-complete dataset:
python -c 'import json; from pathlib import Path; print("\n".join(x for x in Path("residual/campaign2/data/pairs.jsonl").read_text().splitlines() if json.loads(x)["split"]=="train"))' > /tmp/campaign2-fit.jsonl
python residual/campaign2/train_listwise.py --data /tmp/campaign2-fit.jsonl --fit-only --out /tmp/campaign2-model
python residual/campaign2/qualification_diagnostic.py --data /tmp/campaign2-fit.jsonl --freeze-only --frozen /tmp/campaign2-model --diagnostic /tmp/campaign2-model/qualification_freeze.json
python residual/campaign2/train_listwise.py --frozen /tmp/campaign2-model --out /tmp/campaign2-model
python residual/campaign2/qualification_diagnostic.py --data residual/campaign2/data/pairs.jsonl --frozen /tmp/campaign2-model --diagnostic /tmp/campaign2-model/qualification_freeze.json --out /tmp/campaign2-model/qualification_report.json
python -m unittest discover -s residual/campaign2 -p 'test_*.py' -v
```

## Model selection and observed test outcomes

Development: 37 heating, 88 cooling, 8 mixed rows. Sixteen material joint
alternatives appeared across nine development states and all four training
layouts. Crossed CV excluded both the validation layout and city in each fold.
It selected component ridge penalty 40, contrast weight 0, and a **prior-only
scalar total** (original score calibrated by positive multiplier 6.35634).
Qualifier penalty 640 won OOF Brier selection. Neither the conservative guard
nor the standalone probability cutoff had compliant OOF gains on two layouts
with no violating choices, so both learned to abstain.

| Choice rule | Switches | Correct lower-loss choices | Material joint wins | Realized mean paired total change |
|---|---:|---:|---:|---:|
| Emitted V68 | 0 | 9/18 | 0 | 0 |
| Original raw rank | 1 | 8/18 | 0 | +0.00385% |
| Learned total rank (prior-only) | 1 | 8/18 | 0 | +0.00385% |
| Predicted component rank | 0 | 9/18 | 0 | 0 |
| Highest qualification probability without cutoff | 18 | 5/18 | 1 | +1.00614% |
| Learned qualification cutoff / conservative guard | 0 | 9/18 | 0 | 0 |
| Hindsight material joint oracle | 4 | 12/18 | **4** | **−0.49127%** |
| Hindsight unconstrained total oracle | 9 | 18/18 | 3 | −0.63072% |

Raw original ranking differs from emitted V68 because V68 also has a
minimum-gain fallback. Its single would-be switch worsens total loss and
discomfort. The learned total head duplicates this ranking, giving 122/156
correct within-state pair comparisons (including the incumbent). Its total
MAE 0.0138604 improves over zero (0.0181557) **only because the calibrated
original score improves**; the selected residual is disabled. The direct
component model cost/carbon/discomfort MAEs were 0.0125653 / 0.00626906 /
0.00636440, versus zero's 0.0116768 / 0.00663515 / 0.00323682. Discomfort
prediction is inadequate. The highest-probability diagnostic would make
17 nonqualifying switches, 13 total regressions and seven discomfort
regressions. Both calibrated guards commit none: abstention, not success.

## Actual joint opportunity now exists

Six material joint alternatives across four held-out states yield a hindsight
one-choice-per-state mean cost −0.18361%, carbon −0.22303%, discomfort −0.08463%,
and total −0.49127%. All are simultaneous measured component improvements,
relative to each pair's incumbent total loss.

| Heldout cohort | States | Actual material joint oracle wins | Mean oracle total change |
|---|---:|---:|---:|
| Known layout, unseen city | 6 | 1 | −0.33156% |
| Unseen layout, known city | 6 | 0 | 0 |
| Unseen layout, unseen city | 6 | 3 | −1.14226% |

Heating and cooling holdouts each have two material joint states. There are
26 heating and 40 cooling alternatives but **no heldout mixed examples**;
mixed-load generalization is untested despite eight mixed development rows.
All means are equal-case/state averages of normalized, 50-minute,
single-intervention outcomes: **not 30-day score changes**. Windows overlap,
and the oracle may only choose sampled alternatives. Worst-room safety, next
opening rebound and 8,640-step closed-loop gains remain unverified.
**No promotion.** Candidate headroom now exists in unseen layouts; learning
which candidate merits selection remains the bottleneck.
