# Campaign3: learned room-aware material-joint choice model

See the [frozen protocol](TRAINING_PROTOCOL.md) and [collector](README.md).
This stage learns a listwise oracle-ok candidate choice, not an absolute cost,
from actual matched simulator returns. The new room encoder shares a trained
per-room map, mean and smooth-maximum pooling; the same weights apply to all
room counts and buildings. No room ID, city ID, layout ID or future measured
state is included. This is offline supervised research, not a deployed RL
controller.

## Reproduction

Large frozen artifacts are committed as lossless gzip files. From the directory containing train.py, run `python residual/campaign3/unpack_artifacts.py` first; it checks hashes and restores the exact original bytes. See [artifact manifest](artifacts.json).

Run from the main project directory containing `train.py`; NumPy and SciPy
are required. The fitted software versions and optimizer status are in the
artifacts.

```bash
# Development-only freeze, recreated from the now-complete data:
python -c 'import json; from pathlib import Path; print("\n".join(x for x in Path("residual/campaign3/data/pairs.jsonl").read_text().splitlines() if json.loads(x)["split"]=="train"))' > /tmp/campaign3-fit.jsonl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python residual/campaign3/train_softmax.py --panel fresh --data /tmp/campaign3-fit.jsonl --fit-only --out /tmp/campaign3-model
python residual/campaign3/train_softmax.py --panel fresh --frozen /tmp/campaign3-model --out /tmp/campaign3-model
python -m unittest discover -s residual/campaign3 -p test_softmax.py -v
```

The [actual model](results/fresh/model.json.gz) and
[development report](results/fresh/development_report.json.gz) were frozen on
195 candidates from 55 retained training states across the 12 planned train
case-days **before any heldout outcome was read**. `zp15` yielded zero
eligible pairs and remains recorded. There were 112 cooling, 75 heating and
8 mixed training labels, with ragged room counts 6, 7, 9 and 10; eight
material joint alternatives occurred across just five states.

### Development-only architecture selection

| Architecture | OOF correct material-oracle class | Cost-weighted OOF NLL ↓ | Selected penalty |
|---|---:|---:|---:|
| Native-score prior | 40/55 | 1.31555 | Prior only |
| Global linear listwise | 48/55 | 0.81083 | 10 |
| Shared room encoder + global | **51/55** | **0.73211** | 10 |

The learned room architecture wins crossed development selection; its 221
residual parameters converged. Always choosing the incumbent would already
be correct for 50/55 states, so class accuracy alone is not strong evidence
of deployment value. All three learned confidence cutoffs abstain after OOF
calibration; none achieves zero violating proposals with qualifying gains on
two layouts. There are 69 supported OOF candidate pairs; the derived final
support radii cover heating and cooling but not mixed load. Each family's
frozen ablation is preserved, independently selected on development only.

### Earlier, already-inspected campaign2 global prototype

[Separate descriptive results](results/campaign2_diagnostic/report.json.gz):
within its architecture family, a global linear listwise model with penalty
160 predicts one actual material joint win by ungated argmax on the 18
inspected campaign2 heldout states (mean paired total −0.21453%). However,
the overall crossed development selection favored prior-only and all
learned cutoffs abstained. This is not fresh validation and did not determine
the locked campaign3 architecture selection.

## Locked fresh test: 110 candidate labels / 30 decision states

Final capture has 305 candidates and 85 shared states in all 18 cases. The
frozen development signature matched exactly; the model SHA-256 remained
`4cca56f957302a7b64a53f4aab5707b177ba15881046a0dbc2f3de8b4b3e2caf` after
heldout evaluation. Nine collection/model tests pass. See the
[full frozen evaluation](results/fresh/report.json.gz) including heldout ablations,
probabilities, actual returns and cohorts. Test contains 38 heating and 72
cooling candidate labels, room counts 6, 9 and 10; **no mixed holdout**.

| Frozen architecture / ungated argmax | Native prior | Global listwise | Room-aware listwise |
|---|---:|---:|---:|
| Correct oracle-class choices | 19/30 | 23/30 | 24/30 |
| Cost-weighted oracle NLL ↓ | 1.18077 | 1.10092 | **1.08144** |
| Switches | 6 | 2 | 1 |
| Actual total wins / losses | 2 / 4 | 2 / 0 | 1 / 0 |
| Material joint wins | 0 | 0 | 0 |
| Mean normalized paired total change | +0.08554% | −0.06029% | −0.03248% |

Always retaining emitted V68 is already correct on 25/30 material-oracle
classes, with zero paired loss change. Lower NLL and fewer bad switches are
real predictive signals, but not a sufficient controller win. The selected
room argmax would decrease weighted energy-cost and carbon by −0.03795% and
−0.00915% of each incumbent's total normalized window loss, but **increase
discomfort by +0.01463%**. Global argmax also increases discomfort. The
confidence selections of all three frozen architectures commit zero switches,
so actual paired change is zero, not improvement. No material joint win was
realized by any argmax model.

### New actual headroom and where ranking fails

The material joint hindsight oracle chooses five of the 30 states and would
realize a case/state-balanced mean normalized paired change of **−0.95359%**:
cost −0.53417%, carbon −0.26214%, discomfort −0.15728%. It makes one genuine
material choice in the known-layout/new-city cohort, one in the unseen-layout/
known-city cohort, and three in the unseen-layout/new-city cohort. The latter
cohort's mean oracle total change is −2.29390%. The unconstrained hindsight
oracle would choose 17 states and save −1.51243%, but does not enforce the
joint condition.

An instructive diagnostic: blindly executing the native top challenger in
every state would capture all five material joint states in this holdout,
but make 25 nonqualifying switches, so it is **not** a policy. The room
model's unconditional top-challenger ordering captures only two of those
joint states. In development the native top captured only two of five
actual qualifying states, so the apparent holdout recall is not a robust
claim either. Learning **when** to qualify a promising challenger, alongside
its ranking, needs richer positive training evidence. Randomly increasing
candidate labels from 133 to 195 did not increase positive development
states (nine in campaign2, five here). A promising next research direction is
learned uncertainty/disagreement-driven training-state acquisition combined
with randomized coverage, evaluated on fresh untouched scenarios, rather than
manual per-building rules.

No ablation was selected using these heldout outcomes. Room pooling is a
real learned architecture and improves probability estimation here, but the
user's hard joint energy/carbon/comfort requirement is unmet. All changes are
normalized 50-minute first-action outcomes, not full-policy 30-day scores.
Worst-room and next-opening safety and 8,640-step paired deployment remain
unverified. **No promotion.**
