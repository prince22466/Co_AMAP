# Campaign4: active acquisition, generated layouts and learned state qualification
 
Large experiment artifacts are stored as checked gzip parts. From the project root, run `python residual/campaign4/unpack_artifacts.py` before using data/model/report links or reproducing the runs. See [artifact manifest](artifacts.json). 

Two separate supervised experiments were fixed before testing:
[main state qualifier](TRAINING_PROTOCOL.md) and
[shared multi-task room qualifier](MULTITASK_PROTOCOL.md). Both learn whether
to execute a promising native challenger from actual joint-material outcomes;
no manual building/city action decisions or fitted-on-test thresholds.
The broader data collection uses public official-procedure generated layouts
as well as stock layouts (see the collection provenance). These are local
simulator experiments, not hidden competition scores.

## Reproduction

Run from the main project directory containing `train.py`; NumPy and SciPy.
Both trainers filter the earlier campaign3 input to its **original development
rows only**. The fresh fit freeze rejects any new test rows.

```bash
python -c 'import json; from pathlib import Path; print("\n".join(x for x in Path("residual/campaign4/data/pairs.jsonl").read_text().splitlines() if json.loads(x)["split"]=="train"))' > /tmp/campaign4-fit.jsonl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python residual/campaign4/train_qualifier.py --data /tmp/campaign4-fit.jsonl --fit-only --out /tmp/campaign4-model
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python residual/campaign4/train_multitask.py --data /tmp/campaign4-fit.jsonl --fit-only --out /tmp/campaign4-multitask
python residual/campaign4/train_qualifier.py --frozen /tmp/campaign4-model --out /tmp/campaign4-model
python residual/campaign4/train_multitask.py --frozen /tmp/campaign4-multitask --out /tmp/campaign4-multitask
python -m unittest discover -s residual/campaign4 -p 'test_*.py' -v
```

Both models were frozen physically on the same complete 422 development
records / 115 states **before reading any new test outcome**. Main
[model](results/model.json) SHA-256 begins `f9ff0e67`; multi-task
[model](results_multitask/model.json) SHA-256 begins `5e1bf2e9`; both train
signatures begin `50d975fc`. The final evaluator verifies the canonical
training data against that signature and reloads the frozen model instead
of tuning or refitting it. Main and multi-task remain independent benchmarks.

### Development acquisition coverage (descriptive, not randomized rates)

| Source | Native matched labels / states | Material joint labels / positive states | Native top qualifying states |
|---|---:|---:|---:|
| Campaign3 development, prior random | 195 / 55 | 8 / 5 | 2 |
| New active development | 137 / 36 | 9 / 4 | 1 |
| New random-coverage development | 90 / 24 | 17 / 7 | 5 |

Fresh data comprises 227 labels, including 77 from generated building seeds
701/702 (zero material joint alternatives). Active and random draws differ in
context, quotas and candidate sampling. These observed counts **do not
demonstrate active enrichment**. Source-balanced training avoids simply
letting the larger active corpus dominate, and probability calibration uses
random-source out-of-fold predictions only, with nested layout/city exclusion.
Sampling metadata is retained for analysis but is not an inference feature.

### Frozen development results

| Benchmark | Selected model | Random OOF calibrated Brier | Actual component MAE (cost / carbon / discomfort) |
|---|---|---:|---|
| Main state qualifier | Native top-two, global linear, penalty 160 | 0.12396968 | .016348 / .013054 / .008716 |
| Shared multi-task | Native top-two, room encoder, penalty 160, component multiplier 0.5 | 0.12396968 | **.011346 / .008593 / .005993** |

The multi-task embedding learns better measured component magnitude estimates
from all outcomes, even when the binary joint target is false. But both final
random-OOF Platt fits have **zero logit multiplier** (intercept −1.90235):
qualification probabilities collapse to a constant ~12.98%, evidence of no
transferable confidence in those fitted scores. Nested calibration, model
selection and confidence learning precede test. Both models learn cutoff one
for the probability-only and more conservative component-uncertainty guards:
no OOF cutoff demonstrated qualifying gains on two random-coverage layouts
without violating choices. Do not equate better component MAE with an accepted
controller improvement.

## Locked fresh test: 142 alternatives across 40 states

All 22 planned cases completed: 369 fresh labels in 100 shared states, with
random/no-learned-score acquisition in all ten heldout case-days. The heldout
panel comprised 85 stock and 57 separate official-generated public-layout
labels (16 generated states), including unseen weather cities. Generated
fit seeds 701/702 and test seeds 801/802 are disjoint. Both frozen model
hashes remained unchanged on canonical combined evaluation. All **15 tests**
passed, including actual random-source/generated split, exact native menu,
training-only nested calibration, and multi-task gradient and permutation
invariance checks. See [main report](results/report.json) and
[multi-task report](results_multitask/report.json).

| Frozen decision rule | Actual switches | Material joint wins | Mean realized paired total change |
|---|---:|---:|---:|
| Emitted V68 | 0 | 0 | 0 |
| Original raw rank | 4 | 0 | +0.000193% |
| Native best challenger regardless of qualification | 40 | 1 | +0.134316% |
| Learned probability cutoffs (both) | 0 | 0 | 0 |
| Conservative component guards (both) | 0 | 0 | 0 |
| Main unmargined component diagnostic | 1 | 0 | −0.023465% |
| Multi-task unmargined component diagnostic | 5 | 0 | +0.180062% |
| Hindsight material joint oracle, sampled native top-two | 2 | 2 | −0.042495% |
| Hindsight material joint oracle, all observed challengers | 4 | **4** | **−0.121537%** |
| Hindsight unconstrained total oracle | 24 | 4 | −0.777082% |

Every test state retained the actual native-best challenger, so the
qualification result is not obscured by missing native-best labels. Both
calibrators produce constant probabilities, so their unconditional top-choice
result is a tie diagnostic, not model ranking evidence. The uncalibrated top
logit diagnostic has one material win in forty forced switches and worsens
mean total by +0.20836%. The main component-only diagnostic's one total gain
increases discomfort. Multi-task's five ungated switches produce two total
gains, three losses and three discomfort regressions. None of these diagnostics
qualifies as a safe policy.

### Measured component prediction MAE, random holdout

| Model | Energy cost | Carbon | Discomfort |
|---|---:|---:|---:|
| Zero prediction | **0.00591921** | **0.00412348** | **0.00175942** |
| State qualifier risk heads | 0.00767822 | 0.00530473 | 0.00415088 |
| Joint shared multi-task | 0.00628416 | 0.00434787 | 0.00232374 |

The shared multi-task model improves component estimation compared with the
main model on this fresh holdout as well, but all three MAEs remain worse
than zero. The actual heldout probability Brier is identical (0.0353671)
because both random-source calibrators collapsed to the same constant. No
model is selected after reading these test results.

### Layout/weather transfer and physical consumption headroom

| Random test cohort | States | Actual material oracle wins | Mean oracle total change |
|---|---:|---:|---:|
| Stock public layouts | 24 | 1 | −0.046301% |
| Separate official-generated layouts | 16 | 3 | −0.234391% |
| Known layout, unseen city | 8 | 0 | 0 |
| Unseen layout, known city | 8 | 0 | 0 |
| Unseen layout, unseen city (including generated) | 24 | 4 | −0.202562% |

There is one mixed test state and no material mixed opportunity. Even the
hindsight material joint oracle over all sampled candidates only reduces
weighted cost, carbon and discomfort by −0.066536%, −0.039116% and −0.015885%
of the respective paired incumbent's normalized total loss. These are
simultaneous actual short-window improvements. The shortlist oracle catches
only two of the four qualifying states, a real limitation of restricting
selection to the native top two.

[Physical audit](physical_audit.json) joins each reported frozen choice to
exact native receipt raw electric/gas kWh and occupied cold/hot room-step
outcomes. Reproduce with `python residual/campaign4/physical_audit.py`.
The material oracle's mean raw energy difference is **−0.00412 kWh** against
25.7113 kWh combined mean reference energy (−0.01602%): the normalized
weighted loss difference is not raw physical energy consumption. Both
models' confidence/guard choices give exactly zero raw kWh and paired loss
difference. No generated-layout model gain is demonstrated.

The separate au55 follow-through audit replays its fixed first accepted state
through an actual subsequent opening. Neither investigated alternative is
joint at 50 minutes, four hours or opening; the P10 short-window cost/carbon
saving reverses by opening while discomfort is already worse. This is a
separate diagnostic, not training data or validation of a learned selector.

All reported means are case/state-weighted single-intervention window
outcomes. They are **not 30-day loss or kWh changes**; the windows can overlap.
No accepted nonzero joint improvement or full paired-episode safety evidence.
Keep V68 unchanged.
