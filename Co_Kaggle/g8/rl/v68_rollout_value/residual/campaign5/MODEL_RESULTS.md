# Campaign 5: does the next occupied opening change which action is best?

Large experiment artifacts are stored as checked gzip parts. From the project root, run `python residual/campaign5/unpack_artifacts.py` before using data/model/report links or reproducing the runs. See [artifact manifest](artifacts.json).

**Question.** V68 ranks actions for each air-handling unit using a short
physics rollout and terminal approximation. Can a learned score predict
the measured long consequence of changing *one* native action, while the
rest of the building and all subsequent actions continue to use V68?

**What the learner sees.** A proposed choice and emitted incumbent in the
same state, the native short scores/parts, current weather/thermal/action
state, a summary of the sampled alternatives and the current causal
per-room vectors. Room count may vary. Identity of a city, building and
room, acquisition metadata, future readings, realized opening and future
simulation duration are not predictor inputs.

**What it predicts.** Expected changes in weighted energy cost, carbon
and discomfort, each divided by the *incumbent's total measured weighted
loss for that horizon*. It estimates correlated uncertainty from entire
out-of-group residual vectors. Return labels are kept separate for 50
minutes, four hours, and the cutoff after the next occupied opening;
a missing verified opening is not treated as an outcome of zero. These
are local competition-simulator returns, not field measurements, hidden
leaderboard outcomes, or closed-loop policy evaluation.

## Reproduction

Restore earlier exact gzip artifacts if needed. From the project root
containing `train.py`:

```bash
python residual/campaign3/unpack_artifacts.py
python residual/campaign4/unpack_artifacts.py
python -c 'import json;from pathlib import Path;p=Path("residual/campaign5/data/pairs.jsonl");print("\n".join(x for x in p.read_text().splitlines() if json.loads(x)["split"]=="train"))' > /tmp/c5-fit.jsonl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python residual/campaign5/compare_native.py --fit-only --data /tmp/c5-fit.jsonl --model-dir /tmp/c5-frozen
python residual/campaign5/train_distribution.py --fit-only --data /tmp/c5-fit.jsonl --out /tmp/c5-frozen
python residual/campaign5/train_distribution.py --frozen /tmp/c5-frozen --out /tmp/c5-frozen
python residual/campaign5/compare_native.py --data residual/campaign5/data/pairs.jsonl --model-dir /tmp/c5-frozen
python -m unittest discover -s residual/campaign5 -p 'test_*.py' -v
```

[Predeclared training, validation and acceptance criteria](TRAINING_PROTOCOL.md)
and [collector protocol and simulator requirements](README.md). The sampled-
menu comparison holds candidate generation, physics propagation and fallback
fixed. As in earlier campaigns, original *raw ranking*, a train-only
*calibrated scalar for numeric loss MAE*, and the actually *emitted V68
action* are three distinct comparators.

**Scope:** candidate pairs drawn from the same state share a control and
are not independent building trials. The four planned blind case-days
provide at most four independent state comparisons here. Cohort rows and
candidate-level MAEs are descriptive, not a population-confidence estimate
or evidence that performance transfers to all unseen buildings.

**Acceptance vocabulary:** “joint signs” requires *lower measured weighted
energy cost and lower weighted carbon*, with *no increase in measured
weighted discomfort*. “Material joint” additionally requires at least a
0.1% decrease in that horizon's total weighted loss. Physical electricity
and gas are separate diagnostic quantities; a lower tariff-weighted cost
need not imply lower raw kWh.

## Fit and evidence

The frozen shared-room mean model (685 parameters, penalty 10.0) was selected on grouped development for the **50 min** target. There are 428 distinct development state–action rows across 118 states. Of these, 422 prior short rows were retained; 8 exact replay rows augment prior fit rows with long labels (not extra short rows). The 6 prospective development rows are distinct.

| Horizon | Measured fit alternatives/states | Random residual pairs/layouts | Random OOF supported states | Learned cutoff | Calibrated evidence? |
|---|---:|---:|---:|---:|---|
| 50 min | 428/118 | 291/6 | 55/82 | 1 | yes |
| 4 h | 14/7 | 6/3 | 0/3 | 1 | no |
| Next opening | 14/7 | 6/3 | 0/3 | 1 | no |

All three selected bandwidths are flat: the model retains whole correlated residuals and train-source/case/state weights, but validation did not favor finer distance weighting within the eligible load/support neighborhood. The component mean is still state- and action-dependent.

Long targets from prior 50-minute winners/nonwinners can inform the component means, **not** the empirical population confidence bank. Only whole random-source out-of-group residual vectors do that. Contexts without adequate measured cross-layout support cannot authorize a change. A short action and its common V68 continuation are not a learned long-horizon policy.

## Locked blind comparison

8 sampled challengers / 4 common states. Each state's alternatives and the emitted action share the same simulator reset, weather, occupancy and pre-decision action history. Results below average case → state → sampled alternative for prediction MAE, and case → state for selected outcomes. No test tuning.

| Horizon | Scored alternatives | Total MAE: calibrated V68 / learned mean / zero | Raw V68 vs learned mean ordering: correct/wrong/predicted ties | Confidence switches | Joint material hindsight states |
|---|---:|---|---|---:|---:|
| 50 min | 8 | 0.0163302 / 0.024263 / 0.015077 | 6/6/0 vs 6/6/0 | 0 | 1/4 |
| 4 h | 8 | 0.00171501 / 0.00407899 / 0.00186046 | 9/3/0 vs 4/8/0 | 0 | 0/4 |
| Next opening | 8 | 0.00368186 / 0.00859425 / 0.00368186 | 5/7/0 vs 6/6/0 | 0 | 2/4 |

Pair ordering considers every pair inside each sampled menu, including the zero-change incumbent. Predicted ties are **not** correct classifications; measured equivalents are reported separately in the machine-readable artifact. Scalar V68 MAE is *not* raw-score MAE: the [baseline](results/native_scale.json) fitted a nonnegative conversion from native score delta to measured normalized total on development only. No competition-energy/component decomposition is attributed to that scalar.

| Horizon | Component MAE, cost/carbon/discomfort (learned) | Component MAE (zero) | Native raw regret | Learned mean regret | Emitted V68 regret |
|---|---|---|---:|---:|---:|
| 50 min | 0.0129699/0.0132865/0.0169212 | 0.0141284/0.00485111/0.0163874 | 0.0113055 | 0.0113055 | 0.0113055 |
| 4 h | 0.00274799/0.0023915/0.00176372 | 0.00189395/0.000889769/0.00195951 | 0.000391616 | 0.00135975 | 0.000391616 |
| Next opening | 0.000970471/0.00161143/0.00903241 | 0.000612599/0.000338427/0.002928 | 0.00380157 | 0.000958597 | 0.00380157 |

Regret is measured normalized total loss in excess of the hindsight minimum including no change; lower is better. A low-regret choice can still increase discomfort, energy cost, or carbon and fail the joint gate.

### Through the next occupied opening

| Decision rule | Switches | Material joint wins | Discomfort regressions | Equal-state relative total change | Absolute weighted total Δ | Electric+gas Δ (kWh) |
|---|---:|---:|---:|---:|---:|---:|
| emitted_v68 | 0 | 0 | 0 | +0.00000% | 0 | 0 |
| raw_original_rank | 0 | 0 | 0 | +0.00000% | 0 | 0 |
| learned_mean_rank | 2 | 1 | 0 | -0.28430% | -0.00793528 | 0.0292676 |
| expected_joint_gain_ungated | 2 | 0 | 0 | -0.27726% | -0.0077379 | 0.0610071 |
| learned_confidence_choice | 0 | 0 | 0 | +0.00000% | 0 | 0 |
| material_joint_oracle | 2 | 2 | 0 | -0.36637% | -0.00853589 | -0.164136 |
| joint_sign_oracle_diagnostic | 2 | 2 | 0 | -0.36637% | -0.00853589 | -0.164136 |
| unconstrained_total_oracle | 4 | 2 | 0 | -0.38016% | -0.00869341 | -0.157704 |

The ungated learned mean switched in Singapore layout 5 and Phoenix layout 8.
Both switches lowered total weighted loss, but only Phoenix met the joint
material rule. Across the four states the **mean of normalized** energy-cost
and carbon changes is positive (+0.00423% and +0.00095% of each state's
incumbent total); weighted discomfort contributes −0.28947%, driving the
net −0.28430%. Raw electric+gas rises **0.02927 kWh per state** (+0.01052%).
The *un-normalized* mean weighted cost and carbon differences have different
signs because states have different incumbent totals. Do not equate these
normalization methods or weighted cost with raw kWh.

The two weighted joint hindsight states are Phoenix 8 and wholly new
Minneapolis 906. On Phoenix 8, the chosen oracle action also reduces worst
hot deviation (0.656→0.512 K) but increases full-window hot room-steps
(51→53). On 906, cold room-steps fall 7→6, but the first opening hour's
worst hot deviation grows slightly (0.00903→0.01041 K). Thus neither the
joint weighted score nor an oracle improvement guarantees every room-tail
metric is nonworsening. The learned guard took **neither** action. No
full-episode test or policy promotion is justified.

An oracle uses *future outcomes* to choose and is **headroom, not a deployable result**. See [physical and isolated diagnostics](results/isolated_comparison.json) for each switch’s exact electricity, gas, hot/cold steps, and first-opening-hour/worst-room safety. A guarded no-change is exactly V68 on this paired menu, not a score gain.

## Why a 50-minute win can disappear

The four states below were **selected because an alternative was material on earlier development data**. They measure persistence and are not an estimate of population win frequency. The same 5-minute action is compared under common V68 feedback through next-day 10:05. Each percentage divides by that horizon’s incumbent weighted loss; the denominator grows substantially by the next opening. Absolute weighted savings may be lost to recovery, remain steady, or even grow despite a much smaller percentage.

| Prior winner (development) | 50m relative | 4h relative | Through opening relative | 50m absolute Δ | Through opening absolute Δ | Opening joint signs? |
|---|---:|---:|---:|---:|---:|---|
| p1, building_train_1 | -10.09847% | -0.17890% | -0.05184% | -0.00202706 | -0.000209151 | True |
| p2, building_train_2 | -3.76204% | -0.49214% | -1.85998% | -0.000210142 | -0.0178691 | True |
| p4, building_train_4 | -6.55737% | -0.13475% | -0.03075% | -0.00150041 | -0.000240286 | True |
| p7, building_train_7 | -0.12483% | -0.01956% | -0.01356% | -0.00016307 | -0.000230056 | True |

The predeclared ≥0.1% material gate **does not change** for the longer window. Total-loss direction, absolute weighted savings, joint sign, threshold qualification, and full-controller performance are distinct outcomes. A convincing next test changes decisions over an entire multi-action window, with matched V68 replay through the following opening and full 8,640-step episodes on disjoint buildings/weather before any promotion.

**Decision: keep V68 unchanged; opening pilot not accepted.** No end-to-end HVAC controller or submission change.

[Frozen model and fit signature](results/freeze_receipt.json) · [Development and nested validation](results/development_report.json) · [Blind comparison](results/report.json)

### Independent audit interpretation

Approximately 99.03% of the absolute paired opening-regret reduction comes
from the Phoenix case. This is a useful outcome on the locked sample, not
evidence of broad generalization. Equal-case **absolute** weighted cost and
carbon deltas for the ungated mean choices are −0.00006906 and −0.00001865;
equal-case **baseline-normalized** changes are +0.00423% and +0.00095%.
Physical electricity plus gas rises 0.02927 kWh. These are distinct metrics.
The independent audit reproduces both frozen model and full development
report byte-for-byte, all 198 component labels, all 1,008 nested fold
manifests, the physical audit, and all 14 tests. No promotion.
