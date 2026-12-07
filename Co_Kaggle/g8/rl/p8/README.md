# P8 — load-adaptive HVAC candidate

**Development candidate, not a certified 30% improvement.** The acceptance
benchmark is the unchanged enhanced P7 panel, not an easier subset.

## Objective and diagnosis

P7 full mean loss is 0.01433757384747706. P8 must be at or below
0.010036301693233942 on the same 42 scenarios (30 shipped + 12 transfer),
8,641 steps, ordered seeds 42+i, with equal scenario weight. P7's recorded
wall time was 27,545 s. Comfort, energy, carbon contribute 42.1%, 30.1%,
27.7% respectively. Fairbanks alone contributes 36.2% of total loss.

The worst rows are building_train_1/fairbanks_1 (0.081369),
building_train_8/fairbanks_8 (0.045738), building_train_1/phoenix_5
(0.036433), and building_train_7/fairbanks_7 (0.030417). The aggregate
results diagnose priorities but are not sufficient to identify causal
mechanisms without fresh trajectories.

P7 caps heating airflow at 0.55 units of the 200 Pa reference flow and
uses 350 K and 20 bar whenever heating. The simulator's reheat discharge
cap and finite water flow mean that blindly increasing fan flow or
decreasing boiler energy can make comfort worse. In hot weather, P7
fixes pressure at 200 Pa: a saturated branch cannot request more flow.

P8 retains the pinned P7 parent and adds separable cold and warm
controllers. Cold flow cap, proportional gain, comfort margin, setback,
outdoor feedforward, water temperature and pressure resets are tunable.
Warm control has independent margin/gain and can increase pressure
only when required by airflow; ablations can retain P7 for moderate
loads. Shared water is coordinated across AHUs, and missing/invalid
observations fall back to P7. No building/weather IDs enter inference.
All commands remain within gateway ranges.

## Experiments and selection

The raw exploratory rollouts are in `results/probes.json`. Each compared
candidate ran its own fresh trajectory at the same scenario, seed and
horizon as P7. Early results can be misleading: a 576-step Fairbanks
candidate lowered loss by 28.20%, but regressed at 1,728 steps due to
comfort. It is not evidence of full-episode improvement. Initial Phoenix
variants also regressed until cooling margin was decoupled from heating
margin. The corrected 576-step Phoenix override reduced loss by 14.50%.

A subsequent six-day Fairbanks screen found that smaller setback (3 K),
0.55 reference flow cap and full boiler capacity reduced loss from
0.08914474 to 0.08090248 (9.25%). The supplied initializer combines this
cold configuration with the corrected warm margin and 0.30 warm gain.
Separately the revised warm controller (cold override disabled) improved
the six-day Phoenix run from 0.03093435 to 0.02399693 (22.43%).
The combined checkpoint has not been benchmarked over the complete panel.

Use the full training script rather than selecting a checkpoint on a
single trace. It screens the worst climate families on the four training
buildings at 1,728 steps, compares finalists on all 20 training scenarios
at 4,320 steps, and includes exact P7 as a fallback candidate. Identical parameter sets
are screened once, so duplicate candidates cannot consume finalist slots. Buildings
5, 8 and transfer are excluded from fitting. The 42-case panel already
guided development and is **not independent hidden-test evidence**.

## Run from repository root

Python 3.12, organizer assets, pinned simulator dependencies. Torch is
needed by the common evaluator even for residual actors.

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m pip install -r Co_Kaggle/g8/rl/common/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# Unit-level invariants and gate checks
python -m unittest Co_Kaggle.g8.rl.p8.test_p8

# Evaluate the supplied candidate against the exact archived P7 reference;
# never overwrite common/evaluation_records.json.
python -m Co_Kaggle.g8.rl.p8.evaluate --out p8_initial_full --workers 4
# Add --replay-p7 for fresh P7 parity (recommended for final acceptance);
# add --resume to resume a partial run with the same exact inputs.

# Train/select from fresh returns on train buildings only
python -m Co_Kaggle.g8.rl.p8.train --out p8_run --workers 4
python -m Co_Kaggle.g8.rl.p8.evaluate --checkpoint p8_run/best.json --out p8_full --workers 4 --replay-p7

# Standalone notebook for the precise selected checkpoint (only submit
# after evaluating it; do not assume the 30% target is met).
python -m Co_Kaggle.g8.rl.p8.export p8_run/best.json p8.ipynb
```

The evaluation writes a frozen checkpoint, per-model partial records and
a final report with all 42 raw rows, climate breakdown, paired losses,
checkpoint/reference SHA-256, runtime input fingerprint, and
meets_30_percent. The historical P7 reference is archived at
`results/p7_reference.json` and its protocol/raw rows and parent P7 coefficients are hash-pinned.
Resume requires unchanged policy and simulator inputs, Python and package
versions; concurrent writers to one output directory are blocked. It exits 2 if the
target is missed. It rejects any scenario, source, step, terminal-status
or loss-component mismatch. No synthetic or partial results count
toward the gate. Without `--replay-p7`, the gate is a numerical comparison
against the pinned archived result, not a fresh same-installation parity
check. Direct discovery by
`common.evaluate_all --models p8 --out p8_common_eval.json` also works,
but use the P8 evaluation command for strict gate checking. Always pass
an explicit output path to the common evaluator to preserve its records.

Sixteen controller/gate/export unit tests pass (including Version 38 parity), and standalone notebook action parity
passed on four observations using real Fairbanks topology (initial, cold,
hot, and mild). No full-panel P8 result has been recorded in this change. The checkpoint
is an experimental initializer, not a validated submission.

## Review rechecks

The combined released initializer was replayed against P7 with the same
seeds on the two previously explored scenarios. The exact checkpoint
digest and raw rows are stored in `results/review_checks.json`, separate
from the earlier exploratory revisions in `probes.json`. Both 288-step
runs completed with valid actions but the initializer regressed in loss:
Fairbanks 0.00718999 -> 0.01232143, Phoenix 0.00106672 -> 0.00135010.
The short horizons had zero comfort penalty for both controllers, so
these are additional energy/carbon costs, not full-episode scores.
The exported notebook also matched the local policy on 12 action checks
using real topology metadata from the two configurations.

The 1,728-step reruns of the same **combined** checkpoint reproduced the
previous independent cold/warm improvements exactly: Fairbanks
0.08914474 -> 0.08090248 (9.25%) and Phoenix 0.03093435 -> 0.02399693
(22.43%). These two cases are not the full 42-scenario benchmark.

## Version 38 submission notebook

[`submission-nb - Version 38.ipynb`](../../submissions/submission-nb%20-%20Version%2038.ipynb)
is the standalone export of the reviewed initializer at `results/best.json`.
It embeds the complete P7 parent and P8 controller and settings. The final
cell retains the organizer gateway's `TransferPolicy` entry point. No
repository imports or external checkpoint files are required for inference.

Regenerate the identical notebook from the repository root:

```sh
python -m Co_Kaggle.g8.rl.p8.export Co_Kaggle/g8/rl/p8/results/best.json "Co_Kaggle/g8/submissions/submission-nb - Version 38.ipynb"
```

The release test compares the regenerated notebook and checks gateway
actions against the local P8 actor. Version 38 remains an experimental
candidate, not a certified full-panel 30% improvement.
