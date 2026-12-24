# C8 model reproduction

Exact paired feature data, model, and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign8/unpack_artifacts.py` before using data/model links or reproducing the runs. See [artifact manifest](artifacts.json).

The collector runs separately on the exact frozen manifest. Only after
all ten independently verified development case receipts have assembled
a canonical summary and matched pair file:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -q test_contrast
python train_contrast.py --train-panel RUN/train-combined --out results
```

The train command refuses wrong case identities and rechecks every
absolute/normalized 10-step label, candidate index, shared observed
context and native incumbent. The fixed historical C6 artifact
`../campaign6/results/model.json` must reproduce SHA-256
`1c250d0e38e8ddcdfafc4e747c367fe9320d6ca85d236534e62f4609a4b1ccf1`.
No C6 blind records enter this program. The eight predeclared learner
specs are in `contrast_model.py`; no post hoc family or hyperparameter
search. The exact manifest yields five to seven outer training cases
when all produce pairs, and some inner folds contain only one donor
case after two crossed exclusions. This limits the model-selection
evidence despite many branches; report actual group splits rather than
pretending adjacent AHUs are independent buildings.

The final model stores all fit-only transformations, coefficients,
native scalar scale, support geometry, acceptance margins, training
source hashes, protocol and implementation hashes. Do not start a
blind prefix or branch until the complete model has been written and
its path/hash is passed to the holdout collector.

After all eight fresh receipts are verified and the canonical blind
phase is complete:

```bash
python evaluate_contrast.py --holdout-panel RUN/holdout-combined \
  --frozen results/model.json --phase RUN/holdout/phase.json \
  --out results/holdout_report.json
```

That program cannot fit; it checks the exact frozen phase digest,
implementation and manifest before evaluating. It reports absolute
and normalized prediction errors (only absolute outputs trained),
complete-menu comparative ordering, measured regret, material joint
and strict room-safe decisions, raw kWh, and historically unseen
building/city cohorts. For future deployment, keep separate C8
[predeclared delayed verification](followthrough.tsv) and full-episode
checks. An isolated 50-minute prediction win does not authorize
replacing V68 or changing the competition notebook.

Store full canonical short paired receipts and exact float64 action
arrays with the PR, in addition to the model/artifact hashes. If
compressed for transport, reconstruct the uncompressed canonical
bytes before invoking the programs. This is measured *competition
simulator* data, not physical measurements from real buildings.
