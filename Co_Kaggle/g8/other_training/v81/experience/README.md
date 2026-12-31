# V81 online transition memory

The initial clean V81 ablation is preserved at commit
`8d08b251551a7b542f03627319e6125932f829b4`: the executable source changed
only `comfort_risk_mult=1.08` to `1.00` from the exact V80. This follow-up
adds a separate building-specific, online experience model.

## Data and causal alignment

Each policy instance owns one bounded float32 archive. It records the
competition-visible normalized observation vector, the final emitted continuous
and binary action arrays (after the storage transaction), per-room modeled
state, modeled one-step temperature, and the later measured outcome.
The action picked at request k is paired with public request k+2 because the
room sensor samples before the physical solve. The archive never reads
actual reward, per-room occupancy truth, simulator internals or future readings.
Missing/noncontiguous clocks invalidate outstanding targets. A headcount or
schedule change across that interval prevents the sample from entering the
prediction bank, but it can remain in the archive for analysis.

For each room the prediction vector contains modeled current temperature,
outdoor-minus-current temperature, idle-minus-current temperature, recent
measured temperature change, predicted room occupancy (or building headcount
per room if unsupported), learned thermal gain and memory, air conductance,
and modeled net air power. The target is measured minus native-predicted
temperature, in K. The full public observations and actions are retained for
other future models (e.g. hot water and AHU energy).

## Learning and action ranking

A compact index per room and dry action mode (off/coast versus active dry
cooling) holds 64 recent and 64 earlier representative observations. Similarity
is measured with per-room scales estimated from the selected historical
samples, plus numerical regularization floors. The eight closest supported
observations are kernel-weighted to interpolate the native prediction residual.
Outside the observed neighborhood the physical model is the extrapolator.
No building ID, climate lookup, fixed occupancy schedule, or actual loss is
used. Heating/other commands are recorded but intentionally not used to fit a
dry thermal correction until the shared plant model is separately validated.

The prediction is made before the measured outcome arrives. It is eligible for
control only after at least 16 qualifying evaluated samples in its room/action
mode and only when its moving absolute error beats uncorrected physics.
A room must have support for every eligible candidate being compared. The
first native rollout is unchanged, and an eligible learned correction triggers
a second rollout with a one-step outcome adjustment propagated only through
the native thermal memory. A candidate invalid under native safety checks
cannot become valid through the learned score. Emergency, storage/planner
vetoes, vacancy admission, candidate generation, deadline recovery, secondary
selector, and final command validation remain in place. The model does not
grant new permission to turn off or widen comfort limits. The initial version
only changes primary ranking during ordinary occupied dry cooling/coasting.

`V81_EXPERIENCE_ENABLED=False` disables the new module. Keep it true and
set `V81_EXPERIENCE_CONTROL=False` for collection-only shadow replay.
These are experimental flags, not competition metadata.

## Resource envelope

One archive per building, up to 8,640 valid settled decisions or a 48 MiB
float32/integer archive budget (whichever is smaller); large buildings retain
a bounded rolling archive. Search uses the fixed-size index, not a scan of all
8,640 records. Historical state is not copied in speculative tank snapshots:
only the outer policy wrapper writes before/after a committed decision; the
actor has read-only access. No external storage, model dependencies, network,
hidden labels, or runtime training subprocess are used.

## Rebuild and validation

Retrieve the exact initial V81 notebook from the above commit, with SHA256
`4290d5632aa7b4e42315bc3dfce7f8a7fe252bb7d5807b93e8d587d088ba5103`.
Run:

```bash
python build_experience.py initial_v81.ipynb 'submission-nb - Version 81.ipynb'
python test_experience.py
```

The builder compiles all executable notebook cells. The deterministic unit
tests exercise causal two-step labels, week rollover, missing timestamps,
cold start, prequential improvement, interpolation/extrapolation abstention,
common-support ranking, nonstationary headcount, overwrite bounds, and
snapshot sharing.

`replay.py` is a read-only archived-public-observation check that stops
before any unmatched action can produce misleading on-policy labels; no
physical simulation step or hidden evaluator data is consumed by the controller.
It accepts a local official data checkout and an already-retained trace rather
than embedding private readings or commands in the repository. The receipts
report only aggregate verification. The V80 control test isolates the new
memory from the 1.08 change on an archived V80 trajectory; V81 is the actual
submission notebook.

## Acceptance

1. Compare exact V80, exact initial V81, and V81 + knowledge base, with matched
   building/weather seeds. Report the first changed action, number of
   qualifying rankings, prequential native versus corrected errors by mode,
   complete weighted loss components and worst occupied room excursion.
2. Hold out entire buildings and climates and quantify cold start versus days
   2–30. Verify heating cases remain on the native ranking when unsupported.
3. Measure callback latency, peak memory, and full 8,640-step runtime; ensure
   actual Kaggle execution is below the competition time limit. Do not equate
   an archived replay or improved temperature prediction with improved
   closed-loop controller loss.

This is an experimental prototype. No full simulator run, independent
generalization benchmark or hosted Kaggle result has been established.

### Exact updated V81 verification

- SHA256 `3b720c9a1d4ef7c3e105b3dfd0b51f2b3285bdf142a2159094515934233c704e`.
- Eight deterministic unit tests passed; the builder compiles the notebook.
- Singapore 7, first 540 public gateway inputs: initial V81 and updated V81
  emitted identical legal commands, also matching the archived original V80
  commands. All 538 causally completed transitions were recorded.
- 11,419 prequential room predictions evaluated: 10,635 off/coast, 784 dry
  cooling. 30 rooms passed the error-based admission criterion for coasting,
  20 for dry cooling. Six qualified second rollouts, zero changed commands.
- 24,848,640 archive bytes for the 30-room, 283-observation building;
  paired replay callback loop took 27.83 seconds. This is not a full runtime
  benchmark, and no new simulator steps were performed.

The aggregate receipt is `final_v81_receipt.json`. Identical commands are
evidence of safe integration on this prefix, not improved control performance.
