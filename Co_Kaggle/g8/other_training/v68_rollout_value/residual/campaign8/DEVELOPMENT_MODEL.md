# C8 frozen development result (before opening any blind outcomes)

Exact paired feature data, model, and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign8/unpack_artifacts.py` before using data/model links or reproducing the runs. See [artifact manifest](artifacts.json).

All ten locked fresh development case-days were independently verified:
108 distinct measured 50-minute action alternatives at 36 native decision
states, 108 attempts, zero duplicate gateway commands, and four explicitly
empty prespecified time strata. Exact pristine replay covered 1,376 native
census ticks and 1,466 native replay ticks; 360 matched no-change fork ticks.
Generated layouts 701 and 702 were included. This is actual official local
simulator evidence, not 108 independent buildings.

The final selected model is **direct paired contrast, plain 12 leading
action-contrast principal components plus signed native scalar feature,
ridge penalty .1**, fitted to the absolute measured three-component
energy-cost/carbon/discomfort contrast. Thus it has 13 learned slope
coefficients per output (39 total), in addition to train-fitted shared
feature transformations. Both historical C6-prior variants and contextual
interaction variants were compared in the predeclared nested training
search. No model contains city/building identity as a prediction input.

Honest outer validation excludes both layout and weather city;
hyperparameters come from nested exclusions inside the remaining fit
cases. Each case then state receives equal metric weight. These are
before-blind results of the **nested selection process** (not the same
as the optimistic best fixed-spec OOF number).

| Comparator | Absolute 50-minute total-delta MAE | Normalized total-delta MAE |
|---|---:|---:|
| Zero action difference | .00250430 | **.01848152** |
| Native scalar, train-only calibrated | **.00218067** | .02479150 |
| Historical C6 raw factual difference | .01893803 | .29453166 |
| Historical C6 calibrated factual difference | .00253016 | .01939675 |
| Nested selected direct/residual learner | .00246719 | .02796101 |

Absolute normalized target units are distinct; the fit uses absolute
simulator E/C/D only. The new learner cuts the earlier raw C6 overshoot,
but is not a robust dev improvement over zero and native. Its
component errors are .00053363 energy, .00075722 carbon, .00180977
discomfort. In nested heldout predictions, 39/108 pairs were inside both
endpoint support radii. The guard could not identify strict material
joint wins on two layouts and remains disabled. No action may be
changed using this proof-of-concept model.

Frozen model SHA-256
`674ea5e4c9c4fa435ed81bd979cfe6d77a9c60cb07f98eec9c4aece4a156409e`.
Canonical train paired JSONL SHA-256
`b6d14784ca8f74c1b3f0c826a8228f979715e8f904124c6befe48734581d30ad`.
See complete `results/development_report.json` for every nested group,
candidate family and prediction. No C8 blind phase was used to fit,
calibrate or select the model or thresholds.
