# P9 — demand-weighted HVAC plant dispatch

**Experimental candidate; not a certified 30% improvement.** P8 has no
recorded full 42-scenario loss on main, so do not substitute P7's published
loss or a short P8 probe for the P8 baseline.

## Objective

On the unchanged enhanced panel (30 shipped + 12 transfer scenarios,
8,641 steps each, ordered seeds 42+i, equal scenario weighting):

```
P9 mean loss <= 0.70 * fresh P8 mean loss
```

The evaluator freezes both checkpoints, runs independent trajectories for
each, checks the manifest, termination, loss components and seed ordering,
records per-case rows and checkpoint/runtime fingerprints, and exits 2
if the target is missed. It does not write shared historical records.
Neither an incomplete run nor a synthetic test is performance evidence.

## Controller

P8's cold override caps flow at 0.55 reference units and uses full boiler
temperature/pressure for every heating request. P9 introduces bounded
demand-proportional reheat allocation to prioritize cold zones sharing
the same water loop, and resets water temperature and pump pressure for
small loads. Larger deficits restore full boiler capacity. For cold AHUs,
flow capacity and occupied/setback targets are independently tunable.
Cooling uses a separate gain and comfort margin, and cooling-only
economizer operation uses a bounded mixed-air estimate; it is disabled
during heat demand. Mixed AHUs avoid deliberately cooling followed by
reheat. Untouched AHUs retain the parent commands and boiler settings
as a floor. Invalid observations fall back to P8. No inference scenario
identifiers or future weather are used.

The starting point retains the P8 hot controller and cold airflow cap after early
higher-flow and smaller cooling-margin experiments regressed. Water reset is
available in the training search; the initializer retains full boiler capacity. The settings are an initializer, not trained
weights. Training searches return-based alternatives (including exact
P8 fallback), then selects on the four training buildings exclusively.
The transfer panel and buildings 5/8 are excluded from selection;
the panel is a development benchmark, not independent hidden-test evidence.

## Six-day exploratory results

Fresh 1,728-step simulations, building_train_1 only:

| Weather | P8 | Early high-flow P9 | Earlier capped P9 |
|---|---:|---:|---:|
| Fairbanks (seed 44) | 0.08090248 | 0.08642877 | 0.07288110 |
| Phoenix (seed 45) | 0.02399693 | 0.04614773 | 0.04614773 |

The capped cold variant reduced Fairbanks loss by 9.91%, while its warm
override regressed. Disabling the warm override in a separate probe
reproduced P8 Phoenix loss exactly. The released initializer combines the
capped cold settings with warm override disabled; the combined checkpoint
requires its own evaluation. Raw rows from the earlier revision are in
`results/initial_probes.json`. These are diagnostic results, not full
episodes, and no 30% claim follows from them.

## Run from repository root

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m pip install -r Co_Kaggle/g8/rl/common/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m unittest Co_Kaggle.g8.rl.p9.test_p9 Co_Kaggle.g8.rl.p8.test_p8
python -m Co_Kaggle.g8.rl.p9.train --out p9_train --workers 4
python -m Co_Kaggle.g8.rl.p9.evaluate --checkpoint p9_train/best.json --out p9_full --workers 4
# Resume with the same arguments plus --resume
python -m Co_Kaggle.g8.rl.p9.export p9_train/best.json p9.ipynb
```

Use an explicit output directory; do not overwrite prior runs. The
paired full evaluation requires 84 full episodes, so expect hours on CPU.
P9 is discoverable in common.evaluate_all, but its dedicated evaluator is
required for the strict relative gate. The notebook can be generated
standalone, but no submission notebook is promoted without validation.

A subsequent six-day Fairbanks screen with P8's original flow/margin/
setback parameters isolated the boiler reset and valve weighting:
reset 0.07798430, full-water weighted valves 0.07889225, deeper setback
0.08185478, higher valve floor 0.07830752. These are archived separately
in `results/water_probes.json`. Reset improved on P8 by 3.61%; the
earlier capped probe was stronger, so it informs the initializer.

### PR review safeguards

The evaluator records each completed row's model name and seed, and
validates both on resume. Partial files from the initial pre-review P9
implementation are incompatible and must be rerun in a new output directory.
Training rejects invalid/unreconciled loss components and refuses to
overwrite partial training reports. Notebook export validates before replacing
the output and refuses to overwrite its input checkpoint.
