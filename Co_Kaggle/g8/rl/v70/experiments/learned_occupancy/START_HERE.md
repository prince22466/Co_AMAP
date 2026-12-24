# Learned occupancy verifier: frozen research, not promoted

The [research handoff](README.md) records three genuine supervised occupancy model families and an earlier negative pilot. This is a separate research arm on the **original tank-retention V70**, not the safer experimental rejoin correction. Neither frozen controller notebook was changed. The occupancy artifact is not a standalone controller selection, is not RL, and is not submitted or promoted.

## What's established

- Fit/calibration: 14 labeled public-simulator trajectories with 593,280 room-ticks (499,968 fit, 93,312 disjoint calibration); true labels and timestamp reconciliation offline only. A single 31,104-room-tick layout7/Atlanta test was sealed until all three final weight artifacts and threshold choices froze. The package preserves that test's aggregate report, source/data hashes and one-time release receipt, **not its raw label arrays**.
- Native vacancy inference on the one-time test called 2,650 vacancies, including 112 occupied-room mistakes. The selected augmented temporal classifier, when given **the same 2,650-call coverage**, called 488 occupied rooms vacant: worse than native. Native-intersection abstention called 1,777 vacancies (1,710 true, 67 false). This primarily reduced risk by rejecting many true and false native proposals, not by proving better standalone occupancy localization. The threshold was selected on calibration, not on test.
- On the previously exposed 1,160-step Denver5 diagnostic, learned veto loss was 0.00257093192 vs V68 0.00282895130 (**9.1207% lower**, below 10%). It repaired the large room70 false-vacancy hot excursion on that prefix, but weighted energy/carbon increased vs the original unsafe V70 and the next occupied opening had **10 hot room-steps vs 9 native**. This fails the strict reopening count gate; no full 8,640-step or fresh independent occupancy-controller claim.
- The [room47 opening forensics](opening_forensics/README.md) isolates the added discrete violation at t1159. Native was 296.999237 K and learned 297.003754 K at a 297 K limit; small but genuine, with no numerical deadband or tolerance relaxation. It was not a direct false-vacancy widening at that tick, and command-derived airflow/trajectory history are contextual, not a fully isolated physical cause. The separately tested corrected rejoin had actual zero occupied hot count at the matching event; no combined learned-veto/rejoin result is claimed.

All four exact weight JSON artifacts (three final variants plus negative pilot), fit/cal inputs, model code, learning method, labels/lag protocol, frozen calibration and sealed aggregate test receipts, exposed Denver diagnostics, and negative outcomes are included. The separate proposed next research round remains a proposal only.

## Read and reproduce

- [Full methods and metrics](README.md), [sealed aggregate test](frozen-test.json), [reviewed model freeze](all-models-freeze-reviewed.json), [exposed Denver diagnostic](denver-learned-summary.json), [room47 result](opening_forensics/diagnostic.json), and [independent release audit](verification.json).
- [Exact original package manifest](package-manifest.json) and [lossless archive transport manifest](transport-manifest.json). Oversized fit/cal and exposed-diagnostic archives and exact model weight JSONs are partitioned into independently verified binary chunks. The two original simulator tar.gz streams are unchanged; the model tar.xz restores exact original JSON bytes, without quantization or parameter loss.

From this directory, in Python 3.12 with NumPy:

```bash
python verify_package.py                 # offline verification, no model fitting/test rerun
python verify_package.py --unpack        # optionally restore archive tar.gz and model JSON files
```

The verifier reconstructs all 90 original files in a temporary directory, validates package/data/model/source/freeze hashes and disjoint fit/cal cases, regenerates fit/cal validation and summary, executes 12 deterministic unit checks, rebuilds the exact original learned-veto diagnostic notebook and reproduces the exposed Denver audit/summary and room47 forensic report byte-for-byte. The sealed-test result artifact is checked against its reviewed freeze/release hashes and aggregated metrics; raw test labels are deliberately unavailable and not re-opened. Restoring archives with `--unpack` refuses to overwrite a different local file. Only the original fit/cal data may be used for reproducing the stated training methods.
