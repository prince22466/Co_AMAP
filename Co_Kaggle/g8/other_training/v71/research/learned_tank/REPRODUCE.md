# Reproduction and safeguards

## Exact shadow notebook rebuild (no simulator or training)

From shadow_only/ with the exact published V71 notebook file and this research package:

    python src/bundle_shadow.py --source-root ../source --artifact ../records/enriched-cal-run1/model.json --artifact-sha fcd5bc4f72f83fad02cf6fc9e2d22cdbd0caf3abf503cc65ac6428dba6dc6386 --out /tmp/v71-tank-shadow-bundle.py
    python src/build_experiment.py --base "/path/to/exact-published-V71.ipynb" --predictor /tmp/v71-tank-shadow-bundle.py --out /tmp/v71-tank-shadow.ipynb

This builder pins V71 SHA e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23. Exact rebuilt bundle SHA 005e1078060044296c300eb411610a1562fd0f1250e8dbda734ae3febf58fb17 and notebook SHA 6fae94ed071bff233f8eb466a5a6ce9ba26d539c1aa1b2c7fdc9d71beaadcf7e were checked byte-for-byte from this staged source package. Unqualified model returns unsupported for control, so shadow computes diagnostic probabilities only; e119 actual emitted commands retained. Failed heat, flow, and utility predictors are deliberately not evaluated by shadow. See original synthetic regression log in shadow_only/pure_test_receipt_calibrated_shadow.txt.

## Offline research replay prerequisites

No row-level feature/action/meter/occupancy label data is bundled. The exact existing synthetic FIT/CAL artifacts are digest-pinned in provenance/ and preserved in the experiment workspace. The role_recipe_metadata.json provides public synthetic FIT/CAL seeds, date windows, geometry and config hashes; it intentionally omits the independent Denver role. Generator source digest recorded there. To recreate data, use the authorized organizer simulator checkout and the original registered role views/configs/generated geometry/assets, and the dedicated role-specific passive factual collector. Collector, feature extractor, physical label capture and validation source pinned in their collection locks. These use exact case input/config hashes and absolute local data-path bindings from the original generation; for a relocated checkout re-register a reviewed equivalent manifest/source lock instead of weakening hash checks. CO_AMAP_REPO sets the local organizer checkout. Do not fetch or expand independent data to reproduce existing FIT/CAL.

For authorized original data with exact recorded bytes, sources define CLI roles and approvals:
- Initial exploratory tank lock/fit (FIT only), no calibration run.
- Supplemental primary FIT: train_enriched_survival.py with --data-root, --collection-lock, --support, --fit-lock, --approved-fit-lock-sha, --out, --root-approved-fit. Exact source and per-case receipts/NPZ digests checked. FIT-only immutable model selection.
- Primary CAL: calibrate_enriched_survival.py with --data-root, --collection-lock, --cal-lock, --approved-cal-lock-sha, --model (frozen FIT artifact), --out, --root-approved-calibration. Calibrator one-time only, no learned weight/family/threshold reselection.
- Targeted standby FIT: train_standby_landmark.py with --data-root, --collection-lock, --prior-fit-lock, --old-model (uncalibrated frozen FIT), --old-fit-diagnostics, --experiment-lock, --approved-lock-sha, --out, --root-approved-fit. Exact sparse-knot PAVA and group/spell weighting. Existing FIT-only comparator models, no ATL use.

The recorded artifacts are negative/partial research. None is approved for learned control or independent holdout use. Flags are provenance guards, not permission to rerun an experiment or use a previously exposed evaluation outcome for tuning. Do not reroll, expand, or consume the sealed Denver role on account of failed calibration. No useful heat or larger storage-cap claim from the survival model.
