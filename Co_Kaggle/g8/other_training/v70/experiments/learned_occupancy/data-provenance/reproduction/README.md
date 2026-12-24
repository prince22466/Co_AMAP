# V68 per-room occupancy data reproduction

This directory contains a portable adapter for generating the public-training simulator corpus used by the learned per-room occupancy models. Feature extraction is the original source byte-for-byte; the collector's only algorithm-neutral change is how it resolves the Co_AMAP checkout, immutable manifest files and external output directory. Original executed source snapshots and hashes remain under executed_sources/ and provenance.json. They are provenance, not different alternative controllers to use.

## Data

Pre-release fit/cal corpus (no held-out labels): 14 contiguous episodes, 593,280 room-ticks, including 214,272 stock-fit + 142,848 capacity-variation fit + 142,848 seasonal fit, and 93,312 disjoint calibration. See immutable manifest variants and dataset_summary.json. The separate original binary archive occupancy_fit_cal_handoff.tar.gz (SHA256 4fd1cc6ae047ce0f8faeb2b616e1b7d02c1199089797d801c2820355adf2cea9) contains the fit/cal NPZ files and exact original receipts. Do not mix it with released test data.

The label is the cached actual simulated room occupancy count accompanying the public aggregate headcount at decision time t (interval [t-5min,t)). The future scorer label is separate ([t+5min,t+10min)); exact timestamp-aligned t+2 identity was validated, including nonempty transitions, without giving future labels to the learner. Input arrays are 43 causal room features and 18 global features; feature names, masks, direct history, and source are in spec.py and features.py. No room ID, actual room count, private simulator energy meter, future observation, true room capacity, reward, post-action labels, or scenario ID is a feature. Public schedule-now/soon columns are V68 interpreted booleans. Missing features are explicit masks. All scalers/model/calibrators require whole-episode disjoint train/cal splits; never fit on test.

## Run

Use the repository's pinned G8 local simulator dependencies and exact V68 notebook from the manifest receipts. Set checkout/data paths explicitly (there is no VM-only path requirement in this adapter):

    export CO_AMAP_REPO=/path/to/Co_AMAP
    export OCCUPANCY_DATA_ROOT=/path/to/occupancy-output
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    python -m unittest test_features -v
    python collect.py train-building_train_1_fairbanks_1

The original stock-fit/capacity-fit/seasonal manifests contain the ordered case IDs and exact seeds/start/config hashes. Run each listed train/validation ID in its own process. This collector verifies original V68 notebook and source config digests, modifies only the declared *offline training/calibration replay* date/seed/augmentation settings, exact label alignment assertions, preserves raw masks, and stores config/receipt/data under the output root. Missing or changed source files fail closed. For a fit/cal rebuild, explicitly exclude split=holdout and the deferred diagnostic from all loops. The fit/cal index and validation adapters ignore prior held-out cases even after release.

After generation or unpacking the immutable original archive into the output root:

    python update_manifest.py
    python validate_data.py > "$OCCUPANCY_DATA_ROOT/validation_progress.json"
    python summarize_dataset.py
    python fit_diagnostics.py

An independent uninstrumented V68 replay checks data collector nonperturbation:

    python check_pristine_prefix.py train-building_train_1_phoenix_5 192

Original result: 192/192 matching action hashes and public headcounts across 76 actual aggregate changes. The portable adapter's index, validation report and summary recomputed byte-identically on the original fit/cal archive using an external output path; see portable_recompute_receipt.json. This was an offline proof on existing data, not a new held-out or simulator performance evaluation.

## Held-out evaluation

Do not generate or access test data prior to the separately frozen model/threshold manifest and explicit evaluation authorization. Original held-out Atlanta generation recipe is the single split=holdout row in manifest.json, run its exact case ID only when approved:

    python collect.py holdout-building_train_7_atlanta_8

It writes to sealed_holdout, not episodes; the release tool requires the approved model freeze receipt. The model evaluator reads the separately released NPZ directly (not the fit/cal index). This reproduction directory includes only the original Atlanta release hash and source/data receipt digests; no held-out labels or generated test files. See atlanta_holdout_release.json and provenance.json. Never reroll or tune on the test outcome.

## Source and artifact integrity

The collector import records the source digest at process start, including two immutable feature source digests. Source snapshots in executed_sources/ include historical code variants before/after runner-only changes (manifest dispatch, path/sealing and memory gate). In the first two stock episodes, the collector hash was written at completion instead of startup; exact archived on-disk source variants are retained, and collector-path changes did not change features or physical scenario behavior. This is disclosed in the original archive README and the pristine action-hash proof. Generated-data receipts use the portable adapter source hash if regenerated; the original corpus digest is not retroactively altered.


Public handoff note: original collector source hashes and original simulator archive digest are retained in provenance. The original execution-only path bindings are omitted here; the portable collector and immutable manifests reproduce the same inputs. Data-only fit/cal simulator archive and diagnostic trace archive are separable. The released test labels are not included.
