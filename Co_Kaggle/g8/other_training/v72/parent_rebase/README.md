# V72 on the corrected V71 storage controller

**Research-only engineering correction; no new performance qualification.**

V72 now uses the exact reviewed V71 controller correction (stale measured tank
slew contradiction invalidation, consistent bounded uncertainty support for
hold/backup admission). V72's separate occupancy replacement, its fixed
learned model, the native building-level controls plus the final guarded
inference runtime remain unchanged. The native vacancy matcher and the prior
EOD rule are replaced exactly as in the original V72; the corrected V71
water-storage shell and organizer server entrypoint are inherited verbatim.
No code or behavior from V73 or the learned-tank shadow model is included.

| Artifact | SHA-256 |
|---|---|
| Current V71 parent | `6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456` |
| Current standalone V72 | `4ce210457acdbc8d4f7fa502818e47f989853ce62a15c8c0937c62b52e6195cb` |
| New build receipt | `08713ba59864b3bc6026d61587d9513b7c6e86f2b02bff68e934a98230ad0d7b` |
| Historical V71 training/evaluation reference | `e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23` |
| Historical V72 | `bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f` |
| Historical V72 build receipt | `e9bebfc0516a98d75c15c8e6bfbef7f5f7ba4993b331e154146e3960d0ef5e48` |
| Frozen trained model | `22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938` |
| Exact learned implementation/payload tail (both V72 notebooks) | `839db929975571bfbb8d6240a27ace5ad5119ad58e91824267fe37fd11967cd7` |
| Original immutable 97-file manifest | `cf895870adaf919f593ebeac6b787e2bca907cbabf8219c0c8e4a412f0612437` |

## Build and evidence

The canonical `../rebuild_notebook.py` defaults to the new corrected parent.
It checks the parent's exact bytes, all used training/runtime artifact pins
against the old manifest, the historical model's e119 training-reference
identity, and the digest of the *whole* learned runtime/payload tail against
the earlier notebook. The new receipt explicitly distinguishes the action
controller parent from the genuine model training reference. The original
builder under `../integration/`, data transport verification, model weights,
guard correction receipt, independent results and historical build receipt
remain unchanged. The new helper and receipt are separate files, not added to
or substituted into the original 97-file manifest.

From the repository root, with the corrected V71 notebook present:

```bash
python Co_Kaggle/g8/other_training/v72/verify_package.py --unpack restored-v72
python Co_Kaggle/g8/other_training/v72/rebuild_notebook.py --repo . --artifacts restored-v72 --out rebuilt-v72.ipynb
```

Historical exact e119 evidence is reproducible with an exact copy of the
original V71 notebook, archived in the corrected V71 PR:

```bash
python Co_Kaggle/g8/other_training/v72/rebuild_notebook.py --repo . --parent Co_Kaggle/g8/other_training/v71/experiments/historical_e119/candidate.ipynb --artifacts restored-v72 --out rebuilt-v72-historical.ipynb --historical-e119
```

Both routes were executed and reproduced their respective notebook and build
receipt digests with V71 research files in `Co_Kaggle/g8/other_training/v71`
and the canonical V71 submission notebook still under `submissions/`. Both refuse to overwrite existing outputs. For the new
notebook, the original training pin is *not* falsely changed to 6157.

## Focused regression results

All 24 focused tests were rerun against the relocated V71 research layout.

- 4/4 new structural/provenance checks; exact parent+modified vacancy/EOD
  prefix, identical learned tail, exact organizer server cell, reproducible
  notebook/receipt bytes, rejected wrong parent and spoofed training pin.
- 13/13 original V72 projection/organizer/model/rollback regressions on the
  new standalone notebook. They execute the actual organizer `PolicyAgent`
  and legal typed command space, intercepting only its relay server; real
  frozen model is exercised, as well as controlled fake-model inputs.
- 7/7 original V71 review tests, with the five corrected regressions invoked
  through new V72 and the two old failure reproductions on exact original
  e119. Stalled cooling invalidates stale support and issues 310 K; the
  unsupported 5 K uncertainty endpoint also issues 310 K, without subsequent
  unsafe active gap. The valid 2.5/0.5 K fixture still performs a genuine
  310.0009765625 K floor hold and verified immediate active compensation.
  Contradiction with retained inventory remains sticky. Partial-rate learning
  and bounded slew endpoints are preserved.

See the [test receipt](tests.log) and [build receipt](build.json). These are
synthetic targeted organizer fixtures with injected prior evidence, not
physical building trials or a simulator score. **The V72 admission CAL gate
and independent prefix performance gates failed in the original experiments;
this rebase does not requalify the model.** No new FIT, CAL, held-out rows,
full evaluation, or retraining was performed. No claim is made that revised
storage behavior preserves the prior loss on any controlled trajectory.

## Reproduce the targeted tests

From the repository root in the organizer dependency environment, after the
two rebuild commands above (no environment reset/episode or model fit):

```bash
export CO_AMAP_REPO="$PWD"
export V72_RESTORED_ARTIFACTS="$PWD/restored-v72"
export V72_CORRECTED_PARENT="$PWD/Co_Kaggle/g8/submissions/submission-nb - Version 71.ipynb"
export V72_FIXTURE_NOTEBOOK="$PWD/Co_Kaggle/g8/submissions/submission-nb - Version 72.ipynb"
export V72_HISTORICAL_PARENT="$PWD/Co_Kaggle/g8/other_training/v71/experiments/historical_e119/candidate.ipynb"
export V72_HISTORICAL_NOTEBOOK="$PWD/rebuilt-v72-historical.ipynb"
export V72_MODEL_SOURCE_DIR="$V72_RESTORED_ARTIFACTS/source"
export V72_MODEL_ARTIFACT="$V72_RESTORED_ARTIFACTS/records/model.json"
python -m unittest discover -s Co_Kaggle/g8/other_training/v72/parent_rebase -p test_parent_rebase.py -v
PYTHONPATH="$V72_RESTORED_ARTIFACTS/integration:$V72_MODEL_SOURCE_DIR" python -m unittest -v test_projection test_gateway_fixture test_physical_rollback_fixture test_guarded_backend_parity
V71_REPO="$PWD" V71_CANDIDATE="$V72_FIXTURE_NOTEBOOK" V71_PUBLISHED="$V72_HISTORICAL_PARENT" python -m unittest discover -s Co_Kaggle/g8/other_training/v71 -p test_review_patch.py -v
```

The original test adapter sources and the corrected V71 review tests remain
in their respective packages; no test implementation was changed to obtain
the passing results.
