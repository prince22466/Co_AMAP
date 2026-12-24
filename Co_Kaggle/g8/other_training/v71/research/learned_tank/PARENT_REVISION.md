# Parent revision and relocation — keep historical shadow and weights pinned to e119

The learned-tank research package was created against exact historical V71
e119 SHA-256 e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23.
The original notebook is now archived at
[experiments/historical_e119/candidate.ipynb](../../experiments/historical_e119/candidate.ipynb).
Canonical V71 subsequently received the separate slew-evidence review
correction (6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456).

The entire V71 research tree has also moved to
`Co_Kaggle/g8/other_training/v71/`. All earlier manifest-listed files and
their relative reconstruction paths retain their original bytes; an old
absolute or repository-relative path in a historical record is provenance,
not a new integration dependency. From repository root, restore only the
published text evidence with

```sh
python Co_Kaggle/g8/other_training/v71/research/learned_tank/restore_release.py --unpack
```

The historical learned-tank source, model/aggregate diagnostics, shadow-only
notebook, package/transport manifests, and test evidence remain unchanged.
**The canonical corrected version is not compatible with the historical
shadow builder's exact-parent hash.** Do not change that guard or infer
control benefit. The calibrated timing model failed its standby gate,
utility/risk remained unsupported, and the predictor never actuates.

When following the existing [reproduction guide](REPRODUCE.md), use the
archived exact e119 notebook as `--base`. From this package's restored
`shadow_only/` directory, use

```sh
V71_CANDIDATE="$(realpath ../../../experiments/historical_e119/candidate.ipynb)"
export V71_CANDIDATE
# V71_REPO points at the exact organizer checkout.
export V71_TANK_SURVIVAL_ROOT="$(realpath ../source)"
# The historical manifest restores model/bundle/shadow bytes, but does
# not include the no-model local test template. Build it once from the
# exact archived parent before running the full regression suite.
test -f test_template.ipynb || python src/build_experiment.py --base "$V71_CANDIDATE" --out test_template.ipynb
python -m unittest discover -s tests -p 'test_*.py' -v
```

The exact no-model template SHA-256 is `a714f64e2b928189a5164b34b6ec045ed3cd0a5b8e9a24d941eeec67aac52c93`. Relocated restoration verified 85 historical artifact identities (4 source aliases, 8 exact large-text reconstructions), then the reconstructed template enabled all 24/24 shadow/prototype tests to pass.

The historical tests and raw artifact manifests deliberately preserve their
original bytes and original parent. This note is a path clarification, not
a modification or extension of the earlier research package. Any future
learned controller on the corrected canonical parent requires a separate
prospective build/data/re-evaluation plan and remains unapproved for
control until it passes.
