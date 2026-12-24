# V71 research location

**Current:** `Co_Kaggle/g8/other_training/v71`. The entire V71 research
folder, including previous experiments, original simulator receipts,
provenance, and learned-tank research, is relocated as a single tree
from `Co_Kaggle/g8/rl/v71`. No copy of the old directory is needed in
the current branch. In the archived artifacts, that previous location
is historical provenance. Their pinned source, data and manifest bytes
have not been rewritten. The canonical standalone submission notebook
stays at `Co_Kaggle/g8/submissions/submission-nb - Version 71.ipynb` and
the shared simulator stays under `Co_Kaggle/g8/rl/common`.

## Corrected canonical V71

From repository root:

```sh
V=Co_Kaggle/g8/other_training/v71
python "$V/build.py" --repo . --out /tmp/Version71-corrected.ipynb
python -m unittest discover -s "$V" -p 'test_*.py' -v
```

The build pins the exact original V68 notebook. The selected corrected
V71 notebook SHA-256 remains
6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456.
No changes to native RL common code or notebook imports are needed for
this move: the standalone notebook embeds its controller. Test helpers
use relative paths at the same nesting depth after relocation.

## Historical e119, rejected cc602 and prior results

Reproduce the exact historical e119 notebook (the original parent of
existing V72/V73/learned-tank artifacts) with the archived builder/source
and notebook, **not** by passing the new canonical notebook to earlier
hash-pinned experiments:

```sh
H=Co_Kaggle/g8/other_training/v71/experiments/historical_e119
python "$H/build.py" --repo . --out /tmp/Version71-e119.ipynb
V71_REPO="$PWD" V71_CANDIDATE="$PWD/$H/candidate.ipynb" \
python -m unittest discover -s "$H" -p test_v71.py -v
```

Likewise, the rejected cc602 notebook and experiment-specific builder are
in `experiments/context_cc602`. Use its own exact source and explicit
V71_CANDIDATE when reproducing the historical fixture. Its original
builder title and historical reports still name the old research
directory by design to preserve exact notebook and source hashes.

The old independent and exposed receipt/trace manifests are untouched.
For published exposed evidence restoration use:

```sh
python "$V/results/exposed_denver5/evidence/verify_restore.py" --unpack restored-v71-exposed
```

Historical replay wrappers may require the old *historical checkout* and
its exact digests. Keep locked paths, config, data and source checks
intact, or register a separately verified portable replay; do not
silently relax historical hash guards.

## Learned-tank shadow

Use the new restore path and the historical e119 archive:

```sh
python "$V/research/learned_tank/restore_release.py" --unpack
```

Follow [the current parent revision note](research/learned_tank/PARENT_REVISION.md), including the explicit no-model `test_template.ipynb` rebuild before the full shadow tests. Relocated text restoration checked all 85 historical identities; with the locally rebuilt exact template 24/24 tests passed.
The prior research source, model weights, diagnostics and archive manifests
retain their original bytes, so earlier old-location command examples
are historical. The trained shadow cannot issue tank commands and is
still pinned to e119, not the corrected canonical V71. No model or
dependent V72/V73 notebook is promoted or implicitly rebound by moving
this folder.
