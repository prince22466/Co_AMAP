# Historical V71 e119 — original exact experimental parent

This directory preserves the original exact e119 notebook and its standalone
source, builder and original eight-test helper. This is **historical research
evidence**, not the selected corrected Version 71, not a new experiment and
not a performance improvement over the corrected version. The current
corrected notebook is the canonical [Version 71](../../../../submissions/submission-nb%20-%20Version%2071.ipynb)
at SHA-256 6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456.

| Immutable artifact | SHA-256 |
|---|---|
| candidate.ipynb | e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23 |
| storage_optimizer.py | 5be3c276674999781bb67610f5cb754126b21dfff15870724d0304378fac317c |
| build.py | 25ccd1de90563acd07e4f6f297c83a807989188dc0b8b8e89315aae71194f843 |
| test_v71.py | 5948db9d1104d047be75a743b2c69a3876175ef1452876bd1948ea6c138e22d8 |

All historical [exposed](../../results/exposed_denver5/README.md) and
[independent](../../results/independent_denver2/README.md) e119 results
refer to this exact historical notebook (plus V68 and cc602 as explicit
comparators). They do not refer to the corrected canonical artifact.
Original [learned-tank research](../../research/learned_tank/PARENT_REVISION.md),
V72 and V73 weights and receipts remain bound to historical e119; retrain
or rebind prospectively and re-evaluate before claiming the corrected V71
as their actual parent.

From the repo root, rebuild or test the historical artifact explicitly:

```sh
H=Co_Kaggle/g8/other_training/v71/experiments/historical_e119
python "$H/build.py" --repo . --out /tmp/archived-e119-rebuilt.ipynb
V71_REPO="$PWD" V71_CANDIDATE="$PWD/$H/candidate.ipynb" \
python -m unittest discover -s "$H" -p test_v71.py -v
```

Historical helper and builder bytes are intentionally unchanged. Environment
overrides above keep their original relative source assumptions from
accidentally selecting the corrected canonical notebook. Replay locks still
require exact historical configuration and source digests.
