# C=11 at the lower end of the compact rank frontier

A fixed-geometry repeat starts from the [R12 finite-polished
archive](../../round12/compose/FINITE_AFTER_MARGINAL.md) and compares
C=11 vs C=12 after three matched cyclic PSD update sweeps. It uses
the [same R12 rank script](../../round12/rank/fixed_geometry_rank.py),
changing only its declared rank-cap argument. The diagnostic b5
J9 quotient compiler emits **1,105 T/pass** for both fitted arms.
C=11 has rank ceiling 27×11=297, only seven above the unrestricted
fixed-target necessary rank of 290. C=12 has ceiling 324; this is a
real extra constraint near the chemistry threshold, even though its
effect is small at this deliberately imperfect dictionary.

| Factor channels per group | Exact word E2 after matched refit (Ha) | Exact emitted b5 J9 T/pass | λ=52 b5 J9 proxy |
|---:|---:|---:|---:|
| 11 | 3.096651743 | 1,105 | 98.555M |
| 12 | 3.096646828 | 1,105 | 99.872M |

The C=11 fixed-b5 result loses only 0.004916 mHa in this diagnostic,
but this does not demonstrate enough room to reach 0.020 Ha after
geometry training. The [matched fitted receipt](c11-receipt.json)
pins both runs.

Exact physical orbitals also survive left-shifting the angle words
one bit to a six-bit chart with an unused LSB. On that exact embedded
table, J8/Q128 emits **1,165 T/pass**; at assumed λ=52 its free budget
is **105 T/pass at C11 vs 72 at C12**. At J7/Q122 it is **96 vs 62**.
This comparison projects C when computing stack costs; it does not
fit the new bit or pass the chemistry/score gate. See the [emitted
resource grid](embedding-receipt.json).

## Reproduce

Use the unchanged S14 and organizer FCIDUMP and the exact R12 finite
archive `FINITE`. Follow the Round 12 rank script's dependency setup.

```bash
python "$P/research/round12/rank/fixed_geometry_rank.py" \
    "$S14" "$FINITE" "$OUT/rank-c11-c12.json" --caps 11 12
python "$P/research/round13/rank/embedding_rank_grid.py" \
    "$FINITE" "$OUT/embed-c11-c12.json"
```
