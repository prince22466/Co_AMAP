# Round 7: physically sparse orbitals vs actual FeMoCo lookup complexity

Only the fixed shifted FeMoCo target is considered. This is a word-level
chemistry experiment; no arm is eligible for the full scorer. The seed
is the Round 6 moderately weighted R24/B25/C18 native b6 checkpoint
described in the [weighted-pair experiment](../../round6/geometry/WEIGHTED_PAIRS.md).

## Matched test

At each 64-vertex support, a rooted-tree dynamic program chooses exactly
64 vertices including root and ancestor paths. The local rule maximizes
per-group coefficient-weighted orbital mass; the common rule uses the
same aggregate-importance support for all 24 groups. The random control
uses iid vertex weights from seed 7446 and the same rooted-tree constraint.
Zeroing words for edges into excluded vertices, and freezing them across
two further native Gauss–Seidel sweeps, makes those physical orbital
amplitudes identically zero. Every arm receives the same native optimizer
proposal budget (the unrestricted control can move every edge). Each
step evaluates the exact packed residual, and the unchanged official
word evaluator independently confirms E2. The lookup column is the exact
static J7/L6/unbanked DFS count on actual two-body words plus the
recomputed diagnostic zero-offset one-body words and exact sign gauge;
it is not a full circuit score or a global optimization over layouts.

| Support rule | Mean actual nonzero orbital components | Zero native words | E2 (Ha) | Forward lookup T |
|---|---:|---:|---:|---:|
| Unrestricted | 54.2117 | 7.733% | 0.798982 | 3,058 |
| Local importance 64 | 46.0950 | 21.867% | 2.036555 | 3,058 |
| Seeded random local 64 | 45.3000 | 22.529% | 3.624394 | 3,058 |
| Common importance 64 | 44.8800 | 22.191% | 4.699369 | 2,958 |

Tripling the number of zero native tokens did not save any gates when
different groups used different supports. Common support saved 100 gates,
with approximately 5.88× the benchmark E2. The nominal limit is 0.020 Ha
and the current compact lookup objective is 1,250 forward T.

## Certificate for a frozen physical support

Pack the shifted pair Gram using the same Frobenius-isometric weights as
the unchanged official E2. A represented entry indexed by pairs
(i,j) and (k,l) is zero if no group support contains all four indices.
The norm of the target over those entries is a lower bound regardless
of angle precision, coefficient choices or training time, conditional
on the masks. For the specific 64-orbital common mask this bound is
4.165262 Ha, versus 0.001614 Ha for the local importance masks, and
0.0000703 Ha for the local random masks. At local importance size
56, the selected masks already imply a 0.023134 Ha floor. This is not a
claim that every possible set of 56-orbital local masks fails.

**Any one physical orbital globally absent fails the current chemistry
gate.** For each orbital, evaluate the Frobenius norm of the exact shifted
target at entries where at least one pair uses that orbital. The minimum
over all 76 cases is 0.9802296566 Ha (0-based orbital 40), well above
0.020 Ha. This does not forbid group-local sparsity or compressible words
that do not delete the same physical orbital everywhere. Choosing
physical supports by raw orbital magnitude is not a reliable surrogate
for lowering cross-address mixed lookup rank.

## Reproduction

Set `P` to this submission's root, `V` to the organizer verifier's
parent directory (with validated FCIDUMP), `S14` to the original archive,
`SEED` to the regenerated Round 6 moderate b6 native diagnostic archive,
and `TMP` to a new directory. No generated NPZ is published.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R3="$P/research/round3"; R4="$P/research/round4"
R5="$P/research/round5"; R7="$P/research/round7"
export PYTHONPATH="$P:$P/research:$R3/fit:$R3/budget:$R4/precision:$R4/budget:$R5/budget:$V"
python "$R7/geometry/structured_support.py" --selftest
for arm in control local common random; do
  python "$R7/geometry/structured_support.py" --source "$S14" --seed "$SEED" \
      --out "$TMP/$arm" --arm "$arm" --size 64 --sweeps 2
done
python "$R7/geometry/coverage.py" --source "$S14" --seed "$SEED" \
    --out "$TMP/coverage.json" --single-out "$TMP/single-drop.json"
```

[Measured runs](support-results.json) · [Frozen mask sweep](coverage.json)
· [Single-drop per-orbital bounds](single-drop.json).
