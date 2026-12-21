# Zero-LSB six-bit inactive-angle completion

Fixed FeMoCo only. This is a **resource experiment**, not an official
score or a C12 chemistry refit. It keeps the exact Round 12 finite-polish
factor weights and decoded molecular orbitals while testing the C12
resource scenario from the Round 12 rank study. The sixth precision bit
remains zero for every word. Consequently any benefit is new room for
later chemistry training, not a change to the chemistry here.

With the physical input to a Givens rotation exactly zero in both
coordinates, its word can be changed without moving the orbitals.
We propagate exact zero support in the rooted chart, as in the
[Round 12 completion](../../round12/frontier/README.md). Here the
goal is a six-bit layout with a different batch stride. Optimize
the permitted XOR-24 high-branch changes in the original five-bit chart
for J7 or J8, then embed into six bits. This is equivalent to XOR 48
at those same inactive b6 words while retaining b6 bits 0–3. Round 12's
J9-oriented result is included both unchanged and as a separate warm
start. All native and warm arms use eight sweeps and the same 24-proposal
shortlist. Select layouts by the λ=52 C12 cost proxy from a deterministic
quotient-compiler grid over batch sizes, splits and bank prefixes, with
actual ANGLE Q≤128. Emit the best J8 and independently chosen J7 layouts.
The exhaustive weighted output-basis comparison is for their fixed
unbanked L6 split, not all possible circuit architectures.

| Embedded word treatment | Best tested stride | Forward T/pass | Peak ANGLE Q | C12 λ=52 proxy | C12 remaining T/pass |
|---|---:|---:|---:|---:|---:|
| Unchanged b5 words | J8 | 1,165 | 128 | 108.986M | 72 |
| Inherit R12 b5/J9 completion unchanged | J8 | 1,168 | 128 | 109.105M | 69 |
| Native J7 completion | J7 | 1,117 | 122 | 105.398M | 165 |
| **Native J8 completion** | **J8** | **1,065** | **128** | **105.023M** | **172** |
| Warm J7 from inherited result | J7 | 1,123 | 122 | 105.632M | 159 |
| Warm J8 from inherited result | J8 | 1,070 | 128 | 105.222M | 167 |

The J8 candidate changes 1,676 high-branch choices drawn from 23,521
symbolically inactive words. Maximum reconstructed-vector change:
**1.80e−16**. Official word E2 on every arm is bit-for-bit unchanged
at **3.1143441453661995 Ha**, far above 0.020 Ha. The J8 improvement
is **100 forward T/pass (8.58%)**, and the independently optimized J7
layout saves **103 T/pass** at the lower peak width, compared with
the unchanged J7 control. Carrying J9's completion across layouts
without adapting it instead makes J8 slightly worse. The two chosen
circuits passed all 81,920 (J8) and 90,112 (J7) dirty-XOR,
zero-padding, forward and undo applications.

## Reproduce

Use the untouched official data and environment from the
[Round 12 frontier](../../round12/frontier/README.md). `FINITE` is the
original [Round 12 finite-polish](../../round12/compose/FINITE_AFTER_MARGINAL.md)
NPZ; `INHERITED` is the Round 12 eight-sweep completion on that **same**
finite-polish NPZ. Use a fresh scratch output path. Add both dependency
script directories used in the Round 12 frontier, plus its own folder.

```bash
R="$P/research"
export PYTHONPATH="$R/round12/frontier:$R/round10/arch:$PYTHONPATH"
python "$R/round13/encoding/embedded_completion.py" "$FINITE" "$INHERITED" "$OUT" \
    --sweeps 8 --checks 24
```

[Measured receipt](embedded-receipt.json) · [Exact lookup checks](exact-checks.log).
