# Local b5 branch composition after Round 10 orbital reseeding

Fixed FeMoCo only. Start from the Round 10 four-sweep diverse continuation
(official word E2 4.012135 Ha). Keep every shared low-three-bit label exactly
fixed. The two physical words per angle are q and q+24; switching them is
a signed quarter-turn and does not change the lookup's low-bit structure.
These archives regenerate diagnostic one-body words and are not official
submissions. All reported chemistry uses the unchanged word evaluator.

## Matched control

Refit group PSD weights cyclically with forward then reverse order.
For branch-enabled arms, enumerate all physical single-angle branch changes
per row, exclude exact sign changes/zero orbital perturbations, and use the
same first-order packed-Gram score to shortlist 96. Either continue with
the linear score or replace it with a finite, fixed-weight chemistry
change score including quadratic terms. Test a shortlist of 24 through
an identical width-three beam, considering up to three flips in distinct
rows of the group and preserving the original incumbent as the comparator.

The next-level beam is a proposal search, not proof of optimality. For
each candidate row subset with feature matrix F, let G=FFᵀ and K=FRFᵀ
for the exact current residual R with the group removed. Diagonalizing G
gives a row-space orthonormal transform. In that transform, the squared
positive eigenvalues of K up to the rank cap reproduce the groupwise PSD
fit objective from the ordinary SVD. Cache G and K for the whole candidate
bank; compute each small subproblem by gathering rows and columns. For
ill-conditioned or singular G use the stable original SVD. The chosen
move is independently rechecked using the original SVD solver. A synthetic
test verifies parity for random matrices and exercises the fallback.

Test the exact J7/L6 gate count at each sweep boundary and roll back any
over-cap sweep. The cap is 1,245 forward T/pass, the unchanged seed's actual
lookup cost rather than its looser 1,348-T λ=52 scenario limit. Re-emit
the full final table and cross-check its exact count. The matched weights
control uses the same group schedules and number of refit passes; the two
branch screens receive equal width, shortlist and depth. Distinct outcomes
mean their actual candidate counts can differ due to row collisions.

## Reproduce

Use the untouched S14 and official FCIDUMP, as in the
[Round 10 fixed-label setup](../../round10/labels/JOINT_WINDOWS.md).
Add the Round 10 label optimization directory to that PYTHONPATH. Set
`R10BEST` to the four-sweep `further/diverse/diagnostic.npz` reproduced
with [Round 10 orbital reseeding](../../round10/geometry/ADDRESS_CONDITIONED_RESEED.md).

```bash
HERE="$P/research/round11/polish"; R="$P/research"
export PYTHONPATH="$R/round10/labels:$PYTHONPATH"
python "$HERE/local_branches.py" --test
for arm in weights linear finite; do
  python "$HERE/local_branches.py" --s14 "$S14" --seed "$R10BEST" \
      --mode "$arm" --out "$OUT/$arm" --sweeps 3 --cap 1245
done
```

Run the unchanged exhaustive lookup check on the winning diagnostic:

```bash
python "$R/round9/template/emit_templates.py" "$OUT/finite/diagnostic.npz" "$OUT/finite-exact"
```

## Actual results

| Arm | Sweep 1 E2 (Ha) | Sweep 2 E2 (Ha) | Sweep 3 E2 (Ha) | Total group trials | Changed angles | Exact J7 forward T/pass |
|---|---:|---:|---:|---:|---:|---:|
| [Weight-only](weights-receipt.json) | 3.998142 | 3.996738 | 3.996117 | 0 | 0 | 1,245 |
| [Linear screening](linear-receipt.json) | 3.968969 | 3.951097 | 3.935032 | 11,649 | 52 | 1,245 |
| [Finite screening](finite-receipt.json) | 3.872678 | 3.805953 | **3.757473** | 11,162 | 199 | 1,245 |

The finite score lowers E2 **5.97%** versus the matched weight-only
refit, **4.51%** versus linear screening, and **6.35%** versus the
Round 10 seed. With nearly equal geometry-score counts, finite screening
finds substantially more accepted switches; the first-order term alone
does not account for finite curvature over a quarter turn. The relaxed
signed union-span floor drops from 1.561139 to 1.543943 Ha; it grows to
1.573494 Ha from linear screening despite that arm reducing the grouped
objective. This suggests that most realized improvement here is group
allocation, not a radical change to the overall packed-pair span.

The **exact emitted** count is identical in all three arms, with peak
ANGLE width 115. The winning finite lookup passed **90,112 simulated
dirty-word/padding applications**, including undo, in the
[exhaustive replay](exact-finite.log). Its 3.757473 Ha error remains
188× above the unchanged 0.020 Ha E2 gate. No full score or 30× result.
