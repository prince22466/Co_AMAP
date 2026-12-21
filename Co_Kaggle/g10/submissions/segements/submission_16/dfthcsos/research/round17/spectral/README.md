# Fresh sparse signed-orbital pursuit

This lane tests a different **initializer**, not an official score. Start from the
unchanged FeMoCo packed two-body target and the same pinned one-body angles,
but discard all incumbent two-body rows, group supports, and coefficients.
At R27/B23/C12, give each group an exactly representable six-bit palette of
one-coordinate orbitals and two-coordinate normalized combinations
\(\cos(\theta)e_i+\sin(\theta)e_j\). Unlike an exact coordinate atlas, selection
does **not** close each combination by including both endpoints. This allows
a mixed atom to couple two diagonals and an off-diagonal in one direction.
Only sign and amplitude availability vary in the matched trace controls.

On each of two sweeps, remove the current group, compute eight leading
positive residual modes, and greedily choose 23 rows. Normalize each projected
mode score by the remaining physical packed norm, recomputing after each
pivot; the cache uses the exact Gram law
\(\langle f(u),f(v)\rangle=(u^Tv)^2\). Decode the selected b6 words and solve the
full local optimal rank-capped PSD fit, including the old group as a control
during the reverse sweep. The extra signed arm maximizes the squared
Frobenius marginal of the same low-rank screen. If \(z\) is the new normalized
positive-mode row and \(Z\) the accepted rows, its priority is
\(\|z\|^4+2\|Zz\|^2\), not just \(\|z\|^2\). The synthetic oracle matches
a dense projection and greedy pivot for both priorities.

| Arm | Exact E2 (Ha) | Packed-feature rank | Stored block-channel rank sum | Exact J8/Q128 T/pass, original → dormant-completed |
|-----|---------------:|--------------------:|------------------------------:|----------------------------------------------------:|
| Trace, equal plus | 5.398752943 | 130 | 134 | 1226 → 1033 |
| Trace, equal ± | 4.580543996 | 215 | 189 | 1392 → 1208 |
| Trace, equal + asymmetric ± | 4.645169296 | 266 | 169 | 1481 → 1325 |
| Frobenius, equal ± | 3.028665990 | 277 | 228 | 1408 → 1229 |

Signs reduce E2 by 15.16% relative to the single-sign palette. With the same
two-candidate-per-pair bank, the Frobenius marginal further reduces E2 by
33.88%; amplitude enrichment alone did not. The group visits, eigensolver
mode counts, candidate generation rules and two sweeps are matched except for
the stated palette or pivot objective; larger banks necessarily cost more
classical screening. All current fixed geometries miss both the necessary
290-direction rank and the 0.020 Ha E2 gate. These are initializer experiments:
a final model needs richer than two-coordinate physical orbitals. This comparison
does not show that the trajectory remains useful after densifying the rows.

Each selected emitted layout checks all 81,920 dirty/padding/undo applications.
Dormant completion changes neither physical orbitals nor E2, has a fixed
two-sweep budget and does not change any one-body angle words. Resource
scenarios assume λeff=52; J8/Q128 has a cap of 1237 forward Toffolis per pass
at this shape in that scenario. No E1, complete official score, or resource
feasibility at any actual fitted λeff is inferred.

## Reproduce

Use the [R15 atlas environment](../../round15/init/README.md) with the pinned
hydrated FeMoCo inputs, `S14` and `B6` (R13 completion-first winner), adding
R16 native completion and its imports from the
[completion recipe](../../round16/general/README.md). Run inside this folder
with a new `OUT` directory and single-thread OpenBLAS/OMP:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python test_sparse_palette.py
for a in plus signed asymmetric; do
  python sparse_palette.py --source "$S14" --incumbent "$B6" --out "$OUT" --arm "$a"
  python "$R/round15/init/check_atlas.py" "$OUT/$a.npz" "$OUT/$a.json" "$OUT/exact-$a"
  python "$R/round16/general/native_completion.py" "$OUT/$a.npz" "$OUT/complete-$a" \
      --rounds 2 --offers 4 --js 8 --check
done
python sparse_palette.py --source "$S14" --incumbent "$B6" --out "$OUT/frobenius" \
  --arm signed --objective frobenius
python "$R/round15/init/check_atlas.py" "$OUT/frobenius/signed.npz" \
  "$OUT/frobenius/signed.json" "$OUT/frobenius/exact"
python "$R/round16/general/native_completion.py" "$OUT/frobenius/signed.npz" \
  "$OUT/frobenius/complete" --rounds 2 --offers 4 --js 8 --check
```

Source and output digests and complete traces are in the receipts and exact
logs beside this note.
