# FeMoCo: what can change without loading new orbital angles?

The Submission 21 coefficient fit is very near both 20 mHa accuracy cutoffs and the strict gap floor. This study asks which changes can help if the decoded orbital rows stay fixed. It is not a new speed record. **No upstream factorization or circuits are redistributed here.**

## Reproduce

From the repository root, using an environment with NumPy, SciPy and the official kickmix package installed:

```bash
G10=Co_Kaggle/g10
VERIFIER="$G10/competition_material/google-verifiable-quantum-circuit-compilation/dfthcsos"
S21="$G10/submissions/segements/submission_21/dfthcsos/submission.npz"
# The official FCIDUMP must be present in $VERIFIER, not just its Git LFS pointer.
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 python "$G10/submissions/segements/submission_21/dfthcsos/research/round01/chemistry_study.py" \
    --verifier "$VERIFIER" --input "$S21" --output results
```

A two-thread CPU is enough. By default the script runs 150 sweeps at six channel counts and writes only the numerical receipt `results/study.json`. To emit a local candidate with wider chemistry margins, add `--write-robust`. To repeat the official 64-shots-per-address validation, also add `--exact-circuits PATH` for the independently built **exact** angle-lookup directory using the same words and tree. The verifier then writes `results/robust-official.json`. It must be run again when circuit bytes change; its structural checks alone do not prove XOR behavior for arbitrary incoming target words.

## Findings

1. **Rotating existing channels cannot lower the normalization.** For each group, let F consist of the basis weights and the stored identity-row coefficients. The current two-body normalization is the sum of squared column 1-norms of F, divided by four. The triangle inequality gives an orthogonal-rotation-invariant lower bound, the sum of absolute entries of FFᵀ divided by four. Both values are 268.542499357 for the baseline, so a change of channel coordinates alone cannot help.
2. **Simply dropping channels misses chemistry accuracy before yielding enough savings.** The fit operates on the actual seven-bit decoded orbital outer products. It whitens each group's span, then repeatedly subtracts the other groups and fits a positive semidefinite rank-C approximation of the remainder. These are achieved errors, not proofs of optimality over fixed groups: even C44 remained above 20 mHa, while C45 reached about 19.58 mHa. There is a separate mathematical obstruction independent of orbital choice: R=9 and C=31 limit the total rank to 279. The tail singular values of the full shifted two-body target give an unrestricted lower bound of 23.714 mHa; for C32 it is 20.514 mHa. Both exceed the 20 mHa gate.
3. **Rounding the existing 7-bit table to 6 bits cannot be rescued only by weights.** Project the target on both sides onto the span of *all* two-body orbital outer products, allowing arbitrary cross-group coupling and unlimited channels. The residual is a lower bound for any fixed dictionary: about 12.38 mHa at the original 7 bits, ≥331 mHa at rounded 6 bits, and about 450 mHa at rounded 5 bits. This does not exclude training new, low-bit orbitals.
4. **Wider numerical margins are attainable without changing the table.** Blend two percent of the improved C45 fit into the original weights after aligning channel bases. Adjust native identity offsets against the true one-body reconstruction and gap. The unchanged verifier with independent reference lookup passed all 78,016 shots: E1 about 19.970 mHa, E2 about 19.984 mHa, gap 3.91492 Ha. Effective normalization was about 46.873 rather than 46.862: a 0.023% tradeoff, not a speed improvement. Derived weights remain for research until upstream permission and competition eligibility are established.
