# New orbital dictionary from the FeMoCo target

This is a fixed-dictionary feasibility screen, not a submission. It does not initialize any orbital or coefficient from S21. The S21 NPZ is passed only as the input handle required by the official verifier API to load the pinned FeMoCo FCIDUMP and fixed shift.

1. Pack the shifted reference integrals on orthonormal symmetric orbital pairs.
2. Take its leading R×C real square-root generators. Balance groups by similarity of the generators' orbital-support Gram matrices.
3. For each group, construct B new rank-one orbital projectors. Choose the next projector by the largest reduction in the shared residual, including candidate axes from a mixture of several generators. Physically orthogonalize each candidate against the already-selected projectors (used for projection; the stored atoms remain rank one).
4. As an optimistic diagnostic, disregard the group assignments and allow arbitrary signed couplings between *all* new projectors. The norm of the target minus its two-sided projection on that span is a lower bound for this real-valued dictionary.

| R, B, C | Full-spectrum truncation, mHa | New dictionary lower bound, mHa | Initial grouped fit, Ha |
|---|---:|---:|---:|
| 18, 63, 23 | 3.506 | 221.696 | 3.237 |
| 24, 47, 18 | 2.828 | 232.699 | 5.172 |

The rank budget by itself is compatible with the 20 mHa threshold, but the tested greedy orbital-dictionary initialization is not. Both fail *before* rounding/compilation and even after relaxing all coefficient-rank constraints. This does not rule out other grouping rules, other learned orbital directions, or other initializations of the same shapes.

## Reproduce

Use the official FeMoCo FCIDUMP, not its Git LFS pointer. The environment needs NumPy, SciPy and kickmix for the verifier imports. No verifier gate was changed or checked against a fabricated candidate.

```bash
G10=Co_Kaggle/g10
PKG="$G10/competition_material/google-verifiable-quantum-circuit-compilation"
S21="$G10/submissions/segements/submission_21/dfthcsos"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 python "$S21/research/round05/target_greedy.py" \
    --verifier "$PKG/dfthcsos" --input "$S21/submission.npz" --output /tmp/target-greedy.json
```

[Metrics receipt](receipts/target-greedy.json)
