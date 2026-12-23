# FeMoCo group-aware initialization via positive residual matching pursuit

**Outcome:** a stronger start than the matched fixed-mode control, but **not a feasible
factorization or a score improvement**. A union-span lower bound rejects all
three tested dictionaries before angle synthesis. This does not rule out
the shape or moving the orbitals again.

The shape is (R,B,C)=(18,63,23). The mode-selection decision is made for **the
whole group** against the **full shifted two-body target** in norm-preserving
packed-pair coordinates. For the residual left after groups 0 through i−1:
1. Propose 63 orbitals from one, two, or four matrix eigendirections of leading
   residual generators, without using any Submission 21 orbitals or weights.
2. Whiten these rank-one projectors. For this fixed span the best positive
   semidefinite rank-23 covariance is obtained from the positive eigenvalues
   of the projected residual. Choose the most captured squared Frobenius norm.
3. Jointly vary the group's normalized real orbitals for the specified number
   of L-BFGS steps using the gradient of this spectral objective. Commit only
   the positive semidefinite within-group contribution and update the
   residual. After all 18 groups, polish the positive semidefinite rank-23
   coefficients for 20 sweeps with the orbitals held fixed.

The matched control takes its candidate seeds from static bands of the
**original** target eigenspectrum instead of the **current** residual; the
frame choice, objective, positivity, optimizer and coefficient-polish budget
are otherwise identical. This is not a relabeling of source rows, a one-shot
covariance cluster, or continued optimization of the Round 06 dictionary.

| Mode | Local L-BFGS steps/group | Direct grouped E2 | After PSD coefficient polishing | Unrestricted union E2 floor |
|---|---:|---:|---:|---:|
| Fixed-mode control | 5 | 2.951464 Ha | 1.773041 Ha | 432.727 mHa |
| Current residual | 5 | 2.758804 Ha | 1.474970 Ha | 361.386 mHa |
| Current residual | 30 | 1.908132 Ha | 0.784685 Ha | 144.171 mHa |

The last column drops all group, sign and covariance rank restrictions and
reconstructs the exact target projection via thin QR. For the strongest
start, even this optimistic value exceeds 20 mHa by **7.2×**. Coefficient-only
polishing cannot fix it. The direct errors are achieved values for real,
within-group PSD factors; the last column is a lower bound for each fixed
orbital dictionary, not a bound for the shape. No quantization, one-body
fit, normalization, circuit construction or official submission verification
was attempted.

## Reproduce

From the repository root with the full official FCIDUMP (not its LFS pointer),
the official verifier environment, NumPy and SciPy installed:

```bash
G10=Co_Kaggle/g10
PKG="$G10/competition_material/google-verifiable-quantum-circuit-compilation"
S21="$G10/submissions/segements/submission_21/dfthcsos"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
for run in static:5 pursuit:5 pursuit:30; do
  mode=${run%:*}; steps=${run#*:}
  python "$S21/research/round08/group_pursuit.py" --verifier "$PKG/dfthcsos" \
      --input "$S21/submission.npz" --mode "$mode" --local-steps "$steps" \
      --output "${mode}-${steps}.json"
done
```

The existing input archive is used only as a handle for the official target
loader. The gradient check is performed at the initial frame; every group
also checks the projected decrease against the directly measured change in
squared two-body error. Only source and numerical receipts need publication.

For the independent SVD check in `receipts/pursuit30-svd.json`, rerun
`--mode pursuit --local-steps 30` with `--local-orbitals "$WORK/pursuit30.npy"`.
Use that file as `--orbitals` in the
[standalone Round 07 audit](../round07/README.md#reproduce). No checkpoint
binary is needed in the repository.
