# Original FeMoCo group merge experiments
This is research, not a 30× solution. Only original S14 and its own reconstructed descendants plus the official fixed-shift FeMoCo reference are used. No other competition segment is loaded.

## Method
Treat each normalized spatial orbital row as the packed feature
(f(u)_{pq}=(1;mathrm{or};sqrt 2)u_pu_q) over the lower triangle. Packing on both index pairs preserves the full four-index Frobenius norm. Each group's physical channel matrix is (X=w^T f(U)). The shifted reference is
(M=mathrm{ERI}+(S\otimes I+I\otimes S)/2) in the same isometric basis.

For a pair, concatenate its original channels and bases, rotate the native SOS offset to one anchor axis, and take dominant physical (X) modes in the perpendicular space. Backward basis enumeration uses the exact least-squares projected Gram-change proxy. Nonlinear L-BFGS then refits the retained orbital vectors and weights, with vectors normalized on every evaluation. Its loss uses the actual global reference, not the difference to the previous model:
[
\left\|M-\sum_{\rho\notin\{i,j\}}X_\rho^TX_\rho-X_\mathrm{merge}^TX_\mathrm{merge}\right\|_F^2.
]
Analytic derivatives are applied to the packed pair features and normalized unit vectors. Optionally add an exact-differentiated physical SOS-gap margin penalty so local H1 changes do not defeat the resource savings; native offsets move only through the specified transformations and the official fixed symmetry shift never changes.

Deeper checks round the new rows on the Givens tree, then fit their weights at the actual quantized geometry. The true one-body eigenbasis is re-encoded after any change to the physical H1 contraction. A separate global off-axis refit can improve residual across all groups without changing native W contraction or angling: rotate each group into an offset axis and keep that channel fixed, whiten its accepted projector span, and fit all perpendicular coefficients directly to the reference Gram. Covariance-only refit is a narrower alternative.

## Reproduce the first changed-R proof
Set PYTHONPATH to the parent of the unchanged dfthcsos verifier package. Its packaged FeMoCo FCIDUMP must be LFS-hydrated and pass the published hash check. For NumPy 2.5.5/SciPy 1.17.0, use:

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
python make_target.py "$S14/submission.npz" "$OUT/setup.npz"
python merge_probe.py --source "$S14/submission.npz" --dir "$OUT/probe60" \
    --basis 60 --channels 55 --pairs 4 --steps 75 --screen 24 \
    --packcache "$OUT/setup.npz"
python deepen.py --source "$S14/submission.npz" --warm "$OUT/probe60/merge-55-64.npz" \
    --setup "$OUT/setup.npz" --out "$OUT/deep5564" --steps 350
```

The 12-bit changed-R proof reached e1 3.361129 mHa/e2 19.569247 mHa/Λ308.61781/gap4.12552809. The ordinary scoring stage requires custom ANGLE circuits for the new size and changed words; do not score with S14's unchanged address table. The banked compiler from the existing chemistry branch can generate ANGLE circuits for its own factorization. The original full verifier passed all 250,624 required shots on the R64/C60 proof and on a further covariance-refitted R64/C30 variant. Their tested scores were 2.46543B and 2.42449B respectively, both worse than the earlier 2.01264B original candidate.

For a much more aggressive shape diagnostic, run:

```bash
python paired_shape.py --source "$S14/submission.npz" --setup "$OUT/setup.npz" \
    --out "$OUT/paired33" --b 88 --c 45 --steps 18 --sweeps 1
```

One global sweep improved continuous e2 420.198 mHa to 183.032 mHa. This fails the 20 mHa gate before quantization; even zero-cost ANGLES at b12 would give a 313.99M lower score bound for that shape. Do not treat reduced R alone as proof of resource progress. This was an explicit negative control on the merge method, not a global feasibility bound.

`python -m unittest -v test_merge_probe` passes four checks: packed pair isometry, projected coefficient correctness, analytic physical-gap derivative, and angle encode/decode.

## 11-bit/C28 follow-up: first verify the numerical gates
Start from the reproducible original S14-derived C28/11-bit arm (same chemistry branch's documented builder with margin refinement, J=3). Let `$BUILT_B11` name the resulting folder containing its `submission.npz`; the run used archive SHA-256 `9325fbd1471185389e45474490f42acc1877d1b9d3844de9c0cb3b5910690943`. Rebuilding with a different BLAS version may give different byte hashes even when metrics agree.

```bash
python prepare_state.py "$BUILT_B11/submission.npz" "$OUT/setup.npz" "$OUT/b11c28-state.npz" --bits 11
python merge_probe.py --source "$BUILT_B11/submission.npz" --dir "$OUT/probe11c28" \
    --bits 11 --basis 60 --channels 28 --pairs 4 --steps 375 \
    --pair 55 64 --pair 63 64 --pair 53 64 --pair 30 64 \
    --packcache "$OUT/b11c28-state.npz"
python deepen.py --source "$BUILT_B11/submission.npz" --warm "$OUT/probe11c28/merge-63-64.npz" \
    --setup "$OUT/b11c28-state.npz" --out "$OUT/b11-deep6364" --steps 375 \
    --bits 11 --shift-weight .001 --save-diagnostic
python deepen.py --source "$BUILT_B11/submission.npz" --warm "$OUT/b11-deep6364/continuous_warm.npz" \
    --setup "$OUT/b11c28-state.npz" --out "$OUT/b11-gapaware" --steps 335 \
    --bits 11 --shift-weight .001 --sos-gap-target 3.99 --gap-weight .012 --save-diagnostic
python polish_off_axis.py "$OUT/b11-gapaware/not_submission_diagnostic.npz" "$OUT/setup.npz" \
    "$OUT/b11-gapaware/global-off-axis.npz" --steps 28 --e2-target .01965
```

The gap-aware rewrite kept the native offset norm while fitting the real SOS gap: 4.13325→3.99298 Ha. Its own quantized chemistry was still outside the 20 mHa gate (20.4304 mHa), so retain it only as a training state. The final off-axis stage, which changes weights but not the angle table, reached e2 **19.646882 mHa**, e1 **6.288522 mHa**, gap **3.99298432 Ha** and λ_eff **48.60808935** through unchanged official word metrics, giving a real R64/B60/C28 and 11-bit chemistry candidate. Output NPZ SHA-256 `953ece93a1b74c675026a4c57442ad2a790c7f794743559f9dc95ac148955b93`. The section below records the full verification for these exact angle words.

## Full circuit verification of the gap-aware 11-bit arm

After the numerical global-off-axis.npz step above, use the same official
verifier as before (P16 is the Submission 16 dfthcsos source directory):

```bash
python "$P16/research/angle_gauge.py" "$OUT/b11-gapaware/global-off-axis.npz" \
    "$OUT/gap-aware-gauged.npz" --bits 11
python "$P16/banked_anf.py" "$OUT/gap-aware-gauged.npz" "$OUT/gap-aware-compiled" \
    --brot 11 --batch-size 3 --low-width 6 --bank-bits 2 --compress-output
python -m dfthcsos.verify "$OUT/gap-aware-compiled" > "$OUT/gap-aware-official.json"
```

[The unchanged full verifier passed](../receipts/r64-c28-gap-aware-official.json)
all 250,624 shots. The new cost is **2,011,393,939.34**, only 0.06175% below
the first-round best. The other R64 configurations are worse than R65.
This is a local score, not a 30× solution or a Kaggle submission.
