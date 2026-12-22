# Round 07: independently audited compact resource budget and direct grouped fit

**Verified best remains 13.063731919×.** These FeMoCo diagnostics did not
produce a candidate for official verification. The results are not scores.

## Independent audit of the Round 06 real dictionary

A standalone FCIDUMP parser and a full SVD reproduce the unrestricted
real two-body error of **19.7363 mHa**. Constraining the total rank to 414
and requiring positive semidefiniteness, but still allowing mixing across
groups, raises the error floor to **19.9253 mHa**, only **0.0747 mHa** below
the chemistry limit. That is not a grouped, rounded or one-body check.

For the compact shape (18, 63, 23), the official resource formulas at
the incumbent effective normalization allow at most **3,822** ANGLE
Toffolis per pass at seven bits and batch size five. At eight bits with
the same batch size, the inner PREPARE scratch jumps from 270 to 541
and the budget falls to **1,382**. The first budget makes seven-bit
optimization worth testing if chemistry can pass. Neither budget
predicts the cost of the new lookup tables, or assumes the normalization
actually transfers. See the [audit receipt](receipts/independent-compact-audit.json).

## Direct optimization with the group constraint

Starting at the real Round 06 orbitals, this experiment limits each
of the 18 original groups to 23 channels, with signed channel weights
permitted as a relaxation. Blockwise residual fits initialize weights,
then L-BFGS jointly moves orbitals and weights with no cross-group
coefficients. The fast objective is checked against an explicit
reconstruction of the full shifted target at every checkpoint, and
both gradient blocks are spot-checked with directional finite differences.
The included receipt records achieved errors, not a lower bound for
this shape. It does not enforce PSD, quantize the angles or measure a
score. The achieved error fell from **1.195529 Ha** after the initialization
sweeps to **0.227953 Ha** after 250 joint steps, still **11.4×** the 20 mHa
limit. The fit includes 129 negative channels and is not admissible. No
quantization or circuit synthesis was attempted for this fit. A fresh
projection on the final 250-step orbitals gave a **64.261 mHa** floor even
with unrestricted covariance. Thus weight-only polishing of these final
orbitals cannot reach the limit. The group-constrained path improved its
actual objective but moved out of the promising real span.

## Reproduce

Regenerate `$WORK/span-resumed.npy` using [Round 06](../round06/SPAN_OPTIMIZE.md).
From the repository root with the official FCIDUMP fully materialized:

```bash
G10=Co_Kaggle/g10
PKG="$G10/competition_material/google-verifiable-quantum-circuit-compilation"
S21="$G10/submissions/segements/submission_21/dfthcsos"
R="$S21/research"
export PYTHONPATH="$PKG" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
python "$R/round07/round06_audit.py" \
    --fcidump "$PKG/dfthcsos/FeMoCo76o113e.fcidump" \
    --orbitals "$WORK/span-resumed.npy" \
    --reference-receipt "$R/round01/receipts/s14-official.json" \
    --lookup-anchor-receipt "$R/round04/receipts/high-cache-official.json"
python "$R/round07/grouped_train.py" \
    --verifier "$PKG/dfthcsos" --input "$S21/submission.npz" \
    --orbitals "$WORK/span-resumed.npy" --iterations 250 \
    --output "$WORK/grouped-signed.json" --save-local-fit "$WORK/grouped-fit.npz"
python -c 'import numpy as np,sys; f=np.load(sys.argv[1],allow_pickle=False); np.save(sys.argv[2],f["orbitals"])' \
    "$WORK/grouped-fit.npz" "$WORK/grouped-final-orbitals.npy"
python "$R/round06/span_postcheck.py" \
    --verifier "$PKG/dfthcsos" --input "$S21/submission.npz" \
    --partition-source "$R/round04/compact_partition.py" \
    --orbitals "$WORK/grouped-final-orbitals.npy" --output "$WORK/grouped-final-orbitals-postcheck.json"
```
