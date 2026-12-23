# Seven-bit grouped-PSD straight-through training on FeMoCo

Every two-body forward pass rounds latent angle coordinates to integer codes
0–127, decodes the ordered Givens rotations, and predicts the full shifted
two-body tensor using a sum of within-group positive semidefinite factors.
The shape is (R,B,C)=(18,63,23). The cutoff is 0.020 Ha. This tests the
actual grouped word-decoded E2, not the unrestricted covariance error and
not a scored or one-body-tested submission.

Within each group, 23 real channel vectors weight 63 orbital outer products.
The initial rows are whitened for numerical conditioning; training changes
their angles and channel weights jointly. The weight map remains internal
to each group and the export undoes the conditioning. Initial weights come
from 20 blockwise residual-fitting sweeps using only nonnegative
covariance eigenvalues. The continuous-angle derivative used as the
straight-through surrogate at the integer words is computed by reversing
the ordered rotations. Gradient checks compare to the *smooth extension*
at those words, not to the derivative of rounding. Every training checkpoint
compares the packed objective to an explicit tensor reconstruction with
the official word decoder. A separate CLI cross-checks the best local
export with the official full four-index two-body reconstruction. Finally, a full-target
projection onto the span of the learned projectors gives an optimistic floor
for any subsequent weights on those words, even with no grouping or rank constraints.

The control has identical slope checks, initial orbitals and coefficient
sweeps, weight learning rate and number of parameter steps, but freezes
the words. Both use deterministic full-objective Adam. Errors reported are
the best over training rather than just the last iterate. The baseline
words use the inverse Givens parameterization; when initialized from
supplied orbitals, this need not reuse their exact stored angle table.
Reusing a score, lookup cost, or claimed originality from that input
would be incorrect.

## Results

All errors in Hartree. The hard-forward score in this table is the best **two-body
error**, not an official submission score. Best means the lowest directly
verified E2 over training; the incumbent winning circuits remain unchanged.

| Initial orbitals | Steps | Start | Frozen words | Learned words | Relative E2 reduction vs frozen | Free-weight floor on learned words |
|---|---:|---:|---:|---:|---:|---:|
| Target-only R06 | 300 | 1.149647 | 1.056752 | 0.561564 | 46.86% | 0.206766 |
| Four shared anchors | 150 | 0.909813 | 0.789322 | 0.499060 | 36.77% | 0.159649 |

Neither experiment clears the 0.020 Ha E2 gate, even under a final
unrestricted covariance refit. Learning the words helps on both starts;
neither more coefficient-only fitting on the terminal selected words nor
scoring these failed factorizations is warranted. No E1, chemistry
normalization, lookup cost, circuit, or Kaggle result is claimed.

## Reproduction

In the Round 06 environment with official data materialized, set the
variables in its reproduction instructions. Run from the directory
containing these scripts. `$WORK/span-resumed.npy` means the final
local checkpoint from both stages of Round 06, not its first 200 steps.
The table uses the supplied S21 group split only as a numerical research
seed. It makes no originality or submission claim about inherited chemistry.
Pin Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and BLAS threads for exact
trajectory comparisons; tiny floating differences can change later integer steps.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PKG"
R="$S21/research"
python make_anchored_start.py --research "$R" --input "$S21/submission.npz" \
    --output "$WORK/r04-anchored.npy"
for trial in target anchored; do
    if [ "$trial" = target ]; then
        start="$WORK/span-resumed.npy"; steps=300; train_threads=2
    else
        start="$WORK/r04-anchored.npy"; steps=150; train_threads=1
    fi
    args=(--research "$R" --verifier "$PKG/dfthcsos" --input "$S21/submission.npz"
          --orbitals "$start" --iterations "$steps" --angle-lr .1 --weight-lr .001)
    OPENBLAS_NUM_THREADS=$train_threads python quant_ste.py "${args[@]}" --output "$WORK/$trial-ste.json" \
        --save-local "$WORK/$trial-best.npz"
    python quant_ste.py "${args[@]}" --freeze-words --output "$WORK/$trial-frozen.json"
    python audit_quant_ste.py --verifier "$PKG/dfthcsos" --input "$S21/submission.npz" \
        --fit "$WORK/$trial-best.npz" --receipt "$WORK/$trial-ste.json"
done
```
Only scripts, experiment summaries and numeric receipts are needed for distribution.
