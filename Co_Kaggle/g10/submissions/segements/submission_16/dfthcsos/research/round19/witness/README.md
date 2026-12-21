# Group-aware FeMoCo geometry screen before coefficient fitting

For one fixed set of decoded orbitals, let \(Q_g\) contain orthonormal columns spanning group \(g\)'s packed real pair features. The two-body matrix takes the form \(M=\sum_g Q_g A_g Q_g^T\), where every \(A_g\) is positive semidefinite (PSD). This screen drops all channel rank limits but retains membership in the original groups. It is not a full chemistry verification or a circuit score.

## Signed search and PSD witness are different quantities

Use the thin, untruncated QR of each decoded group: even numerically near-null directions are retained, favoring a permissive screen. Form another thin QR \(U\) of the concatenation. Make a trial residual \(Z=H-\sum_g Q_g B_g Q_g^T\) by alternating exact coordinate projections with **signed** \(B_g\). Internally the updates use \(V_g=U^TQ_g\) and pairwise overlaps \(V_j^T V_g\); no explicit global least-squares design matrix is built. The stored signed residual norm describes the current signed solve. **It is not a lower bound.**

Any symmetric \(W\) satisfying \(Q_g^T WQ_g\preceq0\) for all groups has \(\langle W,M\rangle\le0\) for all PSD fits. Thus \(\max(0,\langle W,H\rangle/\|W\|_F)\) lower-bounds the feasible Frobenius error. At each sweep, recompute \(Q_g^TZQ_g\) in the compressed space, and bound its positive spectral leakage by \(\epsilon=\max(0,\max_g\lambda_{\max}(Q_g^TZQ_g))\) plus explicit floating guard. Both \(Z-\epsilon I\) and \(Z-\epsilon UU^T\) are polar witnesses (each shift acts like \(\epsilon I\) in all the groups); use the better ratio and record both. The receipt also reports the separate trace-leakage inequality using the largest absolute block eigenvalue:
\[
\max\!\left(0,\frac{\langle Z,H\rangle-\epsilon_\mathrm{abs}\operatorname{tr}H}{\|Z\|_F+\epsilon_\mathrm{abs}\sqrt{d}}\right).
\]
Here \(d\) is the packed dimension; the inequality follows from \(\operatorname{tr} M\le\operatorname{tr} H+\sqrt d\|H-M\|_F\). Maintain the group-blind lower bound as a fallback whenever the iterative witness has not improved it. A value above 0.020 Ha rejects the tested frozen geometry; a bound below that value is not a pass. Group basis orthogonality and span residuals are checked and logged. Arithmetic is float64 with conservative \(10^{-9}\max(1,\|H\|_F,\|M_\mathrm{signed}\|_F,\|Z\|_F)\) slack, not an interval certificate for a result arbitrarily close to the gate. The observed margins are large.

The synthetic oracle checks a missing cross-group coupling whose group-blind bound is zero, a nonorthogonal signed projection against dense explicit least squares, and an exactly feasible PSD target.

## Result on four exact decoded six-bit checkpoints

The group-aware screen separates the architectures better than their global spans do. All four have R20/B31/C15. Each reported bound applies only to its own geometry.

| Checkpoint | Measured E2 (Ha) | Group-blind lower bound (Ha) | Group-aware PSD bound, 24 sweeps (Ha) | Positive block leakage at best witness (Ha) |
|---|---:|---:|---:|---:|
| [R18 frozen atlas, 15 coefficient sweeps](r20-frozen.json) | 2.235495 | 1.216062 | 2.050554 | 0 within numerical slack |
| [R18 budgeted dense-price tail](r20-dense-price.json) | 2.431098 | 1.140687 | 1.737847 | 0.007939 |
| [R18 dense spectral affinity](r20-spectral-affinity.json) | 5.728901 | 1.386596 | 5.597286 | 0.004266 |
| [R19 cross-group row mix](r20-groupmix.json) | 2.101435 | 1.215933 | 1.724178 | 0.006502 |

For the R19 row mix, [48 sweeps](r20-groupmix-48.json) tighten the rejection bound to **1.882968 Ha** (positive leakage 0.000603 Ha; raw signed residual 1.898586 Ha; simpler trace bound 1.850112 Ha). The refresh lowers the group-aware floor by 0.167586 Ha versus the original frozen atlas despite an almost unchanged group-blind lower bound; the true geometry is improved but still decisively excluded at 0.020 Ha. The dense-price geometry has a weaker 24-sweep floor but a worse realized fit, illustrating why the witness is a **rejection tool** rather than a candidate score. Where needed, tighten the signed solve and re-evaluate the *actual* leakage instead of treating its signed residual as certified.

## Reproduce

Use the [R16 setup](../../round16/general/README.md) with the pinned S14 archive, unchanged FeMoCo target and Round 3 packed convention. The four input NPZ hashes are pinned in the JSON summaries. Their producing experiments are [R18 frozen atlas](../../round18/tails/README.md), [R18 dense-price](../../round18/dense/README.md), [R18 spectral affinity](../../round18/lowrank/README.md) and the [R19 group mixing experiment](../groupmix/README.md).

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python test_group_witness.py
    python group_witness.py "$S14" "$ARCHIVE" result.json --sweeps 24
    python group_witness.py "$S14" "$MIXED_ARCHIVE" mix-48.json --sweeps 48
