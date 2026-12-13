# Reverse deletion at the 148→147 near-plateau

**No score offer.** The pinned 148-square parent has side 12.65685424949239; the 147-square incumbent is 12.65104355317265. An actual improvement must beat the latter, not just reproduce the larger parent after deletion. This complements the earlier 146→147 insertion experiments.

Exhaust all 148 individual deletions, then use a sparse fixed-bearing separation program with the signed support choices inherited from each compacted parent. All 148 reach side 12.656854477 to nine decimals. Select 16 by that score and cropped extent, and match 16 uniformly sampled deletions against them. Compare direct fixed-axis packing with equal-budget full-coordinate/angle optimization, then a free-angle vertex-linearized squeeze. All 96 saved-stage outputs pass direct, Python float, pandas default-and-save and round-trip-and-save. Both arms best **12.656854476771604**, no gain. Deleting the center of the analytic five-square pinwheel and applying successive bounded LP squeezes recovers the 2×2 axis packing at side 2.000000020; this is a control, not a score change.

## Why extra small kicks were unlikely to help

For each of 148 cropped parents form a local branch from the signed separating faces selected by the contact model, allowing all remaining translations and bearings to vary independently within a common radius per component. Relax every linearized constraint by an outward uniform Taylor error bound of 6 times the radius squared. For a pair the displacement-dependent remainder is bounded by the initial center span times r²/2 plus 2√2 r²; the rotating other corner contributes at most √2 r². These bounds cover every retained pair in the model (center span ≤1.65) and every wall. Recover a lower bound from an explicit nonpositive dual and minimize the stationarity residual over the trust-region bounds; do not use the reported primal optimum as the lower bound. Arithmetic is guarded numerically, not interval-certified.

| Per-component radius | Lowest supported side lower bound across 148 deletions | Neighborhoods that cannot beat S13 |
|---:|---:|---:|
| 0.004 | 12.6555711255 | 148 |
| 0.008 | 12.6517223046 | 148 |
| 0.012 | 12.6453076033 | 0 |

This applies only while the named separations are retained and variables remain in the stated neighborhoods. It neither rules out a change of separating face nor proves an unrestricted n147 bound.

Replay from `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m autoresearch.temp8.dotty_1.plateau_drop.drop submissions/submission_13.csv plateau_run --workers 2
python -m autoresearch.temp8.dotty_1.plateau_drop.local_dual submissions/submission_13.csv plateau_run/dual.json
```
