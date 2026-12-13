# Switching blocking separators in existing compact packings

**Result: no improvement over S13.** The recovery control works; compact production sizes give the same width after changing the assigned separating faces. Do not spend more CPU on these windows.

## Control and experiment

The planted n=4 input has three tiles in a row and one above, with purposely poor contacts. The optimizer knows only those initial poses, not the known 2×2 answer. LP restricted to the original separating faces verifies at **3.0000000400000006**. Switching two faces in the beam or four in the joint variant yields a correctly packed **2.0000000200000003**, passing all three v20 parser routes. The two independently emitted control CSVs differ in tile placement.

Keep the S13 submission unchanged and compare to each size's v20 result on its original decimal pose text. Compute the width-constraining vertex/square-pair inequalities and rank them by the LP width dual. Then compare:

- Fixed vs bounded dual-ranked face switching (width 4, depth 3). Across 19 sizes × 2 radii: **4,464** LP calls, **3,087** feasible, and **23/38** best branched states had different separators. Both arms produced exact validated layouts. No improvement.
- A single HiGHS MILP simultaneously changes faces on up to 24 edges adjacent to a dual-active edge. This allows switches that may be infeasible one at a time. Across 19 sizes × 3 radii: **56/57** solved with optimal status in the modeled window; one case (n=68, ±0.78) reached the 1.25 s cap and is not an infeasibility result. **56** final candidates passed all three v20 parser routes. **55** had at least one switched separator, up to 10, but only **28/56** changed even one near-contact adjacency (SAT gap <0.045); only one run moved a relabeled center more than 0.23. So several separator switches need not alter the physical packing much.

Both arms allow subsequent free-bearing sequential LP using analytic derivatives of each opposite vertex clearance. Nonlinear geometry always goes through exact validation, regardless of LP solver flags. Closest joint result was n=11, side **3.877083640398065** vs exact S13 **3.877083590022817**, a regression of 5.04e-8 consistent with 2e-8 pair/wall clearances. The finite-window result does not prove global optimality.

## Reproduce

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch.temp8.dotty_1.ultra_benchmark
python -Wignore -m "$D.dual_chain" submissions/submission_13.csv chain_recenter
python -Wignore -m "$D.dual_joint" submissions/submission_13.csv chain_joint
```

Sources: `dual_chain.py`, `dual_joint.py`. Exact per-attempt parser receipts, planted control CSVs and empty offers from both variants are in `chain_recenter` and `chain_joint` respectively. The known n=4 answer was not fed to either solver. No Kaggle result or upload.
