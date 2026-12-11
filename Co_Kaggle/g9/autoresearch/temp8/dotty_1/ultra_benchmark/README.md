# Held-out n=11 layout recovery

**Decision: do not scale.** Starting from S5 and never reading S13 poses, the best certified side was 3.8867460797717091 (worst of three decimal parser paths), vs S5 3.8868286722981863, the preregistered 90% recovery threshold 3.878058098250354, and the published S13 side 3.8770835900228167. This recovers 0.848% of the S5-to-S13 side improvement, not 90%. It is not a new portfolio offer or a Kaggle result.

Input: only the 11 n=11 rows and header from repository `Co_Kaggle/g9/submissions/submission_5.csv`, filtered into `input_s5_n11.csv`, SHA-256 `5537e70329a72cbcbb363f257e4fb1063cd8aad82f8c167955fbc05bc300d204`. The original exact v20 side is 3.88682867229818626048756735251361055517336558791899. Neither constructors nor optimizers open an S13 file. The scalar S5/S13 recovery threshold previously published by 3body_1 is copied only into output metadata.

1. `disjunctive.py`: each pair can choose among feasible signed separating faces jointly through a mixed-integer program (not fixed-nearest-face LP). Search changes the central cluster angle, or one historical tile's individual angle, and allows all centers to move within windows of ±0.37 and ±0.66. From 150 finite-angle tests, 141 returned a fit after face-specific LP cleanup, of which 76 had an optimal HiGHS status before cleanup and 65 had an incumbent at timeout. Missing solutions and timeouts are not infeasibility proofs. Best tested finite-angle result: 3.8880037946301812. The two-tile positive control returns 2.0000000200000001 across the three parser paths.
2. `free_normals.py`: relax each pair's separating line angle as an independent continuous variable, enforce all 16 opposite-vertex projection inequalities, optimize the tile centers, every tile bearing and the container side with analytic Jacobians. Distant pairs may be omitted only if the proven center trust region keeps them more than sqrt(2) apart. Start from the original S5 packing plus 36 previously screened starts. All 37 passed direct, pandas round-trip, and pandas default parse-and-resave v20. Best (`solo-2--5-0.37`): decimal 3.88674607977170890537826210460947920717328648312836, round-trip 3.88674607977170898537826210460949420717328648312148, pandas default 3.88674607977170908537826210460949420717328648312148. Each parser reports the n=11 metric contribution 0.17189803654431968.
3. `masks.py`: enumerate **all 63 D4-equivalence classes** of 4×4 occupancy grids with 11 sites and no complete row/column. For each of four relative rotations, assign S5 squares by minimum total squared center displacement, keep their S5 bearings, and shift centers 87% toward the chosen template. A two-stage free-normal solve from these 252 topologically varied starting configurations certified 200 through all three routes; best 3.8867460797720175, the same basin as before. The unrestricted packing problem is not an occupancy-grid problem and not exhausted by this test.

The best side is 0.008687981521355 above the gate. The 0.00002490258 score improvement is **relative to S5 only**, not S13. Treat differences below about 1e-8 between the two best solvers as numerical, not a discovery. Do not retry these angle families or vacancy starts at larger n; a different generator must clear a held-out control first.

Reproduce from the g9 workspace (SciPy, NumPy, pandas, mpmath; bundled checksum-verified v20 notebook):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd autoresearch/temp8/dotty_1/ultra_benchmark
export PYTHONPATH=../../../..
python -Wignore disjunctive.py
python -Wignore free_normals.py
python -Wignore masks.py
```

Reproduction generates the per-start receipts `receipt.json`, `normal_receipt.json`, and `masks_receipt.json`. The two best validation witnesses are bundled as exact decimal CSVs. They are benchmark fixtures, not submission replacements. No external solution coordinates or Kaggle upload.
