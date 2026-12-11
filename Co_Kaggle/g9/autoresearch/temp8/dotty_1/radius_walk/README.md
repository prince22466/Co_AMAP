# Variable common-size walks on the n29 alternate topology

**No score offer.** Keep the container fixed and score the maximum common tile side each set of centers and bearings admits. For each pair, the largest tile side that keeps that pair disjoint is the greatest absolute separating-axis projection divided by the unit SAT support. Divide each wall distance by the square's support toward that wall. The minimum over all pairs/walls is the permitted common size. The common-size viewpoint was motivated by [Gensane and Ryckelynck (2005)](https://doi.org/10.1007/s00454-004-1129-z); no paper coordinates or implementation were used.

Choose the same-size nearest-neighbor cohort around a limiting tile for matched proposals. The control jitters the tiles independently. The collective arm moves the cohort rigidly (common translation and rotation). Accept by a common annealing schedule on admissible size, not on overlap quadrature. Each arm gets 12 matched starts × 1,100 proposals. The exact branch polisher uses full vertices and the same pose constraints for both arms. Both arms recovered a perturbed analytic n5 control to side 2.707106823613 after polish.

The one starting geometry was the first-party alternate n29 finalist from PR #290. The collective arm accepted 7,181 proposals versus 2,076 independently; neither arm increased the admissible size beyond the original 0.999491423064 at the S13 reference box. To avoid treating the unchanged seed as the only evidence, separately polished the best state per trial with movement >0.04 when available (9 collective and 5 independent). All retained tested outputs pass all four routes. Best collective and independent polished widths are both **5.93434194532824**, the same basin as before and still above S13 **5.93383346267693**. No transfer or promotion.

From `Co_Kaggle/g9`:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.radius_walk.walk autoresearch/temp8/dotty_1/contact_branches/donors/contract_best_1.csv radius_run
```
