# Follow-up: physically legal support-face changes at n147

The Taylor certificates in the main report apply only while the original signed normal constraints stay active and motions stay small. In this follow-up, explicitly reach a common vertex of the old and neighboring support faces, then allow the new face to carry the separating inequality. Translational segments with fixed bearings are feasible under the shared linear constraints. Subsequent local bearing refits are independently verified endpoints, not continuously certified angle paths.

Test the actual incumbent and the highest-ranked reverse-deletion source (remove index 33 from the pinned n148 parent). For both, allow at most 0.08 additional box side during the hinge and compare 12 positive-dual gates with matching low-stress gates of similar required relative motion. Refit the two best legal gates per arm and allow a second hinge on one.

- Incumbent: nine legal gates in each arm, best **12.651044464869644** in both.
- Reverse deletion: six legal gates in each arm, best **12.656855158609257** in both.
- Neither beats S13 **12.65104355317265**. Endpoints pass exact, Python float, pandas default-and-save and round-trip-and-save. This tests the finite selected transitions, not every path or every changed topology.

From `Co_Kaggle/g9`:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.plateau_drop.release submissions/submission_13.csv plateau_release_run
```
