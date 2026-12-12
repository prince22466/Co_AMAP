# Exact vertex constraints with free angles

A hard-constraint comparator for the earlier soft-overlap and tangent-LP
experiments. Choose the most separating signed face per pair at the start of
each stage. Require all four vertices of the other tile to respect that face
while both centers and (in the experimental arm) angles move. Minimize the
bounding side directly with SLSQP, then choose faces again for one more stage.
Neither per-stage feasibility nor solver success replaces pinned v20 scoring.
This is not a global search across face assignments.

| Historical size | Starts per arm | Best fixed-angle v20 | Best free-angle v20 | Recovery gate |
| --- | ---: | ---: | ---: | ---: |
| 11 | 16 | 3.8867495657 | 3.8867461054 | 3.8780580983 |
| 28 | 5 | 5.8284272608 | 5.8284272608 | 5.8248429128 |

All 42 fits were accepted by all three parser routes; neither size passed its
gate. Free-angle constraints barely help at n=11 and do not help at n=28.
Retire this face-selection strategy rather than extending it to n=106. The 2×2
control compresses to 2.0000000300 under v20. A two-square overlap fails both
the face constraints and v20. The solver receives only S5 poses; held-out S13
data supplies scalar thresholds for reporting, never poses. No offers.

With the same module paths as the earlier calibration experiments:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python calibration/nonlinear.py s5.csv calibration/gate_receipt.json calibration/nonlinear_run
