# Temp 8: pose-free centroidal starts for the n=138 gate

Start from Latin-hypercube points, not a grid or existing poses. Compare raw points with approximate centroidal tessellations under Euclidean or high-order (p=12) distances. The latter avoids degenerate exact Chebyshev ties. Fit full-size squares from those centers, using either zero initial angles or the phase of a local fourfold neighbor order parameter, tapered near the walls. All paths use the same four shrinking boxes down to 11.990.

| Start | Best estimated repair side |
| --- | ---: |
| Raw + local bearing | 13.76750437 |
| Euclidean cells + local bearing | 13.42011464 |
| Euclidean cells + zero initial bearing | 12.00063716 |
| p=12 cells + local bearing | 13.14147208 |
| p=12 cells + zero initial bearing | 13.28080871 |

25 fits on five seeds. The local-bearing rule lowered the final squared residual in only 1 of 10 matched comparisons. The best repair was above the grid. An analytically constructed five-square pinwheel, with no imported poses, passed pinned v20 at 2.7071077812; the independent centroid sanity check passed. **No candidate or local score change.** Do not widen these centroidal or bearing-estimation sweeps.

From g9:
    
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.centroidal_seed submissions/submission_13.csv /tmp/centroid138
