# Temp 8: continuous-position single-square insertion

For each adjacent size with enough bounding-box slack, hold the S13 donor rigid and check if one more tile improves on the target's incumbent box. Each fixed entrant angle turns every donor tile into a convex obstacle in entrant-center space: the Minkowski sum of the donor and reflected entrant square. GEOS subtracts the obstacle union from the permissible center rectangle, allowing the final container to slide relative to the donor. Thus all translations are tested at each selected angle, not just row slots or sampled candidate centers. The search uses deliberate clearance and double arithmetic, not exact symbolic overlay.

**553 close-enough donors × 8 angles, zero feasible centers.** A separate first pass used 5 angles and constructed the obstacles by SciPy hulls instead of edge merging; it also returned zero. The archived reproducible default uses the faster edge merge and an additional tiny donor clearance. No S13 improvement was found. This result rules out scaling the tested rigid single-insertion family, not a simultaneous rearrangement or every angle.

Three controls: reinsert a tile into a 3×3 interior hole (pinned v20 side 3.000003); insert into a donor translated off the origin (pinned v20 side 2.0000049); correctly reject a full 3×3 at the same target. In 24 randomized obstacle cases, edge-merge area agreed with an independent 16-vertex hull within 2.67e-15.

From g9, with system GEOS C ABI (tested GEOS 3.13.1), NumPy 2.3.5 and SciPy 1.17.0:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.insert_configuration submissions/submission_13.csv /tmp/temp8-insertion
```
