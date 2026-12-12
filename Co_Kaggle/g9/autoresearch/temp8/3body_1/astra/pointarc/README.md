# Infer square-angle feasibility while only point centers exist

A radius-½ disk is inscribed in every unit square. For relative distance r from tile i to center j, and acute angle δ∈[0,π/4] from the center–center direction to a nearest axis of tile i, the squared distance from j to square i is max(r cos δ−½,0)²+max(r sin δ−½,0)². This must be ≥¼ (touching allowed). No orientation exists if r<1. The angular half-window around the neighbor direction modulo π/2 is:

* 1≤r≤√5/2: δmax=acos(1/r), nearest point on a side.
* √5/2≤r≤(√2+1)/2: cos δ+sin δ≤r+1/(4r), nearest point a corner.
* At greater separations the *disk* gives no orientation restriction.
* Nearest wall clearance d also requires (cos δ+sin δ)/2≤d, with δ now the folded orientation relative to the walls.

The point optimizer uses ordinary disk/wall overlap plus the excess angular gaps between constraints at each center, without a square orientation variable. Pairwise-compatible circular intervals need not all share a point; exact arc intersection is checked separately on stored centers, and even a genuine common interval per center only excludes square-vs-disk collisions. It does *not* guarantee square-vs-square separation.

**Controls.** Three centers with neighbor directions (1,0) and (−3/5,4/5), each distance 101/100, are disk-feasible, but the center cannot be a unit square: folded direction difference has cosine 4/5<9799/10201=cos(2δmax). A nearby independently chosen three-square mixed-bearing layout does pass all parsers; min true pair projection clearance .00303. Analytic angular formula checked against point-to-square distance sampling (spacing π/8000) on 81 radii. Analytic center gradient directional error <2e−6.

**Paired experiment.** Both arms start with exactly the same 12 sets of points and NO bearings. Same four 85-iteration point-solver caps and identical downstream decoder/160-iteration refit+LP. The intervention activates center arc contradictions; disk-only minimizes its original disk/wall errors. This is equal per-run optimization allowances, not equal realized evaluations (see receipt). All angle menus contain a fixed 16-angle grid plus events/quartiles of truly surviving unary intervals. Optimize pairwise compatibility on this finite menu by arc-consistency and depth-first branching with finite search cap (160 nodes per slack tier). First try true guarded constraints, then permit explicit uniform pre-refit overlap slack only to choose a seed for actual physical unit-square correction. No pre-refit point pattern in these experiments is an accepted layout. Original CSV unit bounds, not unary statistics or precursor slack, are used for final results.

| count | disk-only -> arc objective | exact 25%-recovery gate hits | pre-refit empty unary domains |
|---|---|---|---|
| n11 | 3.964846896 -> 3.921503956 | 2/12 -> 2/12 | 80 -> 38 |
| n18 | 4.924351489 -> 5.000001200 | 1/12 -> 0/12 | 117 -> 58 |

At n11 the best intervention recovers 63.86% of the gap from integer grid to S13 3.877083590, vs 28.60% for disk-only; at n18 it misses while disk-only recovers 42.71% of the gap to S13 4.822875656. Improved on 5/12 and 3/12 paired final sides; all 48 original endpoints pass all three v20 parser routes. Improving the angular margin on point precursors is not enough to predict final packing quality. Neither beats S13; no real target is part of these calibration results.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../../../local_replay python replay.py ../../../s13.csv
To generate in a fresh directory, copy experiment.py, point.py and physical.py, then run experiment.py 11 3.96927 and experiment.py 18 4.95572 under one BLAS thread. Search does not read S13 sources. Both the nominal rounded threshold and the exact 25% baseline threshold are in the receipt.
