# n92: analytical 49-tile diamond, separately counted corner chambers

**No score offer or n91.** This is an analytic count-first candidate with a full de novo n89 control, not a rescaling of the shear/crop/plaid methods. No outside packings or remote writes.

A roughly 7√2-wide diamond of 49 unit squares at 45° leaves four disjoint right triangular corner chambers. Each contains ten upright unit squares analytically when its diagonal leg is just above five; gluing gives a legal n89 at side 9.949762157803454. Shift the entire diamond horizontally to increase both left corner chambers while preserving the ten right staples, or use centered control. At each left corner, try replacing its ten-square pack plus zero, one or two old diamond cells on the facet by a joint mixed-bearing chamber. Every removed square is paid out of the core before counting; duplicating a gain of one in both left chambers would produce real n91. No nonlinear fitting is entered unless the finite chamber has actual compatible additional material.

The chamber test clips the whole protruding polygon against the triangle edge. Its extreme tangent points must fit within one connected removed-cell recess, even if the original square corners would otherwise miss a gap. Build actual contact/angle candidates from continuously intersected neighbor support equations, small angle grids, facet and floor contacts. Count only collision-free choices via exact SAT, neutral exchanges, and local replacements across up to three occupied sites. This search is finite and heuristic; no failure is a global upper bound. Only actually glued unit-square witnesses are counted, through four parser routes.

The audit separately budgets necessary upright/tilted corner inventories using continuous strike lines of gaps <1. An upright square must intersect at least one line with unit chord; a square with bounding width w contributes at least 2/(1+w) chord length in total, so a necessary tilted count follows from the total domain line length. Continuous axis-only capacity from the floored lengths of the individual connected line segments adds an independent check. This inventory is not a geometric placement or a finite bank closure.

## Results

All 16 geometric cases at each width (centered and laterally shifted, eight recess definitions) returned exactly the analytical 89 count. Their finite candidate sets ranged from 4,678 to 6,458 poses. In particular the heuristic could refill the paid zero/one/two removals but never delivered a net additional square. All 32 glued results and the separate analytical positive control passed all four parsers.

The continuous inventory excludes a target filled only by upright squares in all 32 cases: upright count caps range from 10 to 11 per chamber, below the corresponding target 11 to 13. A no-recess chamber needs at least 3 rotated entrants for an 11-square fit in the widest strict left chamber and at least 5 in the widest stretch chamber. The recess variants require 2 to 7 rotations at strict width and 4 to 7 at stretch. This does not exclude arbitrary mixed-angle placements or deforming the 49-tile diamond.

## Replay

From the G9 project root with the pinned v20 scorer:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n92-corners
    python -m autoresearch.temp8.dotty_1.ultra_92_corners.corners "$R"
    python -m autoresearch.temp8.dotty_1.ultra_92_corners.audit "$R"

The targeted `--only-stretch` mode preserves a prior strict checkpoint. Dependencies are NumPy/SciPy/pandas, shared square SAT/scoring utilities and pinned v20. Use the actual observed count from `run/report.json` and the four-route/continuous strike audit in `run/audit.json`.
