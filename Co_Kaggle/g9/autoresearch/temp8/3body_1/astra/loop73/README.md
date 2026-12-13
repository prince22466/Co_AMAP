# n=73: closed curved faults lose too much packing capacity

**No score offer.** At target side 8.98, 73 unit squares require 90.53% area coverage. S13 already places 71 in 8.94407155757 and uses the grid side 9 at 73. The best layout from three curved-shell profiles held only 45. Even if every center can slide anywhere on its designated curve, a guarded geometric calculation gives caps of **68, 68 and 70** on the respective profiles. Stop this fixed-curve/tangent family. This does **not** exclude arbitrary curved faults, flexible normal displacement, or n=73 sub-9.

## Construction and calibration

Four nested closed rounded-square centerlines plus an optional center tile. On a nominal side, a sinusoidal normal displacement b·sin²(πu) bows the segment; circular corner arcs join adjacent bowed segments with continuous tangents. Rotation, radial scale, bow sign/amplitude, corner radius, center offset and site phase differ between shells. A tile follows the local tangent, so normals rotate around corners instead of dividing the box at one straight seam or prescribing axis-aligned rows. Positions are original. No donor coords or external packings are used. The piecewise side parameter approximates arclength; it is not exact arclength on bowed pieces.

Preflight: in a side less than 9 a generic translate of the integer lattice has 8×8 points in the box; each axis-aligned unit tile contains one, so ≥9 of 73 must tilt. A translate giving 8 points per dimension exists since L<9; choose it off all tile boundaries. A separate slice-budget test on the 73 most favorable candidate bearings **ignoring conflicts** gave 62.9505 / 61.8814 / 62.5372 versus cap 71.84. This means angles alone do not reject the pools; no such 73-pose witness is claimed. Phases do not enforce a fixed full row or column; independent intra-shell spacing proves the limiting factor below.

**Analytic positive + negative controls.** Eight squares have centers at radius R on a circle, bearings tangent at equally spaced angles, plus an axis tile in the middle. At turn δ=π/4, the largest adjacent separating-axis center projection is R·sinδ and the required support is (1+cosδ+sinδ)/2. Thus adjacent squares touch at R*=(1+cot(π/8))/2≈1.707106781. Setting R=R*−0.003 produces a genuine overlap rejected on all three pinned v20 routes; R=R*+0.003 produces a legal nine-square mixed-bearing layout on all three. This calibration is not a competitive n=9 packing.

## Results

| Profile | Separate shell cap on sampled positions | Best legal count after inter-shell collisions | Tiles tilted ≥3° | Guarded cap with **continuous** positions on those curves |
|---|---:|---:|---:|---:|
| tight | 65 | 43 | 16 | 68 |
| curvy | 63 | 45 | 32 | 68 |
| stagger | 68 | 45 | 18 | 70 |

The finite cover groups mutually overlapping candidate poses; independently verifying these cliques already rules out 73 on each finite pool. A joint mixed-integer selection, subject to all within- and cross-shell collision edges and ≥9 non-axis tiles, reported optima 43 / 45 / 45 under the small clearances used. All three archived witnesses passed decimal, round-trip and default v20. They lose at their own counts too: S13 grid fallback is 7 for both 43 and 45, versus ~8.97 for these poses. Do not equate finite-pool optima with arbitrary geometric optima.

## What survives continuous sliding

Keep the four analytic centerlines and each local tangent fixed but permit every tile to choose its own continuous coordinate. Independently bound occupancy on each ring, ignore inter-ring interference and add one possible center tile: an upper bound for the joint model. This separate test is essential because coarser phase sampling can substantially understate capacity.

For a parameter bin of half-width dt and a bowed side of length q=R−r, center excursion is bounded by ρ=dt·sqrt(1+(bπ/q)²). Bearing excursion is η=dt·max(1/r,2|b|π²/q²), from the circular arc curvature and the derivative of atan of the bowed-side slope. These bounds extend across smooth joins. A midpoint wall clearance less than −ρ−η/2 excludes the entire bin (coordinate and square support Lipschitz bounds). For two retained bins on the same ring, the true maximum signed separating-axis margin is ≤ midpoint margin + 2ρ +(norm(center separation at midpoints)+1)η. The first term allows center motion; rotating separating axes and the relative-angle support account for the remainder. A strictly negative upper value implies every choice in those bins collides.

Order retained bins clockwise. Let e[i] be the first subsequent bin not shown to conflict with bin i; the next selected tile after i must be at e[i] or later. Knowing only that a tile lies at or after k, iterate the conservative lower map min_{j≥k} e[j] on duplicated circular indices. If after K such transitions no starting bin can return within one full turn, K tiles cannot fit. A separate partition into mutually conflicting continuous bins gives a second bound. The four rings' final caps plus center were 28+21+12+6+1=68, 28+20+13+6+1=68, 28+21+14+6+1=70. This is a geometric enclosure calculation using ordinary double precision plus explicit 2e−8 conservative guards, **not** rational or directed-rounding interval arithmetic. Finite, accepted v20 witnesses are verified separately.

## Replay

Set PYTHONPATH to the project’s pinned evaluator parent and existing seam, analytic, interlace, lattice and growth utility directories; set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. From this directory:

    python check.py continuous
    python loop.py gate

Optional finite-pool solve: python loop.py stagger. Angular sweep/event resolution is not required for the frozen finite witness replay. No Kaggle or remote writes.

Independent replay matched all frozen parser checks, cyclic bounds and the mixed-ring calibration.
