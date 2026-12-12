# A clipped eight-tile chamber for n29: controlled fit failed

**Neither arm made a complete packing.** Each exact aperture held seven units
and a smaller square; no full-size result survived. No submission, target
layout, portfolio change, other count, or extra fit. This is a fixed-budget
negative, not a proof of impossibility. Board: e0d9eda800de160d30eeca634ad7cb48606f89c1.

| arm | small side | violations after growing in place | best worst violation after fit | v20 on both copies of best |
|---|---:|---:|---:|---|
| A: mixed diamond | .8999900 | .050005 | .02010272 | rejects overlap 0,7 |
| B: 3–4–5 shutter | .7678625 | .185710 | .02139958 | rejects overlap 1,4 |

Violations are the maximum deficit across four axial walls, **unnormalized**
x+y cut and 28 normalized SAT gaps. All three parser routes reject both
examples; the smaller raw span of B is **not** a viable side. S13 n29
5.93383346267… remains the comparison, not a source of geometry.

## Why this chamber would transfer

Set r=.89999, W=5+r, X=3+r, Y=2+r. Intersect [0,X]×[0,Y] with x+y≤W.
Its image under (x,y)↦(W−y,W−x) is on the other side of the cut.
Both clear [0,3]×[Y,W] and [X,W]×[0,2]. Eight units per chamber and
3×3 plus 2×2 upright outer blocks give 29. Center-dilate all centers about
the box center by 1.0000003, not the squares. A legal assembly remains
within W·1.0000003<5.900; a unit-pair supporting direction would gain
at least 3e−7. Required offer gates: independent nominal margin ≥−2e−12;
all 406 final pair margins >1e−8; every parsed v20 side ≤5.900.

## Two exact controls, not eight units

A: use four upright units with lower-lefts in {0,1+r}², plus lower-lefts
(2+r,0),(2+r,1). With d=1/√2, the diamond at (1+r/2,1+1.5r−d)
has radius d in L1. Its distances to the two nearest upper inner corners
are d, to the lower ones 2r−d>d; the right column clears by x.
The top right point of the added column is on the cut. The diamond clears
the cut since its maximum x+y is 2+2r. The square [1,1+r]×[0,r] fits
beneath its bottom tip 1+1.5r−√2>r.

B: center at (X/2,Y/2), relative coordinates x,y. Let c=.8,s=.6,
u=cx+sy, v=−sx+cy, a=1+r/2, b=.5+r/2. Keep upright units centered at
(−a,−b),(−a,b),(a,−b). Let U=.7r−.1 and V=.7r−.2. Four tilted units
have centers ±E=±(U,−V), ±T=±(1−U,1−V) **in u,v**. E and T separate
on v by 1, E and −T on u by 1, and opposite pairs by 2U and 2(1−V).
Half-support sum with an upright is 1.2 on either bearing. SW clears all
on u; SE clears E on v, and −E and ±T on x; NW follows by central
symmetry. The limiting wall is T_y=1.62−.98r≤Y/2−.7 for r≥33/37;
the four centers have |x+y|<.66, with cut support .8. The three
uprights have maximum x+y≤1.5 in the centered frame.

The eighth is a similar tilt of side e=(1.4−.6r)/1.12 with center
x=X/2−.7e, y=1−.5r−.1e. This puts x+y+.8e=2.5 on the centered cut
and u=U+(1+e)/2, clearing all four tilts. It clears the two western
uprights by x and SE by y. All walls and cuts of both controls are also
checked from actual corners. Before any fit, chamber.py validated the 28
and 406 pair controls (including the smaller squares), worst margin
−1.78e−15 in binary64, and recorded what breaks on in-place enlargement.

## Frozen experiment and interpretation

Each arm sorts the seven unit centers lexicographically, labels the entrant
7, then sets the **actual** side to one before any fitting. All eight move
independently in [0,X]×[0,Y] with angles [−π,π]. Index 0 is unchanged;
the next 63 use the same PCG64(290633) uniform perturbations in both arms
in batches of 21 at (.18,π/12),(.45,π/6),(.82,π/4) translation and yaw.
Clamp to the parameter domains. L-BFGS-B minimizes the sum of squared
deficits to +3e−8 with a 600-call ceiling. Select eight by maximum deficit,
sum of squares, then index; SLSQP attempts feasibility with 200 constraint
calls apiece. Both track the best iterate at any call by the same two
deficit metrics. Ties in SAT select the first active direction. All 64+8
trials finished per arm within 90 CPU seconds, one BLAS thread (A ~3.24 s,
B ~2.82 s on this machine); actual calls 30,801+1,600 and 26,552+1,600.
SLSQP hit all sixteen caps. No calls were added.

In A, four original lower projections in order 0,7,3,5 span X. After
growth every horizontal projection has length ≥1. In a contained layout
at least one consecutive signed x-gap must retract by ≥(1−r)/3 by
telescoping. The diagnostic requires **both** x-orders to fail and the
pair itself to have SAT margin ≥−2e−12. Eight of 64 first-stage outcomes
made such a role change; none of eight repair outcomes did. The best
A spreads the shortfall over three overlapping pairs and two violated
walls. For rejected endpoints the algebraic lower check subtracts the
two possible wall overruns. No legal full chamber among 144 outcomes.

## Replay

From this directory: sh check.sh ../../../local_replay
(the argument contains autoresearch/common/metric_v20.py and its pinned
official notebook). This regenerates both controls, independently checks
every retained trial with polygon projections, builds both best rejected
29-unit assemblies **in memory**, checks 406 gaps for each of the three
serializations, and verifies all file digests. No optimizer runs on replay.
pilot.py is the original generator, not part of the verification command.
Numerical environment: NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3.
