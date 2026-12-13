# n408: two end phases, one fixed-rank bottleneck

Synthetic controls and a scoped screen, not an improvement. No production
poses, fit, lifted files or official evaluation.

Use d=1/√2, W₀=20+d. A southwest Tₖ is the set of upright unit cells
with lower-left corners (i,j), i,j≥0, i+j<k. Reflect in the box center
for northeast. Both controls keep SW T19 and NE T18 (361 units).

| Phase r | Restored rank | Final SW/NE | UV units | Upright caps | Total |
|---|---:|---|---:|---:|---:|
| 0 | 19 NE | 19/19 | 26 | 2 | 408 |
| 1 | 20 SW | 20/18 | 25 | 2 | 408 |

Use U=(x−y)d, V=(x+y−20−r)d. The UV-axis units (diamonds in world
coordinates) have V=½, U=−(25−r)/2,…,+(25−r)/2 at step 1. End caps
are [W₀−1,W₀]×[r,r+1] and its transpose. Both arms include all 47
live units. The shift in end caps is important: the second arm does
not need an unbroken run of 27 diamonds. Nominal longitudinal clearance
between caps and a centered row requires (W−r−1)d ≥ (25−r)/2 + ½+d,
so both end tests alone pass even at W=20.680.

## What fails at W=20.680

Keep either complete pair of final banks at this new width. Their
opposed teeth occur along x−y=−m,−m+2,…,m with m=18−r. On each
such line the available V length is only H=√2(W−20)<1, between
tips V=0 and V=H. The banks fill up to the tips from their respective
outer boundaries. A UV-axis unit cannot straddle a line because its
vertical section there would have length 1. Touching a line with an
edge is safe to assign to the side containing the interior.

Each interior gap has U width √2. Its lower boundary in V is minus
the distance to the closer tip, and its upper is H plus that distance,
or tighter by the walls. Over any interval of U length 1 in the gap,
one endpoint is at most b=(√2−1)/2 from a tip. The center therefore
has V in [½−b,H−½+b]. Two centers differ by at most √2−1 in U and
H−1+2b<1 in V, hence at most one unit per gap.

At either outer end, the triangle |x−y|≥m on that side has area
(W−m)²/2. For r=0 this is 3.5912, so at most 3 units even ignoring
the banks. For r=1 it is 6.7712. At x−y≥17 the SW base row occupies
area ∫₀¹(20−17−y)dy=2.5. The NE cell [W−1,W]×[W−18,W−17] contributes
another 0.5. They are disjoint, leaving at most 3.7712. Transposition
gives the other end. Thus even **without subtracting either upright
cap**, the two UV-unit caps are 18+6=24<26 and 17+6=23<25.
This does not cover mixed partial ranks, additional bearings, or n408
in general.

## Replay

Python 3 standard library with assertions. Coordinates and supports are
doubled pairs a+b/√2 with exact integer sign comparisons. Both endpoints
check every wall and 83,028 pairs on x, y, x+y, x−y (including every
edge normal). The area tests use exact fractions.

    sha256sum -c SHA256SUMS
    python check.py | cmp - receipt.json
    python check.py ../../../s13_scalar_spans_only.csv | cmp - receipt.json

The optional final replay checks the pinned scalar table. A hypothetical
20.680001 after guard would save about .004342 across 407,408,448,449,
492,537 without duplicates. Neither control achieves this; both tie the
20.707106781186596 scalar to roundoff.
