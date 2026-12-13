# n201 → n197: paying for both wall paths of a tooth

**No four-deletion transfer in the tested register, even with arbitrary
bearings on every retained square.** The proof bounds how many donor
roles can be retained; it does not cap all n197 packings. We did not
find or verify a new legal n197 below the goal. The only geometry read
is the owned n201. No n197 target poses were read.

Normalize the donor by the midpoint of its occupied bounding box.
Test in a centered square of the stated side or smaller. A retained
role means a distinct real unit square whose center remains within
the stated tolerance **per coordinate** of its old center. Center
motions are independent. There is no prescribed tilt, grain, order
of contact or separating face. A departure can be an omission or
a relocation outside the pose box; it does not assert a tile was
discarded from the final packing.

| Outward side | Bank center guard | Ridge guard | Half-side of certified tooth | Minimum weighted cost | Minimum departures |
|---|---:|---:|---:|---:|---:|
| 14.535540 | .100 | .120 | .449 | 10 | 5 |
| 14.530534 | .100 | .140 | .458 | 10 | 5 |
| 14.530534 | .090 | .100 | .493 | 11 | 6 |

The second side includes 14.53053390593275. A 197 at that side
needs at least one unit outside any such 201-to-197 matching; in
the third chart it needs two. This is a necessary cost, not evidence
that the extra units fit. It is not a fixed-placement crop.

## What one removal buys

The 183 originally upright seats consist of #0 (ignored) and two
transposed triangular banks of 91. Put D = 14.707106. In the first
bank, center (i,j), 1≤i≤j≤13, has nominal coordinates

    (−D/2+i−.5, D/2−14+j+.5).

The replay recovers the labels and verifies each coordinate to
within one microunit. Tooth k is (k,k). It has a horizontal path
of k squares from the left wall and a vertical path of 14−k squares
from the top. A missing cell (i,j) breaks at most two teeth in
that bank: j via its row and i via its column. If i=j it breaks
only one. All the same facts hold for the transpose.

The ridge is the 18 originally diagonal units. Each absent ridge
role is charged 2. At most one ridge role is designated per opposing
pair of teeth; each side found incompatible with that retained
role is charged 1. Thus every such incompatibility requires an
actual broken tooth, and each bank departure can explain at most
two charges. A weighted minimum c implies at least ceil(c/2)
departures. A stronger by-product: if changes are confined to
removing tooth tips, not interior cells or ridge roles, at least
c tips must go. The five undesignated ridge roles still pay their
actual neighbor-separation costs.

## Why an intact tooth blocks a rectangle even with free rotation

Write W for the outward side, R for the bank guard plus .000001,
s=(D−W)/2, η=R−s. A horizontal or vertical section of **any**
unit square within .207 of the center has length at least one.
Indeed, for a folded tilt with c=cos θ, b=|sin θ|, the central
chord is 1/c; the taper reaches one at offset
(c+b)/2−cb≥(√2−1)/2>.207. The axial case is immediate.
Each such chord contains the center's axis coordinate strictly
inside its interval. The ordering is preserved because the nominal
centers have unit pitch and 2R<1.

For tooth k with both paths intact, read its row through the tooth
center. Every other row member is within 2R<.207 and pays length
at least one. The same holds for the column. Therefore for

    X = −W/2+k−.5,    Y = W/2−14+k+.5,

the tooth center obeys

    (sec θ−1)/2 ≤ x−X ≤ η,
    (sec θ−1)/2 ≤ Y−y ≤ η.

This already implies c>.97 and b<.25. For nonnegative folded tilt,
read the row at nominal tooth y plus .105. The displacement d from
the actual center lies in [.105+s,.105+R]; every row member still
pays at least one. For the tooth this line lies on the central
plateau ((c−b)/2>.36). Its left end x−.5 sec θ−d tan θ must lie
at or right of X−.5. For negative tilt, use the column at nominal
tooth x minus .105, testing the upper end instead. Hence

    |tan θ| ≤ η/(.105+s).

A rotated unit contains a centered upright square of half-side
.5/(c+b). The offset to (X,Y) is at most η in either coordinate.
Thus the tooth contains an axis-aligned square **at (X,Y)** of
half-side at least .5/(1+η/(.105+s))−η. The table rounds down.
All inequalities are checked with rational arithmetic; for a smaller
box one can embed it centrally in W before applying this argument.

## Simultaneous test, not independent gaps

For each k designate the unique ridge role with original center
within .35 of (k−7,k−7) per coordinate; the replay checks that
these are thirteen distinct roles. Test its center against both
certified tooth squares. Also keep every consecutive ridge-pair
separation unless one of the two roles departs. Ignoring more
distant conflicts only weakens the test.

The dynamic program covers the entire allowed center box of each
ridge role by 14×14 cells and all bearings by 64 intervals modulo
π/2. For every cell and budget it propagates the possible angle
bits. A transition admits either role's separating normal, subject
also to the inscribed-disk test. Deleting a role adds 2 and
removes its adjacency constraint. A retained role incurs the
number of *unavoidable* conflicts with its two assigned tooth
squares. The program can accept different subcell points against
different neighbors, so reaching a state is not a physical witness.
The reported terminal minimum is a lower bound. Receipt DP columns
are [ridge index, local minimum, prefix ending present, prefix
ending omitted, prefix minimum]. In particular the first chart
already accumulates 10 charges by the sixteenth role, though
independent local minima sum to only two charges.

Projection arithmetic uses signed 64-bit intermediates and integer
microunits. Normals and reference coordinates are verified within
one microunit using the pinned directed interval helper. Consecutive
reference center offsets are checked within one microunit of
(.707107,.707107). For a folded relative angle d the required
projection between unit squares is .5+.5(cos d+sin d); the
threshold uses d reduced by both bin radii. Against a tooth
square of half-side m≤.5, the weaker of the two axis-family
thresholds is .5+m(cos d+sin d); reduce the trigonometric sum by
the bin radius (its Lipschitz constant is one) and floor at one.
For absolute projections a,b at a bin's center, any rotation by
at most r<.012272 increases their maximum by at most r min(a,b).
All tested offsets are below two per coordinate. Normal, coordinate
and integer truncation errors together are below 16 microunits;
subtract 48 from each required support. The disk test reduces
the required diameter by five microunits. No feasibility status
or fitted score is used as proof.

## Paid controls and a directional warning

Delete **#42, #48, #134, #145**: both banks' interior (4,6) and
(9,11) cells, deliberately opening eight opposite supports at
k=4,6,9,11. Even granting all eight for free, the remaining ridge
costs are 5,4,7 in table order. These require respectively at
least 3,2,4 further departures beyond the chosen four. In other
words, removing the most visibly centered obstructions still leaves
a collective mismatch.

The 201 donor and its matched 197 deletion control, after multiplying
centers only by 1.0000002, both fit at side 14.707109522608. In
a 14.707120 chamber the test verifies the actual paid tooth seats
contain the calibration proxies (half-side .499980); additional
cost is zero in both controls. These are deliberately **wider**
controls. All 20,100 and 19,306 real pairs, every wall, and all four
pinned v20 decimal, Python repr, pandas default and pandas round-trip
paths pass. No submission was made.

From the repository's `Co_Kaggle/g9` directory:

    python -B -m autoresearch.temp8.dotty_1.astra63_splitbound197.replay /tmp/check197.json
    cmp /tmp/check197.json autoresearch/temp8/dotty_1/astra63_splitbound197/receipt.json

GCC/libstdc++17, Python with pandas; pinned local files in receipt.
One worker, seed zero, no stochastic steps. Reference CPU 1.79 s
including build and children; largest process RSS 62,776 KiB.

