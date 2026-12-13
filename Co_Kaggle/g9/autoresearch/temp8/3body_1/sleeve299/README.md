# A fully reopened L-shaped sleeve still holds only 33

**Exact 298 at W=17.782, no 299 in this family.** Keep a fixed central
solid and four specified 36-unit upright banks. Removing all 33 remaining
units then allowing **any centers, angles and allocation** in the whole
box gives at most 33 back. The proof holds both for the exact four banks
and when each of their 144 units moves independently by at most .004
per coordinate while staying upright. It does not bound moving or breaking
the solid, or wider changes of the banks. This is not a general 299 bound.

The n298 S13 scalar is 17.778174593052039; n299 is 17.793636991743124.
The legal control here is wider than that n298. No fit, score gain,
production positions, new CSV or parser result.

## Hard control

Write H=.782, d=1/√2, R=11d and C=(W+1)/2=9.391. Tile the solid
|x−C|+|y−C|≤R with 121 units at 45°, centers
(C+(i−j)d,C+(i+j)d), i,j=−5,…,5. In each corner of **[1,W]²**
put a bank T8 of upright unit cells with inward lower-left offsets
i,j≥0 integers, i+j<8. The sum of the two inward coordinates is at
most 9 on a bank, and at least 16+H−R=9.003825… on the solid. For
the other 33 put 17 upright cells on [0,1]×[0,17] and 16 more on
[1,17]×[0,1]. All 44,253 pairs and 1,192 wall inequalities pass
exactly. Tangency is allowed.

A center dilation of 1.00000001 about the outer box center leaves
the units unscaled. Against correspondingly dilated walls the
unit-normal separations gain at least 10⁻⁸ per pair and 5·10⁻⁹ per
wall (each support radius is at least ½). The resulting containing
side 17.78200017782 still beats the n299 scalar, **but only 298
exist in this control**. The upper bound below uses the undilated
W and fixed solid, not a continuity assumption about that dilation.

## Where a free center can go

Let e=0 or .004 be the independent bank displacement limit on each
coordinate. Every point in an ideal bank has a point of the perturbed
bank within e on each coordinate. Every entering unit contains an
open radius-½ disk about its center.

If x,y≥1, use inward coordinates p,q from the nearest corner of
[1,W]², so each is at most 8.391. Distance to the solid is at most
g=|x−C|+|y−C|−R: reduce the two nonnegative axis distances by a
total of g to reach it. This holds even beside a tip where the
closest point need not be the perpendicular projection on a face.
Thus g≥.5, or p+q≤16+H−R−.5<8.504.

Write p=i+u, q=j+v with integral i,j and 0≤u,v<1. For i+j<8 the
point is already in the ideal bank. Otherwise i+j=8 and u+v<.504.
If i,j≥1 its distance to that bank is at most min(u,v)<.252 by
stepping to the preceding cell in either coordinate. If i=0 then
j=8 and the distance is at most v≤.391 since q≤8.391. The transpose
handles j=0. Each bound plus 2e is below ½, a contradiction.

Thus every free center has x<1 or y<1, a consequence of the geometry,
not a containment requirement on the tile itself.

## The critical corner closes both arms together

Assign a center to the west arm if x≤y, and to the south otherwise.
The latter has identical bounds with axes swapped. For the west arm
.5≤x<1. The ideal banks include the western edge x=1 along
y∈[1,9] and [9+H,W]. Hence:

* y<1 gives x<.70, since otherwise the distance to the perturbed
  bank near (1,1) is at most √2(.30+e)<½.
* 9<y<9+H likewise gives x<.70: one edge endpoint is within H/2
  vertically, and (.30+e)²+(H/2+e)²<.25.
* Everywhere else x<.505, since (.495+e)²+e²<.25.

In increasing y order the pitch exceeds .979 by incircle spacing
(.979²+.2²<1). Each exceptional interval contains at most one center.
At most three consecutive gaps can involve them: the corner interval
is first, and the recess has at most two neighbors. All other gaps
exceed .99998 as .99998²+.005²<1. Eighteen centers would require
span >14·.99998+3·.979>W−1. For 17 centers the first y must be
below W−.5−13·.99998−3·.979<1.346.

To add 34 units both arms need 17. Their first centers then differ
by <.846 along each axis. If either is in the corner interval,
one difference is <.5, and .846²+.5²<1 contradicts the incircles.
Otherwise both have short coordinate <.505. Wall containment forces
each folded cosine plus sine below 1.01, hence each unit contains
a concentric axis-aligned square of side at least 1/1.01>.846.
These two interiors overlap. This rules out 34 even when all 33 old
positions can be replaced simultaneously.

## Why this also excludes a single tilted newcomer to 177 uprights

This corollary keeps **the same solid in exactly the same place**.
Suppose 177 exterior upright units and another arbitrary unit fit.
For generic phases α,β∈(H,1) use the 17² markers (i+α,j+β),
0≤i,j≤16. Each upright contains one. Relative to the solid center,
the midpoint-phase marker offsets are (i−8.5,j−8.5); their L1 norms
are integers. Perturbing phases changes a norm by at most 1−H.
As 7+(1−H)<R<8−(1−H), precisely 112 markers are always inside
the solid, those of norm ≤7. All 177 remaining labels must be
occupied by the uprights, for every generic phase.

Each upright keeps its label. With increasing α its x-index cannot
increase, and the sum of indices stays constant since the set of
labels is fixed. Similarly for β. Taking limits throughout the phase
interval, the lower-left of label (i,j) is (i+u,j+v), 0≤u,v≤H.
Within a row the u offsets are nondecreasing by unit spacing on
the horizontal marker line, and analogously for v within a column.

Among the 177 labels there are 33 with i=0 or j=0. The remaining
144 split into the four T8 label triangles: reflect about the center
of [1,W]² as needed and subtract 1, obtaining inward indices p,q
with p+q<8 and inward offsets still in [0,H] with the same ordering.
On a leading cell p+q=7, the most inward corner has coordinate sum
9+u+v. If either coordinate reaches 8.391, the rectangle reaches
the center axis, with the other coordinate at least 1. That point
would be strictly in the solid since 8.391+1>16+H−R. Otherwise
9+u+v≤16+H−R, giving both offsets ≤7+H−R<.004. Every other
cell has a leading cell inward of it on the row and on the column,
so both bounds propagate. Thus the displaced-bank proof applies.
There is no claim for fewer than 177 exterior uprights **unless**
the specified 144 upright registrations are independently retained.

## Replay

Run `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same geometric checks run independently.
The script uses integer signs in a common √2 basis, counts the labels,
and checks the numerical inequalities at e=0 and e=.004 separately.
The continuous proof is given here, not inferred from grid sampling.
