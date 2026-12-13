# Five paid roles, four places: exact 626 control

No 627 solution. A generated 627-slot allocation at
W = 13.5 + 17/√2 = 25.52081528017… has one overlapping pair.
Deleting one gives a legal 626. Releasing both colliding tips,
their two inner shoulders and the first tilted square, then returning
four upright squares, gives **another** legal 626. A fifth square
of *any* orientation cannot fit with four others wholly inside the
specified pocket. No claim concerns changing any of the other 622
roles, a different region, or changing the width. The supplied n626
scalar 25.511839134057375 is already smaller. No parser, fit, score
gain, transfer or source coordinates.

## Construction and chamber

Let d=1/√2. In [0,W]² put a solid 17×17 array with axes (d,d),(d,−d)
and midpoint (W/2+.5,W/2); offsets i−8 and j−8 along the axes, for
i,j from 0 to 16. In each corner put uprights with inward integer
lower-left indices (a,b), both nonnegative, a+b<m. Use m=13 at SW,NW
and m=12 at SE,NE. In the 289+2×91+2×78 inventory only the two
western (0,12) tips overlap. Enumerating all 196,251 pairs confirms
this directly.

For the alternate control remove those tips, the west (1,11)
shoulders and tilted tile (0,0). Use y measured from midheight, t=|y|,
and let H=W/2−12∈(.760,.761), X=2−H∈(1.239,1.240). The declared
region for all returns is the union

    0 ≤ t ≤ H,    0 ≤ x ≤ X+d+|t−d|;
    H ≤ t ≤ H+1,  1 ≤ x ≤ X+t.

Indeed the original west face starts at x=X+t. The removed tilted
square has center (X+d,0) and L1 radius d, exposing its rear edge
x=X+2d−t until t=d. The left stair starts at x=0 on the central
band, x=1 at the wings. At t=H+1 the right limit is 3, just touching
the next staircase step. Only placements fully in the stated region
are counted. The points (.5,0), (1.5,0), (1.5,±(H+.5)) center four
uprights: the first two have width clearance X+2d−.5>2, the outer
two start where X+H=2. These four jointly clear every fixed tile.
The latter two restore the old shoulders. Both 626 constructions
pass 195,625 pair and 2,504 wall checks each.

## Why mixed angles cannot give five in this region

Every unit square contains its closed radius-½ incircle. The centers
must be at least one apart. Reflect vertically when considering
one center at height t≥0. Necessarily x≥.5 and t≤H+.5.

* For t≥.4 the disk point at offset (−.34,.365) lies strictly inside
  the wing's height band, so x≥1.34. For d/2≤t≤3d/2 the disk at y=d
  has half-chord at least d/2, so x≤X+d/2<1.594. At t≥3d/2 the disk
  point at offset (d/2,−d/2) lies at height at least d, giving
  x≤X+t−d≤2.5−d<1.80. Thus the upper centers (y≥.4) lie in a
  .46×.861 rectangle of diameter <1. One at most; similarly below.
* Suppose three middle centers, |y|<.4, are ordered left to right.
  The first horizontal gap is ≥.6. For the last t=|y₃|, the next
  gap is ≥sqrt(1−(.4+t)²) ≥ .90−.75t by concavity and checking
  both endpoints of [0,.4]. Thus x₃≥2−.75t≥1.7. For t≥d/2
  this contradicts x₃≤X+d/2. For t≤d/2 the disk point at
  (d/2,d/2) relative to this reflected center lies in the lower
  part of the central band, yielding x₃≤X+d−t<2−.75t.

This gives 1+2+1=4. Equality is attained above. Tangencies are allowed.

    sha256sum -c checksums.txt
    python3 -B check.py | cmp - receipt.json

The standard-library replay uses (a+b/√2)/4 for projections, testing
signs by integer arithmetic. Half-supports on x,y are ½ or d; on
the unnormalized diagonals they are 1 or d. The same script checks
the disk estimates by outward rational enclosures and the endpoint
comparisons for the concavity inequality. No coordinate file is read.
