# n66 | What the two slabs force without fixing any corner posts

No n66. Work in [0,W]² at the outward relaxation W=8.651855, covering
the gate 8.651854249492387. The 25 panel tiles count once. All outsiders
below can be repositioned continuously; no corner triangles, contacts or
post Q are held by these proofs.

* **Arbitrary translations, ±3° per panel:** the 3×5 and 2×5 panels
  leave room for at most 40 world-axis-aligned units. Thus 41 such posts
  are impossible, regardless of the relative phase or seam.
* **Centered and straight charts:** with 40 upright outsiders no further
  unit at any bearing fits. An n66 in these charts needs at least two of
  its 41 outsiders to be off axis.
* **Linked notch chart:** 39 uprights are the maximum. Even one freely
  placed extra unit of arbitrary bearing is impossible after paying those
  39. An n66 here would require at least three off-axis outsiders.
  The case 38 uprights plus three arbitrary units is not proved closed by
  this analysis.

The last two count conditions are stronger than a marker budget by itself.
They do **not** close all mixed configurations or unrestricted n66.

From the G9 directory:

    python -B autoresearch/temp8/dotty_1/astra63_slabbound66/replay.py /tmp/check66.json
    cmp /tmp/check66.json autoresearch/temp8/dotty_1/astra63_slabbound66/proof.json

Standalone numerical inequalities and full-box cover:
`python -B autoresearch/temp8/dotty_1/astra63_slabbound66/theorem.py`. The full replay
also pins the v20 readers and three sibling axial CSVs. No external
poses, n66 coordinates, fit, MILP or optimizer output used as proof.

## Calibration and individual motion

The intact and straight controls both pay 25+40=65, and linked pays
25+39=64. All verify at 8.651849530369598 through four v20 readers,
independent interval SAT for every pair, and wall checks. For every
panel tile the replay reconstructs the nominal label; the maximum error
per world coordinate or bearing in these padded files is <.000005.

A nominal panel is a solid rectangle tiled by unit squares in its own
frame. **After** selecting each panel's rigid motion, allow each tile
independent translation ±.0005 along each local axis and rotation
±.0005 rad. Its nominal concentric square of half-width .499 is still
inside, since (.499+.0005)×1.0005 < .5. Every point of the nominal
rectangle is therefore within .001√2 of protected material.

This justifies treating the panel inset by .005 on each face as blocked.
If another unit met a point p at nominal panel depth ≥.0035, the disk
of radius .002 centered .004 of the way from p to the other unit's
center would be inside that unit by convexity. Its center is at most
.004×.708 from p, hence still in the nominal rectangle, within .001√2
of protected material: a collision. In particular two .005 insets cannot
overlap, since any point in their overlap lies within .001√2 of an
actual tile of the second, still at depth >.0035 in the first. Insets
remain inside the box: a nominal point at depth .005 has a ball of
that radius in the rectangle, each point within .001√2 of actual
material. Thus padding gaps do not silently become solid assumptions.

## 1. Shared-phase charge, including the clipped end ranks

Take the 8×8 world marker grid (i+p,j+q), i,j=0,…,7, with p,q∈(.66,1)
chosen generically. Every upright unit contains a grid point in its
interior; all other points of the infinite grid lie outside the box.
A generic phase avoids the finitely many boundary coincidences.

Write P=x+y, Q=x−y (unscaled). Grid points live on integer P ranks
translated by p+q, and along each rank the Q coordinates visit every
second integer translated by p−q, alternating parity between consecutive
ranks. In these coordinates the protected panels have short and long
lengths m√2 and 4.99√2 with m=2.99 or 1.99. Each panel can turn up to
3° relative to the diagonal frame. Write c=cos|α|, s=sin|α|.

The P width of the full-length Q chords is √2(mc−4.99s). Each such
chord has length 4.99√2/c. Two adjacent full ranks have chord-center
offset s/c and common length >7.0045. Together they therefore cover
≥7 grid points, while one full rank alone covers ≥3.

For m=2.99 the full-rank width exceeds 3. With at least four full ranks
there are ≥14 hits. If exactly three are full, they contribute ≥10;
the next two outside full length are on opposite sides, with distances
from the center summing to 4. With s>0 their chord lengths sum to at least

    [√2(mc+4.99s)−4]/(cs) > 10.

Indeed each outer chord at distance d is the positive part of
[√2(mc+4.99s)/2−d]/(cs). The strict inequality follows using
c>.99862, s<.05236 and c≤1 in the denominator. The two parity-spaced
chords therefore supply ≥4 hits altogether, not two separately rounded
optimistic tips. So the longer slab covers ≥14 at every generic phase.

For m=1.99 the full-rank width plus .68 is strictly greater than 3.
Since p+q varies over an open interval of length .68, one can place
three consecutive ranks strictly inside this full zone, giving ≥10
hits. The same choice still gives ≥14 on the other panel. Thus the
disjoint protected insets consume at least 24 of 64 marker positions.
The argument also works with a panel's two diagonal axes swapped
(P and Q exchange, and p−q also varies over length .68).

## 2. Ten pinned posts per corner leave no full entrant

Use U=(x+y−W)/√2, V=(x−y)/√2. In the centered chart take nominal
centers (−1,0),(1.5,0), each with ±.02 per coordinate and ±3°.
In the straight shifted chart take (−1.04,0),(1.55,0), each with ±.01
per coordinate and ±1° from the diagonal. Long axes follow V.
In both cases the inset rectangles above contain the respective cores

    [−2.34,.34] × [−2.40,2.40],    [.66,2.34] × [−2.40,2.40].

The replay checks these inclusions by the two normal projections.
A world upright avoiding both cores needs

    max(|U|,|V|) ≥ d = 2.40 + √2/2 − .16.

To see this, its U,V half-widths are √2/2 and the same is true on U±V.
Outer U or V face separation suffices for the bound. Outer U±V
separation would need 2.34+2.40+√2/2, beyond (W−1)/√2. The remaining
separators for the first core require U+|V|≥.34+2.40+√2/2
or U≥.34+√2/2; for the second U−|V|≤.66−2.40−√2/2
or U≤.66−√2/2. Checking the four pairings gives the stated d.

Thus the upright center's two distances a,b from the nearest corner's
inset walls (measured from x or y=.5 or W−.5) satisfy
a+b ≤ W−1−√2 d < 3.485. Each corner has only ten possible integer
cells (i,j)=(floor a,floor b), i+j≤3, one seat each. If 40 are present
all cells must be occupied. Within any row the upright posts share a
vertical interval, so their horizontal pitch is at least one, and
likewise down columns. The outermost occupied cell of each row and
column has i+j=3. Working backward from it pins each post in
[i,i+.5]×[j,j+.5] (the actual slack is <.485).

Any further unit's center would need max(|U|,|V|)>2.6. Otherwise
its distance to the nearer protected core is at most
sqrt(.26²+.20²)<.5. For its corresponding corner, a+b<4. Write
a=i+f, b=j+g with f,g in [0,1). If either fraction ≤.5, the upright
at (i,j) has one center separation ≤.5, the other <1, so it intersects
the entrant's radius-.5 disk. Otherwise i+j≤2. Assuming f≥g, take
(i+1,j). The squared distance to its actual material is at most

    (1−f)² + (f−.5)² < .25.

Exchange coordinates when g>f. This pays for all ten roles at once
and excludes the entrant regardless of orientation.

## 3. Paid notch: saturation on two different horizontal line sets

Here U=(x+y−C)/√2, V=(x−y)/√2, C=8.651848, b=(C−6)/√2.
Nominal UV rotations are a=.8°, d=−.4° (world 44.2°,45.4°).
Take the linked centers

    A = (−1.04, b−2.5/cos(a)−1.04tan(a))
    B = ( 1.55, b+1.55−3.5cos(d)−1.5sin(d)).

Allow each panel independent ±.003 in U,V and ±.002 rad about these
values, plus the individual drift above. The theorem uses smaller
fixed rectangles centered at the indicated centers, nominal angles,
and half-widths 1.486 or .986 and half-length 2.486. Projection
inequalities in the replay place these inside every allowed .005 inset.

Take two sets of eight horizontal lines: y_i=.9999i+p_i, i=0,…,7.
For the first set p_i=.995 on i=0…5 and .846 on i=6,7. For the other
p_i=.654 throughout. All spacings including wall gaps are strictly
less than one; every upright must cross at least one line in each set.

At each line remove the inward-rounded chord of each protected rectangle,
then sum floor(length) **separately in every remaining gap**. Both
sets have capacities 8,7,5,2,1,3,5,8, totaling 39. If 39 uprights
survive, every gap must be saturated. This forces actual occupied
material: in a gap [l,r] holding k units, ordered post j=0,…,k−1
starts no earlier than l+j and no later than r−k+j, so always covers

    [r−k+j, l+j+1].

No fixed upright positions are assumed. The 78 forced segments from
both line sets must hold simultaneously. They and the two protected
rectangles exclude every possible center of another unit: subdivide
[.5,W−.5]² into closed boxes, rejecting a box only when its maximum
distance to one obstacle is strictly below .5. The segment test uses
axis endpoint bounds; the slab test encloses projections on the two
true normals. All 385 nodes close at depth ≤8, with 222 terminal
line exclusions and 67 slab exclusions, no unresolved boxes.

Arithmetic for trigonometric supports uses integer intervals at scale
10^24, Machin's identity, alternating-series remainders and interval
Taylor enclosures. The cover uses microunit endpoints. Slab chords
are shortened, never lengthened, before the gap counts.

