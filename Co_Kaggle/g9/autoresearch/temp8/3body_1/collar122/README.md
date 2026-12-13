# To gain at n122, a fixed 5×5 diamond needs more than an eight-tile collar

**At side 11.527, at least 14 of the 97 exterior units must be non-upright**
for either registration below. All exterior centers and bearings are free.
With an arbitrary translation of the same solid we establish only **at least
four**. These necessary counts are not packings. We did not fit, evaluate
or export any geometry.

In [0,W]², W=11.527, fix a solid 5×5 block at 45°, i.e. a closed L¹ ball
of radius R=5/√2, carrying 25 units. The two registrations are centers
(C,C) with C=W/2 and C=(W−1)/2. A non-upright is a unit rotated by any
nonzero angle modulo 90°. These results do not cover a perforated grain,
changes to individual members of the 25 or a different block orientation.

**Why this matters.** A wider control needs no saved poses. In a square
of side 5+R, center the solid; in each corner place a four-level upright
stair of row lengths 4,3,2,1. The farthest inward corner sums are 5, so
they clear the diamond exactly. Neighboring banks span at most 8 together.
Three one-unit frames add 17,19,21: 25+40+57=122 at 8+R≈11.535534.
One frame on the low sides and two on the high sides give the half-offset
registration at that width. The hoped-for reduction to 11.527 could in
principle propagate to larger counts. A simple eight-unit exterior
replacement cannot achieve it from any all-upright exterior at these
two specified target registrations.

## 1. Marker accounting

For p,q in (.527,1), the shifted unit lattice (p,q)+ℤ² places 121 markers
inside the box. Use generic phases: avoid the finitely many relevant
tile-boundary, vertex-line and nearest-line tie events. They cannot cover
an open set. Every upright owns one marker. The signed coordinates x+y
and x−y of the solid span intervals of length 5√2. Their integer indices
i+j and i−j must have matching parity.

**Any translation.** As p+q traverses an open interval of length .946,
it must enter a registration with eight integers strictly inside the first
projected interval: the gaps between such registrations have length
8−5√2<.946. The other projection has at least seven. Exactly half of an
8×7 subarray matches parity. So ≥28 markers lie in the solid, allowing
at most 93 exterior uprights, hence ≥4 other exterior tiles.

**Two specified centers.** Use two x phases and two y phases, each pair
.528 and .999 with independent generic perturbations of magnitude <10⁻⁶.
At either center the four combinations all give exactly 28 markers inside
the solid; the transcript records both integer ranges for each combination.
Gaps between consecutive lines on either axis alternate, at most .529002.

For a unit at folded angle θ∈[0,π/4], c=cos θ, s=sin θ, its vertical
chord at horizontal distance d≤.5 from center has length at least

    min(1, √2−2d).

For s>0 the chord is the minimum of 1/c and (c+s−2d)/(2cs), by intersecting
the two face strips. The latter is (t−2d)/(t²−1) for t=c+s, nonincreasing
up to √2 since 4dt≤1+t². The upright case is direct at generic phases.
The horizontal statement is identical.

If the nearest x or y line of the combined grids has distance ≤.2071,
its chord has length ≥1, taking one marker from each transverse phase.
Otherwise, the two nearest x lines straddling the center have distances
≤.529002−.2071; with the nearest y line they give two markers strictly
in the incircle since (.529002−.2071)²+.264501²<.25. Thus any square
owns ≥2 markers across the four phases. If E is the exterior non-upright
count, 4(97−E)+2E≤4(121−28), so **E≥8**.

## 2. Two vertical line families force E≥14

Keep the same two generic x phases. Each family supplies 11 vertical
lines. Where g=R−|x−C|>0 split a line into components below and above
the solid of lengths C−g and W−C−g. Otherwise the whole length W is
free. Write each length as integer slots plus remainder ρ. A low component
has ρ≤.527, a high component ρ≤.993. The sums and high lines are:

| C | Slots per family | High nominal x (both components on each line) |
|---|---|---|
| W/2 | 90, 90 | 2.999, 3.999, 4.999, 6.528, 7.528, 8.528 |
| (W−1)/2 | 89, 89 | 1.999, 2.999, 3.999, 4.999, 5.528, 6.528, 7.528, 8.528 |

Every upright consumes two whole slots, one in each family. For another
tile take the nearest line of each family. Both are in the box: exterior
grid lines are beyond the walls and the center is ≥.5 inside. They are
consecutive in the merged order because their distances are each <.5
and each family has pitch 1. If either chord is ≥1 charge just one whole
slot there and ignore the other. In the remaining case **both** chords
are >.770: each distance exceeds .2071, so each is less than
.529002−.2071 and the chord bound applies.

Represent each remaining tile by an edge between its two components.
If both lines split, an edge must connect the same side of the solid:
a segment joining points on opposite sides would cross y=C between
these lines, strictly inside the solid. Multiple tiles may join the same
two vertices. At a vertex of degree d, after all already charged full
slots, at least

    ceil(.770 d − ρ)

more slots are required by disjoint chord interiors. A generic phase
avoids coincident vertical tile edges. A shared endpoint costs no length.

**Allocate credits.** A high vertex of degree d≥2 pays d/2; a high
singleton may pay zero. A low vertex pays half per incidence and an
extra half for each adjacent high singleton. If r is their number,
this asks for (d+r)/2. Here r≤2 by the line inventory. For integer
0≤d≤97, 0≤r≤min(2,d), the low bound suffices except d=3,r=2.
Then the third edge cannot go to either high singleton (including
as a parallel edge), so it needs a different neighbor.

* At W/2 no such vertex has a different neighbor. At (W−1)/2 the
  only possible exceptions are the whole lines 1.528 and 8.999, and
  the third edge must meet the respective whole line .999 or 9.528.
  Those donors have no high neighbor, degree j≥1 and at least (j+1)/2
  credits, leaving a transferable half. The donors are distinct.
* Every low–low and low–high edge is therefore paid. A high–high
  adjacency can lose at most one unit **in total**: two parallel edges
  already give both vertices degree ≥2. There are zero such adjacencies
  at W/2 and two at (W−1)/2 (4.999 to 5.528 above and below).

Thus 2(97−E)+E≤180 in the first case, and 2(97−E)+E−2≤178 in the
second. Both give **E≥14**. The second case uses a separate inventory
and debit, not translation invariance.

## Reproduction

    sha256sum -c checksums.txt
    python -B check.py | cmp - receipt.json

The standard-library replay encloses R strictly by rational squaring.
It checks the two coset ranges, chord margins, every line component under
the stated perturbations, allowed adjacencies, all degree inequalities
with multiplicity, and distinct half-credit donors. In each inventory
entry the first number is nominal x in thousandths, followed by
[integer slots, upper remainder in millionths] for either the whole line
or the below/above components in that order. The proof uses the solid
itself and not approximately touching serialized squares.
