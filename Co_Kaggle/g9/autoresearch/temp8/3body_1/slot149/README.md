# A different 149, and why its two staircases cannot reach 150 with 144 uprights

**At side 12.725, 149 is sharp with these two staircase banks fixed
and 144 upright tiles in total.** The other 23 uprights need not keep
their positions. The five further tiles may have arbitrary bearings
and centers. A different arrangement of the banks or fewer uprights
is outside this bound.

No score gain. The pinned S13 scalar sides are 12.707106781186559 for
149 and 12.778174593052034 for 150. The former uses a train of 15
oblique squares and 134 uprights (see the earlier roll738 inventory).
Here five separated tilted squares replace that count mechanism, not
that score. This is exact geometry allowing tangency, not a CSV or
parser result. No target coordinates are used.

## Constructing the 149

Use [0,W]² with W=12+δ, δ=.725. The banks are ordinary unit grids in
these steps, one column per index:

* NW: [i−1,i] × [i+δ,W], i=1,…,11 (66).
* SE: [i+δ,i+δ+1] × [0,i−1], i=2,…,11 (55).

For the remaining upright unit squares add the following x,y offsets
to their **lower-left corners**. L=0, H=δ.

    A_i, base (i,i),   i=0,…,11: LL HH LH LH LH LL HH LH LH LH LL HH
    B_i, base (i,i−1), i=1,…,11:    HL HL LL HH HL HL HL LL HH HL HL

The seam alternates the axis that gives clearance. For example, A₁
and A₂ have room along y, A₄ and A₅ along x. Place unit squares at
45° centered on the following slots, where m=(δ/2,δ/2):

    U_i=(i,i)+m,     i=1,6,11
    V_i=(i,i−1)+m,   i=4,9

Each such diamond has L¹ radius 1/√2. In units of 1/80 the minimum
distance from a diamond center to an upright box is 58, from a
diamond center to any wall 109, and between diamond centers 400 in
L¹. For uprights the minimum L∞ center spacing is 80. The checker
compares squared radii exactly and checks all 596 wall inequalities
and 11,026 pairs. The uprights reach opposing walls, so the side is
really 12.725.

## Why no sixth square fits under these assumptions

Keep the banks and 144 uprights, but **forget the offset table** and
all extra placements. For any generic p,q in (δ,1), the markers
(a+p,b+q), 0≤a,b≤11 integers, number exactly 144. Each upright contains
one, so every marker is already taken. Generic phases avoid the finite
boundary events. In particular no open disk inside a further unit
square can contain a marker at *any* of these phases, because a strict
hit persists under small independent perturbations.

**Centers are confined to just 21 slots.** An extra tile contains an
open disk of radius .5. The distance in either coordinate to the
nearest marker interval is at most δ/2: its center is at least .5
from each wall, so exterior markers cannot be nearer than this.
Since .344²+(δ/2)²<.25, both center coordinates must be of the form
integer plus a number in (.344,.381), with integer indices i,j=1,…,11.
If j>i the center's vertical radius .5 reaches into the NW column
ending at x=i+1: j+.344+.5>i+1+δ. If j<i−1 it reaches the SE column
starting at x=i−1+δ: j+.381−.5<i−2. Thus j=i or j=i−1. Call these
open center boxes Uᵢ and Vᵢ respectively, without requiring the exact
centers above. Their labels z=i+j run from 2 to 22. Two centers in
the same box have distance <1, impossible.

**One occupied slot forces two upright owners.** At a single common
generic phase in (.790,.810)² name the owner at marker (a+p,b+q)
by its index (a,b). In this proof Aₐ means the owner (a,a), Bₐ the
owner (a,a−1); the labels need not be historical identities.
An upright's offsets are its lower-left coordinates minus its index.
For any occupied slot (i,j):

* The owner at (i−1,j−1) is low: both offsets are in (−.001,.059).
  Choose generic phases in (.999,1)². The corresponding marker lies
  just below (i,j) in each coordinate. If the covering upright extended
  as far as i+.059, its point at that x and the marker's y would
  lie in the extra's disk, since .322²+.382²<.25. Likewise along y.
  This bounds both upper edges and hence the offsets. The same
  upright contains the marker at the common phase, so the owner label
  is justified without assuming all phase changes preserve identity.
* The owner at (i,j) is high: both offsets are in (.666,.726).
  Use phases in (.725,.726)². Extension left to i+.666, or down to
  j+.666, violates the same disk inequality. These bounds again force
  ownership at the common phase.

**Occupied labels differ by at least five.** On the same lane,
adjacent slots force one owner to be both high and low. Two indices
apart, a high owner is followed one step diagonally by a low owner:
both coordinate increments lie in (.273,.393), so they overlap.

For opposite lanes, let Uᵢ be occupied. The only Vⱼ with label
distance <5 have j−i in {−1,0,1,2}:

* Vᵢ₋₁ forces Bᵢ₋₁ high below low Aᵢ₋₁. They share a marker column and
  have vertical increment <.393. Vᵢ₊₂ similarly forces Bᵢ₊₁ low to
  the right of high Aᵢ in the same marker row.
* Vᵢ makes Bᵢ high. Its y interval contains the Uᵢ center's y, and
  its left edge is less than .382 away horizontally. Vᵢ₊₁ instead
  makes Bᵢ low: its x interval contains that center's x, and its top
  is less than .382 away vertically. Either upright hits the disk.

So at most 1+floor((22−2)/5)=5 additions fit. The construction uses
labels 2,7,12,17,22 and attains that cap.

## Replay

Run `sha256sum -c checksums.txt && python -B check.py | cmp - receipt.json`.
Optionally pass the local frozen `s13_scalar_spans_only.csv` path to
check.py to verify its hash and both comparison values. The proof
above handles continuous centers and orientations. The Python check
verifies the construction, proof constants, 21-slot inventory and all
74 close-label case assignments, not a numerical packing search.
