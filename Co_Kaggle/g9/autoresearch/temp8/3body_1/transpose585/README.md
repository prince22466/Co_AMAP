# Two transposed 584s cannot splice into 585 at W=24.679

**This specific fixed union has exact capacity 584.** An explicit matching
of 584 pairs of overlapping units exhausts both layouts, so any packing
picked from their union takes at most one unit per pair. Either layout
attains that bound. The matching uses all four actual separating axes,
not just bounding boxes, marker counts or adjacency estimates. No claim
for re-registration, new sites, changed bearings, or a different W.

## Physical controls

Use d=1/√2, u=d(x+y−W), v=d(y−x). In a physical corner let T(r)
be the upright grid units with integer inward offsets i,j≥0, i+j<r.
A unit parallel to u,v is a 45° unit in the original host.

* **A:** SW and NE T(6), SE and NW T(18). Use a centered 25×8 panel
  in u,v: u=−12,…,12 and v=−3.5,…,3.5 at pitch one.
* **B:** exchange the T(6) and T(18) roles, and transpose the panel.
  Both have 42+342+200=584. The support requirements 7+25d,
  19+8d, 33d and 6+18 all lie below 24.679.
* **Full but wider:** at W=24+d, use SE and NW T(23) with a 33×1
  centered panel, 552+33=585. Its normal width is one and 34d<W.
  It does not beat the scalar 24.69809069666327. A full 585 at 24.679
  would have saved .00078930 directly; the necessary extra unit is absent.

## Read the matching

Host offsets i,j are zero-based. In the checker e=1 denotes the east
wall and f=1 the north wall. Panel labels give twice the longitudinal
then transverse coordinates: the order is (u,v) in A and (v,u) in B.

1. **84 shared:** match the four common T(6)s to themselves.
2. **168 flank:** A's large corners retain offsets with 6≤i+j≤17.
   If i−j≥6 match across the same horizontal wall at (23−i,j) in
   the neighboring corner of B. If j−i≥6 use (i,23−j) across the same
   vertical wall. Each wall gives 12+10+8+6+4+2=42 disjoint pairs.
3. **264 wing:** in each of the four remaining upright wings, k=i+j
   runs from 6 to 17 and |i−j|≤5. Thus 12 ranks alternate 5 and 6
   units: 66 per wing. Sort each by t=(2f−1)(i−j). The opposite
   panel sees that upright at longitudinal coordinate (2f−1)(W−1−k)d
   and transverse coordinate td. The literal table named wing gives
   the assigned panel seat for each t in this order; (l,h) means
   longitudinal (2f−1)l, transverse sign(h)(|h|−.5). The same table
   serves every wing. A draft checker used e instead of f for the
   transverse sort and failed an axis check; the corrected sort uses
   the actual transverse coordinate. No positions or seats changed.
4. **68 middle:** each panel now has longitudinal coordinates −4…4
   and transverse −3.5…3.5 excluding the four seats (±4,±.5).
   Use the middle table of short runs: for a tuple (p,q,r,t,n),
   pair (u,v)=(q,r/2+j) in A with (p/2,t+j) in B for j=0,…,n−1,
   then reflect both centrally. These 34+34 pairs differ by exactly
   half a unit on each panel axis, so have strictly overlapping interiors.

Run with Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json

The checker generates all three layouts, tests every wall and internal
pair, checks every cross-pair in the certificate with normalized penetration
greater than .001 on every candidate axis, and checks distinctness and
exact coverage of both inventories. Signs are computed with integers in
the basis 1,d after scaling world coordinates by 2000. No geometry input,
matching solver, optimizer or submission files.
