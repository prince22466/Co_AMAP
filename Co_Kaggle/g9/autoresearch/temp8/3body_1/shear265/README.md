# n265: legal switches that leave the loaded paths in place

Synthetic admission screen only. Three complete legal mathematical endpoints
at the same width, no compaction, no production data, no v20/official claim.

Let d = 1/√2, W = 9+11d = 16.77817459305202… and
(u,v)=d(x+y−W, y−x) for 0≤x,y≤W. Start with the 121 uv-axis unit
squares at (i,j) for −5≤i,j≤5. Four ordinary corner triangles T8 add
4×36=144 world-axis squares. In each triangle (i,j) indexes distances
i+½,j+½ from its adjacent walls (i,j≥0, i+j≤7, indices reflected as
needed). For the two u teeth arrays the centers are
(±[5½+(8−i−j)d], (j−i)d); interchange u,v for the other two.
The foremost tips are at longitudinal distance 5½ with transverse
coordinate (2j−7)d for j=0,…,7. Walls in these coordinates are
±u±v ≤ Wd = 5½+9d. All formulas use unscaled coordinates here.

## Paired cuts

* **held**: intact 11×11 plus the four T8.
* **center**: move each noncentral member of the four axial half-arms
  directly outward by a=d−½. Turn the center through 45° relative to
  the panel. The four closest sides are now at distance d. The turn
  itself can be continuous: at a diagonal neighbor (±1,±1) a rotated
  normal has projection c+s ≥ (1+c+s)/2. Farther neighbors are clear
  by distance. Each half-arm terminal now touches **two** T8 teeth,
  at transverse ±d.
* **triple**: a distributed shear with the two off-center pivots
  **unturned**. Write b=5d−3½, h=a−2b. In row j=0 move each cell
  horizontally away from zero by h at |i|=1,2; h+b at |i|=3; a at
  |i|=4,5. In columns i=0,±3 move noncentral-row cells vertically
  away from zero by h for i=0 and b for |i|=3. Only the center turns:
  (cos,sin)=(24,7)/25. Each terminal of the ±3 columns meets **one**
  new tooth, at transverse ±5d with matching sign. These four contacts
  plus four from the two ends of row 0 account for all eight additions.
* **rejected**: same triple translations, same center turn, but also
  turn both off-center pivots (±3,0) by (cos,sin)=(899,60)/901.
  Although the putative excess horizontal and vertical half-span
  29/901 is smaller than b, the two diagonal flanks overlap.
  This was the initial failed case, not an accepted endpoint.
  In both label pairs (−4,−1)/(−3,0) and (3,0)/(4,1) the center
  difference in uv is (1−h−b,1)=(4d−2,1). The maximum absolute
  projection on the four SAT axes is 1: the rotated projections
  [899(4d−2)+60]/901 and [899−60(4d−2)]/901 are both between 0 and 1.
  Every axis needs (1+959/901)/2=930/901, so the exact signed
  separation is −29/901 in each failed pair. There are no others.

## Why stop here

All legal arms have the same 64 wall contacts. Against 872 held contacts,
center changes 21 units and loses 40 pairs; triple changes 41 and loses
88. Both add 8 corners-to-panel contacts but **lose none** of the
original 32. The eight transverse labels −5,−4,−2,−1,1,2,4,5 on
each axis still have a straight support chain in projection: one T8 tip,
11 panel units separated by ten unit projected steps, opposite tip.
The middle unit may have slid transversely; its normal and longitudinal
position are unchanged, and each required pair is still in contact.
For any one such chain retaining the same panel bearing, directed
separations and wall-anchored bank supports, the projected length bound
is √2(W−9) ≥ ½+10+½ = 11. Thus this exchange has not released any
of the 16 obstructions. It is not a bound for unrestricted angles,
other re-seatings, or rearranged banks. No optimizer was run.

The pinned scalar n265 span 16.778174593052039 is tied to roundoff.
A hypothetical width 16.756 plus 0.000001 guard would save about
0.00386154 across distinct counts 264,265,298,333 after cropping or
integer frames. This is a price check only; no such layout, crops
or frames were produced. The scalar table is not a source of poses.

## Independent replay

Python 3 standard library only, assertions enabled:

    sha256sum -c SHA256SUMS
    python check.py | cmp - receipt.json
    python check.py ../../../s13_scalar_spans_only.csv | cmp - receipt.json

Last line optional; verifies the pinned scalar file, exact scalar strings
and the list of hypothetical winning sizes. The checker generates all
four cases from formulas. For each, it verifies all 1,060 wall inequalities
and 34,980 pair classifications. Contact includes point contact. Coordinates
are represented as integer pairs in the basis (1,d), scaled by 2, and normals
by M=25×901. The dot helper multiplies by a further factor 2 to remove
d²=1/2. For each candidate separating axis n owned by one square, its
gap is |n·Δ|−(1+|n·m|+|n·m_perp|)/2 with m the other orientation;
the code tests its exact sign at scale 4M². A nonnegative maximum is legal.
For a wall, the support for the four orientations is max(c,s)=c; gaps
are scaled by 2M. No floating-point geometric thresholds are used.
