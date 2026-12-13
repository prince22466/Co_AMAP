# Four terminal returns cap the proposed n238 exchange at 234

**Scoped result.** A wider generated control fits 238 at
W₀ = 11 + 7/√2 ≈ 15.94974747. The proposed replacement at W = 15.905
has four overlaps. With the specified 226 fixed and new units wholly
inside one of four declared end boxes, **234 is attainable and sharp**,
even allowing any angles. These boxes are a design choice, not a claim
about every possible placement with those 226, all endpoint exchanges,
or arbitrary 238s. No source positions, fit, parser trial or new score.

## Control and exchange

Use d = 1/√2. In [0,L]² write u = d(x+y−L), v = d(y−x). The central
14×b panel consists of touching unit squares aligned with u,v, filling
|u|≤7, |v|≤b/2. Tk denotes the upright corner units with integer inward
left and bottom offsets (i,j) such that i,j≥0 and i+j<k. Count offsets
from the chosen corner: i measures distance from the vertical wall,
j from the horizontal wall.

* L=W₀: use b=7, SW and NE T5, NW and SE T10. This is
  98 + 30 + 110 = 238. The two pairs of inward coordinate sums on
  the panel have minima L−14d ≥ 6 and L−7d = 11. Its Cartesian span
  21d fits and adjacent corner extents sum to 15. Reducing L to W
  would lose two opposing clearances of W₀−W ≈ .04474747 each,
  measured in the inward-sum coordinates.
* L=W: use a new centered b=4 panel, keeping SW and NE T5. At each
  of NW and SE use T12 except cells (0,11) and (11,0), i.e. replace
  the 42 lost panel roles by 11+10 new uprights on each side. All
  corner cells clear the panel: W−14d > 6 and W−4d > 13. But
  precisely four pairs overlap, each by .095 along the wall and
  1 across. Removing the four new T11 end cells in those pairs
  leaves a legal 234.

## Exact choice of the 226 held roles

In the west, release the end cells SW(0,4), NW(0,10) and the additional
neighbor NW(1,10) from the nominal inventory. Use the images of those
three under coordinate swap, half-turn and their composition for the
south, east and north. The resulting 12 distinct releases leave
226 fixed units. The receipt gives all the labels.

Each replacement must fit wholly in one of four boxes. The west box
is 0≤X=x≤4, 0≤Y=y−4≤H=W−14=1.905. Take its three images as above.
These boxes have disjoint interiors. They are **not empty**; retain the
panel and every other fixed neighbor. To attain two per box, put back
the T5 end and T12 neighbor but not the T11 end. In the west their
X,Y footprints are [0,1]×[0,1] and [1,2]×[.905,1.905]. This is the
234 above. The checker uses exact signs in (1,d) for all wall tests
and each pair on x,y,x+y,x−y, including every fixed neighbor and
all cross-box pairs (27,261 pairs and 936 wall tests at 234).

## Three arbitrary squares cannot return in any one box

At the west midline Y=H/2 every point outside the interior of the
unchanged panel satisfies x+y≤W−14d or y−x≥4d; its other two faces
cannot be reached in the box. Therefore

    X ≤ max(W−14d−4−H/2, 4−4d+H/2) < 2.124073.

This relaxes all other neighbors for the upper bound. Any unit wholly
inside this box crosses the midline in a segment of length at least
2√2−H > .923427. To see it, fold its angle to c=cos θ≥s=sin θ≥0,
put g=c+s and let D denote the center's distance from the midline.
The wall bounds imply D≤(H−g)/2<g/2. At s=0 the chord has length 1.
For s>0 intersecting the two unit-width orthogonal strips at the
midline gives length min(1/c,(g/2−D)/(cs)). The second term is at
least (g−H/2)/(cs). Since 2cs=g²−1, the desired bound follows from

    g−H/2 − (√2−H/2)(g²−1) ≥ 0,

a concave function on [1,√2] with endpoint values 1−H/2 and 0.
The midline meets the interior of each such square, so the lengths
add without interior overlap. Three would need more than the available
width by .6462. By symmetry, at most eight can return across all four
boxes, giving 226+8=234.

## Score and replay

S13 scalar spans: n234 at 15.804554977481999 and n238 at
15.924106785321529. Both legal controls are wider than their respective
references. A hypothetical 238 at W, with center dilation by 1.00000001
and enlarged box side 15.90500015905, would save .001238 to .001239
directly. The side is only a guard accounting bound; no such 238 was
achieved. The box proof is for the undilated target.

    sha256sum -c checksums.txt
    python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json

Without the argument the same geometric checks run without the scalar
comparison. The continuous midline argument is supplied above; the
checker independently verifies its numerical inequalities with outward
rational bounds and constructs the finite controls entirely by formula.
