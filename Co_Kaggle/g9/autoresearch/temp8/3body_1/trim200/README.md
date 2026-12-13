# n200: 81 inventories, one loaded pattern

No optimizer or score improvement. The 81 generated subsets are not
81 independent ways to release the load. At W₀=9+8/√2 they all pass
exact whole-box geometry and tie the scalar 14.656854249492394 to
roundoff.

Let d=1/√2, U=(x+y−W₀)d, V=(y−x)d. The middle 8×8 rotated panel has
centers at all half-integers −3.5…3.5 in both U,V. At each corner
put upright cells at integer inward offsets p,q≥0 with p+q<8. The
panel and corners respect |U|,|V|≤4 and their exterior supporting
halfplanes. Each outer wall has two 8-unit runs. Trim two units from
their facing ends, split 0/2,1/1 or 2/0. The next level has 7+7
units and fits. All four cuts remove distinct units, leaving
64+4×36−8=200. The checker uses doubled coordinates a+b/√2, exact
signs and all four edge normals x,y,x+y,x−y. It tests the walls,
all 19,900 pairs per subset and the following shared contacts.

The eight tips of a corner have transverse coordinates (2q−7)d up
to reflection. The wall trims touch only (p,q)=(7,0),(6,0) or
transposes. An extreme tip has transverse magnitude 7d>4, beyond
the panel; (6,0) is behind the face. The six remaining tips
q=1…6 hit transverse panel rows −3.5,−2.5,−.5,.5,2.5,3.5. All 24
tip-to-panel contacts and all 12 chains of eight panel units
connecting opposite matched tips are unchanged. Even ignoring
tips with p or q below 2 leaves four chains on each axis.

**Conditional gate.** At width W, keep the same opposing tips
anchored to their corner walls. If just one of these chains keeps
its ordered separations on a common original normal U or V, the
projected gap √2(W−9) must hold eight unit-square projections,
each of length at least 1. At W=14.642 the gap is 7.978992919,
short by .021007081. A hypothetical success would save .00105035
directly; none was attained. This does not rule out new positions
for the load-bearing teeth, changed separating axes, new inventories,
or other n200 packings. No incumbent coordinates were read.

Replay with Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
