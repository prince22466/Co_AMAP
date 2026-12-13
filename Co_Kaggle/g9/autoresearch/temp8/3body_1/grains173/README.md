# The n173 three-grain control fits at 8+4√2, not at 13.630

**Scope.** Use an outer square of side W, reserving [0,L]² strictly as
the inner host, L=W−1. No inner tile may use slack in the outer frame.
Keep four specified corner triangles and three filled rigid rectangles
of dimensions 8×2, 8×3, 8×3 in that host. Allow each rectangle its own
translation and *any* orientation. The rectangles must have disjoint
interiors: each is fully tiled, so any open intersection would produce
a pair of overlapping unit interiors. All boundary contacts are allowed.

## Whole-size control and price

At W₀=8+4√2 and W=13.630, both inner sides are between 12 and 13.
Place 12 upright units on [L,L+1] × [0,12] and 13 more on
[0,13] × [L,L+1]. At each inner corner use local inward coordinates
(x',y') and fill [i−1,i] × [j−1,j] for i,j≥1, i+j≤7. These 21 cells
per corner fit in disjoint 6×6 boxes. Define d=1/√2 and

    U=(x+y−L)d,    V=(y−x)d.

For L₀=7+4√2 use [−4,4]² in these coordinates. It fits the inner
walls since 8√2<L₀; its minimum x'+y' is L₀−4√2=7 at each corner.
It meets the corner cells only on boundaries. Split its V interval into
[−4,−2], [−2,1], [1,4] and tile by unit grids. Thus the original
inventory is exactly **25+84+64=173** without a join loss.

S13 spans are 13.61468985328 for n172 and 13.65685424949 for n173.
If attained at guarded side 13.630001, n173 would give about .005468
across 173, 200, 229 and 260 by adding integer frames. **It is not
attained in this inventory.** This is not a bound for exposed frame
gaps, changed corner cells, broken rectangles, other rectangular
partitions or unrestricted n173. No submission or score change.

## Two exact properties of the free space at L=12.630

* All three rectangles must be in [−A,A]², A=(L−6)d=6.63d. Each
  corner triangle covers the entire region x'+y'≤6 there: the ceiling
  indices (using 1 at the wall) sum to at most 7.
* On either line U=±d the available V length is at most 2a,
  a=(L−7)d=5.63d. At V=±a the nearest corresponding corner has
  (x',y')=(3,4) or (4,3), the tip of an actual cell. Continuing outward
  along the line decreases both inward coordinates and remains within
  that filled corner all the way to a wall. By symmetry the same
  length limit holds on V=±d. **2a<8.**

Using closed limits here is conservative. A rectangular boundary cannot
cut through the interior of a filled corner. Even if a line coincides
with an internal tile edge, the union of the corner tiles is solid.

## Why an opposite pair would be necessary

For an 8×h rectangle let (c,s) be its long unit vector and U₀ its
center coordinate. Containment gives

    |U₀|+4|c|+(h/2)|s| ≤ A.

At either U=±d, every transverse offset in [−h/2,h/2] reaches the
cut within the long ends if |U₀|+d+(h/2)|s|≤4|c|: its longitudinal
parameter has magnitude at most the left side divided by |c|.
This holds strictly whenever |c|≥.675 because A+d<8·.675.
The entire chord then has length h/|c| in V (unit rotation Jacobian),
and its open part lies inside the rectangle. If all three satisfy this
test they need at least 2+3+3=8 along the same cut, impossible. Thus
some rectangle has |c|<.675. Exchanging U,V proves another has |s|<.675.
They must be distinct since 2·.675²<1. Consequently a strictly
horizontal-leaning and strictly vertical-leaning pair must coexist.

## All four separating axes for such a pair

By reflection and reversal take long vectors (c,s) and (t,σq), where
c,q≥0, 0≤s,t<.675, σ=±1. Thicknesses (h,k) may be (2,3), (3,2)
or (3,3), never (2,2). Let B=9.377>2A. Twice the absolute center
differences in U,V are bounded by

    X = 2B−8(c+t)−hs−kq,    Y = 2B−8(s+q)−hc−kt.

Let P=|ct+σsq| and M=|cq−σst|, the absolute long-axis dot product
and absolute cross product. Subtract an upper bound on twice the
center projection from the required doubled supports, on the two
axes of the first rectangle and then the two of the second:

    8 + 8P + kM − cX − sY
    h + 8M + kP − sX − cY
    8 + 8P + hM − tX − qY
    k + 8M + hP − qX − tY

Each is strictly positive in every case below, so there is no
separating axis, even allowing exact contact. This contradicts the
necessary opposite pair.

## Outward arithmetic and replay

Parameterize (c,s)=((1−z²)/(1+z²),2z/(1+z²)), similarly (q,t)
with independent parameter. The range [0,.39] covers the full required
range since the sine at .39 exceeds .675. Partition both parameters
into 195 **closed** intervals of width 1/500. Cosine decreases and
sine increases; bound each component at its correct endpoints rounding
outward to 10⁻⁶. Upper-bound X,Y using lower component bounds. For
products of nonnegative components take endpoint products. Lower-bound
an absolute difference by the gap of its two product intervals (zero
if they overlap). Evaluate each support from below and each projected
distance from above using integer arithmetic.

There are 38,025 rectangles of parameters per thickness/sign case,
228,150 total. The smallest certified support shortfall over all four
axes is at least 59,708,753,567 / (2·10¹²) in ordinary length. These
are interval enclosures, not point samples. No angle pair is unresolved.

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
    python check.py ../../../s13_scalar_spans_only.csv | cmp - receipt.json

The standard-library replay verifies the enclosure and constant checks.
The optional scalar input verifies the price table hash and winners.
No target positions, search solver or production evaluation.
