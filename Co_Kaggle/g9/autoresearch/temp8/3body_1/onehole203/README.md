# One empty marker: 195 upright units still cannot reach 203 with diamonds

Fix d=1/√2, k=14 and W=k+d. In [0,W]² take **195 axis-aligned unit
squares at arbitrary centers**. If all additional units are 45° squares
(diamonds of L1 radius d), their number is **at most seven**. Interiors
must be disjoint; touching is allowed. This is a cap of 202, **not**
a packing of 202 or a claim about a different width, angle class or
upright count.

## 1. The empty marker can move along only one row or column

For phases x,y in (d,1), take the k² markers (j−1+x,i−1+y), indexed
1≤i,j≤k. Exclude the finitely many phase values aligning any marker
with an upright edge. Each upright contains exactly one marker in its
interior, and no marker is used twice by uprights. One marker is unused
by uprights, whether or not a diamond covers it.

An upright's assigned column j depends only on x and is nonincreasing
as x increases. The assigned row i has the same property in y. Write
the unused index as (row R(y), column C(x)): e.g. C equals the fixed
sum of all marker column labels minus the sum of assigned column labels.
Thus C and R are nondecreasing in their respective phases.

If any upright changes assigned column, fix **any** generic y. Every
row other than R(y) always has the same k upright owners and each
column label once. Their sum is constant, so none can change assigned
column as x increases. The changing upright must therefore be in R(y)
for every y. Its own row is nonincreasing whereas R is nondecreasing,
so R is constant. If no upright changes column, C is constant and we
can transpose the square. Hence assume R=r is fixed.

The constant sum of assigned row indices now fixes every upright's
row. All units in row i contain the whole vertical interval
I_i=[i−1+d,i] in their y projections, by taking phase limits.
Their x intervals are interior-disjoint since they share the open band.
Row r has 13 such intervals; every other row has 14. In each full row
the j-th unit from the left has left edge in [j−1,j−1+d], by ordering
the unit intervals within width W. Its guaranteed rectangle is
I_j × I_i. No assumption is made about where the vacancy lies along r.

## 2. Ordinary diamonds consume disjoint pairs of full rows

A diamond center (X,Y) belongs to [d,k]² by the walls. Its L1 distance
to the union of the guaranteed full-row rectangles must be ≥d: a strict
shortfall would also hit their interiors. The x distance to the union
of the I_j is ≤d/2, with equality only at internal gap midpoints.
Thus the y distance to the union of I_i for i≠r is ≥d/2.

Call a center **exceptional** if

    r−1+d/2 ≤ Y ≤ r+d/2.

This includes both endpoints. These are precisely the possible y values
in the gap created by omitting I_r after the d/2 clearance, intersected
with the wall range [d,k]. At r=1 or k the wall itself gives the missing
outer restriction. Every other admissible center must lie midway between
two consecutive full rows p,p+1, and its x clearance must also be d/2.
Hence every ordinary center is (q+d/2,p+d/2).

The four nearest guaranteed corners are at L1 distance d. Any extension
toward the center in either coordinate of one of their actual upright
rectangles would violate clearance. In both rows the first q units are
therefore flush left and the remaining k−q flush right: the q-th unit
ends at x=q and the next begins at x=q+d. At these two columns the
lower row's units have top y=p and the upper row's bottom y=p+d.
Two ordinary diamonds sharing a row must use its same unique x gap.
If they use different row pairs, those same two units in the shared
row would then need both extreme vertical positions, impossible since
d>0. Coincident centers are impossible too. Thus each ordinary diamond
uses two distinct full rows, and there are at most six.

## 3. Two exceptional diamonds require two unpaired full rows

The 13 upright x intervals in row r leave total free x length
W−13=1+d. This same free set must accommodate every exceptional
diamond's x projection **through the band I_r**, i.e. the union of
its horizontal chords for y in I_r. Limits from the open band justify
endpoint chords; isolated touching points do not change lengths.

Put a=(1−d)/2, and t=Y−(r−a). The band is |t|≤a and every exceptional
center satisfies |t|≤1/2. Its projected interval has half-length
d−max(0,|t|−a), at least d/2.

* **One center in the band.** For any exceptional partner, vertical
  center distance is ≤1/2+a. Their x separation is therefore ≥2d−(1/2+a)
  =5d/2−1, because disjoint diamonds require L1 separation ≥2d.
  The two projected intervals have half-lengths d and at least d/2.
  If disjoint their union has length ≥3d. If meeting, the union spans
  at least the center distance in x plus the two half-lengths, hence
  ≥4d−1. Both exceed 1+d.
* **Both above the band.** Each center lies between y=r and r+d/2.
  Row r+1 exists (the top wall otherwise forbids this). On the lines
  y=r and y=r+d the two chord lengths of each diamond sum to 2d.
  Consequently two diamonds would use total length 4d where only
  (1+d)+d is available: the second line borders a full row. This is
  impossible. The reflected argument covers two centers below.

Thus any two exceptional centers must be strictly on opposite sides;
there cannot be three. Moreover a center above needs row r+1 **not**
paired by an ordinary diamond. If paired, it is the lower row of that
pair. Its x intervals cover everything except one gap of width d. At
any covered x the center's vertical distance to the covering unit is
strictly less than d, since r<Y≤r+d/2 and each such unit contains
[r+d,r+1] in y. In the gap the two flanking units both occupy [r,r+1]
in y by the pins from §2. The nearer one is at x distance ≤d/2<d.
Either way there is overlap. Reflect for a center below and row r−1.

With two exceptional centers, two different full rows are unavailable,
leaving at most floor(11/2)=5 ordinary diamonds. With at most one,
the ordinary cap is six. Either way 195+7=202 is the upper limit.

## Replay

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json

The standard-library replay verifies the exact arithmetic and strict
margins, not the geometric argument by enumeration. No packing input,
new positions, fitting, score evaluation or submission.
