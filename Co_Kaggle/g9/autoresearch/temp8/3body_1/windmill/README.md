# Four strip windmill: when can one rectangle gain four squares?

**No gain or proposed fit.** The 1,101 cases here are optimistic count
requirements, not placements. If every rectangle uses only one bearing
and its tiles are in roughly parallel tracks as defined below, **none**
can improve the nominal side by more than 10⁻⁹ against the pinned
scalar table on the included counts. Straight rows of touching squares
are a special case. For a common bearing with **arbitrary centers**, the
two successive tests leave 318 and then **200** cases unresolved. No
supposition of tracks enters those two tests. No mixed-bearing exclusion,
unrestricted packing result or parser score follows.

| Necessary test | Cases excluded | Cases not excluded |
|---|---:|---:|
| Small-angle rows + conservative marker projection | 783 | 318 |
| Same, with full transverse correction | 901 | 200 |
| Full test plus either family of near-tracks | 1,101 | 0 |

All 210 cases requiring one extra unit per strip are excluded even by
the first test. Every survivor of the second requires at least two
extras in some arm and has strip height ≥8.

## Counting the strips, center and lifts

Let k≥h≥1 be integers, 0≤δ<1, K=k+h and m=k−h. Four quarter-turned
rectangles of width w=k+δ and height h tile the outside of a square of
side K+δ, leaving a square of side m+δ. For instance the bottom rectangle
occupies [0,w] × [0,h] and the other three are quarter turns. Filling each
arm with kh+z gives K²+4z with an m² central grid. A larger center from
the allowed scalar table can replace the grid. A lift to side J+δ, J≥K
integer, adds J²−K² grid spaces: each step adds two legs of lengths
J and J+1 when starting at J+δ. Deletions are allowed. The test addresses
this **nominal side**, not tighter cropping, moving the partitions or
an unrecorded better central design.

For each non-square n=J²+r through 1000, compare against its recorded
scalar L. Omit counts 403,444,730,785,962 as targets and as central
sources. Perfect squares already meet area. Overestimate the allowable
δ by a=min(1,L−J+10⁻⁹). Let C be the largest allowed central count with
recorded side ≤m+a and <m+1, or m² by default. A central scalar ≥m+1
cannot fit. For a score-sized change the nominal side is smaller than
L−10⁻⁹. No plain center plus grid lift clears this margin: the largest
positive scalar difference in that check is only 8.2×10⁻¹⁴. Thus some
strip must gain at least

    z = max(1, ceil((r−C+m²)/4)).

If the relaxed C by itself meets r, the actual center would still need
help from at least one strip by the ordinary-frame comparison.
Area requires z<h and z≤ha. For each (k,h,z) retain the largest allowed
a as a superset. Four arm bearings need not agree; it suffices to bound
one strip capable of contributing the required maximum. Width can be
enlarged to k+a, but the strict w<k+1 is retained in the small-angle test.

## Arbitrary centers at any one bearing

Fold the bearing into 0≤θ≤π/4 by reflections and square symmetry.
Use c=cos θ, s=sin θ and unit axes e=(c,s), f=(−s,c); call their
coordinates u,v. Center the world box. Tile centers obey

    2|x| ≤ w−c−s,   2|y| ≤ h−c−s.

**Small angles.** If (h+1)c−(h−1)s≥h the y interval fits h bands of
width c−s. In one band, sort centers left to right. Each consecutive
displacement has Δu≥1. Indeed Δx≥0, |Δy|≤c−s rule out Δu≤−1 and
Δv≥1 (at θ=0 use strictly narrower bands). If Δu<1 and Δv≤−1, then
Δy=sΔu+cΔv<−(c−s), impossible. A band of k+1 squares would require
k≤c(w−c−s)+s(c−s)=cw−1, contradicting w<k+1. So kh is an upper.

**Common marker phase.** Draw lines u=j+p at integer j and a generic
phase p. Each unit contains exactly one line through its interior and
uses a unit interval in v on that line. For i tiles on a line their
extreme v coordinates differ by ≥i−1. Project those two centers onto the
line along e and take the midpoint (x,y) of the projections. The
projection costs at most c/2 horizontally and s/2 vertically. Hence

    2|x|≤A=w−is,  2|y|≤B=h−ic,  2|v|≤Z=sw+ch−2cs−i.

The last follows from the original center rectangle's v span less the
required separation. A or B negative excludes that level. Its eligible
line positions lie in a centered interval of length at most

    ℓᵢ = cA+sB = cw+sh−2ics
    minus max(0, 2c²(s−B)/s, 2s²(c−A)/c).

Indeed 2|u|≤(B+cZ)/s and 2|u|≤(A+sZ)/c from the inverse rotation.
Ignore a quotient with zero denominator. The first test subtracts only
the sum of the positive *half* deductions, never more than their full
maximum. Count markers in each relaxed interval, sum over levels, and
minimize over the **same phase** for all levels. For interval length
j+b with j integral and 0≤b<1, as 2p traverses (0,1), an even j starts
at j+1 and drops by one at b; an odd j starts at j and rises by one at
1−b. Group tied events before comparing. Generic phases avoid all
endpoint ties and the finitely many actual tile edges. A second bound
exchanges w,h by reflecting axes. Both must hold. In particular at
45° averaging even the uncorrected lengths yields at most
hw−h/√2+1/8: sum to q=floor(√2 h), substitute q=√2 h−r with 0≤r<1,
use w≥h and r(1−r)≤1/4.

## Stronger only under a track hypothesis

Partition the strip's centers into tracks in u (or all in v). A center
may be within τ/2=.0075 of its track reference, successive references
separated by at least 1−τ=.985. No prescribed count, phase, pitch
equality, tangential contacts, along-track centers or wall seats.
A track of i squares needs v spread ≥i−1. The preceding midpoint
argument now costs only τc/2 and τs/2, so the eligible reference
interval has length ≤ℓᵢ−(1−τ), with ℓᵢ **uncorrected**. It supports
at most floor(ℓᵢ/(1−τ)) references. Sum positive capacities over
levels satisfying w−is≥c(1−τ), h−ic≥s(1−τ). Take the **larger**
of the two normal choices; this is not an all-center upper.

As a separation sanity test outside the square-arm aspect restriction,
a 45° zigzag between walls 1.99 apart fits 13 in height 12: alternate
wall contacts give horizontal center gap 1.99−√2 and vertical pitch
2√2−1.99. Adjacent L¹ gap is √2 and two pitches exceed √2.
The marker screen allows that count while the track screen does not.
An upright 7 by 6 control gives 42 under both.

## Interval arithmetic and reproduction

Use t=tan(θ/2) in [0,108584/262144], containing [0,√2−1]. Recursively
bisect with **shared** integer endpoints on that denominator to depth
11, rejecting only by inequalities valid on the entire current interval.
At each endpoint floor (1−t²)/(1+t²) and 2t/(1+t²) in units of 10⁻¹⁵;
add one unit for upper bounds. The former decreases, the latter
increases. Their product has minimum at an endpoint in this range, so
the smaller product of endpoint floors is a valid lower. Enlarge
all level counts and positive terms, decrease subtracted terms. For
positive corrections use lower numerator factors and upper denominator,
floor downward; negative corrections can be dropped. Length events
are compared by integer arithmetic at scale 10³⁰. An unresolved terminal
interval is **not** a feasible angle. The scalar table is read as exact
decimals. No coordinate files are read, written or fit.

    python check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json

Append first, sharp or bands to the Python command to emit the merged
unresolved integer intervals per case instead of the summary.
