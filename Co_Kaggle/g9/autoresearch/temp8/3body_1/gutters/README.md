# Exact extra capacity of a complete Cartesian host

**A checkerboard has at most two extra seats if every row uses exactly the same columns and every column the same rows.** Set W=k+δ, k≥1 an integer, 0≤δ<1. Keep k² upright units: the full Cartesian product of k disjoint unit intervals on x and k on y (interiors disjoint; arbitrary offsets). Additional unit squares can have independent arbitrary positions and bearings. Contact is allowed.

Maximizing over these hosts, the number of extras is exactly

| k | δ<1/√2 | 1/√2≤δ<2√2/3 | 2√2/3≤δ<1 |
|---|---:|---:|---:|
| 1 | 0 | 0 | 0 |
| 2 | 0 | 1 | 1 |
| ≥3 | 0 | 1 | 2 |

Upper bounds hold for each individual host; attainment need not hold for every host. The shared interval hypothesis is essential. This does **not** cover separately shifted rows, missing grid cells, independently tilted hosts or unrestricted packing. Compared with the older `research_astra_construction63/crosscharge` calculation, host structure is stricter but no 45° or signed-corner assumption is made on any entrant.

## Every entrant pays one crossing

Call the positive-width gaps between intervals or at a wall gutters. Total width on each axis is δ. A new square's central horizontal chord has length ≥1. If its center y were within an occupied host row, this chord would have to fit in a single vertical gutter shorter than 1. This also excludes row boundaries by continuity from the occupied side: nearby chords still exceed δ. The same holds for columns. Thus the center lies inside a crossing of some x and y gutters, widths p,q. Its half-projections are ≤1/√2, so the unit cannot reach another gutter in either direction across a full unit interval.

Fold its orientation to c≥s≥0 with c²+s²=1 and w=c+s. For s>0 the vertical chord length at horizontal offset z is

    max(0, min(1/c, (w/2−|z|)/(cs))).

Indeed the two rotated coordinate strips give vertical intervals of lengths 1/s and 1/c whose midpoints differ by |z|/(cs); take their intersection. The horizontal formula is identical. If |z|<w/2−qcs the vertical chord is longer than q. This whole open band must be in the x gutter: it cannot go through an occupied column or outside the wall. For s=0 the same argument uses a unit chord for |z|<1/2. Hence the center has distance at least w/2−qcs to **each** gutter end, and

    p ≥ w−q(w²−1) ≥ min(1,√2−q).

The second inequality minimizes a concave quadratic on [1,√2]. Since p<1 the second endpoint must be <1. Consequently p+q≥√2, so δ≥1/√2 for the first entrant.

Crucially the center is at least (√2−q)/2 inside each x end, and at least (√2−p)/2 inside each y end. These common bounds do not depend on its individual angle. Any two centers at that crossing have coordinate differences ≤p+q−√2<2−√2. Their distance is <√2(2−√2)<1, contradicting disjoint unit incircles. So one crossing admits at most one extra even if the angles differ.

## Two seams cannot be charged separately

View occupied crossings as edges between x and y gutters. Two edges with no shared gutter would consume ≥2√2 combined width, exceeding 2δ. Thus all edges share a common gutter: once two distinct edges share an endpoint, any edge avoiding it would have to join two distinct gutters on the same axis. Each leaf gutter costs ≥√2−δ, and three such widths exceed δ. Two already require 2(√2−δ)≤δ, or δ≥2√2/3.

A wall gutter used as a leaf would cost more: the center needs w/2 clearance from the wall, and w/2−qcs from the other end (transpose if needed). Hence p≥w−qcs≥w−(w²−1)/2≥√2−1/2. This and another leaf of width >√2−1 sum to >1. For k=2 there is only one possible interior gutter per axis, so no pair.

For k=1 both gutters touch walls. Reflect to the lower left. The upright unit begins at (p,q); the entrant center has X,Y≥w/2 and X<p,Y<q. Axial separation would require p or q≥w, impossible. Avoiding the upright is equivalent here to avoiding the whole northeast quadrant at (p,q): the entrant cannot extend beyond p+1 or q+1 since X<p,Y<q and w/2<1. A separating normal of this quadrant must be nonnegative and can be chosen from its coordinate normals or the square's face normals (the edges of their Minkowski difference). For a nonnegative square normal (a,b), a+b=w, the required separation is

    1/2 ≤ a(p−X)+b(q−Y) < w(1−w/2) ≤ 1/2,

impossible.

## Sharp controls and scope

With one gap d=1/√2 after the first column and first row, the first 2×2 hosts and one 45° square at the crossing give five in side 2+d. Specifically the central diamond has L1 radius d, and its four nearest upright corners are at L1 distance d.

For k≥3 and D=2√2/3 use the known two-cross formula. The first three column centers have pitch 1+D/2, the first two row centers pitch 1+D, starting at .5 on both axes. At the two cell centers insert 45° squares. The nearest upright center distance in L1 is (2+3D/2)/2=1+1/√2, the exact support requirement. The diamond pair is 1+D/2>√2 apart. In either construction append full Cartesian rows and columns at unit pitch; the inserted units stay within the starting subrectangle. Excess wall slack may be left unused. The zero-extra witness is the grid.

**No score gain.** For k=2…31 the largest rounded S13 fraction at k²+1 is .707106781186547, tying the first threshold to displayed precision. For k=3…31 the largest at k²+2 is .877083590022817, already below the second threshold. The table is scalar metadata, not a fresh parser or official score comparison. No source geometry, fits or file offers.

Run `python3 -B check.py` for arithmetic and exact Q(√2) wall and pair checks of the five-, ten- and eleven-unit controls. To reproduce the scalar receipt as well: `python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`. The table hash is pinned in the script.
