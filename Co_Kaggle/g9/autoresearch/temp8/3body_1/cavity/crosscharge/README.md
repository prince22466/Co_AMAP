# Shared cross inserts: a conditional count limit

**Result.** In a box of side W=k+δ, 0≤δ<1, with all k² upright units retained,
let D count 45° unit squares that each satisfy the four **signed diagonal**
conditions below at an interior support cell. Then

    D (2√2 − δ/2) ≤ 2kδ.

At δ₀=2√2/3 this gives D≤4k/5. For δ₀≤δ<1 and **only these extras**,
even the resulting optimistic counts cannot improve the pinned **Submission 9**
scalars. This is not a comparison to S13 or a general bound on tilted fillers.

## The local gain and its scope

Write r=1/√2, the L1 radius of a 45° unit square. Two adjacent inserts really
can share supports. In two rows of three uprights, use row separation 1+δ,
column pitch g=1+√2−δ and one diamond at each of the two cell centers.
Its nearest upright centers have L1 distance (g+1+δ)/2=1+r. The others
are farther; the diamond pair is g>√2 apart. The diamonds stay within the
outer upright bounding rectangle (r≤(1+g)/2 and 2r≤2+δ). Its spans are
1+2g and 2+δ. Thus **eight** units fit in (3+δ) by (2+δ) precisely for
δ≥δ₀ *with this pitch*. Touching is allowed; this is algebra, not a parsed CSV.
A positive clearance that increases the required spans cannot improve this
ideal comparison. The lower cutoff δ₀ comes from the shared pair, not from
the general counting inequality.

## Why the upright labels and budgets are valid

Use any generic translation of the unit lattice with both phases in (δ,1).
Each coordinate has exactly k markers in the box. Exclude the finitely many
phase lines putting a marker on an upright edge. Each closed upright unit then
contains exactly one marker in its interior, by its unit lengths. Since these
interiors do not overlap, all k² markers are occupied. Label their owners
(i,j), 1≤i,j≤k, in increasing x,y order. In a marker row every upright
straddles the same horizontal line. Thus their horizontal unit intervals have
disjoint interiors and are in marker order. With centers xᵢⱼ this gives

    i−½ ≤ xᵢⱼ ≤ i−½+δ,     hᵢⱼ = xᵢ₊₁,ⱼ − xᵢⱼ − 1 ≥ 0,
    sum_i hᵢⱼ = xₖⱼ − x₁ⱼ − (k−1) ≤ W−1−(k−1) = δ.

The y centers and vertical increments vᵢⱼ satisfy the transposed statements.
The index ranges are disjoint because δ<1; equivalently each such upright
contains (i−1+δ,i) × (j−1+δ,j) in its interior. Labels therefore do not depend
on the generic phases chosen. No alignment of different rows' x offsets or
different columns' y offsets has been assumed. The k rows cost at most kδ
in horizontal increments, the k columns at most kδ in vertical increments.

## Which extras are covered

A cell (i,j), 1≤i,j<k, has the four upright labels (i,j), (i+1,j), (i,j+1),
(i+1,j+1). Relative to (i+δ/2,j+δ/2), write each upright center as

    (a/2 + tₓ, b/2 + tᵧ),   a,b ∈ {−1,+1},   |tₓ|,|tᵧ| ≤ δ/2,

using its column and row signs. The offsets may differ for every corner.
The extra center in the same coordinates is (X,Y). Require at all four corners

    a(tₓ−X) + b(tᵧ−Y) ≥ r.                                  (1)

This is the signed center separation ≥1+r on normal (a,b), the correct
unnormalized support sum of an upright and a diamond. It holds in the local
pair above. **It is an assumption on the four separating directions**, not
a consequence of marker saturation. Ordinary separation could use an x or y
face at coordinate distance ≥½+r instead. Nor does avoiding all marker
rectangles force four interior supports: a wall-tangent diamond center in a
transverse gap has nearest possible rectangle L1 distance as large as
(δ−r)+δ/2 for δ≥δ₀, which is ≥r. This observation concerns markers only.
We leave wall extras, alternative support signs/axes, missing uprights,
other angles and the scalar comparison at δ<δ₀ unresolved.

From (1), −aX−bY≤δ−r for all four signs; hence |X|+|Y|≤δ−r.
Two centers assigned to the same cell would have Euclidean separation at
most their L1 separation ≤2(δ−r)<2−√2<1, impossible for unit incircles.
If an extra admits several labels, pick one; no two extras can use one cell.

## Why the sharing credit is at most Dδ/2

Adding (1) cancels X,Y; the positive and negative upright offsets telescope:

    H + V = hᵢⱼ + hᵢ,ⱼ₊₁ + vᵢⱼ + vᵢ₊₁,ⱼ ≥ 4r = 2√2.

Each edge costs at most δ, so H and V individually cost at least
B=2√2−2δ. Three cells in the same cell-row would charge distinct horizontal
edges of the same two upright rows ≥3B>2δ. A column triple is ruled out
symmetrically. If a cell had both a horizontal and a vertical neighbor,
its H would be ≤2δ−B because the horizontal neighbor uses ≥B from those two
rows. Similarly V≤2δ−B. Then H+V≤8δ−4√2<2√2, impossible. The edge-adjacency
graph on occupied cells therefore has maximum degree one.

An individual hᵢⱼ belongs only to cells (i,j) and (i,j−1) if in range;
vᵢⱼ only to (i,j) and (i−1,j). Disjoint cells in one row or column draw on
the same **budget** but never count the same **edge**. A repeated edge is
therefore credited only once, at most δ per adjacent pair, and there are at
most D/2 such pairs. Summed charges satisfy 2√2 D≤2kδ+Dδ/2 as claimed.

## Scalar replay

For n=k²+D, the necessary width increment in this regime is at least

    √2 max(2/3, 4D/(4k+D)).

For k=1…31, D≥1, n≤1000, discard increments ≥1. Each of the remaining 411
cases individually exceeds the pinned S9 side by at least 0.008975 (the
closest is n29); no monotonicity of submissions assumed. This comparison
uses the legacy table as decimals, not poses, official scores or S13 data.

From this directory run `python check.py ../../.. | cmp - receipt.json`,
passing the directory containing the pinned gaps.csv. Standard library only.
The checker verifies signs, index incidences, strict numerical inequalities
using rationals, and the S9 hash and comparisons. The geometric reasoning
and its conditional assumptions are above; this is not a placement search.
