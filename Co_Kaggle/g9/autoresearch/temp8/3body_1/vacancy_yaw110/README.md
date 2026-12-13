# A finite-angle gate for m(m−1) squares

**For 110 squares, a layout beating S13 must include at least one tile
more than 0.93° from upright** (modulo 90°). The angles may vary in size
and sign. This is not a claim that larger tilts work, or an improvement.
No target poses, candidate generator, solver, or external data were used.

Let m≥4, n=m(m−1), W<m. Suppose each signed angle α relative to the
nearest upright orientation satisfies |α|≤t radians. Write e=t+t²/2,
b=1−e and R=me. If R≤3/5 then

    m−W ≤ (m+1)e t.

In particular fixed transverse slides cannot survive as t→0; even
first-order shortening in t is impossible. The geometry is not assumed
to begin on a grid.

## 1. Recover the vacancy permutation

Let c=cos α, s=|sin α| for one tile. Its central vertical chords on an
open band of width c−s have length 1/c≥1, by intersecting the two
opposite sloped edges. The same holds horizontally. Since c−s≥b, put
an open band of width b about every center on each axis. At most m−1
bands on the same axis can share a point: m chords with disjoint
interiors would need W≥m. Greedy interval coloring in left-end order
(reuse a track at a touching endpoint) therefore needs ≤m−1 tracks.
Because (m+1)b>m, each track has ≤m intervals, so every track has
exactly m. Sort them from j=0 to m−1.

On the y axis the jth center is at least 1/2+jb and at most
W−1/2−(m−1−j)b. Thus its offset from j+1/2 is in
[−je,(m−1−j)e], independently of track. Likewise for x. Two cells
with identical ranks on **both** axes would have center distance
≤√2(m−1)e<1, impossible by their unit incircles. Each of the m rows
and columns has m−1 distinct occupied cells. The missing column p(j)
per row is a permutation; write q for its inverse.

## 2. A forced path between walls

Choose consecutive rows j,j+1. Reflect horizontally if needed to
ensure p(j)<p(j+1). Between these two column indices, q goes from j
to j+1, so some i has q(i)≤j<q(i+1). The pair at (i,j+1),(i+1,j)
is occupied. It joins complete row chains from the left and right
walls, and also complete column chains from the top and bottom, since
each of the four chains ends before its hole.

Choose a separating axis of that pair, always a normal of one member
by convex polygon separation. If vertical-type, transpose the frame
and take the column chains instead of the row chains. Reflections and
transposition only change the sign convention for α. The chosen path
now has one tile per column, m−2 ordinary within-row steps and one
corner step with a horizontal-type separating axis.

Consecutive x gaps are between 1−R and 1+R by the offset bounds.
Within-row y gaps have magnitude ≤R. No vertical-type axis separates
an ordinary step: projection magnitude ≤R+(1+R)t<1 (t≤3/20).
All chosen normals can point right and have positive separation, since
even on the corner step |Δy|≤1+R and projection cannot be ≤−1.

## 3. Sum support charges and transverse motion

In path order put aᵢ=sin αᵢ. Let V be the total variation of
(0,a₁,…,aₘ,0), and A=max |aᵢ|. For a neighboring pair with angular
difference Δ the required separation on either member's face is

    (1+cos Δ+|sin Δ|)/2 ≥ 1 + b |aᵢ₊₁−aᵢ|/2.

Indeed cos Δ+|sin Δ|−1=|sin Δ|(1−tan(|Δ|/2)), and
|sin Δ|≥cos(t)|aᵢ₊₁−aᵢ| by the half-angle identities. The product
factor is at least cos t−sin t≥b. The same comparison against angle
zero gives the wall half-width ≥1/2+b|aᵢ|/2, including the cosine
defect.

For step i let uᵢ equal aᵢ or aᵢ₊₁ according to the owner of the
chosen normal. Its projected displacement is at most Δx+uᵢΔy since
Δx>0. Summing and adding wall supports yields

    W ≥ m + bV/2 − Σ uᵢΔyᵢ.

Split y into nominal row center and offset. The nominal jump costs
at most A once. All offsets on these two rows lie in a **common**
interval of length R, by §1. Subtract its midpoint. Summation by parts
bounds the remaining cost by R/2 times the variation of
(0,u₁,…,uₘ₋₁,0). Owner indices are nondecreasing (i or i+1), so
this variation is at most V. Finally b>R, V≥2A and A≤t, giving
W≥m+(b−R)V/2−A≥m−(m+1)e t as asserted.

## Rational checks

For 0.93° use t=341/21000 (π<22/7). The maximum width saving is
4923453821/1543500000000. Therefore W≥10.996810201606, above the
archived literal v20 n110 side 10.996783396631601636… by >0.00002680.
Three additional **scalar-context only** examples, using the binary64
S13 span table plus 1e−12 rather than a new parser verification:

| n | folded ceiling | width floor | S13 span |
|---:|---:|---:|---:|
| 90 | 1.32° | 9.994089544814 | 9.994038766583 |
| 132 | 2.43° | 11.976101147304 | 11.976048383603 |
| 156 | 2.29° | 12.977170307372 | 12.977053087495 |

Run `python check.py | cmp - receipt.json` for arithmetic alone, or
`python check.py ../../.. | cmp - receipt.json` to also pin
`research_astra_construction/channels111/final/s13.json` and
`s13_scalar_spans_only.csv` in the research checkout.
