# Continuous bound on parallel straight rows

The earlier screen sampled angles and row phases. This closes both gaps
for the specific family where every tile has the same bearing and centers
lie on parallel straight rows at least one unit apart, with arbitrary
longitudinal positions. It does not bound mixed orientations or rows
closer than one unit whose tiles are separated longitudinally instead.

For angle θ in [0, π/4], set c=cos θ, s=sin θ and b=(L−c−s)/2.
For a row with k+1 squares the allowable row-center positions must fit
the two end squares' span: the segment center fits in a rectangle
with half widths b−kc/2 and b−ks/2 if both are nonnegative. Projection
onto its row-normal gives the complete interval
|v| ≤ b(c+s)−kcs. Thus row capacity is a nonincreasing function of |v|.
Rows can be pushed toward the center on each side and any oversized
central gap closed without lowering a capacity. A unit-spaced family with
one unrestricted common phase therefore achieves the maximum.
Enumerate every phase where a row crosses one of those closed intervals.

For an angular interval with half-width d, rotate any solution to the
midpoint and enlarge the container to L(cos d+sin d), preserving its
row structure. The midpoint maximum bounds the full interval. Refine
potentially improving intervals; include small outward floating-point
guards and use slightly tighter, padded witnesses. All three brackets
closed; all witnesses passed the three v20 parser routes.

| Target side | Required target count | Maximum in this family |
| ---: | ---: | ---: |
| 15.96288 | 246 | 236 |
| 15.9828358 | 250 | 236 |
| 17.9844 | 318 | 302 |

Grid-transition controls yield 5 at 2.999 and 9 at 3.00001.
The bound at the n=318 headroom target is below the existing S13 count
there, so skip any denser angle/phase sweep of this family. No full-size
offer and no score change.

With the same module paths as sliding.py:

    python lattice/row_bound.py lattice/row_bound_receipt.json
