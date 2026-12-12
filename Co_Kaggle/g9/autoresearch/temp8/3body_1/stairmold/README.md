# A sharp stop rule for the open staircase channel

**At n202, this construction needs side at least 14.7279220613.**
Submission 13 already uses 14.7243727091. No score offer. This is a
count bound for one two-bearing family, not a bound for unrestricted
n202. It uses neither a frozen centerline nor straightened stair faces.

Let d = 1/√2, W = k + δ, k an integer ≥2 and d ≤ δ ≤ (1+d)/2.
In [0,W]² fix two opposite staircases of upright units. The NW bank is
the union of [i−1,i] × [i+δ,W], i=1,…,k−1, and the SE bank its reflection
across x=y. Together they contain k(k−1) tiles. Each additional unit is
upright or a 45° diamond, with **arbitrary centers and any order**.
Touching is allowed. No other material or endpoint is fixed.

For N>k additional units, feasibility is equivalent to

    W ≥ 2 + d(N−2).

**Attainment.** Set an upright at each empty corner, then fit N−2
centered diamonds between them. In U=x+y, V=y−x, the first diamond
center is at U=2+d, V=0 and the pitch is 2d. The inequality is exactly
what the last cap requires. Diamonds stay in |V|≤d≤δ and clear the walls.
At k=14, N=20 the threshold W=2+18d lies in the stated δ range, giving
182+20=202. In the owned n67 mold (k=8,W=8+d), both 9 diamonds plus
two caps and 11 diamonds without caps fit; the latter needs only W≥12d
for wall clearance. These are geometric identities, not new CSVs.

## Why moving the occupants off the diagonal cannot do better

1. **Actual recesses.** Write Gᵢ=2i+1+δ, i=0,…,k−1. For an upright with
lower-left (a,b), SE forces a≤floor(b)+δ and NW forces b≤floor(a)+δ
(the outermost bounds are walls). Hence a,b are both in [i,i+δ] for
the same i. Only one upright can use i. Its center satisfies
|V|≤δ−|U−Gᵢ|. At each U the free region satisfies
|V|≤δ+dist(U,{δ+2j: j=0,…,k}); each step edge has slope ±1 in
these coordinates, and the two virtual end tips are supplied by the
walls or a tighter wall bound. A diamond is a box of half-width d
in both U and V. Its center has 2d≤U≤2W−2d, between the virtual
tips. Taking the smallest clearance over [U−d,U+d] gives

       |V| ≤ δ−d + max(0,1−d−dist(U,G)).

2. **Pair costs.** Two diamonds need center separation X=|ΔU|≥2d
since their maximum |ΔV|≤2(δ+1−2d)<2d. For a mixed pair the
separating axes require X≥1+d or |ΔV|≥1+d or X+|ΔV|≥2+d.
The middle choice is impossible since |ΔV|≤2δ+1−2d<1+d.
In the last choice the baseline part of the diamond bound gives
X≥2+2d−2δ≥1+d when there is no recess bonus. With a bonus let
q=|Uₐ−Gᵢ|+dist(Uᵦ,G), with a upright, b diamond. The inequalities
give X≥1+3d−2δ+q≥2d+q. Thus the nearest gap cannot be i
(which would give X≤q). Distinct gaps give X≥2−q. Adding yields
X≥1+d again.

3. **Runs.** Sort by U. Uprights occur in increasing index order.
There must be a diamond since N>k. Between consecutive diamonds:

   | Intervening uprights r | Lower bound on diamond separation | Why it is ≥2d(r+1) |
   |---|---|---|
   | 0 | 2d | Diamond pair |
   | 1 | 2(1+d) | d≤1 |
   | 2 | 2(1+d)+2−δ | One coordinate advances ≥1, the other ≥1−δ; δ≤4−4d |
   | ≥3 | 2(1+d)+2(r−1−δ) | The index span is ≥r−1; δ≤3(1−d)≤r(1−d) |

   From either end, r=0 uprights cost at least 2d to the first
   diamond center. If r≥1, the last upright center is at least 2r−1
   from the corner in U, so the cost is ≥2r+d. Relative to 2d(r+1)
   the largest saving is 3d−2, at r=1. Summing from both walls gives
   2W≥2d(N+1)−2(3d−2)=4+2d(N−2), as claimed.

**Replay.** Run `python check.py | cmp - receipt.json` here. Optional
`python check.py ../../.. | cmp - receipt.json` also verifies the pinned
n67 inventory and n202 incumbent receipts in the research checkout.
The checker tests algebraic endpoint signs and scalar provenance only;
it does not fit, generate or evaluate poses.
