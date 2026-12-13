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

2. **Pair costs.** Two diamonds must have X=|ΔU|≥2d because their
maximum |ΔV|≤2(δ+1−2d)<2d. Write D=1+d, R=δ+1−2d, C=4d−2δ.
The mixed-pair SAT conditions are X≥D or |ΔV|≥D or
**X+|ΔV|≥1+2d**. The second is impossible because δ+R<D.
For the third, write P=|Uₐ−Gᵢ| for the upright. In all cases this
route forces X≥C+P. Without a recess bonus it forces the stronger
X≥1+3d−2δ+P≥2d. With a recess bonus write Q=dist(Uᵦ,G) for the
diamond; the condition is then X≥C+P+Q. The two gap indices must
differ (otherwise X≤P+Q); hence also X≥2−P−Q. Averaging gives
X≥1+C/2≥2d. Thus every mixed pair pays 2d or more. The case X≥D
may provide extra slack, but **not every mixed pair individually
pays D**.

3. **Runs.** Sort by U. Uprights occur in increasing index order.
There must be a diamond since N>k. Between consecutive diamonds,
r intervening uprights must pay separation ≥2d(r+1):

   * r=0 follows from the diamond pair bound.
   * r=1 pays ≥2d at each end.
   * r=2: if at least one endpoint takes X≥D, the total is at least
     D+2d+2−δ≥6d, since one coordinate between the uprights advances
     ≥1 and the other ≥1−δ. Otherwise each mixed pair pays C plus its
     upright's offset P or P′; the internal advance in U is at least
     2−P−P′, so the total is at least 2C+2≥6d.
   * r≥3: for each endpoint X−P≥D−δ, using either X≥D and P≤δ,
     or X≥C+P and C≥D−δ. The index span is at least r−1, so total
     separation is at least 2D+2(r−1−δ)≥2d(r+1).

   From either end, r=0 uprights cost at least 2d to the first
   diamond center. If r≥1, the last upright has center
   Uₐ≥2r−1+|Vₐ| in the end's inward coordinates. The X≥D route
   yields Uᵦ≥2r+d. The axial route yields
   Uᵦ≥Uₐ+1+2d−|Vₐ|−R≥2r+2d−R≥2r+d. Relative to 2d(r+1)
   the largest saving is 3d−2, at r=1. Summing from both walls gives
   2W≥2d(N+1)−2(3d−2)=4+2d(N−2), as claimed.

**Correction:** An earlier proof used 2+d rather than 1+2d for
the last mixed SAT condition. The corrected argument above charges
some mixed gaps across a whole run instead. The attained layouts,
scope, width threshold, and score status are unchanged.

**Replay.** Run `python check.py | cmp - receipt.json` here. Optional
`python check.py ../../.. | cmp - receipt.json` also verifies the pinned
n67 inventory and n202 incumbent receipts in the research checkout.
The checker tests algebraic endpoint signs and scalar provenance only;
it does not fit, generate or evaluate poses.
