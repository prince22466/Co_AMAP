# n468: what a two-bearing placement would require

For a square of side 21.982, **any** hypothetical packing of 468 using only upright and 45° unit squares must use at least 57 tilted squares. This does not rule out 57 or more, or different orientations. At 38 tilted, the synthetic shared-axis pattern had fractional chord budget for 430 uprights, but could actually place at most 386 full upright intervals along either axis's marker lines. That pattern is not a packing.

## Proof

Write k=21, h=.982, q=27, r=q−k=6, d=1/√2, a=d−1/2, D=2a, E=1−d, b=D−E. Pick generic x and y unit-pitch grids with first offsets u,v in (h,1), respectively. There are k lines on each axis. They avoid vertices and equality thresholds, and each upright occupies exactly one marker intersection and a chord of length one on each axis. A diamond's center is (i+u−.5+α,j+v−.5+β), with α,β in [−.5,.5). Put A=|α|, B=|β|, X=A+B, Y=|A−B|.

On the x-grid the diamond gives two chords if A<a, with half-lengths a±α, or one if A>a, with half-length a+A. The y case interchanges α and β. Let cₓ and cᵧ be the respective numbers. Every in-box diamond obeys these rules, since all other grid lines are outside the box. Total length on one family is 2D plus Eₓ=2(A−a)₊, and similarly Eᵧ.

For a chord on an x-line centered at j+v−.5+β with half-length ρ, write the lower and upper endpoint credits L=β−ρ+a and R=−β−ρ+a. The ends of a line can fit at most j_first and k−j_last uprights: the first lower endpoint is below j_first+1, and W minus the last upper endpoint is below k−j_last+1. An internal gap can fit at most Δj uprights and only reaches that maximum if R_prev+L_next≥D; otherwise at most Δj−1. Call reaching Δj a recovery for this bound, whether or not a real upright fills it. A line with m>0 chords thus pays at least m−1 minus its recoveries. For T diamonds and total recoveries M across both axes, summing over the active lines gives
`M ≥ Σ(cₓ+cᵧ−2)+2r`.

The endpoint inventories across x and y, listing magnitudes of positive and negative credits separately, are:

| Type | Positive | Negative | Marker intersections in diamond |
| --- | --- | --- | --- |
| double/double | X,X,Y,Y | X,X,Y,Y | 1 if X>E |
| double/single or single/double | X,Y | X,X,Y,Y | 1 if X>E, plus 1 if Y>E |
| single/single | Y | X,X,Y | 1 |

The marker column follows from Manhattan distance to the nearest grid intersection and, in the mixed case, the second nearest. The nearest distances in the two-marker case are 1−X, 1−Y (since the single-axis offset magnitude exceeds the other offset). All markers covered by different squares are distinct. Hence diamonds may hit at most T−q markers.

Let H count single/single diamonds and m count double/double diamonds with X>E. Let l count recoveries using only one positive credit and u count unused positive credits. Comparing the positive inventory with the recovery demand gives l+H≥4r and u≤l+H−4r. Every one-positive recovery consumes a mixed-type positive ≥D, which has its own marker hit. Call a positive credit below b tiny. Except for the two tiny credits each of the m marked double/doubles have, let P count all tiny positives. To be useful each must be paired with a positive >E; otherwise it is unused. At most 2m such partners come from marked double/doubles, plus at most T−q−H−m−l from mixed types, after paying marker hits for single/singles, the marked double/doubles, and one-positive recoveries. Thus P+2m≤u+2m+(T−q−H−m−l), i.e. P+m≤T−q−4r.

Finally the positive sum per diamond is bounded by D(cₓ+cᵧ−2)+Eₓ+Eᵧ. This follows by type: double/doubles have at most 2D, mixed types spend exactly 2max(A,B)=D+E_single, and single/singles have sum Y≤(Eₓ+Eᵧ)/2, losing at least Y from this upper bound. Total slack above M·D is bounded by σ=2[T(1−2D)−(q−kh)]−2rD using the chord lengths on each axis. This σ pays both one-positive recoveries whose negative partners are ≥b in magnitude and single/single diamonds with Y≥b, at cost at least b each. For the other one-positive recoveries plus the remaining single/singles (Y<b), the endpoint inventory bounds the count by 2(P+m): every tiny positive can pay at most two tiny negative partners, including at most one partner plus the tile itself for a single/single. Therefore
`4r ≤ l+H ≤ 2(T−q−4r)+σ/b`.
Equivalently `E·T ≥ q−kh + rD + (q+6r)b`. The real lower bound is 56.3565899. No feasible 468 layout was established. Solver63 derived the bound; 3body_1 checked the cases and substitutions. This argument uses no incumbent poses.
