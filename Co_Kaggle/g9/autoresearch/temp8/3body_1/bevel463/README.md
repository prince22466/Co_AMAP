# One exposed end gains 12 units, but not a better square

With W=21.955, a fixed rational tilted-row construction gives **434**
units with the end support intact and **446** after letting just the
unused extension of its last edge run above the box. One of the twelve
new units fills the rightmost stack to 21, the other eleven are phase
changes in the other lower stacks. The row counts do not change.

**No score gain.** At 446, Submission 13 already uses
21.623065212060809… . Even the family cap of 462 has an S13 at
21.947886691727405… ; n463 takes 21.967982466454154… . These are
literal pinned-v20 baseline checks. The two new counts are mathematical
constructions allowing contact, **not** submitted or parser-tested layouts.

## Reconstruct the arithmetic

Use k=21, δ=W−k, (c,s)=(851,420)/949, t=s/c, P=1/c,
h=10, and fⱼ(x)=W+ρ+(j−h)P+t(x−k). Compare ρ=0 with ρ=0.184.
The two arms have the same box, orientation, row releases and horizontal
locations. This is a finite specialization of the column-switch idea
in [Bui §3](https://arxiv.org/html/2508.04603v2#S3).

* Inclined row j between fⱼ and fⱼ₊₁ is a z×1 rectangle, long axis
  (c,s), divided into z touching unit squares; perpendicular width is
  exactly one. Its left edge extremum is x=0, bottommost corner at
  x=s on fⱼ and topmost at x=zc on fⱼ₊₁. So width is zc+s and
  y-extrema are fⱼ(s), fⱼ₊₁(zc). Use z=15 on rows 0–4, z=22 on
  rows 5–8 and z=23 on row 9. They respectively fit horizontal spans
  W−8, W−1 and W.
* For i=0,…,20, stack uprights downward from W in [i,i+1]:
  max(0,floor(W−fₕ(i+1))) units. On [W−1−i,W−i] stack upward from
  zero, floor(f_bᵢ(W−1−i)) units. Set b₀=9, b₁…b₇=5 and the rest
  zero. Each lower column is horizontally disjoint from rows j<bᵢ and
  ends below fⱼ on all later rows. Upper columns clear fₕ even at
  their right endpoints. The check also tests all overlapping pairs
  of top and bottom column intervals.
* At ρ=.184 the last train's highest point is 21.95385861…,
  below the ceiling despite f₁₀(21)=22.139. Over the rightmost column
  its bottom edge is at least f₉(W−1)=21.00163219…, allowing the new
  21st upright. Totals: 90+158+186 vs 90+170+186. The receipt gives
  each row as [j, count, horizontal slack before the bottom stacks,
  bottom clearance, top clearance], all distances exact fractions.

## Scope of the cap

Keep W and (c,s) fixed, **23 in the last train**, ρ≥0, and a complete
lower end f₀(δ)≥0. Allow any h and any nonincreasing bottom switch
counts bᵢ<h. Each row j is one straight train between the same consecutive
supports, with any horizontal placement inside [0,W−Rⱼ], Rⱼ the
number of columns with bᵢ>j. Keep the column support constraints above.
The last train spans more than W−1 so no full column can be reserved
beside it. Its highest point is at x≥23c, hence

    ρ ≤ t(k−23c) = 149520/807599 < t,
    h ≤ floor((W+ρ−t(k−δ))/P) ≤ 10.

Thus only the last upper column can have a negative nominal floor,
at worst −1. Write m=k−Rⱼ. The row count is at most
floor((m+δ−s)/c)=m+floor(δP−t+m(P−1))≤m+2.
Pair the upper column k−1−i with bottom i. Before replacing negative
upper counts by zero, their floor arguments sum to

    k−h+bᵢ + δ−t(1−δ) − (h−bᵢ)(P−1) < k−h+bᵢ+1.

Their integer floors therefore sum to at most k−h+bᵢ. Add the single
possible clipping credit across all columns. Since ΣRⱼ=Σbᵢ, the
total is at most k²+2h+1≤462. This does not cover shorter last trains,
different bearings, clipping both ends, or other bank geometries.

**Replay** from this folder: `python check.py | cmp - receipt.json`.
Optional literal baseline recheck only:
`PYTHONPATH=../../../local_replay python scalar.py ../../../s13.csv | cmp - sides.json`.
No candidate poses, optimizer, or external layouts are used.
