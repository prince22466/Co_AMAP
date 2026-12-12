# The freed shoulder does not pay for itself (85)

**Scope.** In [0,W]² place unit upright caps at SW and NE. A NW staircase
consists of the 36 unit grid cells whose inward integer far-corner indices
i,j≥1 (from the west and north walls) satisfy i+j≤9. Make the same SE
staircase from the east and south walls. Remove **any subset** of the
eight SE tips i+j=9. All remaining occupants are unit squares at 45°
(diamonds), with arbitrary centers. Tangencies allowed. This also covers
the reflected version. It does NOT allow changing both banks, removing
deeper cells, moving the caps or freely turning the replacements.

**Claim.** With d=1/√2, at most 84 seats for W<9+(5d−2)/2 ≈9.767767.
This includes the complete n85 improvement range against the rounded
scalar reference W=9.742640687119295. This is not a general n85 result.

**Why this shape.** A 2+d quincunx and a 7+d staircase packing of 52,
put diagonally at offset (2,2), can be flanked by two 2×7 upright banks
in a 9+d square. The arithmetic 5+52+28=85 ignores the overlap between
the two inner caps. The other upright NW and SE cells form the two T8
banks above. The proposal removes both inner caps and rebuilds the whole
train, including any number of extra side tips paid for in the count.
It has conditional direct value >.0035 even at W=9.710 with a factor
1+10^-7 guard. The claim rules out that payment, not just that placement.

**Control.** At W=9.710 take no deletions and ten diamonds centered at
x=y=1+d/2+jd for j=0,…,9. Their extrema in each Cartesian direction
are center ±d, while x+y and x−y also have half-extent d. Thus they
fit the walls, clear the caps (2+d≤x+y≤2W−2−d), clear both banks
(|x−y|≤d over the diamonds, while every bank point has |x−y|≥W−9)
and clear each other by x+y spacing 2d. The banks and caps are pairwise
interior-disjoint upright cells. That makes 36+36+2+10=84, worse than
the n84 reference 9.697934799014925. No score gain, pose or fit.

## Charging each deletion to the gaps it shortens

Take W=9+h, d≤h<(5d−2)/2. Any smaller feasible side can first expand
to 9+d: keep SW and diamonds stationary, translate NW up, SE right and
NE northeast with the walls. Within the old box each shifted bank is
a subset of its original occupied cells because only outer tips were
deleted. Thus restricting h from below loses nothing for the upper bound.

1. For a diamond center let U=x+y, V=x−y. Two diamonds require
   max(|ΔU|,|ΔV|)≥2d. The SW cap requires U≥2+d, x≥1+d or y≥1+d
   by the four normal tests. Since x,y≥d even the latter two require
   U≥1+2d. Similarly U≤2W−1−2d at NE.

2. A filled SE tip (X,Y) includes its southeast rectangle all the way
   to the walls. It excludes the diamond unless x≤X−d, y≥Y+d or
   V≤X−Y−d. Equivalently,
   V≤X−Y−d+(|U−X−Y|−d)₊. This is exact for that quadrant: an axis or
   the V normal can separate; the other diagonal cannot cut off a
   southeast quadrant. NW gives the corresponding bound on −V.
   The NW tip sums form P={2+h+2j: j=0,…,7}, with X−Y=−h.
   The retained SE rank seven has Q={1+h+2j: j=0,…,8}, with X−Y=h+1;
   the first and last are virtual tips on y=0 and x=W, already cleared
   by the wall bounds. Thus

       −V ≤ h−d   + (dist(U,P)−d)₊
        V ≤ h+1−d + (dist(U,Q)−d)₊.

   Each retained SE rank-eight tip additionally gives the upper bound
   with h instead of h+1 and distance to that particular p in P.

3. Throughout the possible U interval, both distances are ≤1. Hence
   −V≤h+1−2d and V≤h+2−2d. For any gap |ΔU|<2d, call the endpoints
   A,B in order of increasing V. We require V_B−V_A≥2d. The sum of
   their deficits from the two extreme bounds is therefore at most
   e=2h+3−6d, with 0<e<1−d. In particular both distance bonuses must
   be positive, and the deficits bound
   (1−dist(U_A,P))+(1−dist(U_B,Q))≤e. Thus A and B have total U
   distance ≤e to midpoints of the respective tip intervals (A's
   possible U outside the end P tips is within h+1−2d<d of a tip).
   Midpoints of Q are exactly P, one unit from the nearest midpoint
   of P. So the short gap is ≥1−e, saving at most
   b=2d−1+e<d relative to 2d.

4. Every such B is within e of a **deleted** p: if retained that tip
   enforces V_B≤h−d, whereas V_B≥h+2−2d−e>h−d. Only one B can use a
   given p, since its U interval has width 2e<2d and its V interval
   has width e<2d. Sorting diamonds by U, each B can participate in
   at most two short consecutive gaps. If m tips were deleted, at
   most 2m such gaps are possible.

5. Let a count endpoint exceptions, U_min<2+d or U_max>2W−2−d.
   Each exception gains at most 1−d in span but **loses** a possible
   short gap. Indeed at SW it needs |V|>d by the cap condition. Its
   distance to the first p is ≤h+1−2d<d. NW and an intact SE tip would
   give |V|≤h−d, so the first SE tip must be missing. Any B assigned
   there has U≤2+h+e, at most 1+h+e−2d<1−e above the absolute minimum
   1+2d. Thus it has no earlier neighbor. If no B is assigned, both
   incidences are lost. At NE the last p gives the identical argument.
   The two terminal p are distinct. There are ≤2m−a short gaps.

6. To reach 85 requires 11+m diamonds. Their span minus the available
   span is at least

       2d(10+m)−(2m−a)b − [2W−4−2d+a(1−d)]
       = 22d−2W+4 + m(2d−2b) + a(b−1+d) > 0.

   Indeed b≥2−2d>1−d, b<d; even at the upper endpoint the first term
   is 17d−12>0. This contradiction includes all 256 one-sided masks.
