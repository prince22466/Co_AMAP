# Why one turning bridge fits but two do not (local arithmetic note, n19)

No poses read, numerical search, CSV generation, v20 run or score offer.
Derived from the two-lane formulas in
`research_astra_construction/switch68/sealed/README.md` and `proof.py`,
specializing the two switches to a shorter (k=4) mold, then allowing
a different bearing on each arm. Not the earlier 12+7 perimeter idea.
The scalar in gaps.csv (SHA256
728ec909e4bae01e0cf3c87982761213231df6bfcfcc825db0701316ea3a4ff5)
is 4.885618083..., so 4.875 *would* save about .00244.

## Fixed room and exact full-count equality

Write d=1/√2, S=Wd, s=d(x+y), t=d(y−x) for the box [0,W]².
Each stair Tm consists of the upright units ending at integer inward
coordinates (i,j) with i,j≥1 and i+j≤m+1. Keep T2 in NW, T3 in SE,
one upright at SW and one at NE: 11 fixed. Reflect s ↦ 2S−s to exchange
ends; the fixed union is unchanged. The T2 inward tips are
(S±d,T), T=S−3d. T3 inward tips are (S−2d,−T+d), (S,−T+d), (S+2d,−T+d).

For W₀=3+4√2/3, hence T=4/3, take four more units aligned in s,t:
L=(2d+1/2,d−5/6), A=(d+7/6,d+1/6), B=(2d+3/2,−1/6),
D=(2d+3/2,5/6), and their reflected copies. This gives all 19.
Within the four, L/A and B/D have unit t pitch; the two columns
separate in s. The closest reflected s pitch is 2d−1/3>1. Wall
clearances follow from s−|t|≥1 and 2S−s−|t|≥1. L seats on
the SW cap in s, A clears it in physical y, B and D clear it in s;
the far cap is remote. L and D clear the lower and upper stair tips
respectively in t. A clears both stairs in physical x or y. B clears
the bottom row by y and the remaining T3 material by x, meeting
s_B−t_B+1=2S−4d; its t is below T2. Tangencies allowed. This
analytical baseline is not a scored reparse or an optimality claim.

## One arm at W=39/8

Rotate all four s,t squares by φ, with c=cosφ=399/401, z=sinφ=40/401.
Write u=cs+zt, v=−zs+ct. The following decimal constants are exact:

| Tile | s | t |
| --- | ---: | ---: |
| L | 1.9294 | −.123 |
| A | 1.877 | .879 |
| B | 2.939 | −.164 |
| D | 2.89 | .837 |

The old edge clearance is replaced by **tip-to-turned-face** clearance
at B. For the unturned co-linear L–B / B–D assignments the available
end register falls short by 3d(W₀−W)>.0225: s_B≥2d+1.5,
t_B≤T−1.5, but the original T3 edge requires s_B−t_B+1≤2S−4d. Check the real turned
arm by the following direct inequalities (0.707106<d<0.707107 suffices):

* Both wall tests s−|t|≥c and 2S−s−|t|≥c pass; minimum left
  side minus c exceeds .002. All four have 2dc+1/2<u<c(2S−2d)−1/2
  (SW/NE caps), minimum clearance >.00034.
* u_B−u_L>1.00047, u_D−u_A>1.003, v_A−v_L>1.002,
  v_D−v_B>1.0008, v_A−v_B>1.14, u_D−u_L>1.05.
* For L against the leftmost T3 tip, v_L−v_tip>.5035. For B against
  the central T3 tip, v_B−v_tip>.5031. The bottom row is below B
  and D by physical y, all remaining T3 units other than the stated
  B contact are clear by x. A stays left of the entire T3.
* D against the left T2 tip has v_tip−v_D>.5013. Its reflected
  tip's tile centered at (S+d,T+d) clears D in u by more than
  1/2+dc; the NW corner tile clears in v by more than 1/2+dc.
  L,A,B are all below T2 in physical y.

After reflecting the arm, the two tilted D tiles have projected s gap >.019 beyond c+z, and
D versus reflected B clears in D's v by more than the joint support
(1+cos(2φ)+sin(2φ))/2. All mirror pairs involving L or A are
remote. B and reflected B overlap: the s projection deficit
c+z−2(S−s_B) is about .0785. This projection deficit is not a
minimum-translation distance. The combined 19-tile arrangement is not a solution.

## Why independent arm angles cannot close this branch

Allow separate φ and φ′ in their respective local coordinates, each
|φ|≤.2 radians, and allow arbitrary translations with each B in
2.75≤s≤3.10, −.25≤t≤0. Within a given arm retain the SW cap/L
and L/B longitudinal u separations and the B/D and D/T2 transverse
v separations. They imply

    u_B ≥ 2dc+1.5,   v_B ≤ −z(S−d)+cT−1.5.

For B versus the central T3 tile centered at (S,−T), axes are u,v,x,y.
The center is to B's right and below it in s,t. Its difference in u
is positive even in the worst case, since (S−3.10)cos(.2)>.2T;
the v difference is negative. In physical x it is to the right;
y separation would require s+t≥4d+c, impossible. The x route needs
s−t+c≤2S−4d. But s−t=(c−z)u−(z+c)v, so substitution requires
T(2c²+1)≥4c. For d≤c≤1 the quotient 4c/(2c²+1)≥4/3>T.
The u route would need (c−z)T≥2, impossible since √2 T=1.875.
That leaves v. Between the T3 and T2 tips one now needs

    (2W−7)dc + dz ≥ 2.

Thus z≥2√2−2.75>.07842, on *both* arms. The longitudinal projection
from B to its opposite B′ is at most

    c(2S−s−s′)+z(t′−t)
    ≤ 2c(S−2d)−1.5−1.5c/c′+(z+cz′/c′)t′
    ≤ 2(S−2d)−3 < 1.066.

It is positive throughout this smaller domain. The corresponding lower
requirement (1+cos(φ+φ′)+sin(φ+φ′))/2 is >1.071 by
.15684<φ+φ′≤.4 and monotonicity on [0,π/4] (use sin x≥x−x³/6
and cos x≥1−x²/2 at .15684). The same holds for
the other arm's u test. Either transverse projection is at most
.2·1.395+.25<1, also insufficient. All four candidate axes fail.

Only these arms, retained rails, angle and center ranges, and fixed
room are covered. Independent turns *within* an arm and altered stairs
are outside this result. No such test was attempted.
