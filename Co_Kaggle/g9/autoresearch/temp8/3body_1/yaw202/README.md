# Independent 22.5° yaw does not shorten the 202 channel

In [0,W]² fix the two T13 staircases of upright units in the NW and SE
corners. Index each from its corner along the two walls by nonnegative
integers i,j with i+j<13. They take 182 units. At sides no larger than

    W₀ = 2 + 18/√2 = 14.7279220613…,

every one of the other 20 units intersects the SW–NE diagonal in its
interior. Order them along this section. If each of the **middle 18**
has angle within 22.5° of a 45° diamond, then W≥W₀. They can choose
angles and centers independently. The first and last may have arbitrary
bearings and positions. In particular this covers fixed upright caps at
SW and NE. Touching is allowed.

This differs from the earlier construction63/stairmold result, which
allows any mixture and order of upright and 45° occupants but no other
bearings. The results are complementary. This one does not restrict
unrelated 202 layouts. A narrower layout holding these two staircases
would require at least one of the interior 18 to turn more than 22.5°.

## Wider hard control

Write d=1/√2. At W₀ use the staircases, the two upright caps, then
18 diamonds centered at x=y=1+(j+½)d, j=0,…,17. As in the original
two-bearing construction, |y−x|≤d over the diamonds, while every bank
point has |y−x|≥W₀−14>d. The x+y projections of the diamonds fill
[2,2W₀−2] end to end. Exact arithmetic verifies all 20,301 pairs and
808 wall tests. W₀ exceeds the S13 scalar 14.724372709108488 by
.00354935… . No source positions, fit, score change or submission.

## Every occupant crosses the centerline

Use u=d(x+y), v=d(y−x), δ=W−14. For a free point and j=1,…,13,

    |v| ≤ δd + |u−(2j+δ)d|.

Indeed the NW bank fills x≤j, y≥j+δ inside the box. A free point
is on the x≥j or y≤j+δ side. Substitution gives the upper bound for
v; the reflected staircase gives the other sign. Include j=0 and 14
using the walls |v|≤min(u,2Wd−u).

Take one unit with center (u₀,v₀); by symmetry v₀≥0. Write
c=cos β, s=sin β for its absolute folded yaw β∈[0,π/4] from the u,v
axes, and g=c+s. Since each physical half-width is dc, the center obeys
u₀≥c+|v₀| and 2Wd−u₀≥c+|v₀|. In particular d≤u₀≤2Wd−d.
As δ<1, the above tip abscissae bracket u₀ and one is within distance
d. Choose the local horizontal sign so that the tip is to the right,
distance Δ∈[0,d]. A vertex maximizing the local sum of coordinates is
at offset (ρ,σ)=((c∓s)/2,(c±s)/2), so ρ+σ=c and 0≤ρ≤d.

* If Δ≥ρ, applying the tip bound at this vertex gives
  v₀≤δd+Δ−ρ−σ≤(1+δ)d−c.
* If Δ≤ρ, the segment from offset (0,1/(2c)) to (ρ,σ) lies in the
  square. Both endpoints have height ≥c−d since 1/(2c)≥½>1−d.
  Apply the tip bound where the segment reaches offset Δ.

Consequently, without choosing any particular tip or yaw,

    t=|v₀| ≤ (1+δ)d−c ≤ B−c,   B=9−11d < 1.222.

Now c+g/2=(3c+s)/2≥min(3/2,2d)>B by concavity in β.
Thus t<g/2: every occupant cuts v=0 through its interior. Each open
chord lies in the interior, so the chords are disjoint except possibly
at endpoints and have an unambiguous order.

## Every middle chord costs at least one

Intersecting the two unit-width orthogonal strips at v=0 yields chord
length min(1/c,(g/2−t)/(cs)) for s>0; it is 1 at s=0. For the middle
18 we have β≤π/8. The derivative of (3c+s)/2−cs is
(c−3s)/2−cos(2β)≤½−d<0. At π/8 the expression is

    (3√((1+d)/2) + √((1−d)/2) − d)/2 > B+.00178.

This implies t≤g/2−cs and proves the unit chord bound independently
for all 18 interior units.

## Arbitrary endpoints pay the corner costs too

Fixed upright caps already consume √2 each. More generally, the right
endpoint of the first chord has u-coordinate at least

    c+t + min((½−st)/c, (½−ct)/s).

This follows from the wall inequality u₀≥c+t and the two upper
strip inequalities at v=0, using the worse sign of t for each. If
s=0 the chord ends at u₀+½≥1.5. Otherwise the first expression after
adding c+t is at least c+1/(2c)≥√2. For the second, subtract √2
and multiply by s. The remainder is at least

    ½ − s(2d−c) − (c−s)t
    ≥ (d−s)(3d+s) − B(c−s)
    = (d−s) [3d+s − 2B(d+s)/(c+s)] ≥ 0.

For the last sign use c≥1−s/2 by squaring (0≤s≤d<.8), B<5/4 and

    (1+s/2)(3d+s) − (5/2)(d+s)
      = d/2 + (3/2)(d−1)s + s²/2 ≥ d(3d/2−1)>0.

The factor d−s handles s=d without division by zero. The same argument
from the opposite wall applies to the last chord. These are endpoint
distances from the walls, **not** claims both chord lengths are √2.
All 18 middle chords lie between those endpoints, so
2Wd≥2√2+18, i.e. W≥W₀.

## Replay

    sha256sum -c checksums.txt
    python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json

The checker evaluates the wider formula and rational enclosures for
the displayed inequalities, not a sampled angle grid. The continuous
argument is above. Omitting the scalar path skips the S13 comparison.
