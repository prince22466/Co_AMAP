# The slot release buys two seats, not a centered fifth

**At side 4.660 the matched synthetic count rises from 14 to 16.**
Both arms keep the same 12 upright units, four possible cardinal rays
and prescribed angles. The held arm's 14 is **not** an unrestricted
upper bound. Independently, with these same 12 uprights, a unit exactly
at the box center cannot coexist with even one more free unit. Thus
the proposed centered 12+5 mechanism fails. This does **not** exclude
an off-center fifth square or another n17 packing.

Use the box [−H,H]², H=2.33. In each corner put three upright units
with center distances (.5,.5), (.5,1.5), (1.5,.5) from the two walls.
The free cross consists of [−a,a]², a=H−1=1.33, plus four slots:
for example, x>a permits only |y|≤b=H−2=.33.

## Matched hard control

One optional unit per cardinal ray. On ±x its first edge direction is
(4/5,3/5); on ±y use (4/5,−3/5). Each has Cartesian half-span .70.

* Held inside the central square, each center radius is ≤.63. Two
  perpendicular rays would project their center difference onto any
  candidate separating axis by at most 1.4×.63=.882, less than the
  required support sum ≥1. So at most two can be selected. The two
  opposite x seats at radius .63 fit with pair projection 1.008.
* Release the artificial inner boundary, not the actual walls. Set
  all four radii to .93. Each outward tip protrudes .30. At x=a the
  east unit's chord is [−.325,.30] inside the mouth [−.33,.33];
  all other exterior chords lie within it, and the other rays follow
  by symmetry. All four fit simultaneously. The minimum extra–bank
  separating gap is .004, minimum extra–extra gap .182.

The comparison is an allocation at two endpoints, not a claim about a
physical insertion route. The exact replay checks all 91 and 120 pairs
and all 56 and 64 wall inequalities using rational projections.

## Independent obstruction: arbitrary satellite angle and location

A centered unit at **any** bearing contains the open disk of radius 1/2.
We show every unit in the free cross meets that disk in its interior.

By symmetry take its center (X,Y) with X≥Y≥0. Write its first edge
direction as (c,±s), c≥s≥0, c²+s²=1. Put t=(c+s)/2, v=(c−s)/2,
so 1/2≤t≤1/√2, v=√(.5−t²). Denote z=a−t.

**Allowed centers.** If X≤z the unit is entirely in the central square.
Otherwise its east tip extends r=X−z>0 into the slot. For positive
slope that tip has height Y−v. Its upper neighbor has height Y+t>b,
so the intervening edge must reach x≤a by the time it reaches y=b.
This gives r≤(b+v−Y)s/c. For negative slope the tip has height Y+v,
and the corresponding bound is r≤(b−v−Y)c/s. This too implies the
first bound, since (b−Y)(c²−s²)≤v by c²−s²=4tv and 4tb<1.
When s=0 the full vertical side cannot enter a width .66 slot.

Consequently any protruding center has 0≤Y≤b+v≤z and
X≤z+(b+v−Y)s/c. Its possibilities lie in the convex hull of the
triangle 0≤Y≤X≤z and the point

    (x₀,0),  x₀=z+(b+v)s/c=1+[b(c+s)−1/2]/c < 1.

**Distance bound.** With the bearing fixed, the distance from the origin
to the translated unit is a convex function of its center (distance
to a fixed convex square). At each axial hull vertex the center radius
is <1, so the unit's own incircle already gives distance <1/2. It
remains to check (z,z). In local unit coordinates the absolute center
components are M=2tz and N=2vz in either order. Here M≥N and
M≤a²/2=.88445<1. If N≤1/2 the distance is immediately <1/2.
This covers t≥.65 since 4(.5−.65²)(a−.65)²<1/4.

Otherwise the distance squared is

    (M−1/2)²+(N−1/2)²=2z²−2cz+1/2.

It is <1/4 if c>z+1/(8z). The difference
t+√(.5−t²)−z−1/(8z) is concave on [.5,.65] and positive at both
endpoints by exact squaring. Thus every hull vertex has distance
<1/2, proving the claim by convexity. No satellite symmetry, angle
library, fixed contact choice or numerical search is assumed here.

## Conditional value and replay

The pinned S13 scalar table (SHA-256 prefix 241c13e7) lists
4.675530093604554 at n17. An actual n17 at 4.660 with the hypothetical
factor 1+10^-7 would save .00376648793765 directly. The prior diagonal
price envelope retains **only n17** at this width after that guard:
no repeated lift credit. This price is counterfactual, not a score.
The synthetic 16 is worse than a side-4 grid.

Run `python3 -B check.py | cmp - receipt.json` for arithmetic,
pair/wall and direct-price replay (standard library). The allocation
and proof require no target data. The separate scalar-only envelope
check uses the previously sealed diagonal_price/check.py:
construct its old table B from the same 559 modules as main(), then
evaluate gain(lookup(B), incremental(B,[module(17,466*T//100)])[2], True).
