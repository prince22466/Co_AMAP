# n65 | Four linked asymmetric patches, one paid center

**Scoped negative.** At W=8.530533905932745 the new mixed patch,
its same-grain control, and the repaired independent join all give
**61** legal units, not 65. All four v20 readers report
8.530530506105798. Those are tests of a physical chart, not offers
for a different count. No prior poses were read. The target would
require four more real units. No polishing, submission or general
impossibility claim.

The useful distinction is between attaching an arm and paying for
both adjacent arms. Four independent 16-unit quadrants plus a center
look like 65 on a ledger. They spend the same cardinal slots twice.
Even a fully paid two-grain joint that shifts a terminal 0.2 farther
out converts free space into contacts, **not** an extra square.

## 1. Cold construction

Use centered coordinates, nominal C=8.530529. A patch in quadrant one
is turned by 0, 90, 180 or 270 degrees. Fix six corner uprights with
centers (C/2−.5−i,C/2−.5−j), i,j≥0, i+j≤2 integer. A central 45°
unit is shared. These 25 are the only fixed starting slots. All
other outside-bank positions and interior positions are generated.

Take e=(.8,.6), f=(−.6,.8), and use r=x+y, d=x−y. For a first
+atan(3/4) unit A touching the key,

    R=.5+.8/√2
    r=min(.8+1/√2, (R−.1d)/.7)
    A=((r+d)/2,(r−d)/2).

The first option separates on the key's face; the second on e.
In the linked chart e·A=R. Build two more units of this hand,
B=A+e+t f and F=A+f−g e. To make F bear on the *next* A after
its quarter-turn, require

    e·(Fᵢ−rot(Aᵢ₊₁))=(8R−5dᵢ₊₁)/7−gᵢ=1,
    dᵢ₊₁=(8R−7)/5−1.4gᵢ.

This is a closed constraint, including patch 3 → patch 0. Use
g=(.01,.02,.03,.04); the four d's are approximately .24909668,
.29109668, .27709668, .26309668. All three tiles of each front and
all twelve cross- or intra-front contacts are physically present.
The held register now has 25+12=37 units.

Choose the second hand so J=B+(.8,−.8) at −atan(3/4) meets B on
the 1.12 support sum. Upon turning J into the next quadrant it must
clear the preceding shoulder post P=(ℓ,ℓ+2), ℓ=C/2−3.5. This
requires J_y+ℓ=1.2 on the intended face, so take

    t=(1.4−ℓ−A_y)/.8

giving .019840731, .049840731, .039840731, .029840731. The
algorithm generates J and P by actual support intersections or
one-unit face propagation, rather than crediting the implied seats.
The same-grain arm uses identical phases and conditional inventory,
with J instead continuing on +atan(3/4). It reaches the same count
although J is 0.2 less far along x and has ~.06553 SAT slack to P.
The mixed arm has four actual J-to-P touches, the control none.

In each arm, intersect pairs of supporting lines against the anchor
tiles or walls. Keep valid positions at 0 and ±atan(3/4), augment
by one whole step in either face direction, and reject any true SAT
collision. Enumerate local subsets by greedy graph coloring followed
by exhaustive branching. The returned menu allows at most six extra
units per arm. Require five new uprights and a sixth of the specified
hand; test all four adjacency lists jointly, preferring more actual
spoke contacts, then check every pair and wall. The two comparisons
use the same finite search, not unequal timeouts: 625 and 10,000
closed assignments respectively. Both end with **44 uprights, a
central diamond and 16 rational tilts**. Mixed uses 12+4 tilted,
same uses 16+0. No missing shoulder is booked as occupied.

## 2. Why a different local maximum is not enough

As a separate finite diagnostic, remove F from every arm. Select
each local d independently from −.4…+.4 by .1, t from −.2…+.2 by
.1, and give *all* arms either sign in the same placement menu.
The two + front roles A,B remain, so the common count before
returning extras is 33. At most eight local extras survive; the
program records 337 local eight-sets and 59,564 local seven-sets.

Every eight-set owns both (0,1.5) and (1.5,0) strictly inside
different squares. Adjacent eights cannot coexist. The example
d=−.2,t=0 has four individually full mixed quadrants but eight
cross-arm collisions. Deleting the four counter-turned seam owners
resolves all, giving 61; four disjoint duplications make four losses
necessary for that join.

The full adjacency screen also caps the finite menu:

* With no local eight, at most 28 extras.
* With two opposite eights, no seven fits even *between* any pair
  of eights. The other arms each have at most six.
* With one eight, exceeding 28 would require three sevens. There
  are 275 possible immediate forward sevens and 202 backward
  sevens across all eights. From these, 4,761 possible second
  forward sevens and 171 second backward sevens have **no common
  element**. A four-way cycle therefore cannot exceed 28.

This is a finite floating geometry diagnostic at C with 10⁻¹⁰ SAT
tolerance, positions deduplicated to nine decimals, *not* how the
continuous bound below is proved.

## 3. All-bearing obstruction with only 28 prescribed roles

Take the 37 linked poses and release **the key, all four A's and
one additional bank post per arm** (first quadrant upright at
(C/2−.5,C/2−2.5)). Retain only 20 corner posts and eight B/F units.
The receipt gives the exact 28 anchors: x,y integer numerators in
a [0,8.535534]² box with denominator 13,000,000; orientations 0
or atan(3/4). Permit each held tile to shift independently by
±.010 along each coordinate and ±.010 radians. Any other center
and bearing is unrestricted. In this chart, even through the S13
side, the total is **≤28+5+4·7=61**.

Integer outer cover, no optimizer or trigonometric oracle needed:

* A held unit contains an oriented square proxy whose basis columns
  are (c,s), (−s,c) divided by D=16,384, rounded from its nominal
  axes. The unnormalized proxy half-side is .480. Containment follows
  from .480(1+.010+1/D)+.010√2 < .5. Each proxy contains a disk of
  radius .479. The only required rounded vectors are (16384,0)
  and (13107,9830); the anchor chart is centered on the *stored*
  rounded coordinates. Nominal constructions are within 10⁻⁶.
* Bin arbitrary new centers into cells of side 1/26, including the
  last partial strips. For any angle modulo π/2, parameterize by
  p=tan(angle/2) in [0,1]. Take the midpoint m of its 1/80 bin and
  round ((1−m²),2m)/(1+m²) to denominator D with integer arithmetic.
  The angle error before rounding is at most 1/80, since dθ/dp≤2.
  Every new square contains its proxy of unnormalized half-side
  .4935: .4935(1+1/80+1/D)<.5. A whole square also contains a radius
  .5 disk regardless of angle.
* Remove center cells only when no disk can clear a wall or an
  anchor. For every remaining center-angle cell test both pairs
  of proxy normals. Maximize the projected center displacement
  over each entire cell. In integer units, on n=(c,s) the support
  of a proxy with basis (a,b) is its scaled half-side times
  (|ca+sb|+|cb−sa|), while the maximum center projection is
  D(|c Δx+s Δy|+h(|c|+|s|)) with h the sum of relevant bin radii.
  Test the other axis by quarter turn and take the more favorable
  option. All products fit signed 64-bit, including the doubled
  directed comparisons. A distant skipped pair is always allowed.
* Partition possible extra **center cells**, not whole polygons.
  The central group has midpoint radius <1.6. Outside, give each
  cell to a dominant cardinal direction. Tests are conservative:
  a whole-bin allowance at diagonal ties may include a cell in
  two groups. We require every surviving cell to be covered.
* Within each group, connect two cells whenever two full occupants
  are still possible. Use original disks first, then either proxy's
  support axes and the most favorable *surviving* opposite angle on
  each tested axis. If actual occupants are compatible the edge must
  be present. Two cannot occupy the same cell. The 11,263 global
  cells reduce by neighborhood inclusion: a vertex with neighbors
  contained in another's may map to the latter. The code checks
  directly that each final color class contains **no** pair edge,
  giving 5 classes centrally and 7 per cardinal sector. Both hard
  61 controls occupy exactly those counts with all 33 released
  poses in surviving cells.

Thus a productive change must escape at least one of the 28 guards.
Reseating just the center, A's or all the teeth around the fixed
B/F and 20-post substrate cannot reach 65. This says nothing against
a different substrate or against the general feasibility of n65.

## Reproduce

From Co_Kaggle/g9:

    python -B -m autoresearch.temp8.dotty_1.astra63_patch65.run

One worker, no randomness (seed null), 4.788 CPU seconds and peak
244,016 KiB on the recorded pass. Receipt SHA-256
`ba2ed730fc31d7c70ffff7999ea27bce90e0d37404bc99dde4fb5764e710487f`.
Every emitted register, repaired independent decoy and matched final
CSV has all walls and unordered pairs checked after center-only
padding by 1.0000002. Decimal, Python repr, pandas default and pandas
round-trip are verified separately against pinned v20.

