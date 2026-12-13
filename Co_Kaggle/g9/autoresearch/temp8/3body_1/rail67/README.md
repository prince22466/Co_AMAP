# Trading wall roles gains one in the toy, not a 67th square

**At the same wall-to-wall side 8.670, the constructions below hold 65
and 66 true units. With the second construction's 42 wall units and
16 middle units fixed, eight further units are possible and nine are
not, even allowing arbitrary centers and bearings throughout the box.**
This is not a bound for unrestricted n67.

| Count | S13 scalar | Result here |
|---|---:|---|
| 66 | 8.656854249492387 | 8.670 is wider, not a gain |
| 67 | 8.707106781186555 | 8.670 would save .0045333, not attained |

The prior rail68 trial held 57 units (two T4, two T3 and a 5×5 field)
and varied eleven, including rails and a cap. Here the control has four
T4 banks. The capacity argument holds a different 58-unit arrangement.
Neither construction reads target poses, runs an optimizer or creates
a scored file. Exact geometric contact is permitted.

## Count the whole replacement

Let W=8.670, d=1/√2, u=d(x+y−W), v=d(y−x) in [0,W]².
The walls are |u|+|v|≤Wd. A corner Tq has upright unit cells starting
at inward integer coordinates i,j≥0, i+j<q, for q(q+1)/2 cells.

* Control: four T4, plus a 5×5 upright grid **in u,v** centered at
  the origin. Each corner bank starts at distance (W−5)d>2.5 along
  its diagonal normal. This gives 40+25.
* Exchange: T2 at SW and NE, T6 at NW, T5 at SE. Keep two rows of
  eight u,v-aligned tiles covering [−4,4] × [−.884,1.116]. Add the
  terminal row of eight at (−3.900,−1.8877)+[0,8](C,S)+[0,1](−S,C),
  split at integer lengths, with (C,S)=(24999999,10000)/25000001.
  The total is 42+16+8. Of the original 40 wall tiles, 26 stay,
  14 leave and 16 new ones enter. All 25 field positions are
  replaced by 24. The extra seat is not credited to the slight
  turn alone or claimed against every parallel arrangement.

The terminal row reaches u>4.0999, passing the NE supporting line
u=(W−3)d≈4.0093. It clears the actual stair by y<W−2, equivalently
√2(u+v)<W−4. Its v-range stays above −(W−6)d and below −.884.
The checker tests all 2,080+2,145 pairs by true separating axes and
all 260+264 wall inequalities, including attainment of every wall.
Scaled vertices (√2u,√2v) have either rational coordinates or a common
factor √2 times rationals. Support comparisons use exact signs.

## Why *every* further center must be below the middle

Discard the eight terminal squares. For any one of the four corner
banks use n increasing **toward the corner** from the box center
and t transverse: e.g. n=u,t=v at NE. With q the rank and a=(W−q−1)d,
the inward stair tips have n=a and t=−(q−1)d,−(q−3)d,…,(q−1)d.
For n>a the free region consists of triangular pockets
n+|t−t₀|≤a+d, one between each consecutive pair of tips, also using
the two virtual end tips t=±(q+1)d from the walls. Indeed, each
stair tip blocks the wedge n>a+|t−t_tip| by its two outward world
coordinate rays; the walls finish the two ends.

Fold a new unit's angle relative to u,v to [0,π/4] by symmetry and
write c=cos θ≥s=sin θ≥0. Its supports on n±t have radius c. Both
maximizing vertices can be chosen with n-coordinate at least that
of the center (offsets (c±s)/2 in some order). If the center had
n>a, the segments from it to both vertices would stay in a single
pocket, so its n-coordinate plus c would be at most a+d. This is
impossible since c≥d. Thus every center (u₀,v₀) obeys

    |u₀| ≤ (W−3)d < 4.010,    −(W−6)d ≤ v₀ ≤ (W−7)d < 1.181.

If v₀≥−.884, its distance to the middle rectangle is at most
√(.010²+.065²)<.5, violating its incircle. Hence the lower side is
forced, not imposed. A vertical line inside the middle rectangle's
u-range can be chosen within .010 of u₀. On it the new square's upper
reach from v₀ is at least 1/(2c)−.010: the two face pairs give lower
estimates (.5−sε)/c and (.5−cε)/s for ε=.010, ignoring the latter
when s=0. Both suffice. Since the line runs through the square at
height v₀, its top must not enter the middle rectangle. Therefore

    v₀ ≤ −.884 − 1/(2c) + .010.

## One horizontal cut pays the count

At any distance less than r=(c+s)/2−cs from v₀, the horizontal chord
has length at least one: for s>0 intersect the two face strips to get
min(1/c, ((c+s)/2−distance)/(cs)); the axial case is direct.
Writing w=c+s gives r=(1+w−w²)/2≥d−.5. Also,

    1/(2c)+r = (c+1/c)/2 − s(c−.5) > .812.

To check the last inequality put z=c−.5. For c≤.9,
s²z²≤.95(1−2z)z²≤.95/27; for c>.9 it is at most
(1−2z)z²≤.2·.4² by monotonicity above z=.4. Both are below .188².

Thus v₀−r≤−.874−.812<−1.683 and
v₀+r≥−(W−6)d+d−.5>−1.683. Every extra square has a unit-length
or longer chord on **v=−1.683**. These chords have disjoint interiors
and the wall span is only 2(Wd−1.683)<8.896. At most eight are
possible, attained by the terminal row. Changing the retained banks
or middle rows is outside the result.

Run `sha256sum -c checksums.txt && python -B check.py | cmp - receipt.json`.
Optionally pass the local s13_scalar_spans_only.csv path to check.py to
authenticate the two comparison values. The inequalities above handle
continuous positions; the script checks their numerical constants and
the two fixed witnesses, not a sampled search.
