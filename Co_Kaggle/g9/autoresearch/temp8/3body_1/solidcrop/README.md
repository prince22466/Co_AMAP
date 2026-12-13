# The exact one-solid rectangular crop frontier

A 5×5 block at 45° with 40 exterior upright units fits **8.99 × 8.08106781…**.
In a square of the **same area**, that solid and upright replacements
can hold **at most 61**; a plain upright grid without the solid holds
64. The asymmetric allocation therefore changes a real packing count.
It does **not** shorten the enclosing square or improve S13.

## What changes are allowed?

Keep one intact, freely translated 5×5 block of 25 touching units at
45°. Its filled region is |x−X|+|y−Y|≤R with R=5/√2. Everything outside
it is axis-aligned unit squares with arbitrary translations. This includes
rebuilding the whole exterior, not just cutting straight strips. Write
the rectangle as (k+a)×(l+b), integer k,l and 0≤a,b<1. Put h=R−3.

**Exactly when can the count reach kl+1?**

| Nominal indices | Necessary and sufficient |
|---|---|
| k,l≥8 | a+b ≥ 2h |
| k=7, l≥8 | a+b/2 ≥ 2h |
| k=l=7 | a+b ≥ 3h |

Transpose the middle case as needed. A smaller index cannot span the
solid. There can never be more than kl+1 in this class.

### Necessity

For generic p∈(a,1), q∈(b,1), mark all points (p+i,q+j) of the shifted
integer lattice in the box. There are kl; each upright takes one.
Generic excludes only finitely many boundary coincidences within the
phase box. For the solid the two integer indices i+j and i−j must have
the same parity and lie respectively within R of

    X+Y−p−q,    X−Y−p+q.

Every parity-matched solution is inside the box because the solid is.
Each projection contains seven or eight consecutive integers. Any
eight means ≥28 markers inside; two sevens give 24 or 25. Thus kl+1
requires exactly 24 throughout, with the two sets of seven centered on
opposite-parity integers r,s. A projection center must be within 4−R
of its integer. These closed bands are disjoint, and the phase rectangle
is connected; by continuity the same r,s work throughout, including
the limits.

On each projection the half-range of the phase change is (2−a−b)/2.
So at the phase midpoint the distance to the chosen integer is at most
E=(a+b)/2−h. Set i=(r+s+1)/2, j=(r−s+1)/2, both integers. Adding and
subtracting the phase displacements gives

    |X−i−a/2| + |Y−j−b/2| ≤ E.

For k=7, X∈[R,7+a−R] implies the first term is at least h−a/2>0:
the nearest candidate indices are 3 and 4. Each index of seven thus
costs a separate positive term. This gives all three inequalities.
When a+b<2h, even the seven-by-seven projection windows cannot persist
for any center, irrespective of parity. Some generic phase then hits
at least 28, so the count with this solid is at most kl−3.

### Sufficiency

In a corner let Tm be upright cells with nonnegative integral inward
indices u,v and u+v<m. It has m(m+1)/2 units. Its most inward corner
sum is m+1, so if the center's inward coordinate sum is ≥R+m+1, all
these units clear the solid. Adjacent depths must fit along their wall;
opposite banks in these constructions are disjoint along at least
one axis. The following centers and depths (SW,NW,SE,NE) work:

* 8,8: (4+a/2,4+b/2), depths (4,4,4,4). The center sum from any corner
  is 8+(a+b)/2. Total 25+40=65.
* 7,8: (R,4+b/2), depths (3,3,4,4). The two right sums are
  11+a+b/2−R ≥ R+5; the left sums are ≥R+4. The solid fits across
  because a≥2h−b/2>2R−7. Total 25+32=57.
* 7,7: (R,R), depths (2,3,3,4). Here a,b>3h−1>h, sufficient for
  both off-diagonal T3s and containment. SW has sum 2R≥R+3; NE has
  14+a+b−2R≥R+5. Total 25+25=50.

Larger indices use straight one-unit bands at the high ends, each adding
the other integer index in uprights and preserving the surplus.

## Equal-area comparison and straight padding

Use k=l=8, a=.99, b=2h−.99. The legal 65 rectangle has area
A≈72.648799629, less than uniform square padding (8+h)²≈72.855339059.
Thus √A≈8.523426519 is below 8+h: the equal-area square has the
single-solid cap 61 above. A pure upright 8×8 control attains 64
without the solid, optimal **among all-upright layouts** by markers.

For a matched hard same-solid square control, set (X,Y)=(4.28,4.26)
and depths (4,4,3,3); its 57 fit even in 8.523 square, checked exactly.
At this specific center 57 is sharp in side √A. A generic family
x=p+i with .525<p<.526, i=0,…,7, hits every upright once in a
unit vertical chord. The line i=0 misses the solid, giving eight slots.
The others each have two free components whose length floors are both
3,2,1,0,1,2,3 respectively, by subtracting R−|x−X| from Y and √A−Y.
This yields 32 upright slots. **57 is not a bound for other centers.**

Cropping either index to seven is worse than a straight band around
a different small square. At 7,8 the minimal common fraction is
4h/3≈.7140452. Even allowing unequal fractions,

    area ≥ (7+2h−b/2)(8+b),   4h−2 < b < 1.

The right side is strictly concave, with smaller limiting endpoint
8(6+4h)≈65.137085. The earlier tooth171 analytical 50 in nominal
side 53/7, plus one straight row of seven, needs only 3180/49≈64.897959
for 57. This is a comparator from the earlier formula report, not a
new replay of those 50 units. The equal-fraction 7,7 crop (50) needs
7+3h/2≈7.803301 instead of 53/7. For both indices ≥8 any common
fraction must be ≥h; the ordinary square 65 already supplies h. Thus
none helps our square framing or common-fraction module rule. Pinned
S13 scalar sides at 50,57,65 are 7.571428571428577, 8, 8.535533905932745.
No assertion about unrestricted square packing, other solids, other
compositions, or parser/score gains.

## Reproduction

Run `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same geometric checks run independently.
All comparisons use integers in a common √2 basis, including the square
area bracket and the wall and pair checks of all six formula examples.
The decimals in the receipt are for display. No pose files were loaded
or produced and no search was run.
