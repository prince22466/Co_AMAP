# The n52 two-stair passage closes immediately below the threshold

**No score offer.** In an otherwise empty square of side W=7+δ fix the
two complete upright T6 banks specified below (42 units). The largest
number of extra units at δ=.697 is **seven**, not the ten needed for
52. The same cap holds for all 0≤δ<d=1/√2, allowing each extra square
an arbitrary center and bearing. At δ=d, a concrete ten extra units fit.
This is not a result about all n52 packings or a T6/T5 alternative.

The S13 scalar is 7.707106781186553. The earlier conditional −.010
price (~.003892 with a nominal transport guard) needs an actual
52-unit root, which this mechanism cannot supply. No target, donor
or solver state was read and no score was run.

## Geometry

NW is the union, for j=1,…,6, of [0,j] × [j+δ,W]. SE is its
reflection in x=y. In each unit-width column j the NW height is
7−j, so there are 21 in each bank. Both banks lie outside the open
strip |x−y|<δ. The closed step tips may be touched but cannot be
strictly inside an added square. A unit center must be at distance
at least 1/2 from each bank by its open incircle.

First assume 1/2≤δ<d. Assign centers to seven slots
δ+2i ≤ x+y ≤ δ+2i+2, i=0,…,6, breaking ties arbitrarily. This covers
them since 1≤x+y≤2W−1. For a slot subtract (i,i) from the coordinates;
write (x,y) for the *local* center, A=(1+δ)/2, B=(1−δ)/2, Z=(A,A).

**Claim:** every such center lies in the disk about Z of radius δ/√2.
If x,y both belong to [1/2,1/2+δ], this follows directly. Otherwise,
by reflecting in x=y and/or rotating the entire host by 180° (mapping
slot i to slot 6−i and local x,y to 1+δ−x,1+δ−y), assume x<1/2.

This cannot be slot 0 by the wall. The two lower tips in local
coordinates are F=(0,δ) and G=(δ,0). If x≤0 then y≥δ−x≥δ puts the
center in NW; if x>0 and y≥δ the center comes within x<1/2 of NW.
Therefore 0<x<1/2 and 0<δ−y≤x. Also 0<δ−x≤y. The distance to F
gives 2x²≥x²+(δ−y)²≥1/4, so δ−x<1/2.

Choose normals p=(c,s), q=(−s,c) of the added square, c²+s²=1,
c≥|s|. Both tips must be outside its open interior. Equivalently,
for C=(x,y) one of ±p, ±q must project C−F to ≥1/2, and likewise
for C−G. These two witnesses cannot be opposite normals, since
|F−G|=δ√2<1.

* If s≥0, p·(C−F)=cx−s(δ−y) is in [0,1/2), so −q must witness F.
  But |p·(C−G)|=|sy−c(δ−x)|<1/2: sy≤dδ<1/2 and δ−x<1/2.
  Hence q must witness G, a contradiction.
* If s=−b<0, |q·(C−F)|=|bx−c(δ−y)|<1/2. Thus p witnesses F.
  Now p·(C−G)<0, −p is forbidden and q·(C−G)=cy−b(δ−x)≥0.
  It follows q witnesses G and y≥1/2. As x<1/2≤y<δ<A, both
  p·(Z−C) and q·(Z−C) are nonnegative. Subtract the required
  witness lengths from p·(Z−F) and q·(Z−G):

      0 ≤ p·(Z−C) ≤ cA−bB−1/2
      0 ≤ q·(Z−C) ≤ cA+bB−1/2.

  Summing squares bounds |Z−C|² by 2[(cA−1/2)²+(1−c²)B²].
  Subtracting δ²/2 gives exactly 2(c−1)[δ(c+1)−A]≤0, since
  δ(c+1)−A≥(d−1/2)/2>0.

This proves the claim. Two centers in a slot would be separated by
at most δ√2<1, contradicting their disjoint open incircles. At
δ=.697 the squared diameter is 0.971618. Smaller δ<1/2 cannot improve
the count: extend the north and east walls to W=7.5 and move NW
north, SE east by 1/2−δ. Inside the old host each new bank is a
subset of its prior region, so every old extra square still fits.
Seven are always attained: upright units with lower-left corners
(i+δ/2,i+δ/2) for i=0,…,6. Each ends before the next higher step,
and starts to the right of all preceding NW steps; similarly for SE.

## Why the threshold is real

At W=7+d take upright caps [0,1]² and [W−1,W]². In U=x+y, V=y−x a
45° unit has half-width d on each axis. Put eight at V=0 with centers
U=2+d+2jd for j=0,…,7. The U intervals touch end-to-end from 2 to
2+16d≤12+2d=2(W−1), separating both caps. The units' |V|≤d clears
the banks, and |V|≤U≤2W−|V| ensures containment. Each cap itself
clears the banks by the extreme stair endpoints. Hence 42+2+8=52
is physically possible exactly at threshold. This is an analytical
control, not a generated CSV or a new metric result.

The earlier stairmold proof treats **two bearings only** for δ≥d.
The older joint53 and keys53 tests held portions of a real 52-unit
donor to add a 53rd. bridge50 fixed four banks and a 5×2 central
block; mixedhinge58 investigated eight-chord lock groups. Here only
the two banks are held; no central block, centerline, contact planes,
or angle library is imposed. Moving a bank, removing a step, or
a different count allocation is outside the proof. No rescue trial.

Run `python -B check.py | cmp - receipt.json` for arithmetic endpoint,
identity and inventory checks; the geometric proof is above.
