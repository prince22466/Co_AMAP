# Move the whole diagonal train: the n174 stairs still cap this angle family

**At side 13.7639 the two source stair banks leave room for exactly
18 more units, not 19.** Keep only the 156 upright bank squares. Each
other square may independently be upright or within arctan(0.15)
(about 8.53°) of diagonal, on either side. All centers, orders, bearings
within that set, and numbers of each type are free. The earlier frozen
16-tile bar is **not** assumed. In return this result does not cover
arbitrary bearings or rearranged banks.

The existing literal n174 packing attains 18: two more uprights and
16 near-diagonal units. The earlier forcedlines175 replay verified that
source at 13.707106781186560 on three parser routes. The check below
matches the same n174 group hash and the actual bank inventory. The
n175 incumbent scalar is 13.764050051543295… . No n175 geometry was
read, no new poses generated and no award or score claimed.

## 1. Why the actual retained banks imply the ideal stairs

Use the original centered frame [−W/2,W/2]² for 13.72≤W≤13.77;
**do not move** the retained units. Translate the frame to [0,W]²
for analysis. Put k=13, δ=W−k. The ideal NW staircase is the union
of rectangles [0,i] × [i+δ,W], i=1,…,k−1. Reflect across x=y for SE.
The two 78-unit source banks match the corresponding nominal cells
at L=13.707106781186560, to ≤1.05×10⁻¹⁴ per coordinate (unique
matches since cells are one unit apart). Thus the NW cells are within
this tolerance of the ideal NW cells shifted by (a,−a), a=(W−L)/2;
the SE shift is reflected. Here .006<a<.04.

Let a full free square avoid all the retained units. Temporarily shrink
it concentrically to side 1−η, η=10⁻⁹. It must miss the interiors of the
**solid shifted rectangles**: any interior intersection contains a point
inside a shifted nominal cell. Translate that point by the cell's actual
error, of norm <η/2. It would lie in both original interiors.

For any shifted NW rectangle R, choose a unit separating normal v from
R towards the smaller free square. Its center p satisfies
v·p ≥ support_R(v) + (1−η)hᵥ, where hᵥ is the full free square's half
support. Write h for the full square's world x and y half-widths.
There are only the rectangle axes and the free square's two axes,
with either sign:

* For vₓ≥0,vᵧ≤0 the shift increases support by a(|vₓ|+|vᵧ|).
  This exceeds ηhᵥ. The **full** free square therefore avoids the
  corresponding ideal rectangle on this axis.
* For vₓ≤0,vᵧ≥0 the outer corner (a,W−a) already projects farther
  than p by the wall constraints h≤pₓ,pᵧ≤W−h. No separation.
* For strictly equal signs, v must be a free axis, hᵥ=1/2 and
  h=(|vₓ|+|vᵧ|)/2. Suppose the full square overlaps the ideal
  rectangle. For positive signs, pₓ≤i+h and pᵧ≤W−h, so
  v·p−support_R(v)≤(|vₓ|−|vᵧ|)(h−a); negative signs exchange
  x,y using pᵧ≥i+δ−h and pₓ≥h. Both are bounded by
  (1−a/h)/2 ≤ (1−2a)/2 < (1−η)/2, since
  ||vₓ|−|vᵧ||·h=||vₓ|²−|vᵧ|²|/2≤1/2. Contradiction.

Reflection handles SE. This restores the full unit side **before**
counting. The next steps apply directly to ideal banks for any k≥2
and 0≤δ≤.77; the literal lower witness is only asserted above.

## 2. Rank and transverse bounds in the nonconvex channel

Let U=x+y, V=y−x, d=1/√2. In this frame an inclined square has
half-side d and axes (c,s), (−s,c), with c>0 and signed τ=s/c,
|τ|≤T=.15. Its center rank is Z=U+τV. For uprights set Z=U.
Use c≥.988 and R=2dc≥1.397. (R depends on that unit.)

* An upright lower-left corner (x,y) satisfies x≤floor(y)+δ and
  y≤floor(x)+δ by the two staircases or the outer wall. Thus
  (x,y)=(i+a,i+b), 0≤a,b≤δ, with at most one unit per index.
  Write p=a+b, v=|V|=|a−b|≤min(p,2δ−p). Then
  v≤δ−|U−Gᵢ|, Gᵢ=2i+1+δ, i=0,…,k−1.
* For an inclined unit either |V|≤δ−d(c−|s|)≤.177 or
  |V|+R+|U−Gⱼ|≤1+δ for some j. Indeed, above V=δ each connected
  pocket is bounded by the tent V+|U−Gⱼ|≤1+δ from consecutive
  step edges (a wall at the ends). In the second case the two
  upper vertices both exceed δ, so their segment is in one pocket.
  They attain the supports of V+U and V−U, both of radius R. Reflect
  for negative V. Therefore |V|≤M=.373 always.

## 3. Every separating axis pays a rank gap

Let X=|ΔZ|. For two inclined units X≥2d. Otherwise
|ΔU|<2d+2TM. Either transverse axis projects to at most
T(2d+2TM)+2M<2d, too little. Along the first unit's (c,s), put
Δ equal to the difference of the signed angles, and use primes
for the second unit. Separation would imply

    X ≥ d(1+cos Δ+|sin Δ|)/c − |V'| |τ'−τ| ≥ 2d.

Indeed |τ'−τ|=|sin Δ|/(cc'), and
cos Δ+|sin Δ|−1 ≥ (1−T)|sin Δ| since tan(|Δ|/2)≤T.
The change of rank costs no more than this excess because
M<d c'(1−T). Interchanging the two units covers the other axis.

For one upright and one inclined unit we claim **both**
X≥2d and X≥1+d−.4v, where v is the upright offset. Assume X<1+d.
The transverse inclined axis fails since T(1+d+TM)+δ+M<d+c.
The longitudinal inclined axis gives X≥1+d/c−Tv, sufficient.
On either world axis separation requires
|ΔU|+|ΔV|≥1+R. Hence X≥1+R−v−(1+T)|V_inclined|.

* With offset ≤.177 this gives X≥2.19345−v, sufficient.
* Otherwise put q=|U_upright−Gᵢ|+|U_inclined−Gⱼ|. The two
  pocket inequalities give |ΔU|≥2R−2δ+q>q, so i≠j and
  |ΔU|≥2−q as well. Averaging gives X≥1+R−δ−TM≥1.57105.
  The world-axis bound also gives X≥1.96805−v. Taking 60% of the
  first and 40% of the second yields more than 1+d−.4v.

## 4. Sum the gaps

Sort by Z. If N>k units are in the channel, at least one is inclined.
Between consecutive inclined units, r intervening uprights cost at
least 2d(r+1), as follows.

* r=0 or 1 follows from the 2d pair bound.
* r=2 with nonadjacent indices: the upright gap is ≥4−2δ>2d.
  For adjacent indices, at least one local coordinate, say a, is
  nondecreasing by nonoverlap. Then
  p₁−p₂+.4(v₁+v₂)≤1.4δ: maximize at b₁=δ, b₂=0,
  a₁=a₂ since the absolute values have coefficient <1.
  The two mixed gaps plus the upright gap give at least
  2(1+d)+2−1.4δ≥6d.
* r≥3: the upright span is ≥2(r−1)+p_last−p_first. The endpoint
  offsets in the mixed bounds can be paid by p_last and 2δ−p_first.
  The sum is ≥2(1+d)+2(r−1−δ)≥2d(r+1), using δ≤3(1−d).

From a wall to the first inclined rank, r preceding uprights cost
at least 2dr+2−d. For r=0 the wall supports give U≥R, so Z≥R−TM.
Otherwise the last upright has U≥2r−1+p and the mixed gap adds
≥1+d−.4v, giving ≥2r+d. The far wall follows by half-turn
(Z becomes 2W−Z). Summing forces **W≥2+d(N−2)**. For the 19 needed
at n175 this is 14.020815… , incompatible with the assumed width
range. It is not a lower bound outside that range.

**Replay:** `python check.py ../../.. | cmp - receipt.json` verifies
the source-bank match and prior scalar using the research checkout;
`python check.py | cmp - receipt.json` checks rational signs alone.
