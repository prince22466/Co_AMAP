# Two complementary staircases gain three tiles, not nine

**Side 9.92, target n89.** With five complete oblique rows between two
straight separators, the centered construction gives 80. Moving the
middle band gives **83, which is sharp within this model**. Converting
either outer oblique row into up to nine independently staggered units
in the released band still gives **at most 88** (not a witness for 88).
The earlier S13 receipts give sides 9.63475764863 at 83 and 9.949747468306
at 89. These are geometric counts, not a new layout file or score.

## The physical middle and the two budgets

Write W=9.92, δ=.92, c=3/√10, s=1/√10, P=1/c=√10/3.
An oblique row is a 10×1 rectangle tiled with ten touching unit squares,
with length direction (c,s) and thickness direction (−s,c). For j full
rows take the band between y=u+x/3 and y=u+jP+x/3 in [0,W]².
Each row spans one unit normally. Its lower edge is on the corresponding
lower separator; consecutive rows can translate by (0,P), whose normal
projection is exactly one. They may also slide along the slope if they
stay within the box. All remaining units are upright and lie below or
above the whole band. We do not permit the uprights to cut into the
unused ends of full-row separators.

In the bottom region put A=u+δ/3. Rotating the top region by 180°
gives a second bottom region with B=W−jP−u−3. Thus

    A+B=Cⱼ=W−jP−3+δ/3.

Both are nonnegative: the left endpoint of the lower edge of the first
ten-unit row has x≤W−10c<δ; its height is ≥0. The same holds for the
rotated top edge. For j=4,5 even Cⱼ+8/3<W.

For **arbitrary centers** of upright units in the bottom region, choose
nine vertical lines x=δ+ε+i, i=0,…,8, with ε>0 sufficiently small to
miss all upright vertical edges and not carry any floor to its next
integer. These are all the levels of that unit-pitch grid inside the
box. Each upright contains one such line through its interior and
uses one unit of length. On line i the available height is
A+i/3+ε/3. Therefore the exact capacity is

    N(A)=Σ floor(A+i/3)=9+3 floor(3A).

Indeed the three residues 0,1/3,2/3 repeat three times. Equality is
attainable by vertical stacks with left edges at δ+i: each top clears
even at the low end of its sloping ceiling. Rotate the argument for B.
The two line families may use different ε; we count disjoint regions.

At j=5, 5.868<3C₅<5.869. The centered choice A=B=C₅/2 gives
N(A)=N(B)=15. With A=.90, B=C₅−.90 the counts are 15 and 18.
Both have a physical center band: putting every tilted row flush left
gives width 10c+s=31/√10<W, lowest height u+s/3>0 and highest height
u+5P+10s<W. The shift recovers a genuine three-tile threshold on one
side without losing the opposite side. No shift can improve 83:
floor(3A)+floor(3B)≤floor(3C₅)=5.

## Can one incomplete outer row gain the missing six?

Keep four full rows and their straight separators. On **one** side of
this band, allow q=0,…,9 extra oblique units, with the same bearing,
anywhere in an adjoining strip of vertical thickness P (normal width
one). Allow upright fillers even inside that strip wherever physically
legal. The other side remains entirely upright. This includes deleting
and staggering the fifth row within its thickness, not bent separators,
different angles or intrusions along the four full rows. Rotate to make
the affected side the bottom.

Now 9.030<3C₄<9.031. Set ℓ=floor(3A)+floor(3B), at most 9, so the two
empty-side capacities total M=18+3ℓ. Reaching 89 implies at most

    L=40+M+q−89

lost upright slots. Negative L ends the case. In the affected side, on
line i write kᵢ for the upright count lost from its empty-side integer
capacity and Fᵢ for the fractional height. Each kᵢ≥0 and Σ kᵢ≤L, even
if the untouched side is not filled. Combined oblique chord length on
the line is at most kᵢ+Fᵢ by disjoint interiors, and also at most P by
the strip thickness.

**Strict charge per oblique tile.** The unit's horizontal span is
w=c+s=4/√10, between one and two. The interior chord at horizontal
offset t from the center has length min(1/c,(w/2−|t|)/(cs)) inside
its span, by intersecting the two face-pair intervals. One or two
unit-pitch levels have positive chords. With one, |t|≤1−w/2. With two,
their offsets straddle zero and the absolute distances sum to one.
Thus either a plateau contributes 1/c or the tapers contribute at least
(w−1)/(cs)=(4/√10−1)/.3>.883. No part of the tile can be outside the
box, so every positive chord occurs on the nine levels already used.

**Slack ordering.** For α the fractional part of 3A, choose ε<.001
also small enough that α+ε<1. The Fᵢ are exactly three copies each
of (α+ε+t)/3, t=0,1,2, in some cyclic order. When ℓ=9, the two
fractional parts sum to 3C₄−9<.031, hence α<.031. Use upper allowances
.011, .345, .678 respectively. When ℓ=8 use 1/3, 2/3, 1. Denote the
nine allowances, largest first, by f₁,…,f₉. Two simultaneous bounds on
the total oblique chord length are

    U=L+Σ fᵢ,                  V=1.0541 L + Σ_{i=1}^{9−L} fᵢ.

U adds the slot losses. For V at most L lines have a positive integer
loss. Even on those lines the strip gives <1.0541. For a fixed number
of paying lines, giving all nonpaying lines the largest available
allowances is optimistic. Increasing the number of paying lines to L
can only increase this upper bound because 1.0541 exceeds every fᵢ.
Several slots lost on the same line do not produce several paid lines.

| ℓ | q | L | U | V (rounded up) | Required > |
|---:|---:|---:|---:|---:|---:|
| 8 | 7 | 0 | 6 | 6 | 6.181 |
| 8 | 8 | 1 | 7 | 6.7208 | 7.064 |
| 8 | 9 | 2 | 8 | 7.4416 | 7.947 |
| 9 | 4 | 0 | 3.102 | 3.102 | 3.532 |
| 9 | 5 | 1 | 4.102 | 4.1451 | 4.415 |
| 9 | 6 | 2 | 5.102 | 5.1882 | 5.298 |
| 9 | 7 | 3 | 6.102 | 6.2313 | 6.181 |
| 9 | 8 | 4 | 7.102 | 6.9404 | 7.064 |
| 9 | 9 | 5 | 8.102 | 7.6495 | 7.947 |

Every remaining case has min(U,V)<.883q. V alone fails for (9,7);
U alone fails in several other cases. This closes only the stated
one-row relaxation.

## Replay

From this directory, `python check.py | cmp - receipt.json` verifies
the radical brackets, support dimensions, floor counts and all integer
cases with standard-library fractions. `python check.py ../../.. | cmp - receipt.json`
also authenticates the earlier S13 scalar receipt. No new tile data,
metric or optimization is required.
