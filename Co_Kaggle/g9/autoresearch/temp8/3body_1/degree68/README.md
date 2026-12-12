# Four complementary repairs force at least three remote conflicts

**At side 8.77, the maximum with 64 upright unit squares is 67.**
A fourth insertion is impossible anywhere in side 8+h for
1/√2 ≤ h < 4/5, even with arbitrary translations of all 64 uprights and
arbitrary centers and angles of the insertions. The four interventions
would have to occupy four disjoint two-row and two-column pairs, but
that alone is not enough. Even permutation 2413, where **no** consecutive
row pairs are assigned consecutive column pairs, forces four distant
overlaps. These are counts of conflicting label cells, not independent
degrees of freedom or a lower bound on moves for another model.

The signed-area step below goes beyond the three-pair adjacency
argument in seam39. There is no 5×5 solid, earlier n68 inclined panel,
or archived layout here. The result does not cover fewer than 64
uprights or h≥4/5. All comparisons allow edge and point contact.

## 1. Each insertion forces a local four-corner register

Take generic phases t,u in (h,1). Each upright owns one interior marker
(i+t,j+u), i,j=0,…,7; all 64 are taken. In a marker row the eight
owners are ordered and spaced by at least one, since they all cross
the same horizontal line. The analogous statement holds in columns.
Thus label (i,j) has upright lower-left corner (i+a,j+b), with 0≤a,b≤h;
a is nondecreasing along a row, b up a column. No grid registration of
the original upright geometry is assumed.

Every vertical line in (i+h,i+1) cuts eight full upright chords.
A further square's center cannot be there: its central chord is at
least one, but only h remains. The boundary of this band is excluded
by continuity near the center, and the same holds horizontally.
Hence every extra center is (p+X,q+Y) with integer p,q and 0<X,Y<h.

In fact h−1/2 < X,Y < 1/2. If X≥1/2, the upright column immediately
right exists by wall clearance. In that column choose the row above
when Y≥h/2, otherwise below (again wall clearance ensures existence).
Its upright is horizontally within h−1/2 and vertically within h/2
of the center, since the facing edges have offsets in [0,h] and each
cell extends one unit from its edge. This hits the extra's open
incircle: (h−1/2)²+(h/2)²<1/4 for h<4/5. Reflect/swap to obtain all
bounds. The center must therefore be in an interior seam pair
p,q∈{1,…,7}. Two centers in the same pair would be within √2(1−h)<1.

For each of the four adjacent owners, the two components of the
center-to-center displacement, reflected into the positive quadrant,
are strictly between 0 and 1. Neither upright axis can separate,
nor can an extra axis with opposite-sign components, whose projection
is then <1. Each required sum of supports is ≥1. The extra cannot
itself be upright by marker saturation. Write its two unit normals as
(c,s),(−s,c) with c,s>0. Thus the first must separate SW and NE from
the extra; the second must do the same for NW and SE. Adding each
opposing pair gives

    c(a_NE−a_SW)+s(b_NE−b_SW) ≥ 1,
    s(a_SE−a_NW)+c(b_NW−b_SE) ≥ 1.

For example, SW requires c(X−a_SW)+s(Y−b_SW)≥1/2. Each displayed
difference must be positive (the other term is at most h) and, by
Cauchy–Schwarz, at least R=√(1−h²)>3/5. This forces the two left
owners' a offsets **low** (≤h−R), the two right ones **high** (≥R);
similarly bottom b low, top b high.

Two insertions cannot share a row: with distinct p the high offset
of the left repair would precede or equal the low one of the right.
With equal p, distinct q the same contradiction occurs in a column.
Similarly columns cannot be shared. Four insertions therefore force
the only partition into consecutive row pairs (0,1),(2,3),(4,5),(6,7)
and the analogous column pairs, matched by a permutation P.

## 2. Interference is forced away from the repair sites

Row monotonicity now forces low a everywhere left of that row's
repair and high a everywhere right; likewise for b. Map every upright
label to its binary phase vector, low→0 and high→1. For zero-based P
mapping row pairs to column pairs this is

    A(i,j) = [i > 2 P(floor(j/2))],
    B(i,j) = [j > 2 P⁻¹(floor(i/2))].

On the 7×7 cells of the **label** grid take signed shoelace areas of
the four phase vectors in SW,SE,NE,NW order. The sum is **one**:
interior edges cancel, and the four boundary sides map to the
corresponding sides of the binary unit square from corner to corner.
Backtracking along a side does not change its signed contribution.

* Within a matched row and column pair the image has area +1.
  Other within-pair cells have area zero. There are four matches.
* Across the boundary of only one pair the other phase component
  is constant on the cell, so area is zero.
* Across both boundaries, A is constant in each row, B in each
  column. Area is −(A_top−A_bottom)(B_right−B_left), hence 0, ±1.
  A negative sign means both changes are −1, giving SW=11 and NE=00,
  or both are +1, giving NW=10 and SE=01. In either case the facing
  diagonal owners have both absolute coordinate gaps in
  [1−h,1+h−2R] ⊂ (0,1) and physically overlap.

The last cells must consequently include at least **three** negative
ones. Of 24 assignments, 22 have three and two have four. The signed
sum argument works identically on a fully paired 2r×2r label host:
there would be at least r−1 negative cells. It does not impose that
bound if unused rows or columns break the forced binary labels.

## 3. Exact matched box

At h=.77 retain all 64 upright labels. For each of t=0,3,6 reserve the
2×2 label block starting at (t,t). In that block put phases a=h(i−t),
b=h(j−t), with the four associated uprights bracketing an extra at
(t+1+h/2,t+1+h/2). Give successive extras directions (4/5,3/5),
(12/13,−5/13),(4/5,3/5). For every unreserved label use (a,b)=(h,0)
if i≥j, otherwise (0,h). Exact rational support checks pass on all
2,211 pairs and 268 wall tests.

For the attempted fourth repair use the forced phases multiplied
by h and permutation 2413 in one-based notation. Each matched block
gets an extra at its lower label plus (1+h/2,1+h/2), alternating the
same two bearings in row-pair order. All four inserts themselves
clear the host and one another. The exact failures in 2,278 pair tests
are precisely **four upright pairs** predicted by the negative cells.

The 67 check is wider than S13's scalar 8.707106781186555. S13 n68
is 8.798795237218288; to improve it in the stated width regime requires
breaking the 64-upright assumption. No score, solve, production pose,
or submission claim.

Replay `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same synthetic and permutation checks
run independently.
