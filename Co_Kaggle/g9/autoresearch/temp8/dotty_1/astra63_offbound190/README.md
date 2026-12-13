# n190: a cheap exception cannot pay for the missing tile

**No score gain. A necessary change for every width strictly below 14.**
In a box-centered frame call a unit *covered* if either:

* its center is anywhere and its bearing is exactly one of
  0, ±atan(3/4), 45° modulo 90°, or
* its center is within ±.02 per coordinate of **any** of the four positions
  (±4.6,±4.6), and it is within ±.055 radians of **either** sign of
  atan(1/3) modulo 90°.

Then a packing of 190 needs **at least four units outside this expanded
menu**, even if those units have completely arbitrary positions and angles.
With exactly four, at least one of the four must have **both** a folded
bearing below atan(5/12) ≈ 22.619865° and a center satisfying

    max(|x|, |y|) > 5.1 − 17/26 = 4.44615384615…

This is not a bound of 189 for all bearings. Neither four exceptions nor a
low-priced mask guarantees a feasible placement. It does mean that a
repair replacing one, two or three seats by freer poses is a dead end,
even after admitting every indicated cheap seed.

**Stretch extension.** At W≤13.992 the ≥4 condition holds even when the
first menu's bearings are perturbed independently by ±.0005 radians and
the second menu uses ±.017 center boxes with the same ±.055 angular range.
Inscribe a concentric .9995 square at the corresponding exact menu angle
(or the actual angle for the seeds and exceptions), then dilate by 1/.9995.
The width is still below 14, the seed coordinate bounds follow from
4.617/.9995 < 4.62, and the altered angles fit by
.9995 (cos .0005 + sin .0005) < 1. This is a material count statement;
the preceding positional threshold applies in the dilated frame.

## Reproduction

From Co_Kaggle/g9:

    python -B autoresearch/temp8/dotty_1/astra63_offbound190/replay.py /tmp/checkoff190.json
    cmp /tmp/checkoff190.json autoresearch/temp8/dotty_1/astra63_offbound190/proof.json

Needs the pinned metric and sibling astra63_skeleton190/weights.json
for the initial comparison only. Replay uses integer arrays and exact
rational roots for the combinatorics, directed intervals for controls,
and no solver. Optional find.py proposes cost.json. Optional refine.py
takes a starting price file, a separate destination, and the exception
penalty; 5 gives the refined search and 3 --seed the final family.
Price discovery reduces by symmetry and uses floating LPs. None of their
convergence assertions are used as proof. Only the integer replay matters.

## 1. Change prices rather than assigning a hole locally

Use markers (i/10,j/10) with i,j integers of matching parity and
|i|,|j|<70. Only strictly interior points are charged. Translate the whole
finite layout by a common arbitrarily small generic vector: strict width
gives room, avoiding every edge-marker and rounding tie while preserving
every guaranteed strict hit. A marker can belong to at most one unit.

Replaying the previous certificate gives a total cost of 1,898,044,843
at a minimum ordinary charge 10,000,003. A centered seed in the new
orbit covers 45 markers costing 7,547,272. It appears to leave 497,004
available after 189 ordinary charges. This would require ownership of
all 1,264 markers costing more than the residual, but it does not show
that those ownerships can be paid **simultaneously**.

Free the old concentric half-grid price restriction instead. The new
files are lists of 1,260 nonnegative integer prices in units of 10^−9.
For each marker take a=max(|i|,|j|)//2, b=min(|i|,|j|)//2, and use index
a(a+1)/2+b + 630(i mod 2). Thus both parity grids get independent weights
at every symmetry orbit; no symmetry of the packing is imposed.

    prices      total budget     minimum any unit   nominal seed   extra count needed
    cost         189.248456697    .713031912         .772112369    ≥3 (original menu)
    refined      189.425181331    .823452092         .824013773    ≥4 (original menu)
    seed         189.374393009    .796215191        1.000000016    ≥4 (expanded menu)

All the first menu's seats cost ≥1 under each price list. The final
certificate gives an explicit contradiction even with three arbitrary
units:

    187 + 3 × .796215191 = 189.388645573 > 189.374393009.

This is one ownership budget across the entire layout. No independence
of the three positions, localization assumption, or assignment of old
cells to new tiles is required. The lower charges for arbitrary roles
can come from different independent reductions because each reduced
marker set is a subset of its original disjoint marker set.

## 2. Continuous-center certificate for covered seats

Multiply world positions by 5. On the integer subgrid, project by
U=c x+d y, V=c y−d x, and round each projected center to integers a,b.
For each row, all markers with |U−a|, |V−b| ≤ h are strictly internal.

    c,d      h     address guard max(|ca−db|,|da+cb|)    raw classes
    1,0      2                  ≤32                         4,225
    4,3     12                  ≤791                      100,237
    4,−3    12                  ≤791                      100,237
    1,1      3                  ≤63                         8,065

Projected half widths are 2.5, 12.5 and 5√2/2; rounding costs <.5.
For the guard, multiply the center wall limit (35 minus projected world
half-extent in these units) by c²+d², and allow (|c|+|d|)/2 in the
numerator for rounding. This also bounds |a| and |b| by 241. On the
half-shifted subgrid use nearest half addresses (a±.5,b±.5) except for
diamonds where the projections stay integral. The verifier takes the
minimum over all rounded options, even mutually inconsistent ones.

**Boundary guard matters.** A complete axial window contains 5×5 points
per subgrid. For either rational hand the 25 consecutive U coordinates
and 25 consecutive V coordinates of a subgrid window contain exactly 25
projected lattice points: the two-dimensional integer transform has
determinant 25, and for each U there is exactly one compatible V residue
modulo 25. For the shifted subgrid subtract the fixed half-grid vector
first. Every point in such a window would be strictly inside the tile.
Therefore any option with fewer than 25 markers inside the open outer
box is impossible, not a cheap option. This removes 256 overincluded
raw addresses per rational hand. The replay counts points alongside
prices in the integer prefix arrays. For diamonds only the actual
in-box marker cost is used, safely ignoring any off-box points. The
final minimum is 1.000000002 on each of the four main rows.

For the seed orbit (now work in tenths), after subtracting (±46,±46)
the two unnormalized projections 3x±y and 3y∓x are even. The 45 markers
with both absolute projections ≤14 remain strictly inside through the
entire stated motion box by

    (14/(10√10) + .02√2) (1+.055) < .5.

The check uses outward rational bounds on both roots and explicitly
charges all eight center/sign choices.

## 3. Exact reduction of unrestricted centers AND angles

Work in tenths on the infinite checkerboard lattice. A square has side
10. Hold the finite set S of its interior markers. After the generic
common translation the set is unchanged under a sufficiently small
bearing change of this square, considered by itself. Use a generic
bearing for this incidence calculation, avoiding finitely many critical
angles below. This is not a physical rotation of a packed neighbor set.

Among translates of that single square whose interior lattice points
are all in S, minimize the sum of its local U,V displacements. The set
of feasible translates is closed (no point outside S strictly inside),
nonempty and bounded: every side-10 square covers a lattice point in
its interior, and S is finite. At the minimum there must be a point A
outside S in the **relative interior** of its left edge. Otherwise a
small leftward move introduces no forbidden point, since a point on
a horizontal edge stays on that edge. Likewise a point B outside S
lies in the relative interior of the bottom edge. The minimizing
square is only a way to extract a submask; it need not satisfy walls
or any pair constraints itself.

Set A to zero and D=B−A. Fold the angle to [0,45°] by a symmetry of
the grid and prices. The necessary support and interior tests are

    0 < U(D) < 10,      −10 < V(D) < 0,
    0 < U(F) < 10,        0 < V(F−D) < 10.

Here F ranges over all relative marker positions. Each difference
appearing is a checkerboard vector with squared norm at most 200, by
the square diagonal. The enumeration of F starts with that bound and
then applies both tests. For t=tan(angle/2), U(x,y) has numerator
(1−t²)x+2ty and denominator 1+t². V is the same formula on (y,−x).
All sign changes therefore lie among quadratic roots for U=0,10 on
the 317 vectors (negative 10 follows by negation). The verifier isolates
distinct roots with integer square roots and rational arithmetic, checks
strict separation, and uses one certified interior rational per cell.
This covers 56 open angular cells; critical bearings retain their original
marker sets by the infinitesimal incidence argument above.

These tests yield **1,224 distinct submasks**. Every parity-compatible
translation whose occupied markers are in the outer box is included,
even if A or B would be outside. There are **9,986,160** such translated
cases. Terminal submasks may not be realizable packings, which can only
lower the bound. The cheapest final submask costs .796215191.

With exactly four exceptions at least one must cost no more than
floor((189374393009−186×10^9)/4) = 843598252. Only 4,399 translated
submasks meet this threshold. All contain a marker of max-norm at least
51 in tenths. The angle cells from t=1/5 upward have minimum charge
at least .857151561; at equality use a generic perturbation from above.
The low-priced role must therefore have folded angle strictly below
2 atan(1/5) = atan(5/12), hence half-extent strictly below 17/26.
Taking the common translation back to zero yields the stated center
condition. In particular four generic new roles concentrated entirely
near the center cannot pay the deficit.

## 4. Physical positive and matched control

Generate a 7×7 centered diamond array plus 128 corner wall units at
nominal width 13.991990. For a held-out test insert the four seed roles
and three other full units of bearings .24, −.44 and .515 radians.
Compare to seven upright replacements at the identical centers. Remove
the union of the 36 labels that conflict with either treatment. Both
branches start from the very same 141 paid seats and end at **148**.
The zero-treatment 177 and the two 148s pass all wall/SAT checks and
the four pinned v20 routes below 13.992 after a center dilation of
1.0000002. These are calibration cases, not near-190 candidates.
The geometry is generated locally, not imported from a donor.

