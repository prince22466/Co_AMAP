# n294 → n295: charge the same two-dimensional gaps

**Result, not a score gain.** For width at most **17.693043** (rounded
out from the requested gate), a legal 295 must include **at least two**
units outside the following classes, in the same box-centered frame.

* Near upright: any center, angle within .0002 radians of an axis.
* Near diamond: any lattice position U integer, V half-integer, with
  U=(x+y)/√2, V=(x−y)/√2. Each center may move independently by ±.003
  in each world coordinate; each bearing may vary ±.004 radians about 45°.

No connectedness, row, edge or contiguous strip condition. No fixed count of
either type. Empty slots are free. The argument allows arbitrary choices
among all 288 in-range diamond locations, far beyond the original 120.
It applies after a common quarter turn as well. It is not a bound for
general off-register or multi-bearing reconstructions. The two outside
units might be distinct in position alone, angle alone or both. The result
does not say that two are sufficient.

## Reproduction

From Co_Kaggle/g9:

```
python -B autoresearch/temp8/dotty_1/astra63_inversebound295/replay.py /tmp/check295.json
cmp /tmp/check295.json autoresearch/temp8/dotty_1/astra63_inversebound295/proof.json
```

The replay checks a portable **integer** certificate; no LP software or
infeasible solver status is needed. Optional find.py with SciPy looks for
a dual and saves it only after integer verification (pass a separate output
path to avoid replacing the checked-in witness). Multiple valid certificates
are possible. Only submission 13 rows with n=294 are used for geometry.
The literal donor, including all 43,071 SAT pairs, passes each of the four
pinned metric paths at 17.656854249492398 decimal. A second paid control
spreads centers by 1.00030, independently alternates the bearings ±.00010,
and restores four withheld seats with new ±.000014/±.000012 offsets in x/y.
All 294 pass again at 17.66195130076708 rounded up. These are calibration
and restoration witnesses, not 295. No external coordinates or fits.

## 1. Reduce to material which must be present

Use integer units 10^−7 for the proof, with outward published parameters
shown here in unscaled units. W=17.693043; z=.9998; p=.99979; r=.698.
The trigonometric checks use directed 10^−24 intervals. Every near-upright
contains a centered axial square of side z, since z(cos .0002 + sin .0002)<1.
Every near-diamond contains an L1 ball of radius r about the **rounded ideal
slot**, because

    √2 (cos .004 + sin .004) (r+.0060001) < 1.

The .0060001 covers both independent shifts and nearest-integer rounding
of both coordinates. Integer square comparisons check every rounding.
Two occupied labels cannot share one slot. A nominal slot with
|U|+|V|≥12.5 would put one world coordinate at least 12.5/√2−.003 from
the origin before the half-unit wall allowance, so |U|+|V|≤11.5.
There are 288 slots. The 120-diamond donor occupies |U|≤7, |V|≤3.5.

## 2. Coupled gap-incidence certificate

A center of a z-square is in [−C,C]², C=(W−z)/2. Put B=C−8p.
Break each axis at jp+{−B,0,+B}, j=−8…8. The 51 sorted endpoints include
both walls of the center domain. They give 50 strips; every three consecutive
strips span p<z. Assign any boundary-center tie to just one closed cell.
A block of three strips by three strips admits **at most one** near-upright.
A cell represents a simultaneous x and y choice; it is not legal to move
on one line to relieve a deficit while counting a different placement on
the perpendicular line.

For a cell [a,b]×[c,d] and rounded nominal slot (s,t), set

    D = max(0,s−a−z/2,b−s−z/2) + max(0,t−c−z/2,d−t−z/2).

This is the maximum L1 distance from the slot to an axial z-square with
center in the cell. If D<r, **all** such centers conflict with that slot.
Hence the slot plus all cells of any one 3×3 block passing this test form
a clique (capacity one). Pure blocks are also cliques. This is stronger
than summing independent stripe capacities.

Weight each of 116 donor slots at .999, each of 168 non-donor slots at
1.001, and all other nodes at 1.000. The four unpenalized donor slots are
(U,V)=(±4,±.5), labels #230, #245, #222, #237. dual.json contains 476
weighted blocks [x-index,y-index,slot-or-minus-one,integer coefficient].
The verifier expands each by identity, transpose, inversion and their
product; it recomputes every transformed clique, with **no** symmetry
assumption on occupied variables. Across the 1,904 resulting inequalities,
all 2,788 variables receive at least their specified weight, and the total is

    1,175,536,000,904 / 4,000,000,000 = 293.884000226 < 293.885.

Thus for N in-class pieces the charged cost is at least N−.116, proving
N≤294. Equality in count forces every one of the 116 penalized donor slots
and **zero** exterior slots: either a missing penalized slot or an extra
exterior slot adds at least .001 over 293.884.

## 3. Invert the remaining four choices by actual gap floors

Probe each dimension with 17 parallel lines jp+a, j=−8…8,
a∈{−.151,+.151,−.05,+.05,0}. Each single set of 17 lines hits the open
interior of every axial z-square at least once: interior pitch and end
clearances are strictly below z. For a vertical line x, the occupied
interval of a retained diamond at (s,t) has half-length r−|x−s| if positive.
On each line, sort these disjoint intervals, form the individual free gaps
(including both wall gaps), and charge sum of floor(gap/z). The sum across
lines is an upper bound since the interior chord of an axial z-square costs
z wherever hit. Take the minimum over both orientations and all shifts,
always for the **same** retained set.

For the intact donor the line counts [17,15,13,11,9,7,6,6,6,6,6,7,9,11,13,15,17]
sum to exactly 174. Deleting any one exceptional slot still caps the number
at 174, not 175. For two deletions the bound is 174 or 175; for three it is
175. All four deleted give 176, not 178. Pooling gaps before flooring would
give 178 in that last case, hiding the deficit. The replay verifies all 16
cases and saves the ten per-direction counts for each. Thus the only possible
294 inventory in the classes has **all original 120 diamond slots and 174
near-uprights**, not necessarily the original placements.

## 4. A 295th arbitrary entrant is still impossible

A legal 295 with at most one off-class piece would leave an in-class 294.
On the six 17×17 marker grids, each of pitch p, choose phase pairs

    ±(.151,−.151), ±(.151,.131), ±(.131,.151).

Each of the 174 axial inscribed squares contains an interior marker on
**each** grid by the same strict pitch and wall test. On each grid the
120 guaranteed diamond balls already contain 115 distinct interior
markers. Their union with the 174 axial claims uses all 289 markers, with
no multiple ownership possible in a hard packing.

Any unit square, regardless of angle, has an open disk of radius .5
about its center. The 6-grid union covers the full possible entrant-center
box [−(W−1)/2,(W−1)/2]² by open radius-.5 disks about the markers.
For the exact check, index each coordinate by its nearest jp with j
clipped to [−8,8]. Interior coordinates have residual in [−p/2,p/2];
at either boundary the exterior side stops at (W−1)/2−8p. The replay checks
the nine resulting rectangle types, using only the marker shifts at
neighbor indices still inside the grid. It recursively subdivides until
all corners of each leaf are strictly within one marker disk. Convexity
covers the entire leaf. The 180 leaves finish by depth seven, with largest
certified squared distance .24896682011981 < .25.

Consequently even a free-angle entrant would claim an already occupied
interior marker. A new search should pay **two or more** outside pieces
together, rather than seek a single isolated extra position.
