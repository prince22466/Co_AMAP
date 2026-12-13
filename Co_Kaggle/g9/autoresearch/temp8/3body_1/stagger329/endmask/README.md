# n328 donor: two one-ended capacity masks

**Inconclusive for n329.** With all 328 fixed, even an additional unit
incircle is excluded. On releasing one end, the planned diameter cover
fails on three of six parts below and five of eight above. A surviving
cell does **not** show that one, let alone several, units can be packed
there. No candidate placement, fit, score, lift or target n329 geometry.

## Scope, controls and observed result

Use only the literal n328 group of S13 (both input hashes checked).
The middle and every unlisted donor tile are fixed in the donor frame.
The two releases, never combined, are:

* lower: 3, 4, 6, 7, 8, 10. A net gain needs seven.
* upper: 257–260 and 290–293. A net gain needs nine.

For each release and coordinate let m,M be the smallest and largest
**retained center** coordinates. If the enclosing interval is [z,z+W]
and W ≤ 18.60953546485, retained incircles imply z ≥ M+.5−W and
z+W ≤ m−.5+W. Any new center is in [M+1−W,m−1+W]. For both coordinates
and each release, inventory.py checks with exact decimal input that
this interval lies in [.489,18.111]. This covers every allowed common
translation relative to the walls, including the intact host. It does
not allow individual retained tiles to move or the whole host to rotate.

| Mask | After incircle screen | After angular screen | Original center-cell controls |
|---|---:|---:|---:|
| Intact | 0 | 0 | no hole |
| Lower | 189,000 | 187,063 | 6 of 6 present |
| Upper | 195,527 | 193,633 | 8 of 8 present |

For every released donor center its original cell must remain possible.
This controls against a lost known seat, not against all false exclusions.
If an r-seat full release were capped at r, every subset release would
also have zero net gain: its retained seats can be counted among the r.
Neither full cap was proved here; no subset superiority follows.

## What was screened

The single run used one thread and 4.425 CPU seconds rounded up including
compilation, against 90 seconds. The center mesh is 1/256; closed grid
cells indexed 125 through 4636 on each axis cover the checked box.
The fixed-point scale is D = 2^23 ticks per unit; a cell half-step is
B = D/512 ticks. All center data are rounded to the nearest tick. Donor
sine/cosine are rounded after exact degree-80 Taylor evaluation. The
absolute remainder is ≤ 8^81/81! < 1/(4D); their total errors are below
one tick each. Normalized coordinates and dot products use integers.

1. For a cell and nearby fixed unit, project the midpoint displacement
   on both of the fixed unit's axes. Increase both absolute projections
   by the outward error below, then subtract 1/2, clamping each at zero.
   If the squared sum is strictly below 1/4, every possible incoming
   incircle cuts the fixed square. The local index window only limits
   which obstacles may exclude; ignored obstacles cannot cause a rejection.
2. **Angular masks did run** on all surviving cells. Fold square bearings
   to ±π/4. The 213 directions 2 atan(j/256), j=−106…106, cover the
   half-angle tangent interval with radius 1/512 (see static assertion),
   hence all angles with error ≤1/256 radian. Any true unit contains the
   concentric square at its rounded direction with side f=256/257,
   since |cos(error)|+|sin(error)| ≤ 1+1/256. This is a containment
   argument, not sampling point angles.
3. For each direction use both pairs of axes. With w the sum of absolute
   cosine and sine of the relative angle, SAT thresholds are (1+fw)/2
   and (f+w)/2. The smaller first threshold is used on **all** axes.
   The code floors w in tick units and subtracts 12 ticks: each component
   of either axis is accurate to a tick, so four products in the sum of
   absolute dot and cross products cost less than 12 ticks. The midpoint
   projection allowance is floor(1.415 B)+17 ticks: √2 B for cell motion,
   less than two ticks from center rounding, less than four ticks from
   axis rounding in the local windows, plus integer rounding slack. A
   direction is excluded only when all four absolute midpoint projections
   are strictly below the reduced threshold for one fixed obstacle.
   Only obstacles with midpoint distance <1.5 are used at this stage.
   The first unexcluded direction suffices to keep the cell. No angle,
   location or pair compatibility is asserted for those cells.

## Diameter screen and its limit

Use the donor axes of #3 below and #257 above for ordering only. Partition
midpoints in the first coordinate at midgaps between the specified groups
of anchor IDs. Subdivide each group into equal second-coordinate ranges
as in inventory.py. Each part's diameter is measured over **closed cells**.
Taking the convex hull of cell indices suffices: for index difference
(dx,dy), the squared extreme distance in mesh units is
(|dx|+1)^2+(|dy|+1)^2, a convex function of either endpoint. The exact
integer cut is <65,536, since two disjoint unit incircles require center
distance at least one. Receipt fields d2 and sizes follow these labels;
a label is an ordering reference, not a prescribed incoming pose.

| Ordered group | Part diameters, rounded |
|---|---|
| 4, 3, 7 | 1.32424, 1.32622, 1.11087 |
| 8, 6, 10 | .94684, .99050, .98911 |
| 257 | .01408 |
| 258 | .50584 |
| 260, 259, 290 | .95316, 1.00347, 1.13443 |
| 292, 291, 293 | 1.33250, 1.33200, 1.10572 |

The 1.00347 near miss is within the √2/256 ≈ .00553 difference possible
between midpoint and whole-cell diameters. The other seven failures
exceed 1.10: merely removing the corner allowance cannot close them.
These are broad *surviving masks*, not demonstrated physical openings.
Angular relaxation, fixed group cuts and independent treatment of cells
may all matter. There was no follow-on repartition or optimization.

## Replay

From this directory, standard Python 3 on Linux with g++/C++17, assertions
enabled. Supply the original S13 CSV if its local path differs:

    sha256sum -c SHA256SUMS
    python inventory.py ../../../s13.csv | cmp - receipt.json

The integer mask stream is hashed in memory; no candidate coordinates
are written. Timing diagnostics go to stderr and are not compared. The
manifest covers the original code and receipt plus this explanatory note.
