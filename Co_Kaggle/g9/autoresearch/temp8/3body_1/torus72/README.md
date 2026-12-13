# Opening a 72-square torus: more seam changes hurt all four matched attempts

**No score gain.** The 20 full-count cuts are legal on all three pinned v20
parses. The smallest guarded square enclosing any of them has side
**9.055376637173497**, worse than the ordinary 9×8 grid's 9. The numerical
attempt to close both walls to 8.980 did not produce a legal 72. Its least
bad high-change endpoint still had **140 overlapping pairs**; its matched
low-change endpoint had 136. These are counts at those endpoints only,
not lower bounds. No final LP, angle refinement, score offer or upload.

## What was opened

There are no imported pose files. Unlike the earlier fractional marker
test, this is a physical periodic packing of *all* units. There are no
holes chosen from a larger field as in the n75 dislocations and no fixed
fourfold central diamond or corner caps.

A precursor explains the change of winding. In tile axes the ordinary
unit grid modulo (12,0),(6,6) has area 72. The equivalent orthogonal
periods (6,6),(−6,6) give a square torus of side 6√2. Cutting in those
directions gives the 12×12 checkerboard of 72 diamonds at pitch 1/√2,
of ordinary enclosing side 13/√2. It is not necessary to sacrifice any
units to change the winding. During each move let t go from 0 to 1;
reindex the full integer grid after each move:

* Shift row j by t floor(j/3) horizontally. Periods become (12,0),(6+2t,6).
* Shift column i by −t floor(3i/4) vertically. Periods become
  (12,−9t),(8,6−6t), equivalent at the end to (8,0),(4,9).
* Shift row j by t floor(4j/9) horizontally. Periods become (8,0),(4+4t,9),
  equivalent at the end to (8,0),(0,9).

These are translations of whole rows or columns, **not shears of the
individual squares**. The spatial period differences follow by subtracting
the two floors over one period. The perpendicular spacing of neighboring
rows/columns stays 1, each area stays 72 and the integer grid returns at
each handoff. The final rectangle opens directly into the 8×9 grid.
This identity is mathematical, not a scored intermediate trajectory.

Now orient the rectangular torus 9 across, 8 up. Write c=cos θ, s=sin θ,
c>s≥0, P=1/c. Use centers i(c,s)+(0,jP) for integers i,j. In tile
coordinates they read (i+j tan θ,j), so they still tile the plane.
Periods are (9c,9s),(0,8P). Opening the first seam leaves nine columns
i=0…8 on a cylinder; the second cut unwraps eight units per column.
When sc=1/q, P=qs. The resulting centers, up to translation, are

    (ic, ((i+k) mod q)s + jP),  i=0…8, j=0…7.

Here j is the *ascending rank after opening*, not a fixed physical
identity through a change in cut. At a carried seam the same-rank
difference changes from (c,s) to (c,−(q−1)s). The longitudinal
projection drops from 1 to 1−tan θ; the transverse projection changes
from 0 to −1. All eight old tests switch by tan θ, **.1125178** at q9.
This is a genuine change of active contacts, not saved box width.

Every q9 guide also breaks all nine-wide long-chord barriers. By the
linear taper of a unit square at θ, the center offset band giving chord
≥8.98/9 has width c+s−2cs(8.98/9)=.88381320…. All y centers are
spaced s apart, and 8s=.89449797… is larger. Vertically the same band
is narrower than c and so can reach only one eight-tile column.
Eliminating these two obstructions did not suffice.

| q | Opened X | Opened Y | # cuts checked |
|---:|---:|---:|---:|
| 9 | 9.055376 | 9.044211 | 4 |
| 8 | 9.054272 | 9.056304 | 6 |
| 7 | 9.050084 | 9.074220 | 4 |
| 6 | 9.039489 | 9.102494 | 2 |
| 5 | 9.014466 | 9.151292 | 2 |
| 4 | 8.952151 | 9.248135 | 2 |

Unguarded X=9c+s, Y=8P+c. q4 does get X below 8.980 but misses Y by
.268135. Every guide was separately guarded on centers by 1+3×10⁻⁸
and checked before search. These are reference cuts, not the outputs
of successful compression.

## Paired search

[PLAN.md](PLAN.md) freezes the schedule, variable bounds, matching,
loss, gate and work cap. At each step select a cut maximizing or
minimizing the change in carried seam columns from the preceding guide;
both arms have the same menu, number of seams and total number of wall
owners per axis. The low-change arm can still be forced to change its
seams. Total seam-set symmetric differences were **11,11,11,11**
versus **9,5,5,3**. Each pair ends at the *same* q4 reference.
Equal search budgets give no guarantee of optimal register selection.

Prior center and angle deviations are carried at 75% into the next
reference; all 216 variables then move freely in the specified box.
There are no inherited separating planes. The unwrapped guides are hard
solutions individually; interpolation through the numerical states is
**not** claimed collision-free. The C++ loss is the team's bevel kernel
at zero bevel with wall weight reduced from 2 to 1, including gradients.

| Seed | Minimum-change worst / second | Maximum-change worst / second | Switched rails, min / max |
|---:|---:|---:|---:|
| 1 | .025733 / .025581 | .026831 / .026382 | 5 / 5 |
| 2 | .031288 / .029474 | .032180 / .029959 | 4 / 4 |
| 3 | .026202 / .025426 | .028220 / .026201 | 3 / 4 |
| 4 | .029127 / .027290 | .032054 / .028847 | 5 / 4 |

For seed 1 the two worst defects are the positive y wall of tile 23 and
the pair (22,23), in reversed order across arms. The best high-change
endpoint has 21 wall excesses besides its 140 pair clashes; low-change
has 22 besides 136 (counts >10⁻⁸). Neither switches rails 0 or 1.
**Every** endpoint misses rail 0. No result passes the joint gate
(.001/.00075 and 7 switched rails). The common q9 start plus five
paired stages per seed used 44×360=15,840 loss evaluations in about 2.3
process CPU seconds including compiler subprocess. This is a finite
negative comparison, not a bound for unrestricted cuts or packings.

## Recheck without a fit

From this directory in the G9 workspace:
```sh
sha256sum -c checksums.txt
./run.sh out audit
```

[Audit](out/audit.json) checks 24 CSVs (20 references and four q9
initial-state copies) on decimal, pandas round-trip and pandas default
through pinned v20. It independently rebuilds vertices and projections
for 132 frozen stages/substages, each with 2,556 unordered pairs and
288 separate walls, and verifies the register choices and rail tests.
The remaining states include overlaps and are diagnostics only.
[Result](out/result.json) records both worst violations, parser receipts,
seam histories, each rail's signed tests and function counts. The
compressed arrays are not a submission. For reproduction only,
`./run.sh NEW_DIRECTORY trial` expects the existing G9 metric and solver
helpers, NumPy, pandas, SciPy and g++; generated kernel.so is disposable
and is not part of the receipt. No new trial is needed for the audit.
