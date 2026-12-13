# n211 → n212: where a new seat must come from

**No 212 and no score change.** Work in the closed box [0,15]². An
admission is a whole unit square at any center and bearing, not a counted
vacancy. No target packing or external coordinates are used.

## Result A: a six-role minimum anywhere, not a patch guess

Center S13 n211 by its bounding-box midpoint at (7.5,7.5); write Q
for this reference. Each retained role independently permits ±.010
per center coordinate and ±.010 radians modulo π/2. If 212 units fit,
at least **six** Q neighborhoods must be vacated. This is a geometric
matching condition on **positions**, not on the names of tiles. The
remaining 206 or more positions cannot all be kept, even if the departing
tiles and the extra one are arbitrarily reassigned, translated and rotated
anywhere. It does not say that six will suffice or that six bearings alone
must change. It places no rigidity or group phase requirement on retained
roles.

### Why these finite checks cover arbitrary choices of up to five seats

1. Every unit center belongs to one of 490,000 closed .020×.020 cells
   covering [.5,14.5]². Assign it any one at boundaries. Attach to each
   cell a subset of Q roles which **certainly** intersect the interior
   of a proposed unit centered there. Either the two .5-disks overlap,
   or the proposed disk intersects the guarded oriented host square.
   `hit` uses upper bounds on distance even after independent host motion.
   It is fine to omit other blockers. Every cell gets a nonempty tag; no
   tag has more than five entries in this instance.
2. Suppose k≤5 roles depart. For the k+1 free centers all tags are subsets
   of those k roles. Take an inclusion-minimal subcollection with more
   centers than its tag union H. It contains exactly h+1 centers where
   h=|H|. Every proper subcollection has union at least its cardinality,
   every H role occurs at least twice, and the incidence graph is
   connected. These claims follow respectively by removing one center,
   using minimality, removing a center owning a private role, and summing
   connected components. Join each tag's members by a star. H is connected
   in that graph, even if the **actual release set is disconnected**.
   `visit` fixes the smallest index, keeps all its descendants' frontier
   neighbors and permanently forbids already-considered alternatives at
   the same branching point. It visits all connected H of sizes 1…5.
3. For each H keep all cells whose tag is contained in H, not just cells
   lying close to the H centroid. A seat can occupy a rectangle at most
   once when its diameter is <1. Upper bounding the possible distance
   between two rectangles gives an edge only if a pair could coexist.
   The first two filters use coarse grouped rectangles and complete
   clique search. Overflow of the 63-node shortcuts is deliberately
   classified as **unresolved**, never a rejection.
4. `branch` bisects the tag-specific cell tree to diameter <1, enumerates
   all h+1 compatible nodes and enforces the incidence requirements in
   step 2. `room` recursively refines conflicting node pairs. A still-open
   leaf is a *possible* assignment, not a witness. After this disk-only
   return filter 3 triples, 21 quartets and 121 quintuples remain.
5. Extra releases matter. When h<5 a true departure set may also remove
   up to 5−h **other** seats. For each surviving H the code first discards
   all non-H obstacles outside a local shortlist, which is deliberately
   generous. It then tests all subsets of the shortlist of size 5−h
   removed (or all if fewer exist). This includes a relaxed version of
   every smaller removal. At h=5 no further release is possible. The
   145 + 248 + 121 extended cases use full angle-bin separating-axis
   alternatives on those remaining roles and on the h+1 free pieces.
   A cell in H is never charged against any removed seat. All close.
   Relying on rigid n211 or checking only the h roles without their spare
   deletions would not prove this bound.

| h | connected H | tag incidence precheck | coarse 0 open | coarse 1 open | disk tree open | extended checks | open after SAT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 211 | 211 | 0 | 0 | 0 | 0 | 0 |
| 2 | 778 | 419 | 252 | 5 | 0 | 0 | 0 |
| 3 | 3,662 | 1,192 | 967 | 55 | 3 | 145 | 0 |
| 4 | 19,103 | 5,282 | 4,506 | 481 | 21 | 248 | 0 |
| 5 | 105,518 | 22,620 | 20,545 | 3,265 | 121 | 121 | 0 |

## Result B: even completely rebuilding these two nine-seat ranks is short

Before cutting, set y of labels 7+i (i=0…3) to Q[138].y−2+i.
This lowers roles 9 and 10 by more than .15, far outside Result A.
It is physically legal with the other 207 unchanged, as the reset control
checks. Remove the following two lists of zero-based labels:

    11  12 136 174 178 104 106 108 187
   140 141 172 175 163 105 107 185 162

This leaves 193 independent roles. To pay 212 we need 19 returns,
including any pin retained here. The optional upright S is at
(Q[4].x+1, Q[138].y+2) and T is at (Q[103].x−1, Q[103].y). No
restrictions remain on the locations, ranks or bearings of any unpinned
returns. Here d applies independently to each x, y and angle (radians),
for **every** guarded role and pin.

| extra pins | d | surviving cells | free returns at most | total at most |
|---|---:|---:|---:|---:|
| none | .010 | 6,705 | 18 | **211**, attained |
| S | .005 | 5,788 | 16 | 210 |
| T | .005 | 5,838 | 17 | 211, upper only |
| S + T | .005 | 5,065 | 15 | 210 |
| S + T + original 104,105 | .0016 | 1,716 below y=10.5 | **8** below cut | see below |

For the last row, the independent upper-half certificate in
`../astra63_birth212` gives 4 for centers y≥10.5 at d=.001 around
the lower-left normalized donor centered in the 14.998993 workbox.
That reference is displaced by −.0005035 each way from ours (S13
bounding widths agree to 1e−12); .0016 covers that chart. Hence on
the common guarded chart **193 + 4 + 8 + 4 = 209**. A center on the
cut can be assigned either side. The matched paid placement is checked
here at all 21,736 pairs: among 197 guards its maximum displacement
from the shifted chart is <.000005, the other 12 actually split 8+4.
The lower-half bound is proved here; the upper-half proof is separate.

### Dynamic program, not a sum of independent apertures

`dp.cpp` uses .035 cells (.045 in the lower-half check) in the entire
allowed rectangle. Sort surviving cells by original row then x, not by
the true coordinates inside a row. Any physical set gives a subsequence
of distinct cells, each compatible with the preceding **two**. DP retains
the longest such subsequence per last two cells; when adding j to a path
ending at i, take the best predecessor p with the pairs (i,j) and (p,j)
both allowed. It ignores earlier conflicts, and even permits separate
bearing choices per pair, so the optimum is an upper bound. Prior rows
at least 1.5+pitch behind j have no compatibility tests left, now or
at any later row. Collapse them to their best value; this prefix grows
monotonically. The entire two-rank envelope is coupled: no seat is
credited twice because it can serve either side.

## Arithmetic and calibration

All tabulated controls use the pinned S13 and v20 readers. Original and
reset controls are independently generated, expanded by 1.0000002 on
centers to absorb serialization error, checked against all 22,155 pairs
and walls, and pass all four routes at 14.993552425009374. This is not
a better 211. The matched physical 209 uses the local linked-arm file,
translated by (−7.5,−7.5) exactly before our physical checks.

The pinned interval helper encloses trigonometry and π/2 at scale
10²⁴. SAT and disk code uses integer microunits. Normals and references
are rounded with error strictly below 1 microunit. In the initial
mandatory-tag test, each coordinate includes one extra unit for center
rounding, both local projections get 5 extra units (at most 3 units
normal error from |dx|,|dy|≤1.5), and angular drift adds cross-projection
times its radian bound, rounded up. The exterior distance to a unit
square in those coordinates is the norm of the positive excess over .5.
The tests demand **strict** disk penetration.

In `geometry.hpp` arbitrary orientation is covered by 64 complete bins
modulo π/2, half-width ≤.012272. A face separator requires projected
distance ≥(1+|cos Δ|+|sin Δ|)/2. The table uses the smallest folded
difference after both angle guards, rounding down then subtracting 48
microunits. For either basis the larger projection after rotation is
bounded above by max(A,B)+δ min(A,B), using absolute projection upper
bounds A,B in the bin's central frame. For every actual separator, the
integer estimate is within the allowed slack in the safe direction:
coordinate and unit-vector errors cost <8 units per projection on a
tested near pair, directed integer truncations cost <3 more, and δ<.013.
Far pairs are immediately accepted. Wall half-extents are lowered by
.013, greater than the bin half-width. `clip` only propagates necessary
unit-disk separation using a square root rounded down and checked by
integer squaring. Empty bearing bins or impossible separations alone
justify rejection. The same SAT kernel is used for both certificates;
neither prescribes which face has to carry.

## Replay

From Co_Kaggle/g9, with GCC/libstdc++17, Python, pandas and the pinned inputs:

    python -B -m autoresearch.temp8.dotty_1.astra63_birthbound212.replay /tmp/check212.json
    cmp /tmp/check212.json autoresearch/temp8/dotty_1/astra63_birthbound212/receipt.json

Seed 0, no stochastic steps. One worker, example CPU including compilation
and children 13.43 s; largest single-process RSS 141,380 KiB. No fitter,
external coordinates or score submission. No test of sufficiency for
six departures, no claim of impossibility beyond the respective charts.

Independent portable replay reproduced the receipt byte for byte: SHA-256 `306f972a53336d39c5b77fbd06a35369fb2b3a9aea1e397ca08474e13155bd2d`. It used 12.86 CPU seconds and 141,432 KiB peak per process.
