# n182 → n184: why the crown fold loses three units

At W = 13.995 the tested straight junction holds **exactly 182**, the
folded one **exactly 179** when the retained centers and angles each
have independent ±.0005 freedom (per coordinate, radians). Both numbers
are counts of actual legal unit squares, and upper bounds in those charts.
No solver failure or choice of a finite contact menu enters the bounds.

Run from the G9 directory:

    python -B autoresearch/temp8/dotty_1/astra63_foldbound184/replay.py /tmp/check184.json
    cmp /tmp/check184.json autoresearch/temp8/dotty_1/astra63_foldbound184/proof.json

This needs C++17, pandas, pinned v20 tools, S13 and the two sibling
`astra63_fold184` control CSVs whose SHA-256 hashes are in the receipt.
It uses only the owned n182 donor and its new assemblies, not any n183
or n184 pose or outside construction.

## Paid inventories

Use the zero-based S13 n182 labels. Add L/2 to both literal coordinates,
L = 13.970916436214738. Set C = 13.994992 and D = C−L.

* Shift centers with x>5 and y>6 by (D,D).
* The 21-unit crown x<5, y>9 moves up D. In the folded case only,
  additionally reflect x to C−9−x and negate the angle. Tests use the
  pre-transform coordinates to identify each set.
* Remove the nine hinge occupants x<5, 7<y<9:
  #114,115,135,136,149,150,151,152,153. The retained count is 173.
  To reach 184 one needs **eleven** units back, not nine.
* In the wider release remove #87,88,154,134 as well. This leaves 169
  retained units and requires **fifteen** replacements.

All released and additional units may be replaced by **arbitrary**
centers and bearings anywhere in the box. Each retained role may move
independently up to the stated radius in x, y and angle modulo π/2.
No bearing, label, order, side or incidence constraints on replacements.

| Family | Held tolerance | Retained | Free upper | Total upper |
| --- | ---: | ---: | ---: | ---: |
| Straight, nine removed | .005 | 173 | 9 | 182 |
| Folded, nine removed | .0005 | 173 | 3 + 3 | 179 |
| Folded, nine removed | .005 | 173 | 4 + 4 | 181 |
| Straight, thirteen removed | .005 | 169 | 13 | 182 |
| Folded, thirteen removed | .005 | 169 | 13 | 182 |

The straight nine-role cap follows by inclusion in the thirteen-role
test. The sibling's straight 182 and folded 179 both pass interval SAT
(all 16,471 / 15,931 pairs respectively), walls and four v20 readers at
13.994994598998398. Each matched held coordinate and angle differs by
<.000004 from the relevant reference. Folded replacements actually split
3+3, so separate bounds are simultaneously attained. In the enlarged folded
cases 181 and 182 are **upper bounds only**, not achieved counts.
A successful n184 must depart from these charts even if all four lower
crown supports are sacrificed. This is not a bound for general n184,
nor for unconstrained release of the entire 30-seat arm.

## The fold's blocked middle, at ±.0005

To separate the two outer regions we must first exclude the shared
middle. The full-box center cover checks that every surviving cell
intersecting 2.25 ≤ x ≤ 2.61 lies inside 7 ≤ y ≤ 9 (39 coarse-test
survivors). Such a center lies above #148 and below reflected #88.

Fix the actual bearings and retained poses, and write H(t) =
(|cos t|+|sin t|)/2. On any separating unit normal (u,v) of either
square the threshold is R = .5 + H(Δangle). Orient the relative
displacement upward for each pair: from #148 to the new center, and
from there to #88. Call the respective horizontal differences d. Since
|d|<.4, R≥1 and the vertical differences are positive, a separating
normal must have v>0. The required vertical difference is then at least

    (R − u d) / v.

The minimum over the finite possible signed normals is concave in x:
each expression is affine for fixed actual poses and angles. The sum of
the two minima is therefore bounded below by the smaller of its values
at x=2.25 and 2.61. This argument is pointwise before relaxing the
poses, so taking outward bounds afterward preserves the conclusion.

`throat()` covers every possible new bearing by 786 closed intervals
of width .002 on [−.786,.786]. For each interval, both retained bearing
ranges, and each x endpoint, it uses the positive lower numerator and
upper v of every candidate normal. The two vertical requirements exceed
the maximum available center separation 2.293407425624301 by at least
**.02035109** throughout. Thus no new center may use this middle strip,
even though checking a pair of angular projections independently at poor
resolution left apparently usable cells.

## Why no fourth in either outer region

`verify.cpp` uses closed Cartesian covers of the complete possible
center box [.5,W−.5]². At the narrow tolerance the two tests retain
every surviving cell touching x≤2.25 and x≥2.61, respectively. Neither
side admits four. At tolerance .005 split at x=2.25 without deleting
any middle strip; neither side admits five. The thirteen-role test
is on the **whole box**, no partition. Boundary duplication is safe.

The fine widths for these tests are .030, .040, .075 respectively.
Each 8×8 group has diameter <1, so it can contain at most one center
since each unit contains a radius-.5 disk. A pair of cells in distinct
groups keeps an edge unless disk or separating-axis constraints rule
it out. DFS chooses group subsets in descending index order, pruning
any cell without a possible mate in another required group. A real
arrangement keeps every one of its cells under this procedure.

For each complete group set, enclose each remaining cell mask by its
Cartesian hull and union of possible bearings, reapplying disk and SAT
constraints. If necessary split one mask into two nonempty subsets and
exhaust both. Single-cell tuples are further bisected on their widest
coordinate and checked again. A surviving tuple at the .0004 cutoff,
or a search budget hit, **fails** the certificate. Narrow tests required
5 / 164 full group sets and 59 / 4,762 further interval checks. The
thirteen-role tests took 586 / 2,370 full group sets (straight / folded).
Every run had zero unresolved leaves. No optimization is needed.

## Rounding and SAT details

`verifier.py` encloses trig using integer intervals at scale 10^24.
Machin's formula and alternating arctan remainders enclose π/2. For cos
through degree 24 and sin through 25 on [−1,1], first omitted terms
are below 10^−24. Larger arguments use double-angle identities. The
C++ tables cover all 64 closed angular bins modulo π/2 with half-width
π/256 < .012272. No representative bearing or center is assumed exact.

Fold the nominal bearing difference into [0,π/4], subtract both angular
radii and clamp to zero to lower-bound H. Walls use H at the nominal
bearing minus .013. On two perpendicular nominal normals, let A,B
bound the maximum absolute midpoint projection plus box half-width
contributions. For turn radius t ≤ .012272, the larger possible true
projection is bounded by max(A,B) + t min(A,B), by |sin t|≤t. The SAT
threshold is reduced by 48 microunits after flooring. Center rounding
costs <2 and normal rounding <30 (component errors below one microunit,
relative coordinates below 15). Remaining slack covers both floors and
the turn correction. Disk tests add 2 microunits for held center rounding,
and a downward-checked integer square root forces a minimum separation
on one axis from the maximum possible separation on the other. Coordinates
are contracted only if the opposite ordering cannot work. Held-held
collisions may be ignored in the upper bound, a relaxation only.

