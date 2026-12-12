# n86 → n69 terminal recut: exact guarded maximum 68

This is a count certificate, not a local fit or a universal packing theorem.

**Chart.** In lower-left coordinates, take the pinned S13 n86 crop translated
by (+5.840267703748375,+3.6402677037483735) with C=8.820535407497. Use the
60 donor IDs in [0,C−1]×[0,C], allowing 1e−11 only to recover which raw IDs
define the chart. The JSON names the retained IDs exactly. Their guards are
centered at the translated raw coordinates, **not** at a dilated geometry.
Keep 56 of these slots: each center independently within ±.0005 per axis
and bearing within ±.0005 rad modulo a right angle. Release donor
**#48, #80, #81, #82** and the **entire** eight-unit appended wall band
#86–93. All other squares, including any extra, have arbitrary centers and
arbitrary bearings in the full square, with no restriction to the edge, to
old slots or to a finite angle menu. Container side at most **8.82720**,
outward of both S13 n69 (8.827194655729746) and the target (8.822194655729746).

**Result.** The 56 retained slots admit at most 5 more centers above y=3.35
and at most 7 at or below it. The two actual sibling controls achieve both
limits simultaneously: held and lapped 68, v20 width 8.8205393177647019
through all four readers. Both pass an additional outward interval check on
all 2,278 pair gaps, chart membership and walls. Thus the maximum is exactly
68 even allowing full recourse on all 12 movable units. The lower seven in
these controls are #48, #80, #81, #82, #86, #87, #88; the upper five are
#89–93. This is not a score gain. A genuine transfer has to move a protected
role outside its guard or change host. The larger #79 release did not close
in a separate 21-CPU-second pilot at 8.82220; no sign of feasibility is inferred.

## Replay

From Co_Kaggle/g9, run `python autoresearch/temp8/dotty_1/astra63_terminalbound69/replay.py`; append
`dotty_1/astra63_terminalbound69/trial` to regenerate the JSON. Enable normal
assertions. Requires g++/C++17 and the project's Python, NumPy, pandas and
v20 dependencies. The executable is compiled in a temporary subdirectory.
The two sibling CSVs (held and lapped) in astra63_terminal69 and pinned
submission_13.csv are hashed, not modified. The latter is read for n86 only.

## Upper shaft

Only the free units' radius-.5 disks are needed initially. Each held unit
contains a .9995-side square at the nominal bearing, since
.9995·(cos .0005 + sin .0005)<1. setup.py covers the full free-center box
[.5,8.32720]^2 by closed .0125 cells, rounding the last cells outwards. For
each held core it takes upper bounds on absolute projected center differences,
including the full cell, chart drift and arithmetic guards. If even the upper
distance from a candidate center to that core is strictly below .5, the cell
is excluded. The 29,401 survivors certify these one-sided implications:

* always x≥6.15;
* at y≥3.35, x≥7.9375;
* at y≥3.84, x≥8.3125.

For six centers above the cut in increasing y order the first pitch exceeds
.9 by unit disk separation, since the total x range is ≤.3897. The second
and subsequent centers therefore all lie in the tight last range. Each
corresponding square has horizontal half-extent ≤.5147 by the right wall,
so |cos a|+|sin a|≤1.0294 and it contains a concentric upright square of
side .971. The first disk projects onto the second such square's bottom
face (.3897<.971/2), forcing the first pitch to be ≥.9855. Each later pitch
exceeds .99989 by disk separation and x range ≤.0147. But
3.35+.9855+4·.99989>8.32720. Hence at most five.

## Simultaneous lower-pocket obstruction

The lower proof intentionally ignores every upper free unit. In
[6.15,8.3272]×[.5,3.35], term.cpp starts with 4×5 boxes of side at most .62.
Each has diameter <1, hence at most one center. Eighteen boxes survive unary
tests. Enumerate unordered subsets of eight distinct boxes, pruning a prefix
only when necessary conditions already fail. All closed boundaries are kept;
multiple possible assignments for a boundary point are harmless.

1. Cover angles modulo 90° by 64 adjacent closed sectors, half-width
   d=pi/256. An arbitrary unit in a sector contains a concentric square at its
   midpoint with side mu=1/(cos d+sin d). This is an outer feasibility test,
   not sampling: all true units are considered.
2. On each possible separating axis of a nominal core at angle a, the
   center distance must be at least s_a/2+s_b·H(a−b), with
   H(t)=(|cos t|+|sin t|)/2. Test the maximum absolute box projection on
   both axes of both possible core angles. For fixed-free, drop a sector only
   if all four axes fail against one guarded core or it fails a wall. For
   free-free, the common threshold mu·(.5+H(a−b)) is monotone in folded
   sector distance. Binary search returns a circular bit mask of possible
   partners on **either** axis; union both directions and retain only supported
   sectors at both endpoints. Skipping remote pairs is a relaxation only.
3. Independently contract intervals with true unit-disk separation. When one
   coordinate difference is bounded by d<1, the other needs magnitude at
   least sqrt(1−d²). Round this threshold **down**, checking its square with
   integers. Contract the other coordinate intervals only when one ordering
   is impossible. Intersect with wall bounds and repeat up to eight rounds;
   early termination never excludes a remaining option.
4. Recursively bisect the longest remaining coordinate with overlapping closed
   children. A width limit, timeout, or unfinished child reports nonclosure,
   never a proof. Here 899 complete coarse assignments survived preliminary
   pruning. The exhaustive test closed after 1,900,206 recursive calls,
   910,196 direct reduction rejections (others can close at unary child
   rejection), maximum depth 57. No feasible branch was left unresolved.

All trigonometric inputs are enclosed by integer intervals at 10^-24 scale,
Machin's identity with alternating remainder and Taylor remainders. C++
coordinates, normals and support constants are in microunits. Rounding each
component of a normal to within one microunit costs under 18 microunits on
two differences below 9. Two rounded obstacle coordinates contribute under
2.01 more, projection flooring under 1. The SAT thresholds are decreased
by 24 microunits, alongside the full physical guard. The separate disk-grid
projection adds 22 microunits and rounds upward; C++ held centers for disk
contraction are padded by 2 additional microunits. Products and squares
remain in signed 64-bit range. No floating optimizer status is used.

