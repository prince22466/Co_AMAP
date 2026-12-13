# n264 → 265: the bill comes due on opposite banks

In the tested mixed-bank exchange, **264 is the exact maximum** at
W = 16.777. The result allows completely free reconstruction of the entire
seven-seat shelf and ten roles on its two ends. It does not rule out 265
with another set of supporting roles. No n265 coordinates are used.

## Reproduce

From Co_Kaggle/g9:

    python -B autoresearch/temp8/dotty_1/astra63_birthbound265/replay.py /tmp/check265.json
    cmp /tmp/check265.json autoresearch/temp8/dotty_1/astra63_birthbound265/receipt.json

C++17 with GCC, Python, the local v20 readers and pandas. Inputs and
hashes are in the replay/receipt. Seed 0, no stochastic steps, one
worker. Example replay: 10.37 process CPU seconds including compiler
and children; peak individual process 71,120 KiB. Optional discovery only:
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B autoresearch/temp8/dotty_1/astra63_birthbound265/find.py /tmp/prices265.json`
uses NumPy/SciPy HiGHS to search for a point certificate (1.32 process
seconds). Solver status is never used in the proof; different optima
need not match this particular certificate.

## Paid geometry and the necessary extra change

Use the zero-based owned S13 n264 row labels. Add
(16.776993 − 16.772168302260265)/2 to each original x,y to get Q.
Fold bearings modulo π/2. All bounds below use the closed square
[0,16.777]² and allow each retained reference **independently** to move
by ±d per coordinate and rotate ±d radians (not degrees). A return can
be any unit anywhere at any angle; the proof imposes no bank, identity,
ordering, contact or phase assumptions on returns.

Remove shelf 114,105,104,109,110,115,116 and both bank cohorts
(5,16,23,15,31,166,175) and (77,82,97). This leaves 247 registered roles.
At d=.010 an n265 would need **18** full returns, but:

* West x≤7.40: at most nine. Of the closed .05 cells, 1,554 survive,
  in 42 groups. Of 126,187 DFS calls, 858 ten-group sets reach final
  testing. All 82,056 recursive mask tests resolve.
* Middle 7.40≤x≤8.30: all 372 surviving .02 cells are inside
  [7.4,8.3] × [7.96,8.30]. Its diameter squared is .9256 < 1;
  it can hold at most one center.
* East x≥8.30: at most seven. 1,095 cells in 32 groups; 5,930 DFS
  calls, 59 eight-group sets, 14,835 recursive mask tests; none
  unresolved.

Even giving side-by-side capacities full credit and ignoring any
cross-cut clashes, 247+9+1+7 = 264. A center exactly on a cut can be
assigned either way. The physically returned counts for the unchanged,
raised, small-pivot and steep-pivot controls are respectively
(9,1,7), (9,1,6), (8,1,6), (8,1,6). Thus the first case reaches all
three bounds together. A 265 in this corridor must **also** break at
least one of the other 247 role neighborhoods, not just choose a
different payment for these 17 units.

## Why the transmission loses a seat

Tighter charts cut at x=8. Let X_i for i=1,…,7 be upright at
(Q111.x − 8 + i, Q114.y). Compare actual projected and old trunks:

| Extra retained on top of 247 | d | West cap | East cap | Total cap | Physically attained |
|---|---:|---:|---:|---:|---:|
| old shelf | .005 | 7 | 3 | 264 | 264 |
| X1…7 only | .005 | 7 | 2 | 263 | 263 |
| X1…7 only | .020 | 7 | 3 | 264 | 263 (upper not shown tight) |
| X1…7 + small X0 | .004 | 5 | 2 | 262 | 262 |
| X1…7 + steep X0 | .005 | 5 | 2 | 262 | 262 |

Crucially X0 is a **free** seat for both X1…7-only bounds. Even giving
it up entirely to refill the other end cannot reverse the east loss
in the .005 chart. The final two bounds inherit the east cap from the
X1…7-only .005 test. Pivots are centered at (5.245811,8.551637,−.059333)
and (5.108342,8.568477,−.443749), respectively. The sibling's physically
solved pivot coordinates are inside these tubes.

The small pivot leaves one false west slot that coarse angular bins alone
do not decide. The west subdomain x≤4.70 admits ≤5. At x∈[4.70,8] the
58 surviving cells lie inside [4.70,5.30] × [9.54,9.60], vertically
between X0 and #32. For fixed bearings and centers of the obstacles,
one pair's minimum required vertical separation is

    min over candidate signed SAT normals n with n_y>0
        ( 1/2 + H(relative angle) − n_x Δx ) / n_y .

Here H(t)=(|cos t|+|sin t|)/2. Horizontal displacement is <1, so a
nonpositive n_y cannot separate, and all numerators are positive.
The minimum of affine functions is concave in the free center's x.
The **sum for both obstacles at the same angle and x** is concave
too, so its minimum over the strip is attained at one of the endpoints.
The replay bounds both endpoints, the entire bearing circle split into
1,024 closed bins, all independent ±.004 pose deviations, and the maximum
available height. Required height still exceeds available height by
≥.000421710368. Ignoring the shared x or angle could miss this.

## Independent pressure screen, no frozen axial roles

A separate necessary condition at W≤16.777 allows *any number* of freely
placed near-axial roles (within .0001 rad of upright), plus *any subset*
of the 78 owned nonaxial windows at their **raw** S13 x,y ±.030 each,
bearing ±.010 rad. No 247-seat host or shelf is required in this test.

Use 48 ticks per axis: .9999 floor(j/3) + (.78,.889,.998)[j mod 3],
j=0,…,47. Every near-axis square contains a central square of side
.9999 strictly inside, since .9999(1+.0001)<1. Each such interval in
[0,W] contains a run of three consecutive ticks (repeat pitch .9999;
first three <.9999 and last three >W−.9999). The verifier checks every
one of 46² three-by-three products hits one of the 258 listed point
prices. For a nonaxial role, project each marked point to the nominal
unit frame. If the maximum absolute projected component is h, then

    (h + .030 (|cos θ|+|sin θ|)) (1+.010) < 1/2

suffices for interior ownership throughout its entire tube. This covers
all but six roles, which are instead each assigned a private unit charge:
**5,9,26,47,79,102**. Each such tube holds at most one center by diameter.
Strict interior points cannot be double claimed. Thus 258+6=264 is
sharp (the padded source is inside), and omitting r of the six private
roles requires at least 1+r genuine off-class units to reach 265.
In particular releasing #5 without restoring its tube requires two,
not just a single new tilt.

The screen by itself is **not** a proof against arbitrary new units.
A diamond at (1.38895,1.38895) misses even the entire 48² product but
overlaps five actual Q roles #132,140,141,142,150. This is the decoy
for relying on price alone. The simultaneous chamber proof above,
not this price test, covers fully unknown additional units.

## Geometry verifier and arithmetic

Sibling assemblies in astra63_birth265 (hash-pinned) are *lower*
controls. The raw S13 donor is used to specify the chart. The source
calibration is its slightly padded sibling version, not a claim that the
literal unpadded CSV survives every parser. For each of five controls
the verifier independently checks all pair and wall margins by directed
intervals at scale 10^24, then decimal, Python float repr, pandas default,
and pandas round-trip v20 paths. It checks ordered anchor matching to
<.00001 per coordinate and radian. No upper test assumes the physical
control is representative of untested motions.

Upper tests use closed cells of candidate centers, never sampled centers.
The C++ checker adapts the independent junctionbound132 interval kernel:
unit squares contain radius-.5 disks. A subunit maximum difference along
one axis forces a minimum difference along the other by a downward-checked
integer square root. Contract coordinates only on a forced ordering.
For each square orientation cover all 64 closed circular bins mod π/2,
half-width π/256 < .012272. SAT requires separation along at least
one of the four face axes. Lower the folded angular distance by both
angular radii, clamp at zero, and evaluate 1/2+H there; H is increasing
on [0,π/4]. Wall supports are reduced by .013 from nominal bin centers.
For upper absolute projections A,B on perpendicular axes, the turned
maximum is ≤max(A,B)+t min(A,B) for radius t≤.020. Both possible face
owners and every sign are retained. The nominal normal components and
held coordinates have <1 microunit rounding error. Relative components
are below 17 units each, so normal error costs <34 microunits, center
error <2; the projection floors, angular correction and rounding fit
within the 48 microunits subtracted from the support thresholds.
Held disk radii in center space add two microunits of uncertainty.
The Python interval core encloses π/2 by Machin's alternating series
and sin/cos by Taylor remainders with directed integer arithmetic.

Each 8×8 group of fine cells has diameter ≤.4√2<1. Test every surviving
cell pair across groups for possible simultaneous disk and SAT separation,
preserving any compatible angle pair. Enumerate group sets in descending
order and repeatedly remove unsupported cells. For each complete group
set, enclose each slot in its current cell envelope with unioned angles,
retest, and bisect a non-singleton slot's cells if necessary. No assignment
can be removed without violating a necessary condition. Survivor, integer
overflow, or budget exhaustion fails the proof; none occurred. Only the
displayed scopes are certified. The caps do not improve any benchmark.

