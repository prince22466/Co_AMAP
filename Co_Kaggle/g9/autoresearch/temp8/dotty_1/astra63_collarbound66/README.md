# n50 → n66: counting both walls and the shared elbow once

At W ≤ 8.651855, keeping the 37 specified roles caps this whole family at
**65**. This tolerates independent ±.012 in x, y **and radians** on every
kept seat. All other centers and bearings are free anywhere in the box.
Both controls attain 65, including the interlocked two-tooth alternative.
The bound also applies at 8.5768 but does not state that the linked layout
fits that width. No n66 candidate or score change.

Replay from the G9 directory with Python, pandas and g++ (C++17):

    python -B autoresearch/temp8/dotty_1/astra63_collarbound66/replay.py /tmp/check66C.json
    cmp /tmp/check66C.json autoresearch/temp8/dotty_1/astra63_collarbound66/proof.json

Requires the pinned S13 n50 data, v20 tools and two sibling CSVs
identified by SHA-256 in the receipt. No new or external pose source.

## Chart and count

Normalize the literal S13 n50 positions by adding 53/14 to x and y.
Ordering is the zero-based square_id. Free all 13 outer donor posts
with x or y > 53/7−1: 6,7,8,9,27,28,29,30,32,33,37,40,42. This leaves
16 tilted roles (17…26, 44…49) plus 21 axial, including #31. The 13
releases must be repaid in addition to the 16 net additions: **29**
free squares needed. Nothing requires them to be axial, hold contacts,
retain their old order or stay on one side.

Use the center limits .5 and 8.151855 and two sets of cut coordinates:

* Top, y ≥ 6.400: x intervals from .500, 2.478, 4.435, 6.380.
* Right, x ≥ 6.380: y intervals from .500, 2.478, 4.441, 6.400.
* Elbow, x ≥ 6.380 and y ≥ 6.400: counted separately once.
* Remaining rectangle x ≤ 6.380 and y ≤ 6.400: no seat.

All intervals are tested closed. A pose exactly on a boundary can be
assigned to either adjoining region; the sum remains an upper bound.
Each of the seven outer regions independently rules out **five** units,
hence 37 + 3×4 + 3×4 + 4 = 65. In particular a diagonal transition
unit cannot buy a new corner simply by changing the lengths of its two
neighboring runs. A success must also change at least one of the held
roles beyond tolerance (up to relabeling).

The sibling plain and linked assemblies have exactly 4 seats in every
outer region simultaneously. The plain has 16 tilted + 49 axial; linked
has 18 tilted + 47 axial. All held poses agree within .0000023. Each
passes 2,080 strict raw interval pair tests and all four walls; raw
pair margin ≥ .000000199999999. Both pass decimal, Python float repr,
pandas default and pandas round-trip v20 paths at 8.651849530369598,
below the material gate of 8.651854249492387, but one tile short.

## Continuous exclusion, not a sampled angle menu

The code divides the full center domain in each rectangle into closed
.045 fine squares clipped at the border, grouped 8×8. A group has
diameter <1, so at most one unit center fits. Each fine square carries
a 64-bit set of still possible **whole intervals** of orientation modulo
π/2. Disk containment, wall support and both pairs of separating axes
prune only proven incompatibilities. Held-held constraints may be relaxed.

For unit bearings α, β the separation threshold along a face normal
of either is .5 + H(α−β), H(t)=(|cos t|+|sin t|)/2. Against a kept
unit, use the lower threshold from the closest folded angle difference
given both allowed radii. Let A,B bound absolute projections of a
relative position box on a nominal axis and its perpendicular. The
maximum under a rotation by at most t is ≤ max(A,B)+t min(A,B).
The wall test uses minimum H in the whole bearing interval. For disks,
a maximum gap below 1 on one coordinate forces a minimum on the other;
contract coordinate ranges only if one order is impossible.

**Endpoint rule for two free units.** The angular bins have half-width
h=π/256. Suppose an actual separation uses a normal inside the first
bin. For *distinct* bins and fixed second bearing, the signs of both
relative projection components are constant on the first bin (zeros
at endpoints are harmless). Thus separating projection minus H is
linear in the normal there, and must attain ≥ .5 cos(h) at one of
the two endpoints: the interior unit normal is a positive combination
of the endpoint normals with coefficient sum ≤ sec(h). For the same
bin simply use separation ≥1 and endpoint threshold cos(h). In either
case it is safe to use the weaker common rule at each endpoint:

    max projected distance ≥ .5 + min H(endpoint−second bin) − .000090.

The minimum H uses the nearest angular endpoint, or zero difference.
For angular endpoint k the bins at distance ≤j steps are k−j−1…k+j
cyclically. Test both endpoint normals on both squares, retaining every
bin with any compatible counterpart. This avoids charging both the
largest normal drift and the most favorable bearing drift independently.

trig enclosures are integer intervals at scale 10^24. Machin with
alternating arctan remainders encloses π/2. The first omitted cos/sin
terms after degree 24/25 on [−1,1] are <10^−24. C++ arithmetic is in
microunits. Normal components are checked to <.51 microunit; maximum
free/free projection loss is <2×7.652×.51+1 <9 microunits, including
the floor. The endpoint loss 1−cos(h) <76 microunits, sum <90.
The retained-role threshold deducts 48 microunits, covering the ≤2
center rounding loss, normal error, integer floors and turn correction.
Disk contraction adds 2 microunits to held center radii and checks
square roots downward in integers.

Group DFS enumerates each possible selection in descending order.
A surviving cell must have a supported mate in every other selected
group. Iterate this pruning to a fixed point. At full selections,
retry disk and SAT checks on coordinate hulls and unions of surviving
bins, then split a cell mask into two nonempty subsets and try both.
Single-cell leaves may undergo coordinate bisection. A surviving tuple
at .0004 or any budget hit fails the proof. Totals over eight regions:
8,216 fine cells after unary pruning, 877 full selections, 571,085
mask checks, 364,191 coordinate refinements, **zero unresolved**.

## What remains necessary after releasing even #31 and every upright

A second argument keeps **only the 16 oblique roles**. At ±.012
independent xy and rad, any 50 outsiders must have a largest folded
tilt >.035 rad and a second-largest >.006. At ±.004 the largest must
exceed .040. These are necessary, not sufficient, for 66. They give a
screen for alternatives that genuinely leave the proven collar. No
all-bearing exclusion is claimed with #31 and all upright roles released.

Use an 8×8 grid of pitch z, coordinates p+i z, q+j z, i,j=0…7.
Previous and next lattice layers are strictly outside the container.
For nominal absolute projections u,v of a grid point relative to a
core center, the larger true projection with drift d is bounded by

    max(u+d v, v+d u) + 1.415 d.

The receipt lists 15 distinct points strictly inside core material on
each grid. No other unit can claim these. Any outsider at folded tilt
≤t contains an axial square of side 1/(cos t+sin t)>z and hence strictly
owns a grid point. A grid with z=.966, (p,q)=(.9567,.9658), t=.035
at d=.012 therefore leaves at most 49 such outsiders. Similarly z=.962,
p=q=.9615, t=.040 at d=.004.

For the second tilt use z=.994 with p=q=.700 and p=q=.9935, both t=.006,
d=.012. If at most one outsider exceeds t, 49 claim one point each in
both grids. The exceptional outsider would have to miss both grids
(meaning no lattice point strictly inside it). Here is why that fails.

A square of any angle missing a grid must have its center in a small
blind window. In its containing grid cell, reflect axes if needed to
give bearing with c=cos θ ≥ s=sin θ ≥0, and let (x,y)∈[0,z]² be the
center relative to the lower left. Necessarily c x+s y ≥ .5.
Otherwise s x−c y ≤ c x+s y <.5, so missing (0,0) implies c y−s x ≥.5.
Then (0,z) is strictly interior: c y−s x−c z ∈(−.5,0] and
c x+s y−s z ∈(−.5,.5), using y≥.5/c. Apply the same argument from
each corner by quarter-turns. In the actual unit's axes its center
lies within h'=(z(c+s)−1)/2 in both coordinates of the cell midpoint.

For a double miss the two grid-cell midpoints are separated by at most
2√2 h' ≤ 2z−√2 <.574. If cell indices differ, one component is at
least z−.2935=.7005, impossible. Otherwise the displacement is
(.2935,.2935), projecting by .2935(c+s) along the better unit axis.
That exceeds 2h' since .7005√2<1. Hence no double miss.

