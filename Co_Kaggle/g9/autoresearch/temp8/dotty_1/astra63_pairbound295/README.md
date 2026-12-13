# n295: two full, arbitrary-angle entrants beside 293 paid seats

**Scoped negative, not a new packing.** At W ≤ 17.693043, retain 117–120
of the 120 nominal donor diamond sites in the chart below. Give all
remaining in-class roles to near-uprights with **completely free centers**.
No assignment of those 293 roles admits two more unit squares anywhere,
even allowing the last two independent unrestricted bearings. In particular
there is no requirement that either return to the original vacancy.

Thus, for exactly two off-class pieces in 295, either a diamond must use a
non-donor lattice position or at least four of the original 120 positions
must be absent from the in-class inventory. Three or more exceptions are
not covered by the theorem. A separate, weaker pair-cost filter below works
even with all 288 diamond slots, but does **not** close that wider class.

Run from Co_Kaggle/g9 with g++ and assertions enabled, using the earlier
astra63_inversebound295 packet (geometry295.py, dual.json, verifier.py,
replay.py) and the pinned local metric and submission files:

    python -B autoresearch/temp8/dotty_1/astra63_pairbound295/replay.py /tmp/pair295.json
    cmp /tmp/pair295.json autoresearch/temp8/dotty_1/astra63_pairbound295/proof.json

This rebuilds both independent C++ tests and rechecks every integer case.
Only n294 poses are read. The three positive controls each pay 294; none is
a proposal for 295. Starting from a 1.00030 spread, take #0 off-axis by
.00042 radians, or push diamond #174 upward .0013 while moving the top
axial row upward .0045, or do both at once. There is respectively one
angular exception, one center exception, and a pair of exceptions with a
292 rather than 293 host. All 43,071 SAT margins and wall clearances are
checked with directed intervals (unit 10^-24); all four pinned v20 routes
pass, with maximum reported width below 17.666562.

## Geometry

Use the previous box-centered chart and its verified inscribed bodies.
A near-upright, within .0002 radians of an axis, contains a centered
axis-aligned square of side z=.9998. A near-diamond may move ±.003 in x
and y about any site (U integer, V half-integer), U=(x+y)/√2, V=(x−y)/√2,
and vary ±.004 radians about 45°. It contains the L1 ball of radius
r=.698 at the rounded site. Donor slots are |U|≤7, |V|≤3.5. The proof
uses only **open** interiors for conflicts. Every extra unit contains an
open radius-.5 disk, so we allow two disks anywhere in the entire
wall-feasible center square. All tests are integer bounds on a 10^-7
scale; square roots used to reject are corrected by integer squaring.

## General subset screen: charge the union only

Recheck the earlier 1,904 charged blocks. In the 288-slot universe, set
m = missing among the 116 discounted core sites and e = occupied exterior
sites. A 293 host costs at least 292.884+.001(m+e) of the 293.884000226
available. If a candidate disk center is boxed, a block is dead for this
box only if **every** node conflicts with that disk at every possible
center. Hence the weight of the UNION of dead blocks for the two boxes
must not exceed 1.000000226−.001(m+e). Subtract shared dead blocks once.
For a lower bound on m, count the union of discounted sites forced absent.

On each of the six old grids, let h(d) count the interior markers of
diamond d, and F be the sum of the two lower bounds on marker hits by the
entrant disks. Disjoint interiors require, for diamond inventory S,

    F ≤ 289 − (293−|S|) − sum_{d in S} h(d).

With the intact core this is 1. For arbitrary S, the right side is at most
1 + m + e + sum_{d in four free holes} max(h(d)−1,0), since h≤2. We
check all six conditions as lower bounds on m+e. They do not by themselves
decide the general chart.

On 96×96 closed boxes spanning the free center domain, the 42,462,720
distinct unordered pairs include 265,816 too close for two disks. The
union-cost bound alone rejects 21,269,526 more; forced absences reject
another 157,116. **20,770,262 remain unresolved**. The coarse six-grid
test gives no further *unconditional* cuts here, but 9,843,586 pairs
passing the raw cost test would exceed the intact core's one-marker
allowance on some grid. Double charging would have prematurely eliminated
76 pairs at the raw cost step. These are counts of boxes, not probabilities
or legal layouts. A disk cannot share one small box with another.

## Sharper return theorem, without exterior diamonds

**1. Pay every upright.** Let C=(W−z)/2. For each of the four walls'
corner signs s,t=±1 define i=floor((C−sx)/z), j=floor((C−ty)/z).
Allow this label when i+j<n, where n=6 when s=t and n=11 otherwise.
There are 21+66+66+21=174 ordinary labels. Every such bin is half-open
of side z and can contain at most one center. Give each eligible center
one label of its choice. A center outside all ordinary bins is a spill.

The Python check tiles the entire domain at the floor jumps, handling
boundary lines and points separately. Within each unowned cell recursively
subdivide to list core diamonds that a centered z-square MUST overlap,
using the *maximum* L1 distance from each rounded diamond site to that
z-square over the cell. An open segment uses its closure for this test.
Each of 12,347 leaves requires at least one adjacent pair of absent core
diamonds. The witnesses split as 2,548 / 4,164 / 5,183 / 426 / 26 leaves
with 2 / 3 / 4 / 5 / 6 forced absences. This gives:

* k=0 omitted diamonds: 173 uprights, exactly one ordinary bin vacant.
* k=1: 174 uprights, no vacancy and no spill.
* k=2: 175 uprights require a spill. Out of 7,140 omissions, only 42
  neighboring perimeter pairs remain. For each pair the whole spill hull
  spans at most .5223323 per axis, so it admits at most one upright.
* k=3: 176 uprights need at least two spills. For all 280,840 triples,
  collect every leaf whose forced set is a subset of the triple. Only
  4,914 triples have any such leaf; only 30 allow two points separated by
  z in at least one coordinate. Retain all leaves that could pair with
  another. Each of the 30 unions splits into exactly two half-open
  extension bins i+j=n, each of capacity one. For k=2 the single spill is
  likewise in one extension bin. Thus **every ordinary bin is paid**
  in either case. The replay lists surviving omission labels (S13 IDs).

**2. Bound inward slack.** In any row of one corner bank, the transverse
center range is strictly less than z between any two posts by half-open
ownership. Their longitudinal separations must therefore be at least z.
Offsets within successive occupied bins are nondecreasing. Likewise in
columns. Bound both offsets of each last-rank post by subdividing its bin
64×64 and retaining every closed rectangle not certainly excluded by a
remaining diamond. Propagate these upper bounds back along occupied runs
without crossing a vacancy. A paid spill supplies **both** its row and its
column with an upper bound from its hull. Arms leading up to a vacancy do
not use a nonexistent terminal support.

**3. Require simultaneous clearance.** For a candidate disk center box
and a post's rectangular position envelope, take the largest transverse
center difference minus z/2, clamped below by zero: b. When b<.5 the
longitudinal differences within z/2 + floor_grid(sqrt(.25−b²)) cause
certain intersection (strict). Intersect these open forbidden intervals
over the disk box. Against two disks, propagate the earliest possible
nondecreasing offset up a chain by jumping past either forbidden interval.
If even this lower bound exceeds the permitted upper offset or reaches z,
no placement survives. This only relaxes the true constraints.

For a vacancy, the two immediate predecessors in the row and column
cannot both advance past the other's maximum transverse offset: then
both world-coordinate differences would be strictly below z. For a
missing outer tip, two opposing wall runs share a single transverse
z-bin. Their 17 occupied seats can spend in total at most W−17z=.696443
in terminal inward offsets. Reversed endpoint order cannot restore the
required separation since 2z−(W−16z)<z. This wall check prevents counting
the same physical clearance from both directions.

The C++ test subdivides each independent disk domain to boxes of side at
most .06, dropping boxes only by guaranteed collisions or necessary chain
conditions. Against a diamond it uses (x+y,x−y) and squared threshold .5
in that scaled frame. It then tries every pair not already too close,
jointly charging the same chain offsets. A depth or work limit reports an
open case and fails replay, never success.

    k   cases after spill screen   single leaves   long pairs   unresolved
    0          174                     6694           89508          0
    1          120                      926               0          0
    2           42                      560               0          0
    3           30                        0               0          0

Individual open boxes are deliberately not called feasible. For k=0,
89,508 distance-compatible pairs still required a genuine shared-seat
test. None survived; all four classes close at the requested width.

