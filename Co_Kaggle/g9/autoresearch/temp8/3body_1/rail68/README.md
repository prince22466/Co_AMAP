# n68: switching two terminal contacts changes the geometry, not the count

**Local result: both 67-square constructions pass. Neither arm reached a
legal 68 in side 8.780.** There is no submission here. The two control
CSVs are distinct and each measures **8.7799992333999702** in the literal,
pandas round-trip and pandas default routes through the pinned v20 metric.
S13 already has 67 at 8.707106781186555. A full 68 at 8.780 would improve
on the n68 reference 8.798795237218288 by about .00228 score; no such
improvement was obtained.

## What moved

This is a new square construction, not a reconstruction from poses.
The failed two-lane exchange in the earlier n67→68 work was based on
six- and seven-step banks, a sparse track and switches between registers.
Here there are **four** independent upright staircases (10+10+6+6) and
a 25-tile central 45° block. All 57 are byte-for-byte unchanged in
every saved optimization state. Ten other units form two folded rails.
The 68th would be an upright cap at the middle of the east wall.

The [frozen formulas](PLAN.md) give the whole construction. In the
turned arm, both terminal tiles change their bearing by about 2.29°.
One face encounters the last inward stair tip; the perpendicular face
encounters the added cap. These are simultaneous finite contacts in the
distributed start, not a claim that the rest fits. Requiring separation
along the old S and T axes would fail by **.0241366854** and **.0138350921**
respectively. The independent replay checks that each contact point
falls on the actual finite face. That gain in available longitudinal
position is not free: the turned terminal needs .0195921631 additional
space against its predecessor. Its cap-contact center moves out only
.0045445222, leaving a **larger** chain deficit (.0915396899 vs
.0764920490). In the distributed starts this is spread across four
neighbor gaps per arm.

## Matched local attempts

Each start had 11 live positions and 11 live bearings, otherwise the same
domains and budgets. Initial peak is also the second-highest to rounding.
Each raw start had two conflicts, each distributed one eight, none at
walls. All four endpoints **still violate three wall faces**. Pair counts
and wall counts use a reporting threshold of 1e−8; no marginal cases
in these losses could meet the actual acceptance gate.

| Start | Terminal | Initial peak | Final peak / runner-up | Overlapping pairs | Max wall excess |
|---|---|---:|---:|---:|---:|
| Raw | straight | .076492049 | .012707386 / .012707380 | 18 | .009309028 |
| Raw | turned | .091612951 | .012649821 / .012649821 | 14 | .010156403 |
| Distributed | straight | .019123012 | .012649397 / .012643078 | 22 | .009445598 |
| Distributed | turned | .022884922 | .012663848 / .012663848 | 14 | .009952568 |

The turned setup wins one comparison and loses one **on violation only**.
The best peak is in the straight distributed run. The two turned runs
settle on nearly common bearings along each arm, about .46° or .52°
from diagonal instead of the starting 2.29° terminal adjustment. All
four used 240 loss calls, 20 trust LP proposals and one hard center LP
per attempt. The last LPs returned infeasible for the selected signed
planes and final angles. This does not certify impossibility under
a different choice of angles, planes or exterior. No further fitting.

## What can be replayed

The nominal W=8.779999 and guarded 8.780 boxes have **the same center**.
Uniform center dilation by 1+3e−8 was applied only at export, including
the fixed 57. An initial static guard check incorrectly held the lower
left at (0,0) after dilation; it stopped before any optimizer call. The
correction checks the larger concentric box, not a new layout or guard.
Each control CSV has minimum pair clearance about 3e−8 and minimum wall
clearance about 3.83e−7. The metric uses the actual enclosing span.

From this directory, in the original workspace:

    sha256sum -c checksums.txt
    ./run.sh out scalar | cmp - out/counts.json
    ./run.sh out audit | cmp - out/audit.json

The latter uses direct vertex projections, not the search gradients or
its SAT routines, checking all 2,278 pair gaps and 272 wall faces per
saved state and both control CSVs on all routes. It also checks the
frozen 57, bounds, handoff contacts and reported counts. No optimizer
is called in the audit. It does not independently prove solver status.
The experiment itself is the trial entry point, for reproduction in
a separate scratch output directory only. Elapsed CPU and optimizer
trajectories may differ by environment.

The scalar preflight in counts.py is *not* occupancy data or a bound
on arbitrary packings. It considers a hypothetical a×b diagonal block
against k² upright lattice labels. Inflating each diagonal projection
by the marker phase width gives open coordinate spans a√2+2−2δ and
b√2+2−2δ in x+y and x−y. Their optimistic integer lengths A and B
are ceiling minus one, and same-parity pairs number at least floor(AB/2)
inside the two intervals on the infinite lattice. The proxy surplus
ab−floor(AB/2) neglects consistent phase, actual walls and the physical
completion. The 17 entries clearing .002 in the scalar table include
impossible cases. For 6×6 it predicts four extra at δ=3√2−3.5,
but that does not pay for the wall register. The actual folded-rail
experiment above therefore uses only the count and a larger, separately
registered W, not that width as a witness.
