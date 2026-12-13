# n365: repeated 3-4-5 defects cannot pay for a fourth jump

**Stop at 364.** The n365 reference is scalar only (19.599535464849556);
material gate 19.594535464849556. No n365 poses, external data, or other
donors were used. This is not a new n364 result or a score improvement.

From Co_Kaggle/g9, with the pinned S13 and v20 files available:

    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_rail365.run /tmp/replay365
    cmp autoresearch/temp8/dotty_1/astra63_rail365/receipt.json /tmp/replay365/receipt.json

The receipt also pins the physical CSVs. One thread. The geometric upper
check is independent of MILP status; the latter is just a witness generator.

## Count-paying physical experiment

Normalize owned n364 to its lower-left bounding box. The apparent sloping
band is three separate islands of 14 (#0–13), 16 (#14–27,42,45), and 15
(#28–41,43) inclined squares, plus 319 near-axis squares (the latter have
up to 0.399° deviations). Indices are zero-based. The first and middle
racks differ by approximately (6,-7), i.e. (0.6,9.2) in the frame with
axes (0.8,0.6) and (0.6,-0.8). The 16-tooth rack, with two extra outer
shoulders, is the densest *local* defect: it consumes 15 grid seats. Can
one split the central register into a pair, adding one more net unit?

Use all 16 actual center and bearing triples relative to (6,6), not
a rounded idealization. A quarter turn is about the center of the
5+4/7 local square. Add (.0115,.0115) and the indicated integer anchor.
In the paid comparison, upgrade both ends and turn the central rack;
in the four-island attempt, interleave two turns on the middle stair.
(Triples are x,y,quarter turns.)

    paid    (0,13,0) (6,6,1)         (13,0,1)
    split   (0,13,0) (4,8,1) (8,4,1) (13,0,1)

Pay for all inclined roles by rebuilding *both* axis coordinates jointly.
At each rank (i,j) in [0,18]^2, offer upright centers (i+.5+f,j+.5+g)
where f,g independently take 0 or W-19-8e-6. Retain only individually
compatible poses, then impose simultaneous pair conflicts. Exact contacts
are permitted before the small numerical safety step that multiplies
centers (not sides) by 1.0000002 and adds 1e-6. Use that same safety step
for the unchanged n364 control.

    arm      inclined  near-axis   total   width                all pairs
    held       45        319        364    19.571432285714376      66066
    paid       48        316        364    19.59453118375505       66066
    split      64        289        353    19.59453118375505       62128

All three pass every pair, walls and all four pinned v20 routes: decimal,
Python, pandas default and pandas round trip. In the split, each of 301
nominally free ranks admits a seat individually, yet the joint finite
construction leaves 12 unfilled. These are listed in the receipt. This is
not an assertion that 353 is optimal in the continuous model.

Even at 19.59955, neither 364 host as placed admits any extra square of
side .65 in any orientation: its inscribed disk alone is impossible.
The integer disk cover bounds both absolute local-coordinate projections
throughout each center rectangle. If the upper distances beyond the two
faces have Euclidean norm less than the test radius, every disk in that
rectangle intersects the host. Scale 1e15, Taylor to order 24 on angles
below .8 radians, 2.5e-12 guard on diameter. Proximity lists only select
blockers. All 4,276 and 4,384 rectangles visited respectively were either
excluded or subdivided, with none left open. This test is for those fixed
poses, not a simultaneous translation assertion.

## A phase-order obstruction independent of candidate seats

At all sides through 19.59955, **four** registered copies of the 16-tooth
defect plus 301 arbitrary-center near-axis units are impossible, even
allowing all of the following together:

* Each copy independently takes any of eight square symmetries and
  any integer anchor in [0,14]^2 with the registration above.
* Each inclined unit can drift ±.005 per coordinate and spin ±.1°.
* The other 301 can each deviate from axis by ±.028°. This includes
  the newly built axis seats, but is not meant to cover every small
  deviation of the original held donor. No fixed row/column assignments
  or two-phase choices are assumed.

The test is a guarded numerical SAT cover followed by a combinatorial
argument, not a global bound on a differently re-cut packing.

1. Shrink the near-axis units to inscribed upright squares of side
   lambda=.9995; lambda*(1+rad(.028°))<1. Divide the frame and pack by
   lambda about the lower-left corner. The width is now less than 19.61.
   For a nominal inclined center coordinate p in [0,19.60], after scaling
   the actual center differs from p+.005 by at most .01001. An inclined
   proxy with nominal bearing and half-side .484 at that shifted point
   is contained, since .484*(1+rad(.1°))+.01001*sqrt(2)<.5.
   Erasing .016 per face costs at most .023 in projected support against
   uprights and .04 between two such proxies.

2. Assign each upright proxy center (x,y) to the rank
   (floor(x-.5+t),floor(y-.5+s)), independently varying t,s in [0,.39].
   These coordinates always lie in 0..18. No two may share a rank:
   then both coordinate separations would be strictly less than one.
   A center in rank (i,j) lies in (i+.5,j+.5)+[-.4,1]^2.
   For every symmetry 15 local ranks are obstructed for *all* t,s:
   chamber() covers those rectangles recursively to depth at most 7.
   A cell is excluded only when some unit SAT overlap exceeds .023 plus
   1.415 times the half-width and 1e-8. Signed SAT clearance is
   1-Lipschitz in the moving center by the unit normals.

3. Each forbidden pattern is in 0..4 on both axes with contiguous
   nonempty runs in all five rows and columns. For every ordered symmetry
   pair, enumerate every relative integer translation at which the two
   forbidden patterns overlap or touch along any edge: 4,832 cases.
   Each causes a pair of teeth to overlap, even allowing the .04 erosion
   above: the least severe blocking pair has penetration .12515086.
   Thus the four patterns consume 60 distinct ranks and never touch by
   an edge. (Cross-checking translations does not require the frame.)

4. Fitting 301 more units would occupy *every* other rank in every
   phase: 361-60=301. As t increases at fixed s, each x rank is
   nondecreasing and their sum constant, so none moves. Likewise for
   y. Thus each offset from rank + .5 is in [0,.61]. Cover this offset
   square in 16 by 16 closed cells. masks() retains any cell not excluded
   by the .023 erosion plus its circumradius and 1e-8. Bits 1,2,4,8
   denote possible low/low, low/high, high/low, high/high combinations
   in x,y, split at .305. Closed cells test both sides of that threshold;
   when only one half survives, the resulting inequality is strict.
   gate() checks all eight symmetries: the slot immediately above each
   forbidden column run needs high y, the one below needs low y. The
   analogous left/right slots need low/high x.

5. Along occupied consecutive ranks in a column, y offsets cannot
   decrease: the x difference is at most .61 and the positive y
   separation must be at least one. Four copies need 4*5=20 column
   incidences but only 19 columns exist. Take two consecutive forbidden
   runs in a repeated column. There is at least one intervening rank
   since edge contact was ruled out. Its occupied interval must start
   high and end low, impossible even for a single intervening rank.

This identifies the failure before a whole-packing fit: rank savings
alone overcount defects whose compulsory phase jumps repeat. Escaping it
requires leaving the stated registration/bearing/shape class or changing
the architecture, not just changing which phase choices a solver tries.

