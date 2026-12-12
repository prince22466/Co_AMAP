# n28: every zero-price proposal still intersects at least two of the 27

**No score gain.** The pricing scheme admitted 288 new placements with zero point price, but none avoided the original layout. In both arms HiGHS reported an optimum of **27** in each finite menu, not 28. The verified 27 at 5.8119898 is only a starting control. No competing 28-square coordinates were used. The S13 scalar is 5.824444616674064; 28 at 5.812 would save 0.00235181 score units. No upload.

| Fixed 5.81199 box, six rounds | LP prices | Equal-allocation prices |
|---|---:|---:|
| Final unique placements | 397 | 397 |
| New admissions | 288 | 288 |
| New placements incident on ≥2 of the original 27 | 288 | 288 |
| Lowest worst penetration into that 27 | .368436 | .366883 |
| Final conflicts not sharing a marker / all guarded conflicts | 5,991 / 12,717 | 7,701 / 12,153 |
| Same, requiring actual penetration >.01 | 5,701 / 12,427 | 6,601 / 11,045 |
| Count after global binary reselection | **27** | **27** |

For two overlapping squares the penetration here is the smallest translation distance needed to separate them along a face normal of either square. For each entrant take the **maximum** over the 27 fixed control squares, then the **minimum** of those 288 numbers. This measures interference at the proposed site, not a lower bound for moving other tiles. The integer models could replace any number of the 27. They never cap layouts outside their own finite menus. The menus share 132 placements, including the 109 at initialization. Their union has 662 distinct placements; that union was **not** optimized.

## Why the scheme seemed useful

Place nonnegative prices on points. Require each previously offered square to contain at least one unit of price in its strict interior. Minimizing the sum yields a fractional upper estimate for the offered squares: disjoint interiors cannot spend the same point twice. For comparison, give each square one unit to split evenly among all its own points, summing payments at each point. Both systems cover all current placements. A low-cost new placement challenges the first relaxation. It need not be physically usable.

An analytic fixture shows a real use. Start with three upright corner tiles (all except SW) in side 2.72 and a blocker centered at (1.2,1.2). No unit can simply be inserted. In the SW quadrant, a possible center lies at most .2√2 from the blocker's footprint. Elsewhere the distances along either axis to that quadrant's occupied corner projection are each ≤.360001. For the distance to the corner tile to reach .5, both axis distances must then exceed .346. That puts the center inside the blocker. Every unit contains a radius-.5 disk, so these tests suffice. With one price point per resident at center+(.46,−.46), the missing SW corner and a centered 45° unit both cost zero. Each conflicts with the blocker but they clear one another and the other corners. A global selection among 61 distinct fixture placements recovered these five; all three v20 parses give 2.7199998.

The real lower witness is constructed, not copied. Use pitch p=1.0000002 in B=5.81199. From each of NW and SE take the ten upright corner-grid tiles with indices i+j≤3, starting half a pitch in from both walls. Add SW/NE upright caps and five 45° units with x=y=B/2+kp/√2, k=−2,…,2. Bank tips have |x−y|≥B−5p>p/√2. The tilted train's nearest SW tip has x+y≥B−5p/√2>2p, beyond the cap, and conversely at NE. The 109 choices include the other grid locations and the other diagonal too. No member is mandatory.

## What was measured

Both arms faced the same 606,446 events summed across rounds and bearings, not 606,446 distinct final poses. Price points combine a shared half-unit lattice with up to 24 actual shared-interior midpoints per arm. The lattice alone gets within √2/4 of every admissible center. Each bearing uses intersections of strict-point incidence boundaries, inset wall boundaries, plus wall corners and box center. This is floating-point, finite event pricing, not an exhaustive continuous search. Each arm computed both scores for its growing menu; six new placements per bearing were selected by the assigned score, then by distance from previous offers. See PLAN.md for the fixed definitions and controls.

Before the six admissions the treatment LP sums were 27, 27, 28, 32, 36 and 36.5. The increasing prices did **not** imply extra capacity. Every binary count master used marker cliques **and** all remaining physical SAT conflict edges, with a 2e−9 clearance guard. HiGHS reported all 13 production count solves optimal, one node each, within the finite guarded models. This is a solver report, not a mathematical optimality certificate. The 120 CPU-second trial cap included the control and initial v20 checks; the complete run used 3.49 CPU seconds. There were no additional angle schedules, fits, or alternate targets.

## Static replay

From this directory in the same project checkout:

    sha256sum -c checksums.txt
    ./run.sh out audit

The static audit does not optimize. It checks all stored price covers and their dual witnesses, shared event hashes, direct point incidences and selected ranks against the original prefix-sum implementation. It reconstructs every stored conflict graph using explicit corners and long-double projections. It verifies all 15 CSV receipts in decimal, pandas round-trip and pandas default, and tests every output pair on each parse by independent 55-digit corner projections. The audit is numerical, not directed interval proof. Each repeated 27 CSV is the retained control, not a new layout.

For a separate reproduction only, `./run.sh NEW_DIRECTORY run` requires a nonexistent destination and the project's pinned evaluator and solver helpers. CPU timings, tied optimizer choices and LP bases are environment-sensitive. A third argument can override the default local_replay evaluator root. No source layouts or remote services are required.
