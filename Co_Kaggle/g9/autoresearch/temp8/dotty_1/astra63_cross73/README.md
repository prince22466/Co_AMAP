# Crossed ports, n=73: two real transfers, no gain

At W = 8.995 the opposed hand and matched same-hand construction **both fit 64**, not 73. Both are at their finite menu caps. The unmodified owned 71 remains better. No fitting, score offer or upload. These bounds **do not** settle 73 in general.

## Replay

From temp8 run `python -B -m autoresearch.temp8.dotty_1.astra63_cross73.run`. Reads only the two owned counts for geometry. Hashes of submission_13.csv and the pinned v20 notebook are in receipt.json. Single worker, seed 0, no stochastic starts. One complete replay here took 13.13 CPU seconds, peak RSS 165456 KiB. SHA-256 receipt:

    12e648cbff34faca8361cf331682fa4870c0e7e61a68dbefb166837630572565

Four local files are actual all-pair and four-parser checks, not supplementary score rows. Nominal sides are one. For strict replay stretch centers by 1+2e-7 and add 1e-6 to both coordinates; never shrink units. Both 64 witnesses have 2,016 tested pairs, minimum SAT gap >1.99e-7, wall gap >1.09e-6, and side 8.994996598998997 on decimal, Python, pandas default and pandas round-trip. Source controls 70 and 71 also pass all readers independently after the same spacing pad; the padded widths are not improvements.

## How to choose two returns without assuming two gains

Center the owned 71 in the working box 8.994995. A common generic phase of 64 sites (i,j) minus (.002434134243,.00314892216), i,j=1…8, is forced through every exact upright in this box. The 48 uprights each cover one, the 23 tilts cover 16. The sum of one minus hits is 7; a 73 needs at least 9 (in general allow for marker-boundary ties or perturb the phase generically). Use this as a diagnostic, not as a sufficiency claim.

The two tilted carriers #51 and #70 own nominal sites (5,2) and (2,5). Their reciprocal upright ports U=(4.525,2.475), V=(2.475,4.525) on x+y=7 share a common .025 pitch offset and exchange x and y. For each of #51 and #70 preserve the donor tangential coordinate and set the signed outward normal distance to the associated port to (1+|nx|+|ny|)/2. The two normal directions are #51's first axis southeast and #70's second axis northwest. In the matched arm only, set #70 to #51's bearing and take the opposite of the first axis northwest. This is a true unit-to-unit supporting contact, not a projected rebate: the diagonal pair SAT gaps are zero to 5e-16; both cross gaps exceed 2.88. The mixed arm pays both markers to U,V and the two tilt carriers now hit no markers. The same-hand arm still has one tilted hit. But U,V also cut through #52 and #58 by SAT deficits 1.1050 and 1.1162; even #15 conflicts with V. The receipt records all four conflict lists. A marker gain by itself buys no paid seat.

Keep only nine further original tilts (#48,49,55,57,60,61,63,64,65), identical on both arms. With U,V and the two changed carriers this is 13 physically compatible units. The bill for 73 is now **60 actual units**, the original 48 uprights plus twelve displaced tilts with free retyping. Neither bank remains fixed. Build legal full units from both walls in both coordinates, from intersections of two actual supporting faces of these 13 or the walls (upright, #51 or #70 donor bearing), and from compatible donor sites. Advance each by one own-basis pitch in four directions for three rounds, rejecting wall or anchor conflicts after each. No broad center or angle solver. Same depth, bearing choices and 15-second single-worker MILP ceiling on each arm. Select by full SAT conflict graph, tie preferring more obliques. An independent integer clique cover certifies the achieved counts.

| arm | cumulative choices | paid back | physical total | finite certificate mass / 1e6 |
|---|---|---|---|---|
| mixed | 302,425,618,852 | 45 upright + 6 tilt | 47 upright + 17 tilt = 64 | 51.000061 |
| same | 300,424,619,857 | 44 upright + 7 tilt | 46 upright + 18 tilt = 64 | 51.090962 |

## Continuous return check

Do not mistake the finite menu for the entire geometry. For each radius d below, retain those 13 centers and bearings within independent ±d in x, y and radians. In addition allow:

* unbounded supply of nearly upright units (bearing within .0003 rad of axial), centers **anywhere** in the enclosing box, and
* any number of obliques within ±d independently in x,y,radians of **any** of the 388 mixed or 393 same-hand extra-oblique menu seats. Repeated occupancy of the same tiny neighborhood is impossible by center distance. The reference seats do not regenerate as the 13 move.

The graph is an overestimate, not a fit. All near-axial centers are within [.5,8.495]^2. Split this into 8 by 8 regions of side f=.999375, each with a 4 by 4 array of subcells. Assign at most one unit per subcell. Two subcells whose integer indices differ by at most 3 on both coordinates cannot both be occupied: the center deltas are each at most f; even after projection to either near-axis frame each is at most f(1+.0003)<1. Contact needs a projection ≥1. This couples the two axes and both bank frontiers.

For interaction with a tilted or held unit, each region is finely divided into r by r boxes, r=24 or 16, aligned with the subcells. A fine box is unavailable when all its positions conflict with at least one held role. A surviving subcell is incompatible with a menu choice only if **every** surviving fine box in it conflicts with that choice. Uncertainty radius of a mobile unit in support distance is at most (sqrt(2)+1/sqrt(2))d, center displacement plus corner rotation. Each pair of mobile units gets guard g > twice that radius. For a fine box versus a mobile unit the guard is f/(r sqrt(2)) + (g+.00045)/2, including near-axis spin. If nominal SAT gap is less than minus that guard, the relative position is that far inside all facet planes of the Minkowski difference, so a ball of that radius fits; bounded motions cannot separate the pair. Guarded edges use floating SAT with spare slack, not a formal exact interval engine.

Each graph is covered by conflict cliques with integer weights. The solver merely proposes cliques and prices. The verifier checks every positive clique pairwise and that every vertex has integer coverage ≥1,000,000. The sum of the prices divided by 1,000,000 and rounded down is an upper bound on the unheld units. Add 13, not the number of menu options. The receipt includes positive cliques, depths, poses, controls and route hashes.

| d | g | r | mixed unheld mass, total cap | same unheld mass, total cap |
|---|---|---|---|---|
| .0005 | .0022 | 24 | 51.000000, 64 | 52.000001, 65 |
| .0400 | .1700 | 16 | 56.000097, 69 | 56.000097, 69 |
| .0600 | .2550 | 16 | 59.276991, 72 | 59.235865, 72 |

Thus with the 13 held within .04, a 73 would need **at least four additional roles outside** the near-axis or .04-oblique neighborhoods: deleting those exceptions from a putative packing leaves a graph-limited subpacking of at most 69. The wider 72 is only an upper bound, not a precursor. No hard 72 plus spare unit or 73; the sub-8.980 stretch was not attempted.


Full receipt is archived as `receipt.json.xz`; replay regenerates the JSON.
