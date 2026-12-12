# n69: paid staircase stagger versus straight register

**Stop at 64 in both arms.** No improvement over owned n68 or n69. No
68+unit receiving pocket, no missing-unit fit, and no score or upload.

From temp8:

    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_synthesis69.run /tmp/replay69
    cmp autoresearch/temp8/dotty_1/astra63_synthesis69/receipt.json /tmp/replay69/receipt.json

The replay compiles the C++17 generator in a temporary directory, runs
one single-threaded beam per arm, and rechecks the physical layouts.
Running without a directory just audits the archived generator logs.
The receipt pins the logs, sources, verifier and produced CSVs. The
generator has no pose input, no learned model and no random seeds.

## Why this intervention

Owned n68 has two sloping bands near -26 degrees, 32 major tilts and two
small departures from axis. Owned n69 has 18 major tilts, 51 upright.
We tried an intermediate inventory, 44+25, and preserved the two paid
end caps. Instead of making a superficial angle change, we moved three
uprights from one shoulder of each staircase to its opposite shoulder.
The axis counts and search rules are identical in both arms. The tested
row lengths and independent per-square menu were recorded in
PREREGISTER.md before constructing a packing.

In each corner frame use i,j as nonnegative offsets from the nearest
walls. Straight storage is i+j<6. In the stagger swap out
(0,5),(1,4),(2,3) for (6,0),(5,1),(4,2) in each frame. This opens a
wider middle crossing but narrows the end pockets. Arms are not forced
to place their tilted seats symmetrically.

## Constructive search

For each candidate bearing and existing square, take the convex hull of
all 16 signed corner sums to form the exact unit-square exclusion polygon
up to floating arithmetic. Intersect its edges with the wall-limited
center box and other polygons. Precompute exposed fixed boundary
segments for each angle. Dynamic candidates are legal endpoints or
intersections of that boundary, earlier tilted-square boundaries, and
the current x+y front. None has a reduced side. Candidate insertion
checks all local separating axes. A previous center farther than two
back in x+y cannot conflict: its Euclidean distance exceeds sqrt(2).

For each partial keep points within 1.55 in x+y of the earliest candidate.
Roughly 1/16 center bins with a bearing index diversify the front. A
child of front u has priority (lower first)

    u + .14 * sum max(0, 2 - (u - previous_u)).

Take one per last-seat bin, then fill up to 384 distinct recent traces,
dropping older seats only for collision and diversity bookkeeping. Full
placements remain in the state. Stop at 25 or when the retained beam
cannot place another square. No post-fit or fallback.

    arm         expansions   true count   tilted by x+y thirds   bearings
    straight       465963       44+20              6/9/5              4
    stagger        460647       44+20              6/9/5              6

Expansions are retained legal children before global beam truncation,
not unique packings. Neither arm reached the CPU limit. The different
bearings show that the offset did change the layout, not the achieved
count. Counts by thirds describe the last saved geometry only; they
are not upper bounds. The frontier order, contact-vertex menu, binning,
bearing list and beam truncation are heuristic restrictions. A miss does
not prove a capacity limit.

## Verification

The nominal generator box is 8.822188. For both arms enlarge all center
coordinates by a factor 1.0000003 and add 1e-6 to each coordinate. This
gives a strict margin without changing the square sides or bearings.
Each resulting 64-square layout passes 2,016 pairs, walls and the decimal,
Python, pandas default and pandas round-trip v20 routes. The two measured
sides are 8.8221903466564, below the n69 material width but five squares
short. Minimum SAT separation exceeds 2.99e-7 and minimum wall slack
exceeds 1.14e-6. The partial count is not submitted or credited as n69.

