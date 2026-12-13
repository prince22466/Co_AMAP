# n184: paid donor substitution control

Compare two full arrangements on one common box, not donors' scalar widths.
The primary n183 source and each n174–182 donor are centered by their actual
occupied bounding boxes, using pinned Submission 13 only. A 2e−7 relative
dilation of the centers buys positive contact clearance. Fit each of the 9
secondary donors into the common box of side 13.9999 in all 8 symmetries and
at 5×5 affine phases spanning each allowable translation interval. Keep the
n183 body fixed as an inventory of optional candidate poses. No outside
coordinates, no changes to Submission 13.

There are 1,800 paired arrangements. Each present vertex is a complete
unit square; an edge means potential cross-donor overlap on all four
candidate separating axes. No internal edges: the starting arrangements
are submitted legal donors, with positive padding. Exact integer matching
solves the finite independent set via König's theorem. SAT gap predicates
are floating point; running the same graphs with exclusion thresholds
+3e−8 and −3e−8 gives the same maximum of 183 in all charts. The weaker graph
is a numerical sensitivity check, not an unrestricted geometry proof.
In this finite bank no 184 can be formed by mixing the padded poses.

A forced fresh donor seat (no n183 match within .005 xy-L∞/rad) still allows
183 for each of the nine donors. All nine positive 183 controls pass every
pair, every wall, and four v20 readers; none improves original n183.
Among n180, n181 and n182, integer min-cut tie-breaks maximum count by
a first priority of fresh locally relevant body poses and a second priority
of all fresh poses. Body candidates here have **no** n183 match within
.025 xy-L∞/rad, no match to an already released window role within
.67 xy-L∞/rad, and (in the uncentered 14-square reference) x<5.3, y<6.9.
This is a declared diagnostic footprint, not an interval covering all
possible changes. In each case it finds 183 with two fresh poses, zero
inside the defined surrounding-body footprint. The saved first optimum
per donor passes the same four checks. Merely switching role labels is
not evidence of freeing a row or obtaining width.

For each of those three weighted controls, an independent fixed-host
test encloses every possible center of an extra square by the containing
box minus half that entrant's side from each wall. For each subdivision
cell, a KD-tree proposes an incumbent center; an integer denominator
10²² test excludes the entire cell if every corner is less than the
sum of the two inradii from that same center. Thus KD-tree numerical
selection cannot create a false exclusion. All entrant bearings are
covered when no cells remain unresolved. It says nothing about jointly
moving the three fixed hosts' incumbents. The .80 probe is excluded for
all three; .75 did not close in the disk test (no packing claim).
This is a preflight: do not spend more search on fixed representational
mixes or treat a transplanted role as a newly paid square.

From the repository's `Co_Kaggle/g9` directory:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m autoresearch.temp8.dotty_1.astra63_donor184.compare > /tmp/donor184.json
    cmp /tmp/donor184.json autoresearch/temp8/dotty_1/astra63_donor184/receipt.json
    python -B -m autoresearch.temp8.dotty_1.astra63_donor184.fixed > /tmp/donor184-disk.json
    cmp /tmp/donor184-disk.json autoresearch/temp8/dotty_1/astra63_donor184/disk.json

The commands reproduce the positive-control CSV bytes as well. NumPy,
SciPy, pandas, pinned evaluator. No score gain, submission or upload.
