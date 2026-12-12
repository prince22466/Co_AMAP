# Short internal grain neck: a one-marker saving that fails physically

**No score offer or size reservation.** This is an independent local
density test inside a protected upright perimeter, not a crop of an S13
donor, a donor-corner fit, or a repetition of the long two-half grain
boundary. All synthetic placements are generated from rational angles
and support coordinates.

## Exact phase cancellation

In a clearing with integer width and height and upright fillers,
every generic shift of a unit lattice assigns each upright exactly one
distinct interior marker. A marker inside a fixed tilted unit cannot
be assigned to an upright. For fixed tiled grain union `G`, its maximum
marker count over phases minus its own area is therefore a lower bound
on unfilled area. This is a necessary integer budget, not sufficiency.

A single non-axis square can only share the interior of a marker pair
when the pair are axis-neighbors (a diagonal separation is the full
diameter). A horizontal neighbor pair creates a rotated rectangular
phase region centered at the tile center plus (1/2,0), modulo 1;
its local half-supports are `(1−cosθ)/2,(1−sinθ)/2`. Vertical neighbors
exchange them. These are precisely the peak-two regions. Use unequal
bearings `(4,3)/5` and `(21,20)/29`. Both peak rectangle types have
world half-supports at most 11/50. With relative shift
`dx ∈ [1.48,1.52]` and `|dy|≤.04`, one torus separating-coordinate
distance per pair of peak types is at least 23/50, which exceeds their
combined half-supports. The peak regions cannot overlap, and a
horizontal marker pair at ±1/2 from the first center plus one at
+1.5 lies inside the designated grains throughout. Thus their common
peak is exactly three (one above total grain area), while the two
independent patches each spend one marker, total two. The integer-x
aligned control really does attain two peaks simultaneously.

## Exact physical obstruction

In a `4 × H` integer clearing with `xA ∈ [1.05,1.45]`, the same
`dx`, and both grains physically inside, there is a stronger bound
than phase peaks. Even allowing `|dy|≤.42`, take a horizontal line
within .02 of the y-midpoint of the grains. Each grain covers a
centered interval on this line of halfwidth at least 181/400 or 33/70.
This follows directly by substituting the four corners of each
candidate common inner rectangle into the original rotated normal
halfspaces (all rational). The three remaining connected intervals
have lengths at most 399/400, 0.5961, and 699/700, all strictly less
than 1. Thus **no upright can cross this strike**.

Pick a generic such line and include it in H interior horizontal
strikes whose consecutive and wall gaps are <1. Each upright has
a full unit chord on at least one of these strikes. The blocked line
allows none; each other line allows at most four. The clearing admits
at most `4(H−1)+2=4H−2` whole tiles even with arbitrary upright positions
and a continuous range of grain positions. The nominal one-marker
saving is physically unavailable. For repeats on distinct aligned
levels, select one such strike per pair in the same H-strike family
using sufficiently small spacing perturbation; the debit remains at
least two tiles per pair, not a seam cost that can be amortized away.

**Would a large y stagger help?** For `|dy|∈[.30,.50]` the crossed
peak-rectangle centers are within `sqrt(.02²+.20²)` on the torus, but
their inscribed radii sum to `1/10+4/29`. Their interiors therefore
overlap and restore the two-marker debt. These two obstructions
overlap: no stagger up to .5 in this horizontal phase and bearing
family can retain phase anticorrelation while escaping the stated
stripe. We do not exclude an arbitrary asymmetric neighborhood or
other bearings.

## Physical controls and honest comparison

The two halves of the independent control each have exact width 2,
one fixed tilted grain, and arbitrary upright centers. An upright
with interior x-coordinate prevents any other upright from having
vertical interior overlap, because its horizontal separation from
every allowed center is <1. If both endpoint x-centers at that y
overlap the single convex configuration-space obstacle, so does the
entire segment. Otherwise the upright can slide to a free endpoint
without risking an overlap with others. Thus there is an exact optimum
on the two endpoint columns, computed independently from their
forbidden y intervals with earliest-fit unit spacing.

The 5 synthetic joined witnesses all tie these exact independent
optima, not just another sampled split. The retained example has
three genuine seam-crossing uprights; exact split and joined both
place 10 interior tiles, and intact upright control 16. The same
20-tile perimeter is retained, so the four-route pinned controls
contain **30 / 30 / 36** tiles. Joined only ties the independent
optimum in these finite tests; we do not assert that the joined
optimization is complete, nor exclude all more asymmetric short
interfaces. No actual density offer.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
d=autoresearch/temp8/dotty_1/ultra_short_neck
M=autoresearch.temp8.dotty_1.ultra_short_neck
python -m "$M.neck" "$d"
python -m "$M.audit" "$d"
```

The independent audit reproduces exact rational SAT pair tests and
the endpoint-column optima using direct support inequalities. It
also rechecks all four v20 routes for the three archived controls.

Parent independently reproduced both receipts and all audited controls. Excluded an obsolete 29-square greedy split superseded by the exact 30-square control.
