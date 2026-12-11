# Same-angle triplet rows

Each periodic band has three rows, the two inner gaps are less than one
and their sum is greater than one. The two outer rows can share a slot;
the middle can only fill slots neither outer row can use. Consecutive
bands are separated by a unit. Unlike the prior paired-row model, a slot
can therefore hold two squares. For each band the code checks all
longitudinal phase endpoints of the three allowable wall intervals and
lets the band choose its best phase independently. Bearing, gap pair and
transverse phase are sampled. Longitudinal slots have slightly padded
unit pitch.

The 591,600 broad samples per side give legal counts 227, 228 and 293
in boxes of 15.96288, 15.9828358 and 17.9844, below single-row maxima
236/236/302. The small control reuses both slots across the outer rows
without counting the middle twice. All controls and best witnesses passed
all three pinned v20 routes.

A separate search restricts n=318 to 2.368–7.129 degrees, the envelope
suggested by a numerical slab bound. It reached 289 in 1,067,600 samples.
The angle envelope is for arbitrary layouts with one common angle; it
is a search hint, not a result of this code.
The [Squares Project's independently replayed strict lower bound](https://squaremath.org/results.html#t-375)
of 17.97459518711171 for 318 squares leaves less than 0.00980482 of room
below our 17.9844 research target. It is not a packing witness and does
not rule out that target. See [the lower-bound submission and replay](https://github.com/jlevy/squares/issues/1060).
No external placements were used.

The experiment covers only the specified triplet layout, not arbitrary
same-angle packings or mixed angles. No submission offer.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/triplet_rows.py lattice/triplet_rows_broad.json
    OPENBLAS_NUM_THREADS=1 python lattice/triplet_rows.py --focus-318 lattice/triplet_rows_focus.json
