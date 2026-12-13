# Finite transfer of inclined-stack/trapezoid constructions

**Negative density gate.** No new count was reserved, no packing was
fitted, and no score offer was produced. Starting from geometrical
formulas alone, the best verified constructions remain at least seven
actual tiles short of beating the owned capacity at the same width.

## Sources and what was tested

[McClenagan, *Optimally Packing a Large Square by Unit Squares*](https://arxiv.org/html/2602.01484v1)
uses inclined stacks spanning a prescribed width, then alternating
methods to refill the residual trapezoids without accumulating a
one-way angle change. [Bui, *Square packing with O(x^0.6) wasted area*](https://arxiv.org/html/2508.04603v2)
replaces a staircase of tilted material with upright columns to
make tightly packed quadrilaterals and glues these in a right
trapezoid. Both are asymptotic statements, not finite improvements
over the pinned S13. No public packing coordinates were used.

The finite transfer here builds a freestanding full-height tilted
spine across an otherwise empty square, entirely without a fixed
upright core or old donor. The spine uses a bank of signed-axis stacks of
true units according to the actual root of the width equation
(m+(m−1)g)cos(beta)+sin(beta) = L−8g. It leaves two opposite
right trapezoids. Each is filled independently, first by a sequence
of independently angled whole rows of variable integer length,
then by the opposite sweep using longitudinal rails of variable
length and independently latched long coordinates. Both are
counted geometry, not repeated rotations/crops of donor layouts,
a fixed exterior, or a shared L elbow. This is a simplified finite
transfer, **not** an implementation of either paper's exact
alternating-angle quadrilateral construction.

A rectangle's wall intercept comes from its support function. For
a declared finite bank of (length, angle, cross-coordinate) types,
a dynamic program keeps the earliest feasible last sweep coordinate
for each (last type, full material count). The predecessor transition
is the maximum of the wall and the least separating-line increment.
The feasibility recurrence is monotone in the prior coordinate.
Discarding non-neighbor constraints gives a ceiling for those
declared bank/guard/chronology assumptions only. A separate all-pair
rectangle check, then an independent exact-unit SAT and wall check,
are required to call a recovered path physical. This does not bound
continuous-angle packing or general trapezoid packing.

## Results

180 shelf profiles: 12 widths, 5 spine widths per case, 3 splits.
The variable-bearing recurrences never beat the matched axis/common
ones, and every shelf ceiling was attained. The independently
computed top-oriented upright shelf floor count matched all 180
original controls.

The two leading shelves per width also received a perpendicular rail
test (24). In each, replacing either wedge with its physical rail
result never improved the count. Relaxed rail ceilings sometimes
reach the theoretical area vicinity because adjacent sequences can
still conflict with earlier rails; these are not a reason to fit.
For example at side 20.72 a rail ceiling reaches 430, but the best
whole assembly remains 402; the pinned S13 already has 408.

| Box width | Verified whole tiles | Pinned S13 capacity | Needed for a new count |
| --- | ---: | ---: | ---: |
| 20.720 | 402 | 408 | +7 |
| 20.995 | 417 | 423 | +7 |
| 24.720 | 580 | 586 | +7 |

These three closest budgets have 24.22, 22.09 and 27.52 square-units
of waste in the two wedges. A credible follow-on would need to recover
about 25–32% of that **actual** wedge waste, not just improve a
soft bound. A genuinely different paper-inspired option would be an
explicit alternating return-angle staircase/column contact pair that
physically restores each transverse tail without paying a whole shelf,
but this remains a hypothesis. Do not scale more bank angle sweeps or
queue a fitter on the present material. No same-count improvement:
the closest was n417 at 20.9949994 versus owned 20.8971430438.

The four all-parser physical controls are n402, n580, n787 and n904 at
side 20.7199994, 24.7199994, 28.7199994 and 30.7199994 respectively.
They are solver fixtures, not new count reservations or offers.

## Replay

From the G9 project root, on one core per process. Unpack `wedge-evidence.tar.gz` into `autoresearch/temp8` for archived paths:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
d=autoresearch/temp8/dotty_1/ultra_wedge_transfer
g++ -std=c++17 -O3 "$d/wedge.cpp" -o /tmp/temp8_wedge
g++ -std=c++17 -O3 "$d/rails.cpp" -o /tmp/temp8_rails
/tmp/temp8_wedge "$d/profiles.jsonl"
/tmp/temp8_rails "$d/rails.jsonl" < "$d/rails.in"
python -m autoresearch.temp8.dotty_1.ultra_wedge_transfer.audit "$d"
```

The checked numeric S13 side table is supplied as `s13_details.csv`.
Its SHA matches the pinned independent v20 replay. The audit also
checks the pinned S13/notebook SHA, exact-unit physical walls,
separating axes and the four parser receipts.

Parent rebuilt both C++ binaries independently and reproduced all numeric and exact witness files byte-for-byte.
