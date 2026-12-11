# Stair-step fill outside rigid tilted bands

The plain two-strip count sets aside an axis-aligned rectangle for its
core. Its unused strip edges are not straight at tile level. Replace
that rectangle count by explicitly fitting axis-aligned unit squares
in the remaining space. For each horizontal row, intersect the four
separating-axis projections of every tilted obstacle with the row to
obtain its forbidden center interval. Greedily choose the first legal
center, skip one padded pitch, and repeat. This maximizes horizontal
occupancy for the fixed sampled y phase and rigid bands, and allows
rows to cross the nominal strip rectangles. Some starts remove the
one or two most protruding tiles at the bottom band's right end.

| Box side | Matched starts | Beat own rectangle | Largest gain | Best count |
| ---: | ---: | ---: | ---: | ---: |
| 15.96288 | 126 | 31 | 2 | 236 |
| 15.9828358 | 126 | 35 | 2 | 236 |
| 17.9844 | 126 | 39 | 2 | 302 |

The best overall counts still tie plain bands. The highest-count and
largest-improvement witnesses each passed all three pinned v20 routes.
The fill also recovers a nine-square grid split around two fixed square
obstacles. This is a fixed-band test with sampled y phase, not a bound for
deformed bands, other y separations or non-axis-aligned fills. No offer.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/stair_fill.py lattice/two_strips_receipt.json lattice/stair_fill_receipt.json
