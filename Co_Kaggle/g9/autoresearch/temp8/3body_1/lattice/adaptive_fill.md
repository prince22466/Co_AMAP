# Adaptive row-center selection around S13's tilted skeleton

At side 13.9920, keep the tilted portion of eight nearby S13 donors
(n=175–182), release the near-axis tiles, and refill with axis-parallel
rows. Use three orientation cutoffs and both possible row directions.
Dilation of the retained centers by 1e-10 protects v20 transport; no
tilted tile grows. For each tested row height, greedily fill the exact
permitted horizontal intervals. Choose the combination of row heights
with one padded unit of separation and most total tiles by weighted
interval scheduling. A 24-phase bank of uniform rows is a matched
control and is contained in the adaptive height pool.

There were 48 fixed-skeleton comparisons, with 58,549 row positions in
total. Adaptive height selection beats uniform phase in all 48. The best
design reconstructs 176 sites from the S13 n=182 skeleton, versus 169
with uniform phase. The largest within-skeleton gain is eight (158→166
from n=175). Both selected packs and the small nine-square positive
control pass pinned v20 via all three parsers. The intact S13 n=182
donor still beats all reconstructed layouts, and none reaches n=190.

These bounds are for the discrete height pools and unit-separated whole
rows, not arbitrary 2D placement. Repeating the same process at denser
height samples is not a good next bet: allow different height structures
in separate horizontal regions or move the tilted interface itself.
No submission offer.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/adaptive_fill.py s13.csv lattice/adaptive_fill_receipt.json
