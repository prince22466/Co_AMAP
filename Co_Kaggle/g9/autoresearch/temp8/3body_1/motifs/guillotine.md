# Heterogeneous guillotine composition

Tested whether combining four unrelated rectangles beats a full S13 layout.
Split the target along one straight seam, then stack up to two motifs in
each column, with independent choices of height and source. An empty motif
keeps one-, two- and three-piece alternatives in the comparison. This differs
from the older frame search (one donor plus strips), the pinwheel (cyclic
rather than guillotine), and continuous rigid interlocking (overlapping boxes).

The finite catalog has 6,679 entries from axis-aligned grids and five
bearings of every S13 group, both rectangular orientations. For each width
the height-prefix maximizers give the best stack at that width. The first
split scans all relevant catalog width events up to half of the box (the
two columns are interchangeable), plus a uniform cross-check grid. A true
5-by-5 four-block grid and a two-piece rotated-donor construction pass all
three pinned v20 routes.

Across 17,674 split positions at 13 target counts, no composition beat
the best single piece; all target boxes were 2e-7 shorter than their S13
baseline. At n=309/318, the genuine two-column compositions reached 306,
versus 308 for the single donor. At n=738 and n=794 they match 737 and 793
respectively, not enough. This bounds only these catalog pieces and this
two-stage partition: it says nothing about seams along individual tile
edges or donors allowed to deform. No S14 offer or score change.

Reproduce with the earlier motif module paths:

    OPENBLAS_NUM_THREADS=1 python motifs/guillotine.py s13.csv motifs/guillotine_run
