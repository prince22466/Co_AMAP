# Interior rotated island at the 190-square target

At the 13.9920 side proposed in Temp 8's diversified score analysis,
place one internally rigid rotated rectangular cluster inside the box.
Then fill its exterior with axis-aligned squares using the continuous
row-center intervals from the staircase work. Unlike the perpendicular
band and bent-fault experiments, the orientation boundary completely
surrounds an island and need not connect to a box wall. No S13 layouts
are input to the generator.

Test 15 rectangular dimensions, 10 angles, five center positions when
they fit, and 25 row phases. Across 15,375 placements, the mixed maximum
is 167 (a 4-by-4 island tilted 40 degrees). The best including an
unrotated island is 169. The rotated-island control and the two maxima
pass all three pinned v20 routes. The existing S13 n=182 layout is
verified independently at 13.9709164362; the island is already 15
tiles behind that baseline before considering the n=190 target.
Do not sample more locations for these rigid rectangular islands.
No submission offer.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/island190.py lattice/island190_receipt.json
