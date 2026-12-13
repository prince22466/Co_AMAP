# Independent row structures on either side of a seam

The previous whole-width row DP could reconstruct only 176 of S13's
182-tile geometry at side 13.9920. A single row height structure
forces unrelated x regions to stay synchronized. Here the tilted
skeleton remains fixed (and may cross the seam); only replacement
axis-aligned tiles are partitioned. Each open region independently
optimizes rows with the same exact horizontal interval calculation.
Use either horizontal rows in both regions, or vertical rows on the
right. No tile crosses the seam unless it is part of the unchanged
tilted skeleton.

The 16 matched starts use S13 n=179–182, two tilt thresholds and
both coordinate orders. At 21 seam positions per start, independent
parallel rows beat whole-width rows in 14 of 16 starts and reach 178
versus the whole-width maximum 176. The crosswise arm beats its
matched whole-width count in five starts but reaches only 175.
The best in each arm and the 25-tile obstacle control pass all three
v20 parser routes. Both arms are still weaker than leaving the S13
n=182 donor intact, let alone packing 190. This rules out scaling
these particular one-seam models, not moving the donor itself.
No submission offer.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/regional_fill.py s13.csv lattice/regional_fill_receipt.json
