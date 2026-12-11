# Interlock independently bearing rows across an oblique interface

Freeze the exact rows on one side of an oblique seam, then remove the
seam constraint on the other side. In the new bearing's coordinate
frame, intersect each row with the true rotated box and subtract
the forbidden intervals from every frozen square. Greedily refill
the remaining intervals at unit pitch. This allows complements
to cross the nominal seam and interlock. It does not impose a
finite x-site lattice and does not move the first-side geometry.

Compare against the same seed and angles with the original straight
seam present. The new half uses padded pitch 1+1e-7 so expected
one-unit contacts survive evaluation. A planted center square
with eight free neighbors tests nontrivial obstacle subtraction.
All best cases are scored with all three pinned v20 routes.

| Box side | Straight control within sampled starts | Interlock maximum | Intact S13 donor |
| ---: | ---: | ---: | ---: |
| 13.9920 | 172 | 178 | 182 |
| 14.9900 | 198 | 206 | 210 |
| 17.9844 | 295 | 301 | 307 |

All 120 starts per target have at least one matched bearing where
interlocking raises the count. However, the best different-bearing
witnesses use a separation of only 0.006667 rad (about 0.382°),
and none beats the old unpartitioned donor. This is diagnostic only,
not a continuum bound. No score or candidate change.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lattice/interlock_rows.py lattice/interlock_rows_receipt.json
