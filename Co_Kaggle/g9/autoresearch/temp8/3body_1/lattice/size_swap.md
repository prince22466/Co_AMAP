# Area-preserving temporary size exchange at n=219

After a common repair at the 14.990 target, temporarily shrink 16
tiles, distributing the same total area to all remaining tiles.
Select shrunk tiles by diagnosed overlap/wall strain or uniformly
at random; use an all-unit arm with identical starts and optimizer.
Return every tile to unit side before final relaxation or scoring.
This differs from entrant growth (all tiles are present throughout,
and total area is conserved) and from preserving an input angle field.

| Arm | Best exact side | Median final residual |
| --- | ---: | ---: |
| Strain-ranked size exchange | 15.00080933 | 0.00115449 |
| Random size exchange | 15.00081315 | 0.00117813 |
| Unit throughout | 15.00088734 | 0.00139392 |

There are six matched runs per arm. Temporary size exchange lowered
the median residual but neither exchange arm beat side 15.000 or the
14.990 portfolio target. The two exchange arms are practically tied on
best exact side. Tests check total area and unit-size SAT parity; the
2-by-2 size-exchange positive control restores unit sides and certifies
2.0000000300 across three v20 parser routes. Larger budgets on the
same near-grid basins are not supported. No submission offer.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lattice/size_swap.py lattice/size_swap_receipt.json
