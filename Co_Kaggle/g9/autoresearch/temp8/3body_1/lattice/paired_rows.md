# Interlaced close pairs of equal-angle rows

The straight-row bound excludes only unit-separated rows. This experiment
allows two rows per band at separation d<1. The next band begins d+1
away. The bearing is common but the longitudinal placement is not fixed.
Inside a band any two squares must still be separated by at least one
unit longitudinally, even across rows, so use the union of both rows'
wall intervals and greedily place the earliest next center. For that
union the earliest choice never reduces the possible suffix count.
The constructor adds slight positive clearance.

| Side | Best of 1,709,696 sampled bearing/gap/phase triples | Unit-separated maximum |
| ---: | ---: | ---: |
| 15.96288 | 225 | 236 |
| 15.9828358 | 227 | 236 |
| 17.9844 | 289 | 302 |

All three witnesses pass pinned v20 via all transports. The small
two-row control prevents double counting overlapping longitudinal slots.
The experiment is a sampled result, not a continuous bound on paired
rows. In particular it says nothing about triplets where the outer rows
can share a column but the middle row conflicts with both. No offer or
score change.

Set the same module paths as sliding.py and run:

    OPENBLAS_NUM_THREADS=1 python lattice/paired_rows.py lattice/paired_rows_receipt.json
