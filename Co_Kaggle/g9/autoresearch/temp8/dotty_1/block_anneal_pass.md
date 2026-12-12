# Temp 8: coordinated folds for n=75

A side of 8.9620 would, **if achieved**, give 10 sizes with integer frames and a projected total local score of 22.03993244. This is hypothetical, not a packing or leaderboard score. At 8.98, the same projection is 22.05863980.

The 48-start pilot matched the vacant sites, angle scale, and random seeds across a sinusoidal shear, counter-rotated quadrants, a rotating staircase junction, and independent noise. Each full 75-tile layout was relaxed at five decreasing box sizes (9.10, 9.04, 8.998, 8.98, 8.962), using the previous fit to start the next stage. A fixed-angle linear program tested whether separation axes from each relaxed layout allowed a legal improvement. A pinned v20 check, not an LP estimate, was required to call a packing a candidate.

| Seed family | Best LP span across five stages | Median final squared residual |
| --- | ---: | ---: |
| Sinusoidal shear | 9.0000016852 | 0.00241954 |
| Counter-rotated quadrants | 9.0000001623 | 0.06319282 |
| Staircase junction | 9.0000001613 | 0.00252581 |
| Independent noise | 9.0000035241 | 0.00253542 |

None beat the 9×9 reference, and **no candidate was produced**. The jittered five-tile positive control verified at side 2.7145213253. The staircase gave the lowest individual residual (0.00192309 at 8.962), but its best side over all trials stayed above 9. This does not exclude other 75-tile layouts. Retire six-hole 9×9-derived starts for now; a next test should change how the tiles are placed, not add more jitter to them.

Reproduce from the g9 folder with NumPy 2.3.5 and SciPy 1.17.0:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python -m autoresearch.temp8.dotty_1.block_anneal \
  submissions/submission_13.csv /tmp/block_anneal_receipt.json
```

The archived receipt includes input hashes, the 240 stage records and the control.
