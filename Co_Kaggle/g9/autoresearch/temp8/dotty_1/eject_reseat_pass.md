# Temp 8: move a strained full-size tile to an unrelated position

At each of the 58, 75 and 94 targets, five matched starts added full-size tiles to a legal smaller grid. Global relaxation then compared 18 repeated moves: reseat one of the eight most strained tiles, reseat a uniformly selected tile, or apply small independent jitter. Reseating always used the same 384-point boundary/interior proposal budget. After each full-size move a nonlinear refit optimized all poses. Unlike staged growth, no tile is shrunk or dropped, and the walk can change contact topology.

| n | Target side | Median squared residual: ranked | Random | Jitter | Best ranked repair |
|---:|---:|---:|---:|---:|---:|
| 58 | 7.98 | 0.000516 | 0.000655 | 0.177865 | 8.00032054 |
| 75 | 8.962 | 0.002184 | 0.100705 | 0.240147 | 9.00058217 |
| 94 | 9.98 | 0.000629 | 0.089423 | 0.363644 | 10.00047547 |

The ranked arm improved final squared residual on 14 of 15 matched starts against random reseating (not a proof of better packings). Across 45 walks and 810 moves, **no legal improvement**. All best sides remained above the corresponding grid. The separate pinned v20 five-tile control passed and the pressure calculation's summed pair values matched the independent solver residual on a synthetic test. Do not spend more compute on these near-grid targets with this reseating procedure. If revisiting reseating, evaluate it on a different starting topology and require an exact witnessed gain, not just lower residual.

From g9:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.eject_reseat submissions/submission_13.csv /tmp/eject_reseat_receipt.json
```
