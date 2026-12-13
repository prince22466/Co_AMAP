# Public-method pilot: delete, compact, reseat

**No score improvement.** The author's [Hopper notebook](https://www.kaggle.com/code/goodpjw2008/squares-in-squares-hopper-records-lb-22-08827)
describes deleting a tile, squeezing the remainder, and then hopping.
The independently authored pilot here tests just the **intermediate
squeeze**, not a reproduction of Hopper's objective or its leaderboard
score. The public [SQUISH audit](https://github.com/jlevy/squares/blob/main/packing/resources/web/squish-401-2026-10-07/README.md)
also describes neighbor-count starts and warns that display decimals
are not always the exact certificate side. No external coordinates or
code were downloaded/imported; all four seeds came from S13.

At n=155, 232, 295 and 456, use six spatially separated strained tiles
per case. Delete one, and choose a different hole from the finite pose
sampler. In one arm only, compact the remaining tiles first. Both
arms are compared at a 0.0005 smaller wall, with a final hard LP
below the incumbent. All poses remain unit-sized.

- 24 matched pairs; intermediate compaction gave a lower final max
  violation on 16. It did not dominate at every size.
- Best compacted max violation 0.00460 (n=155), much worse than the
  previous n=155 same-layout control, roughly 0.000063.
- No shorter LP or three-parser offer. The exact four-tile fixture
  and strain-rank control passed. This does not evaluate multi-hop
  propagation or a new initial contact topology.

Do not scale this one-ejection contrast on the same starts. A next
method benchmark should require repeated gains against positive amenable
controls and diversify seed geometries rather than reporting raw
restart count.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic":"$dir/growth" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/method/test_eject.py"
python "$dir/method/eject.py" submissions/submission_13.csv /tmp/eject-method
```
