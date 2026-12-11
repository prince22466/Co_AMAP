# Sliding rows plus independently rotated wall patches

**No score improvement.** Combined the sliding-row lattice with a new
lattice patch in a wall band. The core is not fixed: for every pair of
templates a bipartite maximum matching finds an optimal count at the
sampled placements and overlap threshold. The two-wall pass chooses
independent patches at opposite walls simultaneously; the wall bands
are disjoint so they form a single nonoverlapping input to matching.

| Screen | Matching evaluations | Best at side 15.9997 | Best at side 17.9847 |
| --- | ---: | ---: | ---: |
| Single wall | 68,256 | 238 | 302 |
| Two opposite walls | 25,992 | 238 | 302 |

Best counts were unchanged both with zero overlap allowance and with
0.03 provisional overlap. They do not beat the exact sliding-only
donors from the previous run, let alone the S13 counts 241 and 307 in
these boxes. Some trials replace tiles to change the interface, but no
total count improved enough to start an exact candidate. The small
opposite-wall fixture passed all three v20 parser routes.

Next: if working on rows, replace a *whole short row near a tilted seam*
with a mixed-orientation row, not another wall nearest-neighbor patch.
Alternatively validate how many sizes can be improved using a different
existing seed and an analytically guaranteed construction. This test
does not exhaust all orientations, patches or layouts.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/interlace" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/lattice/test_lattices.py"
python "$dir/lattice/walls.py" /tmp/wall-lattice
python "$dir/lattice/two_walls.py" /tmp/opposite-wall-lattice
```

`wall_receipt.json` contains per-box maxima, counts and exact parameter
choices from the replay.
