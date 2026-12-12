# Adjacent-count continuation on eight S13 target sizes

**No score improvement.** For n=155, 199, 232, 295, 303, 332, 414 and
456, start from the n−1 and n+1 S13 layouts rather than perturbing
the target incumbent again. For a smaller donor, pick spatially
distinct sites with the best sampled placement clearance and insert
one full-sized tile. For a larger donor, delete one tile at an extreme
wall or in a tilted area. Keep all tiles unit size. Relax first at a
slightly loose wall, then twice in a box 0.0008 below the incumbent.
Try strict LP refits at every stage; accept only after three v20 checks.

Across 88 starts and 264 stages there were no exact improvements.
At every tested size, the best final residual came from an n+1
deletion, not an n−1 insertion. Best max violation across the entire
pilot was 0.00102318 at n=456 from n=457, still larger than the
0.00010325 same-size control in the preceding cluster-move pilot.
This rules against spending more compute on these specific
adjacent-count geometries. The four-tile insertion and deletion
controls passed; the insertion test certifies the final coordinates
through all parser routes. Positions found with fewer than 12
neighbors now work in the reused gap sampler.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic":"$dir/growth" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/polish/test_adjacent.py"
python "$dir/polish/adjacent.py" submissions/submission_13.csv /tmp/adjacent
```
