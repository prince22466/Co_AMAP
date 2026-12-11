# Mobile donor recombination in the sub-16 family

**No score improvement.** This pilot is separate from the six-vacancy
grid starts in PR #289 and from the fixed-exterior corridors at n=309.
Move two known S13 donors within side 15.9997; discard any whole tile
that exits the box. Neither donor is declared fixed. For each transform,
choose the largest mutually compatible subset of the union. Because
each donor is already a packing, the cross-donor conflict graph is
bipartite. Maximum matching and the resulting minimum vertex cover
make the cardinality exact for that sampled transform.

- 12 donor pairs × 324 transforms = 3,888 geometry comparisons.
- At zero permitted overlap, best count **241**; no n=242 offer.
- Permitting up to 0.025 sampled SAT overlap gave **248** from two
  transformed 241 donors. Permitting 0.075 gave **249** from 241 + 238.
  These are **not legal** packings.
- 24 nonlinear + LP repairs of the strongest soft starts, trimmed to
  242 or 246 tiles, yielded **no** layout below 16. The closest residual
  at n=242 was about 0.00001979 at side 15.99975; n=246 also came close
  to 16, not to its 15.96288 portfolio target.
- Matching cardinality equaled exhaustive search on 30 small graphs.
  A two-donor fixture combining two layouts into a three-tile layout
  passed all three v20 parser routes.

Next: keep cardinality as the first criterion but use overlap/repair
cost to break ties. The current unweighted maximum selects one of
potentially many equally large sets. If a cost-aware selector cannot
give a verified improvement at n=242 on held-out transforms, do not
scale this particular two-donor approach.

Run from `Co_Kaggle/g9`:

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/interlace/test_mobile.py"
python "$dir/interlace/mobile.py" submissions/submission_13.csv /tmp/interlace
python "$dir/interlace/polish_mobile.py" /tmp/interlace /tmp/interlace-repair
```
