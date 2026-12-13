# Cluster moves on already-packed sizes

**No score improvement.** This pilot operates on S13's accepted
layouts at n=155, 199, 232, 295, 303, 332, 414 and 456. These are
independent of the speculative below-grid high-count seeds. At each
size compare the unchanged seed to short rigid cluster turns, cluster
reflections, and independent noise. All branches undergo the same
two-stage optimizer schedule, then a strict fixed-angle LP strictly
below the original side. The target side is the less aggressive of a
0.0012 compression or half of the archived reported gap.

There were 25 runs per size, 200 total, with zero shorter hard-LP
fits. The untouched geometry gave the best remaining residual on
some sizes; perturbations helped others move closer to their target
box, but none became legal improvements. The result is a comparison
of those bounded starts, not a proof of local optimality. The unit
control checks that both cluster transformations preserve internal
distances and that the small LP output passes all three parser routes.

Next try near-full **continuations from adjacent counts with a
different contact topology**, instead of making more moves on the
same accepted incumbent. Track any certified minor gain independently
of progress to the 22.04 target.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/polish/test_hop.py"
python "$dir/polish/hop.py" submissions/submission_13.csv \
  autoresearch/common/records/2026-12-09/submission_9_frontier_gaps.csv /tmp/cluster-hop
```

The receipt includes each size's control and best infeasible residual.
