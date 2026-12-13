# Composition of exact tile lifts

**No score improvement from existing S13 donors.** Instead of starting
another local geometry search, tested two constructive extensions.

- **Frame/subdivision closure.** Alternate adding axis-parallel unit
  frames and magnifying each tile into an integer grid of unit tiles.
  Enumerate to four operations. Keep the shortest state for each
  (count, floor of side) within a depth. This pruning is not exhaustive:
  states in the same integer bin can cross different thresholds after
  future scaling. In 4,485 retained states, no modeled footprint beat S13.
- **Rectangular asymmetric frames.** Use the actual width and height of
  each donor; add an unequal number of integer rows and columns around
  it. A box of width W and height H with n tiles gains i*floor(H) +
  j*floor(W) + i*j tiles, then fits in
  max(W+i, H+j). A decimal clearance is included to avoid contact
  roundoff. In 92,276 donor/frame pairs, there were no modeled gains.

The exact constructor controls passed three v20 parser routes for both
orders of frame/subdivision composition and for an asymmetric extension
that fills a two-tile rectangular donor out to nine tiles. Eval targets
in both runs are the S13 portfolio, not the uniform grid ceiling alone.
No external coordinates were used.

Do not expand the same constructions on these donors. New shorter
seeds remain necessary. One alternative to repeated high-density cases:
rank several small-size open gaps by their **combined** frame leverage
and use exact lower bounds only to eliminate impossible targets, then
start a construction around a viable count rather than the largest
raw v20 gap.

Run from `Co_Kaggle/g9`:

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/analytic/test_analytic.py"
python "$dir/analytic/closure.py" submissions/submission_13.csv /tmp/closure-frame
python "$dir/analytic/rect.py" submissions/submission_13.csv /tmp/rect-frame
```
