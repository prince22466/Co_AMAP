# Count-matched, overlap-weighted donor selection

No valid sub-16 candidate. Keep the requested count fixed at 242 or 246
and forbid overlaps greater than the original trial limit. The MILP charges
the sum of squared separating-axis overlap depths over the remaining selected
pairs. The control uses the original maximum-cardinality selector followed
by trimming high-overlap tiles. Both keep the same donor poses and use the
same nonlinear plus hard-LP refit.

| Transforms | Pairs attempted | Both returned a start | Weighted lowered initial cost | Weighted lowered final max violation |
| --- | ---: | ---: | ---: | ---: |
| Previously best integer phases | 12 | 11 | 11 | 10 |
| Fresh ±0.004 correlated shifts | 24 | 9 | 9 | 7 |
| Fresh ±0.037 correlated shifts | 24 | 1 | 1 | 0 |

Pairs use both donor IDs, slack, count and the entire transform; completion
order is not used. At the old transforms the median squared-overlap cost
was 0.337× the control among 11 comparable starts; the median final maximum
of wall and overlap violation was 0.768×. Best weighted residual at target
15.99975 was 0.00001525 for 242 tiles. **Zero** shorter hard-LP fits, across
all 120 attempted method/transform combinations. The pre-polish cost is
useful for screening, but it does not resolve the limiting topology. At
±0.004 the weighted model returned a start in nine of 24 cases, while the
control returned 23; a solver without a returned start or certificate does
not prove infeasibility.

Validation: 24 exact small-graph comparisons, one fixed-count infeasible
control, and one trimming control. Files `weighted_anchors.jsonl`,
`weighted_004.jsonl`, and `weighted_037.jsonl` are the recorded receipts.
No more tuning of this two-donor variant without a genuinely different
seed or a new type of contact change.

Run after the donor screen described in `README.md`:

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/interlace/test_weighted.py"
for suffix in anchors 004 037; do
  extra=""
  case "$suffix" in
    004) extra="--neighbors .004";;
    037) extra="--neighbors .037";;
  esac
  python "$dir/interlace/weighted.py" submissions/submission_13.csv \
    /tmp/interlace/receipt.json "/tmp/weighted-$suffix" $extra
done
```
