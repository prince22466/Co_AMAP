# Use S5-relative recovery as the scale gate

The S3-relative benchmark stays useful as a smoke test, but S5 alone
already meets or exceeds its 90% gate at n=11, 28 and 106. Rechecked
against the pinned repository calibration data:

| n | S5's fraction of S3→S13 improvement | 90% S5→S13 side gate |
| --- | ---: | ---: |
| 11 | 90.048% | 3.878058098250354 |
| 28 | 95.602% | 5.824842912843968 |
| 106 | 94.006% | 10.823460047538225 |

The next 28/106 generator should meet the stronger gate with an exact
three-parser witness, using documented inputs and holding all S13 poses
out. Then verify transfer on another case before scaling. A new
Submission 14 offer still has to **strictly beat S13**.

Positive control: independently implement Göbel's n=28 construction
as described in [Friedman's survey, Figure 3](https://erich-friedman.github.io/papers/squares/squares.html).
The generated fixture passed decimal, round-trip and default parser
paths at side 5.828427125229032. It passes the S3 gate but not the S5
gate and does not beat S13. It is not a candidate or an external
coordinate import.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam" OPENBLAS_NUM_THREADS=1
python "$dir/calibration/gates.py" "$dir/method/calibration_summary.json" /tmp/gates.json
```
