# n=28 generator without incumbent poses

**No score improvement.** Compare 24 seeds each from independent Latin
hypercube centers, staggered centers, and an axis/tilted fault grid.
None reads any submission or pose file. Carry each full layout
through six decreasing walls, then run fixed-angle LP and three
parser checks. The stronger historical gate is 5.8248429128.

| Start family | Best exact side | Best final max violation |
| --- | ---: | ---: |
| Latin hypercube | 6.0000008279 | 0.0251103 |
| Staggered | 5.9709250895 | 0.0253472 |
| Fault grid | 5.9656269216 | 0.0253958 |

In 72 starts and 432 stages, even the strongest exact result missed
both the classical control (5.8284271252) and the historical S13
side by substantial margins. No merit in scaling these initialization
families under the current optimizer. Reframe the next search around
a topology implied by verified constructive evidence, not generic
global jitter. The test checks generator replay and distinct poses.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/calibration/test_global28.py"
python "$dir/calibration/global28.py" /tmp/global28
```
