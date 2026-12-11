# Temp 8: continuous rigid rotation of the full S13 archive

Can we tighten the outer box without changing any relative contacts? Tested every nonempty S13 group. The convex hull's four supporting vertices change only at edge-normal events, considered modulo 90°. Between events both spans are positive sinusoids and each is concave, so the minimum of their maximum occurs at an endpoint or where the two spans cross. The implementation evaluates those bearings instead of using an angle grid. This optimizes floating-point hull geometry, not a proof over submitted decimal literals at sub-roundoff scale. Any gain above 1e-7 side units would be checked separately after restoring clearance and using pinned v20.

**559 packings, 4,881 candidate bearings, zero offers.** The largest predicted side saving was 1.07e-14 (floating-point noise). The rotated 3×3 positive control recovered side 3.00000004 under pinned v20, down from 3.61511279. A 3×1 rectangular hull independently checked an interior crossing (minimum side sqrt(8)). There is no useful rigid-bearing improvement in this archive; a smaller box requires changing relative tile poses or a different layout. S13 remains unchanged.

From g9:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.caliper_audit submissions/submission_13.csv /tmp/temp8-calipers
```
