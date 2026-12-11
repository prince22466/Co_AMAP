# Temp 8: necessary angle budget before position fitting

For a square at bearing folded to θ in [0,45°], write (w=cos θ+sin θ). The minimum total intersection length on unit-spaced parallel lines is (2/(1+w)). Its cross-section length is a trapezoid, and its periodized sum is piecewise linear. The minimum occurs as one line enters the support and the other is at distance (1-w/2) from the center. For axis squares choose a generic line offset to avoid boundary tangencies. Given a box of side (L), choose the shift with (k=lfloor L\rfloor) lines inside. Their total usable length is (kL). Thus every feasible layout must satisfy
[
  sum_i d(	heta_i) ge n-kL,qquad d(	heta)=(w-1)/(w+1).
]
Since (d) is increasing and concave on the folded interval, Jensen also implies a lower bound on the **mean folded bearing**. The most tilt can contribute per tile is (d(45°)=3-2\sqrt2); a lower bound on the number of non-axis tiles follows. Neither condition is sufficient.

| Target | At least this many non-axis tiles | Mean folded bearing at least |
| --- | ---: | ---: |
| 58 in 7.98 | 13 | 4.578° |
| 75 in 8.9573 | 20 | 5.629° |
| 138 in 11.990 | 36 | 5.590° |
| 190 in 13.992 | 48 | 5.364° |
| 318 in 17.9844 | 72 | 4.804° |

In particular the previous n=138 chevrons had RMS tilt near 0.00355 radians immediately after angle release, below the required **mean** of 0.09756 radians. That configuration can't be repaired by moving centers alone. Use the actual summed tilt contribution to reject or redesign a fixed-angle scaffold before spending compute on it.

The independent polygon cross-section check agreed with the formula at all 120 tested bearings within 6.36e-14. The necessary test also passed all 559 archived S13 groups. No new packing or score.

    PYTHONPATH=. python -m autoresearch.temp8.dotty_1.bearing_budget submissions/submission_13.csv /tmp/angle_budget.json
