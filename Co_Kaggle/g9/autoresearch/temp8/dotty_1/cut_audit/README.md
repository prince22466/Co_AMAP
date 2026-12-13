# Joint cyclic boundary cuts: independent audit

For a frozen *orthogonal* periodic cell, each tile's coordinate projection,
enlarged by 1e-8, gives a forbidden arc for the corresponding cut.
Between successive arc endpoints the set of pierced tiles is constant.
Minimizing the size of the union of the horizontal and vertical masks
over all pairs of such intervals gives the maximum number of whole tiles
retained by any guarded representable midpoint cut. With closed forbidden
arcs an endpoint cannot improve on its neighboring masks, except for
floating-point resolution of arbitrarily small intervals; no interval
arithmetic certificate, skew-cell test, or movable-pose bound is claimed.
Counting unpierced tiles is not a packing-validity check.

* 32 independently shifted analytical five-square controls retain all
  five, and the unwrapped layouts pass four local v20 parser routes at
  worst width 2.750000000000001.
* 480 random projected-vertex audit cases matched the selected masks.
  On 86 of those, the joint cut pierced fewer tiles than picking the
  least-pierced axis cuts separately and breaking ties by first interval
  (up to four fewer). These random coordinate sets need not be packings.

Run from `Co_Kaggle/g9`:
```sh
python -m autoresearch.temp8.dotty_1.cut_audit.cut_oracle
python -m autoresearch.temp8.dotty_1.cut_audit.validate_packing
```
