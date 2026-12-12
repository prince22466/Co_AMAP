# Equal-area octagon-to-square calibration

**No score offer.** Both arms use exact supports for eight wall planes,
the same nominal area, objective calls and square finishing repair.
One shrinks all four corner clips together; the other holds the
same-area open square throughout. Individual tiles stay unit squares.
Intermediate soft-objective states can overlap or penetrate walls.

On the n4 planted tilted 2×2 blocks, the octagon initially encloses the
input whereas the same-area square doesn't. Both arms recover 16/16
below 2.0012; best sides 2.000024590912064 octagon, 2.000134650377650
direct. The two final contact graphs match in every pair. The exact
rigid-2×2 audit rules out a glued block at *all four* intermediate
scheduled stages, at any bearing. In fact the soft intermediate stages
show nonzero overlap and insufficient diagonal clearance. This is a
real change in the search objective, not evidence of a feasible
continuous hard path.

Blind n10: octagon **0/48** at best **3.717158772502371** versus direct
**2/48** at best **3.70781139255844**, strict gate **3.70825**.
Neither beats S13's 3.7071067811865476. The final near-contact graph
changes in all 48 matched trials (median 7.5 changed contacts), yet
octagon loses on width in 31/48. No production count.

The original 128 endpoints pass three pinned parser routes. The six
saved input/positive-control/best CSVs also pass independent four-route
checks. Clean replay reproduced the full receipt, spec and six CSVs
byte-for-byte.

From `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=autoresearch.temp8.dotty_1.ultra_benchmark
python -m "$D.octagon_open" octagon_replay
P=autoresearch/temp8/dotty_1/ultra_benchmark
python "$P/octagon_block.py" --stage .95 2.2362 --stage .79 2.1632 --stage .60 2.0952 --stage .40 2.0532 --stage .20 2.0232 --stage 0 2.0012
gzip -dc "$P/octagon_open/receipt.json.gz" | cmp octagon_replay/receipt.json -
```

The block check computes a sharp threshold for a rigid side-two square,
not a bound on four independently movable tiles. A separate numerical
check compares 32,769 sampled rotations using explicit vertices at
201 clip proportions. Threshold derivation is in `octagon_block.py`.
