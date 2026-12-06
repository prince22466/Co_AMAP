# Evaluation

Sources: [Kaggle overview](https://www.kaggle.com/competitions/squares-in-squares/overview) and [official metric notebook](https://www.kaggle.com/code/metric/squares-in-squares).

## Objective

For puzzle n, let L be the side length of the tightest axis-aligned container.

```text
score(n) = L / sqrt(n) - 1
total = sum(score(n) for n = 1..1000)
fallback(n) = ceil(sqrt(n)) / sqrt(n) - 1
```

Lower is better. Missing puzzles and puzzles with unparseable coordinates receive the grid fallback. Other rejection and clipping behavior must be checked against the current official metric.

## Geometry

For a square with center (x,y) and angle a, the axis-aligned half-extent on both axes is h = (abs(cos(a)) + abs(sin(a))) / 2.

Compute extrema across all squares using x +/- h and y +/- h. Then L = max(x_max - x_min, y_max - y_min). Do not compute L from centers alone. The evaluator computes L; it is not a submission column.

## Numerical validity

Non-overlap is mandatory. A float64 separating-axis test is useful for search but is not a substitute for official certification. Near-contact configurations can be rejected due to decimal serialization and rigorous numerical checks. Re-read the emitted CSV, use sufficient precision, and certify with the official metric before accepting improvements.

The precise tolerance, precision escalation, schema validation and invalid-puzzle behavior are version-dependent. Do not hard-code unofficial assumptions. See [source_manifest.md](source_manifest.md).
