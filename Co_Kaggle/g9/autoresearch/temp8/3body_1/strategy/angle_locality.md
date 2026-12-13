# Measured angle locality in S13

Angles of squares within 1.15 tile widths were compared modulo 90°, retaining sign. This is measured in existing packings, not a legality condition or a way to predict an optimal angle.

| S13 groups | Neighboring pairs with both tiles tilted | Bearings within 0.5° | Exact shuffled-label expectation |
|---|---:|---:|---:|
| All 559 explicit groups | 191,962 | 88.25% | 36.90% |
| Near-integer from below (side fractional part ≥ 0.97) | 17,286 | 81.15% | 27.47% |

The null shuffles tilted bearings only within each packing, leaving tilted centers unchanged. Its expectation is computed directly from the fraction of matching distinct labels in each group and the number of near edges, not estimated by random trials. The 51 near-grid groups have no tile within 0.0001° of diagonal. Groups have shared ancestry, so treat this as descriptive evidence for a matched coherent-region versus shuffled control, not a confidence interval. There is no candidate or score change.

Replay from `Co_Kaggle/g9`:

    python autoresearch/temp8/3body_1/strategy/angle_locality.py submissions/submission_13.csv
