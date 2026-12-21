# Round 25: the one-body gate passes; the two-body gate remains

Round start and end verified best: **1.851791×** (unchanged R19).
The additive round target is still **4.851791×**, capped at **691.621M**.
The new candidates below use original FeMoCo data, unchanged
numerical gates, and actual emitted lookups; their costs are measured
products before official rejection, not verified scores.

| Candidate | E1 Ha | E2 Ha | Measured pre-rejection cost |
|---|---:|---:|---:|
| R24 strongest prior candidate | 0.087624 | 0.346503 | 628.441M |
| R25 lattice and offset fitting, old E2 geometry | **0.016291** | 0.346503 | 633.084M |
| R25 improved E2 geometry and fitted E1 | **0.013790** | 0.279490 | 677.907M |
| Same new E2 geometry, with recovered cost margin | **0.018634** | 0.279490 | 650.621M |
| Stronger profiled geometry, independent E1 transfer | **0.016745** | 0.272287 | 619.715M |
| **R25 champion after both fits** | **0.016993** | **0.238669** | **594.827M** |

Both error limits are **0.020 Ha** each. The 7-bit design can now
pass the one-body limit without changing its two-body words or
coefficients. The second error still prevents a verified +3×
milestone. The round champion is **5.641306× before chemistry rejection**
with **14.0%** margin below the allowed cost; exact lookup passed all
245,760 checks. No official acceptance replay is claimed for a known
failed chemistry result. The two-body fit must change: weights
alone cannot get below its fixed-span bound.

## What moved the result

- **One-body:** exact-coordinate lattice moves on the actual one-body
  words followed by alternating native physical offset refits. Fixed
  words with arbitrary relaxed eigenvalues and offsets had a 0.061717 Ha
  floor on the incumbent, so offset-only fitting could not reach the
  threshold. Recompiling the preferred lattice+offset candidate passed
  all **245,760** dirty/padded XOR and undo checks. See
  [one-body recipe and exact controls](onebody/README.md).
- **Two-body:** exact-guarded orbital retraction and variable projection
  with a periodic angle-grid penalty. For each group, optimise the
  physical orbital geometry while solving its best coefficient block,
  then evaluate exact rounded words and keep only genuine molecular
  loss reduction. [Geometry experiments](geometry/README.md).
- **Integration:** reapply the checked lattice-based E1 method to the
  independently improved E2 geometry, then recover budget at fixed
  one-body words without surrendering the E1 gate. See the
  [first joint transfer](integration/README.md), [second independent transfer](transfer272/README.md), and
  [champion exact joint audit and full recipe](final/README.md).
- **Independent design controls:** a 20-tree shared-chart screen,
  group splitting, missing-span moves, channel expansion, global
  continuous optimization and direct joint rounding tests. None of
  those variants displaced the best exact-guarded fit. In particular
  lowering a global span floor alone did not improve the group-limited
  E2 fit, and continuous error cannot be substituted for exact b7
  chemistry. [Controls and reproduction](controls/README.md).
- **Final 30× lane:** test invertible, chemistry-changing output
  transformations on the fixed molecular lookup without increasing
  the tracked Toffoli price. [Compact tests and exact controls](compact/README.md).
