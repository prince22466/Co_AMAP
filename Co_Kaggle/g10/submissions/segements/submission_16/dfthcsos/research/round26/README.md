# Round 26: two-body error down another 26%, one-body gate still passes

The fully verified best entering and leaving the round remains
**1.851791×** from R19. The current additive round target is still
**4.851791×** and the measured cost budget is **691.621M**.

| Exact word and resource result | E1 Ha | E2 Ha | Measured cost before rejected chemistry |
|---|---:|---:|---:|
| R25 joint baseline | 0.016993 | 0.238669 | 594.827M |
| R26 improved geometry, first scaled profile | 0.017106 | 0.204249 | 582.942M |
| **R26 champion, second scaled profile** | **0.016917** | **0.177666** | **588.397M** |
| R26 alternative with 12-bit disjoint layout | 0.017138 | 0.227005 | 659.101M |
| 12-bit layout expanded from the scaled-wave candidate | 0.018741 | 0.195907 | 664.517M |

The R26 champion meets **E1 ≤0.020 Ha**, but not **E2 ≤0.020 Ha**.
All **245,760** exact dirty, padding, XOR and undo checks pass on the
champion. Its measured product converts to **5.702949× before rejection**,
not a new verified score. No chemistry threshold or verifier changed.

- **Main reduction:** curvature-normalized orbital search with
  split-wave finite rounding and exact loss guards. The 75-step
  continuation reached **0.177666 Ha**, versus **0.203768 Ha**
  frozen at the same stage. E1 was independently re-fitted on the
  same exact two-body basis. [Orbital profile controls](profile/README.md) ·
  [Full joint audit and exact hashes](final/README.md).
- **Avoid the 2,048-address cliff:** place the lower dense sheet and
  upper sparse pages under distinct address conditions on the same
  physical rows. The identical 12-bit R34 table required **9,397
  forward Toffolis** in the new exact layout vs **17,324** in the
  best tested stock layout. The R35 physically calibrated control
  also passes E1 with all **491,520** lookup tests and meets the whole
  cost budget. This is a new avenue for more orbital rows, not a
  conclusion that increasing rank is sufficient. [Disjoint layout
  and expanded chemistry experiments](fresh/README.md) ·
  [E1 transfer on the strongest expanded chart](fresh/wave-physical/README.md).
- **Separate final-30× compact research:** protect the fixed original
  data and address padding while testing row redistributions and
  spending the released five-bit workspace on new physical rays.
  The enriched five-bit chart passes exact lookup checks at **1,246
  T/pass / peak Q120** and **103.458M** at the explicit λ52 scenario.
  Exact word E2 still fails at **1.477489 Ha**.
  [Compact lane details and exact evidence](compact/README.md).
- **Independent limits:** rotating one exact word ray at a time
  improved its matched fixed control, but less than the joint metric
  optimizer. Direct dual-variable lattice rounding, residual atom
  substitutions and one-shot PSD shadow corrections did not advance
  the winning route. [Controls and reproduction](controls/README.md).

The next experiment must keep changing two-body geometry. At a fixed
span of **0.065115 Ha** no amount of coefficient-only fitting can give
this chart E2 ≤0.020 Ha. The disjoint layout is one measured way to
buy more rows within the current budget.
