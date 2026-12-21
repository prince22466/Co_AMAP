# Round 27: another exact two-body reduction, still above the gate

The current verified best is unchanged, **1.851791×** from R19.
With an additive gain of three points, the current verified rung is
**4.851791×** and its exact cost cap is **691.621M**. None of the
diagnostic candidates below passes the two-body error limit.

| Same-candidate word and lookup result | E1 Ha | E2 Ha | Actual pre-rejection product |
|---|---:|---:|---:|
| R26 joint champion | 0.016917 | 0.177666 | 588.397M |
| R27 legacy-profile reference with fresh E1 polish | 0.016249 | 0.160851 | 591.092M |
| R27 expanded R35 with paired upper-sheet layout | 0.017149 | 0.166756 | 646.097M |
| R27 expanded R38 with paired upper-sheet layout | 0.018563 | 0.158447 | 688.476M |
| R27 reverse profile continuation | 0.017094 | 0.151445 | 597.462M |
| **R27 champion after exact neighbor and E1 fits** | **0.017338** | **0.147566** | **588.340M** |

The champion reduces E2 by **16.94%** from R26 while E1 still passes.
All 245,760 dirty lookup checks pass. The measured product is
**5.703500× before the E2 rejection**, not a verified score.
[Champion exact audit and hashes](final/README.md).

Both official chemistry limits remain 0.020 Ha. Numerical data and
the reference shifts are unchanged. Actual product is not an official
score when E2 fails.

- **Expansion quota:** one 59-row append-only group cannot reach
  the target even with globally unrestricted directions. R33 needs
  at least **108** new ideal directions; R35 at least **94**. Two
  groups are not ruled out in that relaxation, but the tested greedy
  118 physical rows still yield **0.049902 Ha** with no grouping/rank
  constraints. Continuous joint physical ray training reduces the
  rounded fixed-span floor to **0.044661 Ha**, only a small actual E2
  improvement once grouped. Success needs a better retained geometry
  and/or substantially better new rays, not merely one more group.
  [Optimistic quota with exact controls](quota/README.md) ·
  [Physical training and independent controls](controls/README.md).
- **Expanded hardware path:** the exact upper-sheet two-product pairing
  reduces the same physical R35 table from 10,438 to 9,946 forward
  Toffolis before final E1 polish. Independently re-emitting the E1
  transfer passes all **491,520** real 12-bit dirty/padding/XOR/undo
  checks at 9,958 forward Toffolis, peak Q122, scored Q393.
  R38 also passes E1. On the identical final R38 table, the stock
  compiler costs **742.771M** before rejection, above the budget;
  paired pages cost **688.476M** and pass the exact lookups. Its E2
  still fails. [Paired-layout experiment](fresh/README.md).
- **Core chemistry:** compare same geometry, fresh and transported
  one-body frames, freeze the strongest two-body archive, and verify
  the selected exact words in the unchanged chemistry and resource
  APIs. [Geometry work](profile/README.md) and
  [independent cold E1 matched control](controls/README.md). Reverse
  long-profile E2 0.151445 (matched 0.160438) and the additional
  neighbor pass E2 0.147566 (matched 0.151121) are both independently
  re-emitted after E1 transfer.
- **Final 30× resource lane:** compact, separately priced work
  remains outside the E2 threshold: **1.449926 Ha** versus **1.476480
  Ha** matched, at **1,405 T/pass, peak Q120 and scored Q373**, all
  81,920 exact checks. The overly generous fixed-compact-span bound
  requires at least **229** additional ideal directions.
  [Compact tests](compact/README.md).
