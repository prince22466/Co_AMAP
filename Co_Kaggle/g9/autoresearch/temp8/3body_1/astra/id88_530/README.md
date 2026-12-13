# Can the two forced ID 88 phases alone recover tile 530?

**No, under this fixed shift model.** The extra permitted copy pays exactly the theoretical deficit in the earlier [weighted cover](../carve530/README.md), but not enough to satisfy every local requirement at once. A 26-step Boolean contradiction rules out 530. This does not exclude other donor transformations or free continuous placements. No score or submission.

## One registered decision

Board `75d707e`: use only S13 n577. The side is the larger projected donor span minus one, **23.518286352542123…**; lower corner at zero. Each source square has four shifts with unchanged bearing. Label `4*i + b` subtracts `(b % 2, b // 2)` from the center of source tile `i`. Force source 88 labels 353 and 355: shifts (−1,0) and (−1,−1). Forbid every other same-ID pairing and every separating-axis penetration above 10⁻⁸. The exception itself has a tiny, positive penetration of ≈2.79×10⁻³³ before any possible clearance. It is not a literal legal end state.

The donor filter reads the count field before parsing any pose. At 65-digit precision the fixed graph has **2,114 wall-valid options and 10,237 conflicts**. One single-threaded decision took 1.14 CPU seconds (30-second cap). No optimizer, additional trial, refit, output packing or v20 score calculation was needed.

## Why the extra copy fails

All 608 earlier cover cliques were checked against this graph. Normally they budget 3,703 units, and every option consumes at least 7. Permitting this specific pair raises **one** clique's capacity from one to two, adding weight 7. Since 3,703+7 = 530×7, any 530 must use every unit: no selected option can cost over 7, and every clique must meet its capacity exactly. This deduction, not an LP tolerance, allows the following forced chain:

| Clique (zero-based) | Required placement | Reason |
|---:|---:|---|
| 150 | 427 | Forced 353/355 exclude 349, 352, 430. |
| 131 | 351 | 427 excludes 292; forced phases exclude 293, 354. |
| 121 | 295 | Forced phases exclude 264, 338; 351 excludes 281. |
| 93 | 231 | 295 excludes 200, 266, 229. |
| 65 | 175 | 231 excludes 144, 202, 173. |
| 39 | **None possible** | 175 excludes 96, 109, 146; the last option 111 costs 11. |

Clique 39 has weight 4 and must contain one selection. Its four options are forbidden. This proves infeasibility for the specified trial.

## Audit without running another search

The [receipt](out/result.json) saves the 26 deductions as `[label, state, reason, reference]`. The [full trace](out/trace.json) has 88 fixed labels. The replay reconstructs the donor graph, checks the frozen cover, verifies all cited restrictions in order, and confirms that the reduced trace alone also proves the contradiction. It does not launch a new decision. Run from this directory; the optional second argument is a g9 checkout for imports of `autoresearch.common`.

```sh
sha256sum -c checksums.txt
./replay.sh ../../s13.csv
```

The previous proof with unique source IDs is separate. Its archived `../carve530/out/cliques.json` is required. `run.sh` records the original decision command with source and output arguments, not an additional experiment.
