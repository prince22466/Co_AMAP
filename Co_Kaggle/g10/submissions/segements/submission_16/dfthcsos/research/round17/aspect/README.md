# Wider sparse charts with target-pair coverage

These are fixed FeMoCo molecular chemistry diagnostics, **not official scores**. We change the shape of the six-bit [R16 coverage-guided atlas](../../round16/diverse/README.md), retain the same one-body words and compare against R27/B23/C12 with the same direction and pair rewards, two alternating support refits and six candidate anchors per group visit. The number of group visits differs across shapes. At R20/B31/C15 we use a wider chart but avoid the resource jump observed at B33/C17. All cost projections assume λeff=52, not a measured feasible λeff.

The four R27 inputs reuse the pinned R16 deterministic fit receipts; native dormant completion was rerun on their two joint-reward arms at the same two directed passes as R22 and R20. The R22 no-reward result reproduces the previous [R22 shape control](../../round16/shape/README.md).

| R/B/C | Direction α; pair β | Coordinate span | Assembled rank | E2 (Ha) | Exact J8 T/pass before → after completion |
|--|--:|--:|--:|--:|--:|
| 27/23/12 | 0;0 | 226 | 226 | 3.561329178 | 1179 |
| 27/23/12 | .06;.5 | 315 | 308 | 3.448582752 | 1212 → 1070 |
| 27/23/12 | .08;1 | 346 | 322 | 3.465974825 | 1213 → 1073 |
| 27/23/12 | .09;0 | 382 | 322 | 3.607362701 | 1196 |
| 22/27/14 | 0;0 | 212 | 212 | 3.321713283 | 1193 |
| 22/27/14 | .06;.5 | 293 | 292 | 3.279216908 | 1191 → **1052** |
| 22/27/14 | .08;1 | 328 | 306 | 3.331127155 | 1199 → 1077 |
| 22/27/14 | .09;0 | 369 | 308 | 3.518850941 | 1183 |
| 20/31/15 | 0;0 | 213 | 213 | 3.005416996 | 1184 |
| **20/31/15** | **.06;.5** | **383** | **300** | **2.951783148** | **1192 → 1061** |
| 20/31/15 | .08;1 | 399 | 300 | 3.001775467 | 1177 → 1079 |
| 20/31/15 | .12;1 | 410 | 300 | 3.038576729 | 1180 |
| 20/31/15 | .15;.5 | 437 | 300 | 3.183617299 | 1168 |

The numerical rank of the **assembled** PSD factor is stable across relative singular-value cutoffs 1e-12 to 1e-6 on all listed arms. This checks more than a sum of local channel counts: for example, the R27 α=.06/β=.5 run stores 315 channels but has rank 308. R20's α=.06/β=.5 uses all 300 ranks and reduces E2 by **14.41%** versus the matching R27 reward arm, **9.99%** versus matching R22, and **1.78%** versus its same-shape no-reward control. Further coverage reward increases the coordinate count but does not increase rank or improve chemistry on this shape.

All J8 numbers have peak ANGLE Q128 and emitted exact checks (81,920 dirty XOR/undo applications each). The six completed pairs also have exact J7/Q122 checks (90,112 applications each). Completion preserves all proven-live words and E2. For the α=.06/β=.5 arms, J8 scenario costs after completion are 105.222M (R27), **104.013M** (R22), and **104.290M** (R20) vs the target ceiling 111.853M. R20 leaves 190 lookup T/pass within the resource scenario, and has a cheaper lookup than the lower-error [2.863325 Ha R16 diagnostic](../../round16/general/README.md), but does not supersede it on E2.

The ideal frozen group-support floor is still **2.05055 Ha** on the best R20 arm, versus 2.20301 Ha on rewarded R27 and 2.15923 Ha on rewarded R22. Even counting all tiny nonzero floating decode entries as supported gives an optimistic floor of **1.58297 Ha**. Thus rank sufficiency and cheaper native circuits are only prerequisites: this fixed family remains far from 0.020 Ha without materially broader or denser group couplings.

[Atlas receipts](atlas-receipts.json) · [Assembled rank and support](rank-support-audit.json) · [Native completion](completion-receipts.json) · [All exact checks](exact.log)

## Reproduce

Use the [R16 atlas imports and inputs](../../round16/diverse/README.md), including R16 shape and general, and the same pinned S14, B6 and hydrated FCIDUMP. Set R to the research directory and OUT to a new output directory, then run `bash "$R/round17/aspect/reproduce.sh"`.

The J8 checkpoint of the best R20 arm has archive SHA-256 `db384829feccf2aacdbc48e7ea6577aded322ccf8340fcd1d73106c6378feb17`. Like other unrestricted dormant completions, its inactive words are not restricted to the older paired-angle mask.
